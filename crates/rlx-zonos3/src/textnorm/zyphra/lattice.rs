//! The tagger: the shortest path through `text @ ClassifyFst` without an FST.
//!
//! Every `tokenize_and_classify.py` is a regular language over three kinds of items — a classified token (`T`), a
//! punctuation token (`P`, en-family only; zh/ja/ko list punctuation among their classifiers) and a whitespace run
//! (`W`, deleted or turned into one space; the parser ignores it). Each language's [`Shape`] is that language as a
//! small automaton; the Viterbi runs over `(position, automaton state)` with every candidate span every classifier
//! accepts. Costs are exact tropical sums. Among equal-cost paths the one with fewer items whose span holds a digit
//! (Unicode `Nd`) wins: a number is read as one token wherever the grammar allows it (the oracle broke these ties by
//! its compiled arc order; PORTING.md, "Ties"). Then the lower summed `rank`, then the first-found path.

use crate::textnorm::zyphra::text::{Cost, is_nemo_space, is_py_digit};

/// One accepted span of a classifier starting at the queried position.
#[derive(Clone, Debug, Default)]
pub struct Candidate {
    /// Exclusive end (char index).
    pub end: usize,
    /// The classifier's top-level weight plus every internal weight on the path.
    pub cost: Cost,
    /// Tie-break among equal-cost candidates, lower wins (see the module docs).
    pub rank: i32,
    /// The tagger's output for the span exactly as the FST writes it inside `tokens { … }`, e.g.
    /// `cardinal { integer: "one" }` or `name: "hello"`. Multi-token outputs (en money ranges) contain the
    /// literal `} tokens { ` joins the FST inserts.
    pub tag: String,
}

/// A union branch of `classify` (or the punctuation item).
pub trait Classifier: Send + Sync {
    /// Push every span accepted at `start` (all outputs when the FST is non-functional). `text` is the stripped
    /// input as chars; `end > start` always.
    fn candidates(&self, text: &[char], start: usize, out: &mut Vec<Candidate>);
    /// Fill in the `tag` of a candidate this classifier pushed at `start`, once it is on the best path. Classifiers
    /// that write the tag in `candidates` keep the default (no-op); one that leaves `tag` empty there rebuilds it
    /// here from `(start, end, cost, rank)`, which must then identify the candidate among those it pushed at `start`.
    fn materialize(&self, _text: &[char], _start: usize, _candidate: &mut Candidate) {}
}

/// The top-level structure of a language's `tokenize_and_classify.py`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// en, es: `delete_space (TPP (WS | " " PUNCT " ") TPP)* delete_space | PUNCT` with
    /// `PUNCT = (WS | " "? P)+`, `TPP = (PUNCT " ")* T (" " PUNCT)*`: any T/P/W sequence without two adjacent T.
    En,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Token,
    Punct,
    Ws,
}

impl Shape {
    /// The automaton: next state after an item of `kind` from `state`, if legal.
    fn step(self, state: u8, kind: Kind) -> Option<u8> {
        use Kind::*;
        match self {
            // 0: start / after P or W, 1: after T
            Shape::En => match (kind, state) {
                (Token, 0) => Some(1),
                (Token, _) => None,
                (Punct | Ws, _) => Some(0),
            },
        }
    }

    /// The automaton's state count (the lattice's cells per position).
    fn nstates(self) -> usize {
        2
    }
}

/// One item of the best path.
#[derive(Clone, Debug)]
pub struct Item {
    /// Present for `Token` and `Punct`.
    pub candidate: Option<Candidate>,
}

#[derive(Clone, Copy)]
struct Cell {
    cost: Cost,
    /// Items on the path whose span holds a digit.
    digits: u32,
    rank: i64,
    prev_pos: u32,
    prev_state: u8,
    /// Index into the candidate arena, or `NONE` for whitespace.
    item: u32,
}

impl Cell {
    fn key(&self) -> (Cost, u32, i64) {
        (self.cost, self.digits, self.rank)
    }
}

const NONE: u32 = u32::MAX;
/// `owner` of an arena entry the punctuation item pushed.
const PUNCT: u16 = u16::MAX;

// A candidate may win multiple states at its end. Only those cells and the
// current start's atoms need to hold it; superseded and losing tags can drop.
#[derive(Default)]
struct Arena {
    slots: Vec<(Candidate, u16, u8)>,
    free: Vec<u32>,
}

impl Arena {
    fn insert(&mut self, candidate: Candidate, owner: u16) -> u32 {
        let entry = (candidate, owner, 1); // the atom's reference
        if let Some(i) = self.free.pop() {
            self.slots[i as usize] = entry;
            i
        } else {
            let i = self.slots.len() as u32;
            self.slots.push(entry);
            i
        }
    }

    fn release(&mut self, i: u32) {
        if i != NONE {
            let (candidate, _, refs) = &mut self.slots[i as usize];
            *refs -= 1;
            if *refs == 0 {
                *candidate = Candidate::default();
                self.free.push(i);
            }
        }
    }

    fn clear(&mut self) {
        self.slots.clear();
        self.free.clear();
    }
}

/// No path through the tagger (the oracle's `FstOpError` on the empty lattice).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoPath;

/// `best_path`'s work buffers, kept per thread between calls. Taken out for the call (a nested call starts empty).
#[derive(Default)]
struct Work {
    cells: Vec<Option<Cell>>,
    digit_count: Vec<u32>,
    arena: Arena,
    scratch: Vec<Candidate>,
    /// (kind, end, cost, rank, arena index)
    atoms: Vec<(Kind, usize, Cost, i64, u32)>,
}

thread_local! {
    static WORK: std::cell::Cell<Work> = std::cell::Cell::new(Work::default());
    static PATH_ITEMS: std::cell::Cell<Vec<Item>> = const { std::cell::Cell::new(Vec::new()) };
}

/// Reuse only vector storage; no candidate or tag survives serialization.
pub(crate) fn recycle_path(mut items: Vec<Item>) {
    items.clear();
    PATH_ITEMS.set(items);
}

/// The lattice inputs of one language.
pub struct Tagger<'a> {
    pub shape: Shape,
    pub classifiers: &'a [Box<dyn Classifier>],
    pub punct: Option<&'a dyn Classifier>,
}

impl Tagger<'_> {
    /// The best item sequence covering all of `text`.
    pub fn best_path(&self, text: &[char]) -> Result<Vec<Item>, NoPath> {
        let mut work = WORK.take();
        let result = self.best_path_in(text, &mut work);
        work.arena.clear();
        work.scratch.clear();
        WORK.set(work);
        result
    }

    fn best_path_in(&self, text: &[char], work: &mut Work) -> Result<Vec<Item>, NoPath> {
        let Work { cells, digit_count, arena, scratch, atoms } = work;
        let n = text.len();
        let ns_count = self.shape.nstates();
        // A reachable cell need not permit every kind of item. In particular, a
        // separated chunk cannot consume a second token before its whitespace.
        // Avoid recognizing spans that no live automaton state can consume.
        let allowed_states: [u8; 3] = [Kind::Token, Kind::Punct, Kind::Ws].map(|kind| {
            (0..ns_count)
                .fold(0, |mask, state| mask | (u8::from(self.shape.step(state as u8, kind).is_some()) << state))
        });
        cells.clear();
        cells.resize((n + 1) * ns_count, None);
        cells[0] =
            Some(Cell { cost: 0, digits: 0, rank: 0, prev_pos: u32::MAX, prev_state: 0, item: NONE });
        // digit_count[i]: digits in text[..i]
        digit_count.clear();
        digit_count.push(0);
        for &c in text {
            digit_count.push(digit_count.last().unwrap() + is_py_digit(c) as u32);
        }
        arena.clear();
        for pos in 0..n {
            let base = pos * ns_count;
            let active_states = cells[base..base + ns_count]
                .iter()
                .enumerate()
                .fold(0u8, |mask, (state, cell)| mask | (u8::from(cell.is_some()) << state));
            if active_states == 0 {
                continue;
            }
            atoms.clear();
            // whitespace run (maximal)
            if active_states & allowed_states[Kind::Ws as usize] != 0
                && is_nemo_space(text[pos])
                && (pos == 0 || !is_nemo_space(text[pos - 1]))
            {
                let mut end = pos;
                while end < n && is_nemo_space(text[end]) {
                    end += 1;
                }
                atoms.push((Kind::Ws, end, 0, 0, NONE));
            }
            if active_states & allowed_states[Kind::Punct as usize] != 0
                && let Some(p) = self.punct
            {
                scratch.clear();
                p.candidates(text, pos, scratch);
                for c in scratch.drain(..) {
                    if c.end > pos && c.end <= n {
                        atoms.push((Kind::Punct, c.end, c.cost, c.rank as i64, arena.insert(c, PUNCT)));
                    }
                }
            }
            if active_states & allowed_states[Kind::Token as usize] != 0 {
                for (ci, cl) in self.classifiers.iter().enumerate() {
                    scratch.clear();
                    cl.candidates(text, pos, scratch);
                    for c in scratch.drain(..) {
                        if c.end > pos && c.end <= n {
                            let rank = ci as i64 * 1000 + c.rank as i64;
                            atoms.push((Kind::Token, c.end, c.cost, rank, arena.insert(c, ci as u16)));
                        }
                    }
                }
            }
            for s in 0..ns_count {
                let Some(cur) = cells[base + s] else { continue };
                for &(kind, end, cost, rank, idx) in atoms.iter() {
                    let Some(ns) = self.shape.step(s as u8, kind) else { continue };
                    let cand = Cell {
                        cost: cur.cost + cost,
                        digits: cur.digits + (digit_count[end] > digit_count[pos]) as u32,
                        rank: cur.rank + rank,
                        prev_pos: pos as u32,
                        prev_state: s as u8,
                        item: idx,
                    };
                    let slot = &mut cells[end * ns_count + ns as usize];
                    match slot {
                        Some(old) if old.key() <= cand.key() => {}
                        _ => {
                            if idx != NONE {
                                arena.slots[idx as usize].2 += 1;
                            }
                            if let Some(old) = slot.replace(cand) {
                                arena.release(old.item);
                            }
                        }
                    }
                }
            }
            for &(_, _, _, _, idx) in atoms.iter() {
                arena.release(idx);
            }
        }

        let mut best: Option<(u8, Cell)> = None;
        for s in 0..ns_count as u8 {
            if let Some(c) = cells[n * ns_count + s as usize] {
                if best.is_none_or(|(_, b)| c.key() < b.key()) {
                    best = Some((s, c));
                }
            }
        }
        let Some((mut state, _)) = best else { return Err(NoPath) };
        let mut items = PATH_ITEMS.take();
        if items.capacity() == 0 {
            let mut len = 0;
            let (mut p, mut s) = (n, state);
            while let Some(cell) = cells[p * ns_count + s as usize].filter(|c| c.prev_pos != u32::MAX) {
                len += 1;
                (p, s) = (cell.prev_pos as usize, cell.prev_state);
            }
            items.reserve(len);
        }
        let mut pos = n;
        loop {
            let cell = cells[pos * ns_count + state as usize].expect("back-pointer chain");
            if cell.prev_pos == u32::MAX {
                break;
            }
            // each arena entry is on the path at most once (one item per start position): move it out
            let start = cell.prev_pos as usize;
            let candidate = (cell.item != NONE).then(|| {
                let (candidate, owner, _) = &mut arena.slots[cell.item as usize];
                let mut c = std::mem::take(candidate);
                let cl: &dyn Classifier = match *owner {
                    PUNCT => self.punct.expect("punct owner"),
                    ci => self.classifiers[ci as usize].as_ref(),
                };
                cl.materialize(text, start, &mut c);
                c
            });
            items.push(Item { candidate });
            pos = cell.prev_pos as usize;
            state = cell.prev_state;
        }
        items.reverse();
        Ok(items)
    }
}
