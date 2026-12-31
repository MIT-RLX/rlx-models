// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 RLX contributors.
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, version 3.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program. If not, see <https://www.gnu.org/licenses/>.

//! The part of Python's regular expressions that the number rules use, with its order of
//! preference (first alternative, longest repeat first). A small matcher of our own keeps the
//! rules word for word those of the authors and the browser module small.

use unicode_general_category::{GeneralCategory, get_general_category};

enum Op {
    Char(char),
    /// Ranges and `\s` (`true` in the second), or anything but them.
    Set(Vec<(char, char)>, bool),
    Digit,
    Border,
    Start,
    End,
    /// Try the first place, then the second.
    Split(usize, usize),
    Go(usize),
    Save(usize),
    /// Not directly after this character.
    NotAfter(char),
    /// What follows here must match, or must not, up to a `Done`; then on at the place.
    Look(bool, usize),
    Done,
}

pub(crate) struct Regex {
    ops: Vec<Op>,
    groups: usize,
    any_case: bool,
    /// A match contains one of these words, in lower case (none given: no such test).
    needs: &'static [&'static str],
}

pub(crate) struct Match<'t> {
    pub text: &'t [char],
    pub start: usize,
    pub end: usize,
    slots: Vec<usize>,
}

const NONE: usize = usize::MAX;

/// Steps after which a place counts as no match. A number of twenty words takes some thousand;
/// without a bound thousands of number words in a row would take hours.
const STEPS: usize = 10_000;

impl Match<'_> {
    /// Group `i`, if it took part.
    pub fn get(&self, i: usize) -> Option<String> {
        let (a, b) = (self.slots[2 * i], self.slots[2 * i + 1]);
        (a != NONE && b != NONE).then(|| self.text[a..b].iter().collect())
    }
    /// Group `i`, empty if it took no part.
    pub fn group(&self, i: usize) -> String {
        self.get(i).unwrap_or_default()
    }
}

pub(crate) fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

pub(crate) fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Lower case for a comparison without regard to case, by Python's rules for ASCII letters.
fn fold(c: char) -> char {
    match c {
        'ſ' => 's',
        '\u{212a}' => 'k',
        'İ' | 'ı' => 'i',
        _ => {
            let mut l = c.to_lowercase();
            match (l.next(), l.next()) {
                (Some(l), None) => l,
                _ => c,
            }
        }
    }
}

struct Parser<'p> {
    p: std::iter::Peekable<std::str::Chars<'p>>,
    ops: Vec<Op>,
    groups: usize,
}

impl Regex {
    /// The patterns are constants of this crate; a bad one is a bug and panics.
    pub fn new(pattern: &str, any_case: bool, needs: &'static [&'static str]) -> Regex {
        let mut p = Parser {
            p: pattern.chars().peekable(),
            ops: vec![Op::Save(0)],
            groups: 0,
        };
        p.alternatives();
        assert!(p.p.next().is_none(), "unbalanced pattern {pattern}");
        p.ops.extend([Op::Save(1), Op::Done]);
        Regex {
            ops: p.ops,
            groups: p.groups + 1,
            any_case,
            needs,
        }
    }

    /// The match that starts at `start`.
    pub fn at<'t>(&self, text: &'t [char], start: usize) -> Option<Match<'t>> {
        let mut slots = vec![NONE; 2 * self.groups];
        let end = self.run(text, 0, start, &mut slots)?;
        Some(Match {
            text,
            start,
            end,
            slots,
        })
    }

    /// Every match from left to right replaced by what `f` makes of it (`None`: left as it is).
    pub fn replace(&self, text: Vec<char>, f: impl Fn(&Match) -> Option<String>) -> Vec<char> {
        if !self.needs.is_empty() && !self.needs.iter().any(|w| contains(&text, w)) {
            return text;
        }
        let mut out = Vec::with_capacity(text.len());
        let mut i = 0;
        while i < text.len() {
            match self.at(&text, i) {
                Some(m) if m.end > i => {
                    match f(&m) {
                        Some(new) => out.extend(new.chars()),
                        None => out.extend(&text[i..m.end]),
                    }
                    i = m.end;
                }
                _ => {
                    out.push(text[i]);
                    i += 1;
                }
            }
        }
        out
    }

    fn run(&self, text: &[char], pc: usize, at: usize, slots: &mut [usize]) -> Option<usize> {
        enum Undo {
            Try(usize, usize),
            Slot(usize, usize),
        }
        let mut stack: Vec<Undo> = Vec::new();
        let (mut pc, mut i) = (pc, at);
        for _ in 0..STEPS {
            let here = text.get(i).copied();
            let ok = match &self.ops[pc] {
                Op::Done => return Some(i),
                Op::Char(c) => here.is_some_and(|h| h == *c || self.any_case && fold(h) == *c),
                Op::Set(ranges, space) => here.is_some_and(|h| {
                    let h = if self.any_case { fold(h) } else { h };
                    ranges.iter().any(|(a, b)| (*a..=*b).contains(&h)) || *space && is_space(h)
                }),
                Op::Digit => {
                    here.is_some_and(|h| get_general_category(h) == GeneralCategory::DecimalNumber)
                }
                Op::Border => {
                    let before = i > 0 && is_word(text[i - 1]);
                    before != here.is_some_and(is_word)
                }
                Op::Start => i == 0,
                Op::End => i == text.len() || i + 1 == text.len() && here == Some('\n'),
                Op::NotAfter(c) => i == 0 || text[i - 1] != *c,
                Op::Look(want, _) => {
                    let mut inner = slots.to_vec();
                    self.run(text, pc + 1, i, &mut inner).is_some() == *want
                }
                Op::Split(a, b) => {
                    stack.push(Undo::Try(*b, i));
                    pc = *a;
                    continue;
                }
                Op::Go(a) => {
                    pc = *a;
                    continue;
                }
                Op::Save(s) => {
                    stack.push(Undo::Slot(*s, slots[*s]));
                    slots[*s] = i;
                    true
                }
            };
            if ok {
                i += usize::from(matches!(
                    self.ops[pc],
                    Op::Char(_) | Op::Set(..) | Op::Digit
                ));
                pc = match self.ops[pc] {
                    Op::Look(_, next) => next,
                    _ => pc + 1,
                };
                continue;
            }
            loop {
                match stack.pop()? {
                    Undo::Slot(s, old) => slots[s] = old,
                    Undo::Try(p, at) => {
                        (pc, i) = (p, at);
                        break;
                    }
                }
            }
        }
        None
    }
}

/// Whether `text` has the lower-case `word` in any case.
fn contains(text: &[char], word: &str) -> bool {
    let w: Vec<char> = word.chars().collect();
    text.windows(w.len())
        .any(|t| t.iter().zip(&w).all(|(a, b)| fold(*a) == *b))
}

impl Parser<'_> {
    fn eat(&mut self, c: char) -> bool {
        self.p.next_if_eq(&c).is_some()
    }

    fn alternatives(&mut self) {
        let start = self.ops.len();
        let mut ends = vec![];
        loop {
            let from = self.ops.len();
            while self.p.peek().is_some_and(|c| !matches!(c, '|' | ')')) {
                self.repeated();
            }
            if !self.eat('|') {
                break;
            }
            // this alternative first, the next one after it
            let next = self.ops.len() + 2;
            self.insert(from, Op::Split(from + 1, next));
            ends.push(self.ops.len());
            self.ops.push(Op::Go(NONE));
        }
        let end = self.ops.len();
        for e in ends {
            self.ops[e] = Op::Go(end);
        }
        debug_assert!(start <= end);
    }

    /// Puts `op` before the operations from `at` on and moves the places they name.
    fn insert(&mut self, at: usize, op: Op) {
        for o in &mut self.ops[at..] {
            shift(o, at, 1);
        }
        self.ops.insert(at, op);
    }

    fn repeated(&mut self) {
        let from = self.ops.len();
        self.atom();
        let (min, max) = match self.p.peek() {
            Some('?') => (0, 1),
            Some('*') => (0, NONE),
            Some('+') => (1, NONE),
            Some('{') => {
                self.p.next();
                let mut n = [0, 0];
                let mut k = 0;
                for c in self.p.by_ref() {
                    match c {
                        ',' => k = 1,
                        '}' => break,
                        _ => n[k] = n[k] * 10 + c.to_digit(10).expect("a count") as usize,
                    }
                }
                let max = if k == 0 { n[0] } else { n[1] };
                self.times(from, n[0], max);
                return;
            }
            _ => return,
        };
        self.p.next();
        self.times(from, min, max);
    }

    /// The operations from `from` on, `min` to `max` times over.
    fn times(&mut self, from: usize, min: usize, max: usize) {
        let body: Vec<Op> = self.ops.drain(from..).collect();
        let put = |ops: &mut Vec<Op>| {
            let by = ops.len() - from;
            ops.extend(body.iter().map(|o| {
                let mut o = copy(o);
                shift(&mut o, from, by);
                o
            }));
        };
        for _ in 0..min {
            put(&mut self.ops);
        }
        if max == NONE {
            let split = self.ops.len();
            self.ops.push(Op::Done);
            put(&mut self.ops);
            self.ops.push(Op::Go(split));
            self.ops[split] = Op::Split(split + 1, self.ops.len());
        } else {
            let mut splits = vec![];
            for _ in min..max {
                splits.push(self.ops.len());
                self.ops.push(Op::Done);
                put(&mut self.ops);
            }
            let end = self.ops.len();
            for s in splits {
                self.ops[s] = Op::Split(s + 1, end);
            }
        }
    }

    fn atom(&mut self) {
        let c = self.p.next().expect("an atom");
        let op = match c {
            '^' => Op::Start,
            '$' => Op::End,
            '\\' => match self.p.next().expect("an escape") {
                'b' => Op::Border,
                'd' => Op::Digit,
                's' => Op::Set(vec![], true),
                c => {
                    assert!(!c.is_alphanumeric(), "unknown escape \\{c}");
                    Op::Char(c)
                }
            },
            '[' => self.set(),
            '(' => return self.group(),
            c => Op::Char(c),
        };
        self.ops.push(op);
    }

    fn set(&mut self) -> Op {
        let (mut ranges, mut space) = (vec![], false);
        loop {
            match self.p.next().expect("a closed set") {
                ']' => return Op::Set(ranges, space),
                '\\' => match self.p.next() {
                    Some('s') => space = true,
                    c => panic!("escape {c:?} in a set"),
                },
                a => {
                    let mut ahead = self.p.clone();
                    if ahead.next() == Some('-') && ahead.next().is_some_and(|c| c != ']') {
                        self.p.next();
                        ranges.push((a, self.p.next().expect("a range")));
                    } else {
                        ranges.push((a, a));
                    }
                }
            }
        }
    }

    fn group(&mut self) {
        if !self.eat('?') {
            self.groups += 1;
            let g = self.groups;
            self.ops.push(Op::Save(2 * g));
            self.alternatives();
            self.ops.push(Op::Save(2 * g + 1));
        } else {
            match self.p.next() {
                Some(':') => self.alternatives(),
                Some('<') => {
                    assert!(self.eat('!'), "only (?<!x) looks back");
                    let c = self.p.next().expect("a character");
                    self.ops.push(Op::NotAfter(c));
                }
                Some(c @ ('=' | '!')) => {
                    let at = self.ops.len();
                    self.ops.push(Op::Done);
                    self.alternatives();
                    self.ops.push(Op::Done);
                    self.ops[at] = Op::Look(c == '=', self.ops.len());
                }
                c => panic!("group {c:?}"),
            }
        }
        assert!(self.eat(')'), "an open group");
    }
}

/// Moves places from `at` on by `by`.
fn shift(o: &mut Op, at: usize, by: usize) {
    let mv = |p: &mut usize| {
        if *p >= at && *p != NONE {
            *p += by;
        }
    };
    match o {
        Op::Split(a, b) => {
            mv(a);
            mv(b);
        }
        Op::Go(a) | Op::Look(_, a) => mv(a),
        _ => {}
    }
}

fn copy(o: &Op) -> Op {
    match o {
        Op::Char(c) => Op::Char(*c),
        Op::Set(r, s) => Op::Set(r.clone(), *s),
        Op::Digit => Op::Digit,
        Op::Border => Op::Border,
        Op::Start => Op::Start,
        Op::End => Op::End,
        Op::Split(a, b) => Op::Split(*a, *b),
        Op::Go(a) => Op::Go(*a),
        Op::Save(s) => Op::Save(*s),
        Op::NotAfter(c) => Op::NotAfter(*c),
        Op::Look(w, a) => Op::Look(*w, *a),
        Op::Done => Op::Done,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn find(p: &str, any_case: bool, t: &str) -> Vec<String> {
        let r = Regex::new(p, any_case, &[]);
        let t: Vec<char> = t.chars().collect();
        let mut out = vec![];
        let mut i = 0;
        while i < t.len() {
            if let Some(m) = r.at(&t, i).filter(|m| m.end > i) {
                out.push(
                    (0..r.groups)
                        .map(|g| m.group(g))
                        .collect::<Vec<_>>()
                        .join("/"),
                );
                i = m.end;
            } else {
                i += 1;
            }
        }
        out
    }

    /// Expected values from Python's `re.finditer`.
    #[test]
    fn as_python() {
        for (p, any, t, want) in [
            (r"a|ab|abc", false, "abc", vec!["a"]),
            (
                r"\b(?:six|sixty)\b",
                false,
                "sixty six",
                vec!["sixty", "six"],
            ),
            (r"(a|b)*c", false, "abac", vec!["abac/a"]),
            (
                r"(\d{2,4}|[a-z]{2,3})\b",
                true,
                "12345 ABCD",
                vec!["2345/2345", "BCD/BCD"],
            ),
            (r"x(?:[\s,-]+(y)){2}", false, "x, y-y x y", vec!["x, y-y/y"]),
            (
                r"(?<!@)\bab?(?!c)",
                false,
                "@a ab abc a",
                vec!["ab", "a", "a"],
            ),
            (r"\bat(?=[.,?!]|$)", true, "At. at", vec!["At", "at"]),
            (
                r"a\.?m\.?\b",
                true,
                "a.m. am AM.x",
                vec!["a.m", "am", "AM."],
            ),
            (
                r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\s+St",
                false,
                "Old Oak St",
                vec!["Old Oak St"],
            ),
            (r"six", true, "\u{17f}ix SIX", vec!["\u{17f}ix", "SIX"]),
        ] {
            assert_eq!(find(p, any, t), want, "{p} in {t}");
        }
    }
}
