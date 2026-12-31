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

//! From encoder frames to tokens: greedy, and the search behind the published scores.
//!
//! That one follows `decode` in the authors' src/lmdec.rs: the sound is read several times,
//! each time shifted by part of a frame; a beam search in each reading, where hypotheses with
//! the same text are added up, proposes texts; then every proposal is scored over all its
//! alignments, in all readings, by the transducer and the CTC head.

use std::collections::HashMap;

use anyhow::{Result, ensure};

use crate::Decoding;
use crate::model::{Encoded, INNER, Model, OUTER, Step, log_sum, normalize};

/// Symbols greedy decoding writes in one frame at most.
const MAX_SYMBOLS: usize = 3;
/// Frames greedy decoding looks at together.
const AHEAD: usize = 8;
/// Nats below a frame's best cell where the alignment lattice is cut: ahead of that cell, and
/// behind it, where nothing comes back. The authors measured 5e-12 of difference.
const MARGIN: [f64; 2] = [40.0, 8.0];

/// A text so far, as a node of a tree.
struct Node {
    parent: u32,
    token: u32,
    depth: usize,
    /// For each language model: log-probabilities of what follows, and its keys and values.
    lm: [Option<[Vec<f32>; 2]>; 2],
}

struct Tree<'a> {
    m: &'a mut Model,
    o: &'a Decoding,
    nodes: Vec<Node>,
    children: HashMap<(u32, u32), u32>,
    /// The prediction network's output by the last two tokens.
    preds: HashMap<[u32; 2], Vec<f32>>,
}

const ROOT: u32 = 0;

fn log_add(a: f64, b: f64) -> f64 {
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    if lo == f64::NEG_INFINITY {
        return hi;
    }
    hi + (lo - hi).exp().ln_1p()
}

/// The last two tokens of node `n`.
fn last(nodes: &[Node], n: u32) -> [u32; 2] {
    let x = &nodes[n as usize];
    [nodes[x.parent as usize].token, x.token]
}

impl<'a> Tree<'a> {
    fn new(m: &'a mut Model, o: &'a Decoding) -> Tree<'a> {
        // the blank also starts a text
        let root = Node {
            parent: ROOT,
            token: m.cfg.vocab as u32,
            depth: 0,
            lm: [None, None],
        };
        Tree {
            m,
            o,
            nodes: vec![root],
            children: HashMap::new(),
            preds: HashMap::new(),
        }
    }

    fn child(&mut self, parent: u32, token: u32) -> u32 {
        *self.children.entry((parent, token)).or_insert_with(|| {
            self.nodes.push(Node {
                parent,
                token,
                depth: self.nodes[parent as usize].depth + 1,
                lm: [None, None],
            });
            self.nodes.len() as u32 - 1
        })
    }

    /// The nodes from the first token to `n`.
    fn path(&self, mut n: u32) -> Vec<u32> {
        let mut p = vec![];
        while n != ROOT {
            p.push(n);
            n = self.nodes[n as usize].parent;
        }
        p.reverse();
        p
    }

    fn tokens(&self, n: u32) -> Vec<u32> {
        let p = self.path(n);
        p.iter().map(|&n| self.nodes[n as usize].token).collect()
    }

    /// Runs language model `which` where these nodes need it.
    fn read(&mut self, which: usize, nodes: &[u32]) -> Result<()> {
        let Some(window) = self.m.lms[which].as_ref().map(|l| l.window) else {
            return Ok(());
        };
        loop {
            // of each missing node, the first ancestor without a result
            let mut now: Vec<u32> = vec![];
            for &n in nodes {
                let mut n = n;
                let known = |n: u32| self.nodes[n as usize].lm[which].is_some();
                if known(n) {
                    continue;
                }
                while n != ROOT && !known(self.nodes[n as usize].parent) {
                    n = self.nodes[n as usize].parent;
                }
                if !now.contains(&n) {
                    now.push(n);
                }
            }
            if now.is_empty() {
                return Ok(());
            }
            let steps: Vec<Step> = now
                .iter()
                .map(|&n| {
                    let mut past = vec![];
                    let mut p = n;
                    while p != ROOT && past.len() + 1 < window {
                        p = self.nodes[p as usize].parent;
                        let [_, row] = self.nodes[p as usize].lm[which].as_ref().expect("read");
                        past.push(&row[..]);
                    }
                    past.reverse();
                    let x = &self.nodes[n as usize];
                    Step {
                        token: x.token,
                        at: x.depth,
                        past,
                    }
                })
                .collect();
            let out = self.m.step(which, &steps)?;
            for (&n, mut r) in now.iter().zip(out) {
                normalize(&mut r[0]);
                self.nodes[n as usize].lm[which] = Some(r);
            }
        }
    }

    fn next(&self, which: usize, n: u32) -> Option<&[f32]> {
        self.nodes[n as usize].lm[which].as_ref().map(|r| &r[0][..])
    }

    /// Scores of what follows node `n` in frame `t`, a row for each (t, n).
    fn scores(&mut self, e: &Encoded, cells: &[(usize, u32)]) -> Result<Vec<f32>> {
        let mut new: Vec<[u32; 2]> = vec![];
        for &(_, n) in cells {
            let l = last(&self.nodes, n);
            if !self.preds.contains_key(&l) && !new.contains(&l) {
                new.push(l);
            }
        }
        if !new.is_empty() {
            let y = self.m.predict(&new)?;
            self.preds.extend(new.into_iter().zip(y));
        }
        if self.m.lms[INNER].is_some() {
            let mut nodes: Vec<u32> = cells.iter().map(|c| c.1).collect();
            nodes.dedup();
            self.read(INNER, &nodes)?;
        }
        let j = self.m.cfg.joint;
        let row = |&(t, n): &(usize, u32)| {
            let pred = &self.preds[&last(&self.nodes, n)];
            (&e.joint[t * j..][..j], &pred[..])
        };
        let rows: Vec<(&[f32], &[f32])> = cells.iter().map(row).collect();
        let mut out = self.m.join(&rows)?;
        let v = self.m.classes();
        for (row, &(_, n)) in out.chunks_mut(v).zip(cells) {
            if let Some(lp) = self.next(INNER, n) {
                for (x, lp) in row[..v - 1].iter_mut().zip(lp) {
                    *x += self.m.beta * lp;
                }
            }
            row[v - 1] += self.o.blank_bias;
        }
        Ok(out)
    }

    fn greedy(&mut self, e: &Encoded) -> Result<u32> {
        let v = self.m.classes();
        let (mut n, mut t, mut here) = (ROOT, 0, 0);
        while t < e.t {
            let cells: Vec<_> = (t..e.t.min(t + AHEAD)).map(|t| (t, n)).collect();
            let s = self.scores(e, &cells)?;
            for row in s.chunks(v) {
                let best = (1..v).fold(0, |b, k| if row[k] > row[b] { k } else { b });
                if best + 1 < v {
                    n = self.child(n, best as u32);
                    here += 1;
                    if here == MAX_SYMBOLS {
                        (t, here) = (t + 1, 0);
                    }
                    break;
                }
                (t, here) = (t + 1, 0);
            }
        }
        Ok(n)
    }

    /// The best texts with one symbol a frame at most, best first.
    fn beam(&mut self, e: &Encoded) -> Result<Vec<u32>> {
        let v = self.m.classes();
        let width = (2 * self.o.beam).max(8).min(v);
        let mut beam = vec![(ROOT, 0.0f64)];
        for t in 0..e.t {
            let nodes: Vec<u32> = beam.iter().map(|b| b.0).collect();
            let cells: Vec<_> = nodes.iter().map(|&n| (t, n)).collect();
            let mut s = self.scores(e, &cells)?;
            if self.o.lm_weight != 0.0 {
                self.read(OUTER, &nodes)?;
            }
            let mut found: Vec<(u32, f64)> = vec![];
            let mut place: HashMap<u32, usize> = HashMap::new();
            for (row, &(n, base)) in s.chunks_mut(v).zip(&beam) {
                normalize(row);
                if self.o.lm_weight != 0.0
                    && let Some(lp) = self.next(OUTER, n)
                {
                    for (x, lp) in row[..v - 1].iter_mut().zip(lp) {
                        *x += self.o.lm_weight * lp;
                    }
                }
                row[..v - 1].iter_mut().for_each(|x| *x += self.o.bonus);
                let mut best: Vec<u32> = (0..v as u32).collect();
                let by = |a: &u32, b: &u32| row[*b as usize].total_cmp(&row[*a as usize]);
                if width < v {
                    best.select_nth_unstable_by(width, by);
                    best.truncate(width);
                }
                best.sort_by(by);
                for k in best {
                    let score = base + f64::from(row[k as usize]);
                    let blank = k as usize + 1 == v;
                    let n = if blank { n } else { self.child(n, k) };
                    let i = *place.entry(n).or_insert(found.len());
                    match found.get_mut(i) {
                        Some(f) => f.1 = log_add(f.1, score),
                        None => found.push((n, score)),
                    }
                }
            }
            found.sort_by(|a, b| b.1.total_cmp(&a.1));
            found.truncate(self.o.beam);
            beam = found;
        }
        Ok(beam.into_iter().map(|b| b.0).collect())
    }
}

// ------------------------------------------------------------------------------- rescoring

/// The rows of joint scores that the alignments of some texts read. Without a built-in
/// language model, places after the same two tokens share one.
struct Rows {
    nodes: Vec<u32>,
    /// Tokens whose probability a row must give, and where its first one goes.
    wanted: Vec<Vec<u32>>,
    first: Vec<usize>,
    texts: Vec<Text>,
}

struct Text {
    tokens: Vec<u32>,
    /// Row of each place, from before the first token to after the last.
    rows: Vec<usize>,
    /// Where each token's probability is.
    cols: Vec<usize>,
}

impl Rows {
    fn new(tree: &Tree, texts: &[u32]) -> Rows {
        let inner = tree.m.lms[INNER].is_some();
        let mut seen: HashMap<[u32; 2], usize> = HashMap::new();
        let (mut nodes, mut wanted) = (vec![], Vec::<Vec<u32>>::new());
        let mut out = vec![];
        for &n in texts {
            let tokens = tree.tokens(n);
            let mut path = tree.path(n);
            path.insert(0, ROOT);
            let mut rows = vec![];
            let mut cols = vec![];
            for (i, &n) in path.iter().enumerate() {
                let key = if inner { [n, n] } else { last(&tree.nodes, n) };
                let r = *seen.entry(key).or_insert_with(|| {
                    nodes.push(n);
                    wanted.push(vec![]);
                    nodes.len() - 1
                });
                rows.push(r);
                if let Some(t) = tokens.get(i) {
                    let w = &mut wanted[r];
                    let k = w.iter().position(|x| x == t).unwrap_or_else(|| {
                        w.push(*t);
                        w.len() - 1
                    });
                    cols.push(k);
                }
            }
            out.push(Text { tokens, rows, cols });
        }
        let mut first = vec![0];
        for w in &wanted {
            first.push(first[first.len() - 1] + w.len());
        }
        for t in &mut out {
            for (c, &r) in t.cols.iter_mut().zip(&t.rows) {
                *c += first[r];
            }
        }
        Rows {
            nodes,
            wanted,
            first,
            texts: out,
        }
    }
}

/// One text's column of the lattice.
struct Column {
    /// Log-probability of reaching each place in the last frame and leaving it by a blank.
    left: Vec<f64>,
    now: Vec<f64>,
    /// Cells within the margin.
    on: Vec<bool>,
    best: usize,
    top: f64,
    next: usize,
}

impl Tree<'_> {
    /// ln P(text | sound) of the transducer over all alignments, any number of symbols a frame.
    /// Cells more than `margin` below their frame's best are left out; none if that cuts off
    /// the end.
    fn align(
        &mut self,
        e: &Encoded,
        rows: &Rows,
        which: &[usize],
        margin: [f64; 2],
    ) -> Result<Vec<Option<f64>>> {
        let none = f64::NEG_INFINITY;
        let v = self.m.classes();
        let mut fresh = vec![usize::MAX; rows.nodes.len()];
        let mut blank = vec![0f32; rows.nodes.len()];
        let mut prob = vec![0f32; rows.first[rows.nodes.len()]];
        let mut cols: Vec<Column> = which
            .iter()
            .map(|&i| {
                let n = rows.texts[i].rows.len();
                let mut left = vec![none; n];
                left[0] = 0.0;
                Column {
                    left,
                    now: vec![none; n],
                    on: vec![false; n],
                    best: 0,
                    top: 0.0,
                    next: 0,
                }
            })
            .collect();
        for t in 0..e.t {
            let last = t + 1 == e.t;
            let mut ask: Vec<usize> = vec![];
            for (c, &i) in cols.iter_mut().zip(which) {
                (c.best, c.top) = (0, none);
                for (u, &x) in c.left.iter().enumerate() {
                    if x > c.top {
                        (c.best, c.top) = (u, x);
                    }
                }
                c.next = 0;
                // most of the cells it will take, to ask for their rows together
                for (u, &r) in rows.texts[i].rows.iter().enumerate() {
                    if c.takes(u, c.left[u], margin, last) && !ask.contains(&r) {
                        ask.push(r);
                    }
                }
            }
            while !ask.is_empty() {
                for some in ask.chunks(32) {
                    let cells: Vec<_> = some.iter().map(|&r| (t, rows.nodes[r])).collect();
                    let s = self.scores(e, &cells)?;
                    for (row, &r) in s.chunks(v).zip(some) {
                        let z = log_sum(row);
                        blank[r] = row[v - 1] - z;
                        for (k, &w) in rows.wanted[r].iter().enumerate() {
                            prob[rows.first[r] + k] = row[w as usize] - z;
                        }
                        fresh[r] = t;
                    }
                }
                ask.clear();
                for (c, &i) in cols.iter_mut().zip(which) {
                    let text = &rows.texts[i];
                    while let Some(&r) = text.rows.get(c.next) {
                        let u = c.next;
                        let mut a = c.left[u];
                        if u > 0 && c.on[u - 1] {
                            a = log_add(a, c.now[u - 1] + f64::from(prob[text.cols[u - 1]]));
                        }
                        c.on[u] = c.takes(u, a, margin, last);
                        if c.on[u] && fresh[r] != t {
                            if !ask.contains(&r) {
                                ask.push(r);
                            }
                            break;
                        }
                        c.now[u] = a;
                        c.next += 1;
                    }
                }
            }
            for (c, &i) in cols.iter_mut().zip(which) {
                for (u, &r) in rows.texts[i].rows.iter().enumerate() {
                    c.left[u] = match c.on[u] {
                        true => c.now[u] + f64::from(blank[r]),
                        false => none,
                    };
                }
            }
        }
        let end = |c: &Column| c.left.last().copied().filter(|x| x.is_finite());
        Ok(cols.iter().map(end).collect())
    }
}

impl Column {
    fn takes(&self, u: usize, a: f64, [ahead, behind]: [f64; 2], last: bool) -> bool {
        let margin = if u < self.best { behind } else { ahead };
        a > f64::NEG_INFINITY && (a >= self.top - margin || last && u + 1 == self.left.len())
    }
}

/// ln P(text | sound) of the CTC head. `lp` gives the log-probability of a class in a frame.
fn ctc(t: usize, text: &[u32], blank: usize, lp: impl Fn(usize, usize) -> f32) -> f64 {
    let none = f64::NEG_INFINITY;
    if text.len() > t {
        return -1e30;
    }
    // a blank, then every token with a blank after it
    let n = 2 * text.len() + 1;
    let class = |s: usize| match s % 2 {
        0 => blank,
        _ => text[s / 2] as usize,
    };
    let mut a = vec![none; n];
    for (s, a) in a.iter_mut().enumerate().take(2) {
        *a = f64::from(lp(0, class(s)));
    }
    for t in 1..t {
        for s in (0..n).rev() {
            let mut x = a[s];
            if s > 0 {
                x = log_add(x, a[s - 1]);
            }
            if s % 2 == 1 && s > 1 && class(s) != class(s - 2) {
                x = log_add(x, a[s - 2]);
            }
            a[s] = x + f64::from(lp(t, class(s)));
        }
    }
    let end = match n {
        1 => a[0],
        n => log_add(a[n - 1], a[n - 2]),
    };
    if end.is_finite() { end } else { -1e30 }
}

/// The proposals of the beam searches with their scores.
pub(crate) type Scored = Vec<(Vec<u32>, f64)>;

/// The tokens of a sound no longer than the encoder takes, and with a beam what they were
/// chosen from.
pub(crate) fn decode(m: &mut Model, pcm: &[f32], o: &Decoding) -> Result<(Vec<u32>, Scored)> {
    ensure!(o.beam > 0 && o.loops > 0, "decoding: no beam or no loops");
    ensure!(!o.offsets.is_empty(), "decoding: no offsets");
    let mut o = o.clone();
    if m.lms[OUTER].is_none() {
        o.lm_weight = 0.0;
    }
    let pcm = level(pcm);
    if o.beam == 1 {
        return Ok((greedy(m, &pcm, &o)?, vec![]));
    }
    let mut heard = vec![];
    for &by in &o.offsets {
        ensure!(by <= 16000, "decoding: an offset of {by} samples");
        let mut x = vec![0.0; by];
        x.extend(&pcm);
        heard.push(m.encode(&x, o.loops)?);
    }
    let mut tree = Tree::new(m, &o);
    let mut texts: Vec<u32> = vec![];
    for e in &heard {
        for n in tree.beam(e)? {
            if !texts.contains(&n) {
                texts.push(n);
            }
        }
    }
    let mut total = vec![0.0; texts.len()];
    if texts.len() > 1 {
        let rows = Rows::new(&tree, &texts);
        let all: Vec<usize> = (0..texts.len()).collect();
        for e in &heard {
            let mut s = tree.align(e, &rows, &all, MARGIN)?;
            let cut: Vec<usize> = all.iter().copied().filter(|&i| s[i].is_none()).collect();
            if !cut.is_empty() {
                let whole = tree.align(e, &rows, &cut, [f64::INFINITY; 2])?;
                cut.iter().zip(whole).for_each(|(&i, x)| s[i] = x);
            }
            let v = tree.m.classes();
            let z: Vec<f32> = e.ctc.chunks(v).map(log_sum).collect();
            for (i, text) in rows.texts.iter().enumerate() {
                let mut x = s[i].unwrap_or(-1e30);
                if o.ctc_weight != 0.0 {
                    let lp = |t: usize, k: usize| e.ctc[t * v + k] - z[t];
                    x += f64::from(o.ctc_weight) * ctc(e.t, &text.tokens, v - 1, lp);
                }
                total[i] += x / heard.len() as f64;
            }
        }
        for (i, text) in rows.texts.iter().enumerate() {
            if o.lm_weight != 0.0 {
                let mut path = tree.path(texts[i]);
                path.insert(0, ROOT);
                path.pop();
                tree.read(OUTER, &path)?;
                let lp = path.iter().zip(&text.tokens).map(|(&n, &t)| {
                    let lp = tree.next(OUTER, n).expect("read");
                    f64::from(lp[t as usize])
                });
                total[i] += f64::from(o.lm_weight) * lp.sum::<f64>();
            }
            total[i] += f64::from(o.bonus) * text.tokens.len() as f64;
        }
    }
    let best = (1..texts.len()).fold(0, |b, i| if total[i] > total[b] { i } else { b });
    let scored: Scored = texts.iter().map(|&n| tree.tokens(n)).zip(total).collect();
    Ok((scored[best].0.clone(), scored))
}

/// The most likely token in each frame, one after the other.
pub(crate) fn greedy(m: &mut Model, pcm: &[f32], o: &Decoding) -> Result<Vec<u32>> {
    let e = m.encode(pcm, o.loops)?;
    let mut tree = Tree::new(m, o);
    let n = tree.greedy(&e)?;
    Ok(tree.tokens(n))
}

/// Mean square.
pub(crate) fn power(x: &[f32]) -> f64 {
    x.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / x.len().max(1) as f64
}

/// The sound at -20 dBFS, or less where its peaks would pass 0.95; near silence as it is.
fn level(x: &[f32]) -> Vec<f32> {
    let rms = power(x).sqrt();
    if rms <= 0.0 || 20.0 * rms.log10() < -65.0 {
        return x.to_vec();
    }
    let peak = f64::from(x.iter().fold(0.0f32, |p, x| p.max(x.abs())));
    let mut gain = 0.1 / rms;
    if peak * gain > 0.95 {
        gain = 0.95 / peak;
    }
    x.iter().map(|x| x * gain as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctc_adds_up_all_alignments() {
        // three classes, blank last; three frames
        let p = [[0.2, 0.3, 0.5], [0.6, 0.1, 0.3], [0.25, 0.35, 0.4f32]];
        for text in [
            vec![],
            vec![0],
            vec![1],
            vec![0, 1],
            vec![0, 0],
            vec![1, 0, 1],
        ] {
            let mut want = 0.0;
            for i in 0..27 {
                let path = [i / 9, i / 3 % 3, i % 3];
                let mut out = vec![];
                for (t, &k) in path.iter().enumerate() {
                    if k < 2 && (t == 0 || path[t - 1] != k) {
                        out.push(k as u32);
                    }
                }
                if out == text {
                    want += path.iter().zip(p).map(|(&k, p)| p[k]).product::<f32>();
                }
            }
            let got = ctc(3, &text, 2, |t, k| p[t][k].ln()).exp();
            let e = (got - f64::from(want)).abs();
            assert!(e < 1e-7, "{text:?} {got} {want}");
        }
        assert_eq!(ctc(1, &[0, 1], 2, |_, _| 0.0), -1e30);
        assert_eq!(ctc(2, &[0, 0], 2, |_, _| 0.0), -1e30);
    }

    #[test]
    fn levels() {
        let x = [0.01, -0.01, 0.01, -0.01];
        assert!(level(&x).iter().all(|x| (x.abs() - 0.1).abs() < 1e-6));
        let mut x = [0.001; 1000];
        x[7] = -0.5;
        let y = level(&x);
        assert!((y[7] + 0.95).abs() < 1e-6 && (y[0] - 0.0019).abs() < 1e-6);
        assert_eq!(level(&[1e-4; 10]), [1e-4; 10]);
        assert_eq!(level(&[0.0; 3]), [0.0; 3]);
    }
}
