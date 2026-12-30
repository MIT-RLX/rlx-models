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

//! Table structure from word relations (`tsr_rel` and its helpers).
//!
//! A table block's lines are cut into words. Each word gets features (its box
//! in the table, text classes, gaps, the ink of ruling lines around it, and the
//! separator maps of `tsr_split`), a small transformer scores every word pair
//! as same cell / row / column, and [`decode`] groups the words into an HTML
//! table with row and column spans.

use crate::graph::order::PAD_BIAS;
use crate::graph::{self, Compiled, Weights};
use crate::imgproc::{Gray, Interp, resize};
use crate::layout::escape;
use crate::lines::py_round;
use crate::order::{Rect, cluster, median};
use crate::text::{category, is_alpha, is_digit, is_lower, is_space, is_upper, nfkc};
use anyhow::{Context, Result, bail};
use rlx_runtime::Device;
use std::collections::BTreeMap;
use std::path::Path;
use unicode_general_category::GeneralCategory as Gc;

/// Word features: 26 of geometry, text and ink, then 7 ruling-line extents.
const N_FEAT_BASE: usize = 33;
/// Separator-map features; the last one is 1 when they are present.
const N_SPLIT: usize = 8;
/// Text features of the refiner.
const N_REFINE_TEXT: usize = 13;
/// Fourier frequencies per box coordinate.
const N_FREQ: usize = 8;
const N_FOURIER: usize = 4 * 2 * N_FREQ;
/// Compiled word counts are multiples of this.
const WORD_BUCKET: usize = 16;

/// The separator model's text height, longest side, padding and output stride.
const SPLIT_TEXT_PX: f64 = 12.0;
const SPLIT_MAX_SIDE: f64 = 1024.0;
const SPLIT_PAD_TO: usize = 32;
const SPLIT_STRIDE: usize = 2;

/// A word of a table block.
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub bbox: [f64; 4],
    pub text: String,
    /// The line it comes from, its index there and that line's word count.
    pub line: usize,
    pub pos: usize,
    pub n: usize,
}

/// How a cell's columns and rows are found (`meta.json` `tsr_rel_span`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spans {
    /// The bands its words cover by more than half.
    Geometry,
    /// Columns from the same-column relations, rows from geometry.
    Columns,
    /// Both from the relations.
    Both,
}

impl Spans {
    pub fn parse(s: &str) -> Self {
        match s {
            "rel" => Self::Columns,
            "rel2" => Self::Both,
            _ => Self::Geometry,
        }
    }
}

/// A decoded table: cells as `(r0, r1, c0, c1, words)` with inclusive ranges.
#[derive(Debug, PartialEq)]
pub struct Structure {
    pub cells: Vec<(usize, usize, usize, usize, Vec<usize>)>,
    pub n_head: usize,
    pub outside: Vec<usize>,
    pub n_rows: usize,
    pub n_cols: usize,
}

// ── words ───────────────────────────────────────────────────────────────────

/// Words of one line from its word token runs: `(text, character centres)`.
pub fn line_words(line: usize, b: &Rect, runs: &[(String, Vec<f64>)]) -> Vec<Word> {
    let b = b.map(f64::from);
    let h = (b[3] - b[1]).max(1.0);
    let mut out: Vec<Word> = Vec::new();
    for (text, xs) in runs {
        let text = text.trim();
        if text.is_empty() || xs.is_empty() {
            continue;
        }
        let mn = xs.iter().copied().fold(f64::INFINITY, f64::min);
        let mx = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let (mut x0, mut x1) = (b[0].max(mn - 0.35 * h), b[2].min(mx + 0.35 * h));
        if x1 <= x0 {
            (x0, x1) = (mn - 0.3 * h, mx + 0.3 * h);
        }
        out.push(Word {
            bbox: [x0, b[1], x1, b[3]],
            text: text.to_string(),
            line,
            pos: 0,
            n: 0,
        });
    }
    number_words(&mut out);
    out
}

/// Set `pos` and `n` of words that are grouped by line, in order.
fn number_words(words: &mut [Word]) {
    let mut a = 0;
    while a < words.len() {
        let mut z = a;
        while z < words.len() && words[z].line == words[a].line {
            z += 1;
        }
        for (k, w) in words[a..z].iter_mut().enumerate() {
            (w.pos, w.n) = (k, z - a);
        }
        a = z;
    }
}

fn is_punct(c: char) -> bool {
    matches!(
        category(c),
        Gc::ConnectorPunctuation
            | Gc::DashPunctuation
            | Gc::OpenPunctuation
            | Gc::ClosePunctuation
            | Gc::InitialPunctuation
            | Gc::FinalPunctuation
            | Gc::OtherPunctuation
    )
}

fn is_symbol(c: char) -> bool {
    matches!(
        category(c),
        Gc::MathSymbol | Gc::CurrencySymbol | Gc::ModifierSymbol | Gc::OtherSymbol
    )
}

/// 0/1 ink of a page region with its integral image.
struct Ink {
    w: usize,
    h: usize,
    ox: i64,
    oy: i64,
    px: Vec<bool>,
    sum: Vec<i64>,
}

impl Ink {
    fn new(gray: &Gray, x0: i64, y0: i64, x1: i64, y1: i64) -> Self {
        let (w, h) = ((x1 - x0) as usize, (y1 - y0) as usize);
        let mut px = vec![false; w * h];
        let mut sum = vec![0i64; (w + 1) * (h + 1)];
        for y in 0..h {
            let row = &gray.row(y0 as usize + y)[x0 as usize..x1 as usize];
            let mut acc = 0;
            for x in 0..w {
                px[y * w + x] = row[x] < 128;
                acc += i64::from(row[x] < 128);
                sum[(y + 1) * (w + 1) + x + 1] = sum[y * (w + 1) + x + 1] + acc;
            }
        }
        Self {
            w,
            h,
            ox: x0,
            oy: y0,
            px,
            sum,
        }
    }

    /// Ink share of a page rectangle.
    fn share(&self, x0: f32, y0: f32, x1: f32, y1: f32) -> f32 {
        let cx = |v: f32| (v as i64).clamp(0, self.w as i64);
        let cy = |v: f32| (v as i64).clamp(0, self.h as i64);
        let (ox, oy) = (self.ox as f32, self.oy as f32);
        let (c0, c1) = (cx((x0 - ox).floor()), cx((x1 - ox).ceil()));
        let (r0, r1) = (cy((y0 - oy).floor()), cy((y1 - oy).ceil()));
        let area = (c1 - c0) * (r1 - r0);
        if area <= 0 {
            return 0.0;
        }
        let at = |r: i64, c: i64| self.sum[r as usize * (self.w + 1) + c as usize];
        ((at(r1, c1) - at(r0, c1) - at(r1, c0) + at(r0, c0)) as f64 / area as f64) as f32
    }

    /// The horizontal rule in page rows `[y0, y1)` that covers at least 70% of
    /// `[x0, x1)`: the left and right end of its ink run.
    fn rule(&self, x0: f32, x1: f32, y0: f32, y1: f32) -> Option<(f64, f64)> {
        let (w, h) = (self.w as i64, self.h as i64);
        let r0 = (y0 as i64 - self.oy).max(0);
        let r1 = (y1.ceil() as i64 - self.oy).min(h);
        let c0 = (x0 as i64 - self.ox).max(0);
        let c1 = (x1.ceil() as i64 - self.ox).min(w);
        if r1 <= r0 || c1 - c0 < 2 {
            return None;
        }
        let row = |r: i64| &self.px[(r * w) as usize..((r + 1) * w) as usize];
        let count = |r: i64| {
            row(r)[c0 as usize..c1 as usize]
                .iter()
                .filter(|&&v| v)
                .count()
        };
        let (mut best, mut n) = (r0, count(r0));
        for r in r0 + 1..r1 {
            let c = count(r);
            if c > n {
                (best, n) = (r, c);
            }
        }
        if (n as f64 / (c1 - c0) as f64) < 0.7 {
            return None;
        }
        // Three rows: a rule can be thin or slanted.
        let band = (best - 1).max(0)..(best + 2).min(h);
        let on = |x: i64| band.clone().any(|r| row(r)[x as usize]);
        let mid = (c0 + c1) / 2;
        if !on(mid) {
            return None;
        }
        let (mut a, mut b) = (mid, mid + 1);
        while a > 0 && on(a - 1) {
            a -= 1;
        }
        while b < w && on(b) {
            b += 1;
        }
        Some(((a + self.ox) as f64, (b + self.ox) as f64))
    }
}

fn hull(boxes: &[Rect]) -> Rect {
    let idx: Vec<usize> = (0..boxes.len()).collect();
    crate::layout::union(boxes, &idx)
}

/// `[N, 33]` features of a table's words on the page `gray`.
fn word_features(words: &[Word], boxes: &[Rect], gray: &Gray) -> Vec<f32> {
    let f = N_FEAT_BASE;
    let mut out = vec![0f32; words.len() * f];
    if words.is_empty() {
        return out;
    }
    let hs: Vec<f32> = boxes.iter().map(|b| (b[3] - b[1]).max(1.0)).collect();
    let hm = median(boxes.iter().map(|b| b[3] - b[1]));
    let [tx0, ty0, tx1, ty1] = hull(boxes);
    let (tw, th) = ((tx1 - tx0).max(1.0), (ty1 - ty0).max(1.0));
    for (i, (w, b)) in words.iter().zip(boxes).enumerate() {
        let r = &mut out[i * f..(i + 1) * f];
        r[0] = (b[0] - tx0) / tw;
        r[1] = (b[1] - ty0) / th;
        r[2] = (b[2] - tx0) / tw;
        r[3] = (b[3] - ty0) / th;
        r[4] = (b[0] - tx0) / hm / 50.0;
        r[5] = (b[1] - ty0) / hm / 50.0;
        r[6] = (b[2] - b[0]) / hm / 20.0;
        r[7] = hs[i] / hm;
        let chars: Vec<char> = w.text.chars().collect();
        r[8] = ((chars.len() as f64).ln_1p() / 4.0) as f32;
        let n = chars.len().max(1) as f32;
        let share = |p: fn(char) -> bool| chars.iter().filter(|&&c| p(c)).count() as f32 / n;
        r[9] = share(is_digit);
        r[10] = share(is_alpha);
        r[11] = share(is_upper);
        r[12] = share(is_punct);
        r[13] = share(is_symbol);
        r[14] = f32::from(chars.first().is_some_and(|&c| is_digit(c)));
        r[15] = f32::from(w.text.ends_with(':'));
        r[16] = (w.pos as f64 / w.n.saturating_sub(1).max(1) as f64) as f32;
        r[17] = f32::from(w.pos == 0);
        r[18] = f32::from(w.pos + 1 == w.n);
        let gap = |a: &Rect, c: &Rect| ((c[0] - a[2]) / hs[i]).min(10.0) / 10.0;
        r[19] = if w.pos > 0 {
            gap(&boxes[i - 1], b)
        } else {
            1.0
        };
        r[20] = if w.pos + 1 < w.n {
            gap(b, &boxes[i + 1])
        } else {
            1.0
        };
        r[25] = f32::from(chars.iter().any(|&c| c as u32 > 0x2E7F));
    }
    // Ink in thin strips just outside each word: ruling lines, cell borders.
    let m = f64::from(hs.iter().copied().fold(0.0, f32::max));
    let [bx0, by0, bx1, by1] = [tx0, ty0, tx1, ty1].map(f64::from);
    let (ox, oy) = (((bx0 - m) as i64).max(0), ((by0 - m) as i64).max(0));
    let ex = ((bx1 + m).ceil() as i64).min(gray.width as i64);
    let ey = ((by1 + m).ceil() as i64).min(gray.height as i64);
    if ex <= ox || ey <= oy {
        return out;
    }
    let ink = Ink::new(gray, ox, oy, ex, ey);
    for (i, &[x0, y0, x1, y1]) in boxes.iter().enumerate() {
        let h = hs[i];
        let r = &mut out[i * f..(i + 1) * f];
        r[21] = ink.share(x0, y0 - 0.45 * h, x1, y0 - 0.1 * h);
        r[22] = ink.share(x0, y1 + 0.1 * h, x1, y1 + 0.45 * h);
        r[23] = ink.share(x0 - 0.5 * h, y0, x0 - 0.1 * h, y1);
        r[24] = ink.share(x1 + 0.1 * h, y0, x1 + 0.5 * h, y1);
        r[32] = 1.0;
        // A rule under (over) the word, and how far it reaches past it.
        let bands = [(y1 + 0.05 * h, y1 + 0.8 * h), (y0 - 0.8 * h, y0 - 0.05 * h)];
        for (k, (lo, hi)) in bands.into_iter().enumerate() {
            if let Some((a, b)) = ink.rule(x0, x1, lo, hi) {
                let tw = f64::from(tw);
                r[26 + 3 * k] = 1.0;
                r[27 + 3 * k] = ((f64::from(x0) - a) / tw).min(1.0) as f32;
                r[28 + 3 * k] = ((b - f64::from(x1)) / tw).min(1.0) as f32;
            }
        }
    }
    out
}

// ── separator maps ──────────────────────────────────────────────────────────

/// Row separator, column separator and header probabilities of a table crop.
struct SplitMaps {
    /// Row and header maps `[h, w]`, the column map transposed `[w, h]`, each as
    /// running sums along its last axis with a leading 0.
    row: RunSums,
    col: RunSums,
    head: RunSums,
    /// Map pixels per page pixel, and the crop's origin on the page.
    scale: f32,
    ox: f32,
    oy: f32,
}

struct RunSums {
    h: usize,
    w: usize,
    cs: Vec<f32>,
}

impl RunSums {
    fn new(h: usize, w: usize, at: impl Fn(usize, usize) -> f32) -> Self {
        let mut cs = vec![0f32; h * (w + 1)];
        for y in 0..h {
            let mut acc = 0f32;
            for x in 0..w {
                acc += at(y, x);
                cs[y * (w + 1) + x + 1] = acc;
            }
        }
        Self { h, w, cs }
    }

    /// The highest mean over columns `[lo, hi)` on any of 8 rows spread over `[a, b]`.
    fn band(&self, a: f32, b: f32, lo: f32, hi: f32) -> f32 {
        const K: usize = 8;
        let w = self.w as i64;
        let c0 = (lo.floor() as i64).clamp(0, w);
        let c1 = (hi.ceil() as i64).clamp(0, w).max((c0 + 1).min(w));
        if c1 <= c0 {
            return 0.0;
        }
        let mut best = f64::NEG_INFINITY;
        for t in 0..K {
            let r = (a + (b - a) * ((t as f32 + 0.5) / K as f32)).floor();
            let v = if r >= 0.0 && r < self.h as f32 {
                let row = r as usize * (self.w + 1);
                let d = self.cs[row + c1 as usize] - self.cs[row + c0 as usize];
                f64::from(d) / (c1 - c0) as f64
            } else {
                0.0
            };
            best = best.max(v);
        }
        best as f32
    }
}

fn split_maps(net: &Compiled, gray: &Gray, bbox: &Rect, line_h: f32) -> Result<Option<SplitMaps>> {
    let m = 1.5 * line_h;
    let (x0, y0) = (((bbox[0] - m) as i64).max(0), ((bbox[1] - m) as i64).max(0));
    let x1 = ((bbox[2] + m).ceil() as i64).min(gray.width as i64);
    let y1 = ((bbox[3] + m).ceil() as i64).min(gray.height as i64);
    if x1 <= x0 || y1 <= y0 {
        return Ok(None);
    }
    let crop = gray.crop(x0 as usize, y0 as usize, x1 as usize, y1 as usize);
    let side = crop.width.max(crop.height) as f64;
    let mut s = SPLIT_TEXT_PX / f64::from(line_h).max(1.0);
    if side * s > SPLIT_MAX_SIDE {
        s = SPLIT_MAX_SIDE / side;
    }
    let nh = (py_round(crop.height as f64 * s) as usize).max(1);
    let nw = (py_round(crop.width as f64 * s) as usize).max(1);
    if nh.min(nw) < 16 {
        return Ok(None);
    }
    let interp = if s < 1.0 {
        Interp::Area
    } else {
        Interp::Linear
    };
    let small = resize(&crop, nw, nh, interp);
    let ph = nh.div_ceil(SPLIT_PAD_TO) * SPLIT_PAD_TO;
    let pw = nw.div_ceil(SPLIT_PAD_TO) * SPLIT_PAD_TO;
    let mut x = vec![0f32; ph * pw];
    for y in 0..nh {
        for (o, &v) in x[y * pw..y * pw + nw].iter_mut().zip(small.row(y)) {
            *o = 1.0 - f32::from(v) / 255.0;
        }
    }
    let out = net.run(&[ph, pw], &[("x", &x)])?.swap_remove(0);
    let (oh, ow) = (ph / SPLIT_STRIDE, pw / SPLIT_STRIDE);
    let (vh, vw) = (nh.div_ceil(SPLIT_STRIDE), nw.div_ceil(SPLIT_STRIDE));
    let p = |c: usize, y: usize, x: usize| 1.0 / (1.0 + (-out[(c * oh + y) * ow + x]).exp());
    Ok(Some(SplitMaps {
        row: RunSums::new(vh, vw, |y, x| p(0, y, x)),
        col: RunSums::new(vw, vh, |x, y| p(1, y, x)),
        head: RunSums::new(vh, vw, |y, x| p(2, y, x)),
        scale: (s / SPLIT_STRIDE as f64) as f32,
        ox: x0 as f32,
        oy: y0 as f32,
    }))
}

/// Separator features of one word box: a row separator just below / above it,
/// a column separator just left / right, one through it, its header probability.
fn split_features(b: &Rect, m: &SplitMaps) -> [f32; N_SPLIT] {
    let (x0, x1) = ((b[0] - m.ox) * m.scale, (b[2] - m.ox) * m.scale);
    let (y0, y1) = ((b[1] - m.oy) * m.scale, (b[3] - m.oy) * m.scale);
    let h = (y1 - y0).max(1.0);
    [
        m.row.band(y1 - 0.1 * h, y1 + 0.8 * h, x0, x1),
        m.row.band(y0 - 0.8 * h, y0 + 0.1 * h, x0, x1),
        m.col.band(x0 - 2.0 * h, x0 + 0.1 * h, y0, y1),
        m.col.band(x1 - 0.1 * h, x1 + 2.0 * h, y0, y1),
        m.row.band(y0 + 0.3 * h, y1 - 0.3 * h, x0, x1),
        m.col.band(x0 + 0.2 * h, x1 - 0.2 * h, y0, y1),
        m.head.band(y0, y1, x0, x1),
        1.0,
    ]
}

// ── model inputs ────────────────────────────────────────────────────────────

/// Word boxes in median line heights from the table's top-left word corner.
pub fn norm_boxes(boxes: &[Rect]) -> Vec<Rect> {
    let hm = median(boxes.iter().map(|b| b[3] - b[1])).max(1.0);
    let [ox, oy, _, _] = hull(boxes);
    boxes
        .iter()
        .map(|b| {
            [
                (b[0] - ox) / hm,
                (b[1] - oy) / hm,
                (b[2] - ox) / hm,
                (b[3] - oy) / hm,
            ]
        })
        .collect()
}

/// Sines then cosines of each coordinate at the model's frequencies.
fn fourier(b: &Rect, freq: &[f32]) -> Vec<f32> {
    b.iter()
        .flat_map(|&v| {
            let sin = freq.iter().map(move |&f| (v * f).sin());
            sin.chain(freq.iter().map(move |&f| (v * f).cos()))
        })
        .collect()
}

/// Pairwise geometry: centre distances, overlaps, and whether centres align.
fn pair_geometry(a: &Rect, b: &Rect) -> [f32; graph::tsr::N_GEO] {
    let dx = ((a[0] + a[2]) / 2.0 - (b[0] + b[2]) / 2.0).abs();
    let dy = ((a[1] + a[3]) / 2.0 - (b[1] + b[3]) / 2.0).abs();
    let ox = a[2].min(b[2]) - a[0].max(b[0]);
    let oy = a[3].min(b[3]) - a[1].max(b[1]);
    [
        dx.min(50.0) / 10.0,
        dy.min(50.0) / 10.0,
        ox.clamp(-10.0, 10.0) / 5.0,
        oy.clamp(-10.0, 10.0) / 5.0,
        f32::from(dx < 1.0),
        f32::from(dy < 0.5),
    ]
}

/// CRC-32 (IEEE), as `zlib.crc32`.
fn crc32(data: &[u8]) -> u32 {
    !data.iter().fold(!0u32, |mut c, &b| {
        c ^= u32::from(b);
        for _ in 0..8 {
            c = if c & 1 == 1 {
                (c >> 1) ^ 0xEDB8_8320
            } else {
                c >> 1
            };
        }
        c
    })
}

/// A lower-case letter of the Latin script (after NFKC).
fn is_latin(c: char) -> bool {
    matches!(c as u32,
        0x61..=0x7A | 0xDF..=0x2AF | 0x1D00..=0x1D25 | 0x1D6B..=0x1D77 | 0x1D79..=0x1D9A
        | 0x1E00..=0x1EFF | 0x2184 | 0x2C60..=0x2C7F | 0xA722..=0xA787 | 0xA78B..=0xA7FF
        | 0xAB30..=0xAB5A | 0xAB60..=0xAB64 | 0xAB66..=0xAB68 | 0x1DF00..=0x1DF2A)
}

/// The word's embedding row: a hash of its lower-case text with every digit
/// as 0; row 0 for a word with a letter outside the Latin script.
pub fn word_id(text: &str, n_vocab: usize) -> usize {
    let s: String = nfkc(text)
        .to_lowercase()
        .chars()
        .map(|c| {
            if category(c) == Gc::DecimalNumber {
                '0'
            } else {
                c
            }
        })
        .collect();
    if s.chars().any(|c| is_alpha(c) && !is_latin(c)) {
        return 0;
    }
    crc32(s.as_bytes()) as usize % (n_vocab - 1) + 1
}

/// `^[(\[]?[-+−–]?[$€£¥]?[(\[]?\d[\d,.\s]*[%)\]]*\*{0,3}$`
fn is_number(s: &[char]) -> bool {
    let is_d = |c: char| category(c) == Gc::DecimalNumber;
    let mut i = 0;
    for set in ["([", "-+−–", "$€£¥", "(["] {
        if s.get(i).is_some_and(|c| set.contains(*c)) {
            i += 1;
        }
    }
    if !s.get(i).is_some_and(|&c| is_d(c)) {
        return false;
    }
    while s
        .get(i)
        .is_some_and(|&c| is_d(c) || c == ',' || c == '.' || is_space(c))
    {
        i += 1;
    }
    while s.get(i).is_some_and(|c| "%)]".contains(*c)) {
        i += 1;
    }
    let stars = s[i..].iter().take_while(|&&c| c == '*').count();
    stars <= 3 && i + stars == s.len()
}

/// What a word's text looks like, for the refiner: digits, letters, case, marks.
pub fn refine_text_features(text: &str) -> [f32; N_REFINE_TEXT] {
    let mut o = [0f32; N_REFINE_TEXT];
    let s: Vec<char> = nfkc(text).trim().chars().collect();
    if s.is_empty() {
        return o;
    }
    let n = s.len() as f64;
    let digits = s.iter().filter(|&&c| is_digit(c)).count();
    let letters: Vec<char> = s.iter().copied().filter(|&c| is_alpha(c)).collect();
    let any = |set: &str| f32::from(s.iter().any(|c| set.contains(*c)));
    let low: String = s.iter().collect::<String>().to_lowercase();
    o[0] = f32::from(digits > 0);
    o[1] = (digits as f64 / n) as f32;
    o[2] = (letters.len() as f64 / n) as f32;
    o[3] = f32::from(is_number(&s));
    o[4] = f32::from(letters.first().is_some_and(|&c| is_upper(c)));
    o[5] = f32::from(letters.len() >= 2 && letters.iter().all(|&c| is_upper(c)));
    o[6] = (n.ln_1p() / 3.0) as f32;
    o[7] = f32::from(s.last() == Some(&':'));
    o[8] = any("%");
    o[9] = any("$€£¥");
    o[10] = any("()[]");
    o[11] = f32::from(
        [
            "-", "–", "—", "−", "n/a", "na", "nd", "n.a.", "nr", "…", "...", "·",
        ]
        .contains(&low.as_str()),
    );
    let mark = match s.as_slice() {
        [c] => "*†‡§¶#".contains(*c) || (is_alpha(*c) && is_lower(*c)),
        ['*', '*'] | ['*', '*', '*'] => true,
        _ => false,
    };
    o[12] = f32::from(mark);
    o
}

// ── the model ───────────────────────────────────────────────────────────────

/// The table networks of a release.
pub struct TableReader {
    rel: Compiled,
    split: Option<Compiled>,
    refine: Option<Compiled>,
    spans: Spans,
    /// Word features the relation model takes.
    n_feat: usize,
}

/// Relation logits `[3, N, N]` and tag logits `[N, 2]` of one table's words.
pub struct Relations {
    pub pair: Vec<f32>,
    pub tags: Vec<f32>,
}

impl TableReader {
    /// `None` when the model folder has no relation model.
    pub fn load(dir: &Path, spans: Spans, device: Device) -> Result<Option<Self>> {
        let net = |name: &str| -> Result<Option<Weights>> {
            let p = dir.join(format!("{name}.safetensors"));
            p.exists().then(|| Weights::load(&p)).transpose()
        };
        let Some(rel) = net("tsr_rel")? else {
            return Ok(None);
        };
        if rel.get("m.four.freq")?.0.len() != N_FREQ {
            bail!("tsr_rel: expected {N_FREQ} box frequencies");
        }
        let n_feat = rel.shape("m.inp.0.weight")?[0]
            .checked_sub(N_FOURIER)
            .context("tsr_rel: input narrower than its box features")?;
        if n_feat > N_FEAT_BASE + N_SPLIT {
            bail!("tsr_rel takes {n_feat} word features");
        }
        Ok(Some(Self {
            rel: Compiled::new(rel, device, |w, k| graph::tsr::build_rel(w, k[0])),
            split: net("tsr_split")?
                .map(|w| Compiled::new(w, device, |w, k| graph::det::build_split(w, k[0], k[1]))),
            refine: net("tsr_refine")?
                .map(|w| Compiled::new(w, device, |w, k| graph::tsr::build_refine(w, k[0]))),
            spans,
            n_feat,
        }))
    }

    /// `[N, n_feat]` features of the words the relation model reads.
    pub fn features(&self, words: &[Word], boxes: &[Rect], gray: &Gray) -> Result<Vec<f32>> {
        let base = word_features(words, boxes, gray);
        let maps = match &self.split {
            Some(net) if self.n_feat > N_FEAT_BASE => {
                let line_h = median(boxes.iter().map(|b| b[3] - b[1]));
                split_maps(net, gray, &hull(boxes), line_h)?
            }
            _ => None,
        };
        let mut out = Vec::with_capacity(words.len() * self.n_feat);
        for (r, b) in base.as_chunks::<N_FEAT_BASE>().0.iter().zip(boxes) {
            let split = maps
                .as_ref()
                .map_or([0.0; N_SPLIT], |m| split_features(b, m));
            out.extend(r.iter().chain(&split).take(self.n_feat));
        }
        Ok(out)
    }

    /// Run the relation model, then the refiner of its tags.
    pub fn relations(&self, texts: &[&str], boxes: &[Rect], feat: &[f32]) -> Result<Relations> {
        let n = boxes.len();
        let np = n.div_ceil(WORD_BUCKET) * WORD_BUCKET;
        let w = self.rel.weights();
        let nb = norm_boxes(boxes);
        let (freq, _) = w.get("m.four.freq")?;
        let four: Vec<Vec<f32>> = nb.iter().map(|b| fourier(b, freq)).collect();
        let (emb, es) = w.get("m.wemb.weight")?;
        let (n_vocab, d) = (es[0], es[1]);
        let rows = |i: usize| &feat[i * self.n_feat..(i + 1) * self.n_feat];

        let mut x = Vec::with_capacity(np * (self.n_feat + N_FOURIER));
        let mut wemb = Vec::with_capacity(np * d);
        for i in 0..n {
            x.extend_from_slice(rows(i));
            x.extend_from_slice(&four[i]);
            let id = word_id(texts[i], n_vocab);
            wemb.extend_from_slice(&emb[id * d..(id + 1) * d]);
        }
        x.resize(np * (self.n_feat + N_FOURIER), 0.0);
        wemb.resize(np * d, 0.0);
        const G: usize = graph::tsr::N_GEO;
        let mut geo = vec![0f32; np * np * G];
        for i in 0..n {
            for j in 0..n {
                let at = (i * np + j) * G;
                geo[at..at + G].copy_from_slice(&pair_geometry(&nb[i], &nb[j]));
            }
        }
        let mut bias = vec![0f32; np];
        bias[n..].fill(PAD_BIAS);
        let outs = self.rel.run(
            &[np],
            &[
                ("x", &x),
                ("wemb", &wemb),
                ("geo", &geo),
                ("key_bias", &bias),
            ],
        )?;
        const P: usize = graph::tsr::PLANES;
        let mut pair = Vec::with_capacity(P * n * n);
        for i in (0..P).flat_map(|p| (0..n).map(move |i| p * np + i)) {
            pair.extend_from_slice(&outs[0][i * np..i * np + n]);
        }
        let mut tags = outs[1][..n * 2].to_vec();

        if let Some(net) = &self.refine {
            let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
            let mut x = Vec::new();
            for i in 0..n {
                let t = &tags[i * 2..i * 2 + 2];
                x.extend_from_slice(t);
                x.extend(t.iter().map(|&v| sig(v)));
                x.extend_from_slice(&four[i]);
                x.extend_from_slice(rows(i));
                x.extend(refine_text_features(texts[i]));
            }
            x.resize(x.len() / n * np, 0.0);
            let (mut rel, mut deg) = (vec![0f32; P * np * np], vec![0f32; np * P]);
            for p in 0..P {
                for i in 0..n {
                    let row = &mut rel[(p * np + i) * np..(p * np + i) * np + n];
                    for (j, v) in row.iter_mut().enumerate().filter(|(j, _)| *j != i) {
                        *v = sig(pair[(p * n + i) * n + j]);
                    }
                    let s: f32 = row.iter().sum();
                    row.iter_mut().for_each(|v| *v /= s + 1.0);
                    deg[i * P + p] = (1.0 + s).ln();
                }
            }
            let d = net.run(&[np], &[("x", &x), ("rel", &rel), ("deg", &deg)])?;
            for (t, d) in tags.iter_mut().zip(&d[0]) {
                *t += d;
            }
        }
        Ok(Relations { pair, tags })
    }

    /// HTML of one table block, or `None` when it has too few words, rows or
    /// columns. `mirror`: a right-to-left page (columns from the right).
    pub fn read(&self, gray: &Gray, mut words: Vec<Word>, mirror: bool) -> Result<Option<String>> {
        if words.len() < 2 {
            return Ok(None);
        }
        let flipped;
        let mut gray = gray;
        if mirror {
            let w = gray.width as f64;
            for t in &mut words {
                let [x0, y0, x1, y1] = t.bbox;
                t.bbox = [w - x1, y0, w - x0, y1];
            }
            words.sort_by(|a, b| a.line.cmp(&b.line).then(a.bbox[0].total_cmp(&b.bbox[0])));
            number_words(&mut words);
            let mut g = gray.clone();
            g.data
                .chunks_exact_mut(gray.width)
                .for_each(<[u8]>::reverse);
            flipped = g;
            gray = &flipped;
        }
        let boxes: Vec<Rect> = words.iter().map(|w| w.bbox.map(|v| v as f32)).collect();
        let texts: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
        let feat = self.features(&words, &boxes, gray)?;
        let r = self.relations(&texts, &boxes, &feat)?;
        Ok(decode(&r, &boxes, &texts, self.spans).and_then(|s| html(&s, &words)))
    }
}

// ── structure ───────────────────────────────────────────────────────────────

/// [`cluster`] on each connected component of the positive pairs: groups with
/// no positive pair between them never merge.
fn cluster_sparse(l: &[f32], n: usize) -> Vec<Vec<usize>> {
    let mut root: Vec<usize> = (0..n).collect();
    fn find(root: &mut [usize], mut i: usize) -> usize {
        while root[i] != i {
            root[i] = root[root[i]];
            i = root[i];
        }
        i
    }
    for i in 0..n {
        for j in i + 1..n {
            if l[i * n + j] > 0.0 {
                let (a, b) = (find(&mut root, i), find(&mut root, j));
                root[a.max(b)] = a.min(b);
            }
        }
    }
    let mut comps: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..n {
        comps.entry(find(&mut root, i)).or_default().push(i);
    }
    let mut out = Vec::new();
    for m in comps.into_values() {
        if m.len() <= 2 {
            out.push(m);
            continue;
        }
        let sub: Vec<f32> = m
            .iter()
            .flat_map(|&i| m.iter().map(move |&j| l[i * n + j]))
            .collect();
        let groups = cluster(&sub, m.len());
        out.extend(
            groups
                .into_iter()
                .map(|g| g.into_iter().map(|k| m[k]).collect()),
        );
    }
    out
}

/// Mean logit between every two groups of words (0 on the diagonal).
fn mean_logit(l: &[f32], n: usize, groups: &[Vec<usize>]) -> Vec<f32> {
    let m = groups.len();
    let mut out = vec![0f32; m * m];
    for (a, p) in groups.iter().enumerate() {
        for (b, q) in groups.iter().enumerate().filter(|(b, _)| *b != a) {
            let s: f64 = p
                .iter()
                .flat_map(|&i| q.iter().map(move |&j| f64::from(l[i * n + j])))
                .sum();
            out[a * m + b] = (s / (p.len() * q.len()) as f64) as f32;
        }
    }
    out
}

/// Cells, rows and columns from the relation logits.
pub fn decode(r: &Relations, boxes: &[Rect], texts: &[&str], spans: Spans) -> Option<Structure> {
    let n = boxes.len();
    let (head, out_tag) = (|i: usize| r.tags[i * 2], |i: usize| r.tags[i * 2 + 1]);
    let plane = |k: usize| &r.pair[k * n * n..(k + 1) * n * n];
    let (outside, keep): (Vec<usize>, Vec<usize>) = (0..n).partition(|&i| out_tag(i) > 0.0);
    if keep.len() < 2 {
        return None;
    }
    let same_cell: Vec<f32> = keep
        .iter()
        .flat_map(|&i| keep.iter().map(move |&j| plane(0)[i * n + j]))
        .collect();
    let cells: Vec<Vec<usize>> = cluster_sparse(&same_cell, keep.len())
        .into_iter()
        .map(|c| c.into_iter().map(|k| keep[k]).collect())
        .collect();
    let m = cells.len();
    let cb: Vec<Rect> = cells
        .iter()
        .map(|c| crate::layout::union(boxes, c))
        .collect();

    /// Rows (`axis` 1) or columns (0): the groups in page order, each cell's
    /// group, each group's median extent, and the cell-to-cell mean logits.
    struct Axis {
        groups: Vec<Vec<usize>>,
        of: Vec<usize>,
        bands: Vec<(f32, f32)>,
        ml: Vec<f32>,
    }
    let axis = |k: usize, a: usize| -> Axis {
        let ml = mean_logit(plane(k), n, &cells);
        let mut groups = cluster_sparse(&ml, m);
        let mid = |g: &[usize]| median(g.iter().map(|&c| (cb[c][a] + cb[c][a + 2]) / 2.0));
        groups.sort_by(|p, q| mid(p).total_cmp(&mid(q)));
        let mut of = vec![0; m];
        for (r, g) in groups.iter().enumerate() {
            g.iter().for_each(|&c| of[c] = r);
        }
        let bands = groups
            .iter()
            .map(|g| {
                (
                    median(g.iter().map(|&c| cb[c][a])),
                    median(g.iter().map(|&c| cb[c][a + 2])),
                )
            })
            .collect();
        Axis {
            groups,
            of,
            bands,
            ml,
        }
    };
    let (rows, cols) = (axis(1, 1), axis(2, 0));
    // Bands the cell covers over half of, always with its own.
    let by_extent = |x: &Axis, a: usize, c: usize| -> (usize, usize) {
        let (lo, hi) = (cb[c][a], cb[c][a + 2]);
        let hit = |&(p, q): &(f32, f32)| hi.min(q) - lo.max(p) > 0.5 * (q - p);
        let own = x.of[c];
        let first = x.bands.iter().position(hit).unwrap_or(own);
        let last = x.bands.iter().rposition(hit).unwrap_or(own);
        (first.min(own), last.max(own))
    };
    // The run of groups around its own with a positive mean logit.
    let by_relation = |x: &Axis, c: usize| -> (usize, usize) {
        let on = |g: usize| {
            let g = &x.groups[g];
            g.iter().map(|&k| x.ml[c * m + k]).sum::<f32>() / g.len() as f32 > 0.0
        };
        let (mut lo, mut hi) = (x.of[c], x.of[c]);
        while lo > 0 && on(lo - 1) {
            lo -= 1;
        }
        while hi + 1 < x.groups.len() && on(hi + 1) {
            hi += 1;
        }
        (lo, hi)
    };
    let (n_rows, n_cols) = (rows.groups.len(), cols.groups.len());
    let mut out: Vec<(usize, usize, usize, usize, Vec<usize>)> = (0..m)
        .map(|c| {
            let (r0, r1) = if spans == Spans::Both {
                by_relation(&rows, c)
            } else {
                by_extent(&rows, 1, c)
            };
            let (c0, c1) = if spans == Spans::Geometry {
                by_extent(&cols, 0, c)
            } else {
                by_relation(&cols, c)
            };
            (r0, r1, c0, c1, cells[c].clone())
        })
        .collect();
    let mut heads = vec![0f32; n_rows];
    for (r0, _, _, _, ws) in &out {
        let v = ws.iter().map(|&i| head(i)).sum::<f32>() / ws.len() as f32;
        heads[*r0] = heads[*r0].max(v);
    }
    let n_head = heads[..n_rows - 1].iter().take_while(|&&v| v > 0.0).count();
    // A body row with one cell of words away from the first column (a unit row,
    // a section title) spans the table.
    let mut in_row: Vec<Vec<usize>> = vec![Vec::new(); n_rows];
    for (k, c) in out.iter().enumerate() {
        (c.0..=c.1).for_each(|r| in_row[r].push(k));
    }
    for ks in &in_row[n_head..] {
        let &[k] = ks.as_slice() else { continue };
        let c = &mut out[k];
        let words = c.4.iter().any(|&i| texts[i].chars().any(is_alpha));
        if n_cols >= 3 && c.0 == c.1 && c.2 > 0 && words {
            (c.2, c.3) = (0, n_cols - 1);
        }
    }
    Some(Structure {
        cells: out,
        n_head,
        outside,
        n_rows,
        n_cols,
    })
}

/// Drop space-separated dot leaders at the end of a cell: `(\s+[.·…]+)+$`.
fn strip_leaders(t: &str) -> &str {
    let mut end = t.len();
    loop {
        let head = &t[..end];
        let dots = head.trim_end_matches(['.', '·', '…']);
        let cut = dots.trim_end_matches(is_space);
        if dots.len() == head.len() || cut.len() == dots.len() {
            return if end == 0 { t } else { head };
        }
        end = cut.len();
    }
}

/// HTML of a decoded table; words outside it come before it as text.
pub fn html(s: &Structure, words: &[Word]) -> Option<String> {
    let (rows, cols) = (s.n_rows, s.n_cols);
    if rows < 2 && cols < 2 {
        return None;
    }
    struct Anchor {
        at: (usize, usize),
        span: (usize, usize),
        words: Vec<usize>,
    }
    let mut occ: Vec<Option<usize>> = vec![None; rows * cols];
    let mut anchors: Vec<Anchor> = Vec::new();
    for (r0, r1, c0, c1, ws) in &s.cells {
        let (r0, mut r1, c0, mut c1) = (*r0, *r1, *c0, *c1);
        let slots = |r1: usize, c1: usize| {
            (r0..=r1).flat_map(move |r| (c0..=c1).map(move |c| r * cols + c))
        };
        if slots(r1, c1).any(|i| occ[i].is_some()) {
            // Overlapping spans: the cell keeps its own slot only.
            (r1, c1) = (r0, c0);
            if let Some(k) = occ[r0 * cols + c0] {
                anchors[k].words.extend(ws);
                continue;
            }
        }
        for i in slots(r1, c1) {
            occ[i] = Some(anchors.len());
        }
        anchors.push(Anchor {
            at: (r0, c0),
            span: (r1 - r0 + 1, c1 - c0 + 1),
            words: ws.clone(),
        });
    }
    let text = |ws: &[usize]| -> String {
        let mut ws = ws.to_vec();
        ws.sort_by(|&a, &b| {
            let (a, b) = (&words[a], &words[b]);
            a.line.cmp(&b.line).then(a.bbox[0].total_cmp(&b.bbox[0]))
        });
        let t: Vec<&str> = ws.iter().map(|&i| words[i].text.as_str()).collect();
        strip_leaders(&t.join(" ")).to_string()
    };
    let mut out = String::from("<table>\n");
    for r in 0..rows {
        let tag = if r < s.n_head { "th" } else { "td" };
        out.push_str("<tr>");
        for c in 0..cols {
            let Some(k) = occ[r * cols + c] else {
                out.push_str(&format!("<{tag}></{tag}>"));
                continue;
            };
            let a = &anchors[k];
            if a.at != (r, c) {
                continue;
            }
            out.push_str(&format!("<{tag}"));
            for (name, n) in [("rowspan", a.span.0), ("colspan", a.span.1)] {
                if n > 1 {
                    out.push_str(&format!(" {name}=\"{n}\""));
                }
            }
            out.push_str(&format!(">{}</{tag}>", escape(&text(&a.words))));
        }
        out.push_str("</tr>\n");
    }
    out.push_str("</table>");
    let pre = text(&s.outside);
    Some(if pre.is_empty() {
        out
    } else {
        format!("{pre}\n\n{out}")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hashes_like_zlib() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(word_id("2019", 4096), word_id("3587", 4096));
        assert_eq!(word_id("Total", 4096), word_id("TOTAL", 4096));
        assert_eq!(word_id("итог", 4096), 0);
        assert_ne!(word_id("été", 4096), 0);
    }

    #[test]
    fn numbers() {
        for t in ["12", "(1,234)", "-$5.0%", "3.1***", "[7]"] {
            assert!(is_number(&t.chars().collect::<Vec<_>>()), "{t}");
        }
        for t in ["", "a1", "1a", "3****", "%"] {
            assert!(!is_number(&t.chars().collect::<Vec<_>>()), "{t}");
        }
    }

    #[test]
    fn leaders() {
        assert_eq!(strip_leaders("Total . . ..."), "Total");
        assert_eq!(strip_leaders("etc."), "etc.");
        assert_eq!(strip_leaders("a b"), "a b");
        assert_eq!(strip_leaders("..."), "...");
    }

    /// A 2 × 2 table under a header that spans both columns.
    #[test]
    fn spanning_header() {
        let at = |x: f32, y: f32, w: f32| [x, y, x + w, y + 10.0];
        let boxes = [
            at(40.0, 0.0, 40.0),
            at(0.0, 20.0, 30.0),
            at(80.0, 20.0, 30.0),
            at(0.0, 40.0, 30.0),
            at(80.0, 40.0, 30.0),
        ];
        let texts = ["Head", "a", "b", "c", "d <e>"];
        let (row, col) = ([0, 1, 1, 2, 2], [0, 0, 1, 0, 1]);
        let mut pair = Vec::new();
        for plane in 0..3 {
            for i in 0..5usize {
                for j in 0..5 {
                    let on = match plane {
                        0 => i == j,
                        1 => row[i] == row[j],
                        _ => col[i] == col[j] || (i == 0 && j != 0) || (j == 0 && i != 0),
                    };
                    // The header leans to the first column, weakly to the second.
                    let weak = plane == 2 && (i == 0 || j == 0) && col[i] != col[j];
                    pair.push(if weak {
                        1.0
                    } else if on {
                        8.0
                    } else {
                        -20.0
                    });
                }
            }
        }
        let tags = [3.0, -3.0, -3.0, -3.0, -3.0, -3.0, -3.0, -3.0, -3.0, -3.0];
        let r = Relations {
            pair,
            tags: tags.to_vec(),
        };
        let s = decode(&r, &boxes, &texts, Spans::Both).unwrap();
        let words: Vec<Word> = boxes
            .iter()
            .zip(texts)
            .zip(row)
            .map(|((b, t), line)| Word {
                bbox: b.map(f64::from),
                text: t.into(),
                line,
                pos: 0,
                n: 1,
            })
            .collect();
        assert_eq!(
            html(&s, &words).unwrap(),
            "<table>\n<tr><th colspan=\"2\">Head</th></tr>\n<tr><td>a</td><td>b</td></tr>\n\
             <tr><td>c</td><td>d &lt;e&gt;</td></tr>\n</table>"
        );
    }
}
