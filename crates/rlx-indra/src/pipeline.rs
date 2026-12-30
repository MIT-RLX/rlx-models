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

//! The page pipeline: deskew and orientation, line detection, script routing,
//! CTC line recognition (with an n-gram beam search for unsure lines), line
//! splitting, reading order and layout markdown.

use crate::graph::{self, Compiled, Weights};
use crate::imgproc::{
    Border, Gray, Interp, connected_components, resize, rot90, rotate, rotation_matrix,
};
use crate::layout::{self, Block, MarkdownExtras, round_to, round1, union};
use crate::lines::{self, LineBox, PAD_X, WIDTH_MULTIPLE, py_round};
use crate::lm::{BeamParams, NgramLm, beam_search};
use crate::order::{self, GRID_LABELS, Rect, class_id, median};
use crate::table::{self, Spans, TableReader};
use crate::text::{Vocab, flip, has_rtl, is_alpha, is_rtl, nfc, squash_spaces};
use crate::verify::{Candidate, TableVerifier};
use anyhow::{Context, Result, bail};
use rlx_runtime::Device;
use serde::Serialize;
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// Median line height (input px) under which detection runs again, larger.
const ADAPTIVE_MIN_H: f32 = 9.0;
const ADAPTIVE_TARGET_H: f64 = 12.0;
const ADAPTIVE_MAX_SIDE: f64 = 2048.0;
/// Gaps between CTC character centres, in line heights.
const SPLIT_GAP: f64 = 3.0;
const CELL_GAP: f64 = 1.8;
const GUTTER_GAP: f64 = 1.6;
const GUTTER_EDGES: usize = 3;
const ORIENT_SIDE: usize = 768;
/// A turn is applied only above this probability.
const ORIENT_MIN: f32 = 0.95;
/// An unsure page with this much probability on "text runs top to bottom" is
/// read each way, a few of its longest lines, and the surest reading wins.
const SIDEWAYS_MASS: f32 = 0.8;
const SIDEWAYS_LINES: usize = 8;
/// Large pages whose lines are still tiny after the adaptive pass are detected
/// again in overlapping tiles, where the first pass saw text.
const TILE_MIN_SIDE: usize = 4096;
const TILE_SCALE: f64 = 0.75;
const TILE: usize = 1024;
const TILE_OVERLAP: usize = 128;
const TILE_REGION_P: f32 = 0.15;
/// A base line goes to the handwriting recognizer at this probability.
const HW_ROUTE_MIN: f64 = 0.5;
/// Order-model line thumbnails: page context above and below, in line heights.
const THUMB_CONTEXT: f64 = 0.25;
/// Narrowest batch a network is given.
const MIN_BATCH_WIDTH: usize = 32;
/// Orientation class: the page is set in vertical columns.
const VERTICAL: usize = 4;
/// A recognized line under this confidence gets no text.
const MIN_CONF: f64 = 0.5;
const LM_GATE: f64 = 0.9;
const LM_ALPHA: f64 = 0.5;
const LM_BETA: f64 = 1.5;
const LM_BEAM: usize = 8;
const LM_CAND_FLOOR: f64 = 3e-3;
const DEFAULT_GROUPS: [&str; 4] = ["base", "cjk", "rtl", "other"];
/// A line goes to one recognizer when the router is surer than this.
const ROUTE_SURE: f32 = 0.95;
const PICTURE_MIN: f32 = 0.5;
const PICTURE_MIN_AREA: f32 = 0.004;
const DESKEW_MAX: f64 = 45.0;
const DESKEW_MIN: f64 = 0.3;
const PREVIEW_SIDE: usize = 1600;
const SKEW_SIDE: usize = 800;
/// Lines per recognizer batch.
const REC_BATCH: usize = 64;
const MARKER_GAP: f32 = 2.5;

/// Options of [`Indra`].
#[derive(Clone, Debug)]
pub struct Options {
    pub device: Device,
    /// Detect again at a larger scale when the lines come out tiny.
    pub adaptive: bool,
    /// Tables from the order model's row / column / cell heads.
    pub table_heads: bool,
    /// Keep page headers and footers in the markdown.
    pub furniture: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            device: Device::Cpu,
            adaptive: true,
            table_heads: false,
            furniture: false,
        }
    }
}

/// A recognized line in reading order.
#[derive(Clone, Debug, Serialize)]
pub struct Line {
    #[serde(rename = "box")]
    pub bbox: [f64; 4],
    pub text: String,
    pub conf: f64,
}

/// One page's result.
#[derive(Clone, Debug, Serialize)]
pub struct Page {
    pub lines: Vec<Line>,
    pub markdown: Option<String>,
    pub blocks: Vec<Block>,
    /// Degrees counter-clockwise the input was turned; boxes are upright.
    pub rotation: i32,
    /// Degrees of small tilt undone after the turn.
    pub skew: f64,
    /// Set in vertical columns: read turned a quarter turn, boxes on the page as it is.
    pub vertical: bool,
    pub note: String,
    pub timings: std::collections::BTreeMap<String, f64>,
}

impl Page {
    pub fn text(&self) -> String {
        self.lines
            .iter()
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// A recognizer token: a class id of the base vocabulary, or a character of
/// a group recognizer; with its page x.
#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    Id(u32),
    Ch(String),
}

type Toks = Vec<(Tok, f64)>;

/// (text, confidence, tokens) of one line.
#[derive(Clone, Debug)]
pub struct Reading {
    pub text: String,
    pub conf: f64,
    pub toks: Toks,
}

struct Recognizer {
    net: Compiled,
    vocab: Vocab,
    height: usize,
    /// Lines are widened by this before they are read.
    xscale: f64,
    lm: Option<(Arc<NgramLm>, BeamParams, f64)>,
}

/// The handwriting recognizer, its line classifier and its own crop size.
struct Handwriting {
    rec: Recognizer,
    classifier: Compiled,
    min: f64,
    height: usize,
    window: usize,
}

/// One detector pass: line boxes and picture map in input pixels, scale, and
/// the text logits `[h, w]`.
struct Detection {
    boxes: Vec<LineBox>,
    scale: f64,
    pic: Option<Vec<f32>>,
    text: Vec<f32>,
    h: usize,
    w: usize,
}

/// Which crop of a line a recognizer reads.
#[derive(Clone, Copy, PartialEq)]
enum Source {
    Band,
    Tall,
    Handwriting,
}

/// Lines for one recognizer.
struct Job<'a> {
    rec: &'a Recognizer,
    lines: Vec<usize>,
    as_chars: bool,
    source: Source,
}

/// The Indra page reader.
pub struct Indra {
    det: Compiled,
    base: Recognizer,
    groups: Vec<(String, Recognizer)>,
    script: Option<Compiled>,
    script_groups: Vec<String>,
    orient: Option<Compiled>,
    order: Option<Compiled>,
    /// Resize mode of the order model's line thumbnails, when it reads them.
    thumbs: Option<Interp>,
    handwriting: Option<Handwriting>,
    tables: Option<TableReader>,
    verifier: Option<TableVerifier>,
    long_side: usize,
    height: usize,
    window: usize,
    opts: Options,
}

/// Compile batch of `n` lines: powers of two up to 8, then multiples of 8.
fn batch_bucket(n: usize) -> usize {
    if n <= 8 {
        n.next_power_of_two()
    } else {
        n.div_ceil(8) * 8
    }
}

/// Columns upstream pads a batch to whose widest line has `w`.
fn batch_width(w: usize) -> usize {
    (w.div_ceil(WIDTH_MULTIPLE) * WIDTH_MULTIPLE).max(MIN_BATCH_WIDTH)
}

/// Compile width of a batch padded to `w` columns (multiples of 32 so every
/// network divides it; coarser as lines get longer).
fn width_bucket(w: usize) -> usize {
    let step = match w {
        0..=256 => 32,
        257..=1024 => 64,
        1025..=2048 => 128,
        _ => 256,
    };
    w.div_ceil(step) * step
}

/// Keys of `meta.json` in file order (serde_json maps may sort them).
fn meta_key_order(raw: &str, prefix: &str) -> Vec<String> {
    let pat = format!("\"{prefix}");
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(i) = raw[from..].find(&pat) {
        let start = from + i + 1;
        let end = start + raw[start..].find('"').unwrap_or(0);
        let key = &raw[start..end];
        if raw[end + 1..].trim_start().starts_with(':') && !out.iter().any(|k: &String| k == key) {
            out.push(key.to_string());
        }
        from = end + 1;
    }
    out
}

impl Recognizer {
    fn load(
        dir: &Path,
        net: &str,
        vocab: Vocab,
        lm: Option<(&str, &Value)>,
        device: Device,
    ) -> Result<Self> {
        let w = Weights::load(&dir.join(format!("{net}.safetensors")))?;
        let spec = graph::rec::RecSpec::from_weights(&w)?;
        if spec.classes != vocab.classes() {
            bail!(
                "{net}: {} classes, vocabulary has {}",
                spec.classes,
                vocab.classes()
            );
        }
        let lm = match lm {
            Some((file, params)) if dir.join(file).exists() => {
                let get = |k: &str, d: f64| params.get(k).and_then(Value::as_f64).unwrap_or(d);
                Some((
                    Arc::new(NgramLm::load(&dir.join(file))?),
                    BeamParams {
                        alpha: get("alpha", LM_ALPHA),
                        beta: get("beta", LM_BETA),
                        beam: LM_BEAM,
                        blank_skip: 0.999,
                        cand_floor: LM_CAND_FLOOR,
                    },
                    get("gate", LM_GATE),
                ))
            }
            _ => None,
        };
        Ok(Self {
            net: Compiled::new(w, device, |w, k| graph::rec::build(w, k[0], k[1])),
            vocab,
            height: spec.height,
            xscale: 1.0,
            lm,
        })
    }
}

/// `[B, 1, H, W]` batch of right-padded ink maps.
fn pad_batch(crops: &[&Crop], rows: usize, batch: usize, width: usize) -> Vec<f32> {
    let mut out = vec![0f32; batch * rows * width];
    for (b, c) in crops.iter().enumerate() {
        for y in 0..rows {
            out[(b * rows + y) * width..(b * rows + y) * width + c.width]
                .copy_from_slice(&c.ink[y * c.width..(y + 1) * c.width]);
        }
    }
    out
}

/// A recognizer input: ink map `[rows, width]`.
#[derive(Clone)]
pub struct Crop {
    pub ink: Vec<f32>,
    pub rows: usize,
    pub width: usize,
}

fn ink_thumb(gray: &Gray, side: usize) -> Gray {
    let s = side as f64 / gray.width.max(gray.height) as f64;
    let w = (py_round(gray.width as f64 * s) as usize).max(1);
    let h = (py_round(gray.height as f64 * s) as usize).max(1);
    let mut small = resize(gray, w, h, Interp::Area);
    for v in &mut small.data {
        *v = 255 - *v;
    }
    small
}

/// How sharply the horizontal ink profile changes row to row, the page turned
/// by `a` degrees: highest when the text rows are level.
fn row_sharpness(ink: &Gray, a: f64) -> f64 {
    let m = rotation_matrix(ink.width as f32 / 2.0, ink.height as f32 / 2.0, a);
    let r = crate::imgproc::warp_affine(ink, &m, ink.width, ink.height, Border::Constant(0));
    let p: Vec<f64> = (0..r.height)
        .map(|y| r.row(y).iter().map(|&v| v as i64).sum::<i64>() as f64)
        .collect();
    p.windows(2).map(|w| (w[1] - w[0]) * (w[1] - w[0])).sum()
}

fn score_all(ink: &Gray, angles: &[f64]) -> Vec<f64> {
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(angles.len().max(1));
    let chunk = angles.len().div_ceil(threads.max(1)).max(1);
    std::thread::scope(|s| {
        let hs: Vec<_> = angles
            .chunks(chunk)
            .map(|c| s.spawn(move || c.iter().map(|&a| row_sharpness(ink, a)).collect::<Vec<_>>()))
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    })
}

/// `np.arange(lo, hi + 1e-6, step)`.
fn arange(lo: f64, hi: f64, step: f64) -> Vec<f64> {
    let n = ((hi + 1e-6 - lo) / step).ceil().max(0.0) as usize;
    (0..n).map(|i| lo + i as f64 * step).collect()
}

/// Degrees (counter-clockwise) that straighten the text rows: a 2° search over
/// ±45° on a small thumbnail, then 0.5° and 0.1° refinements.
pub fn estimate_skew(gray: &Gray) -> f64 {
    let fine = ink_thumb(gray, SKEW_SIDE);
    if fine.mean() < 0.003 * 255.0 {
        return 0.0;
    }
    let coarse = ink_thumb(gray, SKEW_SIDE * 3 / 16);
    let grid = arange(-DESKEW_MAX, DESKEW_MAX, 2.0);
    let scores = score_all(&coarse, &grid);
    let mut idx: Vec<usize> = (0..grid.len()).collect();
    idx.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    let mut starts = vec![0.0];
    for &i in &idx[idx.len().saturating_sub(2)..] {
        if !starts.contains(&grid[i]) {
            starts.push(grid[i]);
        }
    }
    let near: Vec<f64> = starts
        .iter()
        .flat_map(|&a0| arange(a0 - 2.0, a0 + 2.0, 0.5))
        .collect();
    let mut uniq: Vec<f64> = Vec::new();
    for &a in &near {
        if !uniq.contains(&a) {
            uniq.push(a);
        }
    }
    let us = score_all(&fine, &uniq);
    let score_of = |a: f64| us[uniq.iter().position(|&u| u == a).unwrap()];
    let mut a1 = near[0];
    for &a in &near[1..] {
        if score_of(a) > score_of(a1) {
            a1 = a;
        }
    }
    let last = arange(a1 - 0.5, a1 + 0.5, 0.1);
    let vals = score_all(&fine, &last);
    let mut best = 0;
    for i in 1..last.len() {
        if vals[i] > vals[best] {
            best = i;
        }
    }
    last[best]
}

/// The page shrunk once to at most `side` pixels a side (area averaging).
pub fn preview(gray: &Gray, side: usize) -> Gray {
    let s = side as f64 / gray.width.max(gray.height) as f64;
    if s >= 1.0 {
        return gray.clone();
    }
    let w = (py_round(gray.width as f64 * s) as usize).max(1);
    let h = (py_round(gray.height as f64 * s) as usize).max(1);
    resize(gray, w, h, Interp::Area)
}

/// `[side, side]` ink map: long side scaled to `side`, padded.
fn orient_input(gray: &Gray, side: usize) -> Vec<f32> {
    let s = side as f64 / gray.width.max(gray.height) as f64;
    let w = (py_round(gray.width as f64 * s) as usize).max(1);
    let h = (py_round(gray.height as f64 * s) as usize).max(1);
    let small = resize(gray, w, h, Interp::Area);
    let mut out = vec![0f32; side * side];
    for y in 0..h.min(side) {
        for x in 0..w.min(side) {
            out[y * side + x] = 1.0 - small.at(x, y) as f32 / 255.0;
        }
    }
    out
}

pub fn rotate_page(gray: &Gray, degrees: f64) -> Gray {
    rotate(gray, degrees, Border::Replicate)
}

/// A box of the page `rotate_page(.., degrees)` made, mapped back.
fn unrotate_box(b: [f64; 4], degrees: f64, w: usize, h: usize) -> [f64; 4] {
    let m = rotation_matrix(w as f32 / 2.0, h as f32 / 2.0, -degrees);
    let xs = [b[0], b[2], b[0], b[2]];
    let ys = [b[1], b[1], b[3], b[3]];
    let px: Vec<f64> = (0..4).map(|k| m[0] * xs[k] + m[1] * ys[k] + m[2]).collect();
    let py: Vec<f64> = (0..4).map(|k| m[3] * xs[k] + m[4] * ys[k] + m[5]).collect();
    let (wf, hf) = (w as f64, h as f64);
    let mn = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
    let mx = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    [
        round1(mn(&px).clamp(0.0, wf)),
        round1(mn(&py).clamp(0.0, hf)),
        round1(mx(&px).clamp(0.0, wf)),
        round1(mx(&py).clamp(0.0, hf)),
    ]
}

const LEADER_CHARS: &str = ".·…‥_-–—=";
const DASHES: &str = "-–—";
const BULLETS: &str = "•◦▪▫●○■□‣⁃∙*";

/// A numbered list marker: `1.`, `12)`, `a.`, `B)`, `(3)`, `(b)`, `(iv)`.
fn is_enumerator(t: &str) -> bool {
    let c: Vec<char> = t.chars().collect();
    let digits = |s: &[char]| {
        !s.is_empty()
            && s.len() <= 3
            && s.iter().all(|&ch| {
                crate::text::category(ch)
                    == unicode_general_category::GeneralCategory::DecimalNumber
            })
    };
    let letter = |s: &[char]| s.len() == 1 && s[0].is_ascii_alphabetic();
    let roman =
        |s: &[char]| !s.is_empty() && s.len() <= 5 && s.iter().all(|ch| "ivxlcIVXLC".contains(*ch));
    match c.as_slice() {
        [inner @ .., '.' | ')'] if c[0] != '(' && (digits(inner) || letter(inner)) => true,
        ['(', inner @ .., ')'] => digits(inner) || letter(inner) || roman(inner),
        _ => false,
    }
}

impl Indra {
    /// Load a model folder written by `rlx-indra-convert`.
    pub fn load(dir: impl AsRef<Path>, opts: Options) -> Result<Self> {
        let dir = dir.as_ref();
        let raw = std::fs::read_to_string(dir.join("meta.json"))
            .with_context(|| format!("{} lacks meta.json", dir.display()))?;
        let meta: Value = serde_json::from_str(&raw)?;
        let s = |k: &str| {
            meta.get(k)
                .and_then(Value::as_str)
                .with_context(|| format!("meta.json lacks {k}"))
        };
        let u = |k: &str| meta.get(k).and_then(Value::as_u64).map(|v| v as usize);
        let lm_params = meta.get("lm_params").cloned().unwrap_or(Value::Null);
        let empty = Value::Null;
        let dev = opts.device;
        let det = Compiled::new(Weights::load(&dir.join("det.safetensors"))?, dev, |w, k| {
            graph::det::build(w, k[0], k[1])
        });
        let base = Recognizer::load(
            dir,
            "rec",
            Vocab::from_json(s("vocab")?)?,
            Some(("lm.safetensors", lm_params.get("base").unwrap_or(&empty))),
            dev,
        )?;
        let mut groups = Vec::new();
        for key in meta_key_order(&raw, "vocab_") {
            let g = &key["vocab_".len()..];
            if !dir.join(format!("rec_{g}.safetensors")).exists() {
                continue;
            }
            let vocab = Vocab::from_json(s(&key)?)?;
            let lm_file = format!("lm_{g}.safetensors");
            let mut rec = Recognizer::load(
                dir,
                &format!("rec_{g}"),
                vocab,
                Some((lm_file.as_str(), lm_params.get(g).unwrap_or(&empty))),
                dev,
            )?;
            if let Some(x) = meta.get(format!("rec_xscale_{g}")).and_then(Value::as_f64) {
                rec.xscale = x;
            }
            groups.push((g.to_string(), rec));
        }
        let opt_net =
            |name: &str,
             build: fn(
                &Weights,
                &[usize],
            )
                -> Result<(rlx_ir::Graph, std::collections::HashMap<String, Vec<f32>>)>|
             -> Result<Option<Compiled>> {
                let p = dir.join(format!("{name}.safetensors"));
                Ok(if p.exists() {
                    Some(Compiled::new(Weights::load(&p)?, dev, build))
                } else {
                    None
                })
            };
        let script = if groups.is_empty() {
            None
        } else {
            opt_net("script", |w, k| {
                graph::classifier::build_script(w, k[0], k[1])
            })?
        };
        let script_groups = meta
            .get("script_groups")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_else(|| DEFAULT_GROUPS.iter().map(|s| s.to_string()).collect());
        let height = u("rec_height").unwrap_or(lines::LINE_HEIGHT);
        let window = u("rec_window").unwrap_or(1);
        // Without its classifier no line would go to the handwriting recognizer.
        let hw = opt_net("hw", |w, k| graph::classifier::build_script(w, k[0], k[1]))?;
        let handwriting = match hw {
            Some(classifier) if dir.join("rec_hw.safetensors").exists() => {
                let vocab = Vocab::from_json(s("vocab")?)?;
                let mut rec = Recognizer::load(dir, "rec_hw", vocab, None, dev)?;
                rec.lm = base.lm.clone();
                Some(Handwriting {
                    rec,
                    classifier,
                    min: meta
                        .get("hw_route_min")
                        .and_then(Value::as_f64)
                        .unwrap_or(HW_ROUTE_MIN),
                    height: u("rec_hw_height").unwrap_or(height),
                    window: u("rec_hw_window").unwrap_or(window),
                })
            }
            _ => None,
        };
        let order = opt_net("order", |w, k| graph::order::build(w, k[0]))?;
        let thumbs = order
            .as_ref()
            .filter(|o| graph::order::has_thumbs(o.weights()))
            .map(
                |_| match meta.get("order_thumbs_interp").and_then(Value::as_str) {
                    Some("linear") => Interp::Linear,
                    _ => Interp::Area,
                },
            );
        let spans = meta.get("tsr_rel_span").and_then(Value::as_str);
        let verify = dir.join("table_verify.json");
        Ok(Self {
            thumbs,
            handwriting,
            tables: TableReader::load(dir, Spans::parse(spans.unwrap_or("geo")), dev)?,
            verifier: verify
                .exists()
                .then(|| TableVerifier::load(&verify))
                .transpose()?,
            det,
            base,
            groups,
            script,
            script_groups,
            orient: opt_net("orient", |w, k| graph::classifier::build_orient(w, 1, k[0]))?,
            order,
            long_side: u("det_long_side").context("meta.json lacks det_long_side")?,
            height,
            window,
            opts,
        })
    }

    // ── detection ───────────────────────────────────────────────────────────

    fn detect_at(&self, gray: &Gray, long_side: usize) -> Result<Detection> {
        let (x, h, w, s) = lines::page_to_input(gray, long_side);
        let out = &self.det.run(&[h, w], &[("x", &x)])?[0];
        let (oh, ow) = (h / graph::det::OUT_STRIDE, w / graph::det::OUT_STRIDE);
        let channels = out.len() / (oh * ow);
        Ok(Detection {
            boxes: lines::decode(out, oh, ow),
            scale: s,
            pic: (channels > 3).then(|| out[3 * oh * ow..4 * oh * ow].to_vec()),
            text: out[..oh * ow].to_vec(),
            h: oh,
            w: ow,
        })
    }

    /// Line boxes in page pixels from overlapping detector tiles over the text
    /// regions of the whole-page pass `d`. A tile keeps the boxes centred in its
    /// core; pieces of one line from two tiles are joined.
    fn detect_tiled(&self, gray: &Gray, d: &Detection) -> Result<Vec<LineBox>> {
        let thr = (TILE_REGION_P / (1.0 - TILE_REGION_P)).ln();
        // The text regions grown by 2 map pixels each way.
        let mut region = vec![false; d.h * d.w];
        for (i, _) in d.text.iter().enumerate().filter(|(_, v)| **v > thr) {
            let (y, x) = (i / d.w, i % d.w);
            for yy in y.saturating_sub(2)..(y + 3).min(d.h) {
                region[yy * d.w + x.saturating_sub(2)..yy * d.w + (x + 3).min(d.w)].fill(true);
            }
        }
        let (w, h) = (gray.width as f64, gray.height as f64);
        let step = TILE - TILE_OVERLAP;
        let span = TILE as f64 / TILE_SCALE;
        let sides = |v: f64| {
            let n = (v * TILE_SCALE).ceil() as usize;
            let end = n.saturating_sub(TILE_OVERLAP).max(1);
            (end, (0..end).step_by(step).collect::<Vec<_>>())
        };
        let ((h_end, ys), (w_end, xs)) = (sides(h), sides(w));
        let to_map = d.scale / graph::det::OUT_STRIDE as f64;
        let margin = TILE_OVERLAP as f64 / 2.0 / TILE_SCALE;
        // (tile, box, reaches the tile's core edge)
        let mut found: Vec<((usize, usize), LineBox, bool)> = Vec::new();
        for &ty in &ys {
            for &tx in &xs {
                let (py0, px0) = (ty as f64 / TILE_SCALE, tx as f64 / TILE_SCALE);
                let (py1, px1) = (h.min(py0 + span), w.min(px0 + span));
                let lo = |v: f64| (v * to_map) as usize;
                let hi = |v: f64, n: usize| ((v * to_map).ceil() as usize + 1).min(n);
                let (mx0, mx1) = (lo(px0), hi(px1, d.w));
                let any = (lo(py0)..hi(py1, d.h))
                    .any(|y| mx0 < mx1 && region[y * d.w + mx0..y * d.w + mx1].contains(&true));
                if !any {
                    continue;
                }
                let crop = gray.crop(
                    px0 as usize,
                    py0 as usize,
                    px1.ceil() as usize,
                    py1.ceil() as usize,
                );
                let side = crop.width.max(crop.height) as f64;
                let t = self.detect_at(&crop, py_round(side * TILE_SCALE) as usize)?;
                let edge =
                    |on: bool, v: f64, m: f64| (v + if on { m } else { -m.signum() * 1e9 }) as f32;
                let (cx0, cy0) = (edge(tx > 0, px0, margin), edge(ty > 0, py0, margin));
                let cx1 = edge(tx + step < w_end, px1, -margin);
                let cy1 = edge(ty + step < h_end, py1, -margin);
                let (s, ox, oy) = (t.scale as f32, px0 as f32, py0 as f32);
                for b in t.boxes {
                    let b = LineBox {
                        x0: b.x0 / s + ox,
                        y0: b.y0 / s + oy,
                        x1: b.x1 / s + ox,
                        y1: b.y1 / s + oy,
                        score: b.score,
                    };
                    let (cx, cy) = ((b.x0 + b.x1) / 2.0, (b.y0 + b.y1) / 2.0);
                    if !(cx >= cx0 && cx < cx1 && cy >= cy0 && cy < cy1) {
                        continue;
                    }
                    let lh = b.height();
                    let cut =
                        b.x0 < cx0 + lh || b.x1 > cx1 - lh || b.y0 < cy0 + lh || b.y1 > cy1 - lh;
                    found.push(((ty, tx), b, cut));
                }
            }
        }
        let mut alive = vec![true; found.len()];
        let edge: Vec<usize> = (0..found.len()).filter(|&i| found[i].2).collect();
        for &a in &edge {
            for &c in &edge {
                if !alive[a] || c == a || !alive[c] || found[c].0 == found[a].0 {
                    continue;
                }
                let (p, q) = (found[a].1, found[c].1);
                let height = p.height().min(q.height());
                let overlap = p.y1.min(q.y1) - p.y0.max(q.y0);
                let gap = p.x0.max(q.x0) - p.x1.min(q.x1);
                if height > 0.0 && overlap > 0.5 * height && gap < height {
                    found[a].1 = LineBox {
                        x0: p.x0.min(q.x0),
                        y0: p.y0.min(q.y0),
                        x1: p.x1.max(q.x1),
                        y1: p.y1.max(q.y1),
                        score: p.score.max(q.score),
                    };
                    alive[c] = false;
                }
            }
        }
        Ok(found
            .into_iter()
            .zip(alive)
            .filter_map(|((_, b, _), ok)| ok.then_some(b))
            .collect())
    }

    /// Line boxes in page pixels, and picture regions.
    pub fn detect(&self, gray: &Gray) -> Result<(Vec<LineBox>, Vec<Rect>)> {
        let mut d = self.detect_at(gray, self.long_side)?;
        let line_h = |d: &Detection| median(d.boxes.iter().map(LineBox::height));
        if self.opts.adaptive && d.boxes.len() >= 8 {
            let med_h = line_h(&d);
            if med_h < ADAPTIVE_MIN_H {
                let t = ADAPTIVE_MAX_SIDE
                    .min(self.long_side as f64 * ADAPTIVE_TARGET_H / (med_h as f64).max(1.0));
                let ls = (t as usize) / 32 * 32;
                if ls > self.long_side {
                    d = self.detect_at(gray, ls)?;
                }
            }
        }
        let (w, h) = (gray.width as f32, gray.height as f32);
        let tiny = gray.width.max(gray.height) > TILE_MIN_SIDE
            && d.boxes.len() >= 8
            && line_h(&d) < ADAPTIVE_MIN_H;
        let (mut boxes, sf) = if tiny {
            (self.detect_tiled(gray, &d)?, 1.0)
        } else {
            (std::mem::take(&mut d.boxes), d.scale as f32)
        };
        for b in &mut boxes {
            b.x0 = (b.x0 / sf).clamp(0.0, w);
            b.x1 = (b.x1 / sf).clamp(0.0, w);
            b.y0 = (b.y0 / sf).clamp(0.0, h);
            b.y1 = (b.y1 / sf).clamp(0.0, h);
        }
        let pictures = match &d.pic {
            Some(logit) => picture_boxes(logit, d.h, d.w, d.scale, gray.width, gray.height),
            None => Vec::new(),
        };
        Ok((boxes, pictures))
    }

    // ── recognition ─────────────────────────────────────────────────────────

    fn crops(
        gray: &Gray,
        boxes: &[LineBox],
        height: usize,
        window: usize,
        dark: &[bool],
    ) -> Vec<Crop> {
        boxes
            .iter()
            .zip(dark)
            .map(|(b, &d)| {
                let (ink, rows, width) = lines::crop_line(gray, &b.rect(), height, window, d);
                Crop { ink, rows, width }
            })
            .collect()
    }

    /// Class probabilities per line crop from a line classifier.
    fn classify(&self, net: &Compiled, crops: &[Crop]) -> Result<Vec<Vec<f32>>> {
        let mut out = vec![Vec::new(); crops.len()];
        let widths: Vec<usize> = crops.iter().map(|c| c.width).collect();
        for idx in lines::width_batches(&widths, REC_BATCH) {
            let sel: Vec<&Crop> = idx.iter().map(|&j| &crops[j]).collect();
            let wm = sel.iter().map(|c| c.width).max().unwrap_or(0);
            let (bb, wb) = (batch_bucket(idx.len()), width_bucket(wm));
            let x = pad_batch(&sel, self.height, bb, wb);
            let mut ws: Vec<usize> = sel.iter().map(|c| c.width).collect();
            ws.resize(bb, WIDTH_MULTIPLE);
            let extra = graph::classifier::script_inputs(&ws, batch_width(wm), wb);
            let mut inputs: Vec<(&str, &[f32])> = vec![("x", &x)];
            inputs.extend(extra.iter().map(|(n, v)| (n.as_str(), &v[..])));
            let p = &net.run(&[bb, wb], &inputs)?[0];
            for (&j, row) in idx.iter().zip(p.chunks_exact(p.len() / bb)) {
                out[j] = row.to_vec();
            }
        }
        Ok(out)
    }

    /// Per line crop, the group whose recognizer reads it and whether the
    /// router is sure.
    fn line_groups(&self, script: &Compiled, crops: &[Crop]) -> Result<(Vec<String>, Vec<bool>)> {
        let probs = self.classify(script, crops)?;
        Ok(probs
            .iter()
            .map(|row| {
                let best = argmax(row);
                let name = self.script_groups.get(best).map_or("", String::as_str);
                let known = self.groups.iter().any(|(n, _)| n == name);
                let name = if known { name } else { "base" };
                (name.to_string(), row[best] > ROUTE_SURE)
            })
            .unzip())
    }

    /// (text, confidence, tokens) per line; tokens carry the page x of their
    /// CTC peak. `vertical`: every line to the CJK recognizer.
    pub fn recognize(
        &self,
        gray: &Gray,
        boxes: &[LineBox],
        vertical: bool,
    ) -> Result<Vec<Reading>> {
        let n = boxes.len();
        let dark: Vec<bool> = boxes
            .iter()
            .map(|b| lines::is_dark_line(gray, &b.rect()))
            .collect();
        let crops = Self::crops(gray, boxes, self.height, 1, &dark);
        let tall = if self.window > 1 {
            Self::crops(gray, boxes, self.height, self.window, &dark)
        } else {
            crops.clone()
        };
        let mut out = vec![
            Reading {
                text: String::new(),
                conf: 0.0,
                toks: Vec::new()
            };
            n
        ];
        if n == 0 {
            return Ok(out);
        }
        let base = |lines: Vec<usize>| Job {
            rec: &self.base,
            lines,
            as_chars: false,
            source: Source::Tall,
        };
        let group = |rec, lines| Job {
            rec,
            lines,
            as_chars: true,
            source: Source::Band,
        };
        let cjk = self.groups.iter().find(|(g, _)| g == "cjk");
        let mut plan: Vec<Job<'_>> = Vec::new();
        if let (true, Some((_, r))) = (vertical, cjk) {
            plan.push(group(r, (0..n).collect()));
        } else if let Some(script) = &self.script {
            // A line the router is not sure about is read by base as well.
            let (names, sure) = self.line_groups(script, &crops)?;
            plan.push(base(
                (0..n).filter(|&j| names[j] == "base" || !sure[j]).collect(),
            ));
            for (g, r) in &self.groups {
                plan.push(group(r, (0..n).filter(|&j| names[j] == *g).collect()));
            }
        } else {
            plan.push(base((0..n).collect()));
        }
        // Handwritten base lines go to their own recognizer, at its crop size:
        // the line band and the window it reads, by line.
        let mut hw_crops: HashMap<usize, (Crop, Crop)> = HashMap::new();
        if let (false, Some(hw)) = (vertical, &self.handwriting) {
            let p = self.classify(&hw.classifier, &crops)?;
            let (moved, kept): (Vec<usize>, Vec<usize>) = std::mem::take(&mut plan[0].lines)
                .into_iter()
                .partition(|&j| f64::from(p[j][0]) >= hw.min);
            plan[0].lines = kept;
            let b: Vec<LineBox> = moved.iter().map(|&j| boxes[j]).collect();
            let d: Vec<bool> = moved.iter().map(|&j| dark[j]).collect();
            let band = Self::crops(gray, &b, hw.height, 1, &d);
            let read = Self::crops(gray, &b, hw.height, hw.window, &d);
            hw_crops.extend(moved.iter().copied().zip(band.into_iter().zip(read)));
            plan.push(Job {
                rec: &hw.rec,
                lines: moved,
                as_chars: false,
                source: Source::Handwriting,
            });
        }
        let mut best_conf = vec![-1f64; n];
        for Job {
            rec,
            lines: sel,
            as_chars,
            source,
        } in plan
        {
            // The line band sets the batches and the text scale.
            let band = |j: usize| match source {
                Source::Handwriting => &hw_crops[&j].0,
                _ => &crops[j],
            };
            let widths: Vec<usize> = sel.iter().map(|&j| band(j).width).collect();
            for part in lines::width_batches(&widths, REC_BATCH) {
                let idx: Vec<usize> = part.iter().map(|&i| sel[i]).collect();
                let mut src: Vec<&Crop> = idx
                    .iter()
                    .map(|&j| match source {
                        Source::Band => &crops[j],
                        Source::Tall => &tall[j],
                        Source::Handwriting => &hw_crops[&j].1,
                    })
                    .collect();
                let wide: Vec<Crop>;
                if rec.xscale != 1.0 {
                    wide = src
                        .iter()
                        .map(|c| {
                            let (ink, width) = lines::widen(&c.ink, c.width, rec.xscale);
                            Crop {
                                ink,
                                rows: c.rows,
                                width,
                            }
                        })
                        .collect();
                    src = wide.iter().collect();
                }
                let wm = batch_width(src.iter().map(|c| c.width).max().unwrap_or(0));
                let (bb, wb) = (batch_bucket(idx.len()), width_bucket(wm));
                let rows = rec.height;
                let x = pad_batch(&src, rows, bb, wb);
                let t_all = wb / graph::rec::STRIDE;
                let mut ws: Vec<usize> = src.iter().map(|c| c.width).collect();
                ws.resize(bb, WIDTH_MULTIPLE);
                let (mask, inv) = graph::rec::line_masks(&ws, t_all);
                let edge = graph::rec::edge(wm / graph::rec::STRIDE, t_all);
                let mut inputs: Vec<(&str, &[f32])> =
                    vec![("x", &x), ("mask", &mask), ("inv_count", &inv)];
                if graph::rec::has_context(rec.net.weights()) {
                    inputs.push(("edge", &edge));
                }
                let outs = rec.net.run(&[bb, wb], &inputs)?;
                let (best, lse, feats) = (&outs[0], &outs[1], &outs[2]);
                let head = graph::rec::Head::new(rec.net.weights())?;
                let c = head.channels();
                const K: usize = graph::rec::TOP_K;
                for (k, &j) in idx.iter().enumerate() {
                    let len = src[k].width.div_ceil(graph::rec::STRIDE);
                    let at = |t: usize| k * t_all + t;
                    let logp = |t: usize, class: usize| {
                        head.logp(&feats[at(t) * c..(at(t) + 1) * c], lse[at(t)], class)
                    };
                    let seq: Vec<u32> = (0..len).map(|t| best[at(t)] as u32).collect();
                    let pm: Vec<f64> = (0..len)
                        .map(|t| (logp(t, seq[t] as usize) as f64).exp())
                        .collect();
                    let keep: Vec<usize> = (0..len)
                        .filter(|&t| seq[t] != 0 && (t == 0 || seq[t] != seq[t - 1]))
                        .collect();
                    let b = boxes[j];
                    let (x0, x1) = (b.x0 as f64, b.x1 as f64);
                    let h = ((b.y1 - b.y0) as f64).max(1.0);
                    let ix0 = (x0 - PAD_X * h).floor();
                    let cw = (x1 + PAD_X * h).ceil() - ix0;
                    let f = cw / (band(j).width as f64 * rec.xscale);
                    let mut ids: Vec<u32> = keep.iter().map(|&t| seq[t]).collect();
                    let mut ts: Vec<usize> = keep.clone();
                    let conf = if keep.is_empty() {
                        0.0
                    } else {
                        keep.iter().map(|&t| pm[t]).sum::<f64>() / keep.len() as f64
                    };
                    if let Some((lm, params, gate)) = &rec.lm
                        && MIN_CONF <= conf
                        && conf < *gate
                    {
                        let (mut blank, mut topv, mut topc) = (
                            Vec::with_capacity(len),
                            Vec::with_capacity(len * K),
                            Vec::with_capacity(len * K),
                        );
                        for t in 0..len {
                            blank.push(logp(t, 0));
                            for (class, v) in
                                head.top_k(&feats[at(t) * c..(at(t) + 1) * c], lse[at(t)])
                            {
                                topv.push(v);
                                topc.push(class);
                            }
                        }
                        let topi = topc;
                        (ids, ts) = beam_search(&blank, &topv, &topi, K, lm, *params);
                    }
                    let stride = graph::rec::STRIDE as f64;
                    let xs: Vec<f64> = ts
                        .iter()
                        .map(|&t| ix0 + (t as f64 + 0.5) * stride * f)
                        .collect();
                    let toks: Toks = ids
                        .iter()
                        .zip(xs)
                        .map(|(&i, x)| {
                            let t = if as_chars {
                                Tok::Ch(rec.vocab.token(i).unwrap_or_default().to_string())
                            } else {
                                Tok::Id(i)
                            };
                            (t, x)
                        })
                        .collect();
                    if conf <= best_conf[j] {
                        continue;
                    }
                    best_conf[j] = conf;
                    out[j] = if conf >= MIN_CONF {
                        Reading {
                            text: rec.vocab.decode(&ids),
                            conf,
                            toks,
                        }
                    } else {
                        Reading {
                            text: String::new(),
                            conf,
                            toks: Vec::new(),
                        }
                    };
                }
            }
        }
        Ok(out)
    }

    // ── orientation ─────────────────────────────────────────────────────────

    /// Orientation class probabilities (`None` without the model).
    pub fn orientation_probs(&self, gray: &Gray) -> Result<Option<Vec<f32>>> {
        let Some(net) = &self.orient else {
            return Ok(None);
        };
        let x = orient_input(gray, ORIENT_SIDE);
        Ok(Some(net.run(&[ORIENT_SIDE], &[("x", &x)])?.swap_remove(0)))
    }

    /// Mean confidence of a page's longest lines.
    fn reading_conf(&self, gray: &Gray, boxes: &[LineBox]) -> Result<f64> {
        let rec = self.recognize(gray, boxes, false)?;
        Ok(rec.iter().map(|r| r.conf).sum::<f64>() / rec.len().max(1) as f64)
    }

    fn longest_lines(&self, gray: &Gray) -> Result<Vec<LineBox>> {
        let mut b = self.detect(gray)?.0;
        b.sort_by(|a, b| (b.x1 - b.x0).total_cmp(&(a.x1 - a.x0)));
        b.truncate(SIDEWAYS_LINES);
        Ok(b)
    }

    /// The turn (orientation class) of a page tilted by `a`. The model's choice
    /// stands above [`ORIENT_MIN`], except that a half turn is checked by reading;
    /// an unsure page that looks sideways is read each way.
    fn orientation(&self, gray: &Gray, a: f64, small: &Gray) -> Result<usize> {
        let level;
        let input = if a.abs() >= DESKEW_MIN {
            level = rotate_page(small, a);
            &level
        } else {
            small
        };
        let Some(p) = self.orientation_probs(input)? else {
            return Ok(0);
        };
        let k = argmax(&p);
        let vertical = p.get(VERTICAL).copied().unwrap_or(0.0);
        if p[k] > ORIENT_MIN {
            if k != 2 {
                return Ok(k);
            }
            let conf = |k| -> Result<f64> {
                let (g, _) = self.turn(gray, k, a, small);
                self.reading_conf(&g, &self.longest_lines(&g)?)
            };
            return Ok(if conf(2)? > conf(0)? { 2 } else { 0 });
        }
        if p[1] + p[3] + vertical < SIDEWAYS_MASS {
            return Ok(0);
        }
        let (up, _) = self.turn(gray, 0, a, small);
        let (ccw, _) = self.turn(gray, 3, a, small);
        let sel = self.longest_lines(&ccw)?;
        // The page turned clockwise: the counter-clockwise one half round.
        let cw = rot90(&ccw, 2);
        let (w, h) = (ccw.width as f32, ccw.height as f32);
        let sel_cw: Vec<LineBox> = sel
            .iter()
            .map(|b| LineBox {
                x0: w - b.x1,
                y0: h - b.y1,
                x1: w - b.x0,
                y1: h - b.y0,
                score: b.score,
            })
            .collect();
        // A quarter turn and vertical columns give the same crops: the model,
        // which sees the characters' shape, picks between them.
        let side = if vertical > p[3] { VERTICAL } else { 3 };
        let mut best = (0, self.reading_conf(&up, &self.longest_lines(&up)?)?);
        for (k, c) in [
            (1, self.reading_conf(&cw, &sel_cw)?),
            (side, self.reading_conf(&ccw, &sel)?),
        ] {
            if c > best.1 {
                best = (k, c);
            }
        }
        Ok(best.0)
    }

    fn turn(&self, gray: &Gray, k: usize, mut a: f64, small: &Gray) -> (Gray, f64) {
        let q = if k == VERTICAL { 1 } else { -(k as i32) };
        let mut g = if k == VERTICAL {
            rot90(gray, 1)
        } else if k > 0 {
            rot90(gray, -(k as i32))
        } else {
            gray.clone()
        };
        if matches!(k, 1 | 3 | VERTICAL) {
            a = estimate_skew(&rot90(small, q));
        }
        if a.abs() >= DESKEW_MIN {
            g = rotate_page(&g, a);
        } else {
            a = 0.0;
        }
        (g, a)
    }

    // ── the page ────────────────────────────────────────────────────────────

    /// OCR of a page image. `turn = false`: the page is known to be upright.
    pub fn read(&self, gray: &Gray, turn: bool) -> Result<Page> {
        let t0 = Instant::now();
        let small = preview(gray, PREVIEW_SIDE);
        let a = estimate_skew(&small);
        let k = if turn {
            self.orientation(gray, a, &small)?
        } else {
            0
        };
        let orient_ms = ms(t0);
        let t0 = Instant::now();
        let (g, skew) = self.turn(gray, k, a, &small);
        let mut timings = std::collections::BTreeMap::new();
        timings.insert("orient_ms".to_string(), ms(t0) + orient_ms);
        let t0 = Instant::now();
        let (boxes, pictures) = self.detect(&g)?;
        timings.insert("det_ms".into(), ms(t0));
        let t0 = Instant::now();
        let vertical = k == VERTICAL;
        let rec = self.recognize(&g, &boxes, vertical)?;
        timings.insert("rec_ms".into(), ms(t0));
        let rects: Vec<Rect> = boxes.iter().map(LineBox::rect).collect();
        let mut page = self.assemble(
            &g,
            rects,
            rec,
            timings,
            vertical,
            if vertical { &[] } else { &pictures },
        )?;
        page.rotation = if vertical { 0 } else { 90 * k as i32 };
        page.skew = round_to(skew, 2);
        page.vertical = vertical;
        if skew != 0.0 {
            for l in &mut page.lines {
                l.bbox = unrotate_box(l.bbox, skew, g.width, g.height);
            }
            for b in &mut page.blocks {
                b.bbox = unrotate_box(b.bbox, skew, g.width, g.height);
            }
        }
        if vertical {
            let w = g.height as f64;
            let back = |b: [f64; 4]| [w - b[3], b[0], w - b[1], b[2]];
            for l in &mut page.lines {
                l.bbox = back(l.bbox);
            }
            for b in &mut page.blocks {
                b.bbox = back(b.bbox);
            }
        }
        Ok(page)
    }

    fn is_space(&self, t: &Tok) -> bool {
        match t {
            Tok::Ch(c) => c == " ",
            Tok::Id(i) => Some(*i) == self.base.vocab.space(),
        }
    }

    /// Text of tokens: base-vocabulary ids, or characters of a group
    /// recognizer (visual order: right-to-left text is flipped).
    fn decode_toks(&self, toks: &[(Tok, f64)], page_rtl: bool) -> String {
        if let Some((Tok::Ch(_), _)) = toks.first() {
            let s: String = toks
                .iter()
                .map(|(t, _)| match t {
                    Tok::Ch(c) => c.as_str(),
                    Tok::Id(_) => "",
                })
                .collect();
            let text = nfc(&squash_spaces(&s));
            return if has_rtl(&text) {
                flip(&text, page_rtl.then_some(true))
            } else {
                text
            };
        }
        let ids: Vec<u32> = toks
            .iter()
            .filter_map(|(t, _)| match t {
                Tok::Id(i) => Some(*i),
                Tok::Ch(_) => None,
            })
            .collect();
        self.base.vocab.decode(&ids)
    }

    /// Per line, the x positions of gaps that sit on a column gutter.
    fn gutter_cuts(&self, boxes: &[Rect], rec: &[Reading]) -> Vec<Vec<f64>> {
        boxes
            .iter()
            .zip(rec)
            .enumerate()
            .map(|(i, (b, r))| {
                let h = ((b[3] - b[1]) as f64).max(1.0);
                let xs: Vec<f64> = r
                    .toks
                    .iter()
                    .filter(|(t, _)| !self.is_space(t))
                    .map(|(_, x)| *x)
                    .collect();
                let mut mine = Vec::new();
                for w in xs.windows(2) {
                    let (a, c) = (w[0], w[1]);
                    if c - a <= GUTTER_GAP * h {
                        continue;
                    }
                    let (gl, gr) = (a + 0.35 * h, c - 0.35 * h);
                    let near = boxes
                        .iter()
                        .enumerate()
                        .filter(|&(j, o)| {
                            j != i
                                && (((o[2] as f64) - gl).abs() < 0.5 * h
                                    || ((o[0] as f64) - gr).abs() < 0.5 * h)
                        })
                        .count();
                    if near >= GUTTER_EDGES {
                        mine.push((a + c) / 2.0);
                    }
                }
                mine
            })
            .collect()
    }

    /// Cut a line where two neighbouring characters are more than `gap` line
    /// heights apart, or at a gutter in `at`.
    fn split_line(
        &self,
        b: &Rect,
        toks: &[(Tok, f64)],
        gap: f64,
        at: &[f64],
        page_rtl: bool,
    ) -> Vec<(Rect, String, Toks)> {
        let h = ((b[3] - b[1]) as f64).max(1.0);
        let mut at = at.to_vec();
        at.sort_by(f64::total_cmp);
        let mut segs: Vec<Toks> = vec![Vec::new()];
        let mut prev: Option<f64> = None;
        for tk in toks {
            let x = tk.1;
            if !self.is_space(&tk.0) {
                if let Some(p) = prev
                    && (x - p > gap * h || at.iter().any(|&c| p < c && c < x))
                {
                    segs.push(Vec::new());
                }
                prev = Some(x);
            }
            segs.last_mut().unwrap().push(tk.clone());
        }
        if segs.len() == 1 {
            return vec![(*b, self.decode_toks(toks, page_rtl), toks.to_vec())];
        }
        let mut out = Vec::new();
        for sg in segs {
            let text = self.decode_toks(&sg, page_rtl).trim().to_string();
            let xs: Vec<f64> = sg
                .iter()
                .filter(|(t, _)| !self.is_space(t))
                .map(|(_, x)| *x)
                .collect();
            if text.is_empty() || xs.is_empty() {
                continue;
            }
            let mn = xs.iter().copied().fold(f64::INFINITY, f64::min);
            let mx = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let bx = [
                (b[0] as f64).max(mn - 0.35 * h) as f32,
                b[1],
                (b[2] as f64).min(mx + 0.35 * h) as f32,
                b[3],
            ];
            out.push((bx, text, sg));
        }
        out
    }

    /// Reading order, the layout heads `(cls, same, tab)` when the order model
    /// has them.
    /// `boxes` may be mirrored for a right-to-left page; `page_boxes` are the
    /// same lines on the image `gray`.
    #[allow(clippy::type_complexity)]
    fn reading_order(
        &self,
        boxes: &[Rect],
        texts: &[String],
        gray: &Gray,
        page_boxes: &[Rect],
    ) -> Result<(Vec<usize>, Option<(Vec<f32>, Vec<f32>, Option<Vec<f32>>)>)> {
        let n = boxes.len();
        let Some(net) = self.order.as_ref().filter(|_| n >= 2) else {
            return Ok((
                if n > 0 {
                    order::order_xycut(boxes)
                } else {
                    Vec::new()
                },
                None,
            ));
        };
        let feats = order::line_features(boxes, gray.width as f32, gray.height as f32, texts);
        let np = n.div_ceil(16) * 16;
        let mut pf = feats;
        pf.resize(np * 16, 0.0);
        let mut bias = vec![0f32; np];
        bias[n..].fill(graph::order::PAD_BIAS);
        let (mut thumbs, mut has_img);
        let mut inputs: Vec<(&str, &[f32])> = vec![("feats", &pf), ("key_bias", &bias)];
        if let Some(interp) = self.thumbs {
            thumbs = line_thumbs(gray, page_boxes, interp);
            thumbs.resize(np * graph::order::THUMB_H * graph::order::THUMB_W, 0.0);
            has_img = vec![1f32; n];
            has_img.resize(np, 0.0);
            inputs.extend([("thumbs", &thumbs[..]), ("has_img", &has_img[..])]);
        }
        let outs = net.run(&[np], &inputs)?;
        let crop = |m: &[f32], planes: usize| -> Vec<f32> {
            let mut out = Vec::with_capacity(planes * n * n);
            for p in 0..planes {
                for i in 0..n {
                    out.extend_from_slice(&m[(p * np + i) * np..(p * np + i) * np + n]);
                }
            }
            out
        };
        let classes = outs[1].len() / np;
        let a = crop(&outs[0], 1);
        let cls = outs[1][..n * classes].to_vec();
        let same = crop(&outs[2], 1);
        let tab = self.opts.table_heads.then(|| crop(&outs[3], 3));
        let order = order::decode_blocks_order(&a, &same, boxes, &cls, classes);
        Ok((order, Some((cls, same, tab))))
    }

    /// HTML per table block (keyed by its lines) from the table model; a block
    /// it cannot read is left out.
    fn table_blocks(
        &self,
        reader: &TableReader,
        gray: &Gray,
        boxes: &[Rect],
        rec: &[Reading],
        blocks: &[Vec<usize>],
        page_rtl: bool,
    ) -> Result<HashMap<Vec<usize>, String>> {
        let mut out = HashMap::new();
        for blk in blocks.iter().filter(|b| b.len() >= 2) {
            let mut words = Vec::new();
            for (li, &i) in blk.iter().enumerate() {
                let runs: Vec<(String, Vec<f64>)> = rec[i]
                    .toks
                    .split(|(t, _)| self.is_space(t))
                    .filter(|r| !r.is_empty())
                    .map(|r| {
                        let xs = r.iter().map(|(_, x)| *x).collect();
                        (self.decode_toks(r, page_rtl), xs)
                    })
                    .collect();
                words.extend(table::line_words(li, &boxes[i], &runs));
            }
            if let Some(html) = reader.read(gray, words, page_rtl)? {
                out.insert(blk.clone(), html);
            }
        }
        Ok(out)
    }

    fn assemble(
        &self,
        gray: &Gray,
        boxes: Vec<Rect>,
        rec: Vec<Reading>,
        mut timings: std::collections::BTreeMap<String, f64>,
        vertical: bool,
        pictures: &[Rect],
    ) -> Result<Page> {
        let t0 = Instant::now();
        let letters: Vec<char> = rec
            .iter()
            .flat_map(|r| r.text.chars())
            .filter(|&c| is_alpha(c))
            .collect();
        let n_rtl = letters.iter().filter(|&&c| is_rtl(c)).count();
        let page_rtl = n_rtl > letters.len() - n_rtl;
        let width = gray.width as f32;
        let geo = |b: &Rect| -> Rect {
            if page_rtl {
                [width - b[2], b[1], width - b[0], b[3]]
            } else {
                *b
            }
        };

        let cuts = self.gutter_cuts(&boxes, &rec);
        let (mut nb, mut nrec) = (Vec::new(), Vec::new());
        for ((b, r), at) in boxes.iter().zip(&rec).zip(&cuts) {
            for (bx, tx, tk) in self.split_line(b, &r.toks, SPLIT_GAP, at, page_rtl) {
                nb.push(bx);
                nrec.push(Reading {
                    text: tx,
                    conf: r.conf,
                    toks: tk,
                });
            }
        }
        let (mut boxes, mut rec) = tidy_lines(nb, nrec, page_rtl, self.base.vocab.space());
        let mut texts: Vec<String> = rec.iter().map(|r| r.text.clone()).collect();
        let gb: Vec<Rect> = boxes.iter().map(geo).collect();
        let (mut order, mut layout) = self.reading_order(&gb, &texts, gray, &boxes)?;
        if vertical && let Some((cls, _, _)) = &layout {
            let blocks = order::xycut_blocks(&boxes);
            order = blocks.iter().flatten().copied().collect();
            let n = boxes.len();
            let mut same = vec![-1f32; n * n];
            for b in &blocks {
                for &i in b {
                    for &j in b {
                        same[i * n + j] = 1.0;
                    }
                }
            }
            let classes = cls.len() / n.max(1);
            let mut cls = cls.clone();
            for g in GRID_LABELS {
                let c = class_id(g);
                for i in 0..n {
                    cls[i * classes + c] = -1e4;
                }
            }
            layout = Some((cls, same, None));
        } else if let Some((cls, _, Some(_))) = &layout {
            let classes = cls.len() / boxes.len().max(1);
            let table = class_id("Table");
            let is_table: Vec<bool> = (0..boxes.len())
                .map(|i| order::block_class(cls, classes, &[i]) == table)
                .collect();
            if is_table.iter().any(|&t| t) {
                let (mut nb, mut nrec) = (Vec::new(), Vec::new());
                for (i, (b, r)) in boxes.iter().zip(&rec).enumerate() {
                    let parts = if is_table[i] {
                        self.split_line(b, &r.toks, CELL_GAP, &[], page_rtl)
                    } else {
                        vec![(*b, r.text.clone(), r.toks.clone())]
                    };
                    for (bx, tx, tk) in parts {
                        nb.push(bx);
                        nrec.push(Reading {
                            text: tx,
                            conf: r.conf,
                            toks: tk,
                        });
                    }
                }
                if nb.len() != boxes.len() {
                    boxes = nb;
                    rec = nrec;
                    texts = rec.iter().map(|r| r.text.clone()).collect();
                    let gb: Vec<Rect> = boxes.iter().map(geo).collect();
                    (order, layout) = self.reading_order(&gb, &texts, gray, &boxes)?;
                }
            }
        }
        let note = if vertical {
            "order=xycut"
        } else {
            "order=model"
        }
        .to_string();
        timings.insert("order_ms".into(), ms(t0));
        let total: f64 = timings.values().sum();
        timings.insert("total_ms".into(), total);
        let lines_out: Vec<Line> = order
            .iter()
            .map(|&i| Line {
                bbox: boxes[i].map(|v| round1(v as f64)),
                text: rec[i].text.clone(),
                conf: round_to(rec[i].conf, 4),
            })
            .collect();
        let (mut markdown, mut blocks) = (None, Vec::new());
        if let Some((cls, same, tab)) = &mut layout {
            let classes = cls.len() / boxes.len().max(1);
            let gb: Vec<Rect> = boxes.iter().map(geo).collect();
            let cells: Vec<Vec<(Rect, String)>> = (0..boxes.len())
                .map(|i| {
                    self.split_line(&boxes[i], &rec[i].toks, CELL_GAP, &[], page_rtl)
                        .into_iter()
                        .map(|(bx, tx, _)| (geo(&bx), tx))
                        .collect()
                })
                .collect();
            let table = class_id("Table");
            let mut table_blocks = layout::split_blocks(&order, same, boxes.len());
            table_blocks.retain(|b| !vertical && order::block_class(cls, classes, b) == table);
            let t0 = Instant::now();
            let mut tables = match &self.tables {
                Some(r) => self.table_blocks(r, gray, &boxes, &rec, &table_blocks, page_rtl)?,
                None => HashMap::new(),
            };
            if let Some(v) = &self.verifier {
                let mut rejected = Vec::new();
                for blk in &table_blocks {
                    let read = tables.get(blk);
                    let mut parts = Vec::new();
                    if read.is_none() {
                        let x = MarkdownExtras {
                            keep_furniture: true,
                            cells: Some(&cells),
                            tab: tab.as_deref(),
                            ..Default::default()
                        };
                        layout::block_part(&mut parts, blk, &gb, &texts, cls, classes, &x);
                    }
                    let bb: Vec<Rect> = blk.iter().map(|&i| gb[i]).collect();
                    let tb: Vec<&str> = blk.iter().map(|&i| texts[i].as_str()).collect();
                    let logits: Vec<f32> = (0..classes)
                        .map(|c| blk.iter().map(|&i| cls[i * classes + c]).sum())
                        .collect();
                    let candidate = Candidate {
                        boxes: &bb,
                        texts: &tb,
                        page_boxes: &gb,
                        class_logits: &logits,
                        html: read.or(parts.first()).map_or("", String::as_str),
                        n_tables: table_blocks.len(),
                        heads_ok: layout::block_heads_ok(blk, &gb, tab.as_deref()),
                        from_relations: read.is_some(),
                    };
                    if v.is_false_table(&candidate, gray)? {
                        rejected.push(blk);
                    }
                }
                for blk in rejected {
                    tables.remove(blk);
                    for &i in blk {
                        cls[i * classes + table] = -1e4;
                    }
                }
            }
            if !table_blocks.is_empty() {
                timings.insert("table_ms".into(), ms(t0));
            }
            blocks = layout::page_blocks(&gb, &texts, &order, cls, classes, same);
            for b in &mut blocks {
                let r = [
                    b.bbox[0] as f32,
                    b.bbox[1] as f32,
                    b.bbox[2] as f32,
                    b.bbox[3] as f32,
                ];
                b.bbox = geo(&r).map(|v| round1(v as f64));
            }
            let gp: Vec<Rect> = pictures.iter().map(geo).collect();
            markdown = Some(layout::page_markdown(
                &gb,
                &texts,
                &order,
                cls,
                classes,
                same,
                &MarkdownExtras {
                    keep_furniture: self.opts.furniture,
                    cells: Some(&cells),
                    tab: tab.as_deref(),
                    pictures: &gp,
                    tables: Some(&tables),
                },
            ));
            for p in pictures {
                let cy = ((p[1] + p[3]) / 2.0) as f64;
                let at = blocks
                    .iter()
                    .position(|b| {
                        (b.bbox[1] + b.bbox[3]) / 2.0 > cy
                            && (p[2] as f64).min(b.bbox[2]) > (p[0] as f64).max(b.bbox[0])
                    })
                    .unwrap_or(blocks.len());
                blocks.insert(
                    at,
                    Block {
                        label: "Picture".into(),
                        bbox: p.map(|v| round1(v as f64)),
                        text: String::new(),
                    },
                );
            }
        } else if boxes.len() < 2 {
            markdown = Some(texts.join("\n"));
        }
        Ok(Page {
            lines: lines_out,
            markdown,
            blocks,
            rotation: 0,
            skew: 0.0,
            vertical: false,
            note,
            timings,
        })
    }
}

/// Index of the largest value, the first of ties.
fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best
}

/// `[N, 1, 12, 48]` ink thumbnails of line boxes for the order model: the box
/// with some page above and below, its aspect kept, cut at the right.
fn line_thumbs(gray: &Gray, boxes: &[Rect], interp: Interp) -> Vec<f32> {
    use graph::order::{THUMB_H, THUMB_W};
    let mut out = vec![0f32; boxes.len() * THUMB_H * THUMB_W];
    for (b, o) in boxes
        .iter()
        .zip(out.as_chunks_mut::<{ THUMB_H * THUMB_W }>().0)
    {
        let [x0, y0, x1, y1] = b.map(f64::from);
        let pad = THUMB_CONTEXT * (y1 - y0).max(2.0);
        let (a, z) = ((y0 - pad).max(0.0), (y1 + pad).min(gray.height as f64));
        let (c, d) = (x0.max(0.0), x1.min(gray.width as f64));
        let (a, z, c, d) = (a as usize, z as usize, c as usize, d as usize);
        if z < a + 2 || d < c + 1 {
            continue;
        }
        let crop = gray.crop(c, a, d, z);
        let w = py_round((crop.width * THUMB_H) as f64 / crop.height as f64);
        let w = w.clamp(1, THUMB_W as i64) as usize;
        let small = resize(&crop, w, THUMB_H, interp);
        for (y, o) in o.as_chunks_mut::<THUMB_W>().0.iter_mut().enumerate() {
            for (o, &v) in o.iter_mut().zip(small.row(y)) {
                *o = (255.0 - f32::from(v)) / 255.0;
            }
        }
    }
    out
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

/// Picture regions from the detector's picture channel (at half the input
/// scale `s`): 8-connected regions above `PICTURE_MIN`, at least
/// `PICTURE_MIN_AREA` of the page.
fn picture_boxes(
    logit: &[f32],
    h: usize,
    w: usize,
    s: f64,
    page_w: usize,
    page_h: usize,
) -> Vec<Rect> {
    let thr = (PICTURE_MIN / (1.0 - PICTURE_MIN)).ln();
    let mask: Vec<bool> = logit.iter().map(|&v| v > thr).collect();
    let (_, comps) = connected_components(&mask, w, h, true);
    let f = 2.0 / s;
    let min_area = PICTURE_MIN_AREA as f64 * (page_w * page_h) as f64;
    comps
        .iter()
        .filter_map(|c| {
            let b = [
                c.left as f64 * f,
                c.top as f64 * f,
                ((c.left + c.width) as f64 * f).min(page_w as f64),
                ((c.top + c.height) as f64 * f).min(page_h as f64),
            ];
            ((b[2] - b[0]) * (b[3] - b[1]) >= min_area).then(|| b.map(|v| v as f32))
        })
        .collect()
}

/// Lines without text of their own: leader-only lines are dropped; a lone
/// list marker joins the line that starts just after it on the same row.
fn tidy_lines(
    mut boxes: Vec<Rect>,
    mut rec: Vec<Reading>,
    rtl: bool,
    space: Option<u32>,
) -> (Vec<Rect>, Vec<Reading>) {
    let n = rec.len();
    let mut keep = vec![true; n];
    let h: Vec<f32> = boxes.iter().map(|b| b[3] - b[1]).collect();
    let w: Vec<f32> = boxes.iter().map(|b| b[2] - b[0]).collect();
    for i in 0..n {
        let core: String = rec[i].text.chars().filter(|&c| c != ' ').collect();
        if !core.is_empty() && core.chars().all(|c| LEADER_CHARS.contains(c)) {
            let wide = w[i] >= 3.0 * h[i];
            if core.chars().count() >= 3 || wide || !core.chars().any(|c| DASHES.contains(c)) {
                keep[i] = false;
            }
        }
    }
    for i in 0..n {
        let t = rec[i].text.trim().to_string();
        let bullet = t.chars().count() == 1 && BULLETS.contains(t.as_str());
        if !keep[i] || !(bullet || is_enumerator(&t)) {
            continue;
        }
        let mut best: Option<(usize, f32)> = None;
        for j in 0..n {
            if j == i || !keep[j] || rec[j].text.trim().is_empty() {
                continue;
            }
            let ov = boxes[i][3].min(boxes[j][3]) - boxes[i][1].max(boxes[j][1]);
            if ov < 0.5 * h[i].min(h[j]) {
                continue;
            }
            let gap = if rtl {
                boxes[i][0] - boxes[j][2]
            } else {
                boxes[j][0] - boxes[i][2]
            };
            if -0.3 * h[i] <= gap
                && gap <= MARKER_GAP * h[i].max(h[j])
                && best.is_none_or(|(_, g)| gap < g)
            {
                best = Some((j, gap));
            }
        }
        let Some((bj, _)) = best else {
            continue;
        };
        let toks = rec[i].toks.clone();
        let mut kj = rec[bj].toks.clone();
        let chars = matches!(kj.first(), Some((Tok::Ch(_), _)));
        let sp = if chars {
            Some(Tok::Ch(" ".into()))
        } else {
            space.map(Tok::Id)
        };
        if !rtl
            && !toks.is_empty()
            && !kj.is_empty()
            && let Some(sp) = sp
            && matches!(toks[0].0, Tok::Ch(_)) == chars
        {
            let x = ((boxes[i][2] + boxes[bj][0]) / 2.0) as f64;
            let mut merged = toks;
            merged.push((sp, x));
            merged.extend(kj);
            kj = merged;
        }
        rec[bj] = Reading {
            text: format!("{t} {}", rec[bj].text.trim()),
            conf: rec[bj].conf,
            toks: kj,
        };
        boxes[bj] = union(&boxes, &[i, bj]);
        keep[i] = false;
    }
    let idx: Vec<usize> = (0..n).filter(|&i| keep[i]).collect();
    (
        idx.iter().map(|&i| boxes[i]).collect(),
        idx.iter().map(|&i| rec[i].clone()).collect(),
    )
}

/// Grayscale pages of an image file (every frame of a multi-page TIFF is not
/// split: the first frame is read). Color is reduced with OpenCV's weights.
pub fn load_gray(path: &Path) -> Result<Gray> {
    let img = image::ImageReader::open(path)?
        .with_guessed_format()?
        .decode()
        .with_context(|| format!("{}: not a readable image", path.display()))?;
    Ok(to_gray(&img))
}

pub fn to_gray(img: &image::DynamicImage) -> Gray {
    use image::DynamicImage as D;
    let (w, h) = (img.width() as usize, img.height() as usize);
    match img {
        D::ImageLuma8(g) => Gray::new(w, h, g.as_raw().clone()),
        _ => {
            let rgb = img.to_rgb8();
            let data = rgb
                .pixels()
                .map(|p| {
                    let [r, g, b] = p.0.map(|v| v as u32);
                    ((r * 4899 + g * 9617 + b * 1868 + (1 << 13)) >> 14) as u8
                })
                .collect();
            Gray::new(w, h, data)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enumerators() {
        for t in ["1.", "12)", "a.", "B)", "(3)", "(b)", "(iv)"] {
            assert!(is_enumerator(t), "{t}");
        }
        for t in ["1.5", "(1", "ab.", "1234.", "(.)"] {
            assert!(!is_enumerator(t), "{t}");
        }
    }

    #[test]
    fn arange_matches_numpy() {
        assert_eq!(arange(-45.0, 45.0, 2.0).len(), 46);
        assert_eq!(arange(-2.0, 2.0, 0.5).len(), 9);
        assert_eq!(arange(0.5, 1.5, 0.1).len(), 11);
    }

    #[test]
    fn meta_keys_in_file_order() {
        let raw =
            r#"{"vocab": "x", "vocab_world": "a", "n": 1, "vocab_rtl": "b", "vocab_cjk": "c"}"#;
        assert_eq!(
            meta_key_order(raw, "vocab_"),
            vec!["vocab_world", "vocab_rtl", "vocab_cjk"]
        );
    }
}
