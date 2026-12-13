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

//! Learned temporal anti-aliasing.
//!
//! A hand-written TAA resolve takes the frame's one jittered sample a pixel,
//! the history warped along the motion, clips the history to the colours
//! around the pixel, and blends a fixed fraction of the new sample in. Every
//! one of those is a guess made once for every pixel: how far to trust the
//! history, how hard to clip it, how to rebuild the pixel from a sample that
//! is not at its centre. This network makes them per pixel:
//!
//! - a **3×3 reconstruction filter** for the current frame (softmax weights:
//!   a convex combination, so it can only filter, never invent),
//! - the **clip width**, as a multiple of the neighbourhood's standard
//!   deviation (variance clipping),
//! - the **blend** toward the new frame, never below 1 where there is no
//!   history.
//!
//! So the output is always a filtered sample blended with a clipped history:
//! the network steers a TAA resolve rather than painting pixels, which keeps
//! it from hallucinating detail and keeps it small. It sees the new frame,
//! the warped history, where history is missing, a depth-mismatch cue for
//! disocclusion, and the frame's jitter.
//!
//! Every op is one `rlx-shader` exports (convolutions, pooling, 2× resize,
//! concat, activations, broadcasting binaries), so the trained graph becomes
//! a WGSL shader: `rlx-bake <graph.json> --weights <w.safetensors> -o taa.rlx`
//! then `rlx-bake shader taa.rlx -o taa`.
//!
//! # Training
//!
//! On-policy: sequences are stepped frame by frame, and each frame's history
//! is the network's own output from the frame before, warped — exactly what it
//! will see when it runs. The loss is Charbonnier error against the reference
//! plus a flicker term: the frame-to-frame change against the reference's
//! change, both after warping, where there is history. Data comes from
//! threers' `examples/aa_dataset.rs` (`RLXAA001`).

use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rlx_autodiff::grad_with_loss;
use rlx_ir::op::{BinaryOp, ReduceOp};
use rlx_ir::{DType, Graph, GraphExt, NodeId, Op, Shape};
use rlx_runtime::{CompiledGraph, Device, Session};

// ---- data ----

/// Planes a frame in `RLXAA001`.
pub const PLANES: usize = 11;

/// One split of the dataset, in memory.
pub struct Sequences {
    pub size: usize,
    pub frames: usize,
    pub count: usize,
    data: Vec<f32>,
}

impl Sequences {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let mut f =
            std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut head = [0u8; 24];
        f.read_exact(&mut head)?;
        ensure!(
            &head[..8] == b"RLXAA001",
            "{} is not an RLXAA001 file",
            path.display()
        );
        let u = |i: usize| {
            u32::from_le_bytes([head[i], head[i + 1], head[i + 2], head[i + 3]]) as usize
        };
        let (size, frames, count, planes) = (u(8), u(12), u(16), u(20));
        ensure!(
            planes == PLANES,
            "{} planes a frame, expected {PLANES}",
            planes
        );
        let n = count * frames * planes * size * size;
        let mut data = vec![0f32; n];
        let mut buf = vec![0u8; 1 << 22];
        let mut at = 0;
        while at < n {
            let take = ((n - at) * 4).min(buf.len());
            f.read_exact(&mut buf[..take])?;
            for (k, b) in buf[..take].as_chunks::<4>().0.iter().enumerate() {
                data[at + k] = f32::from_le_bytes(*b);
            }
            at += take / 4;
        }
        Ok(Self {
            size,
            frames,
            count,
            data,
        })
    }

    /// Plane `p` of frame `t` of sequence `s`.
    pub fn plane(&self, s: usize, t: usize, p: usize) -> &[f32] {
        let px = self.size * self.size;
        let at = ((s * self.frames + t) * PLANES + p) * px;
        &self.data[at..at + px]
    }

    /// Planes `p..p+k` of a frame, cropped to `crop × crop` at `(x0, y0)`.
    pub fn crop(
        &self,
        s: usize,
        t: usize,
        p: usize,
        k: usize,
        (x0, y0): (usize, usize),
        crop: usize,
    ) -> Vec<f32> {
        let mut out = Vec::with_capacity(k * crop * crop);
        for c in 0..k {
            let plane = self.plane(s, t, p + c);
            for y in y0..y0 + crop {
                out.extend_from_slice(&plane[y * self.size + x0..y * self.size + x0 + crop]);
            }
        }
        out
    }
}

/// `img` (`c` planes of `size²`) sampled bilinearly at each pixel plus its
/// motion; and where that fell inside the image.
pub fn warp(img: &[f32], c: usize, size: usize, mx: &[f32], my: &[f32]) -> (Vec<f32>, Vec<bool>) {
    let px = size * size;
    let mut out = vec![0f32; c * px];
    let mut valid = vec![false; px];
    let last = (size - 1) as f32;
    for y in 0..size {
        for x in 0..size {
            let i = y * size + x;
            let (sx, sy) = (x as f32 + mx[i], y as f32 + my[i]);
            if !(0.0..=last).contains(&sx) || !(0.0..=last).contains(&sy) {
                continue;
            }
            valid[i] = true;
            let (x0, y0) = ((sx as usize).min(size - 2), (sy as usize).min(size - 2));
            let (fx, fy) = (sx - x0 as f32, sy - y0 as f32);
            for k in 0..c {
                let p = &img[k * px..(k + 1) * px];
                let at = |x: usize, y: usize| p[y * size + x];
                out[k * px + i] = at(x0, y0) * (1.0 - fx) * (1.0 - fy)
                    + at(x0 + 1, y0) * fx * (1.0 - fy)
                    + at(x0, y0 + 1) * (1.0 - fx) * fy
                    + at(x0 + 1, y0 + 1) * fx * fy;
            }
        }
    }
    (out, valid)
}

/// What the network sees on one frame of one sequence: colour (3), history
/// (3), no-history (1), cues (3: depth mismatch, jitter x, jitter y). History
/// is `prev` warped, `None` on a sequence's first frame.
pub struct FrameInputs {
    pub color: Vec<f32>,
    pub history: Vec<f32>,
    pub no_history: Vec<f32>,
    pub cues: Vec<f32>,
}

/// Builds a frame's inputs from the planes of a `size²` window of it:
/// `color` (3), `dist` (1), `motion` (2), `jitter`, and the previous output
/// and distance.
/// Take each pixel's motion from the nearest surface in its 3×3, as
/// threers' gather does (`fx_taa_gather`), so edges move with what is in
/// front. Set once, for training and evaluation alike.
pub static DILATE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `motion` with each pixel's taken from its 3×3 neighbour nearest the camera.
pub fn dilate_motion(dist: &[f32], motion: (&[f32], &[f32]), size: usize) -> (Vec<f32>, Vec<f32>) {
    let (mut mx, mut my) = (vec![0f32; size * size], vec![0f32; size * size]);
    for y in 0..size {
        for x in 0..size {
            let mut best = (f32::MAX, y * size + x);
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let (xx, yy) = (
                        (x as i32 + dx).clamp(0, size as i32 - 1),
                        (y as i32 + dy).clamp(0, size as i32 - 1),
                    );
                    let j = yy as usize * size + xx as usize;
                    if dist[j] < best.0 {
                        best = (dist[j], j);
                    }
                }
            }
            mx[y * size + x] = motion.0[best.1];
            my[y * size + x] = motion.1[best.1];
        }
    }
    (mx, my)
}

pub fn frame_inputs(
    color: &[f32],
    dist: &[f32],
    motion: (&[f32], &[f32]),
    jitter: (f32, f32),
    prev: Option<(&[f32], &[f32])>,
    size: usize,
) -> FrameInputs {
    let dilated;
    let motion = if DILATE.load(std::sync::atomic::Ordering::Relaxed) {
        dilated = dilate_motion(dist, motion, size);
        (dilated.0.as_slice(), dilated.1.as_slice())
    } else {
        motion
    };
    let px = size * size;
    let (mut history, mut no_history, mut cue) = (color.to_vec(), vec![1f32; px], vec![1f32; px]);
    if let Some((prev_out, prev_dist)) = prev {
        let (h, valid) = warp(prev_out, 3, size, motion.0, motion.1);
        let (pd, _) = warp(prev_dist, 1, size, motion.0, motion.1);
        for i in 0..px {
            if valid[i] {
                for k in 0..3 {
                    history[k * px + i] = h[k * px + i];
                }
                no_history[i] = 0.0;
                cue[i] = ((pd[i] - dist[i]).abs() / dist[i].max(1e-3) * 10.0).min(1.0);
            }
        }
    }
    let mut cues = cue;
    cues.extend(std::iter::repeat_n(jitter.0, px));
    cues.extend(std::iter::repeat_n(jitter.1, px));
    FrameInputs {
        color: color.to_vec(),
        history,
        no_history,
        cues,
    }
}

// ---- the network ----

/// A parameter: learned, or fixed (the reconstruction filter's shifts and
/// the sums, which are convolutions with constant weights so the exported
/// shader needs no reduction op).
#[derive(Clone)]
pub struct ParamSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub learned: bool,
}

/// Channel widths, and where they run.
///
/// `lite` moves the whole network down a level: its features run at half
/// and quarter resolution and its heads are upsampled to full, so only the
/// final resolve is per pixel — a tenth of the arithmetic, and none of the
/// full-resolution feature maps. `kernel` keeps the 3×3 reconstruction
/// filter; without it the new frame enters as it is, which saves its 27
/// shifted copies (the largest tensor at full resolution).
#[derive(Clone, Copy, Debug)]
pub struct Net {
    pub w0: usize,
    pub w1: usize,
    pub lite: bool,
    pub kernel: bool,
    /// Under `lite`, predict the reconstruction filter at full resolution:
    /// a small full-resolution branch (one 3×3 conv, 8 channels) beside the
    /// upsampled decoder. Fine texture is where a half-resolution filter
    /// loses detail.
    pub full_kernel: bool,
    /// Under `lite`, the features at a quarter of the resolution (inputs
    /// averaged 4×4) and the trunk one level deep there — a quarter of the
    /// lite network's arithmetic; frames divide by 4 as before.
    pub quarter: bool,
}

impl Default for Net {
    fn default() -> Self {
        Self {
            w0: 16,
            w1: 24,
            lite: false,
            kernel: true,
            full_kernel: false,
            quarter: false,
        }
    }
}

const IN: usize = 10;

impl Net {
    pub fn params(&self) -> Vec<ParamSpec> {
        let (w0, w1) = (self.w0, self.w1);
        let l = |name: &str, shape: &[usize]| ParamSpec {
            name: name.into(),
            shape: shape.to_vec(),
            learned: true,
        };
        let f = |name: &str, shape: &[usize]| ParamSpec {
            name: name.into(),
            shape: shape.to_vec(),
            learned: false,
        };
        // The filter's head sits where version-1 files have it, so they load.
        let mut v = vec![
            l("enc0", &[w0, IN, 3, 3]),
            l("enc0_b", &[1, w0, 1, 1]),
            l("enc1", &[w0, w0, 3, 3]),
            l("enc1_b", &[1, w0, 1, 1]),
        ];
        if !self.quarter {
            v.extend([
                l("mid0", &[w1, w0, 3, 3]),
                l("mid0_b", &[1, w1, 1, 1]),
                l("mid1", &[w1, w1, 3, 3]),
                l("mid1_b", &[1, w1, 1, 1]),
            ]);
        }
        let dec_in = if self.quarter { w0 + w0 } else { w1 + w0 };
        v.extend([l("dec", &[w0, dec_in, 3, 3]), l("dec_b", &[1, w0, 1, 1])]);
        if self.kernel {
            if self.full_kernel {
                v.extend([l("fk0", &[8, IN, 3, 3]), l("fk0_b", &[1, 8, 1, 1])]);
            }
            let inputs = if self.full_kernel { w0 + 8 } else { w0 };
            v.extend([
                l("head_k", &[9, inputs, 1, 1]),
                l("head_k_b", &[1, 9, 1, 1]),
            ]);
        }
        v.extend([
            l("head_a", &[1, w0, 1, 1]),
            l("head_a_b", &[1, 1, 1, 1]),
            l("head_g", &[1, w0, 1, 1]),
            l("head_g_b", &[1, 1, 1, 1]),
        ]);
        if self.kernel {
            v.extend([
                f("fixed_shift", &[27, 1, 3, 3]),
                f("fixed_sum9", &[1, 9, 1, 1]),
                f("fixed_sum27", &[3, 27, 1, 1]),
            ]);
        }
        v
    }

    /// Initial values: He-scaled weights, zero biases; the heads start as a
    /// plain TAA — mostly the centre tap, a tenth of the new frame, a clip of
    /// about two standard deviations.
    pub fn init(&self, seed: u64) -> Vec<Vec<f32>> {
        let mut state = seed | 1;
        let mut rand = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        };
        self.params()
            .iter()
            .map(|p| {
                let n: usize = p.shape.iter().product();
                match p.name.as_str() {
                    "fixed_shift" => (0..n)
                        .map(|i| if (i / 9) % 9 == i % 9 { 1.0 } else { 0.0 })
                        .collect(),
                    "fixed_sum9" => vec![1.0; n],
                    "fixed_sum27" => (0..n)
                        .map(|i| if i / 27 == (i % 27) / 9 { 1.0 } else { 0.0 })
                        .collect(),
                    "head_k_b" => (0..9).map(|k| if k == 4 { 3.0 } else { 0.0 }).collect(),
                    "head_a_b" => vec![-2.2],
                    name if name.ends_with("_b") => vec![0.0; n],
                    name if name.starts_with("head") => (0..n).map(|_| rand() * 0.01).collect(),
                    _ => {
                        let fan_in: usize = p.shape[1..].iter().product();
                        let scale = (6.0 / fan_in as f32).sqrt() * 0.5;
                        (0..n).map(|_| rand() * scale).collect()
                    }
                }
            })
            .collect()
    }

    /// The resolve, from the four inputs to the colour, `[n, 3, h, w]`.
    /// Parameters are named nodes (`params` order); returns the output and
    /// the learned parameters' nodes, for the gradient.
    pub fn forward(&self, g: &mut Graph, n: usize, h: usize, w: usize) -> (NodeId, Vec<NodeId>) {
        let s = |c: usize| Shape::new(&[n, c, h, w], DType::F32);
        let color = g.input("color", s(3));
        let history = g.input("history", s(3));
        let no_history = g.input("no_history", s(1));
        let cues = g.input("cues", s(3));
        let mut p: HashMap<String, NodeId> = HashMap::new();
        let mut learned = Vec::new();
        for spec in self.params() {
            let id = g.param(&spec.name, Shape::new(&spec.shape, DType::F32));
            if spec.learned {
                learned.push(id);
            }
            p.insert(spec.name, id);
        }
        let out = self.resolve(g, &p, (color, history, no_history, cues), n, h, w);
        (out, learned)
    }

    /// One frame's resolve from its inputs' nodes, with the parameters `p`
    /// (by name): what [`Net::forward`] builds once and the unrolled trainer
    /// once a frame, sharing the parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn resolve(
        &self,
        g: &mut Graph,
        p: &HashMap<String, NodeId>,
        (color, history, no_history, cues): (NodeId, NodeId, NodeId, NodeId),
        n: usize,
        h: usize,
        w: usize,
    ) -> NodeId {
        let conv = |g: &mut Graph, x: NodeId, name: &str, k: usize| {
            let pad = k / 2;
            let y = g.conv2d(x, p[name], [k, k], [1, 1], [pad, pad], [1, 1], 1);
            g.add(y, p[&format!("{name}_b")])
        };
        let x_full = g.concat_(vec![color, history, no_history, cues], 1);
        // Lite: everything up to the heads at half resolution and below.
        let f = self.feature_scale();
        let x = if f > 1 {
            g.pool2d(x_full, ReduceOp::Mean, [f, f], [f, f], [0, 0])
        } else {
            x_full
        };
        let (fh, fw) = (h / f, w / f);
        let mut conv_mut = conv;
        let d = self.trunk(g, x, n, fh, fw, &mut conv_mut);
        let conv = conv_mut;

        // A head at full resolution: upsampled from half under `lite`.
        let full = |g: &mut Graph, x: NodeId, c: usize| {
            let mut x = x;
            let mut at = (h / f, w / f);
            while at.0 < h {
                at = (at.0 * 2, at.1 * 2);
                x = g.add_node(
                    Op::ResizeNearest2x,
                    vec![x],
                    Shape::new(&[n, c, at.0, at.1], DType::F32),
                );
            }
            x
        };

        // Reconstruction filter: softmax over the 3×3 taps, as exp over a
        // sum (a convolution with ones), then applied to the shifted copies.
        let rebuilt = if self.kernel {
            let kl = if self.full_kernel {
                let f0 = conv(g, x_full, "fk0", 3);
                let f0 = g.relu(f0);
                let up = full(g, d, self.w0);
                let cat = g.concat_(vec![f0, up], 1);
                conv(g, cat, "head_k", 1)
            } else {
                conv(g, d, "head_k", 1)
            };
            let kl = g.clamp_(kl, -8.0, 8.0);
            let ek = g.exp(kl);
            let total = g.conv2d(ek, p["fixed_sum9"], [1, 1], [1, 1], [0, 0], [1, 1], 1);
            let wk = g.div(ek, total);
            let wk = if self.full_kernel { wk } else { full(g, wk, 9) };
            let shifted = g.conv2d(color, p["fixed_shift"], [3, 3], [1, 1], [1, 1], [1, 1], 3);
            let w27 = g.concat_(vec![wk, wk, wk], 1);
            let taps = g.mul(shifted, w27);
            g.conv2d(taps, p["fixed_sum27"], [1, 1], [1, 1], [0, 0], [1, 1], 1)
        } else {
            color
        };

        // Variance clip of the history around the new frame's neighbourhood.
        let mu = g.pool2d(color, ReduceOp::Mean, [3, 3], [1, 1], [1, 1]);
        let sq = g.mul(color, color);
        let m2 = g.pool2d(sq, ReduceOp::Mean, [3, 3], [1, 1], [1, 1]);
        let mu2 = g.mul(mu, mu);
        let var = g.sub(m2, mu2);
        let var = g.relu(var);
        let tiny = g.constant(1e-6, DType::F32);
        let var = g.add(var, tiny);
        let sigma = g.sqrt(var);
        let gl = conv(g, d, "head_g", 1);
        let gs = g.sigmoid(gl);
        let gs = full(g, gs, 1);
        let span = g.constant(2.25, DType::F32);
        let floor = g.constant(0.75, DType::F32);
        let gamma = g.mul(gs, span);
        let gamma = g.add(gamma, floor);
        let reach = g.mul(gamma, sigma);
        let lo = g.sub(mu, reach);
        let hi = g.add(mu, reach);
        let capped = binary(g, BinaryOp::Min, history, hi);
        let clipped = binary(g, BinaryOp::Max, capped, lo);

        // Blend toward the new frame; all of it where there is no history.
        let al = conv(g, d, "head_a", 1);
        let alpha = g.sigmoid(al);
        let alpha = full(g, alpha, 1);
        let alpha = binary(g, BinaryOp::Max, alpha, no_history);
        let step = g.sub(rebuilt, clipped);
        let moved = g.mul(alpha, step);
        g.add(clipped, moved)
    }

    /// Frame pixels a feature: 1, 2 under `lite`, 4 under `quarter`.
    pub fn feature_scale(&self) -> usize {
        match (self.lite, self.quarter) {
            (_, true) => 4,
            (true, false) => 2,
            _ => 1,
        }
    }

    /// The forward graph alone, `[n, 3, h, w]` out: what trains and what
    /// [`Runner`] runs.
    pub fn inference(&self, n: usize, h: usize, w: usize) -> Graph {
        let mut g = Graph::new("rlx_taa");
        let (out, _) = self.forward(&mut g, n, h, w);
        g.set_outputs(vec![out]);
        g
    }

    /// What is exported: the network up to its heads, without the per-pixel
    /// resolve, which a renderer does in one pass with [`compose`]'s math —
    /// so no full-resolution tensor is the network's.
    ///
    /// Outputs, at the heads' resolution (half under `lite`, full
    /// otherwise): `alpha` (the blend, before the no-history floor), `gamma`
    /// (the clip, as a sigmoid: the width is `0.75 + 2.25·gamma` standard
    /// deviations) and, with `kernel`, `kernel` (the nine softmax weights,
    /// row-major taps). Under `lite` the one input is `features`, `[n, 10,
    /// h/2, w/2]`: colour, history, no-history and cues — in that order, as
    /// [`frame_inputs`] makes them — averaged over 2×2; otherwise the four
    /// inputs of [`Net::forward`].
    pub fn heads(&self, n: usize, h: usize, w: usize) -> Graph {
        let mut g = Graph::new("rlx_taa_heads");
        let specs = self.params();
        let mut ids: HashMap<String, NodeId> = HashMap::new();
        let mut param = |g: &mut Graph, name: &str| {
            *ids.entry(name.to_string()).or_insert_with(|| {
                let spec = specs.iter().find(|s| s.name == name).expect("a parameter");
                g.param(name, Shape::new(&spec.shape, DType::F32))
            })
        };
        let s = |c: usize| Shape::new(&[n, c, h, w], DType::F32);
        let full_inputs = |g: &mut Graph| {
            let parts = vec![
                g.input("color", s(3)),
                g.input("history", s(3)),
                g.input("no_history", s(1)),
                g.input("cues", s(3)),
            ];
            g.concat_(parts, 1)
        };
        // Under `lite` the inputs are the features alone: a full-resolution
        // filter is computed by the renderer ([`compose_full_kernel`]).
        let x_full = (!self.lite).then(|| full_inputs(&mut g));
        let f = self.feature_scale();
        let x = if self.lite {
            g.input("features", Shape::new(&[n, IN, h / f, w / f], DType::F32))
        } else {
            x_full.unwrap()
        };
        let (fh, fw) = (h / f, w / f);
        let mut conv = |g: &mut Graph, x: NodeId, name: &str, k: usize| {
            let (wt, b) = (param(g, name), param(g, &format!("{name}_b")));
            let pad = k / 2;
            let y = g.conv2d(x, wt, [k, k], [1, 1], [pad, pad], [1, 1], 1);
            g.add(y, b)
        };
        let d = self.trunk(&mut g, x, n, fh, fw, &mut conv);
        let al = conv(&mut g, d, "head_a", 1);
        let alpha = g.sigmoid(al);
        let gl = conv(&mut g, d, "head_g", 1);
        let gamma = g.sigmoid(gl);
        let mut outs = vec![alpha, gamma];
        if self.kernel && self.full_kernel {
            // The decoder's features: the renderer's full-resolution filter
            // branch reads them, upsampled, with the inputs.
            outs.push(d);
        } else if self.kernel {
            let kl = conv(&mut g, d, "head_k", 1);
            let kl = g.clamp_(kl, -8.0, 8.0);
            let ek = g.exp(kl);
            let sum9 = param(&mut g, "fixed_sum9");
            let total = g.conv2d(ek, sum9, [1, 1], [1, 1], [0, 0], [1, 1], 1);
            outs.push(g.div(ek, total));
        }
        g.set_outputs(outs);
        g.name_output(0, "alpha");
        g.name_output(1, "gamma");
        if self.kernel {
            g.name_output(
                2,
                if self.full_kernel {
                    "decoder"
                } else {
                    "kernel"
                },
            );
        }
        g
    }

    /// Encoder, middle and decoder, from the concatenated inputs (at the
    /// features' resolution) to the decoder's output.
    fn trunk(
        &self,
        g: &mut Graph,
        x: NodeId,
        n: usize,
        fh: usize,
        fw: usize,
        conv: &mut impl FnMut(&mut Graph, NodeId, &str, usize) -> NodeId,
    ) -> NodeId {
        let e0 = conv(g, x, "enc0", 3);
        let e0 = g.relu(e0);
        let e1 = conv(g, e0, "enc1", 3);
        let e1 = g.relu(e1);
        if self.quarter {
            // One level: the decoder reads both encoder stages.
            let cat = g.concat_(vec![e1, e0], 1);
            let d = conv(g, cat, "dec", 3);
            return g.relu(d);
        }
        let down = g.pool2d(e1, ReduceOp::Mean, [2, 2], [2, 2], [0, 0]);
        let m0 = conv(g, down, "mid0", 3);
        let m0 = g.relu(m0);
        let m1 = conv(g, m0, "mid1", 3);
        let m1 = g.relu(m1);
        let up = g.add_node(
            Op::ResizeNearest2x,
            vec![m1],
            Shape::new(&[n, self.w1, fh, fw], DType::F32),
        );
        let cat = g.concat_(vec![up, e1], 1);
        let d = conv(g, cat, "dec", 3);
        g.relu(d)
    }
}

/// The per-pixel resolve [`Net::heads`] leaves to the renderer, on one
/// frame's planes (`size²` each): the heads (`alpha` and `gamma` at
/// `head_size²`, `kernel` at `kernel_size²`, upsampled nearest when half), the colour and the
/// history (display-encoded, 3 planes each) and no-history (1). Exactly
/// [`Net::forward`]'s tail — `tests` hold the two to each other.
///
/// - the reconstruction: `Σ kernel[k] · colour[x + tap k]`, taps outside the
///   frame contributing 0 (the convolution's zero padding), or the colour
///   itself without a kernel;
/// - the clip: mean and standard deviation of the colour over 3×3, over the
///   pixels that exist (`√(max(E[c²] − E[c]², 0) + 10⁻⁶)`), the history
///   clamped to mean ± (0.75 + 2.25·gamma)·sd;
/// - the blend: `clipped + max(alpha, no_history) · (rebuilt − clipped)`.
#[allow(clippy::too_many_arguments)]
pub fn compose(
    size: usize,
    head_size: usize,
    kernel_size: usize,
    alpha: &[f32],
    gamma: &[f32],
    kernel: Option<&[f32]>,
    color: &[f32],
    history: &[f32],
    no_history: &[f32],
) -> Vec<f32> {
    let px = size * size;
    let scale = size / head_size;
    let (kp, kscale) = (kernel_size * kernel_size, size / kernel_size.max(1));
    let mut out = vec![0f32; 3 * px];
    for y in 0..size {
        for x in 0..size {
            let i = y * size + x;
            let hi_ = (y / scale) * head_size + x / scale;
            let ki = (y / kscale) * kernel_size + x / kscale;
            let (a, g) = (alpha[hi_].max(no_history[i]), 0.75 + 2.25 * gamma[hi_]);
            for c in 0..3 {
                let plane = &color[c * px..(c + 1) * px];
                let (mut s1, mut s2, mut cnt, mut rebuilt) = (0f32, 0f32, 0f32, 0f32);
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let (xx, yy) = (x as i32 + dx, y as i32 + dy);
                        let inside = xx >= 0 && yy >= 0 && xx < size as i32 && yy < size as i32;
                        let v = if inside {
                            plane[yy as usize * size + xx as usize]
                        } else {
                            0.0
                        };
                        if inside {
                            s1 += v;
                            s2 += v * v;
                            cnt += 1.0;
                        }
                        if let Some(k) = kernel {
                            let tap = ((dy + 1) * 3 + dx + 1) as usize;
                            rebuilt += k[tap * kp + ki] * v;
                        }
                    }
                }
                if kernel.is_none() {
                    rebuilt = plane[i];
                }
                let mu = s1 / cnt;
                let sd = ((s2 / cnt - mu * mu).max(0.0) + 1e-6).sqrt();
                let clipped = history[c * px + i].min(mu + g * sd).max(mu - g * sd);
                out[c * px + i] = clipped + a * (rebuilt - clipped);
            }
        }
    }
    out
}

fn binary(g: &mut Graph, op: BinaryOp, a: NodeId, b: NodeId) -> NodeId {
    let shape =
        rlx_ir::shape::binary_shape(&g.node(a).shape, &g.node(b).shape).expect("broadcastable");
    g.binary(op, a, b, shape)
}

/// The full-resolution filter's weights, as [`export`] writes them
/// (`.compose`): `fk0` (8×10×3×3), its bias, `head_k` (9×(8+w0)), its bias.
pub struct FilterBranch<'a> {
    pub fk0: &'a [f32],
    pub fk0_b: &'a [f32],
    pub head_k: &'a [f32],
    pub head_k_b: &'a [f32],
}

/// [`compose`] for a `full_kernel` network, whose heads carry the decoder's
/// features (`w0` planes at `head_size²`) in place of the filter: the filter
/// is computed here, per pixel, as the network does — `fk0` over the ten
/// inputs (zero outside the frame), ReLU, then `head_k` over those eight and
/// the decoder's features at the pixel's texel, clamped to ±8, softmax.
#[allow(clippy::too_many_arguments)]
pub fn compose_full_kernel(
    size: usize,
    head_size: usize,
    alpha: &[f32],
    gamma: &[f32],
    decoder: &[f32],
    branch: &FilterBranch<'_>,
    color: &[f32],
    history: &[f32],
    no_history: &[f32],
    cues: &[f32],
) -> Vec<f32> {
    let px = size * size;
    let hp = head_size * head_size;
    let scale = size / head_size;
    let w0 = decoder.len() / hp;
    let input = |c: usize, x: i32, y: i32| -> f32 {
        if x < 0 || y < 0 || x >= size as i32 || y >= size as i32 {
            return 0.0;
        }
        let i = y as usize * size + x as usize;
        match c {
            0..=2 => color[c * px + i],
            3..=5 => history[(c - 3) * px + i],
            6 => no_history[i],
            _ => cues[(c - 7) * px + i],
        }
    };
    let mut kernel = vec![0f32; 9 * px];
    for y in 0..size {
        for x in 0..size {
            let i = y * size + x;
            let mut f0 = [0f32; 8];
            for (j, f) in f0.iter_mut().enumerate() {
                let mut acc = branch.fk0_b[j];
                for c in 0..IN {
                    for ky in 0..3 {
                        for kx in 0..3 {
                            acc += branch.fk0[((j * IN + c) * 3 + ky) * 3 + kx]
                                * input(c, x as i32 + kx as i32 - 1, y as i32 + ky as i32 - 1);
                        }
                    }
                }
                *f = acc.max(0.0);
            }
            let hi = (y / scale) * head_size + x / scale;
            let mut logits = [0f32; 9];
            for (t, l) in logits.iter_mut().enumerate() {
                let row = &branch.head_k[t * (8 + w0)..(t + 1) * (8 + w0)];
                let mut acc = branch.head_k_b[t];
                for j in 0..8 {
                    acc += row[j] * f0[j];
                }
                for m in 0..w0 {
                    acc += row[8 + m] * decoder[m * hp + hi];
                }
                *l = acc.clamp(-8.0, 8.0);
            }
            let total: f32 = logits.iter().map(|l| l.exp()).sum();
            for t in 0..9 {
                kernel[t * px + i] = logits[t].exp() / total;
            }
        }
    }
    compose(
        size,
        head_size,
        size,
        alpha,
        gamma,
        Some(&kernel),
        color,
        history,
        no_history,
    )
}

// ---- running it ----

/// The network compiled for a batch shape, with its weights.
pub struct Runner {
    net: Net,
    graph: CompiledGraph,
    pub shape: (usize, usize, usize),
}

impl Runner {
    pub fn new(net: Net, n: usize, h: usize, w: usize, device: Device) -> Self {
        let graph = Session::new(device).compile(net.inference(n, h, w));
        Self {
            net,
            graph,
            shape: (n, h, w),
        }
    }

    pub fn run(&mut self, params: &[Vec<f32>], x: &FrameBatch) -> Vec<f32> {
        for (spec, v) in self.net.params().iter().zip(params) {
            self.graph.set_param(&spec.name, v);
        }
        self.graph
            .run(&[
                ("color", &x.color),
                ("history", &x.history),
                ("no_history", &x.no_history),
                ("cues", &x.cues),
            ])
            .remove(0)
    }
}

/// A batch of [`FrameInputs`], concatenated in batch order.
#[derive(Default)]
pub struct FrameBatch {
    pub color: Vec<f32>,
    pub history: Vec<f32>,
    pub no_history: Vec<f32>,
    pub cues: Vec<f32>,
}

impl FrameBatch {
    pub fn push(&mut self, f: &FrameInputs) {
        self.color.extend_from_slice(&f.color);
        self.history.extend_from_slice(&f.history);
        self.no_history.extend_from_slice(&f.no_history);
        self.cues.extend_from_slice(&f.cues);
    }
}

// ---- training ----

#[derive(Clone, Copy, Debug)]
pub struct TrainConfig {
    pub learning_rate: f32,
    pub flicker_weight: f32,
    pub total_steps: u32,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            learning_rate: 1e-3,
            flicker_weight: 0.5,
            total_steps: 0,
        }
    }
}

pub struct Trainer {
    net: Net,
    graph: CompiledGraph,
    pub params: Vec<Vec<f32>>,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    step: u32,
    config: TrainConfig,
}

/// A training batch: the inputs, and per frame the reference, the
/// reference's own change since the last frame (warped), and where there is
/// history to compare against.
#[derive(Default)]
pub struct TrainBatch {
    pub x: FrameBatch,
    pub target: Vec<f32>,
    pub target_change: Vec<f32>,
}

impl Trainer {
    pub fn new(
        net: Net,
        n: usize,
        h: usize,
        w: usize,
        device: Device,
        config: TrainConfig,
    ) -> Self {
        let mut g = Graph::new("rlx_taa_loss");
        let (out, learned) = net.forward(&mut g, n, h, w);
        let s = |c: usize| Shape::new(&[n, c, h, w], DType::F32);
        let target = g.input("target", s(3));
        let target_change = g.input("target_change", s(3));
        let weight = g.input("flicker_weight", Shape::new(&[1], DType::F32));
        let history = g.node_id_by_name("history").expect("history input");
        let no_history = g.node_id_by_name("no_history").expect("no_history input");
        let eps = g.constant(1e-6, DType::F32);
        let charbonnier = |g: &mut Graph, d: NodeId| {
            let sq = g.mul(d, d);
            let sq = g.add(sq, eps);
            g.sqrt(sq)
        };
        // Error against the reference.
        let diff = g.sub(out, target);
        let err = charbonnier(&mut g, diff);
        let mut loss = g.mean(err, vec![0, 1, 2, 3], false);
        // Flicker: this frame's change against the reference's, where there
        // was history to change from.
        let change = g.sub(out, history);
        let off = g.sub(change, target_change);
        let fl = charbonnier(&mut g, off);
        let one = g.constant(1.0, DType::F32);
        let has = g.sub(one, no_history);
        let fl = binary(&mut g, BinaryOp::Mul, fl, has);
        let fl = g.mean(fl, vec![0, 1, 2, 3], false);
        let fl = g.mul(fl, weight);
        loss = g.add(loss, fl);
        g.set_outputs(vec![loss]);
        let backward = grad_with_loss(&g, &learned);
        let graph = Session::new(device).compile(backward);
        let params = net.init(0x7aa_5eed);
        let m = params.iter().map(|p| vec![0.0; p.len()]).collect();
        let v = params.iter().map(|p| vec![0.0; p.len()]).collect();
        Self {
            net,
            graph,
            params,
            m,
            v,
            step: 0,
            config,
        }
    }

    /// One Adam step; the loss before it.
    pub fn step(&mut self, b: &TrainBatch) -> Result<f32> {
        let specs = self.net.params();
        for (spec, v) in specs.iter().zip(&self.params) {
            self.graph.set_param(&spec.name, v);
        }
        let seed = [1.0f32];
        let weight = [self.config.flicker_weight];
        let out = self.graph.run(&[
            ("color", &b.x.color),
            ("history", &b.x.history),
            ("no_history", &b.x.no_history),
            ("cues", &b.x.cues),
            ("target", &b.target),
            ("target_change", &b.target_change),
            ("flicker_weight", &weight),
            ("d_output", &seed),
        ]);
        let loss = out
            .first()
            .and_then(|v| v.first())
            .copied()
            .unwrap_or(f32::NAN);
        if !loss.is_finite() {
            bail!("loss is {loss} at step {}", self.step);
        }
        let learned: Vec<usize> = specs
            .iter()
            .enumerate()
            .filter(|(_, s)| s.learned)
            .map(|(i, _)| i)
            .collect();
        ensure!(
            out.len() == learned.len() + 1,
            "{} gradients for {} parameters",
            out.len() - 1,
            learned.len()
        );
        self.step += 1;
        let (b1, b2, e) = (0.9f32, 0.999f32, 1e-8f32);
        let lr = self.learning_rate();
        let (c1, c2) = (
            1.0 - b1.powi(self.step as i32),
            1.0 - b2.powi(self.step as i32),
        );
        for (g, &i) in out[1..].iter().zip(&learned) {
            let (p, m, v) = (&mut self.params[i], &mut self.m[i], &mut self.v[i]);
            for j in 0..p.len() {
                let gj = g.get(j).copied().unwrap_or(0.0).clamp(-1.0, 1.0);
                m[j] = b1 * m[j] + (1.0 - b1) * gj;
                v[j] = b2 * v[j] + (1.0 - b2) * gj * gj;
                p[j] -= lr * (m[j] / c1) / ((v[j] / c2).sqrt() + e);
            }
        }
        Ok(loss)
    }

    /// Half-cosine from the configured rate to a twentieth of it.
    pub fn learning_rate(&self) -> f32 {
        let total = self.config.total_steps;
        if total == 0 {
            return self.config.learning_rate;
        }
        let t = (self.step as f32 / total as f32).min(1.0);
        let lo = self.config.learning_rate * 0.05;
        lo + (self.config.learning_rate - lo) * 0.5 * (1.0 + (std::f32::consts::PI * t).cos())
    }
}

// ---- training through the history ----

/// Where each pixel's history comes from, as rows of the previous frame
/// flattened to `[n·h·w, 3]`: the four bilinear corners' rows and weights.
/// Pixels whose motion leaves the frame get row 0 and weight 0 (the colour
/// stands in there; see [`UnrollTrainer`]).
#[derive(Clone, Default)]
pub struct WarpTable {
    pub rows: [Vec<f32>; 4],
    pub weights: [Vec<f32>; 4],
}

impl WarpTable {
    /// Append batch item `b`'s table (`size²` pixels) for this motion.
    pub fn push(&mut self, b: usize, size: usize, mx: &[f32], my: &[f32]) {
        let last = (size - 1) as f32;
        for y in 0..size {
            for x in 0..size {
                let i = y * size + x;
                let (sx, sy) = (x as f32 + mx[i], y as f32 + my[i]);
                if !(0.0..=last).contains(&sx) || !(0.0..=last).contains(&sy) {
                    for c in 0..4 {
                        self.rows[c].push(0.0);
                        self.weights[c].push(0.0);
                    }
                    continue;
                }
                let (x0, y0) = ((sx as usize).min(size - 2), (sy as usize).min(size - 2));
                let (fx, fy) = (sx - x0 as f32, sy - y0 as f32);
                let base = b * size * size;
                for (c, (dx, dy, wt)) in [
                    (0, 0, (1.0 - fx) * (1.0 - fy)),
                    (1, 0, fx * (1.0 - fy)),
                    (0, 1, (1.0 - fx) * fy),
                    (1, 1, fx * fy),
                ]
                .into_iter()
                .enumerate()
                {
                    self.rows[c].push((base + (y0 + dy) * size + x0 + dx) as f32);
                    self.weights[c].push(wt);
                }
            }
        }
    }
}

/// `prev` (`[n, 3, h, w]`) warped by `table`'s rows: a graph of transpose,
/// gather and weighted sum, so gradients reach the previous frame's output.
fn warp_node(
    g: &mut Graph,
    prev: NodeId,
    rows: [NodeId; 4],
    weights: [NodeId; 4],
    n: usize,
    h: usize,
    w: usize,
) -> NodeId {
    let m = n * h * w;
    let t = g.add_node(
        Op::Transpose {
            perm: vec![0, 2, 3, 1],
        },
        vec![prev],
        Shape::new(&[n, h, w, 3], DType::F32),
    );
    let table = g.reshape(t, vec![m as i64, 3], Shape::new(&[m, 3], DType::F32));
    let mut sum = None;
    for c in 0..4 {
        let picked = g.gather_(table, rows[c], 0);
        let weighted = binary(g, BinaryOp::Mul, picked, weights[c]);
        sum = Some(match sum {
            None => weighted,
            Some(acc) => g.add(acc, weighted),
        });
    }
    let flat = g.reshape(
        sum.unwrap(),
        vec![n as i64, h as i64, w as i64, 3],
        Shape::new(&[n, h, w, 3], DType::F32),
    );
    g.add_node(
        Op::Transpose {
            perm: vec![0, 3, 1, 2],
        },
        vec![flat],
        Shape::new(&[n, 3, h, w], DType::F32),
    )
}

/// One frame of an unrolled step: its inputs (the history is used on the
/// first frame only; later frames warp the one before through `table`), the
/// reference and the reference's change.
#[derive(Default)]
pub struct UnrollFrame {
    pub x: FrameBatch,
    pub target: Vec<f32>,
    pub target_change: Vec<f32>,
    pub table: WarpTable,
}

/// Training through `k` frames at once: each frame's history is the frame
/// before's output warped inside the graph, so a choice is paid for in the
/// frames it affects (a blend that takes too much of a noisy frame flickers
/// later) — what the one-frame trainer cannot see.
pub struct UnrollTrainer {
    net: Net,
    graph: CompiledGraph,
    pub params: Vec<Vec<f32>>,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    step: u32,
    config: TrainConfig,
    k: usize,
}

impl UnrollTrainer {
    pub fn new(
        net: Net,
        k: usize,
        n: usize,
        h: usize,
        w: usize,
        device: Device,
        config: TrainConfig,
    ) -> Self {
        let mut g = Graph::new("rlx_taa_unrolled");
        let s = |c: usize| Shape::new(&[n, c, h, w], DType::F32);
        let mut p: HashMap<String, NodeId> = HashMap::new();
        let mut learned = Vec::new();
        for spec in net.params() {
            let id = g.param(&spec.name, Shape::new(&spec.shape, DType::F32));
            if spec.learned {
                learned.push(id);
            }
            p.insert(spec.name, id);
        }
        let weight = g.input("flicker_weight", Shape::new(&[1], DType::F32));
        let eps = g.constant(1e-6, DType::F32);
        let one = g.constant(1.0, DType::F32);
        let m = n * h * w;
        let mut loss: Option<NodeId> = None;
        let mut prev_out: Option<NodeId> = None;
        for f in 0..k {
            let color = g.input(format!("color{f}"), s(3));
            let no_history = g.input(format!("no_history{f}"), s(1));
            let cues = g.input(format!("cues{f}"), s(3));
            let target = g.input(format!("target{f}"), s(3));
            let target_change = g.input(format!("target_change{f}"), s(3));
            let history = match prev_out {
                None => g.input("history0", s(3)),
                Some(prev) => {
                    let rows = [0, 1, 2, 3]
                        .map(|c| g.input(format!("rows{f}_{c}"), Shape::new(&[m], DType::F32)));
                    let weights = [0, 1, 2, 3].map(|c| {
                        g.input(format!("weights{f}_{c}"), Shape::new(&[m, 1], DType::F32))
                    });
                    let warped = warp_node(&mut g, prev, rows, weights, n, h, w);
                    // The colour where there is no history, as the one-frame
                    // inputs have it.
                    let has = g.sub(one, no_history);
                    let a = binary(&mut g, BinaryOp::Mul, warped, has);
                    let b = binary(&mut g, BinaryOp::Mul, color, no_history);
                    g.add(a, b)
                }
            };
            let out = net.resolve(&mut g, &p, (color, history, no_history, cues), n, h, w);
            let charbonnier = |g: &mut Graph, d: NodeId| {
                let sq = g.mul(d, d);
                let sq = g.add(sq, eps);
                g.sqrt(sq)
            };
            let diff = g.sub(out, target);
            let err = charbonnier(&mut g, diff);
            let err = g.mean(err, vec![0, 1, 2, 3], false);
            let change = g.sub(out, history);
            let off = g.sub(change, target_change);
            let fl = charbonnier(&mut g, off);
            let has = g.sub(one, no_history);
            let fl = binary(&mut g, BinaryOp::Mul, fl, has);
            let fl = g.mean(fl, vec![0, 1, 2, 3], false);
            let fl = g.mul(fl, weight);
            let frame = g.add(err, fl);
            loss = Some(match loss {
                None => frame,
                Some(l) => g.add(l, frame),
            });
            prev_out = Some(out);
        }
        let kf = g.constant(1.0 / k as f64, DType::F32);
        let total = g.mul(loss.unwrap(), kf);
        g.set_outputs(vec![total]);
        let backward = grad_with_loss(&g, &learned);
        let graph = Session::new(device).compile(backward);
        let params = net.init(0x7aa_5eed);
        let m = params.iter().map(|p| vec![0.0; p.len()]).collect();
        let v = params.iter().map(|p| vec![0.0; p.len()]).collect();
        Self {
            net,
            graph,
            params,
            m,
            v,
            step: 0,
            config,
            k,
        }
    }

    /// One Adam step over `frames` (exactly `k`); the loss before it.
    pub fn step(&mut self, frames: &[UnrollFrame]) -> Result<f32> {
        ensure!(
            frames.len() == self.k,
            "{} frames for an unroll of {}",
            frames.len(),
            self.k
        );
        let specs = self.net.params();
        for (spec, v) in specs.iter().zip(&self.params) {
            self.graph.set_param(&spec.name, v);
        }
        let names: Vec<String> = (0..self.k)
            .flat_map(|f| {
                let mut v = vec![
                    format!("color{f}"),
                    format!("no_history{f}"),
                    format!("cues{f}"),
                    format!("target{f}"),
                    format!("target_change{f}"),
                ];
                if f > 0 {
                    v.extend((0..4).map(|c| format!("rows{f}_{c}")));
                    v.extend((0..4).map(|c| format!("weights{f}_{c}")));
                }
                v
            })
            .collect();
        let seed = [1.0f32];
        let weight = [self.config.flicker_weight];
        let mut feeds: Vec<(&str, &[f32])> = vec![
            ("d_output", &seed),
            ("flicker_weight", &weight),
            ("history0", &frames[0].x.history),
        ];
        let mut at = 0;
        for (f, fr) in frames.iter().enumerate() {
            let mut vals: Vec<&[f32]> = vec![
                &fr.x.color,
                &fr.x.no_history,
                &fr.x.cues,
                &fr.target,
                &fr.target_change,
            ];
            if f > 0 {
                vals.extend(fr.table.rows.iter().map(|v| v.as_slice()));
                vals.extend(fr.table.weights.iter().map(|v| v.as_slice()));
            }
            for v in vals {
                feeds.push((names[at].as_str(), v));
                at += 1;
            }
        }
        let out = self.graph.run(&feeds);
        let loss = out
            .first()
            .and_then(|v| v.first())
            .copied()
            .unwrap_or(f32::NAN);
        if !loss.is_finite() {
            bail!("loss is {loss} at step {}", self.step);
        }
        let learned: Vec<usize> = specs
            .iter()
            .enumerate()
            .filter(|(_, s)| s.learned)
            .map(|(i, _)| i)
            .collect();
        ensure!(
            out.len() == learned.len() + 1,
            "{} gradients for {} parameters",
            out.len() - 1,
            learned.len()
        );
        self.step += 1;
        let lr = self.learning_rate();
        adam(
            &mut self.params,
            &mut self.m,
            &mut self.v,
            &out[1..],
            &learned,
            self.step,
            lr,
        );
        Ok(loss)
    }

    pub fn learning_rate(&self) -> f32 {
        cosine(self.config, self.step)
    }
}

fn cosine(config: TrainConfig, step: u32) -> f32 {
    if config.total_steps == 0 {
        return config.learning_rate;
    }
    let t = (step as f32 / config.total_steps as f32).min(1.0);
    let lo = config.learning_rate * 0.05;
    lo + (config.learning_rate - lo) * 0.5 * (1.0 + (std::f32::consts::PI * t).cos())
}

/// Adam with bias correction and gradients clipped to ±1 each.
fn adam(
    params: &mut [Vec<f32>],
    m: &mut [Vec<f32>],
    v: &mut [Vec<f32>],
    grads: &[Vec<f32>],
    learned: &[usize],
    step: u32,
    lr: f32,
) {
    let (b1, b2, e) = (0.9f32, 0.999f32, 1e-8f32);
    let (c1, c2) = (1.0 - b1.powi(step as i32), 1.0 - b2.powi(step as i32));
    for (g, &i) in grads.iter().zip(learned) {
        let (p, m, v) = (&mut params[i], &mut m[i], &mut v[i]);
        for j in 0..p.len() {
            let gj = g.get(j).copied().unwrap_or(0.0).clamp(-1.0, 1.0);
            m[j] = b1 * m[j] + (1.0 - b1) * gj;
            v[j] = b2 * v[j] + (1.0 - b2) * gj * gj;
            p[j] -= lr * (m[j] / c1) / ((v[j] / c2).sqrt() + e);
        }
    }
}

// ---- evaluating ----

/// A resolve to score: the raw frame, a plain TAA, threers' `Temporal`
/// resolve, or the network.
pub enum Method<'a> {
    Raw,
    Taa,
    Threers,
    Learned(&'a mut Runner, &'a [Vec<f32>]),
}

/// Mean error against the reference (frames 4 on, once history has
/// settled) and flicker (every frame with history: the change since the last
/// frame against the reference's, both warped), in 8-bit steps.
#[derive(Debug, Clone, Copy, Default)]
pub struct Score {
    pub error: f64,
    pub flicker: f64,
}

/// The hand-written resolve threers' `Temporal` level is built on: history
/// clipped to the 3×3 neighbourhood's range, a tenth of the new frame.
pub fn taa_resolve(color: &[f32], history: &[f32], no_history: &[f32], size: usize) -> Vec<f32> {
    let px = size * size;
    let mut out = vec![0f32; 3 * px];
    for y in 0..size {
        for x in 0..size {
            let i = y * size + x;
            for k in 0..3 {
                let c = &color[k * px..(k + 1) * px];
                if no_history[i] > 0.5 {
                    out[k * px + i] = c[i];
                    continue;
                }
                let (mut lo, mut hi) = (f32::MAX, f32::MIN);
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let (xx, yy) = (
                            (x as i32 + dx).clamp(0, size as i32 - 1),
                            (y as i32 + dy).clamp(0, size as i32 - 1),
                        );
                        let v = c[yy as usize * size + xx as usize];
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
                let h = history[k * px + i].clamp(lo, hi);
                out[k * px + i] = h + 0.1 * (c[i] - h);
            }
        }
    }
    out
}

fn srgb_decode(s: f32) -> f32 {
    let v = s.max(0.0);
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn srgb_encode(x: f32) -> f32 {
    let v = x.max(0.0);
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// threers' `TemporalAaPass` resolve (`fx_taa_resolve`, kind 114) at its
/// defaults — feedback 0.1, gamma 1 — on display-encoded planes, run in
/// linear light as the composer runs it: the history clipped toward the
/// centre of the 3×3 neighbourhood's YCoCg box (mean ± one deviation), then
/// blended with weights that fall with brightness.
pub fn threers_resolve(
    color: &[f32],
    history: &[f32],
    no_history: &[f32],
    size: usize,
) -> Vec<f32> {
    let px = size * size;
    let lin = |p: &[f32], i: usize| {
        [
            srgb_decode(p[i]),
            srgb_decode(p[px + i]),
            srgb_decode(p[2 * px + i]),
        ]
    };
    let ycocg = |c: [f32; 3]| {
        [
            0.25 * c[0] + 0.5 * c[1] + 0.25 * c[2],
            0.5 * c[0] - 0.5 * c[2],
            -0.25 * c[0] + 0.5 * c[1] - 0.25 * c[2],
        ]
    };
    let rgb = |c: [f32; 3]| [c[0] + c[1] - c[2], c[0] + c[2], c[0] - c[1] - c[2]];
    let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let mut out = vec![0f32; 3 * px];
    for y in 0..size {
        for x in 0..size {
            let i = y * size + x;
            let cur = lin(color, i);
            let result = if no_history[i] > 0.5 {
                cur
            } else {
                let (mut m1, mut m2) = ([0f32; 3], [0f32; 3]);
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        // The shader samples clamped to the edge.
                        let (xx, yy) = (
                            (x as i32 + dx).clamp(0, size as i32 - 1),
                            (y as i32 + dy).clamp(0, size as i32 - 1),
                        );
                        let q = ycocg(lin(color, yy as usize * size + xx as usize));
                        for k in 0..3 {
                            m1[k] += q[k];
                            m2[k] += q[k] * q[k];
                        }
                    }
                }
                let mut hist = ycocg(lin(history, i));
                let (mut centre, mut extent, mut off) = ([0f32; 3], [0f32; 3], [0f32; 3]);
                let mut most = 0f32;
                for k in 0..3 {
                    let mean = m1[k] / 9.0;
                    let sigma = (m2[k] / 9.0 - mean * mean).max(0.0).sqrt();
                    let (lo, hi) = (mean - sigma, mean + sigma);
                    centre[k] = (lo + hi) * 0.5;
                    extent[k] = ((hi - lo) * 0.5).max(1e-5);
                    off[k] = hist[k] - centre[k];
                    most = most.max((off[k] / extent[k]).abs());
                }
                if most > 1.0 {
                    for k in 0..3 {
                        hist[k] = centre[k] + off[k] / most;
                    }
                }
                let h = rgb(hist);
                let wc = 0.1 / (1.0 + luma(cur));
                let wh = 0.9 / (1.0 + luma([h[0].max(0.0), h[1].max(0.0), h[2].max(0.0)]));
                [0, 1, 2].map(|k| ((cur[k] * wc + h[k] * wh) / (wc + wh)).max(0.0))
            };
            for k in 0..3 {
                out[k * px + i] = srgb_encode(result[k]);
            }
        }
    }
    out
}

/// Scores `method` on every sequence of `data`, whole frames.
pub fn evaluate(data: &Sequences, mut method: Method<'_>, batch: usize) -> Score {
    let (size, frames) = (data.size, data.frames);
    let px = size * size;
    let (mut err, mut err_n, mut fl, mut fl_n) = (0f64, 0usize, 0f64, 0usize);
    let mut s0 = 0;
    while s0 < data.count {
        let seqs: Vec<usize> = (s0..(s0 + batch).min(data.count)).collect();
        s0 += batch;
        let mut prev: Vec<Option<(Vec<f32>, Vec<f32>)>> = vec![None; seqs.len()];
        for t in 0..frames {
            let inputs: Vec<FrameInputs> = seqs
                .iter()
                .zip(&prev)
                .map(|(&s, p)| {
                    let jitter = (data.plane(s, t, 6)[0], data.plane(s, t, 7)[0]);
                    frame_inputs(
                        &data.crop(s, t, 0, 3, (0, 0), size),
                        data.plane(s, t, 3),
                        (data.plane(s, t, 4), data.plane(s, t, 5)),
                        jitter,
                        p.as_ref().map(|(o, d)| (o.as_slice(), d.as_slice())),
                        size,
                    )
                })
                .collect();
            let outs: Vec<Vec<f32>> = match &mut method {
                Method::Raw => inputs.iter().map(|f| f.color.clone()).collect(),
                Method::Taa => inputs
                    .iter()
                    .map(|f| taa_resolve(&f.color, &f.history, &f.no_history, size))
                    .collect(),
                Method::Threers => inputs
                    .iter()
                    .map(|f| threers_resolve(&f.color, &f.history, &f.no_history, size))
                    .collect(),
                Method::Learned(runner, params) => {
                    let mut b = FrameBatch::default();
                    for f in &inputs {
                        b.push(f);
                    }
                    // The graph is compiled for a full batch: pad the last.
                    for _ in inputs.len()..runner.shape.0 {
                        b.push(&inputs[0]);
                    }
                    let all = runner.run(params, &b);
                    (0..inputs.len())
                        .map(|k| all[k * 3 * px..(k + 1) * 3 * px].to_vec())
                        .collect()
                }
            };
            for (k, &s) in seqs.iter().enumerate() {
                let reference = data.crop(s, t, 8, 3, (0, 0), size);
                if t >= 4 {
                    err += outs[k]
                        .iter()
                        .zip(&reference)
                        .map(|(a, b)| (a - b).abs() as f64)
                        .sum::<f64>();
                    err_n += 3 * px;
                }
                if let Some((p_out, _)) = &prev[k] {
                    let (mx, my) = (data.plane(s, t, 4), data.plane(s, t, 5));
                    let (wo, valid) = warp(p_out, 3, size, mx, my);
                    let (wr, _) = warp(&data.crop(s, t - 1, 8, 3, (0, 0), size), 3, size, mx, my);
                    for i in (0..px).filter(|&i| valid[i]) {
                        for c in 0..3 {
                            let j = c * px + i;
                            fl += (((outs[k][j] - wo[j]) - (reference[j] - wr[j])).abs()) as f64;
                            fl_n += 1;
                        }
                    }
                }
                prev[k] = Some((outs[k].clone(), data.plane(s, t, 3).to_vec()));
            }
        }
    }
    Score {
        error: err / err_n.max(1) as f64 * 255.0,
        flicker: fl / fl_n.max(1) as f64 * 255.0,
    }
}

// ---- files ----

/// Weights as `RLXTAA02`, the widths, the architecture flags (`lite` bit 0,
/// `kernel` bit 1), then each parameter as `u32 count, f32…`, in `params`
/// order.
pub fn save_weights(net: &Net, params: &[Vec<f32>], path: impl AsRef<Path>) -> Result<()> {
    let mut out = b"RLXTAA02".to_vec();
    out.extend_from_slice(&(net.w0 as u32).to_le_bytes());
    out.extend_from_slice(&(net.w1 as u32).to_le_bytes());
    out.extend_from_slice(
        &(net.lite as u32
            | (net.kernel as u32) << 1
            | (net.full_kernel as u32) << 2
            | (net.quarter as u32) << 3)
            .to_le_bytes(),
    );
    for v in params {
        out.extend_from_slice(&(v.len() as u32).to_le_bytes());
        for x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
    }
    std::fs::write(path, out)?;
    Ok(())
}

pub fn load_weights(path: impl AsRef<Path>) -> Result<(Net, Vec<Vec<f32>>)> {
    let b = std::fs::read(path)?;
    ensure!(
        b.len() > 16 && (&b[..8] == b"RLXTAA01" || &b[..8] == b"RLXTAA02"),
        "not an RLXTAA weights file"
    );
    let u = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]) as usize;
    // Version 1 is the full network with the filter.
    let (flags, mut at) = if &b[..8] == b"RLXTAA02" {
        (u(16), 20)
    } else {
        (2, 16)
    };
    let net = Net {
        w0: u(8),
        w1: u(12),
        lite: flags & 1 != 0,
        kernel: flags & 2 != 0,
        full_kernel: flags & 4 != 0,
        quarter: flags & 8 != 0,
    };
    let mut params = Vec::new();
    for spec in net.params() {
        let n = u(at);
        ensure!(
            n == spec.shape.iter().product::<usize>(),
            "{}: {n} values",
            spec.name
        );
        at += 4;
        params.push(
            (0..n)
                .map(|k| {
                    f32::from_le_bytes([
                        b[at + 4 * k],
                        b[at + 4 * k + 1],
                        b[at + 4 * k + 2],
                        b[at + 4 * k + 3],
                    ])
                })
                .collect(),
        );
        at += 4 * n;
    }
    Ok((net, params))
}

/// The heads graph ([`Net::heads`]) as JSON and the weights it uses as
/// safetensors — what `rlx-bake` reads to make a `.rlx`, which `rlx-bake
/// shader --dynamic` turns into WGSL. `h × w` is the largest frame it will
/// run at; the renderer does [`compose`].
pub fn export(net: &Net, params: &[Vec<f32>], h: usize, w: usize, prefix: &str) -> Result<()> {
    let g = net.heads(1, h, w);
    let used: std::collections::HashSet<String> = g
        .nodes()
        .iter()
        .filter_map(|n| {
            if let Op::Param { name } = &n.op {
                Some(name.clone())
            } else {
                None
            }
        })
        .collect();
    std::fs::write(format!("{prefix}.graph.json"), serde_json::to_string(&g)?)?;
    // The full-resolution filter branch, for the renderer's compose: a
    // header (`RTC1`, frame pixels a feature, the decoder's width), then
    // `fk0`, its bias, `head_k`, its bias. Empty for networks without one.
    let mut branch: Vec<u8> = Vec::new();
    if net.kernel && net.full_kernel {
        branch.extend_from_slice(b"RTC1");
        branch.extend_from_slice(&(net.feature_scale() as u32).to_le_bytes());
        branch.extend_from_slice(&(net.w0 as u32).to_le_bytes());
        for name in ["fk0", "fk0_b", "head_k", "head_k_b"] {
            let k = net
                .params()
                .iter()
                .position(|p| p.name == name)
                .expect("a branch parameter");
            for x in &params[k] {
                branch.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
    std::fs::write(format!("{prefix}.compose"), branch)?;
    let mut header = serde_json::Map::new();
    let mut body: Vec<u8> = Vec::new();
    for (spec, v) in net
        .params()
        .iter()
        .zip(params)
        .filter(|(s, _)| used.contains(&s.name))
    {
        let start = body.len();
        for x in v {
            body.extend_from_slice(&x.to_le_bytes());
        }
        header.insert(
            spec.name.clone(),
            serde_json::json!({"dtype": "F32", "shape": spec.shape, "data_offsets": [start, body.len()]}),
        );
    }
    let mut head = serde_json::to_vec(&serde_json::Value::Object(header))?;
    while !head.len().is_multiple_of(8) {
        head.push(b' ');
    }
    let mut file = (head.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&head);
    file.extend_from_slice(&body);
    std::fs::write(format!("{prefix}.safetensors"), file)?;
    Ok(())
}
