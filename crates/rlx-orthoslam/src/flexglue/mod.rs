// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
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

//! FlexGlue dense-to-sparse matching on RLX, in the mode OrthoSLAM uses: two
//! images without keypoints, both squashed to `size x size`, dense grid
//! correspondences in both directions, cycle-checked, and up to
//! `max_num_samples` matches drawn with RoMa v2's KDE balancing.
//!
//! The network (descriptor, transformer, head layers) runs as compiled RLX
//! graphs; the data-dependent readout (1.5-entmax window, bilinear sampling,
//! gating, sampling) runs on the host and mirrors `flexglue/utils/ops.py`.

pub mod graph;
pub mod weights;

use std::path::Path;

use anyhow::{Result, ensure};
use rand::Rng;
use rayon::prelude::*;
use rlx_runtime::{CompiledGraph, Device};

use graph::{DIM, FEATURE_DIM, HEAD_DIM, LAYERS, STRIDE};
pub use weights::Weights;

/// An RGB image, row-major `h x w x 3`.
#[derive(Debug, Clone)]
pub struct Rgb {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

/// Matches in image pixels with FlexGlue's convention (0 = left image edge).
#[derive(Debug, Clone, Default)]
pub struct Matches {
    pub kpts0: Vec<[f32; 2]>,
    pub kpts1: Vec<[f32; 2]>,
    pub scores: Vec<f32>,
    pub covisibility: f32,
}

/// Dense correspondences of one direction on the `h x w` feature grid.
#[derive(Debug, Clone)]
pub struct Dense {
    /// Normalized target position per cell, `[h * w][2]` in `[-1, 1]`.
    pub p2d: Vec<[f32; 2]>,
    pub confidence: Vec<f32>,
}

#[derive(Debug, Clone, Copy)]
pub struct MatchOptions {
    pub filter_threshold: f32,
    /// Cycle error in pixels of the descriptor input.
    pub max_distance_px: f32,
    pub max_num_samples: usize,
    pub kde_balance: bool,
}

impl Default for MatchOptions {
    fn default() -> Self {
        Self {
            filter_threshold: 0.1,
            max_distance_px: 3.0,
            max_num_samples: 5000,
            kde_balance: true,
        }
    }
}

const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

pub use crate::nn::compile;

pub struct FlexGlue {
    w: Weights,
    size: usize,
    hw: usize,
    descriptor: CompiledGraph,
    transformer: CompiledGraph,
    logits: CompiledGraph,
    offset: CompiledGraph,
    /// Per-stage wall time (ms) of the last [`FlexGlue::match_pair`].
    pub last_timing_ms: Vec<(&'static str, f64)>,
}

impl FlexGlue {
    /// Compiles the matcher for `size x size` descriptor inputs (OrthoSLAM: 640).
    pub fn new(mut weights: Weights, size: usize, device: Device) -> Result<Self> {
        // The single-layer export names the covisibility head `disambiguate`.
        weights.rename_infix(".disambiguate.", ".covisibility.");
        graph::check_weights(&weights)?;
        ensure!(
            size.is_multiple_of(32),
            "descriptor size must be divisible by 32"
        );
        let hw = size / STRIDE;
        let n = hw * hw;
        let (g, p) = graph::descriptor_graph(&weights, size)?;
        let descriptor = compile(g, p, device);
        let (g, p) = graph::transformer_graph(&weights, n, n)?;
        let transformer = compile(g, p, device);
        let (g, p) = graph::logits_graph(&weights, LAYERS, n, n)?;
        let logits = compile(g, p, device);
        let (g, p) = graph::offset_graph(&weights, LAYERS, n)?;
        let offset = compile(g, p, device);
        Ok(Self {
            w: weights,
            size,
            hw,
            descriptor,
            transformer,
            logits,
            offset,
            last_timing_ms: Vec::new(),
        })
    }

    pub fn load(path: &Path, size: usize, device: Device) -> Result<Self> {
        Self::new(Weights::load(path)?, size, device)
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// Normalized descriptor input `[3, s, s]`: bilinear squash
    /// (`align_corners=False`, no antialias) then ImageNet normalization.
    pub fn preprocess(&self, img: &Rgb) -> Vec<f32> {
        let s = self.size;
        let mx = graph::interp_matrix(img.w, s);
        let my = graph::interp_matrix(img.h, s);
        let taps = |m: &[f32], input: usize, o: usize| -> Vec<(usize, f32)> {
            (0..input)
                .filter(|&i| m[o * input + i] != 0.0)
                .map(|i| (i, m[o * input + i]))
                .collect()
        };
        let tx: Vec<_> = (0..s).map(|o| taps(&mx, img.w, o)).collect();
        let ty: Vec<_> = (0..s).map(|o| taps(&my, img.h, o)).collect();
        let mut out = vec![0f32; 3 * s * s];
        out.par_chunks_mut(s * s)
            .enumerate()
            .for_each(|(c, plane)| {
                for y in 0..s {
                    for x in 0..s {
                        let mut v = 0.0;
                        for &(iy, wy) in &ty[y] {
                            for &(ix, wx) in &tx[x] {
                                v += wy * wx * img.data[(iy * img.w + ix) * 3 + c] as f32 / 255.0;
                            }
                        }
                        plane[y * s + x] = (v - MEAN[c]) / STD[c];
                    }
                }
            });
        out
    }

    /// Dense features `[256, s/8, s/8]` of a normalized input.
    pub fn describe(&mut self, input: &[f32]) -> Vec<f32> {
        self.descriptor.run(&[("image", input)]).remove(0)
    }

    /// Rotary tables (`cos`, `sin` `[n, 1, 64]`) of the token grid.
    pub fn rotary_tables(&self) -> Result<(Vec<f32>, Vec<f32>)> {
        let (wr, rows, _) = self.w.matrix("matcher.posenc.Wr.weight")?;
        let h = self.hw;
        let m = h as f32;
        let mut cos = vec![0f32; h * h * HEAD_DIM];
        let mut sin = vec![0f32; h * h * HEAD_DIM];
        for y in 0..h {
            for x in 0..h {
                let (px, py) = (
                    (x as f32 + 0.5) / m * 2.0 - 1.0,
                    (y as f32 + 0.5) / m * 2.0 - 1.0,
                );
                let t = y * h + x;
                for i in 0..rows {
                    let a = wr[i * 2] * px + wr[i * 2 + 1] * py;
                    for k in 0..2 {
                        cos[t * HEAD_DIM + 2 * i + k] = a.cos();
                        sin[t * HEAD_DIM + 2 * i + k] = a.sin();
                    }
                }
            }
        }
        Ok((cos, sin))
    }

    /// Cross features `[n, 512]` of both images from their features `[256, h, w]`.
    pub fn decode_pair(&mut self, f0: &[f32], f1: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        let n = self.hw * self.hw;
        let tokens = |f: &[f32]| {
            let mut t = vec![0f32; n * FEATURE_DIM];
            for c in 0..FEATURE_DIM {
                for i in 0..n {
                    t[i * FEATURE_DIM + c] = f[c * n + i];
                }
            }
            t
        };
        let (t0, t1) = (tokens(f0), tokens(f1));
        let (cos, sin) = self.rotary_tables()?;
        let mut out = self.transformer.run(&[
            ("f0", &t0),
            ("f1", &t1),
            ("cos0", &cos),
            ("sin0", &sin),
            ("cos1", &cos),
            ("sin1", &sin),
        ]);
        let x1 = out.pop().unwrap();
        let x0 = out.pop().unwrap();
        Ok((x0, x1))
    }

    /// `sigmoid(covisibility(tokens))` averaged over both images.
    pub fn covisibility(&self, x0: &[f32], x1: &[f32]) -> f32 {
        let key = format!("matcher.heads.{LAYERS}.covisibility");
        let (Ok((w, _)), Ok((b, _))) = (
            self.w.get(&format!("{key}.weight")),
            self.w.get(&format!("{key}.bias")),
        ) else {
            return 1.0;
        };
        let score = |x: &[f32]| -> f32 {
            x.chunks(DIM)
                .map(|t| {
                    let z: f32 = t.iter().zip(w).map(|(a, c)| a * c).sum::<f32>() + b[0];
                    1.0 / (1.0 + (-z).exp())
                })
                .sum()
        };
        (score(x0) + score(x1)) / ((x0.len() + x1.len()) / DIM) as f32
    }

    /// Dense grid correspondences `i -> j` from the cross features.
    pub fn grid_correspondences(&mut self, xi: &[f32], xj: &[f32]) -> Dense {
        let (h, w) = (self.hw, self.hw);
        let n = h * w;
        let logits = self.logits.run(&[("query", xi), ("target", xj)]).remove(0);
        let grid: Vec<[f32; 2]> = (0..n)
            .map(|k| {
                let (x, y) = ((k % w) as f32, (k / w) as f32);
                [
                    (x + 0.5) / w as f32 * 2.0 - 1.0,
                    (y + 0.5) / h as f32 * 2.0 - 1.0,
                ]
            })
            .collect();
        let readout: Vec<([f32; 2], f32)> = logits
            .par_chunks(n)
            .map(|row| entmax15_window_readout(row, &grid, h, w, 512))
            .collect();
        // Offsets from the features at the coarse match.
        let mut f_match = vec![0f32; n * DIM];
        f_match
            .par_chunks_mut(DIM)
            .enumerate()
            .for_each(|(k, out)| {
                sample_tokens(xj, h, w, readout[k].0, out);
            });
        let mut outs = self.offset.run(&[("f_query", xi), ("f_match", &f_match)]);
        let matchability = outs.pop().unwrap();
        let bins = outs.pop().unwrap();
        let mut p2d = Vec::with_capacity(n);
        let mut confidence = Vec::with_capacity(n);
        for k in 0..n {
            let b = &bins[k * 36..(k + 1) * 36];
            let mut delta = [0f32; 2];
            for (axis, d) in delta.iter_mut().enumerate() {
                let l = &b[axis * 18..axis * 18 + 17];
                let mx = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = l.iter().map(|v| (v - mx).exp()).collect();
                let z: f32 = e.iter().sum();
                let mean: f32 = e.iter().enumerate().map(|(i, v)| i as f32 * v).sum::<f32>() / z;
                *d = (mean / 16.0 - 0.5) * 2.0;
            }
            let (pos, mass) = readout[k];
            p2d.push([
                pos[0] + delta[0] * 2.0 / w as f32,
                pos[1] + delta[1] * 2.0 / h as f32,
            ]);
            let m = 1.0 / (1.0 + (-matchability[k]).exp());
            confidence.push(m * mass);
        }
        Dense { p2d, confidence }
    }

    /// Border and cycle gates of both directions (`gate_dense`); returns the
    /// gated confidences.
    pub fn gate_dense(&self, d01: &Dense, d10: &Dense, opt: &MatchOptions) -> (Vec<f32>, Vec<f32>) {
        let (h, w) = (self.hw, self.hw);
        let size = self.size as f32;
        let gate = |di: &Dense, dj: &Dense| -> Vec<f32> {
            (0..h * w)
                .map(|k| {
                    let c = di.confidence[k];
                    if c < opt.filter_threshold {
                        return 0.0;
                    }
                    let src = [
                        ((k % w) as f32 + 0.5) / w as f32 * 2.0 - 1.0,
                        ((k / w) as f32 + 0.5) / h as f32 * 2.0 - 1.0,
                    ];
                    let p = di.p2d[k];
                    let dst = [(p[0] + 1.0) / 2.0 * size, (p[1] + 1.0) / 2.0 * size];
                    let inside = |q: [f32; 2]| q.iter().all(|v| *v > 0.0 && *v < size);
                    if !inside([(src[0] + 1.0) / 2.0 * size, (src[1] + 1.0) / 2.0 * size])
                        || !inside(dst)
                    {
                        return 0.0;
                    }
                    if opt.max_distance_px > 0.0 {
                        let back = sample_grid2(&dj.p2d, h, w, p);
                        let err = ((back[0] - src[0]).powi(2) + (back[1] - src[1]).powi(2)).sqrt()
                            / 2.0
                            * size;
                        if err >= opt.max_distance_px {
                            return 0.0;
                        }
                    }
                    c
                })
                .collect()
        };
        (gate(d01, d10), gate(d10, d01))
    }

    /// Full matching of two images (FlexGlue `match_pair` without keypoints).
    pub fn match_pair(
        &mut self,
        img0: &Rgb,
        img1: &Rgb,
        opt: &MatchOptions,
        rng: &mut impl Rng,
    ) -> Result<Matches> {
        let mut timing = Vec::new();
        let mut t = std::time::Instant::now();
        let mut lap = |name: &'static str, t: &mut std::time::Instant| {
            timing.push((name, t.elapsed().as_secs_f64() * 1e3));
            *t = std::time::Instant::now();
        };
        let (i0, i1) = (self.preprocess(img0), self.preprocess(img1));
        lap("preprocess", &mut t);
        let (f0, f1) = (self.describe(&i0), self.describe(&i1));
        lap("descriptor", &mut t);
        let (x0, x1) = self.decode_pair(&f0, &f1)?;
        lap("transformer", &mut t);
        let covisibility = self.covisibility(&x0, &x1);
        let d01 = self.grid_correspondences(&x0, &x1);
        let d10 = self.grid_correspondences(&x1, &x0);
        lap("head", &mut t);
        let (s0, s1) = self.gate_dense(&d01, &d10, opt);
        let m = self.sample_matches(img0, img1, &d01, &d10, &s0, &s1, opt, rng, covisibility);
        lap("sampling", &mut t);
        self.last_timing_ms = timing;
        Ok(m)
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_matches(
        &self,
        img0: &Rgb,
        img1: &Rgb,
        d01: &Dense,
        d10: &Dense,
        s0: &[f32],
        s1: &[f32],
        opt: &MatchOptions,
        rng: &mut impl Rng,
        covisibility: f32,
    ) -> Matches {
        let (h, w) = (self.hw, self.hw);
        let n = h * w;
        let src = |k: usize| {
            [
                ((k % w) as f32 + 0.5) / w as f32 * 2.0 - 1.0,
                ((k / w) as f32 + 0.5) / h as f32 * 2.0 - 1.0,
            ]
        };
        let denorm = |p: [f32; 2], img: &Rgb| {
            [
                (p[0] + 1.0) / 2.0 * img.w as f32,
                (p[1] + 1.0) / 2.0 * img.h as f32,
            ]
        };
        let mut k0 = Vec::with_capacity(2 * n);
        let mut k1 = Vec::with_capacity(2 * n);
        let mut pts = Vec::with_capacity(2 * n);
        for k in 0..n {
            k0.push(denorm(src(k), img0));
            k1.push(denorm(d01.p2d[k], img1));
            let s = src(k);
            pts.push([s[0], s[1], d01.p2d[k][0], d01.p2d[k][1]]);
        }
        for k in 0..n {
            k0.push(denorm(d10.p2d[k], img0));
            k1.push(denorm(src(k), img1));
            let s = src(k);
            pts.push([d10.p2d[k][0], d10.p2d[k][1], s[0], s[1]]);
        }
        let scores: Vec<f32> = s0.iter().chain(s1).copied().collect();
        let weights = if opt.kde_balance {
            kde_weights(&pts, &scores, opt.max_num_samples)
        } else {
            scores.clone()
        };
        let idx = sample_without_replacement(&weights, opt.max_num_samples.min(weights.len()), rng);
        let mut m = Matches {
            covisibility,
            ..Default::default()
        };
        for i in idx {
            if scores[i] > opt.filter_threshold {
                m.kpts0.push(k0[i]);
                m.kpts1.push(k1[i]);
                m.scores.push(scores[i]);
            }
        }
        m
    }
}

/// `sorted_entmax15_threshold` of scores sorted in descending order.
fn sorted_entmax15_threshold(ys: &[f32]) -> f32 {
    let (mut cs, mut cs2) = (0f32, 0f32);
    let mut taus = Vec::with_capacity(ys.len());
    for (i, &y) in ys.iter().enumerate() {
        cs += y;
        cs2 += y * y;
        let rho = (i + 1) as f32;
        let mean = cs / rho;
        let mean_sq = cs2 / rho;
        taus.push(
            mean - ((1.0 - rho * (mean_sq - mean * mean)) / rho)
                .max(0.0)
                .sqrt(),
        );
    }
    let support = taus.iter().zip(ys).filter(|(t, y)| *t <= *y).count().max(1);
    taus[support - 1]
}

/// `entmax15_window_readout` of one logits row: expected position in a 3 x 3
/// window around the argmax and its mass.
fn entmax15_window_readout(
    row: &[f32],
    grid: &[[f32; 2]],
    h: usize,
    w: usize,
    k: usize,
) -> ([f32; 2], f32) {
    let n = row.len();
    let (vmax, idx, tau) = if n > k {
        let mut order: Vec<u32> = (0..n as u32).collect();
        order.select_nth_unstable_by(k - 1, |a, b| row[*b as usize].total_cmp(&row[*a as usize]));
        let top = &mut order[..k];
        top.sort_unstable_by(|a, b| row[*b as usize].total_cmp(&row[*a as usize]).then(a.cmp(b)));
        let vmax = row[top[0] as usize];
        let ys: Vec<f32> = top
            .iter()
            .map(|&i| (row[i as usize] - vmax) / 2.0)
            .collect();
        (vmax, top[0] as usize, sorted_entmax15_threshold(&ys))
    } else {
        let (idx, vmax) =
            row.iter().enumerate().fold(
                (0, f32::NEG_INFINITY),
                |a, (i, &v)| if v > a.1 { (i, v) } else { a },
            );
        let mut ys: Vec<f32> = row.iter().map(|v| (v - vmax) / 2.0).collect();
        ys.sort_unstable_by(|a, b| b.total_cmp(a));
        (vmax, idx, sorted_entmax15_threshold(&ys))
    };
    let (cy, cx) = ((idx / w) as i64, (idx % w) as i64);
    let (mut pos, mut psum, mut mass) = ([0f32; 2], 0f32, 0f32);
    for dy in -1..=1i64 {
        for dx in -1..=1i64 {
            let (ny, nx) = (cy + dy, cx + dx);
            let inside = ny >= 0 && ny < h as i64 && nx >= 0 && nx < w as i64;
            let ni = (ny.clamp(0, h as i64 - 1) * w as i64 + nx.clamp(0, w as i64 - 1)) as usize;
            let p = ((row[ni] - vmax) / 2.0 - tau).max(0.0).powi(2);
            pos[0] += p * grid[ni][0];
            pos[1] += p * grid[ni][1];
            psum += p;
            if inside {
                mass += p;
            }
        }
    }
    ([pos[0] / psum, pos[1] / psum], mass)
}

/// `grid_sample` (bilinear, border padding, `align_corners=False`) of token
/// features `[h * w, DIM]` at a normalized point.
fn sample_tokens(x: &[f32], h: usize, w: usize, p: [f32; 2], out: &mut [f32]) {
    let ((x0, x1, ax), (y0, y1, ay)) = (taps(p[0], w), taps(p[1], h));
    for (c, o) in out.iter_mut().enumerate() {
        let v = |yy: usize, xx: usize| x[(yy * w + xx) * DIM + c];
        *o = (1.0 - ay) * ((1.0 - ax) * v(y0, x0) + ax * v(y0, x1))
            + ay * ((1.0 - ax) * v(y1, x0) + ax * v(y1, x1));
    }
}

/// Bilinear taps with border clamping of a normalized coordinate.
fn taps(p: f32, n: usize) -> (usize, usize, f32) {
    let u = (((p + 1.0) * n as f32 - 1.0) / 2.0).clamp(0.0, (n - 1) as f32);
    let i0 = u.floor() as usize;
    let i1 = (i0 + 1).min(n - 1);
    (i0, i1, u - i0 as f32)
}

/// `grid_sample` of a dense 2-channel correspondence grid at a normalized point.
fn sample_grid2(g: &[[f32; 2]], h: usize, w: usize, p: [f32; 2]) -> [f32; 2] {
    let ((x0, x1, ax), (y0, y1, ay)) = (taps(p[0], w), taps(p[1], h));
    let v = |yy: usize, xx: usize| g[yy * w + xx];
    let mut out = [0f32; 2];
    for (c, o) in out.iter_mut().enumerate() {
        *o = (1.0 - ay) * ((1.0 - ax) * v(y0, x0)[c] + ax * v(y0, x1)[c])
            + ay * ((1.0 - ax) * v(y1, x0)[c] + ax * v(y1, x1)[c]);
    }
    out
}

/// RoMa v2's balanced sampling weights (`kde_weights`) of 4D normalized
/// match points; zero for invalid (score 0) cells.
fn kde_weights(points: &[[f32; 4]], scores: &[f32], num_samples: usize) -> Vec<f32> {
    let (std, min_density, expansion) = (0.1f32, 5e-4f32, 4usize);
    let valid: Vec<f32> = scores.iter().map(|s| f32::from(*s > 0.0)).collect();
    let n_valid: f32 = valid.iter().sum();
    let pool = n_valid.min((expansion * num_samples) as f32);
    let scale = pool / n_valid.max(1.0);
    let min_support = min_density * pool;
    let density = lattice_kde(points, &valid, std);
    density
        .iter()
        .zip(&valid)
        .map(|(d, v)| {
            let d = d * scale;
            let b = if d < min_support {
                1e-7
            } else {
                1.0 / (d + 1.0)
            };
            b * v
        })
        .collect()
}

/// Weighted gaussian KDE of 4D points in `[-1, 1]` at themselves (splat to a
/// lattice, separable blur, tent read-back), as `ops.lattice_kde`.
fn lattice_kde(points: &[[f32; 4]], weights: &[f32], std: f32) -> Vec<f32> {
    const D: usize = 4;
    let pitch = std / 2.0;
    let size = (2.0 / pitch).ceil() as usize + 2;
    let strides = [size * size * size, size * size, size, 1];
    let mut lattice = vec![0f32; size.pow(D as u32)];
    let corners = |p: &[f32; 4]| {
        let mut base = [0usize; D];
        let mut frac = [0f32; D];
        for d in 0..D {
            let u = ((p[d] + 1.0) / pitch).clamp(0.0, size as f32 - 1.0 - 1e-4);
            base[d] = u.floor() as usize;
            frac[d] = u - base[d] as f32;
        }
        (0..1usize << D).map(move |c| {
            let mut idx = 0;
            let mut tent = 1.0;
            for d in 0..D {
                let bit = (c >> (D - 1 - d)) & 1;
                idx += (base[d] + bit) * strides[d];
                tent *= if bit == 1 { frac[d] } else { 1.0 - frac[d] };
            }
            (idx, tent)
        })
    };
    for (p, w) in points.iter().zip(weights) {
        if *w == 0.0 {
            continue;
        }
        for (idx, tent) in corners(p) {
            lattice[idx] += tent * w;
        }
    }
    let s = (std * std - pitch * pitch / 3.0).sqrt();
    let r = (3.0 * s / pitch).ceil() as i64;
    let kernel: Vec<f32> = (-r..=r)
        .map(|k| {
            let x = k as f32 * pitch;
            std / s * (-(x * x) / (2.0 * s * s)).exp()
        })
        .collect();
    for d in 0..D {
        let st = strides[d];
        let mut out = vec![0f32; lattice.len()];
        out.par_iter_mut().enumerate().for_each(|(i, o)| {
            let pos = (i / st) % size;
            let mut acc = 0.0;
            for (t, kv) in kernel.iter().enumerate() {
                let q = pos as i64 + t as i64 - r;
                if q >= 0 && (q as usize) < size {
                    acc += kv * lattice[i - pos * st + q as usize * st];
                }
            }
            *o = acc;
        });
        lattice = out;
    }
    points
        .par_iter()
        .map(|p| corners(p).map(|(idx, tent)| lattice[idx] * tent).sum())
        .collect()
}

/// `torch.multinomial(weights.clamp_min(1e-12), n, replacement=False)` via
/// exponential keys (Efraimidis-Spirakis).
fn sample_without_replacement(weights: &[f32], n: usize, rng: &mut impl Rng) -> Vec<usize> {
    let mut keys: Vec<(f64, usize)> = weights
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let u: f64 = rng.r#gen::<f64>().max(f64::MIN_POSITIVE);
            (-u.ln() / (*w as f64).max(1e-12), i)
        })
        .collect();
    if n < keys.len() {
        keys.select_nth_unstable_by(n, |a, b| a.0.total_cmp(&b.0));
        keys.truncate(n);
    }
    keys.into_iter().map(|(_, i)| i).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entmax_threshold_matches_definition() {
        // Support where tau <= y; (y - tau)_+^2 sums to 1.
        let ys = [0.0f32, -0.1, -0.3, -0.7, -2.0];
        let tau = sorted_entmax15_threshold(&ys);
        let s: f32 = ys.iter().map(|y| (y - tau).max(0.0).powi(2)).sum();
        assert!((s - 1.0).abs() < 1e-5, "{s}");
    }

    #[test]
    fn interp_matrix_rows_sum_to_one() {
        for (i, o) in [(20, 80), (1280, 640), (7, 3)] {
            let m = graph::interp_matrix(i, o);
            for r in 0..o {
                let s: f32 = m[r * i..(r + 1) * i].iter().sum();
                assert!((s - 1.0).abs() < 1e-6);
            }
        }
    }
}
