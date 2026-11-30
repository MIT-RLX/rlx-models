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

//! The focal-length estimator (`apple/DepthPro2-focal`, `FOVEstimator`).
//!
//! A DINOv3 ViT-S/16 trunk reads each frame resized to a short side of at
//! most 512 (and centre-cropped to 16:9 when wider). An attention head then
//! regresses the frame's horizontal and vertical field of view:
//!
//! ```text
//!   taps   = blocks 2, 5, 8, 11, all tokens; LayerNorm each, concat, proj → 248
//!   tokens = [query, prefix + prefix_embed, avgpool₂(patches) + sincos]
//!   logits = out(norm(2 ViT blocks(tokens))[0])              (T, 2)
//!   fov    = 1° + sigmoid(logits) · 178°
//! ```
//!
//! The graph stops at the logits. The rest is scalar host arithmetic: the
//! sigmoid, the crop correction and the median focal length.

use anyhow::{Context, Result, ensure};
use rlx_core::vision_ops_ir::avg_pool2d;
use rlx_ir::HirGraphExt;
use std::collections::HashMap;

use crate::config::{FOV_BACKBONE, FOV_SPEC, FovSpec, MlpKind, VitDims};
use crate::nn::Builder;
use crate::vit::{BlockMode, BlockSpec, Trunk, block};
use crate::weights::Weights;

/// LayerNorm epsilon of the head's timm `Block`s (timm's `LayerNorm`, 1e-6).
const HEAD_BLOCK_EPS: f32 = 1e-6;
/// Epsilon of `nn.LayerNorm` (the tap norms and the head's final norm).
const TORCH_LN_EPS: f32 = 1e-5;

/// A built focal-estimator graph.
pub struct FovGraph {
    /// Input `"image"` `[frames, 3, height, width]` (normalized, unresized);
    /// output the logits `[frames, 1, 2]`.
    pub graph: rlx_ir::Graph,
    /// Parameter blobs by name.
    pub params: HashMap<String, Vec<f32>>,
    /// Checkpoint tensors the build did not read.
    pub unused: Vec<String>,
}

/// How a `height × width` frame reaches the trunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FovInput {
    /// Resize target (`FOVEstimator.input_size`), before any crop.
    pub resized: [usize; 2],
    /// What the trunk sees after the centre crop.
    pub cropped: [usize; 2],
    /// Crop offset along the long axis.
    pub offset: usize,
}

impl FovInput {
    /// `FOVEstimator.input_size` and `resize` for a `height × width` frame.
    pub fn plan(spec: &FovSpec, height: usize, width: usize) -> Self {
        let short_in = height.min(width);
        let short = (short_in / 32 * 32).min(spec.max_short_side).max(32);
        let scale = short as f64 / short_in as f64;
        // Python's round() is round-half-to-even.
        let side = |s: usize| (((s as f64 * scale / 32.0).round_ties_even() as usize) * 32).max(32);
        let (nh, nw) = (side(height), side(width));
        let (lo, hi) = (nh.min(nw), nh.max(nw));
        if hi as f64 <= spec.max_aspect * lo as f64 {
            return Self {
                resized: [nh, nw],
                cropped: [nh, nw],
                offset: 0,
            };
        }
        let keep = (((spec.max_aspect * lo as f64) as usize) / 32 * 32).max(32);
        let offset = (hi - keep) / 2;
        let cropped = if nw > nh { [nh, keep] } else { [keep, nw] };
        Self {
            resized: [nh, nw],
            cropped,
            offset,
        }
    }

    /// Whether the frame is centre-cropped.
    pub fn is_cropped(&self) -> bool {
        self.cropped != self.resized
    }
}

/// The focal estimator's weights and shape facts.
#[derive(Debug, Clone)]
pub struct FovModel {
    /// The trunk, read from the weights.
    pub trunk: Trunk,
    /// The released estimator's fixed settings.
    pub spec: FovSpec,
    /// Head width.
    pub head_dim: usize,
    /// Head blocks.
    pub head_depth: usize,
}

impl FovModel {
    /// Read the shapes from `weights` (keys `trunk.*`, `head.*`; a combined
    /// checkpoint's `fov.` prefix must be stripped first).
    pub fn new(weights: &Weights) -> Result<Self> {
        let dims = VitDims::from_weights(weights, "trunk", FOV_BACKBONE)?;
        let spec = FOV_SPEC;
        ensure!(
            spec.tapped_blocks.iter().all(|&i| i < dims.depth),
            "focal trunk has {} blocks",
            dims.depth
        );
        let head_dim = *weights
            .shape("head.query")?
            .last()
            .context("head.query has no dims")?;
        let head_depth = (0..)
            .take_while(|i| weights.has(&format!("head.blocks.{i}.norm1.weight")))
            .count();
        ensure!(head_depth > 0, "no head.blocks.* in the focal checkpoint");
        ensure!(
            head_dim.is_multiple_of(4) && head_dim.is_multiple_of(spec.head_heads),
            "head width {head_dim}"
        );
        Ok(Self {
            trunk: Trunk::new("trunk", dims),
            spec,
            head_dim,
            head_depth,
        })
    }

    /// Build for `frames` frames of `height × width`.
    pub fn build(
        &self,
        weights: &Weights,
        frames: usize,
        height: usize,
        width: usize,
    ) -> Result<FovGraph> {
        let plan = FovInput::plan(&self.spec, height, width);
        let dims = self.trunk.dims().clone();
        let (np, c, dim) = (dims.num_prefix(), dims.embed_dim, self.head_dim);
        let mut b = Builder::new("depth_pro2_fov", weights);
        let x = b.input("image", &[frames, 3, height, width]);

        // ── resize (antialiased bilinear) + centre crop ──
        let [rh, rw] = plan.resized;
        let mut y = if [rh, rw] == [height, width] {
            x
        } else {
            b.g().resize_bilinear2d_aa(x, rh, rw, false)
        };
        if plan.is_cropped() {
            let [ch, cw] = plan.cropped;
            y = if cw < rw {
                b.g().narrow_(y, 3, plan.offset, cw)
            } else {
                b.g().narrow_(y, 2, plan.offset, ch)
            };
        }

        // ── trunk, tapping all tokens ──
        let (mut tokens, grid) = self.trunk.embed(&mut b, y)?;
        let rope = self.trunk.rope(&mut b, grid, 1);
        let mut taps = Vec::with_capacity(4);
        for idx in 0..dims.depth {
            let mode = if self.spec.prefix_frozen_blocks.contains(&idx) {
                BlockMode::FrozenPrefix
            } else {
                BlockMode::Frame
            };
            tokens = self
                .trunk
                .run_block(&mut b, idx, tokens, mode, rope, rope)?;
            if self.spec.tapped_blocks.contains(&idx) {
                taps.push(tokens);
            }
        }

        // ── head ──
        let mut normed = Vec::with_capacity(taps.len());
        for (i, &t) in taps.iter().enumerate() {
            normed.push(b.layer_norm(t, &format!("head.tap_norms.{i}"), TORCH_LN_EPS)?);
        }
        let cat = b.g().concat_(normed, 2);
        ensure!(b.dims(cat)[2] == 4 * c, "taps concat to {:?}", b.dims(cat));
        let z = b.linear(cat, "head.proj", true)?;
        let n = grid[0] * grid[1];
        let s = self.spec.pool_stride;
        let (ph, pw) = (grid[0] / s, grid[1] / s);
        ensure!(
            grid[0].is_multiple_of(s) && grid[1].is_multiple_of(s),
            "grid {grid:?} does not pool by {s}"
        );
        let prefix_embed = b.weight("head.prefix_embed", &[1, np, dim])?;
        let query = b.weight("head.query", &[1, 1, dim])?;
        let code = sincos_2d(ph, pw, dim);
        let code = b.constant("head.sincos", code, &[ph * pw, dim]);
        let seq = {
            let mut g = b.g();
            let prefix = g.narrow_(z, 1, 0, np);
            let prefix = g.add(prefix, prefix_embed);
            let patches = g.narrow_(z, 1, np, n);
            let patches = g.transpose_(patches, vec![0, 2, 1]);
            let patches = g.reshape_(
                patches,
                vec![frames as i64, dim as i64, grid[0] as i64, grid[1] as i64],
            );
            let pooled = avg_pool2d(
                &mut g,
                patches,
                [s, s],
                [s, s],
                frames,
                dim,
                grid[0],
                grid[1],
            );
            let pooled = g.reshape_(pooled, vec![frames as i64, dim as i64, (ph * pw) as i64]);
            let pooled = g.transpose_(pooled, vec![0, 2, 1]);
            let pooled = g.add(pooled, code);
            let query = g.expand_(query, vec![frames as i64, 1, dim as i64]);
            g.concat_(vec![query, prefix, pooled], 1)
        };
        let spec = BlockSpec {
            heads: self.spec.head_heads,
            eps: HEAD_BLOCK_EPS,
            mlp: MlpKind::Gelu,
        };
        let mut h = seq;
        for i in 0..self.head_depth {
            h = block(&mut b, &format!("head.blocks.{i}"), h, spec, None)?;
        }
        let h = b.layer_norm(h, "head.norm", TORCH_LN_EPS)?;
        let first = b.g().narrow_(h, 1, 0, 1);
        let logits = b.linear(first, "head.out", true)?;

        let (graph, params, used) = b.finish(vec![logits])?;
        let unused = weights
            .names()
            .into_iter()
            .filter(|k| !used.contains(*k))
            .map(str::to_string)
            .collect();
        Ok(FovGraph {
            graph,
            params,
            unused,
        })
    }

    /// Per-frame `(horizontal, vertical)` field of view in degrees of the
    /// *full* `height × width` frames, from the graph's logits.
    pub fn fov_degrees(&self, logits: &[f32], height: usize, width: usize) -> Vec<[f32; 2]> {
        let plan = FovInput::plan(&self.spec, height, width);
        let span = self.spec.max_fov_deg - self.spec.min_fov_deg;
        logits
            .as_chunks::<2>()
            .0
            .iter()
            .map(|l| {
                let deg = [
                    self.spec.min_fov_deg + sigmoid(l[0]) * span,
                    self.spec.min_fov_deg + sigmoid(l[1]) * span,
                ];
                if !plan.is_cropped() {
                    return deg;
                }
                let [fh, fw] = plan.resized;
                let [ch, cw] = plan.cropped;
                let crop_in_source = [
                    ch as f64 * height as f64 / fh as f64,
                    cw as f64 * width as f64 / fw as f64,
                ];
                crop_angles_to_full(deg, crop_in_source, [height as f64, width as f64])
            })
            .collect()
    }
}

/// `median_focal_length_px`: the lower median of the frames' FoVs, through
/// the shorter side.
pub fn median_focal_length_px(fov_deg: &[[f32; 2]], height: usize, width: usize) -> f32 {
    let lower_median = |axis: usize| {
        let mut v: Vec<f32> = fov_deg.iter().map(|f| f[axis]).collect();
        v.sort_by(f32::total_cmp);
        v[(v.len() - 1) / 2]
    };
    if width < height {
        0.5 * width as f32 / (lower_median(0).to_radians() / 2.0).tan()
    } else {
        0.5 * height as f32 / (lower_median(1).to_radians() / 2.0).tan()
    }
}

/// `crop_angles_to_full`: the (h, v) FoV of a centred crop → the full
/// frame's at the same focal length (f32, as the reference computes it).
fn crop_angles_to_full(deg: [f32; 2], crop_hw: [f64; 2], full_hw: [f64; 2]) -> [f32; 2] {
    let [ch, cw] = crop_hw.map(|v| v as f32);
    let [h, w] = full_hw.map(|v| v as f32);
    let fx = (cw / 2.0) / (deg[0].to_radians() / 2.0).tan();
    let fy = (ch / 2.0) / (deg[1].to_radians() / 2.0).tan();
    [
        (2.0 * ((w / 2.0) / fx).atan()).to_degrees(),
        (2.0 * ((h / 2.0) / fy).atan()).to_degrees(),
    ]
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `sincos_2d`: a `(gh·gw, dim)` code; both axes scale by the longer side.
/// Mirrors torch's f32 arithmetic, including `linspace`'s two-sided fill.
pub fn sincos_2d(gh: usize, gw: usize, dim: usize) -> Vec<f32> {
    let q = dim / 4;
    let g = gh.max(gw) as f32;
    let axis = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (i as f32 + 0.5 - n as f32 / 2.0) / g)
            .collect()
    };
    let (ys, xs) = (axis(gh), axis(gw));
    let step = 7.0f32 / (q as f32 - 1.0);
    let freq: Vec<f32> = (0..q)
        .map(|i| {
            let e = if i < q / 2 {
                i as f32 * step
            } else {
                7.0 - (q - 1 - i) as f32 * step
            };
            std::f32::consts::PI * 2f32.powf(e)
        })
        .collect();
    let mut out = Vec::with_capacity(gh * gw * dim);
    for &y in &ys {
        for &x in &xs {
            out.extend(freq.iter().map(|f| (y * f).sin()));
            out.extend(freq.iter().map(|f| (y * f).cos()));
            out.extend(freq.iter().map(|f| (x * f).sin()));
            out.extend(freq.iter().map(|f| (x * f).cos()));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference's own arithmetic, worked by hand.
    #[test]
    fn input_plan_matches_the_reference() {
        // 250×330: short 224, scale 0.896 → 224 × round(9.24)·32 = 288; 288 ≤ 1.7778·224.
        let p = FovInput::plan(&FOV_SPEC, 250, 330);
        assert_eq!(p.resized, [224, 288]);
        assert!(!p.is_cropped());
        // 200×420: short 192, scale 0.96 → 192 × round(12.6)·32 = 416 > 341.3 → keep 320.
        let p = FovInput::plan(&FOV_SPEC, 200, 420);
        assert_eq!(p.resized, [192, 416]);
        assert_eq!(p.cropped, [192, 320]);
        assert_eq!(p.offset, 48);
        // Portrait crops the height.
        let p = FovInput::plan(&FOV_SPEC, 420, 200);
        assert_eq!(p.cropped, [320, 192]);
        // A large photo is capped at a 512 short side, never upsampled.
        let p = FovInput::plan(&FOV_SPEC, 3024, 4032);
        assert_eq!(p.resized, [512, 672]);
    }

    #[test]
    fn crop_correction_is_identity_on_the_full_frame() {
        let d = crop_angles_to_full([60.0, 45.0], [100.0, 200.0], [100.0, 200.0]);
        assert!(
            (d[0] - 60.0).abs() < 1e-4 && (d[1] - 45.0).abs() < 1e-4,
            "{d:?}"
        );
        // A crop of half the width sees a narrower angle than the full frame.
        let d = crop_angles_to_full([60.0, 45.0], [100.0, 100.0], [100.0, 200.0]);
        assert!(d[0] > 60.0, "{d:?}");
    }

    #[test]
    fn median_is_the_lower_one() {
        let f = [[10.0, 40.0], [30.0, 60.0]];
        // Landscape → vertical FoV, lower median 40°.
        let want = 0.5 * 100.0 / (40f32.to_radians() / 2.0).tan();
        assert!((median_focal_length_px(&f, 100, 200) - want).abs() < 1e-3);
    }

    #[test]
    fn sincos_layout() {
        let c = sincos_2d(2, 4, 8);
        assert_eq!(c.len(), 2 * 4 * 8);
        // Patch (0, 0): y = (0.5 − 1)/4, frequency 0 = π.
        let y = -0.125f32;
        assert!((c[0] - (y * std::f32::consts::PI).sin()).abs() < 1e-7);
        assert!((c[2] - (y * std::f32::consts::PI).cos()).abs() < 1e-7);
    }
}
