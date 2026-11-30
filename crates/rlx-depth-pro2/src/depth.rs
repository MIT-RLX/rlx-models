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

//! The depth network (`DepthPro2.forward`) as one graph per frame count and
//! padded input size.
//!
//! ```text
//!   frames [T, 3, H, W] → trunk (Frame / Joint blocks) → 4 tapped token sets
//!     → reassemble: 1/16 tokens → 1/4, 1/8, 1/16, 1/32 feature maps
//!     → DPT decoder (low → high resolution fusion) → 1/2
//!     → head → inverse depth [T, 1, H, W]
//! ```
//!
//! Every stage after the trunk is per frame, so it runs batched over `T`.

use anyhow::{Result, ensure};
use rlx_ir::HirGraphExt;
use rlx_ir::hir::HirNodeId;
use std::collections::HashMap;

use crate::config::{DepthPro2Config, VitDims};
use crate::nn::Builder;
use crate::vit::{BlockMode, CachedInputs, Trunk};
use crate::weights::Weights;

/// A built depth graph.
pub struct DepthGraph {
    /// Input `"image"` `[frames, 3, height, width]`; output 0 is inverse
    /// depth `[frames, 1, height, width]`, then (with `taps`) the four tapped
    /// patch-token sets `[frames, N, C]`.
    pub graph: rlx_ir::Graph,
    /// Parameter blobs by name.
    pub params: HashMap<String, Vec<f32>>,
    /// Checkpoint tensors the build did not read. Non-empty means the graph
    /// does not describe this checkpoint.
    pub unused: Vec<String>,
}

/// The depth network's weights and shape facts.
#[derive(Debug, Clone)]
pub struct DepthModel {
    /// `config.json`.
    pub config: DepthPro2Config,
    /// The trunk, read from the weights.
    pub trunk: Trunk,
}

impl DepthModel {
    /// Read the trunk's shape from `weights` and check `config` against it.
    pub fn new(config: DepthPro2Config, weights: &Weights) -> Result<Self> {
        let dims = VitDims::from_weights(weights, "encoder", &config.backbone_preset)?;
        for &i in config
            .reassembled_blocks
            .iter()
            .chain(&config.cross_frame_blocks)
        {
            ensure!(
                i < dims.depth,
                "config names block {i}, the trunk has {}",
                dims.depth
            );
        }
        Ok(Self {
            config,
            trunk: Trunk::new("encoder", dims),
        })
    }

    /// Build for `frames` frames of `height × width` (multiples of 32).
    pub fn build(
        &self,
        weights: &Weights,
        frames: usize,
        height: usize,
        width: usize,
        taps: bool,
    ) -> Result<DepthGraph> {
        ensure!(frames > 0, "at least one frame");
        ensure!(
            height.is_multiple_of(crate::INPUT_MULTIPLE)
                && width.is_multiple_of(crate::INPUT_MULTIPLE),
            "input {height}×{width} must be padded to a multiple of {}",
            crate::INPUT_MULTIPLE
        );
        let cfg = &self.config;
        let dims = self.trunk.dims().clone();
        let np = dims.num_prefix();
        let mut b = Builder::new("depth_pro2", weights);
        let x = b.input("image", &[frames, 3, height, width]);

        // ── trunk ──
        let (mut tokens, grid) = self.trunk.embed(&mut b, x)?;
        let n = grid[0] * grid[1];
        let rope = self.trunk.rope(&mut b, grid, 1);
        let joint_rope = if frames > 1 && !cfg.cross_frame_blocks.is_empty() {
            self.trunk.rope(&mut b, grid, frames)
        } else {
            rope
        };
        let mut tapped = Vec::with_capacity(4);
        for idx in 0..dims.depth {
            let mode = if cfg.cross_frame_blocks.contains(&idx) {
                BlockMode::Joint
            } else {
                BlockMode::Frame
            };
            tokens = self
                .trunk
                .run_block(&mut b, idx, tokens, mode, rope, joint_rope)?;
            if cfg.reassembled_blocks.contains(&idx) {
                tapped.push(b.g().narrow_(tokens, 1, np, n));
            }
        }
        ensure!(tapped.len() == 4, "config taps {} blocks", tapped.len());

        let inverse_depth = decode(&mut b, &tapped, frames, grid, dims.embed_dim)?;
        ensure!(
            b.nchw(inverse_depth) == [frames, 1, height, width],
            "head produced {:?}",
            b.nchw(inverse_depth)
        );

        let mut outputs = vec![inverse_depth];
        if taps {
            outputs.extend(tapped);
        }
        let (graph, params, used) = b.finish(outputs)?;
        let unused = weights
            .names()
            .into_iter()
            .filter(|k| !used.contains(*k) && !k.starts_with("fov."))
            .map(str::to_string)
            .collect();
        Ok(DepthGraph {
            graph,
            params,
            unused,
        })
    }

    /// The one-frame graph of unbuffered streaming (`KVCache` with
    /// `window` frames, the current one included) for `height × width`
    /// (multiples of 32).
    ///
    /// The cache is a set of rolling buffers the graph updates itself, so it
    /// can stay on the device: per cross-frame block `j` (in
    /// `cross_frame_blocks` order) and for `window > 1`, inputs
    /// `"ring_k{j}"` / `"ring_v{j}"` `[1, (window − 1)·N, C]` (the previous
    /// frames' patch keys / values, oldest first) and `"ring_p{j}"`
    /// `[window − 1, P, C]` (their prefix tokens at that block). Slots not
    /// yet filled sit at the front, zero, and masked. Each run outputs the
    /// next rings — oldest frame dropped, this one appended — in the same
    /// order as the inputs, so output `1 + i` feeds input [`ring_names`]`[i]`.
    ///
    /// Other inputs: `"image"` `[1, 3, H, W]`, `"mask"` `[1, P + window·N]`,
    /// `"inv_count"` `[1, 1, 1]`. Output 0: inverse depth `[1, 1, H, W]`.
    pub fn build_cached(
        &self,
        weights: &Weights,
        height: usize,
        width: usize,
        window: usize,
    ) -> Result<DepthGraph> {
        ensure!(window >= 1, "window must be at least 1");
        ensure!(
            height.is_multiple_of(crate::INPUT_MULTIPLE)
                && width.is_multiple_of(crate::INPUT_MULTIPLE),
            "input {height}×{width} must be padded to a multiple of {}",
            crate::INPUT_MULTIPLE
        );
        let cfg = &self.config;
        let dims = self.trunk.dims().clone();
        let (np, c) = (dims.num_prefix(), dims.embed_dim);
        let mut b = Builder::new("depth_pro2_cached", weights);
        let x = b.input("image", &[1, 3, height, width]);
        let (mut tokens, grid) = self.trunk.embed(&mut b, x)?;
        let n = grid[0] * grid[1];
        let mask = b.input("mask", &[1, np + window * n]);
        let inv_count = b.input("inv_count", &[1, 1, 1]);
        let rope = self.trunk.rope(&mut b, grid, 1);
        let mut tapped = Vec::with_capacity(4);
        let mut cache_out = Vec::new();
        let mut j = 0;
        for idx in 0..dims.depth {
            if cfg.cross_frame_blocks.contains(&idx) {
                let ring = (window > 1).then(|| {
                    (
                        b.input(&format!("ring_k{j}"), &[1, (window - 1) * n, c]),
                        b.input(&format!("ring_v{j}"), &[1, (window - 1) * n, c]),
                        b.input(&format!("ring_p{j}"), &[window - 1, np, c]),
                    )
                });
                // The visible frames' prefix sum: empty slots are zero.
                let prefix_sum = match ring {
                    Some((_, _, rp)) => b.g().sum(rp, vec![0], true),
                    None => b.constant(
                        &format!("cache.zero_prefix{j}"),
                        vec![0.0; np * c],
                        &[1, np, c],
                    ),
                };
                let out = self.trunk.run_cached_block(
                    &mut b,
                    idx,
                    tokens,
                    rope,
                    CachedInputs {
                        past_k: ring.map(|r| r.0),
                        past_v: ring.map(|r| r.1),
                        prefix_sum,
                        inv_count,
                        mask,
                    },
                )?;
                if let Some((rk, rv, rp)) = ring {
                    let mut g = b.g();
                    // Drop the oldest frame, append this one.
                    let roll = |g: &mut rlx_ir::hir::HirMut<'_>, ring, axis, unit, cur| {
                        if window == 2 {
                            cur
                        } else {
                            let kept = g.narrow_(ring, axis, unit, (window - 2) * unit);
                            g.concat_(vec![kept, cur], axis)
                        }
                    };
                    let nk = roll(&mut g, rk, 1, n, out.k);
                    let nv = roll(&mut g, rv, 1, n, out.v);
                    let np_ = roll(&mut g, rp, 0, 1, out.prefix);
                    cache_out.extend([nk, nv, np_]);
                }
                tokens = out.tokens;
                j += 1;
            } else {
                tokens = self
                    .trunk
                    .run_block(&mut b, idx, tokens, BlockMode::Frame, rope, rope)?;
            }
            if cfg.reassembled_blocks.contains(&idx) {
                tapped.push(b.g().narrow_(tokens, 1, np, n));
            }
        }
        ensure!(tapped.len() == 4, "config taps {} blocks", tapped.len());
        let inverse_depth = decode(&mut b, &tapped, 1, grid, c)?;

        let mut outputs = vec![inverse_depth];
        outputs.extend(cache_out);
        let (graph, params, used) = b.finish(outputs)?;
        let unused = weights
            .names()
            .into_iter()
            .filter(|k| !used.contains(*k) && !k.starts_with("fov."))
            .map(str::to_string)
            .collect();
        Ok(DepthGraph {
            graph,
            params,
            unused,
        })
    }
}

/// The cached graph's ring inputs, in the order its outputs `1..` return
/// them (see [`DepthModel::build_cached`]); empty for `window == 1`.
pub fn ring_names(cross_frame_blocks: usize, window: usize) -> Vec<String> {
    if window < 2 {
        return Vec::new();
    }
    (0..cross_frame_blocks)
        .flat_map(|j| {
            [
                format!("ring_k{j}"),
                format!("ring_v{j}"),
                format!("ring_p{j}"),
            ]
        })
        .collect()
}

/// Tapped patch tokens `[T, N, C]` → reassemble → DPT decoder → head:
/// inverse depth `[T, 1, H, W]`.
fn decode(
    b: &mut Builder<'_>,
    tapped: &[HirNodeId],
    frames: usize,
    grid: [usize; 2],
    c: usize,
) -> Result<HirNodeId> {
    // ── reassemble: tokens → NCHW pyramid (1/4, 1/8, 1/16, 1/32) ──
    let mut pyramid = Vec::with_capacity(4);
    for (level, &tok) in tapped.iter().enumerate() {
        let map = {
            let mut g = b.g();
            let t = g.transpose_(tok, vec![0, 2, 1]);
            g.reshape_(
                t,
                vec![frames as i64, c as i64, grid[0] as i64, grid[1] as i64],
            )
        };
        let p = format!("encoder.reassemble.{level}");
        let y = b.conv(map, &format!("{p}.0"), 1, 0, true)?;
        let y = match level {
            0 | 1 => b.conv_transpose(y, &format!("{p}.1"), true)?,
            2 => y,
            _ => b.conv(y, &format!("{p}.1"), 2, 1, true)?,
        };
        pyramid.push(y);
    }

    // ── DPT decoder ──
    let last = pyramid.len() - 1;
    let top = b.conv(pyramid[last], &format!("decoder.convs.{last}"), 1, 1, false)?;
    let mut features = fusion(b, last, top, None)?;
    for i in (0..last).rev() {
        let skip = b.conv(pyramid[i], &format!("decoder.convs.{i}"), 1, 1, false)?;
        features = fusion(b, i, features, Some(skip))?;
    }

    // ── head: 1/2 → full resolution inverse depth ──
    let y = b.conv(features, "head.0", 1, 1, true)?;
    let y = b.conv_transpose(y, "head.1", true)?;
    let y = b.conv(y, "head.2", 1, 1, true)?;
    let y = b.g().relu(y);
    let y = b.conv(y, "head.4", 1, 0, true)?;
    Ok(b.g().relu(y))
}

/// `FeatureFusionBlock2d`: add the refined skip, refine, upsample 2×, 1×1.
fn fusion(
    b: &mut Builder<'_>,
    idx: usize,
    x: HirNodeId,
    skip: Option<HirNodeId>,
) -> Result<HirNodeId> {
    let p = format!("decoder.fusions.{idx}");
    let mut x = x;
    if let Some(s) = skip {
        let r = residual(b, &format!("{p}.resnet1"), s)?;
        x = b.g().add(x, r);
    }
    let x = residual(b, &format!("{p}.resnet2"), x)?;
    let x = b.conv_transpose(x, &format!("{p}.deconv"), false)?;
    b.conv(x, &format!("{p}.out_conv"), 1, 0, true)
}

/// `ResidualBlock(ReLU, Conv3×3, ReLU, Conv3×3)`.
fn residual(b: &mut Builder<'_>, prefix: &str, x: HirNodeId) -> Result<HirNodeId> {
    let r = b.g().relu(x);
    let r = b.conv(r, &format!("{prefix}.residual.1"), 1, 1, true)?;
    let r = b.g().relu(r);
    let r = b.conv(r, &format!("{prefix}.residual.3"), 1, 1, true)?;
    Ok(b.g().add(x, r))
}
