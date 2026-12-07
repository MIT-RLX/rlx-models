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

//! `config.json`: the `LoopMap(...)` constructor arguments, plus the widths
//! the released modules fix and this port reads from the tensors instead.

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::path::Path;

use rlx_depth_pro2::Weights;

/// ImageNet normalization of the encoder input.
pub const IMAGE_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
/// ImageNet standard deviation of the encoder input.
pub const IMAGE_STD: [f32; 3] = [0.229, 0.224, 0.225];
/// LayerNorm epsilon of every norm in the model (`layernormbf16`, heads).
pub const LN_EPS: f32 = 1e-5;
/// Pose encoding width: translation (3), quaternion x y z w (4), FoV (2).
pub const POSE_DIM: usize = 9;

/// `LoopMap.__init__` arguments (`config.json` on the Hub).
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct LoopMapConfig {
    /// Patch size of the encoder and the dense head.
    pub patch_size: usize,
    /// Token width `C`.
    pub embed_dim: usize,
    /// Aggregator layers (frame + inter-frame block pairs).
    pub depth: usize,
    /// Aggregator attention heads.
    pub num_heads: usize,
    /// Aggregator MLP ratio.
    pub mlp_ratio: f32,
    /// Register tokens per view (after the camera token).
    pub num_register_tokens: usize,
    /// Inter-frame blocks that attend over camera and register tokens only.
    pub register_attention_block_indices: Vec<usize>,
    /// Layers the heads read, shallowest first; the last is `depth - 1`.
    pub cached_layer_indices: Vec<usize>,
}

impl Default for LoopMapConfig {
    fn default() -> Self {
        Self {
            patch_size: 16,
            embed_dim: 1024,
            depth: 24,
            num_heads: 16,
            mlp_ratio: 4.0,
            num_register_tokens: 16,
            register_attention_block_indices: vec![2, 6, 9, 14, 20],
            cached_layer_indices: vec![4, 11, 17, 23],
        }
    }
}

impl LoopMapConfig {
    /// Read `config.json` (unknown keys such as `architectures` are ignored).
    pub fn from_file(path: &Path) -> Result<Self> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let cfg: Self =
            serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// The constructor's own checks.
    pub fn validate(&self) -> Result<()> {
        ensure!(self.depth >= 1, "depth must be at least 1");
        ensure!(
            self.embed_dim.is_multiple_of(self.num_heads),
            "embed_dim {} is not a multiple of num_heads {}",
            self.embed_dim,
            self.num_heads
        );
        ensure!(
            self.embed_dim.is_multiple_of(4 * self.num_heads),
            "the 2-D RoPE needs embed_dim divisible by 4·num_heads"
        );
        ensure!(
            self.cached_layer_indices.len() == 4,
            "the dense head reads exactly four cached layers"
        );
        ensure!(
            self.cached_layer_indices.windows(2).all(|w| w[0] < w[1]),
            "cached_layer_indices must be strictly increasing"
        );
        ensure!(
            self.cached_layer_indices.last() == Some(&(self.depth - 1)),
            "LoopMap requires the final aggregator layer to be cached"
        );
        ensure!(
            self.register_attention_block_indices
                .iter()
                .all(|&i| i < self.depth),
            "register_attention_block_indices out of range"
        );
        ensure!(
            self.patch_size.is_multiple_of(4),
            "the dense head decodes from 1/4 scale: patch_size must divide by 4"
        );
        Ok(())
    }

    /// Camera token plus register tokens: the tokens before the patches.
    pub fn patch_token_start(&self) -> usize {
        1 + self.num_register_tokens
    }

    /// Aggregator head width.
    pub fn head_dim(&self) -> usize {
        self.embed_dim / self.num_heads
    }

    /// Whether inter-frame block `idx` attends over camera + registers only.
    pub fn is_register_block(&self, idx: usize) -> bool {
        self.register_attention_block_indices.contains(&idx)
    }
}

/// Facts of the image encoder the released code fixes (DINOv3 ViT-L with
/// four storage tokens), read from the tensors so smaller test models work.
#[derive(Debug, Clone)]
pub struct EncoderDims {
    /// Transformer blocks.
    pub depth: usize,
    /// Attention heads (16 in the released encoder, whatever the width).
    pub heads: usize,
    /// Storage (register) tokens after the class token.
    pub storage_tokens: usize,
}

impl EncoderDims {
    /// Count the blocks and storage tokens under `image_encoder.patch_embed`.
    pub fn from_weights(w: &Weights) -> Result<Self> {
        let p = "image_encoder.patch_embed";
        let mut depth = 0;
        while w.has(&format!("{p}.blocks.{depth}.norm1.weight")) {
            depth += 1;
        }
        ensure!(depth > 0, "no encoder blocks under {p}.blocks");
        let storage_tokens = if w.has(&format!("{p}.storage_tokens")) {
            w.shape(&format!("{p}.storage_tokens"))?[1]
        } else {
            0
        };
        Ok(Self {
            depth,
            heads: 16,
            storage_tokens,
        })
    }

    /// Class token plus storage tokens.
    pub fn prefix(&self) -> usize {
        1 + self.storage_tokens
    }
}

/// Number of camera-head trunk blocks in the checkpoint (4 when released).
pub fn camera_trunk_depth(w: &Weights) -> usize {
    let mut n = 0;
    while w.has(&format!("camera_head.trunk.{n}.norm1.weight")) {
        n += 1;
    }
    n
}

/// Attention heads of the camera head (fixed at 16 in the release).
pub const CAMERA_HEAD_HEADS: usize = 16;
