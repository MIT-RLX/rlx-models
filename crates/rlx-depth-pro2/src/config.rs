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

//! Depth Pro 2 configuration: the checkpoint's `config.json` plus the facts
//! about the timm backbone it names, the rest read from the weights.

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use std::path::Path;

use crate::weights::Weights;

/// ImageNet per-channel mean (`depth_pro_2.model.IMAGENET_MEAN`).
pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
/// ImageNet per-channel standard deviation.
pub const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
/// Inputs are replicate-padded to a multiple of this (`INPUT_MULTIPLE`).
pub const INPUT_MULTIPLE: usize = 32;

/// The checkpoint's `config.json`, field for field.
#[derive(Debug, Clone, Deserialize)]
pub struct DepthPro2Config {
    /// timm architecture name, e.g. `vit_small_patch16_dinov3`.
    pub backbone_preset: String,
    /// Zero-based blocks whose outputs feed the four pyramid levels.
    pub reassembled_blocks: Vec<usize>,
    /// Zero-based blocks that attend across frames.
    pub cross_frame_blocks: Vec<usize>,
    /// Channel counts of the four pyramid levels, highest resolution first.
    pub dims_reassemble: Vec<usize>,
    /// Channel count of every decoder stage.
    pub dim_decoder: usize,
}

impl DepthPro2Config {
    /// Read `config.json`.
    pub fn from_file(path: &Path) -> Result<Self> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_json(&text)
    }

    /// Parse `config.json` text.
    pub fn from_json(text: &str) -> Result<Self> {
        let cfg: Self = serde_json::from_str(text).context("parsing Depth Pro 2 config.json")?;
        ensure!(
            cfg.reassembled_blocks.len() == 4 && cfg.dims_reassemble.len() == 4,
            "Depth Pro 2 has a 4-level pyramid, config lists {} taps and {} level widths",
            cfg.reassembled_blocks.len(),
            cfg.dims_reassemble.len()
        );
        Ok(cfg)
    }
}

/// MLP flavour of a DINOv3 block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MlpKind {
    /// `fc2(gelu(fc1(x)))` (S, B, L).
    Gelu,
    /// `fc2(silu(fc1_g(x)) · fc1_x(x))` (H+).
    SwiGlu,
}

/// Dimensions of a timm DINOv3 ViT trunk, as built and as stored.
#[derive(Debug, Clone, PartialEq)]
pub struct VitDims {
    /// Token width.
    pub embed_dim: usize,
    /// Number of blocks.
    pub depth: usize,
    /// Attention heads.
    pub num_heads: usize,
    /// MLP hidden width.
    pub mlp_hidden: usize,
    /// MLP flavour.
    pub mlp: MlpKind,
    /// Register tokens after the class token.
    pub num_reg_tokens: usize,
    /// Patch size (16 for every DINOv3 preset).
    pub patch_size: usize,
    /// LayerNorm epsilon (`partial(LayerNorm, eps=1e-5)` in the presets).
    pub ln_eps: f32,
    /// RoPE `temperature` (period base).
    pub rope_temperature: f32,
}

impl VitDims {
    /// Head width; DINOv3 splits it into y/x quarters for the axial RoPE.
    pub fn head_dim(&self) -> usize {
        self.embed_dim / self.num_heads
    }
    /// Class token + registers: the tokens RoPE skips.
    pub fn num_prefix(&self) -> usize {
        1 + self.num_reg_tokens
    }

    /// Read the trunk's shape from the weights under `prefix` (`encoder` or
    /// `trunk`). Only the head count is not stored, so it comes from the
    /// timm preset `head_count` knows — and is checked against `embed_dim`.
    pub fn from_weights(weights: &Weights, prefix: &str, preset: &str) -> Result<Self> {
        let cls = weights.shape(&format!("{prefix}.cls_token"))?;
        let embed_dim = *cls.last().context("cls_token has no dims")?;
        let reg = weights.shape(&format!("{prefix}.reg_token"))?;
        ensure!(reg.len() == 3, "reg_token should be [1, R, C], got {reg:?}");
        let patch = weights.shape(&format!("{prefix}.patch_embed.proj.weight"))?;
        ensure!(
            patch.len() == 4 && patch[2] == patch[3],
            "patch_embed.proj.weight should be [C, 3, p, p], got {patch:?}"
        );
        let depth = (0..)
            .take_while(|i| weights.has(&format!("{prefix}.blocks.{i}.norm1.weight")))
            .count();
        ensure!(depth > 0, "no `{prefix}.blocks.*` in the checkpoint");
        let b0 = format!("{prefix}.blocks.0.mlp");
        let (mlp, mlp_hidden) = if weights.has(&format!("{b0}.fc1_g.weight")) {
            (
                MlpKind::SwiGlu,
                weights.shape(&format!("{b0}.fc1_g.weight"))?[0],
            )
        } else {
            (
                MlpKind::Gelu,
                weights.shape(&format!("{b0}.fc1.weight"))?[0],
            )
        };
        let (num_heads, want_dim) = head_count(preset)?;
        ensure!(
            want_dim == embed_dim,
            "backbone {preset} is {want_dim} wide, the checkpoint is {embed_dim}"
        );
        Ok(Self {
            embed_dim,
            depth,
            num_heads,
            mlp_hidden,
            mlp,
            num_reg_tokens: reg[1],
            patch_size: patch[2],
            ln_eps: 1e-5,
            rope_temperature: 100.0,
        })
    }
}

/// `(num_heads, embed_dim)` of a timm DINOv3 preset — the one fact about the
/// backbone the checkpoint does not record. Tags after a `.` (pretrained
/// weight names, e.g. `.lvd1689m`) do not change the architecture.
pub fn head_count(preset: &str) -> Result<(usize, usize)> {
    let arch = preset.split('.').next().unwrap_or(preset);
    Ok(match arch {
        "vit_small_patch16_dinov3" | "vit_small_patch16_dinov3_qkvb" => (6, 384),
        "vit_base_patch16_dinov3" | "vit_base_patch16_dinov3_qkvb" => (12, 768),
        "vit_large_patch16_dinov3" | "vit_large_patch16_dinov3_qkvb" => (16, 1024),
        "vit_huge_plus_patch16_dinov3" | "vit_huge_plus_patch16_dinov3_qkvb" => (20, 1280),
        other => bail!("unknown DINOv3 backbone preset {other:?}"),
    })
}

/// The focal-length estimator's fixed architecture (`FOVEstimator` /
/// `FOVHead` defaults, which the released checkpoint uses).
#[derive(Debug, Clone, Copy)]
pub struct FovSpec {
    /// Trunk blocks whose outputs (all tokens) the head reads.
    pub tapped_blocks: [usize; 4],
    /// Trunk blocks that keep their input class and register tokens.
    pub prefix_frozen_blocks: [usize; 4],
    /// Head attention heads.
    pub head_heads: usize,
    /// Average-pool stride over the patch grid.
    pub pool_stride: usize,
    /// Short side the frames are resized to (at most).
    pub max_short_side: usize,
    /// Frames wider than this (long / short) are centre-cropped to it.
    pub max_aspect: f64,
    /// FoV range the sigmoid maps onto, degrees.
    pub min_fov_deg: f32,
    /// See `min_fov_deg`.
    pub max_fov_deg: f32,
}

/// The released `apple/DepthPro2-focal` estimator.
pub const FOV_SPEC: FovSpec = FovSpec {
    tapped_blocks: [2, 5, 8, 11],
    prefix_frozen_blocks: [5, 7, 9, 11],
    head_heads: 4,
    pool_stride: 2,
    max_short_side: 512,
    max_aspect: 1.7778,
    min_fov_deg: 1.0,
    max_fov_deg: 179.0,
};

/// Backbone preset of the focal estimator's trunk.
pub const FOV_BACKBONE: &str = "vit_small_patch16_dinov3";
