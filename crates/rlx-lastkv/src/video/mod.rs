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

//! LastKV video generation: a block-causal Wan 2.1 text-to-video DiT
//! (`AKV2541ReuseKVCausalWanModel`) whose KV history is the LastKV recurrence.
//!
//! Latent frames are generated three at a time. Each block is denoised by
//! UniPC against a frozen clean prefix (classifier-free guidance, separate
//! histories for the positive and negative prompt), then a zero-timestep pass
//! commits the block's keys/values. For layer `l`, the keys of committed
//! history row `j` are
//!
//! | rows | keys / values |
//! |---|---|
//! | `j < keep` (`force_first_local_kv_tokens`, one 480×832 frame) | layer `l`'s own |
//! | older blocks, `j ≥ keep` | the **final layer's**, one shared copy |
//! | the previous block, `j ≥ keep` | `α·final + (1−α)·own[l]`, `α = σ(prev_block_alphas[l])` per head |
//!
//! | module | what |
//! |---|---|
//! | this | [`WanConfig`], 3-axis RoPE tables, timestep embedding, (un)patchify |
//! | [`dit`] | the per-block graph and [`WanDit`](dit::WanDit) with its host cache |
//! | [`unipc`] | `FlowUniPCMultistepScheduler` (bh2, order 2, flow prediction) |
//! | [`umt5`] | the UMT5-XXL text encoder and its tokenizer |
//! | [`vae`] | the Wan 2.1 VAE decoder, streamed one latent frame at a time |
//! | [`pipeline`] | `generate_latents` / `generate` |

pub mod dit;
pub mod pipeline;
pub mod umt5;
pub mod unipc;
pub mod vae;

use std::path::Path;

use anyhow::{Context, Result, bail};
use serde_json::Value;

/// `AKV2541ReuseKVCausalWanModel` hyper-parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WanConfig {
    pub dim: usize,
    pub ffn_dim: usize,
    pub freq_dim: usize,
    pub text_dim: usize,
    pub text_len: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub eps: f32,
    /// Latent frames per causal block.
    pub frames_per_block: usize,
    /// History rows each layer keeps its own K/V for.
    pub keep_tokens: usize,
}

/// Spatial patch `(1, 2, 2)`.
pub const PATCH: usize = 2;

impl WanConfig {
    /// Wan 2.1 T2V 1.3B with the LastKV-Wan release settings.
    pub fn wan_1_3b() -> Self {
        Self {
            dim: 1536,
            ffn_dim: 8960,
            freq_dim: 256,
            text_dim: 4096,
            text_len: 512,
            in_dim: 16,
            out_dim: 16,
            num_heads: 12,
            num_layers: 30,
            eps: 1e-6,
            frames_per_block: 3,
            keep_tokens: 1560,
        }
    }

    /// Parse a `config.json`. LastKV checkpoints carry `num_frame_per_block`,
    /// `force_first_local_kv_tokens`, `akv_mode` and `v_gap`; a plain Wan 2.1
    /// config (`_class_name: WanModel`) gets the release values for them.
    pub fn from_json(v: &Value) -> Result<Self> {
        let class = v["_class_name"].as_str().unwrap_or_default();
        if !matches!(class, "AKV2541ReuseKVCausalWanModel" | "WanModel") {
            bail!("wan: unsupported _class_name {class:?}");
        }
        if v["model_type"].as_str().unwrap_or("t2v") != "t2v" {
            bail!("wan: only text-to-video checkpoints are supported");
        }
        let n = |k: &str| -> Result<usize> {
            v[k].as_u64()
                .map(|x| x as usize)
                .with_context(|| format!("wan: config field `{k}` missing"))
        };
        let mut c = Self {
            dim: n("dim")?,
            ffn_dim: n("ffn_dim")?,
            freq_dim: n("freq_dim")?,
            text_dim: v["text_dim"].as_u64().unwrap_or(4096) as usize,
            text_len: n("text_len")?,
            in_dim: n("in_dim")?,
            out_dim: n("out_dim")?,
            num_heads: n("num_heads")?,
            num_layers: n("num_layers")?,
            eps: v["eps"].as_f64().unwrap_or(1e-6) as f32,
            ..Self::wan_1_3b()
        };
        if class == "AKV2541ReuseKVCausalWanModel" {
            let mode = v["akv_mode"]
                .as_str()
                .unwrap_or_default()
                .to_ascii_lowercase();
            if !matches!(mode.as_str(), "reusekv" | "reusekvcache") {
                bail!("wan: only akv_mode 'reusekv' is implemented, got {mode:?}");
            }
            if (n("v_gap")? as i64) < c.num_layers as i64 - 1 {
                bail!("wan: v_gap below num_layers-1 (per-layer sources) is not supported");
            }
            c.frames_per_block = n("num_frame_per_block")?;
            c.keep_tokens = n("force_first_local_kv_tokens")?;
        }
        c.validate()?;
        Ok(c)
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {path:?}"))?;
        Self::from_json(&serde_json::from_str(&text)?)
    }

    pub fn validate(&self) -> Result<()> {
        let hd = self.head_dim();
        if !self.dim.is_multiple_of(self.num_heads)
            || !hd.is_multiple_of(2)
            || self.frames_per_block == 0
        {
            bail!("wan: invalid head layout or block size");
        }
        if self.keep_tokens == 0 {
            bail!("wan: force_first_local_kv_tokens must be positive");
        }
        Ok(())
    }

    pub fn head_dim(&self) -> usize {
        self.dim / self.num_heads
    }
    /// Values per patch token on the way in / out.
    pub fn patch_in(&self) -> usize {
        self.in_dim * PATCH * PATCH
    }
    pub fn patch_out(&self) -> usize {
        self.out_dim * PATCH * PATCH
    }

    /// Every tensor of the native state dict (`prev_block_alphas` included).
    pub fn tensor_names(&self) -> Vec<String> {
        let mut v: Vec<String> = [
            "patch_embedding.weight",
            "patch_embedding.bias",
            "text_embedding.0.weight",
            "text_embedding.0.bias",
            "text_embedding.2.weight",
            "text_embedding.2.bias",
            "time_embedding.0.weight",
            "time_embedding.0.bias",
            "time_embedding.2.weight",
            "time_embedding.2.bias",
            "time_projection.1.weight",
            "time_projection.1.bias",
            "prev_block_alphas",
            "head.head.weight",
            "head.head.bias",
            "head.modulation",
        ]
        .map(String::from)
        .to_vec();
        for i in 0..self.num_layers {
            for s in [
                "modulation",
                "self_attn.q.weight",
                "self_attn.q.bias",
                "self_attn.k.weight",
                "self_attn.k.bias",
                "self_attn.v.weight",
                "self_attn.v.bias",
                "self_attn.o.weight",
                "self_attn.o.bias",
                "self_attn.norm_q.weight",
                "self_attn.norm_k.weight",
                "norm3.weight",
                "norm3.bias",
                "cross_attn.q.weight",
                "cross_attn.q.bias",
                "cross_attn.k.weight",
                "cross_attn.k.bias",
                "cross_attn.v.weight",
                "cross_attn.v.bias",
                "cross_attn.o.weight",
                "cross_attn.o.bias",
                "cross_attn.norm_q.weight",
                "cross_attn.norm_k.weight",
                "ffn.0.weight",
                "ffn.0.bias",
                "ffn.2.weight",
                "ffn.2.bias",
            ] {
                v.push(format!("blocks.{i}.{s}"));
            }
        }
        v
    }
}

/// The latent grid of one block: `frames × (h/2) × (w/2)` patch tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    pub frames: usize,
    /// Latent height / width (pixels / 8).
    pub height: usize,
    pub width: usize,
}

impl Grid {
    pub fn th(&self) -> usize {
        self.height / PATCH
    }
    pub fn tw(&self) -> usize {
        self.width / PATCH
    }
    pub fn frame_tokens(&self) -> usize {
        self.th() * self.tw()
    }
    pub fn tokens(&self) -> usize {
        self.frames * self.frame_tokens()
    }
}

/// `[C, F, H, W]` latents → `[F·h·w, C·2·2]` patch rows in Conv3d weight order.
pub fn patchify(g: &Grid, c: usize, lat: &[f32]) -> Vec<f32> {
    let (f, h, w) = (g.frames, g.height, g.width);
    let (th, tw) = (g.th(), g.tw());
    let width = c * PATCH * PATCH;
    let mut out = vec![0f32; g.tokens() * width];
    for fi in 0..f {
        for i in 0..th {
            for j in 0..tw {
                let row = &mut out[((fi * th + i) * tw + j) * width..][..width];
                for ch in 0..c {
                    for p in 0..PATCH {
                        for q in 0..PATCH {
                            row[(ch * PATCH + p) * PATCH + q] =
                                lat[((ch * f + fi) * h + i * PATCH + p) * w + j * PATCH + q];
                        }
                    }
                }
            }
        }
    }
    out
}

/// Head output `[F·h·w, 2·2·C]` (`(p, q, c)` order) → `[C, F, H, W]`.
pub fn unpatchify(g: &Grid, c: usize, rows: &[f32]) -> Vec<f32> {
    let (f, h, w) = (g.frames, g.height, g.width);
    let (th, tw) = (g.th(), g.tw());
    let width = c * PATCH * PATCH;
    let mut out = vec![0f32; c * f * h * w];
    for fi in 0..f {
        for i in 0..th {
            for j in 0..tw {
                let row = &rows[((fi * th + i) * tw + j) * width..][..width];
                for p in 0..PATCH {
                    for q in 0..PATCH {
                        for ch in 0..c {
                            out[((ch * f + fi) * h + i * PATCH + p) * w + j * PATCH + q] =
                                row[(p * PATCH + q) * c + ch];
                        }
                    }
                }
            }
        }
    }
    out
}

/// `sinusoidal_embedding_1d(freq_dim, t)` for each frame's timestep, computed
/// in f64 like the reference and rounded to f32: `[cos | sin]`.
pub fn timestep_embedding(freq_dim: usize, timesteps: &[f32]) -> Vec<f32> {
    let half = freq_dim / 2;
    let mut out = Vec::with_capacity(timesteps.len() * freq_dim);
    for &t in timesteps {
        let args: Vec<f64> = (0..half)
            .map(|i| t as f64 * 10000f64.powf(-(i as f64) / half as f64))
            .collect();
        out.extend(args.iter().map(|a| a.cos() as f32));
        out.extend(args.iter().map(|a| a.sin() as f32));
    }
    out
}

/// Per-token RoPE `cos`/`sin` (`[tokens, head_dim/2]`, adjacent-pair
/// rotation) for a block starting at latent frame `start_frame`: the pair
/// angles are the frame, row and column frequencies, split
/// `[c − 2⌊c/3⌋, ⌊c/3⌋, ⌊c/3⌋]` of `c = head_dim/2`.
pub fn rope_tables(head_dim: usize, g: &Grid, start_frame: usize) -> (Vec<f32>, Vec<f32>) {
    let c = head_dim / 2;
    let axis_dims = [
        head_dim - 4 * (head_dim / 6),
        2 * (head_dim / 6),
        2 * (head_dim / 6),
    ];
    // `rope_params(1024, d)`: angle(pos, i) = pos / 10000^(2i/d).
    let inv = |d: usize| -> Vec<f64> {
        (0..d / 2)
            .map(|i| 1.0 / 10000f64.powf((2 * i) as f64 / d as f64))
            .collect()
    };
    let (ft, fh, fw) = (inv(axis_dims[0]), inv(axis_dims[1]), inv(axis_dims[2]));
    debug_assert_eq!(ft.len() + fh.len() + fw.len(), c);
    let n = g.tokens();
    let (mut cos, mut sin) = (Vec::with_capacity(n * c), Vec::with_capacity(n * c));
    for f in 0..g.frames {
        for i in 0..g.th() {
            for j in 0..g.tw() {
                let pos = [(start_frame + f) as f64, i as f64, j as f64];
                for (axis, freqs) in [&ft, &fh, &fw].into_iter().enumerate() {
                    for &w in freqs {
                        // torch.polar(1, θ) then the complex product: cos θ, sin θ in f64.
                        let a = pos[axis] * w;
                        cos.push(a.cos() as f32);
                        sin.push(a.sin() as f32);
                    }
                }
            }
        }
    }
    (cos, sin)
}
