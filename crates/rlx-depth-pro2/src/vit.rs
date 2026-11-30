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

//! The timm DINOv3 trunk (`timm.models.eva.Eva` blocks) both networks share,
//! under timm's tensor names.
//!
//! A block is the pre-norm EVA block:
//!
//! ```text
//!   x = x + γ₁ · proj(attn(rope(q), rope(k), v))      q, k, v = split(qkv(norm1(x)))
//!   x = x + γ₂ · mlp(norm2(x))
//! ```
//!
//! RoPE skips the class and register tokens; as in `rlx-dinov3`, the tables
//! carry identity rows for them so the stock NeoX `rope` op runs over the
//! whole sequence. The coordinates are normalized by the longer grid side
//! (`rope.normalize_coords = "max"`, which both Depth Pro 2 networks set).
//!
//! Depth Pro 2 runs some blocks in one of two other ways
//! ([`BlockMode`](crate::vit::BlockMode)); see [`Trunk::run_block`](crate::vit::Trunk::run_block).

use anyhow::{Result, bail};
use rlx_dinov3::{CoordNormalize, rope_tables_timm};
use rlx_ir::HirGraphExt;
use rlx_ir::hir::HirNodeId;

use crate::config::{MlpKind, VitDims};
use crate::nn::Builder;

/// How a trunk block treats the frames and the prefix tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockMode {
    /// Each frame attends within itself (an ordinary ViT block, batched).
    Frame,
    /// `MultiViewEncoder.cross_frame_attention`: the frames' patch tokens are
    /// joined into one sequence behind the frame-mean of their prefix tokens,
    /// attend jointly, and each frame keeps its own *input* prefix tokens.
    Joint,
    /// `FOVEstimator.encode` on a cross-frame block: per frame, but the
    /// prefix tokens pass through unchanged (what `Joint` does for one frame).
    FrozenPrefix,
}

/// RoPE `(cos, sin)` table nodes for one sequence layout.
#[derive(Debug, Clone, Copy)]
pub struct Rope {
    cos: HirNodeId,
    sin: HirNodeId,
}

/// A DINOv3 trunk bound to its weight prefix (`encoder` / `trunk`).
#[derive(Debug, Clone)]
pub struct Trunk {
    prefix: String,
    dims: VitDims,
}

impl Trunk {
    /// Bind `dims` to the tensors under `prefix`.
    pub fn new(prefix: &str, dims: VitDims) -> Self {
        Self {
            prefix: prefix.to_string(),
            dims,
        }
    }

    /// The trunk's dimensions.
    pub fn dims(&self) -> &VitDims {
        &self.dims
    }

    /// Patch-embed NCHW frames `[T, 3, H, W]` and prepend the class and
    /// register tokens: `[T, P + gh·gw, C]`, plus the grid.
    pub fn embed(&self, b: &mut Builder<'_>, x: HirNodeId) -> Result<(HirNodeId, [usize; 2])> {
        let p = &self.prefix;
        let d = &self.dims;
        let [t, _, h, w] = b.nchw(x);
        let ps = d.patch_size;
        if h % ps != 0 || w % ps != 0 {
            bail!("input {h}×{w} is not a multiple of the patch size {ps}");
        }
        let (gh, gw, c) = (h / ps, w / ps, d.embed_dim);
        let n = gh * gw;
        let patches = b.conv(x, &format!("{p}.patch_embed.proj"), ps, 0, true)?;
        let cls = b.weight(&format!("{p}.cls_token"), &[1, 1, c])?;
        let reg = b.weight(&format!("{p}.reg_token"), &[1, d.num_reg_tokens, c])?;
        let np = d.num_prefix();
        let mut g = b.g();
        let patches = g.reshape_(patches, vec![t as i64, c as i64, n as i64]);
        let patches = g.transpose_(patches, vec![0, 2, 1]);
        let prefix = g.concat_(vec![cls, reg], 1);
        let prefix = g.expand_(prefix, vec![t as i64, np as i64, c as i64]);
        Ok((g.concat_(vec![prefix, patches], 1), [gh, gw]))
    }

    /// RoPE tables for the prefix followed by `frames` copies of the
    /// `grid` patch rows (`frames > 1` is the [`BlockMode::Joint`] layout).
    pub fn rope(&self, b: &mut Builder<'_>, grid: [usize; 2], frames: usize) -> Rope {
        let d = &self.dims;
        let (hd, np) = (d.head_dim(), d.num_prefix());
        let half = hd / 2;
        let (cos1, sin1) = rope_tables_timm(
            grid[0],
            grid[1],
            hd,
            d.rope_temperature,
            np,
            CoordNormalize::Max,
        );
        let (cos, sin) = if frames == 1 {
            (cos1, sin1)
        } else {
            let repeat = |t: &[f32]| {
                let mut v = t[..np * half].to_vec();
                for _ in 0..frames {
                    v.extend_from_slice(&t[np * half..]);
                }
                v
            };
            (repeat(&cos1), repeat(&sin1))
        };
        let seq = cos.len() / half;
        let tag = format!("{}.rope.{}x{}x{frames}", self.prefix, grid[0], grid[1]);
        Rope {
            cos: b.constant(&format!("{tag}.cos"), cos, &[seq, half]),
            sin: b.constant(&format!("{tag}.sin"), sin, &[seq, half]),
        }
    }

    /// Run block `idx` over tokens `[T, P + N, C]` in `mode`. `rope` must be
    /// the one-frame layout; `joint_rope` the `T`-frame one (only read by
    /// [`BlockMode::Joint`] with `T > 1`).
    pub fn run_block(
        &self,
        b: &mut Builder<'_>,
        idx: usize,
        x: HirNodeId,
        mode: BlockMode,
        rope: Rope,
        joint_rope: Rope,
    ) -> Result<HirNodeId> {
        let key = format!("{}.blocks.{idx}", self.prefix);
        let spec = BlockSpec {
            heads: self.dims.num_heads,
            eps: self.dims.ln_eps,
            mlp: self.dims.mlp,
        };
        let np = self.dims.num_prefix();
        let [t, l, c] = {
            let d = b.dims(x);
            [d[0], d[1], d[2]]
        };
        let n = l - np;
        match mode {
            BlockMode::Frame => block(b, &key, x, spec, Some(rope)),
            BlockMode::FrozenPrefix => {
                let y = block(b, &key, x, spec, Some(rope))?;
                let mut g = b.g();
                let prefix = g.narrow_(x, 1, 0, np);
                let patches = g.narrow_(y, 1, np, n);
                Ok(g.concat_(vec![prefix, patches], 1))
            }
            BlockMode::Joint => {
                let joined = {
                    let mut g = b.g();
                    let prefix = g.narrow_(x, 1, 0, np);
                    let patches = g.narrow_(x, 1, np, n);
                    let pooled = g.mean(prefix, vec![0], true);
                    let patches = g.reshape_(patches, vec![1, (t * n) as i64, c as i64]);
                    g.concat_(vec![pooled, patches], 1)
                };
                let r = if t == 1 { rope } else { joint_rope };
                let y = block(b, &key, joined, spec, Some(r))?;
                let mut g = b.g();
                let prefix = g.narrow_(x, 1, 0, np);
                let patches = g.narrow_(y, 1, np, t * n);
                let patches = g.reshape_(patches, vec![t as i64, n as i64, c as i64]);
                Ok(g.concat_(vec![prefix, patches], 1))
            }
        }
    }
}

/// Graph inputs one cached cross-frame block reads (unbuffered streaming,
/// `cached_cross_frame_attention`). The cache holds the `window − 1` frames
/// before the current one, oldest first; slots not yet filled are masked.
#[derive(Debug, Clone, Copy)]
pub struct CachedInputs {
    /// Past frames' patch keys `[1, (window − 1)·N, C]` (after RoPE), `None`
    /// when `window == 1`.
    pub past_k: Option<HirNodeId>,
    /// Past frames' patch values, same layout.
    pub past_v: Option<HirNodeId>,
    /// Sum of the past visible frames' prefix tokens at this block `[1, P, C]`.
    pub prefix_sum: HirNodeId,
    /// `1 / (past visible frames + 1)`, `[1, 1, 1]`.
    pub inv_count: HirNodeId,
    /// Key mask `[1, P + window·N]`: the pooled prefix, the past slots, then
    /// the current frame.
    pub mask: HirNodeId,
}

/// What one cached block hands back for the cache, besides the new tokens.
#[derive(Debug, Clone, Copy)]
pub struct CachedOutputs {
    /// The block's output tokens `[1, P + N, C]`.
    pub tokens: HirNodeId,
    /// The current frame's patch keys `[1, N, C]` (after RoPE).
    pub k: HirNodeId,
    /// Its patch values `[1, N, C]`.
    pub v: HirNodeId,
    /// Its prefix tokens at this block `[1, P, C]` (the block leaves them as
    /// they came in).
    pub prefix: HirNodeId,
}

impl Trunk {
    /// Block `idx` for one frame against the cache (`T = 1`). `rope` is the
    /// one-frame layout; only its patch rows are used.
    pub fn run_cached_block(
        &self,
        b: &mut Builder<'_>,
        idx: usize,
        x: HirNodeId,
        rope: Rope,
        cache: CachedInputs,
    ) -> Result<CachedOutputs> {
        let key = format!("{}.blocks.{idx}", self.prefix);
        let d = &self.dims;
        let spec = BlockSpec {
            heads: d.num_heads,
            eps: d.ln_eps,
            mlp: d.mlp,
        };
        let (np, hd) = (d.num_prefix(), d.head_dim());
        let n = b.dims(x)[1] - np;
        let (prefix, patches, patch_rope) = {
            let mut g = b.g();
            let patch_rope = Rope {
                cos: g.narrow_(rope.cos, 0, np, n),
                sin: g.narrow_(rope.sin, 0, np, n),
            };
            (g.narrow_(x, 1, 0, np), g.narrow_(x, 1, np, n), patch_rope)
        };
        // The current patches' q, k, v, roped with no prefix rows.
        let y = b.layer_norm(patches, &format!("{key}.norm1"), spec.eps)?;
        let (q, k, v) = qkv(b, &key, y)?;
        let (q, k) = apply_rope(b, q, k, patch_rope, hd);
        // The pooled prefix's k, v: mean over the visible frames, no rope.
        let pooled = {
            let mut g = b.g();
            let s = g.add(cache.prefix_sum, prefix);
            g.mul(s, cache.inv_count)
        };
        let yp = b.layer_norm(pooled, &format!("{key}.norm1"), spec.eps)?;
        let (_, pk, pv) = qkv(b, &key, yp)?;
        let (keys, values) = {
            let mut g = b.g();
            let mut ks = vec![pk];
            let mut vs = vec![pv];
            if let (Some(pk), Some(pv)) = (cache.past_k, cache.past_v) {
                ks.push(pk);
                vs.push(pv);
            }
            ks.push(k);
            vs.push(v);
            (g.concat_(ks, 1), g.concat_(vs, 1))
        };
        let a = b.attend(q, keys, values, Some(cache.mask), spec.heads, hd);
        let patches_out = finish(b, &key, patches, a, spec)?;
        let tokens = b.g().concat_(vec![prefix, patches_out], 1);
        Ok(CachedOutputs {
            tokens,
            k,
            v,
            prefix,
        })
    }
}

/// What a block needs beyond its weights.
#[derive(Debug, Clone, Copy)]
pub struct BlockSpec {
    /// Attention heads.
    pub heads: usize,
    /// LayerNorm epsilon.
    pub eps: f32,
    /// MLP flavour.
    pub mlp: MlpKind,
}

/// One pre-norm transformer block under timm's names at `key`
/// (`norm1`, `attn.qkv`, `attn.proj`, `gamma_1`, `norm2`, `mlp.*`,
/// `gamma_2`). The qkv bias and the LayerScale are used when the checkpoint
/// has them, so this is also timm's plain `vision_transformer.Block` (the
/// focal head's blocks).
pub fn block(
    b: &mut Builder<'_>,
    key: &str,
    x: HirNodeId,
    spec: BlockSpec,
    rope: Option<Rope>,
) -> Result<HirNodeId> {
    let c = *b.dims(x).last().expect("block input has a channel axis");
    let hd = c / spec.heads;
    let y = b.layer_norm(x, &format!("{key}.norm1"), spec.eps)?;
    let (mut q, mut k, v) = qkv(b, key, y)?;
    if let Some(r) = rope {
        (q, k) = apply_rope(b, q, k, r, hd);
    }
    let a = b.sdpa(q, k, v, spec.heads, hd);
    finish(b, key, x, a, spec)
}

/// The block's `q, k, v` projections of the already-normed `y`
/// (`eva_qkv_rope` before the rope).
pub fn qkv(
    b: &mut Builder<'_>,
    key: &str,
    y: HirNodeId,
) -> Result<(HirNodeId, HirNodeId, HirNodeId)> {
    for unsupported in ["attn.q_bias", "attn.norm.weight", "attn.q_norm.weight"] {
        if b.has_weight(&format!("{key}.{unsupported}")) {
            bail!("{key}: `{unsupported}` is not supported (no Depth Pro 2 checkpoint has it)");
        }
    }
    let bias = b.has_weight(&format!("{key}.attn.qkv.bias"));
    let p = format!("{key}.attn.qkv");
    Ok((
        b.linear_part(y, &p, 0, 3, bias)?,
        b.linear_part(y, &p, 1, 3, bias)?,
        b.linear_part(y, &p, 2, 3, bias)?,
    ))
}

/// The rest of the block from its input `x` and attention output `a`
/// (`eva_finish`): projection, LayerScale, residual, then the MLP half.
pub fn finish(
    b: &mut Builder<'_>,
    key: &str,
    x: HirNodeId,
    a: HirNodeId,
    spec: BlockSpec,
) -> Result<HirNodeId> {
    let c = *b.dims(x).last().expect("block input has a channel axis");
    let o = b.linear(a, &format!("{key}.attn.proj"), true)?;
    let o = layer_scale(b, o, &format!("{key}.gamma_1"), c)?;
    let x = b.g().add(x, o);

    let y = b.layer_norm(x, &format!("{key}.norm2"), spec.eps)?;
    let m = match spec.mlp {
        MlpKind::Gelu => {
            let h = b.linear(y, &format!("{key}.mlp.fc1"), true)?;
            let h = b.g().gelu(h);
            b.linear(h, &format!("{key}.mlp.fc2"), true)?
        }
        MlpKind::SwiGlu => {
            let gate = b.linear(y, &format!("{key}.mlp.fc1_g"), true)?;
            let lin = b.linear(y, &format!("{key}.mlp.fc1_x"), true)?;
            let h = {
                let mut g = b.g();
                let gate = g.silu(gate);
                g.mul(gate, lin)
            };
            b.linear(h, &format!("{key}.mlp.fc2"), true)?
        }
    };
    let m = layer_scale(b, m, &format!("{key}.gamma_2"), c)?;
    Ok(b.g().add(x, m))
}

/// NeoX RoPE on `q` and `k` (`[B, L, H·d]`) with `r`'s tables.
pub fn apply_rope(
    b: &mut Builder<'_>,
    q: HirNodeId,
    k: HirNodeId,
    r: Rope,
    head_dim: usize,
) -> (HirNodeId, HirNodeId) {
    let mut g = b.g();
    (
        g.rope(q, r.cos, r.sin, head_dim),
        g.rope(k, r.cos, r.sin, head_dim),
    )
}

/// `γ · x` when the checkpoint has `key`, else `x`.
fn layer_scale(b: &mut Builder<'_>, x: HirNodeId, key: &str, c: usize) -> Result<HirNodeId> {
    if !b.has_weight(key) {
        return Ok(x);
    }
    let gamma = b.weight(key, &[c])?;
    Ok(b.g().mul(x, gamma))
}
