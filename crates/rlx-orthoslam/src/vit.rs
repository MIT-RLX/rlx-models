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

//! Vision transformers of the startup path as RLX graphs:
//!
//! - DINOv3 ViT-L/16 (four storage tokens, axial RoPE, LayerScale), the
//!   frozen descriptor of RoMa v2, returning normalized intermediate layers;
//! - DINOv2 ViT-L/14 (learned position embedding, bicubically resized), up to
//!   the value projection of one block: the AnyLoc-style descriptor of the
//!   orthophoto retrieval.

use std::collections::HashMap;

use anyhow::{Result, ensure};
use rlx_ir::hir::HirNodeId;
use rlx_ir::op::Activation;
use rlx_ir::{Graph, HirGraphExt};

use crate::nn::{Builder, Weights, f32s};

/// ViT-L geometry shared by both backbones.
pub const DIM: usize = 1024;
pub const HEADS: usize = 16;
pub const HEAD_DIM: usize = DIM / HEADS;

/// Tokens `[b * n, DIM]`; per block `norm1 -> attention -> ls1`, `norm2 -> MLP -> ls2`.
struct Block<'a> {
    prefix: &'a str,
    batch: usize,
    n: usize,
    eps: f32,
    /// Rotary tables `[hw, 1, HEAD_DIM]` of the patch tokens, which follow
    /// `n - hw` prefix tokens (batch 1).
    rope: Option<(HirNodeId, HirNodeId, usize)>,
    /// `qkv.bias * qkv.bias_mask` (DINOv3 `LinearKMaskedBias`).
    masked_bias: bool,
}

impl Builder<'_> {
    /// `qkv` projection with the optional bias mask; returns `[b * n, 3 DIM]`.
    fn qkv(&mut self, x: HirNodeId, p: &str, masked_bias: bool) -> Result<HirNodeId> {
        let key = format!("{p}.attn.qkv");
        let (wt, _, _) = self.weight_t(&format!("{key}.weight"))?;
        let y = self.g().mm(x, wt);
        let (bias, _) = self.w.get(&format!("{key}.bias"))?;
        let bias = if masked_bias {
            let (mask, _) = self.w.get(&format!("{key}.bias_mask"))?;
            bias.iter().zip(mask).map(|(b, m)| b * m).collect()
        } else {
            bias.clone()
        };
        let b = self.param(&format!("{key}.bias.masked"), bias, &[3 * DIM]);
        Ok(self.g().add(y, b))
    }

    fn vit_block(&mut self, x: HirNodeId, blk: &Block<'_>) -> Result<HirNodeId> {
        let (p, b, n) = (blk.prefix, blk.batch, blk.n);
        let rows = b * n;
        let h = self.ln(x, &format!("{p}.norm1"), DIM, blk.eps)?;
        let qkv = self.qkv(h, p, blk.masked_bias)?;
        let (mut q, mut k, v) = {
            let mut g = self.g();
            (
                g.narrow_(qkv, 1, 0, DIM),
                g.narrow_(qkv, 1, DIM, DIM),
                g.narrow_(qkv, 1, 2 * DIM, DIM),
            )
        };
        if let Some((cos, sin, hw)) = blk.rope {
            let pre = n - hw;
            let rot = |b: &mut Self, t: HirNodeId| {
                let head = b.g().narrow_(t, 0, 0, pre);
                let tail = b.g().narrow_(t, 0, pre, hw);
                let tail = b.rope_half(tail, cos, sin, hw, HEADS, HEAD_DIM);
                b.g().concat_(vec![head, tail], 0)
            };
            q = rot(self, q);
            k = rot(self, k);
        }
        let o = if b == 1 {
            self.attention(q, k, v, n, n, HEADS, HEAD_DIM)
        } else {
            let mut g = self.g();
            let shape = vec![b as i64, n as i64, HEADS as i64, HEAD_DIM as i64];
            let (q, k, v) = (
                g.reshape_(q, shape.clone()),
                g.reshape_(k, shape.clone()),
                g.reshape_(v, shape),
            );
            let o = g.attention_kind(
                q,
                k,
                v,
                HEADS,
                HEAD_DIM,
                rlx_ir::op::MaskKind::None,
                f32s(&[b, n, HEADS, HEAD_DIM]),
            );
            g.reshape_(o, vec![rows as i64, DIM as i64])
        };
        let (o, _) = self.linear(o, &format!("{p}.attn.proj"), true)?;
        let g1 = self.weight(&format!("{p}.ls1.gamma"), &[DIM])?;
        let o = self.g().mul(o, g1);
        let x = self.g().add(x, o);
        let h = self.ln(x, &format!("{p}.norm2"), DIM, blk.eps)?;
        let (h, d) = self.linear(h, &format!("{p}.mlp.fc1"), true)?;
        let h = self.g().activation(Activation::Gelu, h, f32s(&[rows, d]));
        let (h, _) = self.linear(h, &format!("{p}.mlp.fc2"), true)?;
        let g2 = self.weight(&format!("{p}.ls2.gamma"), &[DIM])?;
        let h = self.g().mul(h, g2);
        Ok(self.g().add(x, h))
    }

    /// Patch embedding of `[b, 3, H, W]` -> tokens `[b, hw, DIM]`.
    fn patch_tokens(
        &mut self,
        img: HirNodeId,
        key: &str,
        batch: usize,
        (h, w): (usize, usize),
        patch: usize,
    ) -> Result<(HirNodeId, usize, usize)> {
        let wid = self.weight(&format!("{key}.weight"), &[DIM, 3, patch, patch])?;
        let (gh, gw) = (h / patch, w / patch);
        let mut y = self.g().conv2d(
            img,
            wid,
            [patch, patch],
            [patch, patch],
            [0, 0],
            1,
            f32s(&[batch, DIM, gh, gw]),
        );
        let b = self.weight(&format!("{key}.bias"), &[DIM])?;
        let mut g = self.g();
        let b4 = g.reshape_(b, vec![1, DIM as i64, 1, 1]);
        y = g.add(y, b4);
        let y = g.reshape_(y, vec![batch as i64, DIM as i64, (gh * gw) as i64]);
        Ok((g.transpose_(y, vec![0, 2, 1]), gh, gw))
    }
}

/// DINOv3 axial RoPE tables (`RopePositionEmbedding`, `normalize_coords =
/// "separate"`, no augmentation) of an `h x w` patch grid: `cos`, `sin`
/// `[h * w, 1, HEAD_DIM]` from the checkpoint's `periods` (`HEAD_DIM / 4`).
///
/// With `bf16` every step is rounded as in a `bfloat16` table (RoMa v2's
/// matcher), otherwise it is computed in f32 (the DINOv3 descriptor).
pub fn rope_tables(
    periods: &[f32],
    h: usize,
    w: usize,
    head_dim: usize,
    bf16: bool,
) -> (Vec<f32>, Vec<f32>) {
    let r = |v: f32| if bf16 { round_bf16(v) } else { v };
    let q = head_dim / 4;
    debug_assert_eq!(periods.len(), q);
    let coord = |i: usize, n: usize| {
        // arange(0.5, n) / n, then 2 c - 1
        let c = r(r(i as f32 + 0.5) / r(n as f32));
        r(r(2.0 * c) - 1.0)
    };
    // a Python scalar: the product is formed in f32, then rounded
    let two_pi = 2.0 * std::f32::consts::PI;
    let mut cos = vec![0f32; h * w * head_dim];
    let mut sin = vec![0f32; h * w * head_dim];
    for y in 0..h {
        for x in 0..w {
            let t = y * w + x;
            let c = [coord(y, h), coord(x, w)];
            for (axis, cv) in c.iter().enumerate() {
                for (j, pj) in periods.iter().enumerate() {
                    // 2 pi * coords / periods, flattened as (axis, j) then tiled twice
                    let a = r(r(two_pi * cv) / pj);
                    let (ca, sa) = (r(a.cos()), r(a.sin()));
                    for rep in 0..2 {
                        let d = rep * (head_dim / 2) + axis * q + j;
                        cos[t * head_dim + d] = ca;
                        sin[t * head_dim + d] = sa;
                    }
                }
            }
        }
    }
    (cos, sin)
}

/// Round-to-nearest-even to `bfloat16`, returned as f32.
pub fn round_bf16(v: f32) -> f32 {
    if !v.is_finite() {
        return v;
    }
    let b = v.to_bits();
    let lsb = (b >> 16) & 1;
    f32::from_bits((b.wrapping_add(0x7fff + lsb)) & 0xffff_0000)
}

/// DINOv3 ViT-L/16 (`prefix` e.g. `"f."`): `"image"` `[1, 3, H, W]`
/// (ImageNet-normalized), `"cos"`, `"sin"` `[hw, 1, 64]` -> the final-norm
/// patch tokens `[hw, 1024]` of each block in `layers` (`get_intermediate_layers`).
pub fn dinov3_graph(
    w: &Weights,
    prefix: &str,
    (h, wd): (usize, usize),
    layers: &[usize],
) -> Result<(Graph, HashMap<String, Vec<f32>>)> {
    const PATCH: usize = 16;
    ensure!(
        h.is_multiple_of(PATCH) && wd.is_multiple_of(PATCH),
        "DINOv3 input must be a multiple of {PATCH}, got {h}x{wd}"
    );
    let storage = w.get(&format!("{prefix}storage_tokens"))?.1[1];
    let mut b = Builder::new("dinov3", w);
    let img = b.input("image", &[1, 3, h, wd]);
    let (gh, gw) = (h / PATCH, wd / PATCH);
    let hw = gh * gw;
    let cos = b.input("cos", &[hw, 1, HEAD_DIM]);
    let sin = b.input("sin", &[hw, 1, HEAD_DIM]);
    let (patches, _, _) =
        b.patch_tokens(img, &format!("{prefix}patch_embed.proj"), 1, (h, wd), PATCH)?;
    let patches = b.g().reshape_(patches, vec![hw as i64, DIM as i64]);
    // cls_token + 0 * mask_token, then the storage tokens
    let cls = b.weight(&format!("{prefix}cls_token"), &[1, DIM])?;
    let reg = b.weight(&format!("{prefix}storage_tokens"), &[storage, DIM])?;
    let mut x = b.g().concat_(vec![cls, reg, patches], 0);
    let n = 1 + storage + hw;
    let depth = layers.iter().max().copied().unwrap_or(0) + 1;
    let mut outs = Vec::new();
    for i in 0..depth {
        let p = format!("{prefix}blocks.{i}");
        x = b.vit_block(
            x,
            &Block {
                prefix: &p,
                batch: 1,
                n,
                eps: 1e-5,
                rope: Some((cos, sin, hw)),
                masked_bias: w.contains(&format!("{p}.attn.qkv.bias_mask")),
            },
        )?;
        if layers.contains(&i) {
            let y = b.ln(x, &format!("{prefix}norm"), DIM, 1e-5)?;
            outs.push(b.g().narrow_(y, 0, 1 + storage, hw));
        }
    }
    b.g().set_outputs(outs);
    b.finish()
}

/// Bicubic (`A = -0.75`, `align_corners=False`, clamped taps) resize matrix
/// `[out, in]` with PyTorch's source mapping `(o + 0.5) / scale - 0.5`.
pub fn bicubic_matrix(input: usize, output: usize, scale: f64) -> Vec<f32> {
    let a = -0.75f64;
    let cubic1 = |x: f64| ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    let cubic2 = |x: f64| ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
    let mut m = vec![0f32; output * input];
    for o in 0..output {
        let src = (o as f64 + 0.5) / scale - 0.5;
        let i0 = src.floor();
        let t = src - i0;
        let ws = [cubic2(t + 1.0), cubic1(t), cubic1(1.0 - t), cubic2(2.0 - t)];
        for (k, wk) in ws.iter().enumerate() {
            let idx = (i0 as i64 - 1 + k as i64).clamp(0, input as i64 - 1) as usize;
            m[o * input + idx] += *wk as f32;
        }
    }
    m
}

/// DINOv2 position embedding resized to a `g x g` grid (`interpolate_pos_encoding`
/// with `interpolate_offset = 0.1`): `[1 + g * g, DIM]`.
pub fn dinov2_pos_embed(w: &Weights, g: usize) -> Result<Vec<f32>> {
    let (pe, shape) = w.get("pos_embed")?;
    let n = shape[1] - 1;
    let m = (n as f64).sqrt() as usize;
    ensure!(m * m == n, "DINOv2 pos_embed is not square: {shape:?}");
    if g == m {
        return Ok(pe.clone());
    }
    let scale = (g as f64 + 0.1) / m as f64;
    ensure!(
        (m as f64 * scale).floor() as usize == g,
        "DINOv2 position grid {m} -> {g}"
    );
    let mat = bicubic_matrix(m, g, scale);
    let mut out = vec![0f32; (1 + g * g) * DIM];
    out[..DIM].copy_from_slice(&pe[..DIM]);
    let src = |y: usize, x: usize, c: usize| pe[(1 + y * m + x) * DIM + c];
    // rows then columns
    let mut tmp = vec![0f32; g * m * DIM];
    for oy in 0..g {
        for y in 0..m {
            let wy = mat[oy * m + y];
            if wy == 0.0 {
                continue;
            }
            for x in 0..m {
                for c in 0..DIM {
                    tmp[(oy * m + x) * DIM + c] += wy * src(y, x, c);
                }
            }
        }
    }
    for oy in 0..g {
        for ox in 0..g {
            for x in 0..m {
                let wx = mat[ox * m + x];
                if wx == 0.0 {
                    continue;
                }
                for c in 0..DIM {
                    out[(1 + oy * g + ox) * DIM + c] += wx * tmp[(oy * m + x) * DIM + c];
                }
            }
        }
    }
    Ok(out)
}

/// DINOv2 ViT-L/14 value facet: `"image"` `[batch, 3, s, s]`
/// (ImageNet-normalized) -> the value projection of block `layer` for every
/// patch token, `[batch * (s/14)^2, 1024]`, L2-normalized per token.
pub fn dinov2_value_graph(
    w: &Weights,
    side: usize,
    layer: usize,
    batch: usize,
) -> Result<(Graph, HashMap<String, Vec<f32>>)> {
    const PATCH: usize = 14;
    ensure!(
        side.is_multiple_of(PATCH),
        "DINOv2 input must be a multiple of {PATCH}"
    );
    ensure!(
        w.contains(&format!("blocks.{layer}.attn.qkv.weight")),
        "DINOv2 checkpoint has no block {layer}"
    );
    let g = side / PATCH;
    let hw = g * g;
    let n = 1 + hw;
    let pos = dinov2_pos_embed(w, g)?;
    let mut b = Builder::new("dinov2_value", w);
    let img = b.input("image", &[batch, 3, side, side]);
    let (patches, _, _) = b.patch_tokens(img, "patch_embed.proj", batch, (side, side), PATCH)?;
    let cls = b.weight("cls_token", &[1, 1, DIM])?;
    let cls = b.g().expand_(cls, vec![batch as i64, 1, DIM as i64]);
    let x = b.g().concat_(vec![cls, patches], 1);
    let pe = b.param("pos_embed.resized", pos, &[1, n, DIM]);
    let x = b.g().add(x, pe);
    let mut x = b.g().reshape_(x, vec![(batch * n) as i64, DIM as i64]);
    for i in 0..layer {
        let p = format!("blocks.{i}");
        x = b.vit_block(
            x,
            &Block {
                prefix: &p,
                batch,
                n,
                eps: 1e-6,
                rope: None,
                masked_bias: false,
            },
        )?;
    }
    let p = format!("blocks.{layer}");
    let h = b.ln(x, &format!("{p}.norm1"), DIM, 1e-6)?;
    let qkv = b.qkv(h, &p, false)?;
    let v = b.g().narrow_(qkv, 1, 2 * DIM, DIM);
    let v = b.g().reshape_(v, vec![batch as i64, n as i64, DIM as i64]);
    let v = b.g().narrow_(v, 1, 1, hw);
    let v = b.g().reshape_(v, vec![(batch * hw) as i64, DIM as i64]);
    let sq = b.g().mul(v, v);
    let ss = b.g().sum(sq, vec![1], true);
    let eps = b.scalar("eps", 1e-24);
    let ss = b.g().add(ss, eps);
    let inv = b
        .g()
        .activation(Activation::Rsqrt, ss, f32s(&[batch * hw, 1]));
    let v = b.g().mul(v, inv);
    b.g().set_outputs(vec![v]);
    b.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_rounding_is_nearest_even() {
        assert_eq!(round_bf16(1.0), 1.0);
        assert_eq!(round_bf16(1.0 + 1.0 / 256.0), 1.0); // tie -> even
        assert_eq!(round_bf16(1.0 + 3.0 / 256.0), 1.0 + 4.0 / 256.0);
        assert_eq!(round_bf16(-2.5), -2.5);
    }

    #[test]
    fn bicubic_rows_sum_to_one() {
        for (i, o, s) in [(37, 32, 32.1 / 37.0), (8, 16, 2.0)] {
            let m = bicubic_matrix(i, o, s);
            for r in 0..o {
                let sum: f32 = m[r * i..(r + 1) * i].iter().sum();
                assert!((sum - 1.0).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn rope_tables_have_unit_norm_pairs() {
        let periods: Vec<f32> = (0..16)
            .map(|j| 100f32.powf(2.0 * j as f32 / 32.0))
            .collect();
        let (c, s) = rope_tables(&periods, 4, 5, 64, false);
        for (a, b) in c.iter().zip(&s) {
            assert!((a * a + b * b - 1.0).abs() < 1e-5);
        }
    }
}
