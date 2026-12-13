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

//! The layers every LoopMap module is written against, on top of
//! [`rlx_depth_pro2::nn::Builder`] (checkpoint-named linear, conv and
//! attention).
//!
//! Parameter naming matters for training: a builder parameter is either a
//! checkpoint tensor under its own name, a transposed linear
//! (`{name}.weight.t`), one of the three row blocks of a fused `qkv`
//! (`{name}.weight.{i}`, `{name}.bias.{i}`), or a host-computed constant whose
//! name starts with [`CONST_PREFIX`](crate::nn::CONST_PREFIX). [`crate::train::export_checkpoint`]
//! inverts exactly these forms.

use anyhow::{Result, ensure};
use rlx_depth_pro2::Weights;
use rlx_depth_pro2::nn::Builder;
use rlx_ir::HirGraphExt;
use rlx_ir::hir::HirNodeId;
use std::collections::{HashMap, HashSet};

use crate::config::LN_EPS;

/// Name prefix of the host-computed constants (RoPE tables, position codes):
/// never trained, never exported.
pub const CONST_PREFIX: &str = "const.";

/// A graph under construction plus the checkpoint names read on the host
/// (bias masks, RoPE periods), which the builder does not see.
pub struct Net<'w> {
    /// The checkpoint-named builder.
    pub b: Builder<'w>,
    /// The checkpoint.
    pub w: &'w Weights,
    /// Names consumed on the host.
    pub host_used: HashSet<String>,
}

/// RoPE `(cos, sin)` tables `[L, head_dim / 2]` for one token layout.
#[derive(Debug, Clone, Copy)]
pub struct Rope {
    /// `cos` rows (prefix rows are 1).
    pub cos: HirNodeId,
    /// `sin` rows (prefix rows are 0).
    pub sin: HirNodeId,
}

/// How a block's attention is masked.
#[derive(Debug, Clone, Copy)]
pub enum Mask {
    /// Key mask `[B, L]`.
    Keys(HirNodeId),
    /// Additive bias `[B, 1, L, L]`.
    Bias(HirNodeId),
}

/// Called on every linear inside [`Net::block_hooked`] with
/// `(net, input, name, output)`; returns the output to use. `name` is the
/// linear's checkpoint prefix (`{key}.attn.proj`, `{key}.mlp.fc1`, …) and
/// `{key}.attn.qkv.{0,1,2}` for the q, k, v parts of the fused `qkv`.
pub type LinearHook<'h, 'w> =
    dyn FnMut(&mut Net<'w>, HirNodeId, &str, HirNodeId) -> Result<HirNodeId> + 'h;

/// What a transformer block needs beyond its weights.
#[derive(Debug, Clone, Copy)]
pub struct BlockSpec {
    /// Attention heads.
    pub heads: usize,
    /// Per-head LayerNorm on q and k (`use_qk_norm`, the aggregator).
    pub qk_norm: bool,
}

/// A finished graph: the lowered graph, its parameters and the checkpoint
/// names it read.
pub struct Built {
    /// Lowered graph.
    pub graph: rlx_ir::Graph,
    /// Parameter values by name.
    pub params: HashMap<String, Vec<f32>>,
    /// Checkpoint names read (builder + host).
    pub used: HashSet<String>,
}

impl<'w> Net<'w> {
    /// Start a graph named `name` over `w`.
    pub fn new(name: &str, w: &'w Weights) -> Self {
        Self {
            b: Builder::new(name, w),
            w,
            host_used: HashSet::new(),
        }
    }

    /// Finish with `outputs`.
    pub fn finish(self, outputs: Vec<HirNodeId>) -> Result<Built> {
        let (graph, params, mut used) = self.b.finish(outputs)?;
        used.extend(self.host_used);
        Ok(Built {
            graph,
            params,
            used,
        })
    }

    /// Read `name` on the host (data, shape), recording it as used.
    pub fn host(&mut self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let (data, shape) = self.w.get(name)?;
        self.host_used.insert(name.to_string());
        Ok((data.clone(), shape.clone()))
    }

    /// Record `name` as consumed without reading it (a tensor the released
    /// forward multiplies by zero, e.g. the encoder's `mask_token`).
    pub fn mark_used(&mut self, name: &str) {
        if self.w.has(name) {
            self.host_used.insert(name.to_string());
        }
    }

    /// A host constant under [`CONST_PREFIX`].
    pub fn constant(&mut self, name: &str, data: Vec<f32>, dims: &[usize]) -> HirNodeId {
        self.b
            .constant(&format!("{CONST_PREFIX}{name}"), data, dims)
    }

    /// `nn.LayerNorm` named `prefix` (eps 1e-5) over the last axis.
    pub fn ln(&mut self, x: HirNodeId, prefix: &str) -> Result<HirNodeId> {
        self.b.layer_norm(x, prefix, LN_EPS)
    }

    /// `LinearKMaskedBias` / `nn.Linear` `qkv` of the already-normed `y`
    /// `[.., L, C]`: three `[.., L, C]` projections. The bias is
    /// `bias * bias_mask`; a part whose mask is all zero gets no bias, a
    /// partly masked part multiplies by its mask in the graph so a trained
    /// bias keeps the masked entries out.
    pub fn qkv(&mut self, y: HirNodeId, prefix: &str) -> Result<[HirNodeId; 3]> {
        let p = format!("{prefix}.qkv");
        let out = self.w.shape(&format!("{p}.weight"))?[0];
        ensure!(out % 3 == 0, "{p}.weight has {out} rows");
        let n = out / 3;
        let bias = if self.w.has(&format!("{p}.bias")) {
            Some(self.host(&format!("{p}.bias"))?.0)
        } else {
            None
        };
        let mask = if self.w.has(&format!("{p}.bias_mask")) {
            Some(self.host(&format!("{p}.bias_mask"))?.0)
        } else {
            None
        };
        let mut parts = [y; 3];
        for (i, part) in parts.iter_mut().enumerate() {
            let mut x = self.b.linear_part(y, &p, i, 3, false)?;
            if let Some(bias) = &bias {
                let rows = i * n..(i + 1) * n;
                // A shapes-only checkpoint (no data) builds as if unmasked.
                let m: Vec<f32> = match &mask {
                    Some(m) if !m.is_empty() => m[rows.clone()].to_vec(),
                    _ => vec![1.0; n],
                };
                if m.iter().any(|&v| v != 0.0) {
                    let data = if bias.is_empty() {
                        Vec::new()
                    } else {
                        bias[rows].to_vec()
                    };
                    let bnode = self.b.constant(&format!("{p}.bias.{i}"), data, &[n]);
                    let bnode = if m.iter().all(|&v| v == 1.0) {
                        bnode
                    } else {
                        let mnode = self.constant(&format!("{p}.bias_mask.{i}"), m, &[n]);
                        self.b.g().mul(bnode, mnode)
                    };
                    x = self.b.g().add(x, bnode);
                }
            }
            *part = x;
        }
        Ok(parts)
    }

    /// Per-head LayerNorm (`q_norm` / `k_norm`) of `x` `[B, L, H·d]`.
    pub fn head_norm(&mut self, x: HirNodeId, prefix: &str, heads: usize) -> Result<HirNodeId> {
        let d = self.b.dims(x);
        ensure!(d.len() == 3, "head_norm expects [B, L, C], got {d:?}");
        let (bsz, l, c) = (d[0] as i64, d[1] as i64, d[2]);
        let hd = c / heads;
        let x4 = self
            .b
            .g()
            .reshape_(x, vec![bsz, l, heads as i64, hd as i64]);
        let y = self.ln(x4, prefix)?;
        Ok(self.b.g().reshape_(y, vec![bsz, l, c as i64]))
    }

    /// One `SelfAttentionBlock` at `key` over `x` `[B, L, C]` (eval mode):
    /// `x + γ₁·proj(attn(norm1 x))`, then `x + γ₂·mlp(norm2 x)`, with
    /// optional QK-norm and RoPE (applied after the QK-norm).
    pub fn block(
        &mut self,
        x: HirNodeId,
        key: &str,
        spec: BlockSpec,
        rope: Option<Rope>,
    ) -> Result<HirNodeId> {
        self.block_masked(x, key, spec, rope, None)
    }

    /// [`Self::block`] with an optional key mask `[B, L]` (`1` = attend).
    pub fn block_masked(
        &mut self,
        x: HirNodeId,
        key: &str,
        spec: BlockSpec,
        rope: Option<Rope>,
        mask: Option<HirNodeId>,
    ) -> Result<HirNodeId> {
        self.block_with(x, key, spec, rope, mask.map(Mask::Keys), None)
    }

    /// [`Self::block`] with an additive attention bias `[B, 1, L, L]`
    /// (broadcast over heads; a large negative entry blocks that pair).
    pub fn block_biased(
        &mut self,
        x: HirNodeId,
        key: &str,
        spec: BlockSpec,
        bias: HirNodeId,
    ) -> Result<HirNodeId> {
        self.block_with(x, key, spec, None, Some(Mask::Bias(bias)), None)
    }

    /// [`Self::block`] with `hook` applied to the output of every linear
    /// (for adapters such as LoRA); `mask` as in [`Self::block_masked`] /
    /// [`Self::block_biased`].
    pub fn block_hooked(
        &mut self,
        x: HirNodeId,
        key: &str,
        spec: BlockSpec,
        mask: Option<Mask>,
        hook: &mut LinearHook<'_, 'w>,
    ) -> Result<HirNodeId> {
        self.block_with(x, key, spec, None, mask, Some(hook))
    }

    fn block_with(
        &mut self,
        x: HirNodeId,
        key: &str,
        spec: BlockSpec,
        rope: Option<Rope>,
        mask: Option<Mask>,
        mut hook: Option<&mut LinearHook<'_, 'w>>,
    ) -> Result<HirNodeId> {
        let c = *self.b.dims(x).last().expect("block input has channels");
        let hd = c / spec.heads;
        let y = self.ln(x, &format!("{key}.norm1"))?;
        let [mut q, mut k, mut v] = self.qkv(y, &format!("{key}.attn"))?;
        if let Some(h) = hook.as_mut() {
            for (i, part) in [&mut q, &mut k, &mut v].into_iter().enumerate() {
                *part = h(self, y, &format!("{key}.attn.qkv.{i}"), *part)?;
            }
        }
        if spec.qk_norm {
            q = self.head_norm(q, &format!("{key}.attn.q_norm"), spec.heads)?;
            k = self.head_norm(k, &format!("{key}.attn.k_norm"), spec.heads)?;
        }
        if let Some(r) = rope {
            let mut g = self.b.g();
            q = g.rope(q, r.cos, r.sin, hd);
            k = g.rope(k, r.cos, r.sin, hd);
        }
        let a = match mask {
            Some(Mask::Bias(bias)) => {
                let mut g = self.b.g();
                let shape = g.shape(q).clone();
                g.attention_bias(q, k, v, bias, spec.heads, hd, shape)
            }
            Some(Mask::Keys(m)) => self.b.attend(q, k, v, Some(m), spec.heads, hd),
            None => self.b.attend(q, k, v, None, spec.heads, hd),
        };
        let mut o = self.b.linear(a, &format!("{key}.attn.proj"), true)?;
        if let Some(h) = hook.as_mut() {
            o = h(self, a, &format!("{key}.attn.proj"), o)?;
        }
        let o = self.layer_scale(o, &format!("{key}.ls1.gamma"), c)?;
        let x = self.b.g().add(x, o);
        let y = self.ln(x, &format!("{key}.norm2"))?;
        let mut h1 = self.b.linear(y, &format!("{key}.mlp.fc1"), true)?;
        if let Some(h) = hook.as_mut() {
            h1 = h(self, y, &format!("{key}.mlp.fc1"), h1)?;
        }
        let h1 = self.b.g().gelu(h1);
        let mut m = self.b.linear(h1, &format!("{key}.mlp.fc2"), true)?;
        if let Some(h) = hook.as_mut() {
            m = h(self, h1, &format!("{key}.mlp.fc2"), m)?;
        }
        let m = self.layer_scale(m, &format!("{key}.ls2.gamma"), c)?;
        Ok(self.b.g().add(x, m))
    }

    fn layer_scale(&mut self, x: HirNodeId, key: &str, c: usize) -> Result<HirNodeId> {
        if !self.w.has(key) {
            return Ok(x);
        }
        let g = self.b.weight(key, &[c])?;
        Ok(self.b.g().mul(x, g))
    }

    /// DINOv3 axial RoPE tables (`RopePositionEmbedding`, coordinates
    /// normalized by the longer grid side) for `prefix` untouched tokens then
    /// the `gh × gw` patches, from the checkpoint's `periods` buffer at
    /// `periods_key`. Each half-row is `[angles(h, periods), angles(w,
    /// periods)]`, NeoX layout, as `rope_rotate_half` expects.
    pub fn dinov3_rope(
        &mut self,
        periods_key: &str,
        prefix: usize,
        gh: usize,
        gw: usize,
    ) -> Result<Rope> {
        let (mut periods, shape) = self.host(periods_key)?;
        if periods.is_empty() {
            // Shapes-only checkpoint: the table shapes are all that matter.
            periods = vec![1.0; shape[0]];
        }
        let q = periods.len();
        let half = 2 * q;
        let max_hw = gh.max(gw) as f32;
        let coord = |i: usize| 2.0f32 * ((i as f32 + 0.5) / max_hw) - 1.0;
        let two_pi = (2.0 * std::f64::consts::PI) as f32;
        let seq = prefix + gh * gw;
        let mut cos = vec![1.0f32; seq * half];
        let mut sin = vec![0.0f32; seq * half];
        for y in 0..gh {
            for x in 0..gw {
                let row = prefix + y * gw + x;
                for (axis, c) in [coord(y), coord(x)].into_iter().enumerate() {
                    for (j, &p) in periods.iter().enumerate() {
                        let angle = (two_pi * c) / p;
                        let idx = row * half + axis * q + j;
                        cos[idx] = (angle as f64).cos() as f32;
                        sin[idx] = (angle as f64).sin() as f32;
                    }
                }
            }
        }
        let tag = format!("{periods_key}.{prefix}.{gh}x{gw}");
        Ok(Rope {
            cos: self.constant(&format!("{tag}.cos"), cos, &[seq, half]),
            sin: self.constant(&format!("{tag}.sin"), sin, &[seq, half]),
        })
    }
}
