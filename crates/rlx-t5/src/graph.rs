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

//! The rlx graphs: encoder, cross-attention K/V, one KV-cached decoder step,
//! and the full-prefix decoder used for teacher forcing.
//!
//! Every block is pre-norm (RMS norm, no bias) with unscaled attention
//! scores. Token embeddings are looked up on the host.

use crate::config::{Act, T5Config};
use anyhow::Result;
use rlx_core::flow_util::built_from_hir_with_profile;
use rlx_flow::{BuiltModel, CompileProfile, WeightSource};
use rlx_ir::hir::{FusionPolicy, HirGraphExt, HirModule, HirMut, HirNodeId};
use rlx_ir::op::MaskKind;
use rlx_ir::ops::attention::attention_kind_op;
use rlx_ir::{DType, Shape};
use std::collections::HashMap;

/// Source keep-mask parameter of the step graph.
pub const SRC_MASK: &str = "@src_mask";

/// Cross-attention K/V parameters of the step graph.
pub fn cross_names(layer: usize) -> [String; 2] {
    [format!("@cross_k_{layer}"), format!("@cross_v_{layer}")]
}

/// Self-attention cache inputs of the step graph.
pub fn past_names(layer: usize) -> [String; 2] {
    [format!("past_k_{layer}"), format!("past_v_{layer}")]
}

/// Position-bias input of the step graph for a layer that owns a table.
pub fn step_bias_name(layer: usize) -> String {
    format!("bias_{layer}")
}

fn f32s(dims: &[usize]) -> Shape {
    Shape::new(dims, DType::F32)
}

#[derive(Clone, Copy)]
enum Mask {
    /// Additive `[batch, heads, q, k]`.
    Bias(HirNodeId),
    /// `[batch, k]`, 1 = attend.
    Keep(HirNodeId),
}

struct Builder<'a> {
    cfg: &'a T5Config,
    hir: HirModule,
    params: HashMap<String, Vec<f32>>,
    weights: &'a mut dyn WeightSource,
    zero: HirNodeId,
}

impl<'a> Builder<'a> {
    fn new(name: &str, cfg: &'a T5Config, weights: &'a mut dyn WeightSource) -> Self {
        let mut hir = HirModule::new(name).with_fusion_policy(FusionPolicy::Direct);
        // The RMS-norm op takes a bias; T5 has none.
        let zero = hir.param("@zero", f32s(&[cfg.d_model]));
        let params = HashMap::from([("@zero".to_string(), vec![0.0; cfg.d_model])]);
        Self {
            cfg,
            hir,
            params,
            weights,
            zero,
        }
    }

    fn g(&mut self) -> HirMut<'_> {
        HirMut::new(&mut self.hir)
    }

    fn host_param(&mut self, name: &str, data: Vec<f32>, dims: &[usize]) -> HirNodeId {
        self.params.insert(name.to_string(), data);
        self.hir.param(name, f32s(dims))
    }

    fn weight(&mut self, key: &str, transpose: bool) -> Result<HirNodeId> {
        let (data, shape) = self.weights.take(key, transpose)?;
        self.params.insert(key.to_string(), data);
        Ok(self.hir.param(key, f32s(&shape)))
    }

    /// `x Wᵀ` for a stored `[out, in]` matrix.
    fn linear(&mut self, x: HirNodeId, key: &str) -> Result<HirNodeId> {
        let w = self.weight(key, true)?;
        Ok(self.g().mm(x, w))
    }

    fn norm(&mut self, x: HirNodeId, key: &str) -> Result<HirNodeId> {
        let w = self.weight(key, false)?;
        let (zero, eps) = (self.zero, self.cfg.layer_norm_epsilon);
        Ok(self.g().rms_norm(x, w, zero, eps))
    }

    /// Unscaled attention over projected `q`, `k`, `v`, then `o`.
    fn attend(
        &mut self,
        q: HirNodeId,
        k: HirNodeId,
        v: HirNodeId,
        mask: Mask,
        prefix: &str,
    ) -> Result<HirNodeId> {
        let (kind, m) = match mask {
            Mask::Bias(m) => (MaskKind::Bias, m),
            Mask::Keep(m) => (MaskKind::Custom, m),
        };
        let op = attention_kind_op(
            self.cfg.num_heads,
            self.cfg.d_kv,
            None,
            kind,
            Some(1.0),
            None,
        );
        let shape = self.hir.node(q).shape.clone();
        let y = self.g().add_node(op, vec![q, k, v, m], shape);
        self.linear(y, &format!("{prefix}.o.weight"))
    }

    fn project(&mut self, x: HirNodeId, prefix: &str) -> Result<[HirNodeId; 3]> {
        Ok([
            self.linear(x, &format!("{prefix}.q.weight"))?,
            self.linear(x, &format!("{prefix}.k.weight"))?,
            self.linear(x, &format!("{prefix}.v.weight"))?,
        ])
    }

    fn act(&mut self, x: HirNodeId) -> HirNodeId {
        let act = self.cfg.act;
        let mut g = self.g();
        match act {
            Act::Relu => g.relu(x),
            Act::Gelu => g.gelu(x),
            Act::GeluNew => g.gelu_approx(x),
            Act::Silu => g.silu(x),
        }
    }

    /// `x + FF(norm(x))`.
    fn feed_forward(&mut self, x: HirNodeId, prefix: &str) -> Result<HirNodeId> {
        let h = self.norm(x, &format!("{prefix}.layer_norm.weight"))?;
        let p = format!("{prefix}.DenseReluDense");
        let h = if self.cfg.gated {
            let a = self.linear(h, &format!("{p}.wi_0.weight"))?;
            let a = self.act(a);
            let b = self.linear(h, &format!("{p}.wi_1.weight"))?;
            self.g().mul(a, b)
        } else {
            let a = self.linear(h, &format!("{p}.wi.weight"))?;
            self.act(a)
        };
        let y = self.linear(h, &format!("{p}.wo.weight"))?;
        Ok(self.g().add(x, y))
    }

    /// `x + CrossAttention(norm(x))` over projected source K/V.
    fn cross(
        &mut self,
        x: HirNodeId,
        [k, v]: [HirNodeId; 2],
        src_mask: HirNodeId,
        prefix: &str,
    ) -> Result<HirNodeId> {
        let h = self.norm(x, &format!("{prefix}.layer_norm.weight"))?;
        let p = format!("{prefix}.EncDecAttention");
        let q = self.linear(h, &format!("{p}.q.weight"))?;
        let y = self.attend(q, k, v, Mask::Keep(src_mask), &p)?;
        Ok(self.g().add(x, y))
    }

    fn cross_kv(&mut self, hidden: HirNodeId, layer: usize) -> Result<[HirNodeId; 2]> {
        let p = format!("decoder.block.{layer}.layer.1.EncDecAttention");
        Ok([
            self.linear(hidden, &format!("{p}.k.weight"))?,
            self.linear(hidden, &format!("{p}.v.weight"))?,
        ])
    }

    /// Final norm, optional `d_model^-0.5` scale, LM head.
    fn logits(&mut self, x: HirNodeId, head_key: &str) -> Result<HirNodeId> {
        let mut h = self.norm(x, "decoder.final_layer_norm.weight")?;
        if self.cfg.scale_decoder_outputs {
            let s = (self.cfg.d_model as f64).powf(-0.5) as f32;
            let s = self.host_param("@logit_scale", vec![s], &[1]);
            h = self.g().mul(h, s);
        }
        self.linear(h, head_key)
    }

    fn finish(mut self, outputs: Vec<HirNodeId>) -> Result<BuiltModel> {
        self.hir.outputs = outputs;
        built_from_hir_with_profile(self.hir, self.params, CompileProfile::encoder())
    }
}

/// Encoder. Inputs `x [batch, len, d_model]` and the additive key mask
/// `mask [batch, 1, 1, len]`; output: normed hidden states. `biases` holds
/// `[heads, len, len]` for each layer that owns a table.
pub fn encoder(
    cfg: &T5Config,
    weights: &mut dyn WeightSource,
    biases: Vec<Vec<f32>>,
    batch: usize,
    len: usize,
) -> Result<BuiltModel> {
    let mut b = Builder::new("t5_encoder", cfg, weights);
    let mut x = b.hir.input("x", f32s(&[batch, len, cfg.d_model]));
    let mask = b.hir.input("mask", f32s(&[batch, 1, 1, len]));
    let mut bias = mask;
    let mut biases = biases.into_iter();
    for i in 0..cfg.num_layers {
        if cfg.owns_bias(i) {
            // The length is in the name: graphs of several lengths share one
            // parameter scope.
            let table = b.host_param(
                &format!("@bias_{len}_{i}"),
                biases.next().expect("one bias per owning layer"),
                &[1, cfg.num_heads, len, len],
            );
            bias = b.g().add(table, mask);
        }
        let p = format!("encoder.block.{i}.layer");
        let h = b.norm(x, &format!("{p}.0.layer_norm.weight"))?;
        let sa = format!("{p}.0.SelfAttention");
        let [q, k, v] = b.project(h, &sa)?;
        let y = b.attend(q, k, v, Mask::Bias(bias), &sa)?;
        x = b.g().add(x, y);
        x = b.feed_forward(x, &format!("{p}.1"))?;
    }
    let out = b.norm(x, "encoder.final_layer_norm.weight")?;
    b.finish(vec![out])
}

/// Encoder hidden states `hidden [batch, len, d_model]` to every decoder
/// layer's cross-attention K and V, in layer order.
pub fn cross_kv(
    cfg: &T5Config,
    weights: &mut dyn WeightSource,
    batch: usize,
    len: usize,
) -> Result<BuiltModel> {
    let mut b = Builder::new("t5_cross_kv", cfg, weights);
    let hidden = b.hir.input("hidden", f32s(&[batch, len, cfg.d_model]));
    let mut out = Vec::new();
    for i in 0..cfg.num_decoder_layers {
        out.extend(b.cross_kv(hidden, i)?);
    }
    b.finish(out)
}

/// One decoder token for `rows` sequences.
///
/// Inputs: `x [rows, 1, d_model]`, [`step_bias_name`] `[rows, heads, 1,
/// capacity + 1]`, [`past_names`] `[rows, capacity, inner]`. Parameters bound
/// once per source: [`SRC_MASK`] `[rows, src]` and [`cross_names`]
/// `[rows, src, inner]`. Outputs: logits, then each layer's new K and V row.
pub fn step(
    cfg: &T5Config,
    weights: &mut dyn WeightSource,
    head_key: &str,
    rows: usize,
    src: usize,
    capacity: usize,
) -> Result<BuiltModel> {
    let inner = cfg.inner_dim();
    let mut b = Builder::new("t5_decoder_step", cfg, weights);
    let mut x = b.hir.input("x", f32s(&[rows, 1, cfg.d_model]));
    let src_mask = b.hir.param(SRC_MASK, f32s(&[rows, src]));
    let mut bias = None;
    let mut new_kv = Vec::new();
    for i in 0..cfg.num_decoder_layers {
        if cfg.owns_bias(i) {
            let shape = f32s(&[rows, cfg.num_heads, 1, capacity + 1]);
            bias = Some(b.hir.input(step_bias_name(i), shape));
        }
        let bias = bias.expect("layer 0 owns a bias");
        let p = format!("decoder.block.{i}.layer");
        let h = b.norm(x, &format!("{p}.0.layer_norm.weight"))?;
        let sa = format!("{p}.0.SelfAttention");
        let [q, k_new, v_new] = b.project(h, &sa)?;
        let [k_past, v_past] =
            past_names(i).map(|n| b.hir.input(n, f32s(&[rows, capacity, inner])));
        let k = b.g().concat_(vec![k_past, k_new], 1);
        let v = b.g().concat_(vec![v_past, v_new], 1);
        new_kv.extend([k_new, v_new]);
        let y = b.attend(q, k, v, Mask::Bias(bias), &sa)?;
        x = b.g().add(x, y);
        let kv = cross_names(i).map(|n| b.hir.param(n, f32s(&[rows, src, inner])));
        x = b.cross(x, kv, src_mask, &format!("{p}.1"))?;
        x = b.feed_forward(x, &format!("{p}.2"))?;
    }
    let mut out = vec![b.logits(x, head_key)?];
    out.extend(new_kv);
    b.finish(out)
}

/// Full-prefix decoder: `x [batch, len, d_model]`, `hidden [batch, src,
/// d_model]`, `src_mask [batch, src]` to logits `[batch, len, vocab]`.
/// `biases` holds the causal `[heads, len, len]` of each owning layer.
pub fn decoder(
    cfg: &T5Config,
    weights: &mut dyn WeightSource,
    head_key: &str,
    biases: Vec<Vec<f32>>,
    batch: usize,
    len: usize,
    src: usize,
) -> Result<BuiltModel> {
    let mut b = Builder::new("t5_decoder", cfg, weights);
    let mut x = b.hir.input("x", f32s(&[batch, len, cfg.d_model]));
    let hidden = b.hir.input("hidden", f32s(&[batch, src, cfg.d_model]));
    let src_mask = b.hir.input("src_mask", f32s(&[batch, src]));
    let mut bias = None;
    let mut biases = biases.into_iter();
    for i in 0..cfg.num_decoder_layers {
        if cfg.owns_bias(i) {
            let dims = [batch, cfg.num_heads, len, len];
            let table = b.host_param(
                &format!("@causal_{i}"),
                biases.next().expect("one bias per owning layer"),
                &[1, cfg.num_heads, len, len],
            );
            bias = Some(b.g().expand_(table, dims.map(|d| d as i64).to_vec()));
        }
        let bias = bias.expect("layer 0 owns a bias");
        let p = format!("decoder.block.{i}.layer");
        let h = b.norm(x, &format!("{p}.0.layer_norm.weight"))?;
        let sa = format!("{p}.0.SelfAttention");
        let [q, k, v] = b.project(h, &sa)?;
        let y = b.attend(q, k, v, Mask::Bias(bias), &sa)?;
        x = b.g().add(x, y);
        let kv = b.cross_kv(hidden, i)?;
        x = b.cross(x, kv, src_mask, &format!("{p}.1"))?;
        x = b.feed_forward(x, &format!("{p}.2"))?;
    }
    let out = b.logits(x, head_key)?;
    b.finish(vec![out])
}
