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
//! the full-prefix decoder used for teacher forcing, and the classifier.
//!
//! Every stack takes token ids and position rows (`[batch, len]` each, as f32)
//! and looks its embeddings up itself. The token table is `[d_model, vocab]`, as
//! the head multiplies fastest by; a tied one so exists once, however many
//! graphs use it.

use crate::config::{Act, BartConfig, Family};
use crate::weights::{LOGITS_BIAS, Weights};
use anyhow::Result;
use rlx_core::flow_util::built_from_hir_with_profile;
use rlx_flow::{BuiltModel, CompileProfile, WeightSource};
use rlx_ir::hir::{FusionPolicy, HirGraphExt, HirModule, HirMut, HirNodeId};
use rlx_ir::op::MaskKind;
use rlx_ir::ops::attention::attention_kind_op;
use rlx_ir::{DType, Shape};
use std::collections::HashMap;

/// `torch.nn.LayerNorm`'s default.
const LN_EPS: f32 = 1e-5;

/// Source keep-mask parameter of the step graph.
pub const SRC_MASK: &str = "@src_mask";
/// `sqrt(d_model)`, when the config scales embeddings.
const SCALE: &str = "@embed_scale";

/// Cross-attention K/V parameters of the step graph.
pub fn cross_names(layer: usize) -> [String; 2] {
    [format!("@cross_k_{layer}"), format!("@cross_v_{layer}")]
}

/// Self-attention cache inputs of the step graph.
pub fn past_names(layer: usize) -> [String; 2] {
    [format!("past_k_{layer}"), format!("past_v_{layer}")]
}

fn f32s(dims: &[usize]) -> Shape {
    Shape::new(dims, DType::F32)
}

/// What the graphs need to know about the checkpoint besides the config.
#[derive(Clone)]
pub struct Keys {
    pub prefix: &'static str,
    pub embed: String,
    pub head: String,
    pub logits_bias: bool,
}

impl Keys {
    pub fn of(w: &Weights) -> Self {
        Self {
            prefix: w.prefix,
            embed: w.embed_key.clone(),
            head: w.head_key.clone(),
            logits_bias: w.has_logits_bias,
        }
    }
}

#[derive(Clone, Copy)]
enum Mask {
    Causal,
    /// `[batch, keys]`, 1 = attend.
    Keep(HirNodeId),
}

struct Builder<'a> {
    cfg: &'a BartConfig,
    keys: &'a Keys,
    hir: HirModule,
    params: HashMap<String, Vec<f32>>,
    nodes: HashMap<String, HirNodeId>,
    weights: &'a mut dyn WeightSource,
}

impl<'a> Builder<'a> {
    fn new(
        name: &str,
        cfg: &'a BartConfig,
        keys: &'a Keys,
        weights: &'a mut dyn WeightSource,
    ) -> Self {
        Self {
            cfg,
            keys,
            hir: HirModule::new(name).with_fusion_policy(FusionPolicy::Direct),
            params: HashMap::new(),
            nodes: HashMap::new(),
            weights,
        }
    }

    fn g(&mut self) -> HirMut<'_> {
        HirMut::new(&mut self.hir)
    }

    fn key(&self, tail: &str) -> String {
        format!("{}{tail}", self.keys.prefix)
    }

    fn weight(&mut self, key: &str, transpose: bool) -> Result<HirNodeId> {
        // The token table and its scale are used more than once.
        if let Some(&node) = self.nodes.get(key) {
            return Ok(node);
        }
        let (data, shape) = self.weights.take(key, transpose)?;
        self.params.insert(key.to_string(), data);
        let node = self.hir.param(key, f32s(&shape));
        self.nodes.insert(key.to_string(), node);
        Ok(node)
    }

    /// `x Wᵀ + b` for a stored `[out, in]` matrix.
    fn linear(&mut self, x: HirNodeId, key: &str) -> Result<HirNodeId> {
        let w = self.weight(&format!("{key}.weight"), true)?;
        let b = self.weight(&format!("{key}.bias"), false)?;
        let y = self.g().mm(x, w);
        Ok(self.g().add(y, b))
    }

    fn norm(&mut self, x: HirNodeId, key: &str) -> Result<HirNodeId> {
        let w = self.weight(&format!("{key}.weight"), false)?;
        let b = self.weight(&format!("{key}.bias"), false)?;
        Ok(self.g().ln(x, w, b, LN_EPS))
    }

    /// One sub-layer with its residual: `x + f(norm(x))` for mBART,
    /// `norm(x + f(x))` for BART.
    fn residual(
        &mut self,
        x: HirNodeId,
        norm: &str,
        f: impl FnOnce(&mut Self, HirNodeId) -> Result<HirNodeId>,
    ) -> Result<HirNodeId> {
        if self.cfg.family == Family::MBart {
            let h = self.norm(x, norm)?;
            let y = f(self, h)?;
            Ok(self.g().add(x, y))
        } else {
            let y = f(self, x)?;
            let y = self.g().add(x, y);
            self.norm(y, norm)
        }
    }

    fn attend(
        &mut self,
        [q, k, v]: [HirNodeId; 3],
        mask: Mask,
        heads: usize,
        key: &str,
    ) -> Result<HirNodeId> {
        let (kind, inputs) = match mask {
            Mask::Causal => (MaskKind::Causal, vec![q, k, v]),
            Mask::Keep(m) => (MaskKind::Custom, vec![q, k, v, m]),
        };
        let op = attention_kind_op(heads, self.cfg.d_model / heads, None, kind, None, None);
        let shape = self.hir.node(q).shape.clone();
        let y = self.g().add_node(op, inputs, shape);
        self.linear(y, &format!("{key}.out_proj"))
    }

    fn qkv(&mut self, x: HirNodeId, key: &str) -> Result<[HirNodeId; 3]> {
        Ok([
            self.linear(x, &format!("{key}.q_proj"))?,
            self.linear(x, &format!("{key}.k_proj"))?,
            self.linear(x, &format!("{key}.v_proj"))?,
        ])
    }

    fn feed_forward(&mut self, x: HirNodeId, layer: &str) -> Result<HirNodeId> {
        self.residual(x, &format!("{layer}.final_layer_norm"), |b, h| {
            let h = b.linear(h, &format!("{layer}.fc1"))?;
            let act = b.cfg.act;
            let mut g = b.g();
            let h = match act {
                Act::Relu => g.relu(h),
                Act::Gelu => g.gelu(h),
                Act::GeluNew => g.gelu_approx(h),
                Act::Silu => g.silu(h),
            };
            b.linear(h, &format!("{layer}.fc2"))
        })
    }

    /// mBART's norm after a whole stack.
    fn stack_norm(&mut self, x: HirNodeId, side: &str) -> Result<HirNodeId> {
        if self.cfg.family == Family::MBart {
            let key = self.key(&format!("{side}.layer_norm"));
            self.norm(x, &key)
        } else {
            Ok(x)
        }
    }

    /// Inputs `[ids, positions]` to scaled token plus position embeddings,
    /// normalised.
    fn embed(&mut self, names: [&str; 2], dims: [usize; 2], side: &str) -> Result<HirNodeId> {
        let [ids, positions] = names.map(|n| self.hir.input(n, f32s(&dims)));
        let table = self.weight(&self.keys.embed.clone(), true)?;
        let mut g = self.g();
        let x = g.gather_(table, ids, 1);
        let mut x = g.transpose_(x, vec![1, 2, 0]);
        if self.cfg.scale_embedding {
            let s = match self.nodes.get(SCALE) {
                Some(&s) => s,
                None => {
                    self.params
                        .insert(SCALE.into(), vec![self.cfg.embed_scale()]);
                    let s = self.hir.param(SCALE, f32s(&[1]));
                    self.nodes.insert(SCALE.into(), s);
                    s
                }
            };
            x = self.g().mul(x, s);
        }
        let key = self.key(&format!("{side}.embed_positions.weight"));
        let table = self.weight(&key, false)?;
        let p = self.g().gather_(table, positions, 0);
        let x = self.g().add(x, p);
        let key = self.key(&format!("{side}.layernorm_embedding"));
        self.norm(x, &key)
    }

    fn encoder(&mut self, mut x: HirNodeId, mask: HirNodeId) -> Result<HirNodeId> {
        let heads = self.cfg.encoder_attention_heads;
        for i in 0..self.cfg.encoder_layers {
            let p = self.key(&format!("encoder.layers.{i}"));
            let sa = format!("{p}.self_attn");
            x = self.residual(x, &format!("{sa}_layer_norm"), |b, h| {
                let qkv = b.qkv(h, &sa)?;
                b.attend(qkv, Mask::Keep(mask), heads, &sa)
            })?;
            x = self.feed_forward(x, &p)?;
        }
        self.stack_norm(x, "encoder")
    }

    fn decoder_layer(&self, layer: usize) -> String {
        self.key(&format!("decoder.layers.{layer}"))
    }

    fn cross_kv(&mut self, hidden: HirNodeId, layer: usize) -> Result<[HirNodeId; 2]> {
        let p = self.decoder_layer(layer);
        Ok([
            self.linear(hidden, &format!("{p}.encoder_attn.k_proj"))?,
            self.linear(hidden, &format!("{p}.encoder_attn.v_proj"))?,
        ])
    }

    fn cross(
        &mut self,
        x: HirNodeId,
        [k, v]: [HirNodeId; 2],
        src_mask: HirNodeId,
        layer: usize,
    ) -> Result<HirNodeId> {
        let ca = format!("{}.encoder_attn", self.decoder_layer(layer));
        let heads = self.cfg.decoder_attention_heads;
        self.residual(x, &format!("{ca}_layer_norm"), |b, h| {
            let q = b.linear(h, &format!("{ca}.q_proj"))?;
            b.attend([q, k, v], Mask::Keep(src_mask), heads, &ca)
        })
    }

    /// Causal decoder over whole prefixes: last hidden states.
    fn decoder(
        &mut self,
        mut x: HirNodeId,
        hidden: HirNodeId,
        src_mask: HirNodeId,
    ) -> Result<HirNodeId> {
        let heads = self.cfg.decoder_attention_heads;
        for i in 0..self.cfg.decoder_layers {
            let p = self.decoder_layer(i);
            let sa = format!("{p}.self_attn");
            x = self.residual(x, &format!("{sa}_layer_norm"), |b, h| {
                let qkv = b.qkv(h, &sa)?;
                b.attend(qkv, Mask::Causal, heads, &sa)
            })?;
            let kv = self.cross_kv(hidden, i)?;
            x = self.cross(x, kv, src_mask, i)?;
            x = self.feed_forward(x, &p)?;
        }
        self.stack_norm(x, "decoder")
    }

    fn logits(&mut self, x: HirNodeId) -> Result<HirNodeId> {
        let w = self.weight(&self.keys.head.clone(), true)?;
        let y = self.g().mm(x, w);
        if !self.keys.logits_bias {
            return Ok(y);
        }
        let b = self.weight(LOGITS_BIAS, false)?;
        Ok(self.g().add(y, b))
    }

    fn finish(mut self, outputs: Vec<HirNodeId>) -> Result<BuiltModel> {
        self.hir.outputs = outputs;
        built_from_hir_with_profile(self.hir, self.params, CompileProfile::encoder())
    }
}

/// Encoder. Inputs `ids`, `positions` and `mask` (1 = attend), each `[batch,
/// len]`; output: last hidden states.
pub fn encoder(
    cfg: &BartConfig,
    keys: &Keys,
    weights: &mut dyn WeightSource,
    batch: usize,
    len: usize,
) -> Result<BuiltModel> {
    let mut b = Builder::new("bart_encoder", cfg, keys, weights);
    let x = b.embed(["ids", "positions"], [batch, len], "encoder")?;
    let mask = b.hir.input("mask", f32s(&[batch, len]));
    let out = b.encoder(x, mask)?;
    b.finish(vec![out])
}

/// Encoder hidden states `hidden [batch, len, d_model]` to every decoder
/// layer's cross-attention K and V, in layer order.
pub fn cross_kv(
    cfg: &BartConfig,
    keys: &Keys,
    weights: &mut dyn WeightSource,
    batch: usize,
    len: usize,
) -> Result<BuiltModel> {
    let mut b = Builder::new("bart_cross_kv", cfg, keys, weights);
    let hidden = b.hir.input("hidden", f32s(&[batch, len, cfg.d_model]));
    let mut out = Vec::new();
    for i in 0..cfg.decoder_layers {
        out.extend(b.cross_kv(hidden, i)?);
    }
    b.finish(out)
}

/// One decoder token for `rows` sequences.
///
/// Inputs: `ids` and `positions` `[rows, 1]`, `mask [rows, capacity + 1]` over the
/// cache and the new token, [`past_names`] `[rows, capacity, d_model]`.
/// Parameters bound once per source: [`SRC_MASK`] `[rows, src]` and
/// [`cross_names`] `[rows, src, d_model]`. Outputs: logits, then each
/// layer's new K and V row.
pub fn step(
    cfg: &BartConfig,
    keys: &Keys,
    weights: &mut dyn WeightSource,
    rows: usize,
    src: usize,
    capacity: usize,
) -> Result<BuiltModel> {
    let d = cfg.d_model;
    let heads = cfg.decoder_attention_heads;
    let mut b = Builder::new("bart_decoder_step", cfg, keys, weights);
    let mut x = b.embed(["ids", "positions"], [rows, 1], "decoder")?;
    let mask = b.hir.input("mask", f32s(&[rows, capacity + 1]));
    let src_mask = b.hir.param(SRC_MASK, f32s(&[rows, src]));
    let mut new_kv = Vec::new();
    for i in 0..cfg.decoder_layers {
        let p = b.decoder_layer(i);
        let sa = format!("{p}.self_attn");
        x = b.residual(x, &format!("{sa}_layer_norm"), |b, h| {
            let [q, k_new, v_new] = b.qkv(h, &sa)?;
            let [k_past, v_past] =
                past_names(i).map(|n| b.hir.input(n, f32s(&[rows, capacity, d])));
            let k = b.g().concat_(vec![k_past, k_new], 1);
            let v = b.g().concat_(vec![v_past, v_new], 1);
            new_kv.extend([k_new, v_new]);
            b.attend([q, k, v], Mask::Keep(mask), heads, &sa)
        })?;
        let kv = cross_names(i).map(|n| b.hir.param(n, f32s(&[rows, src, d])));
        x = b.cross(x, kv, src_mask, i)?;
        x = b.feed_forward(x, &p)?;
    }
    let x = b.stack_norm(x, "decoder")?;
    let mut out = vec![b.logits(x)?];
    out.extend(new_kv);
    b.finish(out)
}

/// Full-prefix decoder: `ids` and `positions` `[batch, len]`, `hidden [batch, src,
/// d_model]`, `src_mask [batch, src]` to logits `[batch, len, vocab]`.
pub fn decoder(
    cfg: &BartConfig,
    keys: &Keys,
    weights: &mut dyn WeightSource,
    batch: usize,
    len: usize,
    src: usize,
) -> Result<BuiltModel> {
    let mut b = Builder::new("bart_decoder", cfg, keys, weights);
    let x = b.embed(["ids", "positions"], [batch, len], "decoder")?;
    let hidden = b.hir.input("hidden", f32s(&[batch, src, cfg.d_model]));
    let src_mask = b.hir.input("src_mask", f32s(&[batch, src]));
    let x = b.decoder(x, hidden, src_mask)?;
    let out = b.logits(x)?;
    b.finish(vec![out])
}

/// `BartForSequenceClassification`: source `ids`, the decoder's `shifted` ones,
/// their `positions` and `mask` over the source, all `[batch, len]`, and `pick [batch, 1, len]`, one-hot at the token whose decoder
/// state is classified. Output: `[batch, 1, labels]`.
pub fn classifier(
    cfg: &BartConfig,
    keys: &Keys,
    weights: &mut dyn WeightSource,
    batch: usize,
    len: usize,
) -> Result<BuiltModel> {
    let mut b = Builder::new("bart_classifier", cfg, keys, weights);
    let x = b.embed(["ids", "positions"], [batch, len], "encoder")?;
    let y = b.embed(["shifted", "shifted_positions"], [batch, len], "decoder")?;
    let mask = b.hir.input("mask", f32s(&[batch, len]));
    let pick = b.hir.input("pick", f32s(&[batch, 1, len]));
    let hidden = b.encoder(x, mask)?;
    let h = b.decoder(y, hidden, mask)?;
    let h = b.g().mm(pick, h);
    let h = b.linear(h, "classification_head.dense")?;
    let h = b.g().tanh(h);
    let out = b.linear(h, "classification_head.out_proj")?;
    b.finish(vec![out])
}
