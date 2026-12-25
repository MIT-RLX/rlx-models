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

//! The two towers as graphs.
//!
//! ```text
//!   patches [B, N, 3·p·p] → patch projection → [class | patches] + positions → pre_layrnorm
//!     → layers → post_layernorm(class token) → visual_projection            = image_embeds [B, E]
//!   ids [B, S] → token + position embeddings
//!     → layers (causal) → final_layer_norm → pooled token → text_projection = text_embeds [B, E]
//!
//!   layer: x += attn(ln1 x); x += fc2(act(fc1(ln2 x)))
//! ```

use anyhow::{Context, Result, ensure};
use rlx_core::flow_util::WeightMapSource;
use rlx_core::weight_map::WeightMap;
use rlx_flow::{BuiltModel, CompileProfile, Emit, FlowValue, ModelFlow};
use rlx_ir::hir::{HirMut, HirNodeId};
use rlx_ir::op::{self, MaskKind};
use rlx_ir::{DType, HirGraphExt, Shape};

use crate::config::{Activation, TextConfig, VisionConfig};

/// What the towers' layers share.
#[derive(Clone)]
struct Encoder {
    prefix: &'static str,
    heads: usize,
    head_dim: usize,
    eps: f32,
    act: Activation,
    mask: MaskKind,
}

fn linear(emit: &mut Emit<'_>, x: HirNodeId, key: &str) -> Result<HirNodeId> {
    let w = emit.load_param(&format!("{key}.weight"), true)?;
    let b = emit.load_param(&format!("{key}.bias"), false)?;
    let mut g = HirMut::new(emit.hir());
    let y = g.mm(x, w);
    Ok(g.add(y, b))
}

fn layer_norm(emit: &mut Emit<'_>, x: HirNodeId, key: &str, eps: f32) -> Result<HirNodeId> {
    let w = emit.load_param(&format!("{key}.weight"), false)?;
    let b = emit.load_param(&format!("{key}.bias"), false)?;
    Ok(HirMut::new(emit.hir()).ln(x, w, b, eps))
}

impl Encoder {
    fn activation(&self, emit: &mut Emit<'_>, x: HirNodeId) -> HirNodeId {
        match self.act {
            Activation::Gelu => HirMut::new(emit.hir()).gelu(x),
            Activation::QuickGelu => {
                let k = emit.synth_param(
                    &format!("{}.quick_gelu", self.prefix),
                    vec![1.702],
                    Shape::new(&[1], DType::F32),
                );
                let mut g = HirMut::new(emit.hir());
                let s = g.mul(x, k);
                let shape = g.shape(s).clone();
                let s = g.activation(op::Activation::Sigmoid, s, shape);
                g.mul(x, s)
            }
        }
    }

    fn layer(&self, emit: &mut Emit<'_>, x: &FlowValue, i: usize) -> Result<FlowValue> {
        let key = format!("{}.encoder.layers.{i}", self.prefix);
        let n = layer_norm(emit, x.hir_id(), &format!("{key}.layer_norm1"), self.eps)?;
        let q = linear(emit, n, &format!("{key}.self_attn.q_proj"))?;
        let k = linear(emit, n, &format!("{key}.self_attn.k_proj"))?;
        let v = linear(emit, n, &format!("{key}.self_attn.v_proj"))?;
        let a = {
            let mut g = HirMut::new(emit.hir());
            let shape = rlx_ir::shape::attention_shape(g.shape(q));
            g.attention_kind(q, k, v, self.heads, self.head_dim, self.mask, shape)
        };
        let a = linear(emit, a, &format!("{key}.self_attn.out_proj"))?;
        let h = HirMut::new(emit.hir()).add(x.hir_id(), a);
        let n = layer_norm(emit, h, &format!("{key}.layer_norm2"), self.eps)?;
        let m = linear(emit, n, &format!("{key}.mlp.fc1"))?;
        let m = self.activation(emit, m);
        let m = linear(emit, m, &format!("{key}.mlp.fc2"))?;
        let y = HirMut::new(emit.hir()).add(h, m);
        Ok(emit.wrap(y, x.shape.clone()))
    }

    fn layers(&self, mut flow: ModelFlow, n: usize) -> ModelFlow {
        for i in 0..n {
            let e = self.clone();
            flow = flow.plugin_named(format!("layer{i}"), move |emit, x| {
                Ok(Some(e.layer(emit, &x.context("no hidden state")?, i)?))
            });
        }
        flow
    }
}

/// Give a stored tensor the shape the graph broadcasts it with.
fn reshape(w: &mut WeightMap, key: &str, stored: &[usize], shape: Vec<usize>) -> Result<()> {
    let (data, got) = w.take(key)?;
    ensure!(got == stored, "{key}: expected {stored:?}, got {got:?}");
    w.insert(key, data, shape);
    Ok(())
}

/// The vision tower for `batch` images. Input `"patches"` `[batch, grid², 3·p·p]`
/// ([`crate::preprocess::unfold_patches`]), output `[batch, projection_dim]`.
/// Consumes the tensors it uses.
pub fn build_vision_flow(
    cfg: &VisionConfig,
    weights: &mut WeightMap,
    batch: usize,
) -> Result<BuiltModel> {
    cfg.validate()?;
    let (d, seq, pd, p) = (
        cfg.hidden_size,
        cfg.seq_len(),
        cfg.patch_dim(),
        cfg.patch_size,
    );
    let (e, eps, f) = (cfg.projection_dim, cfg.layer_norm_eps, DType::F32);
    const EMB: &str = "vision_model.embeddings";
    let kernel = format!("{EMB}.patch_embedding.weight");
    reshape(weights, &kernel, &[d, 3, p, p], vec![d, pd])?;
    let class = format!("{EMB}.class_embedding");
    reshape(weights, &class, &[d], vec![1, 1, d])?;
    let table = format!("{EMB}.position_embedding.weight");
    reshape(weights, &table, &[seq, d], vec![1, seq, d])?;

    let flow = ModelFlow::new("clip_vision")
        .with_profile(CompileProfile::encoder())
        .input("patches", Shape::new(&[batch, seq - 1, pd], f))
        .plugin_named("embeddings", move |emit, _| {
            let x = emit.flow_input("patches")?.hir_id();
            let w = emit.load_param(&kernel, true)?;
            let cls = emit.load_param(&class, false)?;
            let pos = emit.load_param(&table, false)?;
            let mut g = HirMut::new(emit.hir());
            let x = g.mm(x, w);
            let cls = g.concat_(vec![cls; batch], 0);
            let x = g.concat_(vec![cls, x], 1);
            let x = g.add(x, pos);
            let x = layer_norm(emit, x, "vision_model.pre_layrnorm", eps)?;
            Ok(Some(emit.wrap(x, Shape::new(&[batch, seq, d], f))))
        });
    let encoder = Encoder {
        prefix: "vision_model",
        heads: cfg.num_attention_heads,
        head_dim: d / cfg.num_attention_heads,
        eps,
        act: cfg.hidden_act,
        mask: MaskKind::None,
    };
    encoder
        .layers(flow, cfg.num_hidden_layers)
        .plugin_named("projection", move |emit, x| {
            let x = x.context("no hidden state")?.hir_id();
            let x = {
                let mut g = HirMut::new(emit.hir());
                let x = g.narrow_(x, 1, 0, 1);
                g.reshape_(x, vec![batch as i64, d as i64])
            };
            let x = layer_norm(emit, x, "vision_model.post_layernorm", eps)?;
            let w = emit.load_param("visual_projection.weight", true)?;
            let y = HirMut::new(emit.hir()).mm(x, w);
            Ok(Some(emit.wrap(y, Shape::new(&[batch, e], f))))
        })
        .output("image_embeds")
        .build_with(&mut WeightMapSource(weights), None)
}

/// The text tower for `batch` sequences of `seq` ids. Inputs `"ids"` `[batch, seq]` and
/// `"pool"` `[batch, 1, seq]`, 1 at the pooled position
/// ([`TextConfig::pool_index`]) and 0 elsewhere; output `[batch, projection_dim]`.
/// Attention is causal, so what follows the pooled position has no effect.
/// Consumes the tensors it uses.
pub fn build_text_flow(
    cfg: &TextConfig,
    weights: &mut WeightMap,
    batch: usize,
    seq: usize,
) -> Result<BuiltModel> {
    cfg.validate()?;
    let ctx = cfg.max_position_embeddings;
    ensure!(
        (1..=ctx).contains(&seq),
        "{seq} tokens per text: the model has {ctx} positions"
    );
    let (d, e, eps, f) = (
        cfg.hidden_size,
        cfg.projection_dim,
        cfg.layer_norm_eps,
        DType::F32,
    );
    const TOKENS: &str = "text_model.embeddings.token_embedding.weight";
    const TABLE: &str = "text_model.embeddings.position_embedding.weight";
    let (mut pos, got) = weights.take(TABLE)?;
    ensure!(
        got == [ctx, d],
        "{TABLE}: expected {:?}, got {got:?}",
        [ctx, d]
    );
    pos.truncate(seq * d);
    weights.insert(TABLE, pos, vec![1, seq, d]);

    let flow = ModelFlow::new("clip_text")
        .with_profile(CompileProfile::encoder())
        .input("ids", Shape::new(&[batch, seq], f))
        .input("pool", Shape::new(&[batch, 1, seq], f))
        .plugin_named("embeddings", move |emit, _| {
            let ids = emit.flow_input("ids")?.hir_id();
            let tokens = emit.load_param(TOKENS, false)?;
            let pos = emit.load_param(TABLE, false)?;
            let mut g = HirMut::new(emit.hir());
            let x = g.gather_(tokens, ids, 0);
            let x = g.add(x, pos);
            Ok(Some(emit.wrap(x, Shape::new(&[batch, seq, d], f))))
        });
    let encoder = Encoder {
        prefix: "text_model",
        heads: cfg.num_attention_heads,
        head_dim: d / cfg.num_attention_heads,
        eps,
        act: cfg.hidden_act,
        mask: MaskKind::Causal,
    };
    encoder
        .layers(flow, cfg.num_hidden_layers)
        .plugin_named("projection", move |emit, x| {
            let x = x.context("no hidden state")?.hir_id();
            let x = layer_norm(emit, x, "text_model.final_layer_norm", eps)?;
            let pool = emit.flow_input("pool")?.hir_id();
            let w = emit.load_param("text_projection.weight", true)?;
            let mut g = HirMut::new(emit.hir());
            let x = g.mm(pool, x);
            let x = g.reshape_(x, vec![batch as i64, d as i64]);
            let y = g.mm(x, w);
            Ok(Some(emit.wrap(y, Shape::new(&[batch, e], f))))
        })
        .output("text_embeds")
        .build_with(&mut WeightMapSource(weights), None)
}
