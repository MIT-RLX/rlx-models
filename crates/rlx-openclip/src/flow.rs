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

//! The vision tower as one graph.
//!
//! ```text
//!   patches [B, N, 3·p·p] → patch projection → [class | patches] + positions
//!     → pre_layrnorm                                     = hidden state 0
//!     → layer l: x += attn(ln1 x); x += fc2(gelu(fc1(ln2 x)))   = hidden state l
//!     → post_layernorm(class token) → visual_projection  = image_embeds [B, E]
//! ```

use anyhow::{Context, Result, ensure};
use rlx_core::flow_util::WeightMapSource;
use rlx_core::weight_map::WeightMap;
use rlx_flow::{BuiltModel, CompileProfile, Emit, FlowValue, ModelFlow};
use rlx_ir::hir::HirMut;
use rlx_ir::op::MaskKind;
use rlx_ir::{DType, HirGraphExt, Shape};

use crate::config::OpenClipVisionConfig;

/// What the graph returns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionOutputs {
    /// Hidden states, numbered as in `transformers`' `output_hidden_states`: 0 is
    /// the input of the first layer, `l` the output of layer `l`.
    pub hidden_layers: Vec<usize>,
    /// The projected image embedding. Without it the layers after the last
    /// requested one are left out.
    pub projection: bool,
}

impl VisionOutputs {
    /// Order of the graph's outputs: `None` is the image embedding.
    pub fn order(&self) -> Vec<Option<usize>> {
        let mut l = self.hidden_layers.clone();
        l.sort_unstable();
        l.dedup();
        let mut v: Vec<Option<usize>> = l.into_iter().map(Some).collect();
        if self.projection {
            v.push(None);
        }
        // the primary output of a flow comes first
        v.rotate_right(1);
        v
    }

    fn depth(&self, cfg: &OpenClipVisionConfig) -> Result<usize> {
        let last = self.hidden_layers.iter().copied().max();
        ensure!(self.projection || last.is_some(), "no output requested");
        ensure!(
            last.unwrap_or(0) <= cfg.num_hidden_layers,
            "hidden state {last:?} of a tower with {} layers",
            cfg.num_hidden_layers
        );
        Ok(if self.projection {
            cfg.num_hidden_layers
        } else {
            last.unwrap_or(0)
        })
    }
}

fn layer_norm(emit: &mut Emit<'_>, x: &FlowValue, key: &str, eps: f32) -> Result<FlowValue> {
    let g = emit.load_param(&format!("{key}.weight"), false)?;
    let b = emit.load_param(&format!("{key}.bias"), false)?;
    let y = HirMut::new(emit.hir()).ln(x.hir_id(), g, b, eps);
    Ok(emit.wrap(y, x.shape.clone()))
}

fn encoder_layer(
    emit: &mut Emit<'_>,
    x: &FlowValue,
    i: usize,
    cfg: &OpenClipVisionConfig,
) -> Result<FlowValue> {
    let key = format!("vision_model.encoder.layers.{i}");
    let heads = cfg.num_attention_heads;
    let linear = |emit: &mut Emit<'_>, x, name: &str| -> Result<_> {
        let w = emit.load_param(&format!("{key}.{name}.weight"), true)?;
        let b = emit.load_param(&format!("{key}.{name}.bias"), false)?;
        let mut gb = HirMut::new(emit.hir());
        let y = gb.mm(x, w);
        Ok(gb.add(y, b))
    };
    let n = layer_norm(emit, x, &format!("{key}.layer_norm1"), cfg.layer_norm_eps)?.hir_id();
    let q = linear(emit, n, "self_attn.q_proj")?;
    let k = linear(emit, n, "self_attn.k_proj")?;
    let v = linear(emit, n, "self_attn.v_proj")?;
    let a = {
        let mut gb = HirMut::new(emit.hir());
        let shape = rlx_ir::shape::attention_shape(gb.shape(q));
        let dim = cfg.hidden_size / heads;
        gb.attention_kind(q, k, v, heads, dim, MaskKind::None, shape)
    };
    let a = linear(emit, a, "self_attn.out_proj")?;
    let h = HirMut::new(emit.hir()).add(x.hir_id(), a);
    let h = emit.wrap(h, x.shape.clone());
    let n = layer_norm(emit, &h, &format!("{key}.layer_norm2"), cfg.layer_norm_eps)?.hir_id();
    let m = linear(emit, n, "mlp.fc1")?;
    let m = HirMut::new(emit.hir()).gelu(m);
    let m = linear(emit, m, "mlp.fc2")?;
    let y = HirMut::new(emit.hir()).add(h.hir_id(), m);
    Ok(emit.wrap(y, x.shape.clone()))
}

/// The tower for `batch` images. Input `"patches"` `[batch, grid², 3·p·p]`
/// ([`crate::preprocess::unfold_patches`]); outputs in [`VisionOutputs::order`].
/// Consumes the tensors it uses, and fails on tensors no such model has.
pub fn build_vision_flow(
    cfg: &OpenClipVisionConfig,
    weights: &mut WeightMap,
    batch: usize,
    outputs: &VisionOutputs,
) -> Result<BuiltModel> {
    cfg.validate()?;
    let depth = outputs.depth(cfg)?;
    let (d, seq, pd, e) = (
        cfg.hidden_size,
        cfg.seq_len(),
        cfg.patch_dim(),
        cfg.projection_dim,
    );
    let (np, f) = (seq - 1, DType::F32);

    // host layout of the stem: kernel [d, 3, p, p] as a matrix, embeddings broadcast
    let stem = "vision_model.embeddings";
    for (name, stored, shape) in [
        (
            "patch_embedding.weight",
            vec![d, 3, cfg.patch_size, cfg.patch_size],
            vec![d, pd],
        ),
        ("class_embedding", vec![d], vec![1, 1, d]),
        ("position_embedding.weight", vec![seq, d], vec![1, seq, d]),
    ] {
        let key = format!("{stem}.{name}");
        let (data, got) = weights.take(&key)?;
        ensure!(got == stored, "{key}: expected {stored:?}, got {got:?}");
        weights.insert(key, data, shape);
    }

    let mut flow = ModelFlow::new("openclip_vision")
        .with_profile(CompileProfile::encoder())
        .input("patches", Shape::new(&[batch, np, pd], f));
    // every tapped state but the primary output is a side output
    let primary = outputs.order()[0];
    let tap = {
        let layers = outputs.hidden_layers.clone();
        move |emit: &mut Emit<'_>, l: usize, x: &FlowValue| {
            if layers.contains(&l) && primary != Some(l) {
                let side = (format!("hidden_{l}"), x.hir_id());
                emit.state.side_outputs.push(side);
            }
        }
    };

    let (eps, tap0) = (cfg.layer_norm_eps, tap.clone());
    flow = flow.plugin_named("embeddings", move |emit, _| {
        let x = emit.flow_input("patches")?.hir_id();
        let w = emit.load_param("vision_model.embeddings.patch_embedding.weight", true)?;
        let cls = emit.load_param("vision_model.embeddings.class_embedding", false)?;
        let pos = emit.load_param("vision_model.embeddings.position_embedding.weight", false)?;
        let mut gb = HirMut::new(emit.hir());
        let x = gb.mm(x, w);
        let cls = gb.concat_(vec![cls; batch], 0);
        let x = gb.concat_(vec![cls, x], 1);
        let x = gb.add(x, pos);
        let x = emit.wrap(x, Shape::new(&[batch, seq, d], f));
        let x = layer_norm(emit, &x, "vision_model.pre_layrnorm", eps)?;
        tap0(emit, 0, &x);
        Ok(Some(x))
    });
    for i in 0..depth {
        let (cfg, tap) = (cfg.clone(), tap.clone());
        flow = flow.plugin_named(format!("layer{i}"), move |emit, prev| {
            let x = encoder_layer(emit, &prev.context("no hidden state")?, i, &cfg)?;
            tap(emit, i + 1, &x);
            Ok(Some(x))
        });
    }
    if outputs.projection {
        flow = flow.plugin_named("projection", move |emit, prev| {
            let x = prev.context("no hidden state")?.hir_id();
            let x = {
                let mut gb = HirMut::new(emit.hir());
                let x = gb.narrow_(x, 1, 0, 1);
                gb.reshape_(x, vec![batch as i64, d as i64])
            };
            let x = emit.wrap(x, Shape::new(&[batch, d], f));
            let x = layer_norm(emit, &x, "vision_model.post_layernorm", eps)?;
            let w = emit.load_param("visual_projection.weight", true)?;
            let y = HirMut::new(emit.hir()).mm(x.hir_id(), w);
            Ok(Some(emit.wrap(y, Shape::new(&[batch, e], f))))
        });
    }
    let built = flow
        .output(match primary {
            None => "image_embeds".to_string(),
            Some(l) => format!("hidden_{l}"),
        })
        .build_with(&mut WeightMapSource(weights), None)?;

    // what is left must be the part of the tower that was cut off
    let known = |k: &str| {
        k == "vision_model.embeddings.position_ids"
            || (!outputs.projection
                && (k == "visual_projection.weight"
                    || k.starts_with("vision_model.post_layernorm.")
                    || k.strip_prefix("vision_model.encoder.layers.")
                        .and_then(|r| r.split('.').next()?.parse::<usize>().ok())
                        .is_some_and(|l| l >= depth && l < cfg.num_hidden_layers)))
    };
    let mut extra: Vec<&str> = weights.keys().filter(|k| !known(k)).collect();
    extra.sort_unstable();
    ensure!(
        extra.is_empty(),
        "{} tensors do not belong to this vision tower, e.g. {:?}",
        extra.len(),
        &extra[..extra.len().min(4)]
    );
    Ok(built)
}
