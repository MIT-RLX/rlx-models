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

//! The decoder as rlx graphs.
//!
//! ```text
//!   ids [n] → token embedding (→ project_in) + position embedding
//!     → layer: x += attn(ln x); x += mlp(ln x)      (OPT post-norm: x = ln(x + ...))
//!     → (final norm) (→ project_out) → LM head = logits
//! ```
//!
//! [`full`] runs a whole sequence and returns the logits of every position.
//! [`step`] runs `width` tokens after `capacity` cached rows and returns the
//! logits of one of them. They share everything but the mask and the cache.

use std::collections::{BTreeMap, HashMap};

use anyhow::Result;
use rlx_core::autoregressive::past_kv_input_names;
use rlx_core::flow_util::built_from_hir_with_profile;
use rlx_flow::{BuiltModel, CompileProfile};
use rlx_ir::hir::{FusionPolicy, HirGraphExt, HirModule, HirMut, HirNodeId};
use rlx_ir::op::MaskKind;
use rlx_ir::ops::attention::attention_kind_op;
use rlx_ir::{DType, Shape};

use crate::config::{Arch, Gpt2Config};
use crate::weights::{HEAD, Spec};

/// A graph and the checkpoint tensors to bind to it.
pub(crate) struct Built {
    pub model: BuiltModel,
    pub weights: Vec<String>,
    /// Parameters no checkpoint has (the identity of a norm without weights, score scales).
    pub constants: Vec<(String, Vec<f32>)>,
}

struct Builder<'a> {
    cfg: &'a Gpt2Config,
    hir: HirModule,
    specs: BTreeMap<String, Spec>,
    nodes: HashMap<String, HirNodeId>,
    weights: Vec<String>,
    constants: Vec<(String, Vec<f32>)>,
}

/// Mask and past of a cached step.
struct Cache {
    mask: HirNodeId,
    kind: MaskKind,
    past: Vec<HirNodeId>,
    /// K and V of the new tokens, per layer.
    new: Vec<HirNodeId>,
}

fn f32s(dims: &[usize]) -> Shape {
    Shape::new(dims, DType::F32)
}

impl<'a> Builder<'a> {
    fn new(cfg: &'a Gpt2Config, name: &str) -> Self {
        Self {
            cfg,
            hir: HirModule::new(name).with_fusion_policy(FusionPolicy::Direct),
            specs: cfg.tensors(),
            nodes: HashMap::new(),
            weights: vec![],
            constants: vec![],
        }
    }

    fn g(&mut self) -> HirMut<'_> {
        HirMut::new(&mut self.hir)
    }

    fn weight(&mut self, name: &str) -> HirNodeId {
        if let Some(&id) = self.nodes.get(name) {
            return id;
        }
        let spec = &self.specs[name];
        let mut shape = spec.shape.clone();
        if spec.transpose {
            shape.reverse();
        }
        let id = self.hir.param(name, f32s(&shape));
        self.nodes.insert(name.to_string(), id);
        self.weights.push(name.to_string());
        id
    }

    fn constant(&mut self, name: &str, value: f32) -> HirNodeId {
        if let Some(&id) = self.nodes.get(name) {
            return id;
        }
        let d = self.cfg.hidden_size;
        let id = self.hir.param(name, f32s(&[d]));
        self.nodes.insert(name.to_string(), id);
        self.constants.push((name.to_string(), vec![value; d]));
        id
    }

    fn linear(&mut self, x: HirNodeId, name: &str) -> HirNodeId {
        let w = self.weight(&format!("{name}.weight"));
        let y = self.g().mm(x, w);
        if !self.cfg.bias {
            return y;
        }
        let b = self.weight(&format!("{name}.bias"));
        self.g().add(y, b)
    }

    fn norm(&mut self, x: HirNodeId, name: &str) -> HirNodeId {
        let (g, b) = if self.cfg.norm_affine {
            (
                self.weight(&format!("{name}.weight")),
                self.weight(&format!("{name}.bias")),
            )
        } else {
            (self.constant("@ones", 1.0), self.constant("@zeros", 0.0))
        };
        let eps = self.cfg.layer_norm_eps;
        self.g().ln(x, g, b, eps)
    }

    /// Token and position embeddings of inputs `ids [n]` and `positions [n]`
    /// (rows of the position table) → `[1, n, hidden]`.
    fn embed(&mut self, n: usize) -> HirNodeId {
        let (d, e) = (self.cfg.hidden_size, self.cfg.embed_dim);
        let ids = self.hir.input("ids", f32s(&[n]));
        let positions = self.hir.input("positions", f32s(&[n]));
        // the table is [width, vocab]: the LM head's orientation, so that a tied
        // model holds it once
        let table = self.weight(self.cfg.embedding());
        let rows = self.weight(self.cfg.positions());
        let mut g = self.g();
        let x = g.gather_(table, ids, 1);
        let x = g.transpose_(x, vec![1, 0]);
        let x = g.reshape_(x, vec![1, n as i64, e as i64]);
        let p = g.gather_(rows, positions, 0);
        let p = g.reshape_(p, vec![1, n as i64, d as i64]);
        let x = if self.cfg.projects() {
            let w = self.weight("project_in.weight");
            self.g().mm(x, w)
        } else {
            x
        };
        self.g().add(x, p)
    }

    fn attention(
        &mut self,
        x: HirNodeId,
        n: usize,
        i: usize,
        cache: &mut Option<Cache>,
    ) -> HirNodeId {
        let (cfg, d) = (self.cfg, self.cfg.hidden_size);
        let p = format!("{}.{i}", cfg.layer_prefix());
        let (q, k, v) = match cfg.arch {
            Arch::Gpt2 => {
                let y = self.linear(x, &format!("{p}.attn.c_attn"));
                let mut g = self.g();
                (
                    g.narrow_(y, 2, 0, d),
                    g.narrow_(y, 2, d, d),
                    g.narrow_(y, 2, 2 * d, d),
                )
            }
            Arch::Opt => (
                self.linear(x, &format!("{p}.self_attn.q_proj")),
                self.linear(x, &format!("{p}.self_attn.k_proj")),
                self.linear(x, &format!("{p}.self_attn.v_proj")),
            ),
        };
        // On the queries, not as the op's `score_scale`: the CPU backend's fused
        // attention block (sequences up to 64) ignores that.
        let ratio = cfg.score_ratio(i);
        let q = if ratio == 1.0 {
            q
        } else {
            let r = self.constant(&format!("@score_ratio_{i}"), ratio);
            self.g().mul(q, r)
        };
        let (kind, inputs) = match cache {
            None => (MaskKind::Causal, vec![q, k, v]),
            Some(c) => {
                c.new.extend([k, v]);
                let mut g = self.g();
                let k = g.concat_(vec![c.past[2 * i], k], 1);
                let v = g.concat_(vec![c.past[2 * i + 1], v], 1);
                (c.kind, vec![q, k, v, c.mask])
            }
        };
        let op = attention_kind_op(cfg.num_heads, cfg.head_dim(), None, kind, None, None);
        let y = self.g().add_node(op, inputs, f32s(&[1, n, d]));
        match cfg.arch {
            Arch::Gpt2 => self.linear(y, &format!("{p}.attn.c_proj")),
            Arch::Opt => self.linear(y, &format!("{p}.self_attn.out_proj")),
        }
    }

    fn mlp(&mut self, x: HirNodeId, n: usize, i: usize) -> HirNodeId {
        let p = format!("{}.{i}", self.cfg.layer_prefix());
        let (up, down) = match self.cfg.arch {
            Arch::Gpt2 => (format!("{p}.mlp.c_fc"), format!("{p}.mlp.c_proj")),
            Arch::Opt => (format!("{p}.fc1"), format!("{p}.fc2")),
        };
        let (act, f) = (self.cfg.activation, self.cfg.ffn_dim);
        let y = self.linear(x, &up);
        let y = self.g().activation(act, y, f32s(&[1, n, f]));
        self.linear(y, &down)
    }

    fn layers(&mut self, mut x: HirNodeId, n: usize, cache: &mut Option<Cache>) -> HirNodeId {
        let before = self.cfg.norm_before;
        for i in 0..self.cfg.num_layers {
            let p = format!("{}.{i}", self.cfg.layer_prefix());
            let norms = match self.cfg.arch {
                Arch::Gpt2 => ["ln_1", "ln_2"],
                Arch::Opt => ["self_attn_layer_norm", "final_layer_norm"],
            };
            for (j, norm) in norms.into_iter().enumerate() {
                let norm = format!("{p}.{norm}");
                let h = if before { self.norm(x, &norm) } else { x };
                let h = if j == 0 {
                    self.attention(h, n, i, cache)
                } else {
                    self.mlp(h, n, i)
                };
                x = self.g().add(x, h);
                if !before {
                    x = self.norm(x, &norm);
                }
            }
        }
        x
    }

    fn head(&mut self, mut x: HirNodeId) -> HirNodeId {
        if self.cfg.final_norm {
            x = self.norm(x, self.cfg.final_norm_name());
        }
        if self.cfg.projects() {
            let w = self.weight("project_out.weight");
            x = self.g().mm(x, w);
        }
        let w = self.weight(if self.cfg.tied {
            self.cfg.embedding()
        } else {
            HEAD
        });
        self.g().mm(x, w)
    }

    fn finish(mut self, outputs: Vec<HirNodeId>) -> Result<Built> {
        self.hir.outputs = outputs;
        Ok(Built {
            model: built_from_hir_with_profile(
                self.hir,
                HashMap::new(),
                CompileProfile::encoder(),
            )?,
            weights: self.weights,
            constants: self.constants,
        })
    }
}

/// Inputs `ids [n]`, `positions [n]` → logits `[1, n, vocab]`.
pub(crate) fn full(cfg: &Gpt2Config, n: usize) -> Result<Built> {
    let mut b = Builder::new(cfg, "gpt2_full");
    let x = b.embed(n);
    let x = b.layers(x, n, &mut None);
    let y = b.head(x);
    b.finish(vec![y])
}

/// `width` tokens after `capacity` cached rows.
///
/// Inputs: `ids`, `positions` `[width]`; `mask` ([`mask`]); `last [1]`, the token
/// whose logits are wanted; `past_k_i`, `past_v_i` `[1, capacity, hidden]`.
/// Outputs: logits `[1, vocab]`, then K and V of the new tokens for each layer,
/// `[1, width, hidden]`.
pub(crate) fn step(cfg: &Gpt2Config, width: usize, capacity: usize) -> Result<Built> {
    let d = cfg.hidden_size;
    let mut b = Builder::new(cfg, "gpt2_step");
    let x = b.embed(width);
    let keys = capacity + width;
    let (kind, shape) = if width == 1 {
        (MaskKind::Custom, vec![1, keys])
    } else {
        (MaskKind::Bias, vec![1, 1, width, keys])
    };
    let mut mask = b.hir.input("mask", f32s(&shape));
    if width > 1 {
        let heads = cfg.num_heads;
        let dense = [1, heads, width, keys].map(|n| n as i64).to_vec();
        mask = b.g().expand_(mask, dense);
    }
    let last = b.hir.input("last", f32s(&[1]));
    let past = past_kv_input_names(cfg.num_layers)
        .iter()
        .map(|n| b.hir.input(n, f32s(&[1, capacity, d])))
        .collect();
    let mut cache = Some(Cache {
        mask,
        kind,
        past,
        new: vec![],
    });
    let x = b.layers(x, width, &mut cache);
    let mut g = b.g();
    let x = g.reshape_(x, vec![width as i64, d as i64]);
    let x = g.gather_(x, last, 0);
    let mut outputs = vec![b.head(x)];
    outputs.extend(cache.into_iter().flat_map(|c| c.new));
    b.finish(outputs)
}

/// What hides a key: far below any score, and finite.
const HIDDEN: f32 = -1e30;

/// The mask of a [`step`] with `past` of its `capacity` cached rows filled. Of
/// one token: 1 for a visible key, else 0. Of more: added to the scores.
pub(crate) fn mask(width: usize, capacity: usize, past: usize) -> Vec<f32> {
    let visible = |row: usize, key: usize| key < past || (capacity..=capacity + row).contains(&key);
    let (yes, no) = if width == 1 {
        (1.0, 0.0)
    } else {
        (0.0, HIDDEN)
    };
    (0..width)
        .flat_map(|r| (0..capacity + width).map(move |k| if visible(r, k) { yes } else { no }))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks() {
        assert_eq!(mask(1, 4, 2), [1.0, 1.0, 0.0, 0.0, 1.0]);
        let h = HIDDEN;
        assert_eq!(mask(2, 3, 1), [0.0, h, h, 0.0, h, 0.0, h, h, 0.0, 0.0]);
    }
}
