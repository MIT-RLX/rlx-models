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

//! Building a graph whose weights are named after the checkpoint's tensors, so that graphs of the
//! same model can share them.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Result, anyhow, ensure};
use rlx_ir::infer::GraphExt;
use rlx_ir::op::{Activation, MaskKind};
use rlx_ir::{DType, Graph, NodeId, Op, Shape};
use rlx_runtime::{CompiledGraph, Device};

use crate::config::Stack;
use crate::weights::{Form, Matrix, Weights};

const F32: DType = DType::F32;
/// Added to an attention score to hide it.
pub const MASKED: f32 = -1e9;

enum Param {
    Values(Vec<f32>),
    Matrix(Matrix, Form),
}

/// A name under which the graphs of one checkpoint share weights. Shared weights are matched by
/// name and size alone, so no two checkpoints may have the same.
pub fn new_scope() -> String {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    format!("rlx-caramel-{}", NEXT.fetch_add(1, Ordering::Relaxed))
}

/// The keys and values a graph is given, one pair of inputs for each layer.
pub struct Past {
    /// `[batch * kv heads, 1, queries, rows + new rows]`, added to the scores.
    pub mask: NodeId,
    pub rows: usize,
    /// The first layer's number in the names of the inputs.
    pub first: usize,
}

pub struct Builder<'a, 'b> {
    pub g: Graph,
    w: &'a Weights<'b>,
    params: BTreeMap<String, Param>,
    nodes: HashMap<String, NodeId>,
}

impl<'a, 'b> Builder<'a, 'b> {
    pub fn new(name: &str, w: &'a Weights<'b>) -> Self {
        Self {
            g: Graph::new(name),
            w,
            params: BTreeMap::new(),
            nodes: HashMap::new(),
        }
    }

    pub fn input(&mut self, name: &str, shape: &[usize]) -> NodeId {
        self.g.input(name.to_string(), Shape::new(shape, F32))
    }

    fn param(&mut self, name: &str, shape: Shape, data: Param) -> NodeId {
        if let Some(id) = self.nodes.get(name) {
            return *id;
        }
        let id = self.g.param(name.to_string(), shape);
        self.nodes.insert(name.to_string(), id);
        self.params.insert(name.to_string(), data);
        id
    }

    /// Values of the graph's own, under a name no tensor has.
    pub fn values(&mut self, name: &str, data: Vec<f32>, shape: &[usize]) -> NodeId {
        debug_assert_eq!(data.len(), shape.iter().product::<usize>());
        self.param(name, Shape::new(shape, F32), Param::Values(data))
    }

    /// The small tensor `name`, stored as `stored`, in the shape `shape`.
    pub fn tensor(&mut self, name: &str, stored: &[usize], shape: &[usize]) -> Result<NodeId> {
        let data = self.w.f32(name, stored)?;
        Ok(self.values(name, data, shape))
    }

    pub fn number(&mut self, v: f32) -> NodeId {
        self.values(&format!("={v:e}"), vec![v], &[1])
    }

    pub fn dims(&self, x: NodeId) -> Vec<usize> {
        let shape = self.g.shape(x);
        shape.dims().iter().map(|d| d.unwrap_static()).collect()
    }

    pub fn reshape(&mut self, x: NodeId, shape: &[usize]) -> NodeId {
        self.g
            .reshape_(x, shape.iter().map(|&d| d as i64).collect())
    }

    /// `x` times the parts one under the other, as columns side by side.
    pub fn matmul(&mut self, x: NodeId, m: Matrix) -> Result<NodeId> {
        let form = self.w.form(&m)?;
        let (rows, cols) = (m.rows(), m.cols);
        let name = m.parts[0].0.clone();
        Ok(match form {
            Form::Packed(scheme, bytes) => {
                let shape = Shape::new(&[bytes], DType::U8);
                let w = self.param(&name, shape, Param::Matrix(m, form));
                let mut out = self.dims(x);
                *out.last_mut().expect("a matrix") = rows;
                self.g
                    .dequant_matmul_packed(x, w, scheme, Shape::new(&out, F32))
            }
            Form::Float => {
                let shape = Shape::new(&[cols, rows], F32);
                let w = self.param(&name, shape, Param::Matrix(m, form));
                self.g.mm(x, w)
            }
        })
    }

    /// A layer with a bias, which is not quantized.
    pub fn linear(&mut self, x: NodeId, name: &str, rows: usize) -> Result<NodeId> {
        let cols = *self.dims(x).last().expect("a matrix");
        let y = self.matmul(x, matrix(&[(name, rows)], cols, false))?;
        let b = self.tensor(&format!("{name}.bias"), &[rows], &[rows])?;
        Ok(self.g.add(y, b))
    }

    pub fn activation(&mut self, x: NodeId, kind: Activation) -> NodeId {
        let shape = self.g.shape(x).clone();
        self.g.add_node(Op::Activation(kind), vec![x], shape)
    }

    /// A copy, so that a graph output is not a view of another tensor.
    pub fn own(&mut self, x: NodeId) -> NodeId {
        let one = self.number(1.0);
        self.g.mul(x, one)
    }

    fn rms_norm(&mut self, x: NodeId, name: &str, eps: f32) -> Result<NodeId> {
        let d = *self.dims(x).last().expect("a matrix");
        let scale = self.tensor(&format!("{name}.weight"), &[d], &[d])?;
        let zero = self.values(&format!("=zeros{d}"), vec![0.0; d], &[d]);
        Ok(self.g.rms_norm(x, scale, zero, eps))
    }

    /// Rotary embedding of `[B, T, H, D]`; `cos` and `sin` are `[1, T, 1, D/2]`.
    fn rope(&mut self, x: NodeId, (cos, sin): (NodeId, NodeId)) -> NodeId {
        let half = self.dims(x)[3] / 2;
        let a = self.g.narrow_(x, 3, 0, half);
        let b = self.g.narrow_(x, 3, half, half);
        let (ac, bs) = (self.g.mul(a, cos), self.g.mul(b, sin));
        let (bc, r#as) = (self.g.mul(b, cos), self.g.mul(a, sin));
        let left = self.g.sub(ac, bs);
        let right = self.g.add(bc, r#as);
        self.g.concat_(vec![left, right], 3)
    }

    /// A transformer over `[B, T, C]` with its final norm. With a `past` each layer's new keys
    /// and values, `[B * kv heads, T, D]`, are added to `fresh`.
    pub fn transformer(
        &mut self,
        mut x: NodeId,
        name: &str,
        cfg: &Stack,
        rope: Option<(NodeId, NodeId)>,
        past: Option<&Past>,
        fresh: &mut Vec<NodeId>,
    ) -> Result<NodeId> {
        let (b, t) = (self.dims(x)[0], self.dims(x)[1]);
        let (h, kv, d, c) = (cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.hidden);
        // Each key head serves `group` query heads. With the key heads in the batch, those are
        // just more queries for one head.
        let group = h / kv;
        for l in 0..cfg.layers {
            let layer = format!("{name}.layers.{l}");
            let n = self.rms_norm(x, &format!("{layer}.input_layernorm"), cfg.eps)?;
            let at = |p: &str| format!("{layer}.self_attn.{p}_proj");
            let (q, k, v) = (at("q"), at("k"), at("v"));
            let parts = [(&*q, h * d), (&*k, kv * d), (&*v, kv * d)];
            let qkv = self.matmul(n, matrix(&parts, c, true))?;
            let mut qk = self.g.narrow_(qkv, 2, 0, (h + kv) * d);
            qk = self.reshape(qk, &[b, t, h + kv, d]);
            if let Some(rope) = rope {
                qk = self.rope(qk, rope);
            }
            let q = self.g.narrow_(qk, 2, 0, h);
            let q = self.reshape(q, &[b, t, kv, group, d]);
            let q = self.g.transpose_(q, vec![0, 2, 1, 3, 4]);
            let q = self.reshape(q, &[b * kv, t * group, d]);
            let k = self.g.narrow_(qk, 2, h, kv);
            let v = self.g.narrow_(qkv, 2, (h + kv) * d, kv * d);
            let v = self.reshape(v, &[b, t, kv, d]);
            let [mut k, mut v] = [k, v].map(|x| {
                let x = self.g.transpose_(x, vec![0, 2, 1, 3]);
                self.reshape(x, &[b * kv, t, d])
            });
            if let Some(past) = past {
                for (x, what) in [(&mut k, "k"), (&mut v, "v")] {
                    let new = self.own(*x);
                    fresh.push(new);
                    let name = format!("{what}{}", past.first + l);
                    let old = self.input(&name, &[b * kv, past.rows, d]);
                    *x = self.g.concat_(vec![old, new], 1);
                }
            }
            let y = self.attention(q, k, v, past.map(|p| p.mask));
            let y = self.reshape(y, &[b, kv, t, group, d]);
            let y = self.g.transpose_(y, vec![0, 2, 1, 3, 4]);
            let y = self.reshape(y, &[b, t, h * d]);
            let y = self.matmul(y, matrix(&[(&at("o"), c)], h * d, true))?;
            x = self.g.add(x, y);

            let n = self.rms_norm(x, &format!("{layer}.post_attention_layernorm"), cfg.eps)?;
            let at = |p: &str| format!("{layer}.mlp.{p}_proj");
            let (gate, up) = (at("gate"), at("up"));
            let wide = cfg.intermediate;
            let y = self.matmul(n, matrix(&[(&gate, wide), (&up, wide)], c, true))?;
            let gate = self.g.narrow_(y, 2, 0, wide);
            let up = self.g.narrow_(y, 2, wide, wide);
            let gate = self.g.silu(gate);
            let y = self.g.mul(gate, up);
            let y = self.matmul(y, matrix(&[(&at("down"), c)], wide, true))?;
            x = self.g.add(x, y);
        }
        self.rms_norm(x, &format!("{name}.norm"), cfg.eps)
    }

    /// One head over `[B, T, D]`.
    fn attention(&mut self, q: NodeId, k: NodeId, v: NodeId, bias: Option<NodeId>) -> NodeId {
        let shape = self.g.shape(q).clone();
        let op = Op::Attention {
            num_heads: 1,
            head_dim: self.dims(q)[2],
            v_head_dim: None,
            mask_kind: bias.map_or(MaskKind::None, |_| MaskKind::Bias),
            score_scale: None,
            attn_logit_softcap: None,
        };
        let mut inputs = vec![q, k, v];
        inputs.extend(bias);
        self.g.add_node(op, inputs, shape)
    }

    /// Compile for `device`. Weights another graph of `scope` holds are shared where the
    /// platform can.
    pub fn compile(
        mut self,
        outputs: Vec<NodeId>,
        device: Device,
        scope: &str,
    ) -> Result<CompiledGraph> {
        ensure!(
            rlx_runtime::is_available(device),
            "device {device:?} is not available in this build"
        );
        self.g.set_outputs(outputs);
        let mut out = rlx_runtime::with_param_sharing_scope(scope, || {
            rlx_core::flow_util::compile_graph_default_with_params(device, self.g, HashMap::new())
        })
        .map_err(|e| anyhow!("compile: {e}"))?;
        for (name, data) in self.params {
            if out.param_already_set(&name) {
                continue;
            }
            match data {
                Param::Values(v) => out.set_param(&name, &v),
                Param::Matrix(m, Form::Float) => out.set_param(&name, &self.w.transposed(&m)?),
                Param::Matrix(m, Form::Packed(..)) => {
                    out.set_param_typed(&name, &self.w.packed(&m)?, DType::U8);
                }
            }
        }
        out.finalize_params();
        Ok(out)
    }
}

/// The layers `parts`, names without `.weight` and rows, as one matrix.
pub fn matrix(parts: &[(&str, usize)], cols: usize, pack: bool) -> Matrix {
    Matrix {
        parts: parts
            .iter()
            .map(|(n, r)| (format!("{n}.weight"), *r))
            .collect(),
        cols,
        pack,
    }
}

/// Run a graph and check what it returns.
pub fn run(
    graph: &mut CompiledGraph,
    inputs: &[(&str, &[f32])],
    outputs: usize,
) -> Result<Vec<Vec<f32>>> {
    let out = graph.run(inputs);
    ensure!(out.len() == outputs, "a graph gave {} outputs", out.len());
    ensure!(
        out[0].iter().all(|v| v.is_finite()),
        "the network gave a value that is not finite"
    );
    Ok(out)
}
