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

//! Graph building shared by the language model and the encoder.

use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail, ensure};
use rlx_core::flow_bridge::{compile_options_for_packed_gguf_prefill, packed_gguf_compile_guard};
use rlx_ir::infer::GraphExt;
use rlx_ir::op::MaskKind;
use rlx_ir::{DType, Graph, NodeId, Op, Shape};
use rlx_runtime::{CompiledGraph, Device, Session, with_param_sharing_scope};
use rlx_z_image::Checkpoint;

const F32: DType = DType::F32;

/// Names no two parameters or models share.
static NEXT: AtomicU64 = AtomicU64::new(0);

/// A label under which the graphs of one model keep a single copy of its matrices.
pub fn scope() -> String {
    format!("muse-glimmer-{}", NEXT.fetch_add(1, Ordering::Relaxed))
}

enum Param {
    Values(String, Vec<f32>),
    /// A `[rows, cols]` matrix still on disk.
    Matrix {
        name: String,
        rows: usize,
        cols: usize,
        packed: bool,
    },
}

/// A graph under construction and its parameters. Matrices are read when the graph has been
/// compiled, one at a time, and only if no other graph of the same scope holds them.
pub struct Builder<'a> {
    pub g: Graph,
    ck: &'a Checkpoint,
    params: Vec<Param>,
}

impl<'a> Builder<'a> {
    pub fn new(name: &str, ck: &'a Checkpoint) -> Self {
        Self {
            g: Graph::new(name),
            ck,
            params: Vec::new(),
        }
    }

    pub fn values(&mut self, data: Vec<f32>, shape: &[usize]) -> NodeId {
        debug_assert_eq!(data.len(), shape.iter().product::<usize>());
        // Shared parameters are told apart by name alone, so this one is used once.
        let name = format!("v{}", NEXT.fetch_add(1, Ordering::Relaxed));
        let id = self.g.param(name.clone(), Shape::new(shape, F32));
        self.params.push(Param::Values(name, data));
        id
    }

    pub fn scalar(&mut self, v: f32) -> NodeId {
        self.values(vec![v], &[1])
    }

    pub fn tensor(&mut self, name: &str, shape: &[usize]) -> Result<NodeId> {
        let data = self.ck.floats(name, shape)?;
        Ok(self.values(data, shape))
    }

    pub fn input(&mut self, name: &str, shape: &[usize]) -> NodeId {
        self.g.input(name.to_string(), Shape::new(shape, F32))
    }

    pub fn dims(&self, x: NodeId) -> Vec<usize> {
        let shape = self.g.shape(x);
        shape.dims().iter().map(|d| d.unwrap_static()).collect()
    }

    pub fn reshape(&mut self, x: NodeId, shape: &[usize]) -> NodeId {
        let shape = shape.iter().map(|&d| d as i64).collect();
        self.g.reshape_(x, shape)
    }

    pub fn expand(&mut self, x: NodeId, target: &[usize]) -> NodeId {
        let target_shape = target.iter().map(|&d| d as i64).collect();
        let op = Op::Expand { target_shape };
        self.g.add_node(op, vec![x], Shape::new(target, F32))
    }

    /// A copy, so that a graph output is not a view of another tensor.
    pub fn own(&mut self, x: NodeId) -> NodeId {
        let one = self.scalar(1.0);
        self.g.mul(x, one)
    }

    /// The linear layer `{layer}.weight` with `rows` outputs, and `{layer}.bias` if it has one.
    pub fn linear(&mut self, x: NodeId, layer: &str, rows: usize, bias: bool) -> Result<NodeId> {
        let name = format!("{layer}.weight");
        let mut out = self.dims(x);
        let cols = out.pop().context("a scalar input")?;
        out.push(rows);
        let layout = self.ck.layout(&name, rows, cols)?;
        ensure!(
            layout.scale.is_none() && layout.rotate.is_none(),
            "{name}: this quantized format is not supported"
        );
        let (shape, packed) = match layout.packed {
            Some((_, bytes)) => (Shape::new(&[bytes], DType::U8), true),
            None => (Shape::new(&[cols, rows], F32), false),
        };
        let w = self.g.param(name.clone(), shape);
        self.params.push(Param::Matrix {
            name,
            rows,
            cols,
            packed,
        });
        let y = match layout.packed {
            Some((scheme, _)) => {
                let out = Shape::new(&out, F32);
                self.g.dequant_matmul_packed(x, w, scheme, out)
            }
            None => self.g.mm(x, w),
        };
        if !bias {
            return Ok(y);
        }
        let b = self.tensor(&format!("{layer}.bias"), &[rows])?;
        Ok(self.g.add(y, b))
    }

    /// RMSNorm over the last axis with the factors `scale`, one for each value or one for all.
    pub fn rms_norm(&mut self, x: NodeId, mut scale: Vec<f32>, eps: f32) -> NodeId {
        let d = *self.dims(x).last().unwrap_or(&1);
        if scale.len() == 1 {
            scale = vec![scale[0]; d];
        }
        let scale = self.values(scale, &[d]);
        let zero = self.values(vec![0.0; d], &[d]);
        self.g.rms_norm(x, scale, zero, eps)
    }

    /// LayerNorm over the last axis with `{layer}.weight` and `{layer}.bias`.
    pub fn layer_norm(&mut self, x: NodeId, layer: &str, eps: f32) -> Result<NodeId> {
        let d = *self.dims(x).last().unwrap_or(&1);
        let weight = self.tensor(&format!("{layer}.weight"), &[d])?;
        let bias = self.tensor(&format!("{layer}.bias"), &[d])?;
        Ok(self.g.ln(x, weight, bias, eps))
    }

    /// Attention of `[batch, T, heads · dim]` queries over `[batch, S, heads · dim]` keys and
    /// values, with `bias` (`[batch, heads, T, S]`) added to the scores.
    pub fn attention(
        &mut self,
        [q, k, v]: [NodeId; 3],
        heads: usize,
        dim: usize,
        bias: Option<NodeId>,
    ) -> NodeId {
        let out = Shape::new(&self.dims(q), F32);
        match bias {
            None => self
                .g
                .attention_kind(q, k, v, heads, dim, MaskKind::None, out),
            Some(m) => {
                let mask_kind = MaskKind::Bias;
                let op = Op::Attention {
                    num_heads: heads,
                    head_dim: dim,
                    v_head_dim: None,
                    mask_kind,
                    score_scale: None,
                    attn_logit_softcap: None,
                };
                self.g.add_node(op, vec![q, k, v, m], out)
            }
        }
    }

    /// Compile for `device` and load the parameters.
    pub fn compile(
        mut self,
        device: Device,
        scope: &str,
        outputs: Vec<NodeId>,
    ) -> Result<CompiledGraph> {
        if !rlx_runtime::is_available(device) {
            bail!("device {device:?} is not available in this build");
        }
        self.g.set_outputs(outputs);
        let options = compile_options_for_packed_gguf_prefill(device);
        let graph = self.g;
        let mut compiled = with_param_sharing_scope(scope, || {
            packed_gguf_compile_guard(device, || {
                Session::new(device).compile_with(graph, &options)
            })
        });
        for param in self.params {
            match param {
                Param::Values(id, v) => compiled.set_param(&id, &v),
                Param::Matrix { name, .. } if compiled.param_already_set(&name) => {}
                Param::Matrix {
                    name,
                    rows,
                    cols,
                    packed: true,
                } => {
                    let bytes = self.ck.packed(&name, rows, cols)?;
                    compiled.set_param_typed(&name, &bytes, DType::U8);
                }
                Param::Matrix {
                    name, rows, cols, ..
                } => {
                    let w = self.ck.dense(&name, rows, cols)?;
                    compiled.set_param(&name, &transpose(&w, rows, cols));
                }
            }
        }
        compiled.finalize_params();
        Ok(compiled)
    }
}

/// `[rows, cols]` to `[cols, rows]`, in tiles that stay in cache.
pub fn transpose(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    const TILE: usize = 32;
    let mut out = vec![0f32; rows * cols];
    for r0 in (0..rows).step_by(TILE) {
        for c0 in (0..cols).step_by(TILE) {
            for r in r0..(r0 + TILE).min(rows) {
                for c in c0..(c0 + TILE).min(cols) {
                    out[c * rows + r] = data[r * cols + c];
                }
            }
        }
    }
    out
}
