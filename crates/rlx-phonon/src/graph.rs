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

//! Graph building blocks and compilation, shared by [`crate::flow_lm`] and [`crate::mimi`].
//!
//! ELU is composed from `relu` and `exp`, as in rlx-pocket-tts.

use std::collections::HashMap;

use anyhow::{Result, anyhow, bail};
use half::bf16;
use rlx_ir::infer::GraphExt;
use rlx_ir::op::Activation;
use rlx_ir::{DType, Graph, NodeId, Op, Shape};
use rlx_runtime::{CompiledGraph, Device};

use crate::config::Gelu;
use crate::weights::{Data, Tensor};

const F32: DType = DType::F32;
/// Added to an attention score to hide it.
pub const MASKED: f32 = -1e9;

/// A graph under construction and its parameters.
pub struct Builder {
    pub g: Graph,
    params: HashMap<String, Data>,
    widen: bool,
}

impl Builder {
    pub fn new(name: &str) -> Self {
        Self {
            g: Graph::new(name),
            params: HashMap::new(),
            widen: false,
        }
    }

    /// In wasm32, hold the matmul weights in f32. The values are the same; a bf16 weight would be
    /// widened on every call there.
    pub fn fast_on_wasm(mut self) -> Self {
        self.widen = cfg!(target_arch = "wasm32");
        self
    }

    fn add_param(&mut self, data: Data, shape: Shape) -> NodeId {
        let name = format!("p{}", self.params.len());
        let id = self.g.param(name.clone(), shape);
        self.params.insert(name, data);
        id
    }

    pub fn param(&mut self, data: Vec<f32>, shape: &[usize]) -> NodeId {
        debug_assert_eq!(data.len(), shape.iter().product::<usize>());
        self.add_param(Data::F32(data), Shape::new(shape, F32))
    }

    pub fn input(&mut self, name: &str, shape: &[usize]) -> NodeId {
        self.g.input(name.to_string(), Shape::new(shape, F32))
    }

    pub fn dims(&self, x: NodeId) -> Vec<usize> {
        let shape = self.g.shape(x);
        shape.dims().iter().map(|d| d.unwrap_static()).collect()
    }

    pub fn reshape(&mut self, x: NodeId, shape: &[usize]) -> NodeId {
        self.g
            .reshape_(x, shape.iter().map(|&d| d as i64).collect())
    }

    /// `x @ Wᵀ + b` for a `[out, in]` weight, kept in the precision it is stored in unless
    /// [`Self::fast_on_wasm`] says otherwise.
    pub fn linear(&mut self, x: NodeId, w: &Tensor, bias: Option<Vec<f32>>) -> Result<NodeId> {
        let (rows, cols) = (w.shape[0], w.shape[1]);
        let y = match &w.data {
            Data::Packed(scheme, bytes) if !self.widen => {
                let shape = Shape::new(&[bytes.len()], DType::U8);
                let wp = self.add_param(w.data.clone(), shape);
                let mut out = self.dims(x);
                *out.last_mut().expect("a matrix") = rows;
                self.g
                    .dequant_matmul_packed(x, wp, *scheme, Shape::new(&out, F32))
            }
            data => {
                let data = match data {
                    Data::Bf16(v) if !self.widen => Data::Bf16(transpose(v, rows, cols)),
                    _ => Data::F32(transpose(&w.f32()?, rows, cols)),
                };
                let wp = self.add_param(data, Shape::new(&[cols, rows], F32));
                self.g.mm(x, wp)
            }
        };
        Ok(match bias {
            Some(b) => {
                let bp = self.param(b, &[rows]);
                self.g.add(y, bp)
            }
            None => y,
        })
    }

    /// LayerNorm over the last axis; without `affine` it has no scale and shift.
    pub fn layer_norm(
        &mut self,
        x: NodeId,
        affine: Option<(Vec<f32>, Vec<f32>)>,
        eps: f32,
    ) -> NodeId {
        let d = *self.dims(x).last().expect("rank >= 1");
        let (w, b) = affine.unwrap_or_else(|| (vec![1.0; d], vec![0.0; d]));
        let wp = self.param(w, &[d]);
        let bp = self.param(b, &[d]);
        self.g.ln(x, wp, bp, eps)
    }

    pub fn gelu(&mut self, x: NodeId, kind: Gelu) -> NodeId {
        match kind {
            Gelu::Erf => self.g.gelu(x),
            Gelu::Tanh => self.g.gelu_approx(x),
        }
    }

    pub fn scalar(&mut self, v: f32) -> NodeId {
        self.param(vec![v], &[1])
    }

    pub fn expand(&mut self, x: NodeId, target: &[usize]) -> NodeId {
        let target_shape = target.iter().map(|&d| d as i64).collect();
        self.g.add_node(
            Op::Expand { target_shape },
            vec![x],
            Shape::new(target, F32),
        )
    }

    /// A copy, so that a graph output is not a view of another tensor.
    pub fn own(&mut self, x: NodeId) -> NodeId {
        let one = self.scalar(1.0);
        self.g.mul(x, one)
    }

    /// ELU as `relu(x) + exp(min(x, 0)) - 1`.
    pub fn elu(&mut self, x: NodeId) -> NodeId {
        let shape = self.g.shape(x).clone();
        let neg = Op::Activation(Activation::Neg);
        let pos = self.g.relu(x);
        let flipped = self.g.add_node(neg.clone(), vec![x], shape.clone());
        let below = self.g.relu(flipped);
        let below = self.g.add_node(neg, vec![below], shape);
        let e = self.g.exp(below);
        let sum = self.g.add(pos, e);
        let one = self.scalar(1.0);
        self.g.sub(sum, one)
    }

    /// Rotary embedding over interleaved pairs of `[1, T, H, D]`; `cos` and `sin` are
    /// `[1, T, 1, D/2]`.
    pub fn rope(&mut self, x: NodeId, cos: NodeId, sin: NodeId) -> NodeId {
        let d = self.dims(x);
        let half = [d[0], d[1], d[2], d[3] / 2];
        let pairs = self.reshape(x, &[d[0], d[1], d[2], d[3] / 2, 2]);
        let re = self.g.narrow_(pairs, 4, 0, 1);
        let im = self.g.narrow_(pairs, 4, 1, 1);
        let re = self.reshape(re, &half);
        let im = self.reshape(im, &half);
        let (a, b) = (self.g.mul(re, cos), self.g.mul(im, sin));
        let out_re = self.g.sub(a, b);
        let (a, b) = (self.g.mul(re, sin), self.g.mul(im, cos));
        let out_im = self.g.add(a, b);
        let one = [d[0], d[1], d[2], d[3] / 2, 1];
        let out_re = self.reshape(out_re, &one);
        let out_im = self.reshape(out_im, &one);
        let out = self.g.concat_(vec![out_re, out_im], 4);
        self.reshape(out, &d)
    }

    /// Attention of `q` `[1, T, H, D]` over `k`, `v` `[1, S, H, D]` with a bias
    /// `[1, H, T, S]` added to the scores. The output is `[1, T, H·D]`.
    pub fn attention(&mut self, q: NodeId, k: NodeId, v: NodeId, bias: NodeId) -> NodeId {
        let (d, s) = (self.dims(q), self.dims(k)[1]);
        let (t, heads, head_dim) = (d[1], d[2], d[3]);
        // Rank 3: of rank 4 the op cannot tell `[1, T, H, D]` from `[1, H, T, D]` when T is H.
        let q = self.reshape(q, &[1, t, heads * head_dim]);
        let k = self.reshape(k, &[1, s, heads * head_dim]);
        let v = self.reshape(v, &[1, s, heads * head_dim]);
        let out = Shape::new(&[1, t, heads * head_dim], F32);
        self.g.attention_bias(q, k, v, bias, heads, head_dim, out)
    }

    /// Compile for `device` and upload the parameters.
    pub fn compile(mut self, device: Device) -> Result<CompiledGraph> {
        if !rlx_runtime::is_available(device) {
            bail!("device {device:?} is not available in this build");
        }
        // On wasm32, where memory is short, a matmul weight stored in bf16 stays so. Elsewhere
        // the f32 path is the faster one.
        if cfg!(target_arch = "wasm32") && device == Device::Cpu {
            rlx_ir::retarget::matmul_weights_as(&mut self.g, DType::BF16);
            for node in self.g.nodes_mut() {
                if let Op::Param { name } = &node.op
                    && node.shape.dtype() == DType::BF16
                    && !matches!(self.params.get(name), Some(Data::Bf16(_)))
                {
                    node.shape = Shape::from_dims(node.shape.dims(), F32);
                }
            }
        }
        let half: Vec<String> = self
            .g
            .nodes()
            .iter()
            .filter(|n| n.shape.dtype() == DType::BF16)
            .filter_map(|n| match &n.op {
                Op::Param { name } => Some(name.clone()),
                _ => None,
            })
            .collect();
        let mut compiled =
            rlx_core::flow_util::compile_graph_default_with_params(device, self.g, HashMap::new())
                .map_err(|e| anyhow!("compile: {e}"))?;
        for (name, data) in self.params {
            match data {
                Data::Packed(_, bytes) => compiled.set_param_typed(&name, &bytes, DType::U8),
                Data::Bf16(v) if half.contains(&name) => {
                    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                    compiled.set_param_typed(&name, &bytes, DType::BF16);
                }
                Data::Bf16(v) => {
                    let v: Vec<f32> = v.iter().map(|x| bf16::to_f32(*x)).collect();
                    compiled.set_param(&name, &v);
                }
                Data::F32(v) => compiled.set_param(&name, &v),
            }
        }
        compiled.finalize_params();
        Ok(compiled)
    }
}

/// `[rows, cols]` to `[cols, rows]`, in tiles that stay in cache.
fn transpose<T: Copy + Default>(data: &[T], rows: usize, cols: usize) -> Vec<T> {
    const TILE: usize = 32;
    let mut out = vec![T::default(); rows * cols];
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
