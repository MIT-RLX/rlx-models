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

//! A thin graph builder over a [`Store`]: parameters are read from the
//! checkpoint as nodes are added, and freed once the graph is compiled.

use anyhow::{Result, ensure};
use rlx_ir::hir::{HirModule, HirMut};
use rlx_ir::op::{MaskKind, Op};
use rlx_ir::{DType, HirGraphExt, HirNodeId, Shape};
use rlx_runtime::{CompiledGraph, Device};
use std::collections::HashMap;

use crate::weights::{Store, transpose};

pub type Node = HirNodeId;

/// Bound on the scores of one attention op, in bytes. rlx's CPU backend holds
/// those of all heads and queries at once: 51 GB for 832x480x81 and 12 heads.
pub const SCORE_BYTES: usize = 1 << 30;

pub struct Builder<'a> {
    pub store: &'a Store,
    /// [`SCORE_BYTES`].
    pub score_bytes: usize,
    pub(crate) hir: HirModule,
    params: HashMap<String, Vec<f32>>,
    typed: Vec<(String, Vec<u8>, DType)>,
}

impl<'a> Builder<'a> {
    pub fn new(name: &str, store: &'a Store) -> Self {
        Self {
            store,
            score_bytes: SCORE_BYTES,
            hir: HirModule::new(name),
            params: HashMap::new(),
            typed: Vec::new(),
        }
    }

    pub fn g(&mut self) -> HirMut<'_> {
        HirMut::new(&mut self.hir)
    }

    pub fn dims(&self, x: Node) -> Vec<usize> {
        self.hir
            .node(x)
            .shape
            .dims()
            .iter()
            .map(|d| d.unwrap_static())
            .collect()
    }

    pub fn input(&mut self, name: &str, dims: &[usize]) -> Node {
        self.hir.input(name, Shape::new(dims, DType::F32))
    }

    /// A constant.
    pub fn value(&mut self, name: &str, data: Vec<f32>, dims: &[usize]) -> Node {
        debug_assert_eq!(data.len(), dims.iter().product::<usize>());
        self.params.insert(name.to_string(), data);
        self.hir.param(name, Shape::new(dims, DType::F32))
    }

    /// Checkpoint tensor `key` as f32, seen as `dims`.
    pub fn weight(&mut self, key: &str, dims: &[usize]) -> Result<Node> {
        let v = self.store.load(key)?;
        ensure!(
            v.len() == dims.iter().product::<usize>(),
            "`{key}` has {} values, the graph wants {dims:?}",
            v.len()
        );
        Ok(self.value(key, v, dims))
    }

    /// `x @ Wᵀ` for the `[out, in]` matrix `{prefix}.weight`, kept in the width it is
    /// stored in.
    pub fn matmul(&mut self, x: Node, prefix: &str) -> Result<Node> {
        let key = format!("{prefix}.weight");
        let mut dims = self.dims(x);
        if let Some(p) = self.store.packed(&key)? {
            debug_assert_eq!(dims.last(), Some(&p.in_dim));
            let id = self
                .hir
                .param(&key, Shape::new(&[p.bytes.len()], DType::U8));
            self.typed.push((key, p.bytes, DType::U8));
            *dims.last_mut().expect("a matrix product has rank > 0") = p.out_dim;
            let shape = Shape::new(&dims, DType::F32);
            return Ok(self.hir.dequant_matmul(x, id, None, None, p.scheme, shape));
        }
        let (out, inp) = match self.store.entry(&key)?.shape[..] {
            [o, i] => (o, i),
            // A 1 x 1 convolution.
            [o, i, 1, 1] => (o, i),
            ref s => anyhow::bail!("`{key}` has shape {s:?}, expected a matrix"),
        };
        let w = match self.store.half_transposed(&key)? {
            Some((bytes, dtype)) => {
                let id = self.hir.param(&key, Shape::new(&[inp, out], dtype));
                self.typed.push((key, bytes, dtype));
                id
            }
            None => {
                let v = self.store.load(&key)?;
                let mut t = vec![0.0; v.len()];
                transpose(&v, &mut t, out, inp);
                self.value(&key, t, &[inp, out])
            }
        };
        Ok(self.g().mm(x, w))
    }

    /// `x @ Wᵀ + b`.
    pub fn linear(&mut self, x: Node, prefix: &str) -> Result<Node> {
        let y = self.matmul(x, prefix)?;
        let width = *self.dims(y).last().expect("rank > 0");
        let b = self.weight(&format!("{prefix}.bias"), &[width])?;
        Ok(self.g().add(y, b))
    }

    /// Attention of the queries `q` `[batch, len, heads * head_dim]` to all of `k`
    /// and `v`, in runs of queries whose scores fit `score_bytes`.
    pub fn attention(&mut self, q: Node, k: Node, v: Node, heads: usize, head_dim: usize) -> Node {
        let (dims, keys) = (self.dims(q), self.dims(k)[1]);
        let (batch, len) = (dims[0], dims[1]);
        let rows = (self.score_bytes / (4 * batch * heads * keys)).clamp(1, len);
        let mut g = self.g();
        let mut runs = Vec::new();
        for at in (0..len).step_by(rows) {
            let q = if rows == len {
                q
            } else {
                g.narrow_(q, 1, at, rows.min(len - at))
            };
            let shape = g.shape(q).clone();
            runs.push(g.attention_kind(q, k, v, heads, head_dim, MaskKind::None, shape));
        }
        if runs.len() == 1 {
            return runs[0];
        }
        g.concat_(runs, 1)
    }

    /// 3-D convolution of `[1, C, T, H, W]` by `weight`, plus `bias`.
    pub fn conv3d(
        &mut self,
        x: Node,
        weight: Node,
        bias: Node,
        stride: [usize; 3],
        padding: [usize; 3],
    ) -> Result<Node> {
        let w = self.dims(weight);
        let kernel = [w[2], w[3], w[4]];
        let (xs, ws) = (
            self.hir.node(x).shape.clone(),
            self.hir.node(weight).shape.clone(),
        );
        let shape =
            rlx_ir::shape::conv3d_output_shape(&xs, &ws, kernel, stride, padding, [1; 3], 1)
                .map_err(|e| anyhow::anyhow!("conv3d: {e}"))?;
        let op = Op::Conv3d {
            stride,
            padding,
            dilation: [1; 3],
            groups: 1,
        };
        let mut g = self.g();
        let y = g.add_node(op, vec![x, weight], shape);
        Ok(g.add(y, bias))
    }

    pub fn reshape(&mut self, x: Node, dims: &[usize]) -> Node {
        self.g()
            .reshape_(x, dims.iter().map(|&d| d as i64).collect())
    }

    pub fn compile(mut self, outputs: Vec<Node>, device: Device) -> Result<CompiledGraph> {
        self.hir.set_outputs(outputs);
        let mut built = rlx_core::flow_util::built_from_hir(self.hir, self.params)?;
        built.typed_params = self.typed;
        rlx_core::flow_util::compile_built(built, device)
    }
}

/// Run `graph`, turning a bad input into an error.
pub fn run(graph: &mut CompiledGraph, inputs: &[(&str, &[f32])]) -> Result<Vec<Vec<f32>>> {
    graph
        .try_run(inputs)
        .map_err(|e| anyhow::anyhow!("graph run: {e}"))
}
