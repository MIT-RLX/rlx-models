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

//! Small layer over the HIR builder: layers that read their weights from the checkpoint.

use std::collections::HashMap;

use anyhow::Result;
use rlx_core::flow_util::{built_from_hir_with_profile, compile_built};
use rlx_flow::CompileProfile;
use rlx_ir::hir::{FusionPolicy, HirGraphExt, HirModule, HirMut, HirNodeId};
use rlx_ir::op::{MaskKind, Op, PadMode};
use rlx_ir::ops::attention::attention_kind_op;
use rlx_ir::{DType, Shape};
use rlx_runtime::{CompiledGraph, Device};

use crate::config::{CONV_K, CONV_STRIDE};
use crate::weights::Checkpoint;

/// `nn.LayerNorm` default.
const LN_EPS: f32 = 1e-5;
/// Score bias of a key a query must not see.
pub(crate) const MASKED: f32 = -1e9;

pub(crate) struct Net {
    hir: HirModule,
    params: HashMap<String, Vec<f32>>,
}

impl Net {
    pub fn new(name: &str) -> Self {
        Self {
            hir: HirModule::new(name).with_fusion_policy(FusionPolicy::Direct),
            params: HashMap::new(),
        }
    }

    pub fn g(&mut self) -> HirMut<'_> {
        HirMut::new(&mut self.hir)
    }

    pub fn input(&mut self, name: &str, dims: &[usize]) -> HirNodeId {
        self.hir.input(name, Shape::new(dims, DType::F32))
    }

    pub fn param(&mut self, name: &str, data: Vec<f32>, dims: &[usize]) -> HirNodeId {
        let id = self.hir.param(name, Shape::new(dims, DType::F32));
        self.params.insert(name.to_string(), data);
        id
    }

    pub fn compile(mut self, outputs: Vec<HirNodeId>, device: Device) -> Result<CompiledGraph> {
        self.hir.outputs = outputs;
        let built = built_from_hir_with_profile(self.hir, self.params, CompileProfile::encoder())?;
        compile_built(built, device)
    }

    /// `nn.Linear` of `rows` rows (`[1, rows, in]` or `[rows, in]`): computed as
    /// `(W · xᵀ)ᵀ`. The weights are then read in storage order, once, with nothing to
    /// pack, which for a few rows against a large matrix is the cheaper way round. The
    /// rows are filled up to whole vector tiles for the same reason.
    pub fn linear(
        &mut self,
        ck: &Checkpoint,
        x: HirNodeId,
        rows: usize,
        name: &str,
        bias: bool,
    ) -> Result<HirNodeId> {
        const TILE: usize = 8;
        let weight = format!("{name}.weight");
        let (w, dims) = ck.tensor(&weight)?;
        let w = self.param(&weight, w, &dims);
        let (out, fill) = (dims[0], rows.next_multiple_of(TILE) - rows);
        let mut g = self.g();
        let batched = g.inner().node(x).shape.rank() == 3;
        let mut x = g.reshape_(x, vec![rows as i64, dims[1] as i64]);
        if fill > 0 {
            x = g.pad_(x, vec![[0, fill], [0, 0]], PadMode::Constant(0.0));
        }
        let x = g.transpose_(x, vec![1, 0]);
        let y = g.mm(w, x);
        let mut y = g.transpose_(y, vec![1, 0]);
        if fill > 0 {
            y = g.narrow_(y, 0, 0, rows);
        }
        if batched {
            y = g.reshape_(y, vec![1, rows as i64, out as i64]);
        }
        if !bias {
            return Ok(y);
        }
        let name = format!("{name}.bias");
        let (b, dims) = ck.tensor(&name)?;
        let b = self.param(&name, b, &dims);
        Ok(self.g().add(y, b))
    }

    /// LayerNorm without a bias. `offset` is added to the stored scale (the encoder's
    /// norms store `gamma - 1`).
    pub fn norm(
        &mut self,
        ck: &Checkpoint,
        x: HirNodeId,
        name: &str,
        offset: f32,
    ) -> Result<HirNodeId> {
        let (mut g, dims) = ck.tensor(name)?;
        g.iter_mut().for_each(|v| *v += offset);
        let beta = vec![0.0; g.len()];
        let gamma = self.param(name, g, &dims);
        let beta = self.param(&format!("{name}.beta"), beta, &dims);
        Ok(self.g().ln(x, gamma, beta, LN_EPS))
    }

    /// Conv1d, kernel 5, stride 2, no padding, over `[1, C, T]`.
    pub fn conv(
        &mut self,
        ck: &Checkpoint,
        x: HirNodeId,
        name: &str,
        t: usize,
    ) -> Result<HirNodeId> {
        let weight = format!("{name}.weight");
        let (w, dims) = ck.tensor(&weight)?;
        let (c_out, c_in) = (dims[0], dims[1]);
        let t_out = (t - CONV_K) / CONV_STRIDE + 1;
        let w = self.param(&weight, w, &[c_out, c_in, 1, CONV_K]);
        let bias = format!("{name}.bias");
        let (b, _) = ck.tensor(&bias)?;
        let b = self.param(&bias, b, &[1, c_out, 1]);
        let mut g = self.g();
        let x = g.reshape_(x, vec![1, c_in as i64, 1, t as i64]);
        let y = g.add_node(
            Op::Conv {
                kernel_size: vec![1, CONV_K],
                stride: vec![1, CONV_STRIDE],
                padding: vec![0, 0],
                dilation: vec![1, 1],
                groups: 1,
            },
            vec![x, w],
            Shape::new(&[1, c_out, 1, t_out], DType::F32),
        );
        let y = g.reshape_(y, vec![1, c_out as i64, t_out as i64]);
        Ok(g.add(y, b))
    }

    /// Scaled dot-product attention over `[1, rows, heads · head_dim]`. The mask is
    /// `[1, heads, queries, keys]` added to the scores (`MaskKind::Bias`) or
    /// `[1, keys]` of 0 / 1 (`MaskKind::Custom`).
    pub fn attention(
        &mut self,
        [q, k, v, mask]: [HirNodeId; 4],
        kind: MaskKind,
        heads: usize,
        head_dim: usize,
        queries: usize,
    ) -> HirNodeId {
        let scale = Some((head_dim as f32).powf(-0.5));
        self.g().add_node(
            attention_kind_op(heads, head_dim, None, kind, scale, None),
            vec![q, k, v, mask],
            Shape::new(&[1, queries, heads * head_dim], DType::F32),
        )
    }
}
