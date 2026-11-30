// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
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

//! The graph-building layer both networks are written against.
//!
//! [`Builder`](crate::nn::Builder) owns an [`HirModule`](rlx_ir::hir::HirModule) plus the host blobs its parameters refer
//! to, reads tensors by their checkpoint names (so the code reads like the
//! PyTorch module it ports), and records every name it read so a build can
//! prove it used the whole checkpoint.
//!
//! Linear weights are stored `[out, in]` and transposed on the host once, at
//! build time; a fused `qkv` is split into three `[C, C]` projections there
//! too, rather than sliced in the graph.

use anyhow::{Result, ensure};
use rlx_core::vision_ops_ir::{add_bias_nchw, nchw_shape};
use rlx_ir::hir::{HirModule, HirMut, HirNodeId};
use rlx_ir::op::MaskKind;
use rlx_ir::{DType, HirGraphExt, Shape};
use std::collections::{HashMap, HashSet};

use crate::weights::Weights;

/// Bytes of attention scores (`B·H·Lq·Lk·4`) one attention op may need
/// before [`Builder::attend`] splits its queries.
pub const ATTN_SCORE_BUDGET: usize = 1 << 30;

/// Graph under construction.
pub struct Builder<'w> {
    hir: HirModule,
    params: HashMap<String, Vec<f32>>,
    weights: &'w Weights,
    used: HashSet<String>,
    /// Param nodes by name: a name asked for twice is one node. Two params of
    /// one name would be filled by name at attach time, one of them not.
    nodes: HashMap<String, HirNodeId>,
}

impl<'w> Builder<'w> {
    /// Start a graph named `name` over `weights`.
    pub fn new(name: &str, weights: &'w Weights) -> Self {
        Self {
            hir: HirModule::new(name),
            params: HashMap::new(),
            weights,
            used: HashSet::new(),
            nodes: HashMap::new(),
        }
    }

    /// Mutable HIR view.
    pub fn g(&mut self) -> HirMut<'_> {
        HirMut::new(&mut self.hir)
    }

    /// Declare an f32 graph input.
    pub fn input(&mut self, name: &str, dims: &[usize]) -> HirNodeId {
        self.g().input(name, Shape::new(dims, DType::F32))
    }

    /// Static extents of `x`.
    pub fn dims(&mut self, x: HirNodeId) -> Vec<usize> {
        let s = self.g().shape(x).clone();
        (0..s.rank()).map(|i| s.dim(i).unwrap_static()).collect()
    }

    /// Finish with `outputs`; returns the lowered graph, its params, and the
    /// checkpoint names this build read.
    pub fn finish(
        self,
        outputs: Vec<HirNodeId>,
    ) -> Result<(rlx_ir::Graph, HashMap<String, Vec<f32>>, HashSet<String>)> {
        let mut hir = self.hir;
        HirMut::new(&mut hir).set_outputs(outputs);
        let (graph, params) = rlx_core::flow_util::graph_from_hir(hir, self.params)?;
        Ok((graph, params, self.used))
    }

    // ── parameters ──────────────────────────────────────────────────────

    /// A host-computed parameter (RoPE tables, position codes).
    pub fn constant(&mut self, name: &str, data: Vec<f32>, dims: &[usize]) -> HirNodeId {
        // Empty data is a shape-only build (`Weights::from_shapes`).
        debug_assert!(data.is_empty() || data.len() == dims.iter().product::<usize>());
        if let Some(&id) = self.nodes.get(name) {
            debug_assert_eq!(self.dims(id), dims, "param {name} asked for at two shapes");
            return id;
        }
        let id = self.g().param(name, Shape::new(dims, DType::F32));
        self.params.insert(name.to_string(), data);
        self.nodes.insert(name.to_string(), id);
        id
    }

    /// Whether the checkpoint has `key`.
    pub fn has_weight(&self, key: &str) -> bool {
        self.weights.has(key)
    }

    /// Read `key` as stored, asserting its shape.
    pub fn weight(&mut self, key: &str, want: &[usize]) -> Result<HirNodeId> {
        let (data, shape) = self.weights.get(key)?;
        ensure!(
            shape == want,
            "weight {key} has shape {shape:?}, the graph needs {want:?}"
        );
        self.used.insert(key.to_string());
        let data = data.clone();
        Ok(self.constant(key, data, want))
    }

    /// Rows `rows` of the `[out, in]` matrix `key`, transposed to
    /// `[in, rows.len()]` for a right-hand matmul operand.
    fn linear_rows(
        &mut self,
        key: &str,
        rows: std::ops::Range<usize>,
        param: &str,
    ) -> Result<HirNodeId> {
        let (data, shape) = self.weights.get(key)?;
        ensure!(shape.len() == 2, "{key} should be a matrix, got {shape:?}");
        let (out, inp) = (shape[0], shape[1]);
        ensure!(rows.end <= out, "{key}: rows {rows:?} of {out}");
        let n = rows.len();
        self.used.insert(key.to_string());
        if data.is_empty() {
            return Ok(self.constant(param, Vec::new(), &[inp, n]));
        }
        let mut t = vec![0f32; inp * n];
        for (j, r) in rows.enumerate() {
            let row = &data[r * inp..(r + 1) * inp];
            for (i, &v) in row.iter().enumerate() {
                t[i * n + j] = v;
            }
        }
        Ok(self.constant(param, t, &[inp, n]))
    }

    /// Elements `range` of the vector `key`.
    fn vector_part(
        &mut self,
        key: &str,
        range: std::ops::Range<usize>,
        param: &str,
    ) -> Result<HirNodeId> {
        let (data, shape) = self.weights.get(key)?;
        ensure!(
            shape.len() == 1 && range.end <= shape[0],
            "{key}: elements {range:?} of {shape:?}"
        );
        let n = range.len();
        let part = if data.is_empty() {
            Vec::new()
        } else {
            data[range].to_vec()
        };
        self.used.insert(key.to_string());
        Ok(self.constant(param, part, &[n]))
    }

    // ── layers ──────────────────────────────────────────────────────────

    /// `nn.Linear` named `prefix` over the last axis.
    pub fn linear(&mut self, x: HirNodeId, prefix: &str, bias: bool) -> Result<HirNodeId> {
        let key = format!("{prefix}.weight");
        let out = self.weights.shape(&key)?[0];
        let w = self.linear_rows(&key, 0..out, &format!("{key}.t"))?;
        let mut y = self.g().mm(x, w);
        if bias {
            let b = self.weight(&format!("{prefix}.bias"), &[out])?;
            y = self.g().add(y, b);
        }
        Ok(y)
    }

    /// Part `idx` of `parts` equal row blocks of the linear `prefix` — one of
    /// q, k, v from a fused `qkv` — with its bias part when `bias`.
    pub fn linear_part(
        &mut self,
        x: HirNodeId,
        prefix: &str,
        idx: usize,
        parts: usize,
        bias: bool,
    ) -> Result<HirNodeId> {
        let key = format!("{prefix}.weight");
        let out = self.weights.shape(&key)?[0];
        ensure!(
            out % parts == 0,
            "{key}: {out} rows do not split {parts} ways"
        );
        let n = out / parts;
        let rows = idx * n..(idx + 1) * n;
        let w = self.linear_rows(&key, rows.clone(), &format!("{key}.{idx}"))?;
        let mut y = self.g().mm(x, w);
        if bias {
            let bkey = format!("{prefix}.bias");
            let b = self.vector_part(&bkey, rows, &format!("{bkey}.{idx}"))?;
            y = self.g().add(y, b);
        }
        Ok(y)
    }

    /// `nn.LayerNorm` named `prefix` over the last axis.
    pub fn layer_norm(&mut self, x: HirNodeId, prefix: &str, eps: f32) -> Result<HirNodeId> {
        let c = *self.dims(x).last().expect("layer_norm on a scalar");
        let w = self.weight(&format!("{prefix}.weight"), &[c])?;
        let b = self.weight(&format!("{prefix}.bias"), &[c])?;
        Ok(self.g().ln(x, w, b, eps))
    }

    /// Multi-head self-attention core over `[B, L, H·d]` projections, no mask,
    /// scale `d^-0.5`.
    pub fn sdpa(
        &mut self,
        q: HirNodeId,
        k: HirNodeId,
        v: HirNodeId,
        heads: usize,
        head_dim: usize,
    ) -> HirNodeId {
        self.attend(q, k, v, None, heads, head_dim)
    }

    /// Attention of queries `[B, Lq, H·d]` over keys / values `[B, Lk, H·d]`,
    /// optionally with a key mask `[B, Lk]` (`1` = attend, `0` = skip).
    ///
    /// A backend may hold the whole `B·H·Lq·Lk` score matrix (rlx-cpu does),
    /// which for a 16-frame clip at video resolution is tens of GB. Past
    /// [`ATTN_SCORE_BUDGET`] bytes the queries go through in chunks; each
    /// query row is independent, so the result is the same.
    pub fn attend(
        &mut self,
        q: HirNodeId,
        k: HirNodeId,
        v: HirNodeId,
        mask: Option<HirNodeId>,
        heads: usize,
        head_dim: usize,
    ) -> HirNodeId {
        let (qd, kd) = (self.dims(q), self.dims(k));
        let (batch, lq, lk) = (qd[0], qd[1], kd[1]);
        let per_row = batch * heads * lk * 4;
        let rows = (ATTN_SCORE_BUDGET / per_row.max(1)).clamp(1, lq);
        let mut g = self.g();
        let one = |g: &mut HirMut<'_>, q: HirNodeId| {
            let shape = g.shape(q).clone();
            match mask {
                Some(m) => g.attention(q, k, v, m, heads, head_dim, shape),
                None => g.attention_kind(q, k, v, heads, head_dim, MaskKind::None, shape),
            }
        };
        if rows >= lq {
            return one(&mut g, q);
        }
        let parts: Vec<HirNodeId> = (0..lq)
            .step_by(rows)
            .map(|start| {
                let qc = g.narrow_(q, 1, start, rows.min(lq - start));
                one(&mut g, qc)
            })
            .collect();
        g.concat_(parts, 1)
    }

    /// `nn.Conv2d` named `prefix` (square kernel from the weight), NCHW.
    pub fn conv(
        &mut self,
        x: HirNodeId,
        prefix: &str,
        stride: usize,
        pad: usize,
        bias: bool,
    ) -> Result<HirNodeId> {
        let [n, c, h, w] = self.nchw(x);
        let key = format!("{prefix}.weight");
        let ws = self.weights.shape(&key)?.to_vec();
        ensure!(
            ws.len() == 4 && ws[1] == c && ws[2] == ws[3],
            "{key} has shape {ws:?}, input has {c} channels"
        );
        let (oc, k) = (ws[0], ws[2]);
        let wt = self.weight(&key, &ws)?;
        let oh = (h + 2 * pad - k) / stride + 1;
        let ow = (w + 2 * pad - k) / stride + 1;
        let shape = nchw_shape(n, oc, oh, ow, DType::F32);
        let mut y = self
            .g()
            .conv2d(x, wt, [k, k], [stride, stride], [pad, pad], 1, shape);
        if bias {
            let b = self.weight(&format!("{prefix}.bias"), &[oc])?;
            let mut g = self.g();
            y = add_bias_nchw(&mut g, y, b, n, oc, oh, ow);
        }
        Ok(y)
    }

    /// `nn.ConvTranspose2d` named `prefix` with `kernel == stride`, no padding
    /// (every transposed conv in this model). Weight `[C_in, C_out, k, k]`.
    pub fn conv_transpose(&mut self, x: HirNodeId, prefix: &str, bias: bool) -> Result<HirNodeId> {
        let [n, c, h, w] = self.nchw(x);
        let key = format!("{prefix}.weight");
        let ws = self.weights.shape(&key)?.to_vec();
        ensure!(
            ws.len() == 4 && ws[0] == c && ws[2] == ws[3],
            "{key} has shape {ws:?}, input has {c} channels"
        );
        let (oc, k) = (ws[1], ws[2]);
        let wt = self.weight(&key, &ws)?;
        let (oh, ow) = (h * k, w * k);
        let shape = nchw_shape(n, oc, oh, ow, DType::F32);
        let mut y =
            self.g()
                .conv_transpose2d(x, wt, [k, k], [k, k], [0, 0], [1, 1], [0, 0], 1, shape);
        if bias {
            let b = self.weight(&format!("{prefix}.bias"), &[oc])?;
            let mut g = self.g();
            y = add_bias_nchw(&mut g, y, b, n, oc, oh, ow);
        }
        Ok(y)
    }

    /// NCHW extents of `x`.
    pub fn nchw(&mut self, x: HirNodeId) -> [usize; 4] {
        let d = self.dims(x);
        assert_eq!(d.len(), 4, "expected NCHW, got {d:?}");
        [d[0], d[1], d[2], d[3]]
    }
}
