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

//! Graph building blocks and compilation, shared by the three networks.

use std::collections::HashMap;

use anyhow::{Context, Result, anyhow, bail};
use rlx_ir::infer::GraphExt;
use rlx_ir::op::MaskKind;
use rlx_ir::{DType, Graph, NodeId, Op, Shape};
use rlx_runtime::{CompiledGraph, Device};

use crate::weights::{Kind, Tensor, Weights, bf16_to_f32, f16_to_f32};

const F32: DType = DType::F32;
/// Added to an attention score to hide it.
pub const MASKED: f32 = -1e9;

/// A parameter's bytes, in the layout the graph wants.
struct Param {
    kind: Kind,
    bytes: Vec<u8>,
}

/// A graph under construction and its parameters. Parameters carry their checkpoint names, so
/// that graphs compiled in one sharing scope use one copy of a weight.
pub struct Builder<'w, 'a> {
    pub g: Graph,
    w: &'w Weights<'a>,
    params: HashMap<String, Param>,
    constants: usize,
}

impl<'w, 'a> Builder<'w, 'a> {
    pub fn new(name: &str, w: &'w Weights<'a>) -> Self {
        Self {
            g: Graph::new(name),
            w,
            params: HashMap::new(),
            constants: 0,
        }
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

    /// A parameter that is not a tensor of the checkpoint.
    pub fn constant(&mut self, data: &[f32], shape: &[usize]) -> NodeId {
        debug_assert_eq!(data.len(), shape.iter().product::<usize>());
        let name = format!("c{}.{}", self.g.name, self.constants);
        self.constants += 1;
        self.add_param(name, Kind::F32, to_bytes(data), Shape::new(shape, F32))
    }

    pub fn scalar(&mut self, v: f32) -> NodeId {
        self.constant(&[v], &[1])
    }

    /// The values of the tensor `name`.
    pub fn values(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        self.w.f32(name, shape)
    }

    /// The tensor `name` in f32.
    pub fn param(&mut self, name: &str, shape: &[usize]) -> Result<NodeId> {
        let data = self.w.f32(name, shape)?;
        let shape = Shape::new(shape, F32);
        Ok(self.add_param(name.to_string(), Kind::F32, to_bytes(&data), shape))
    }

    fn add_param(&mut self, name: String, kind: Kind, bytes: Vec<u8>, shape: Shape) -> NodeId {
        let id = self.g.param(name.clone(), shape);
        self.params.insert(name, Param { kind, bytes });
        id
    }

    /// `x @ Wᵀ` for the tensor `name`, `[out, in]`, in the precision it is stored in where the
    /// device has a kernel for that.
    pub fn linear(&mut self, x: NodeId, name: &str, out: usize) -> Result<NodeId> {
        let cols = *self.dims(x).last().context("a matrix")?;
        let w = self.w.get(name, &[out, cols])?;
        if let Kind::Packed(scheme) = w.kind {
            let bytes = w.bytes().into_owned();
            let shape = Shape::new(&[bytes.len()], DType::U8);
            let wp = self.add_param(name.to_string(), w.kind, bytes, shape);
            let mut dims = self.dims(x);
            *dims.last_mut().context("a matrix")? = out;
            return Ok(self
                .g
                .dequant_matmul_packed(x, wp, scheme, Shape::new(&dims, F32)));
        }
        // Half precision saves memory where that is short. Elsewhere f32 is the faster one.
        let (kind, bytes, dtype) = match w.kind {
            Kind::Bf16 | Kind::F16 if cfg!(target_arch = "wasm32") => {
                let dtype = match w.kind {
                    Kind::F16 => DType::F16,
                    _ => DType::BF16,
                };
                (w.kind, transpose::<2>(&w.bytes(), out, cols), dtype)
            }
            _ => (
                Kind::F32,
                transpose::<4>(&to_bytes(&w.f32()?), out, cols),
                F32,
            ),
        };
        let wp = self.add_param(
            name.to_string(),
            kind,
            bytes,
            Shape::new(&[cols, out], dtype),
        );
        Ok(self.g.mm(x, wp))
    }

    /// [`Self::linear`] and a bias; `name` has `.weight` and `.bias`.
    pub fn affine(&mut self, x: NodeId, name: &str, out: usize) -> Result<NodeId> {
        let y = self.linear(x, &format!("{name}.weight"), out)?;
        let b = self.param(&format!("{name}.bias"), &[out])?;
        Ok(self.g.add(y, b))
    }

    /// Row `i` of `x` `[M, in]` times the expert `index[i]` of the bank `name`,
    /// `[experts, out, in]`.
    pub fn experts(
        &mut self,
        x: NodeId,
        index: NodeId,
        name: &str,
        experts: usize,
        out: usize,
    ) -> Result<NodeId> {
        let d = self.dims(x);
        let (m, cols) = (d[0], d[1]);
        let w = self.w.get(name, &[experts, out, cols])?;
        let y = Shape::new(&[m, out], F32);
        if let Kind::Packed(scheme) = w.kind {
            let bytes = w.bytes().into_owned();
            let shape = Shape::new(&[bytes.len()], DType::U8);
            let bank = self.add_param(name.to_string(), w.kind, bytes, shape);
            let op = Op::DequantGroupedMatMul { scheme };
            return Ok(self.g.add_node(op, vec![x, bank, index], y));
        }
        let data = w.f32()?;
        let mut bytes = Vec::with_capacity(4 * data.len());
        for expert in data.chunks_exact(out * cols) {
            bytes.extend(transpose::<4>(&to_bytes(expert), out, cols));
        }
        let shape = Shape::new(&[experts, cols, out], F32);
        let bank = self.add_param(name.to_string(), Kind::F32, bytes, shape);
        Ok(self.g.add_node(Op::GroupedMatMul, vec![x, bank, index], y))
    }

    /// RMS norm over the last axis, scaled by the tensor `weight` when there is one.
    pub fn rms_norm(&mut self, x: NodeId, weight: Option<&str>, eps: f32) -> Result<NodeId> {
        let d = *self.dims(x).last().context("rank >= 1")?;
        let gamma = match weight {
            Some(name) => self.param(name, &[d])?,
            None => self.constant(&vec![1.0; d], &[d]),
        };
        let beta = self.constant(&vec![0.0; d], &[d]);
        Ok(self.g.rms_norm(x, gamma, beta, eps))
    }

    /// LayerNorm over the last axis; `name` has `.weight` and `.bias`.
    pub fn layer_norm(&mut self, x: NodeId, name: &str, eps: f32) -> Result<NodeId> {
        let d = *self.dims(x).last().context("rank >= 1")?;
        let w = self.param(&format!("{name}.weight"), &[d])?;
        let b = self.param(&format!("{name}.bias"), &[d])?;
        Ok(self.g.ln(x, w, b, eps))
    }

    /// The first `rows` outputs of a causal depthwise convolution over `[rows + taps - 1, C]`, the
    /// oldest row first; the tensor `name` is `[C, taps]`.
    ///
    /// Written as one product a tap: the convolution op is slow for one-wide depthwise kernels.
    pub fn depthwise(&mut self, x: NodeId, name: &str, rows: usize) -> Result<NodeId> {
        let d = self.dims(x);
        let (taps, channels) = (d[0] - rows + 1, d[1]);
        let w = self.w.f32(name, &[channels, taps])?;
        let mut sum = None;
        for tap in 0..taps {
            let tap_weights: Vec<f32> = w.iter().skip(tap).step_by(taps).copied().collect();
            let wp = self.constant(&tap_weights, &[channels]);
            let part = self.g.narrow_(x, 0, tap, rows);
            let part = self.g.mul(part, wp);
            sum = Some(match sum {
                Some(s) => self.g.add(s, part),
                None => part,
            });
        }
        sum.context("a kernel with no taps")
    }

    /// Rotary embedding over interleaved pairs of `[T, H, D]`; `cos` and `sin` are
    /// `[T, 1, D/2]`.
    pub fn rope(&mut self, x: NodeId, cos: NodeId, sin: NodeId) -> NodeId {
        let d = self.dims(x);
        let (half, one) = ([d[0], d[1], d[2] / 2], [d[0], d[1], d[2] / 2, 1]);
        let pairs = self.reshape(x, &[d[0], d[1], d[2] / 2, 2]);
        let re = self.g.narrow_(pairs, 3, 0, 1);
        let im = self.g.narrow_(pairs, 3, 1, 1);
        let re = self.reshape(re, &half);
        let im = self.reshape(im, &half);
        let (a, b) = (self.g.mul(re, cos), self.g.mul(im, sin));
        let out_re = self.g.sub(a, b);
        let (a, b) = (self.g.mul(re, sin), self.g.mul(im, cos));
        let out_im = self.g.add(a, b);
        let out_re = self.reshape(out_re, &one);
        let out_im = self.reshape(out_im, &one);
        let out = self.g.concat_(vec![out_re, out_im], 3);
        self.reshape(out, &d)
    }

    /// Attention of `q` `[T, H·D]` over `k`, `v` `[S, H·D]` with a bias `[T, S]` added to the
    /// scores. The output is `[T, H·D]`.
    pub fn attention(
        &mut self,
        q: NodeId,
        k: NodeId,
        v: NodeId,
        bias: NodeId,
        heads: usize,
    ) -> NodeId {
        let (t, width) = (self.dims(q)[0], self.dims(q)[1]);
        let s = self.dims(k)[0];
        // Rank 3: of rank 4 the op cannot tell `[1, T, H, D]` from `[1, H, T, D]` when T is H.
        let q = self.reshape(q, &[1, t, width]);
        let k = self.reshape(k, &[1, s, width]);
        let v = self.reshape(v, &[1, s, width]);
        let bias = self.reshape(bias, &[1, 1, t, s]);
        let bias = self.expand(bias, &[1, heads, t, s]);
        let out = Shape::new(&[1, t, width], F32);
        let y = self
            .g
            .attention_bias(q, k, v, bias, heads, width / heads, out);
        self.reshape(y, &[t, width])
    }

    /// Attention of every row of `q`, `k`, `v` `[T, H·D]` over all of them.
    pub fn attention_all(&mut self, q: NodeId, k: NodeId, v: NodeId, heads: usize) -> NodeId {
        let (t, width) = (self.dims(q)[0], self.dims(q)[1]);
        let [q, k, v] = [q, k, v].map(|x| self.reshape(x, &[1, t, width]));
        let out = Shape::new(&[1, t, width], F32);
        let none = MaskKind::None;
        let y = self
            .g
            .attention_kind(q, k, v, heads, width / heads, none, out);
        self.reshape(y, &[t, width])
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

    /// Compile for `device` and upload the parameters.
    pub fn compile(self, device: Device) -> Result<CompiledGraph> {
        if !rlx_runtime::is_available(device) {
            bail!("device {device:?} is not available in this build");
        }
        let mut compiled =
            rlx_core::flow_util::compile_graph_default_with_params(device, self.g, HashMap::new())
                .map_err(|e| anyhow!("compile: {e}"))?;
        for (name, p) in self.params {
            match p.kind {
                Kind::F32 => {
                    let v: Vec<f32> = read_f32(&p.bytes);
                    drop(p.bytes);
                    compiled.set_param(&name, &v);
                }
                Kind::Bf16 => compiled.set_param_typed(&name, &p.bytes, DType::BF16),
                Kind::F16 => compiled.set_param_typed(&name, &p.bytes, DType::F16),
                Kind::Packed(_) => compiled.set_param_typed(&name, &p.bytes, DType::U8),
            }
        }
        compiled.finalize_params();
        Ok(compiled)
    }
}

/// Run a graph and check that it gave `n` outputs.
pub fn run(
    graph: &mut CompiledGraph,
    inputs: &[(&str, &[f32])],
    n: usize,
) -> Result<Vec<Vec<f32>>> {
    // By default an f32 copy of each expert is kept once it was asked for, 3 GB for all of them.
    // That is faster, and limited to a quarter of the memory, but wasm32 has no such limit.
    #[cfg(target_arch = "wasm32")]
    let _packed = rlx_ir::env::scoped("RLX_GGUF_MATMUL_LEGACY", "1");
    let out = graph.run(inputs);
    if out.len() != n {
        bail!("a graph gave {} outputs, not {n}", out.len());
    }
    Ok(out)
}

/// The cosines and sines of [`Builder::rope`] for the rows `start..start + rows`.
pub fn rope_tables(start: usize, rows: usize, head_dim: usize, theta: f32) -> [Vec<f32>; 2] {
    let half = head_dim / 2;
    let freqs: Vec<f32> = (0..half)
        .map(|i| theta.powf(-((2 * i) as f32) / head_dim as f32))
        .collect();
    let angles = || (start..start + rows).flat_map(|p| freqs.iter().map(move |f| p as f32 * f));
    [
        angles().map(f32::cos).collect(),
        angles().map(f32::sin).collect(),
    ]
}

pub fn to_bytes(data: &[f32]) -> Vec<u8> {
    data.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn read_f32(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

/// `[rows, cols]` to `[cols, rows]` of N-byte elements, in tiles that stay in cache.
fn transpose<const N: usize>(data: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    const TILE: usize = 32;
    let mut out = vec![0; N * rows * cols];
    for r0 in (0..rows).step_by(TILE) {
        for c0 in (0..cols).step_by(TILE) {
            for r in r0..(r0 + TILE).min(rows) {
                for c in c0..(c0 + TILE).min(cols) {
                    let (from, to) = (N * (r * cols + c), N * (c * rows + r));
                    out[to..to + N].copy_from_slice(&data[from..from + N]);
                }
            }
        }
    }
    out
}

/// Rows of a tensor kept after loading, in the precision they are stored in.
pub struct Table {
    kind: Kind,
    cols: usize,
    row_bytes: usize,
    bytes: Vec<u8>,
}

impl Table {
    pub fn new(t: &Tensor) -> Result<Self> {
        let cols = *t.shape.last().context("a table")?;
        Ok(Self {
            kind: t.kind,
            cols,
            row_bytes: t.kind.bytes(cols)?,
            bytes: t.bytes().into_owned(),
        })
    }

    pub fn rows(&self) -> usize {
        self.bytes.len() / self.row_bytes
    }

    /// Add row `i` to `out`.
    pub fn add_row(&self, i: usize, out: &mut [f32]) -> Result<()> {
        let raw = (i.checked_mul(self.row_bytes))
            .and_then(|at| self.bytes.get(at..at + self.row_bytes))
            .with_context(|| format!("row {i} of a table of {}", self.rows()))?;
        let mut add = |values: &mut dyn Iterator<Item = f32>| {
            for (o, v) in out.iter_mut().zip(values) {
                *o += v;
            }
        };
        match self.kind {
            Kind::F32 => add(&mut read_f32(raw).into_iter()),
            Kind::Bf16 => add(&mut raw.chunks_exact(2).map(bf16_to_f32)),
            Kind::F16 => add(&mut raw.chunks_exact(2).map(f16_to_f32)),
            Kind::Packed(_) => add(&mut self.kind.decode(raw, self.cols)?.into_iter()),
        }
        Ok(())
    }
}
