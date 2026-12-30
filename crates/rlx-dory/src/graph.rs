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

//! The layers as rlx graphs.

use std::collections::BTreeMap;

use anyhow::{Context, Result, bail, ensure};
use rlx_core::flow_bridge::{compile_options_for_packed_gguf_prefill, packed_gguf_compile_guard};
use rlx_ir::infer::GraphExt;
use rlx_ir::op::{Activation, RopeStyle};
use rlx_ir::{DType, Graph, NodeId, Op, Shape};
use rlx_runtime::{CompiledGraph, Device, Session};
use rlx_z_image::checkpoint::Checkpoint;

use crate::config::{Config, Dory1, Dory2, Family, Mixer};

const F32: DType = DType::F32;

/// The epsilon under the root of the norms to length 1.
const L2_EPS: f32 = 1e-6;

/// Attention sees a key where the mask is 0.
pub const HIDDEN: f32 = -1e9;

enum Param {
    Values(Vec<f32>),
    /// A `[rows, cols]` matrix still on disk.
    Matrix {
        rows: usize,
        cols: usize,
        packed: bool,
    },
}

/// The part of the model a graph runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Block {
    Input,
    Loop,
    Output,
}

impl Block {
    pub fn index(self) -> usize {
        match self {
            Self::Input => 0,
            Self::Loop => 1,
            Self::Output => 2,
        }
    }
}

/// Sizes a block is compiled for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Size {
    pub tokens: usize,
    /// Earlier tokens the attention caches have room for.
    pub past: usize,
    /// Also return what [`replay`] needs.
    pub trace: bool,
}

/// The inputs of one linear attention layer that change its state.
struct Update {
    keys: NodeId,
    values: NodeId,
    decay: NodeId,
    write: NodeId,
}

/// A graph under construction and its parameters, which carry the names of their tensors: graphs
/// compiled in one sharing scope then use the same copy of a matrix.
struct Builder<'a> {
    g: Graph,
    ck: &'a Checkpoint,
    params: BTreeMap<String, Param>,
}

impl<'a> Builder<'a> {
    fn new(name: &str, ck: &'a Checkpoint) -> Self {
        Self {
            g: Graph::new(name),
            ck,
            params: BTreeMap::new(),
        }
    }

    fn values(&mut self, name: &str, data: Vec<f32>, shape: &[usize]) -> NodeId {
        debug_assert_eq!(data.len(), shape.iter().product::<usize>());
        let id = self.g.param(name.to_string(), Shape::new(shape, F32));
        self.params.insert(name.to_string(), Param::Values(data));
        id
    }

    fn vector(&mut self, name: &str, len: usize) -> Result<NodeId> {
        let data = self.ck.floats(name, &[len])?;
        Ok(self.values(name, data, &[len]))
    }

    fn input(&mut self, name: &str, shape: &[usize]) -> NodeId {
        self.g.input(name.to_string(), Shape::new(shape, F32))
    }

    fn dims(&self, x: NodeId) -> Vec<usize> {
        let shape = self.g.shape(x);
        shape.dims().iter().map(|d| d.unwrap_static()).collect()
    }

    fn reshape(&mut self, x: NodeId, shape: &[usize]) -> NodeId {
        let shape = shape.iter().map(|&d| d as i64).collect();
        self.g.reshape_(x, shape)
    }

    fn expand(&mut self, x: NodeId, target: &[usize]) -> NodeId {
        let target_shape = target.iter().map(|&d| d as i64).collect();
        let op = Op::Expand { target_shape };
        self.g.add_node(op, vec![x], Shape::new(target, F32))
    }

    fn full(&mut self, shape: &[usize], v: f32) -> NodeId {
        self.g.full(shape, v, F32)
    }

    fn scaled(&mut self, x: NodeId, v: f32) -> NodeId {
        let v = self.full(&[1], v);
        self.g.mul(x, v)
    }

    /// A copy, so that a graph output is not a view of another tensor.
    fn own(&mut self, x: NodeId) -> NodeId {
        self.scaled(x, 1.0)
    }

    /// `x` with zeros up to `len` on the last axis.
    fn widen(&mut self, x: NodeId, len: usize) -> NodeId {
        let mut d = self.dims(x);
        let last = d.len() - 1;
        if d[last] == len {
            return x;
        }
        d[last] = len - d[last];
        let zeros = self.full(&d, 0.0);
        self.g.concat_(vec![x, zeros], last)
    }

    /// The linear layer `{layer}.weight` with `rows` outputs, and `{layer}.bias` if it has one.
    fn linear(&mut self, x: NodeId, layer: &str, rows: usize, bias: bool) -> Result<NodeId> {
        let y = self.matmul(x, &format!("{layer}.weight"), rows)?;
        if !bias {
            return Ok(y);
        }
        let b = self.vector(&format!("{layer}.bias"), rows)?;
        Ok(self.g.add(y, b))
    }

    fn matmul(&mut self, x: NodeId, name: &str, rows: usize) -> Result<NodeId> {
        let mut out = self.dims(x);
        let cols = out.pop().unwrap_or(0);
        out.push(rows);
        let layout = self.ck.layout(name, rows, cols)?;
        ensure!(
            layout.scale.is_none() && layout.rotate.is_none(),
            "{name} is in a format of ComfyUI, which is not supported"
        );
        let packed = layout.packed.is_some();
        self.params
            .insert(name.to_string(), Param::Matrix { rows, cols, packed });
        Ok(match layout.packed {
            Some((scheme, bytes)) => {
                let w = self
                    .g
                    .param(name.to_string(), Shape::new(&[bytes], DType::U8));
                self.g
                    .dequant_matmul_packed(x, w, scheme, Shape::new(&out, F32))
            }
            None => {
                let w = self
                    .g
                    .param(name.to_string(), Shape::new(&[cols, rows], F32));
                self.g.mm(x, w)
            }
        })
    }

    /// RMSNorm over the last axis without a scale.
    fn rms(&mut self, x: NodeId, eps: f32) -> NodeId {
        let d = *self.dims(x).last().unwrap_or(&1);
        let (one, zero) = (self.full(&[d], 1.0), self.full(&[d], 0.0));
        self.g.rms_norm(x, one, zero, eps)
    }

    fn rms_norm(&mut self, x: NodeId, name: &str, eps: f32) -> Result<NodeId> {
        let d = *self.dims(x).last().unwrap_or(&1);
        let w = self.vector(name, d)?;
        let zero = self.full(&[d], 0.0);
        Ok(self.g.rms_norm(x, w, zero, eps))
    }

    /// `x / sqrt(sum(x²) + 1e-6)` over the last axis.
    fn unit(&mut self, x: NodeId) -> NodeId {
        let d = *self.dims(x).last().unwrap_or(&1);
        let gain = self.full(&[d], 1.0 / (d as f32).sqrt());
        let zero = self.full(&[d], 0.0);
        self.g.rms_norm(x, gain, zero, L2_EPS / d as f32)
    }

    /// [`Self::unit`] of every head of `[1, T, n · dim]`.
    fn unit_heads(&mut self, x: NodeId, dim: usize) -> NodeId {
        let flat = self.dims(x);
        let x = self.reshape(x, &[flat[0], flat[1], flat[2] / dim, dim]);
        let x = self.unit(x);
        self.reshape(x, &flat)
    }

    fn softplus(&mut self, x: NodeId) -> NodeId {
        let s = self.g.shape(x).clone();
        self.g.activation(Activation::Softplus, x, s)
    }

    /// Attention of `heads` queries over `kv` keys and values, `[1, T, heads · dim]` and
    /// `[1, S, kv · dim]`. `mask` is `[1, 1, 1, T, S]`.
    ///
    /// Heads that share keys are more queries of the same head, so keys are not repeated.
    fn attention(&mut self, [q, k, v]: [NodeId; 3], mask: NodeId, kv: usize, dim: usize) -> NodeId {
        let d = self.dims(q);
        let (t, share) = (d[1], d[2] / dim / kv);
        let s = self.dims(k)[1];
        let q = self.reshape(q, &[t, kv, share, dim]);
        let q = self.g.transpose_(q, vec![2, 0, 1, 3]);
        let q = self.reshape(q, &[1, share * t, kv * dim]);
        let mask = self.expand(mask, &[1, kv, share, t, s]);
        let mask = self.reshape(mask, &[1, kv, share * t, s]);
        let out = Shape::new(&[1, share * t, kv * dim], F32);
        let y = self.g.attention_bias(q, k, v, mask, kv, dim, out);
        let y = self.reshape(y, &[share, t, kv, dim]);
        let y = self.g.transpose_(y, vec![1, 2, 0, 3]);
        self.reshape(y, &d)
    }

    /// Run the delta rule: `householder` updates per token, of which the first decays the state
    /// and the last is followed by the query's read. Returns the read `[1, T, heads · dim]` and
    /// the state `[1, heads, key dim, value dim]` after it.
    fn delta_product(
        &mut self,
        d: &Dory2,
        query: Option<NodeId>,
        u: &Update,
        state: NodeId,
    ) -> (NodeId, NodeId) {
        let t = self.dims(u.keys)[1];
        let (m, heads, steps) = (d.householder, d.value_heads, t * d.householder);
        // The op has square states, and one update per step.
        let n = d.key_dim.max(d.value_dim);
        let share = heads / d.key_heads;
        let keys = |b: &mut Self, x: NodeId, steps: usize| {
            let x = b.reshape(x, &[1, steps, d.key_heads, 1, d.key_dim]);
            let x = b.expand(x, &[1, steps, d.key_heads, share, d.key_dim]);
            let x = b.reshape(x, &[1, steps, heads, d.key_dim]);
            b.widen(x, n)
        };
        let k = keys(self, u.keys, steps);
        let v = self.reshape(u.values, &[1, steps, heads, d.value_dim]);
        let v = self.widen(v, n);
        let q = match query {
            Some(q) => {
                // The op divides by the root of n.
                let q = self.scaled(q, (n as f32 / d.key_dim as f32).sqrt());
                let q = keys(self, q, t);
                let mut q = self.reshape(q, &[1, t, 1, heads, n]);
                if m > 1 {
                    let none = self.full(&[1, t, m - 1, heads, n], 0.0);
                    q = self.g.concat_(vec![none, q], 2);
                }
                self.reshape(q, &[1, steps, heads, n])
            }
            None => self.full(&[1, steps, heads, n], 0.0),
        };
        let mut g = self.reshape(u.decay, &[1, t, 1, heads]);
        if m > 1 {
            let none = self.full(&[1, t, m - 1, heads], 0.0);
            g = self.g.concat_(vec![g, none], 2);
        }
        let g = self.reshape(g, &[1, steps, heads]);
        let beta = self.reshape(u.write, &[1, steps, heads]);
        let mut s = self.widen(state, n);
        if n > d.key_dim {
            let none = self.full(&[1, heads, n - d.key_dim, n], 0.0);
            s = self.g.concat_(vec![s, none], 2);
        }
        // The op changes its state in place, so it gets one of its own.
        if s == state {
            s = self.own(s);
        }
        let op = Op::GatedDeltaNet {
            state_size: n,
            carry_state: true,
            gate_per_channel: false,
        };
        let shape = Shape::new(&[1, steps, heads, n], F32);
        let y = self.g.add_node(op, vec![q, k, v, g, beta, s], shape);
        // A read of the state that comes after the op.
        let sum = self.g.sum(y, vec![0, 1, 2, 3], false);
        let zero = self.scaled(sum, 0.0);
        let one = self.full(&[1], 1.0);
        let keep = self.g.add(one, zero);
        let mut s = self.g.mul(s, keep);
        for (axis, len) in [(2, d.key_dim), (3, d.value_dim)] {
            if len < n {
                s = self.g.narrow_(s, axis, 0, len);
            }
        }
        let y = self.reshape(y, &[1, t, m, heads, n]);
        let y = self.g.narrow_(y, 2, m - 1, 1);
        let y = self.g.narrow_(y, 4, 0, d.value_dim);
        let y = self.reshape(y, &[1, t, heads * d.value_dim]);
        (y, s)
    }

    fn compile(mut self, device: Device, outputs: Vec<NodeId>) -> Result<CompiledGraph> {
        self.g.set_outputs(outputs);
        let options = compile_options_for_packed_gguf_prefill(device);
        let graph = self.g;
        let mut compiled = packed_gguf_compile_guard(device, || {
            Session::new(device).compile_with(graph, &options)
        });
        for (name, param) in &self.params {
            // Another graph of the same scope may have read it.
            if compiled.param_already_set(name) {
                continue;
            }
            match param {
                Param::Values(v) => compiled.set_param(name, v),
                &Param::Matrix {
                    rows,
                    cols,
                    packed: true,
                } => {
                    let bytes = self.ck.packed(name, rows, cols)?;
                    compiled.set_param_typed(name, &bytes, DType::U8);
                }
                &Param::Matrix { rows, cols, .. } => {
                    let w = self.ck.dense(name, rows, cols)?;
                    compiled.set_param(name, &transpose(&w, rows, cols));
                }
            }
        }
        compiled.finalize_params();
        Ok(compiled)
    }
}

fn transpose(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0f32; rows * cols];
    for (r, row) in data.chunks_exact(cols).enumerate() {
        for (c, v) in row.iter().enumerate() {
            out[c * rows + r] = *v;
        }
    }
    out
}

/// Where a block is: the inputs its layers share.
struct Place {
    size: Size,
    /// `[1, T, 1]`, 0 for the tokens that fill up the block.
    real: Option<NodeId>,
    /// `[kernel - 1, T + kernel - 1]`, which picks the rows the next block's convolution needs.
    tail: Option<NodeId>,
    /// `[1, 1, 1, T, past + T]` for full attention and for the window.
    masks: [Option<NodeId>; 2],
    /// Cosines and sines of the two rotary bases, `[T, head dim / 2]`.
    rope: [Option<[NodeId; 2]>; 2],
}

/// Builds the graphs of a model.
pub struct Graphs<'a> {
    pub cfg: &'a Config,
    pub ck: &'a Checkpoint,
    pub device: Device,
}

impl Graphs<'_> {
    /// One block. Outputs: the hidden states, then for every layer with a cache what
    /// [`Mixer::Linear`] (state, convolution rows and, with `trace`, the inputs of [`Self::replay`])
    /// or attention (new keys, new values) leaves behind.
    pub fn block(&self, block: Block, size: Size) -> Result<CompiledGraph> {
        let c = self.cfg;
        let mut b = Builder::new("dory_block", self.ck);
        let t = size.tokens;
        let layers = c.block(block.index());
        let has = |f: fn(&Mixer) -> bool| c.layers[layers.clone()].iter().any(f);
        let mut place = Place {
            size,
            real: None,
            tail: None,
            masks: [None; 2],
            rope: [None; 2],
        };
        if let (true, Family::Dory2(d)) = (has(|m| *m == Mixer::Linear), &c.family) {
            let k = d.conv_kernel - 1;
            place.real = Some(b.input("real", &[1, t, 1]));
            place.tail = Some(b.input("tail", &[k, t + k]));
        }
        for m in &c.layers[layers.clone()] {
            let &Mixer::Attention { window, rope } = m else {
                continue;
            };
            let i = usize::from(window);
            if place.masks[i].is_none() {
                let mask = b.input(&format!("mask{i}"), &[1, 1, 1, t, size.past + t]);
                place.masks[i] = Some(mask);
            }
            if matches!(c.family, Family::Dory1(_)) && place.rope[rope].is_none() {
                let shape = [t, c.head_dim / 2];
                place.rope[rope] = Some([
                    b.input(&format!("cos{rope}"), &shape),
                    b.input(&format!("sin{rope}"), &shape),
                ]);
            }
        }

        let shape = [1, t, c.hidden];
        let before = b.input("x", &shape);
        let mut x = before;
        let mut loop_input = x;
        let mut seam = Vec::new();
        if block == Block::Loop {
            let first = b.input("input", &shape);
            match &c.family {
                Family::Dory1(_) => {
                    x = b.unit(x);
                    let first = b.unit(first);
                    x = b.g.add(x, first);
                }
                Family::Dory2(_) => {
                    loop_input = b.g.add(x, first);
                    let row = b.input("seam", &[4, c.hidden]);
                    for i in 0..4 {
                        let part = b.g.narrow_(row, 0, i, 1);
                        seam.push(b.reshape(part, &[c.hidden]));
                    }
                    let h = b.rms_norm(loop_input, "loop_seam.entry_norm.weight", c.eps)?;
                    let h = b.g.mul(h, seam[0]);
                    let h = b.g.add(h, seam[1]);
                    let mix = b.g.mul(first, seam[3]);
                    let entry = b.g.add(h, mix);
                    // The first loop starts from the sum itself.
                    let is_first = b.input("first", &[1]);
                    let is_later = b.input("later", &[1]);
                    let a = b.g.mul(loop_input, is_first);
                    let z = b.g.mul(entry, is_later);
                    x = b.g.add(a, z);
                }
            }
        }
        let mut outputs = vec![x];
        for i in layers {
            x = match &c.family {
                Family::Dory2(d) => {
                    self.dory2_layer(&mut b, d, i, x, &place, block != Block::Input, &mut outputs)?
                }
                Family::Dory1(d) => self.dory1_layer(&mut b, d, i, x, &place, &mut outputs)?,
            };
        }
        if block == Block::Loop && matches!(c.family, Family::Dory2(_)) {
            let rate = b.linear(loop_input, "state_update.proj", c.hidden, true)?;
            let rate = b.g.sigmoid(rate);
            let alpha = b.vector("state_update.base_alpha_raw", c.hidden)?;
            let alpha = b.softplus(alpha);
            let rate = b.g.mul(rate, alpha);
            let change = b.g.sub(x, before);
            let change = b.g.mul(rate, change);
            // As the reference, in two steps: the new state, then the gate on what changed.
            let new = b.g.add(before, change);
            let change = b.g.sub(new, before);
            let change = b.g.mul(seam[2], change);
            x = b.g.add(before, change);
        }
        outputs[0] = b.own(x);
        b.compile(self.device, outputs)
    }

    #[allow(clippy::too_many_arguments)]
    fn dory2_layer(
        &self,
        b: &mut Builder,
        d: &Dory2,
        i: usize,
        x: NodeId,
        place: &Place,
        conditioned: bool,
        outputs: &mut Vec<NodeId>,
    ) -> Result<NodeId> {
        let c = self.cfg;
        let p = format!("layers.{i}");
        let mut h = b.rms_norm(x, &format!("{p}.norm.weight"), c.eps)?;
        let mut gate = None;
        if conditioned {
            // The rows of [`Self::conditioning`]: scale, shift and gate, and of the adapter.
            let cond = b.input(&format!("cond{i}"), &[3 * c.hidden + d.adapter_rank]);
            let part =
                |b: &mut Builder, k: usize, len: usize| b.g.narrow_(cond, 0, k * c.hidden, len);
            let (scale, shift) = (part(b, 0, c.hidden), part(b, 1, c.hidden));
            gate = Some(part(b, 2, c.hidden));
            h = b.g.mul(h, scale);
            h = b.g.add(h, shift);
            if d.adapter_rank > 0 {
                let l = format!("{p}.loop_conditioning");
                let open = part(b, 3, d.adapter_rank);
                let a = b.linear(h, &format!("{l}.down_proj"), d.adapter_rank, false)?;
                let a = b.g.mul(a, open);
                let a = b.linear(a, &format!("{l}.up_proj"), c.hidden, false)?;
                h = b.g.add(h, a);
            }
        }
        let m = format!("{p}.mixer");
        h = match c.layers[i] {
            Mixer::Linear => self.linear_attention(b, d, i, h, place, outputs)?,
            Mixer::Attention { .. } => {
                let kv = c.kv_heads * c.head_dim;
                let q = b.linear(h, &format!("{m}.q_proj"), c.heads * c.head_dim, false)?;
                let k = b.linear(h, &format!("{m}.k_proj"), kv, false)?;
                let v = b.linear(h, &format!("{m}.v_proj"), kv, false)?;
                let y = self.cached_attention(b, i, [q, k, v], place, outputs)?;
                b.linear(y, &format!("{m}.o_proj"), c.hidden, false)?
            }
            Mixer::Mlp => {
                let h = b.linear(h, &format!("{m}.up_proj"), c.ff, false)?;
                let h = b.g.relu(h);
                let h = b.g.mul(h, h);
                b.linear(h, &format!("{m}.down_proj"), c.hidden, false)?
            }
        };
        if let Some(gate) = gate {
            h = b.g.mul(h, gate);
        }
        Ok(b.g.add(x, h))
    }

    /// Attention over the cache of layer `i` and the block's own keys and values.
    fn cached_attention(
        &self,
        b: &mut Builder,
        i: usize,
        [q, k, v]: [NodeId; 3],
        place: &Place,
        outputs: &mut Vec<NodeId>,
    ) -> Result<NodeId> {
        let c = self.cfg;
        let Mixer::Attention { window, .. } = c.layers[i] else {
            bail!("layer {i} is not an attention layer");
        };
        let shape = [1, place.size.past, c.kv_heads * c.head_dim];
        let mut all = |b: &mut Builder, x: NodeId, name: &str| {
            let past = b.input(&format!("{name}{i}"), &shape);
            outputs.push(b.own(x));
            b.g.concat_(vec![past, x], 1)
        };
        let k = all(b, k, "k");
        let v = all(b, v, "v");
        let mask = place.masks[usize::from(window)].context("mask")?;
        Ok(b.attention([q, k, v], mask, c.kv_heads, c.head_dim))
    }

    fn linear_attention(
        &self,
        b: &mut Builder,
        d: &Dory2,
        i: usize,
        x: NodeId,
        place: &Place,
        outputs: &mut Vec<NodeId>,
    ) -> Result<NodeId> {
        let c = self.cfg;
        let m = format!("layers.{i}.mixer");
        let t = place.size.tokens;
        let (real, tail) = (place.real.context("real")?, place.tail.context("tail")?);
        let (values, keys, n) = (
            d.value_heads * d.value_dim,
            d.key_heads * d.key_dim,
            d.householder,
        );

        let mut project =
            |name: &str, rows: usize| b.linear(x, &format!("{m}.{name}"), rows, false);
        let z = project("z_proj", values)?;
        let v = project("v_proj", n * values)?;
        let k = project("k_proj", n * keys)?;
        let q = project("q_proj", keys)?;
        let write = project("b_proj", n * d.value_heads)?;
        let decay = project("a_proj", d.value_heads)?;

        // The causal convolution of every channel, with the rows of the tokens before.
        let channels = conv_channels(d);
        let mixed = b.g.concat_(vec![v, k, q], 2);
        let before = b.input(&format!("conv{i}"), &[1, d.conv_kernel - 1, channels]);
        let rows = b.g.concat_(vec![before, mixed], 1);
        let name = format!("{m}.conv1d.weight");
        let w = self.ck.floats(&name, &[channels, d.conv_kernel])?;
        let mut sum = None;
        for j in 0..d.conv_kernel {
            let at = w.iter().skip(j).step_by(d.conv_kernel).copied().collect();
            let at = b.values(&format!("{name}.{j}"), at, &[channels]);
            let row = b.g.narrow_(rows, 1, j, t);
            let y = b.g.mul(row, at);
            sum = Some(match sum {
                Some(s) => b.g.add(s, y),
                None => y,
            });
        }
        let h = b.g.silu(sum.context("a convolution without a kernel")?);
        let v = b.g.narrow_(h, 2, 0, n * values);
        let k = b.g.narrow_(h, 2, n * values, n * keys);
        let q = b.g.narrow_(h, 2, n * (values + keys), keys);
        let k = b.unit_heads(k, d.key_dim);
        let q = b.unit_heads(q, d.key_dim);

        // GGUF files have the negative rates, the original has their logarithm.
        let a = format!("{m}.A_log");
        let rates = if self.ck.has(&a) {
            let a = self.ck.floats(&a, &[d.value_heads])?;
            a.iter().map(|a| -a.exp()).collect()
        } else {
            self.ck.floats(&format!("{m}.ssm_a"), &[d.value_heads])?
        };
        let rates = b.values(&format!("{m}.rates"), rates, &[d.value_heads]);
        let bias = b.vector(&format!("{m}.dt_bias"), d.value_heads)?;
        let decay = b.g.add(decay, bias);
        let decay = b.softplus(decay);
        let decay = b.g.mul(decay, rates);
        let write = b.g.sigmoid(write);
        // Without decay and writes a token leaves the state as it is.
        let update = Update {
            keys: k,
            values: v,
            decay: b.g.mul(decay, real),
            write: b.g.mul(write, real),
        };
        let state = b.input(&format!("state{i}"), &state_shape(d));
        let (y, state) = b.delta_product(d, Some(q), &update, state);
        let next = b.next_rows(rows, tail);
        outputs.extend([state, next]);
        if place.size.trace {
            for x in [
                mixed,
                update.keys,
                update.values,
                update.decay,
                update.write,
            ] {
                let x = b.own(x);
                outputs.push(x);
            }
        }

        // The norm runs over the values that share a key, after the output gate.
        let z = b.g.silu(z);
        let y = b.g.mul(y, z);
        let y = b.reshape(y, &[1, t, d.key_heads, values / d.key_heads]);
        let y = b.rms(y, c.eps);
        let y = b.reshape(y, &[1, t, values]);
        let w = b.vector(&format!("{m}.norm.weight"), values)?;
        let y = b.g.mul(y, w);
        b.linear(y, &format!("{m}.out_proj"), c.hidden, false)
    }

    fn dory1_layer(
        &self,
        b: &mut Builder,
        d: &Dory1,
        i: usize,
        x: NodeId,
        place: &Place,
        outputs: &mut Vec<NodeId>,
    ) -> Result<NodeId> {
        let c = self.cfg;
        let p = format!("layers.{i}");
        let m = format!("{p}.mixer");
        let scaled = |b: &mut Builder, name: &str, len: usize, f: &dyn Fn(f64) -> f64| {
            let v = self.ck.floats(name, &[len])?;
            let v = v.iter().map(|v| f(f64::from(*v)) as f32).collect();
            Ok::<_, anyhow::Error>(b.values(name, v, &[len]))
        };
        let x = b.unit(x);
        let h = match c.layers[i] {
            Mixer::Mlp => {
                let s = (c.hidden as f64).sqrt();
                let gate = b.linear(x, &format!("{m}.gate_proj"), c.ff, false)?;
                let by = scaled(b, &format!("{m}.suv_gate"), c.ff, &|v| v * s)?;
                let gate = b.g.mul(gate, by);
                let gate = b.g.silu(gate);
                let up = b.linear(x, &format!("{m}.up_proj"), c.ff, false)?;
                let by = scaled(b, &format!("{m}.suv_up"), c.ff, &|v| v * s)?;
                let up = b.g.mul(up, by);
                let h = b.g.mul(gate, up);
                let h = b.unit(h);
                b.linear(h, &format!("{m}.down_proj"), c.hidden, false)?
            }
            Mixer::Attention { rope, .. } => {
                let (n, dim) = (c.heads * c.head_dim, c.head_dim);
                let [cos, sin] = place.rope[rope].context("rotary positions")?;
                let q = b.linear(x, &format!("{m}.q_proj"), n, false)?;
                let q = b.unit_heads(q, dim);
                let q = b.g.rope_styled(q, cos, sin, dim, RopeStyle::NeoX);
                let s = (dim as f64).sqrt() / d.init_std;
                let by = scaled(b, &format!("{m}.sqk"), n, &|v| (v * s).powi(2))?;
                let q = b.g.mul(q, by);
                let k = b.linear(x, &format!("{m}.k_proj"), c.kv_heads * dim, false)?;
                let k = b.unit_heads(k, dim);
                let k = b.g.rope_styled(k, cos, sin, dim, RopeStyle::NeoX);
                let v = b.linear(x, &format!("{m}.v_proj"), c.kv_heads * dim, false)?;
                let y = self.cached_attention(b, i, [q, k, v], place, outputs)?;
                let gate = b.linear(x, &format!("{m}.g_proj"), n, false)?;
                let s = d.gate_init.sqrt() / d.init_std;
                let by = scaled(b, &format!("{m}.s_gate"), n, &|v| (v * s).powi(2))?;
                let gate = b.g.mul(gate, by);
                let gate = b.g.sigmoid(gate);
                let y = b.g.mul(y, gate);
                let y = b.unit(y);
                b.linear(y, &format!("{m}.o_proj"), c.hidden, false)?
            }
            Mixer::Linear => bail!("Dory 1.0 has no linear attention"),
        };
        let h = b.unit(h);
        let s = d.alpha_init / d.init_std;
        let rate = scaled(b, &format!("{p}.alpha"), c.hidden, &|v| (v * s).abs())?;
        let change = b.g.sub(h, x);
        let change = b.g.mul(rate, change);
        Ok(b.g.add(x, change))
    }

    /// The final norm and the output matrix for `rows` tokens.
    pub fn head(&self, rows: usize) -> Result<CompiledGraph> {
        let c = self.cfg;
        let mut b = Builder::new("dory_head", self.ck);
        let x = b.input("x", &[1, rows, c.hidden]);
        let y = match &c.family {
            Family::Dory2(_) => {
                let x = b.rms_norm(x, "norm_f.weight", c.eps)?;
                let w = if c.tied { "embed_tokens" } else { "lm_head" };
                b.linear(x, w, c.vocab, false)?
            }
            Family::Dory1(d) => {
                let x = b.unit(x);
                let y = b.linear(x, "lm_head", c.vocab, false)?;
                let s = self.ck.floats("lm_head.logit_scale", &[c.vocab])?;
                let s = s
                    .iter()
                    .map(|v| (f64::from(*v) / d.init_std) as f32)
                    .collect();
                let s = b.values("lm_head.logit_scale", s, &[c.vocab]);
                b.g.mul(y, s)
            }
        };
        let y = b.own(y);
        b.compile(self.device, vec![y])
    }

    /// The state and convolution rows of a linear attention layer after some of the tokens of a
    /// block that was run with `trace`: the mask `real` says which.
    pub fn replay(&self, d: &Dory2, t: usize) -> Result<CompiledGraph> {
        let mut b = Builder::new("dory_replay", self.ck);
        let k = d.conv_kernel - 1;
        let real = b.input("real", &[1, t, 1]);
        let tail = b.input("tail", &[k, t + k]);
        let [mixed, keys, values, decay, write] = trace_widths(d);
        let state = b.input("state", &state_shape(d));
        let before = b.input("conv", &[1, k, conv_channels(d)]);
        let mixed = b.input("mixed", &[1, t, mixed]);
        let decay = b.input("decay", &[1, t, decay]);
        let write = b.input("write", &[1, t, write]);
        let update = Update {
            keys: b.input("keys", &[1, t, keys]),
            values: b.input("values", &[1, t, values]),
            decay: b.g.mul(decay, real),
            write: b.g.mul(write, real),
        };
        let (_, state) = b.delta_product(d, None, &update, state);
        let rows = b.g.concat_(vec![before, mixed], 1);
        let next = b.next_rows(rows, tail);
        b.compile(self.device, vec![state, next])
    }

    /// The conditioning vectors for every row of `[rows, 2 · hidden]` embeddings: for the seam
    /// `[1 + gamma, beta, exit gate, input mix]`, then for each conditioned layer
    /// `[1 + gamma, beta, 1 + gate, adapter gate]`.
    pub fn conditioning(&self, d: &Dory2, rows: usize) -> Result<CompiledGraph> {
        let c = self.cfg;
        let n = c.hidden;
        let mut b = Builder::new("dory_conditioning", self.ck);
        let e = b.input("embedding", &[rows, 2 * d.cond_hidden]);
        let h = b.linear(e, "loop_conditioner.mlp.0", d.cond_hidden, true)?;
        let h = b.g.silu(h);
        let h = b.linear(h, "loop_conditioner.mlp.2", d.cond_hidden, true)?;
        let one = b.full(&[1], 1.0);

        let gamma = b.linear(h, "loop_seam.entry_gamma", n, true)?;
        let mut parts = vec![
            b.g.add(gamma, one),
            b.linear(h, "loop_seam.entry_beta", n, true)?,
            b.linear(h, "loop_seam.exit_gate", n, true)?,
        ];
        parts.push(if d.input_mixing {
            b.linear(h, "loop_seam.input_mix", n, true)?
        } else {
            b.full(&[rows, n], 0.0)
        });
        let mut outputs = vec![b.g.concat_(parts, 1)];
        for i in c.blocks[0]..c.layers.len() {
            let l = format!("layers.{i}.loop_conditioning");
            let gamma = b.linear(h, &format!("{l}.gamma_head"), n, true)?;
            let beta = b.linear(h, &format!("{l}.beta_head"), n, true)?;
            let gate = b.linear(h, &format!("{l}.gate_head"), n, true)?;
            let mut parts = vec![b.g.add(gamma, one), beta, b.g.add(gate, one)];
            if d.adapter_rank > 0 {
                parts.push(b.linear(h, &format!("{l}.adapter_gate"), d.adapter_rank, true)?);
            }
            outputs.push(b.g.concat_(parts, 1));
        }
        b.compile(self.device, outputs)
    }
}

impl Builder<'_> {
    /// The rows of `[1, T + kernel - 1, channels]` that the convolution of the next block needs.
    fn next_rows(&mut self, rows: NodeId, tail: NodeId) -> NodeId {
        let d = self.dims(rows);
        let k = self.dims(tail)[0];
        let rows = self.reshape(rows, &d[1..]);
        let next = self.g.mm(tail, rows);
        let next = self.reshape(next, &[1, k, d[2]]);
        self.own(next)
    }
}

/// Channels of the convolution: values, keys and the query.
pub fn conv_channels(d: &Dory2) -> usize {
    d.householder * d.value_heads * d.value_dim + (d.householder + 1) * d.key_heads * d.key_dim
}

pub fn state_shape(d: &Dory2) -> [usize; 4] {
    [1, d.value_heads, d.key_dim, d.value_dim]
}

/// Values per token of each traced tensor, in the order of the outputs.
pub fn trace_widths(d: &Dory2) -> [usize; 5] {
    [
        conv_channels(d),
        d.householder * d.key_heads * d.key_dim,
        d.householder * d.value_heads * d.value_dim,
        d.value_heads,
        d.householder * d.value_heads,
    ]
}
