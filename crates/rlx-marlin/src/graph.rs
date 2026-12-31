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

//! The Dory 2.0 step graph: `rows` new positions against carried state.
//!
//! One forward is input block → `loops` × recurrent block → output block, all
//! unrolled into one graph; the recurrent layers read the same parameters in
//! every loop and keep separate state per loop (`recurrent_kv_cache_mode:
//! per_loop`). The loop conditioning depends only on `(loop, loops)`, so its
//! heads are evaluated on the host and enter as constants.
//!
//! A graph with `rows > 1` takes a right-padded chunk: `valid` marks the real
//! rows. Padding leaves every carried state as it was: decay and write
//! strength are zeroed for the delta rule, and the convolution window is taken
//! at the last real row.
//!
//! The K/V caches (`[K/V heads, capacity, head dim]`) are only read: a graph
//! returns the keys and values of its own rows, `[K/V heads, rows, head dim]`,
//! and the caller writes those into the cache. A step never copies a cache, so
//! what it moves does not depend on the capacity.

use std::collections::HashMap;

use anyhow::{Result, bail};
use rlx_core::weight_loader::{WeightLoader, ggml_type_to_quant_scheme};
use rlx_core::weight_storage::WeightStorage;
use rlx_gguf::GgmlType;
use rlx_ir::infer::GraphExt;
use rlx_ir::{DType, NodeId, Op, Shape};
use rlx_lfm3_audio::graph::Gb;

use crate::config::{Dory2Config, LayerKind, expected_tensors};
use crate::precision::packed_name;

/// Epsilon of the key/query ℓ₂ normalization: `x / √(Σx² + ε)`.
const L2_EPS: f32 = 1e-6;

/// What a compiled graph is specialized on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GraphKey {
    pub rows: usize,
    pub loops: usize,
    /// K/V cache rows.
    pub capacity: usize,
    /// Logits of every row instead of the picked one.
    pub all_logits: bool,
}

/// A graph parameter holding a checkpoint matrix: its transpose `[in, out]`
/// as `dtype`, or with `block` set its rows as packed blocks.
pub(crate) struct Matrix {
    /// The checkpoint tensor.
    pub name: String,
    /// The parameter; packed ones have their own name, as executables of one
    /// checkpoint share parameters by name.
    pub param: String,
    pub dtype: DType,
    pub block: Option<GgmlType>,
}

/// Picks the block type of a matrix from its name and row length.
pub(crate) type Packing<'a> = &'a dyn Fn(&str, usize) -> Option<GgmlType>;

/// A carried tensor: input name and element count, in graph output order
/// (after the logits).
pub(crate) type StateList = Vec<(String, usize)>;

/// A delta state as the graph with `rows` rows takes it.
///
/// Kept as `[key heads, key dim, value heads per key head, value dim]`, which
/// one-row graphs read; padded chunks scan with [`Op::GatedDeltaNet`], whose
/// state is square per value head: `[value heads, key dim, key dim]`.
pub(crate) fn gdp_to_graph(c: &Dory2Config, rows: usize, s: &[f32]) -> Vec<f32> {
    if rows == 1 {
        return s.to_vec();
    }
    let mut out = vec![0f32; c.gdp_value_heads * c.gdp_key_dim * c.gdp_key_dim];
    for (at, square) in gdp_rows(c) {
        out[square..][..c.gdp_value_dim].copy_from_slice(&s[at..][..c.gdp_value_dim]);
    }
    out
}

/// The inverse of [`gdp_to_graph`].
pub(crate) fn gdp_from_graph(c: &Dory2Config, rows: usize, s: &[f32]) -> Vec<f32> {
    if rows == 1 {
        return s.to_vec();
    }
    let mut out = vec![0f32; c.gdp_value_heads * c.gdp_key_dim * c.gdp_value_dim];
    for (at, square) in gdp_rows(c) {
        out[at..][..c.gdp_value_dim].copy_from_slice(&s[square..][..c.gdp_value_dim]);
    }
    out
}

/// Offsets of every state row in the kept and in the square layout.
fn gdp_rows(c: &Dory2Config) -> impl Iterator<Item = (usize, usize)> {
    let (vh, kd, vd) = (c.gdp_value_heads, c.gdp_key_dim, c.gdp_value_dim);
    let rep = vh / c.gdp_key_heads;
    (0..vh).flat_map(move |h| {
        (0..kd).map(move |i| {
            let at = ((h / rep * kd + i) * rep + h % rep) * vd;
            (at, (h * kd + i) * kd)
        })
    })
}

/// The carried tensors of a model run with `loops` loops.
pub(crate) fn state_list(c: &Dory2Config, loops: usize, capacity: usize) -> StateList {
    let gdp = c.key_width() * c.gdp_value_heads / c.gdp_key_heads * c.gdp_value_dim;
    let mut out = Vec::new();
    let last = c.n_input + c.n_recurrent;
    let mut run = |range: std::ops::Range<usize>, lp: usize| {
        for l in range {
            match c.layers[l] {
                LayerKind::Gdp => {
                    out.push((
                        format!("conv.{l}.{lp}"),
                        (c.conv_kernel - 1) * c.conv_width(),
                    ));
                    out.push((format!("gdp.{l}.{lp}"), gdp));
                }
                LayerKind::Attention => {
                    out.push((format!("k.{l}.{lp}"), capacity * c.kv_width()));
                    out.push((format!("v.{l}.{lp}"), capacity * c.kv_width()));
                }
                LayerKind::Mlp => {}
            }
        }
    };
    run(0..c.n_input, 0);
    for lp in 0..loops {
        run(c.n_input..last, lp);
    }
    run(last..c.layers.len(), 0);
    out
}

struct Builder<'a, 'w> {
    gb: &'a mut Gb<'w>,
    c: &'a Dory2Config,
    storage: WeightStorage,
    packing: Packing<'a>,
    key: GraphKey,
    /// Matrices to upload after compiling.
    matrices: Vec<Matrix>,
    /// Weights already registered: the recurrent block reads them every loop.
    weights: HashMap<String, NodeId>,
    /// Host copies of the conditioning heads (`weight`, `bias`).
    heads: HashMap<String, (Vec<f32>, Vec<f32>)>,
    valid: Option<NodeId>,
    conv_pick: Option<NodeId>,
    shapes: HashMap<String, Vec<usize>>,
    key_bias: NodeId,
    state: Vec<NodeId>,
}

/// Build the graph for `key` into `gb`. Outputs: logits, then for every tensor
/// of [`state_list`] its next value, or for a K/V cache its new rows. The weight matrices are declared only;
/// the caller uploads the returned list.
pub(crate) fn build(
    gb: &mut Gb,
    c: &Dory2Config,
    storage: WeightStorage,
    packing: Packing,
    key: GraphKey,
) -> Result<Vec<Matrix>> {
    let (rows, cap) = (key.rows, key.capacity);
    let x = gb.input("x", &[rows, c.hidden]);
    let padded = rows > 1;
    let key_bias = gb.input("key_bias", &[rows, cap + rows]);
    let valid = padded.then(|| gb.input("valid", &[rows, 1]));
    let taps = c.conv_kernel - 1;
    let conv_pick = padded.then(|| gb.input("conv_pick", &[taps, taps + rows]));
    let row_pick = (padded && !key.all_logits).then(|| gb.input("row_pick", &[1, rows]));

    let conds = conditions(&mut *gb.w, c, key.loops)?;
    let mut b = Builder {
        gb,
        c,
        storage,
        packing,
        key,
        matrices: Vec::new(),
        weights: HashMap::new(),
        heads: HashMap::new(),
        valid,
        conv_pick,
        shapes: expected_tensors(c).into_iter().collect(),
        key_bias,
        state: Vec::new(),
    };
    let last = c.n_input + c.n_recurrent;
    let mut h = x;
    for l in 0..c.n_input {
        h = b.layer(h, l, 0, None)?;
    }
    let input_h = h;
    let mut state = h;
    for (lp, cond) in conds[..key.loops].iter().enumerate() {
        let entry = b.gb.g.add(state, input_h);
        let mut x = if lp == 0 {
            entry
        } else {
            b.seam_entry(entry, input_h, cond, lp)?
        };
        for l in c.n_input..last {
            x = b.layer(x, l, lp, Some((cond, lp)))?;
        }
        state = b.seam_exit(state, x, entry, cond, lp)?;
    }
    h = state;
    for l in last..c.layers.len() {
        h = b.layer(h, l, 0, Some((&conds[key.loops], key.loops)))?;
    }
    h = b.rms(h, "model.norm_f.weight")?;
    if let Some(pick) = row_pick {
        h = b.gb.g.mm(pick, h);
    }
    let logits = b.linear(h, "lm_head.weight")?;
    let mut outs = vec![logits];
    outs.extend(b.state);
    let matrices = b.matrices;
    gb.g.set_outputs(outs);
    Ok(matrices)
}

/// Row `t < loops` conditions loop `t`, row `loops` the output block.
fn conditions(w: &mut dyn WeightLoader, c: &Dory2Config, loops: usize) -> Result<Vec<Vec<f32>>> {
    let (w0, _) = w.take("model.loop_conditioner.mlp.0.weight")?;
    let (b0, _) = w.take("model.loop_conditioner.mlp.0.bias")?;
    let (w2, _) = w.take("model.loop_conditioner.mlp.2.weight")?;
    let (b2, _) = w.take("model.loop_conditioner.mlp.2.bias")?;
    let budget = loops.min(c.max_loops) as f64 / c.max_loops as f64;
    Ok((0..=loops)
        .map(|t| {
            let progress = ((t + 1) as f64 / loops as f64).min(1.0);
            let mut e = sinusoidal(progress, c.cond_dim);
            e.extend(sinusoidal(budget, c.cond_dim));
            let hidden: Vec<f32> = affine(&w0, &b0, &e)
                .into_iter()
                .map(|x| x / (1.0 + (-x).exp()))
                .collect();
            affine(&w2, &b2, &hidden)
        })
        .collect())
}

/// `[cos(100·v·f), sin(100·v·f)]` with `f_i = 100^(−i / (dim/2))`.
fn sinusoidal(v: f64, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let args: Vec<f64> = (0..half)
        .map(|i| 100.0 * v * (-(100f64.ln()) * i as f64 / half as f64).exp())
        .collect();
    args.iter()
        .map(|a| a.cos())
        .chain(args.iter().map(|a| a.sin()))
        .map(|x| x as f32)
        .collect()
}

/// `W x + b` on the host, `W` row-major `[b.len(), x.len()]`.
fn affine(w: &[f32], b: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len())
        .zip(b)
        .map(|(row, &b)| {
            let s: f64 = row.iter().zip(x).map(|(&a, &x)| a as f64 * x as f64).sum();
            (s + b as f64) as f32
        })
        .collect()
}

impl Builder<'_, '_> {
    /// `x @ Wᵀ` for the `[out, in]` tensor at `key`.
    fn linear(&mut self, x: NodeId, key: &str) -> Result<NodeId> {
        let Some(&[n_out, n_in]) = self.shapes.get(key).map(|s| s.as_slice()) else {
            bail!("dory2: {key} is not a matrix of this configuration");
        };
        if let Some(block) = (self.packing)(key, n_in) {
            return self.packed_linear(x, key, block, n_in, n_out);
        }
        let w = match self.weights.get(key) {
            Some(&w) => w,
            None => {
                let dtype = match self.storage.resolve(self.gb.w.stored_dtype(key)) {
                    d @ (DType::F16 | DType::BF16) => d,
                    _ => DType::F32,
                };
                let w = self.gb.g.param(key, Shape::new(&[n_in, n_out], dtype));
                self.matrices.push(Matrix {
                    name: key.to_string(),
                    param: key.to_string(),
                    dtype,
                    block: None,
                });
                self.weights.insert(key.to_string(), w);
                w
            }
        };
        Ok(self.gb.g.mm(x, w))
    }

    /// [`Self::linear`] on a weight held as blocks.
    fn packed_linear(
        &mut self,
        x: NodeId,
        key: &str,
        block: GgmlType,
        n_in: usize,
        n_out: usize,
    ) -> Result<NodeId> {
        let (Some(scheme), Some(row)) = (
            ggml_type_to_quant_scheme(block),
            rlx_gguf::bytes_for_public(block, n_in),
        ) else {
            bail!("dory2: {key} cannot be held as {block:?}");
        };
        let w = match self.weights.get(key) {
            Some(&w) => w,
            None => {
                let param = packed_name(key, block);
                let w = self
                    .gb
                    .g
                    .param(&param, Shape::new(&[n_out * row], DType::U8));
                self.matrices.push(Matrix {
                    name: key.to_string(),
                    param,
                    dtype: DType::U8,
                    block: Some(block),
                });
                self.weights.insert(key.to_string(), w);
                w
            }
        };
        let rows = self.gb.g.node(x).shape.dim(0).unwrap_static();
        Ok(self.gb.g.add_node(
            Op::DequantMatMul { scheme },
            vec![x, w],
            Shape::new(&[rows, n_out], DType::F32),
        ))
    }

    /// The 1-D tensor at `key`, mapped by `f`, as a `[1, n]` parameter.
    fn row(&mut self, key: &str, f: impl Fn(f32) -> f32) -> Result<NodeId> {
        if let Some(&n) = self.weights.get(key) {
            return Ok(n);
        }
        let (data, _) = self.gb.take(key)?;
        let n = data.len();
        let id = self
            .gb
            .constant(key, data.into_iter().map(f).collect(), &[1, n]);
        self.weights.insert(key.to_string(), id);
        Ok(id)
    }

    fn rms(&mut self, x: NodeId, key: &str) -> Result<NodeId> {
        let gain = match self.weights.get(key) {
            Some(&g) => g,
            None => {
                let (data, _) = self.gb.take(key)?;
                let n = data.len();
                let g = self.gb.constant(key, data, &[n]);
                self.weights.insert(key.to_string(), g);
                g
            }
        };
        let n = self.c.hidden;
        let beta = self
            .gb
            .shared(&format!("dory2.zero.{n}"), &[n], || vec![0.0; n]);
        Ok(self.gb.g.rms_norm(x, gain, beta, self.c.eps))
    }

    fn scalar(&mut self, v: f32) -> NodeId {
        self.gb
            .shared(&format!("dory2.scalar.{v}"), &[1], || vec![v])
    }

    /// `add + head(cond)` as a `[1, n]` constant. `slot` tells the conditions
    /// of one graph apart; the loop count is in the name because executables
    /// compiled for one checkpoint share parameters by name.
    fn head(&mut self, name: &str, cond: &[f32], slot: usize, add: f32) -> Result<NodeId> {
        if !self.heads.contains_key(name) {
            let (w, _) = self.gb.take(&format!("{name}.weight"))?;
            let (b, _) = self.gb.take(&format!("{name}.bias"))?;
            self.heads.insert(name.to_string(), (w, b));
        }
        let (w, b) = &self.heads[name];
        let v: Vec<f32> = affine(w, b, cond).into_iter().map(|x| x + add).collect();
        let n = v.len();
        let id = format!("{name}#{}.{slot}", self.key.loops);
        Ok(self.gb.constant(&id, v, &[1, n]))
    }

    /// Input of a loop after the first.
    fn seam_entry(
        &mut self,
        entry: NodeId,
        input_h: NodeId,
        cond: &[f32],
        lp: usize,
    ) -> Result<NodeId> {
        let gamma = self.head("model.loop_seam.entry_gamma", cond, lp, 1.0)?;
        let beta = self.head("model.loop_seam.entry_beta", cond, lp, 0.0)?;
        let n = self.rms(entry, "model.loop_seam.entry_norm.weight")?;
        let y = self.gb.g.mul(n, gamma);
        let y = self.gb.g.add(y, beta);
        if !self.c.input_mixing {
            return Ok(y);
        }
        let mix = self.head("model.loop_seam.input_mix", cond, lp, 0.0)?;
        let m = self.gb.g.mul(input_h, mix);
        Ok(self.gb.g.add(y, m))
    }

    /// `state + exit · σ(W entry + b) · softplus(α) · (x − state)`.
    fn seam_exit(
        &mut self,
        state: NodeId,
        x: NodeId,
        entry: NodeId,
        cond: &[f32],
        lp: usize,
    ) -> Result<NodeId> {
        let open = if lp == 0 { 1.0 } else { 0.0 };
        let exit = self.head("model.loop_seam.exit_gate", cond, lp, open)?;
        let p = self.linear(entry, "model.state_update.proj.weight")?;
        let bias = self.row("model.state_update.proj.bias", |v| v)?;
        let p = self.gb.g.add(p, bias);
        let s = self.gb.g.sigmoid(p);
        let alpha = self.row("model.state_update.base_alpha_raw", |v| {
            (v as f64).exp().ln_1p() as f32
        })?;
        let step = self.gb.g.mul(s, alpha);
        let step = self.gb.g.mul(step, exit);
        let d = self.gb.g.sub(x, state);
        let d = self.gb.g.mul(step, d);
        Ok(self.gb.g.add(state, d))
    }

    /// One pre-norm residual layer; `cond` from the recurrent block on.
    fn layer(
        &mut self,
        x: NodeId,
        l: usize,
        lp: usize,
        cond: Option<(&Vec<f32>, usize)>,
    ) -> Result<NodeId> {
        let p = format!("model.layers.{l}.");
        let mut h = self.rms(x, &format!("{p}norm.weight"))?;
        let mut gate = None;
        if let Some((cond, slot)) = cond {
            let q = format!("{p}loop_conditioning.");
            let gamma = self.head(&format!("{q}gamma_head"), cond, slot, 1.0)?;
            let beta = self.head(&format!("{q}beta_head"), cond, slot, 0.0)?;
            h = self.gb.g.mul(h, gamma);
            h = self.gb.g.add(h, beta);
            if self.c.adapter_rank > 0 {
                let ag = self.head(&format!("{q}adapter_gate"), cond, slot, 0.0)?;
                let d = self.linear(h, &format!("{q}down_proj.weight"))?;
                let d = self.gb.g.mul(d, ag);
                let u = self.linear(d, &format!("{q}up_proj.weight"))?;
                h = self.gb.g.add(h, u);
            }
            gate = Some(self.head(&format!("{q}gate_head"), cond, slot, 1.0)?);
        }
        let mixer = format!("{p}mixer.");
        let mut y = match self.c.layers[l] {
            LayerKind::Gdp => self.gdp(h, &mixer, l, lp)?,
            LayerKind::Attention => self.attention(h, &mixer, l, lp)?,
            LayerKind::Mlp => {
                let u = self.linear(h, &format!("{mixer}up_proj.weight"))?;
                let u = self.gb.g.relu(u);
                let u = self.gb.g.mul(u, u);
                self.linear(u, &format!("{mixer}down_proj.weight"))?
            }
        };
        if let Some(g) = gate {
            y = self.gb.g.mul(y, g);
        }
        Ok(self.gb.g.add(x, y))
    }

    /// Causal grouped-query attention over [cache ‖ new rows], no positions.
    fn attention(&mut self, x: NodeId, p: &str, l: usize, lp: usize) -> Result<NodeId> {
        let c = self.c;
        let cap = self.key.capacity;
        let (r, k) = (self.key.rows as i64, cap as i64);
        let (nh, nkv, hd) = (c.heads as i64, c.kv_heads as i64, c.head_dim as i64);
        let per = nh / nkv * r;
        let q = self.linear(x, &format!("{p}q_proj.weight"))?;
        let (mut past, mut new) = (Vec::with_capacity(2), Vec::with_capacity(2));
        for tag in ["k", "v"] {
            let y = self.linear(x, &format!("{p}{tag}_proj.weight"))?;
            let g = &mut self.gb.g;
            let y = g.reshape_(y, vec![r, nkv, hd]);
            let y = g.transpose_(y, vec![1, 0, 2]);
            self.state.push(y);
            new.push(y);
            past.push(
                self.gb
                    .input(&format!("{tag}.{l}.{lp}"), &[c.kv_heads, cap, c.head_dim]),
            );
        }
        let scale = self.scalar((c.head_dim as f32).powf(-0.5));
        let g = &mut self.gb.g;
        let q = g.reshape_(q, vec![r, nh, hd]);
        let q = g.transpose_(q, vec![1, 0, 2]);
        let q = g.reshape_(q, vec![nkv, per, hd]);
        // `K qᵀ`, so that the small side is transposed and the cache is not.
        let qt = g.transpose_(q, vec![0, 2, 1]);
        let mut scores = Vec::with_capacity(2);
        for keys in [past[0], new[0]] {
            let s = g.mm(keys, qt);
            scores.push(g.transpose_(s, vec![0, 2, 1]));
        }
        let s = g.concat_(scores, 2);
        let s = g.mul(s, scale);
        let s = g.reshape_(s, vec![nh, r, k + r]);
        let s = g.add(s, self.key_bias);
        let s = g.sm(s, -1);
        let s = g.reshape_(s, vec![nkv, per, k + r]);
        let from_past = g.narrow_(s, 2, 0, cap);
        let from_past = g.mm(from_past, past[1]);
        let from_new = g.narrow_(s, 2, cap, self.key.rows);
        let from_new = g.mm(from_new, new[1]);
        let o = g.add(from_past, from_new);
        let o = g.reshape_(o, vec![nh, r, hd]);
        let o = g.transpose_(o, vec![1, 0, 2]);
        let o = g.reshape_(o, vec![r, nh * hd]);
        self.linear(o, &format!("{p}o_proj.weight"))
    }

    /// Gated delta product: `m` delta-rule updates per token.
    fn gdp(&mut self, x: NodeId, p: &str, l: usize, lp: usize) -> Result<NodeId> {
        let c = self.c;
        let rows = self.key.rows;
        let m = c.householder;
        let kh = c.gdp_key_heads;
        let (vw, kw, cw) = (c.value_width(), c.key_width(), c.conv_width());
        let taps = c.conv_kernel - 1;

        let z = self.linear(x, &format!("{p}z_proj.weight"))?;
        let v = self.linear(x, &format!("{p}v_proj.weight"))?;
        let k = self.linear(x, &format!("{p}k_proj.weight"))?;
        let q = self.linear(x, &format!("{p}q_proj.weight"))?;
        let b = self.linear(x, &format!("{p}b_proj.weight"))?;
        let a = self.linear(x, &format!("{p}a_proj.weight"))?;

        // Causal depthwise convolution + SiLU over [previous inputs ‖ inputs].
        let mixed = self.gb.g.concat_(vec![v, k, q], 1);
        let past = self.gb.input(&format!("conv.{l}.{lp}"), &[taps, cw]);
        let window = self.gb.g.concat_(vec![past, mixed], 0);
        let next = match self.conv_pick {
            Some(pick) => self.gb.g.mm(pick, window),
            None => self.gb.g.narrow_(window, 0, rows, taps),
        };
        self.state.push(next);
        let wkey = format!("{p}conv1d.weight");
        if !self.weights.contains_key(&format!("{wkey}#0")) {
            let (w, shape) = self.gb.take(&wkey)?;
            if shape != [cw, 1, taps + 1] {
                bail!("{wkey}: shape {shape:?}");
            }
            for t in 0..=taps {
                let col = w.iter().skip(t).step_by(taps + 1).copied().collect();
                let name = format!("{wkey}#{t}");
                let id = self.gb.constant(&name, col, &[1, cw]);
                self.weights.insert(name, id);
            }
        }
        let mut conv = None;
        for t in 0..=taps {
            let w = self.weights[&format!("{wkey}#{t}")];
            let s = self.gb.g.narrow_(window, 0, t, rows);
            let s = self.gb.g.mul(s, w);
            conv = Some(match conv {
                Some(acc) => self.gb.g.add(acc, s),
                None => s,
            });
        }
        let conv = self.gb.g.silu(conv.expect("the convolution has taps"));

        let v = self.gb.g.narrow_(conv, 1, 0, m * vw);
        let k = self.gb.g.narrow_(conv, 1, m * vw, m * kw);
        let k = self.unit_heads(k, rows * m);
        let q = self.gb.g.narrow_(conv, 1, m * (vw + kw), kw);
        let q = self.unit_heads(q, rows);

        // Log-decay −exp(A)·softplus(a + dt), write strengths σ(b).
        let dt = self.row(&format!("{p}dt_bias"), |v| v)?;
        let decay = self.row(&format!("{p}A_log"), |v| -(v as f64).exp() as f32)?;
        let a = self.gb.g.add(a, dt);
        let sp = self.softplus(a);
        let g = self.gb.g.mul(sp, decay);
        let beta = self.gb.g.sigmoid(b);
        let state = format!("gdp.{l}.{lp}");
        let o = if self.key.rows == 1 {
            self.delta_step(q, k, v, g, beta, &state)
        } else {
            self.delta_scan(q, k, v, g, beta, &state)
        };

        // Gated RMSNorm, one group per key head.
        let z = self.gb.g.silu(z);
        let o = self.gb.g.mul(o, z);
        let group = vw / kh;
        let o = self
            .gb
            .g
            .reshape_(o, vec![(rows * kh) as i64, group as i64]);
        let o = self.gb.rms_unit(o, group, c.eps);
        let o = self.gb.g.reshape_(o, vec![rows as i64, vw as i64]);
        let gain = self.row(&format!("{p}norm.weight"), |v| v)?;
        let o = self.gb.g.mul(o, gain);
        self.linear(o, &format!("{p}out_proj.weight"))
    }

    fn zeros(&mut self, shape: &[usize]) -> NodeId {
        let n = shape.iter().product();
        self.gb
            .shared(&format!("dory2.zeros.{shape:?}"), shape, || vec![0.0; n])
    }

    /// `log(1 + eˣ)`, written to stay finite for large `x`.
    fn softplus(&mut self, x: NodeId) -> NodeId {
        let one = self.scalar(1.0);
        let g = &mut self.gb.g;
        let n = g.abs(x);
        let n = g.neg(n);
        let e = g.exp(n);
        let e = g.add(e, one);
        let e = g.log(e);
        let r = g.relu(x);
        g.add(r, e)
    }

    /// `x: [n, key heads · key dim]` ℓ₂-normalized per head.
    fn unit_heads(&mut self, x: NodeId, n: usize) -> NodeId {
        let (kh, kd) = (self.c.gdp_key_heads, self.c.gdp_key_dim);
        let x = self.gb.g.reshape_(x, vec![(n * kh) as i64, kd as i64]);
        // rms(x; ε/d) = x·√d / √(Σx² + ε).
        let x = self.gb.rms_unit(x, kd, L2_EPS / kd as f32);
        let s = self.scalar((kd as f32).powf(-0.5));
        self.gb.g.mul(x, s)
    }

    /// One token. The value heads of a key head see the same keys, so they
    /// sit side by side in one state matrix `S` per key head, and the `m`
    /// updates `d_s = β_s (v_s − Sᵀk_s)`, `S += k_s d_sᵀ` go against the
    /// decayed state in one product:
    ///
    /// `d_s = β_s (v_s − S₀ᵀk_s − Σ_{r<s} (k_s·k_r) d_r)`,  `S = S₀ + Kᵀ D`.
    fn delta_step(
        &mut self,
        q: NodeId,
        k: NodeId,
        v: NodeId,
        g: NodeId,
        beta: NodeId,
        state: &str,
    ) -> NodeId {
        let c = self.c;
        let m = c.householder;
        let (kh, kd, vd) = (c.gdp_key_heads, c.gdp_key_dim, c.gdp_value_dim);
        let rep = c.gdp_value_heads / kh;
        let s = self.gb.input(state, &[kh, kd, rep, vd]);
        let scale = self.scalar((kd as f32).powf(-0.5));
        let (n_kh, n_kd, n_rep, n_vd) = (kh as i64, kd as i64, rep as i64, vd as i64);
        let (n_m, wide) = (m as i64, n_rep * n_vd);
        let gr = &mut self.gb.g;
        let g = gr.exp(g);
        let g = gr.reshape_(g, vec![n_kh, 1, n_rep, 1]);
        let s = gr.mul(s, g);
        let s = gr.reshape_(s, vec![n_kh, n_kd, wide]);
        let k = gr.reshape_(k, vec![n_m, n_kh, n_kd]);
        let k = gr.transpose_(k, vec![1, 0, 2]);
        let kt = gr.transpose_(k, vec![0, 2, 1]);
        let v = gr.reshape_(v, vec![n_m, n_kh, wide]);
        let v = gr.transpose_(v, vec![1, 0, 2]);
        let beta = gr.reshape_(beta, vec![n_m, n_kh, n_rep]);
        let beta = gr.transpose_(beta, vec![1, 0, 2]);
        let beta = gr.reshape_(beta, vec![n_kh, n_m, n_rep, 1]);
        let read = gr.mm(k, s);
        let err = gr.sub(v, read);
        let err = gr.reshape_(err, vec![n_kh, n_m, n_rep, n_vd]);
        let mut writes: Vec<NodeId> = Vec::with_capacity(m);
        let gram = (m > 1).then(|| gr.mm(k, kt));
        for i in 0..m {
            let mut e = gr.narrow_(err, 1, i, 1);
            for (j, &d) in writes.iter().enumerate() {
                let w = gr.narrow_(gram.expect("m > 1"), 1, i, 1);
                let w = gr.narrow_(w, 2, j, 1);
                let w = gr.reshape_(w, vec![n_kh, 1, 1, 1]);
                let w = gr.mul(d, w);
                e = gr.sub(e, w);
            }
            let b = gr.narrow_(beta, 1, i, 1);
            writes.push(gr.mul(e, b));
        }
        let d = if m > 1 {
            gr.concat_(writes, 1)
        } else {
            writes[0]
        };
        let d = gr.reshape_(d, vec![n_kh, n_m, wide]);
        let d = gr.mm(kt, d);
        let s = gr.add(s, d);
        let q = gr.reshape_(q, vec![n_kh, 1, n_kd]);
        let y = gr.mm(q, s);
        let next = gr.reshape_(s, vec![n_kh, n_kd, n_rep, n_vd]);
        let y = gr.reshape_(y, vec![1, c.value_width() as i64]);
        let y = gr.mul(y, scale);
        self.state.push(next);
        y
    }

    /// A padded chunk, as [`Op::GatedDeltaNet`] over a virtual sequence of
    /// `m` steps per token: the decay sits on a token's first step and its
    /// output is read at the last. The op's state is square, so value heads
    /// narrower than the key heads are zero-padded and cut back afterwards.
    fn delta_scan(
        &mut self,
        q: NodeId,
        k: NodeId,
        v: NodeId,
        g: NodeId,
        beta: NodeId,
        state: &str,
    ) -> NodeId {
        let c = self.c;
        let rows = self.key.rows;
        let (m, vh, vd, kd) = (
            c.householder,
            c.gdp_value_heads,
            c.gdp_value_dim,
            c.gdp_key_dim,
        );
        let steps = rows * m;
        let (s, h) = (steps as i64, vh as i64);
        let mut v = self.gb.g.reshape_(v, vec![1, s, h, vd as i64]);
        if vd < kd {
            let pad = self.zeros(&[1, steps, vh, kd - vd]);
            v = self.gb.g.concat_(vec![v, pad], 3);
        }
        // Every value head gets its key head's key and query.
        let rep = vh / c.gdp_key_heads;
        let k = self.gb.g.concat_(vec![k; rep], 1);
        let k = self.gb.g.reshape_(k, vec![1, s, h, kd as i64]);
        let q = self.gb.g.concat_(vec![q; rep], 1);
        let q = self.last_step(q, vh * kd);
        let q = self.gb.g.reshape_(q, vec![1, s, h, kd as i64]);

        let valid = self.valid.expect("chunks carry a row mask");
        let mut g = self.gb.g.mul(g, valid);
        let beta = self.gb.g.mul(beta, valid);
        if m > 1 {
            let z = self.zeros(&[rows, (m - 1) * vh]);
            g = self.gb.g.concat_(vec![g, z], 1);
        }
        let g = self.gb.g.reshape_(g, vec![1, s, h]);
        let beta = self.gb.g.reshape_(beta, vec![1, s, h]);

        let state = self.gb.input(state, &[1, vh, kd, kd]);
        let y = self.gb.g.add_node(
            Op::GatedDeltaNet {
                state_size: kd,
                carry_state: true,
                gate_per_channel: false,
            },
            vec![q, k, v, g, beta, state],
            Shape::new(&[1, steps, vh, kd], DType::F32),
        );
        // The op updates `state` in place; read it back through a node that
        // depends on `y`, so the copy is ordered after the scan everywhere.
        let (zero, one) = (self.scalar(0.0), self.scalar(1.0));
        let mut last = self.gb.g.narrow_(y, 1, steps - 1, 1);
        last = self.gb.g.narrow_(last, 2, vh - 1, 1);
        last = self.gb.g.narrow_(last, 3, kd - 1, 1);
        let dep = self.gb.g.mul(last, zero);
        let dep = self.gb.g.add(one, dep);
        let next = self.gb.g.mul(state, dep);
        self.state.push(next);

        let g = &mut self.gb.g;
        let mut o = g.reshape_(y, vec![rows as i64, m as i64, h, kd as i64]);
        if m > 1 {
            o = g.narrow_(o, 1, m - 1, 1);
        }
        if vd < kd {
            o = g.narrow_(o, 3, 0, vd);
        }
        g.reshape_(o, vec![rows as i64, c.value_width() as i64])
    }

    /// `x: [rows, w]` placed on the last of each token's `m` steps, zeros on
    /// the others: `[rows, m·w]`. `x` may have any shape of that size.
    fn last_step(&mut self, x: NodeId, w: usize) -> NodeId {
        let (rows, m) = (self.key.rows, self.c.householder);
        let x = self.gb.g.reshape_(x, vec![rows as i64, w as i64]);
        if m == 1 {
            return x;
        }
        let z = self.zeros(&[rows, (m - 1) * w]);
        self.gb.g.concat_(vec![z, x], 1)
    }
}
