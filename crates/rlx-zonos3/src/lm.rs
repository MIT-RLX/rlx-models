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

//! The language model: a row of codes and a text token to the next row's logits.
//!
//! Most layers are gated DeltaNets with a fixed-size state, every few layers there is one with
//! attention over all earlier rows, and each sublayer reads a learned mix of the outputs of all
//! before it ("attention residuals").
//!
//! The network is cut at the attention layers. The segments between them hold the weights and
//! have fixed shapes; the attention itself has no weights, so only that small graph is compiled
//! again as the cache grows. A segment runs for one row or, to read a prompt, for
//! [`PREFILL`] rows at once.

use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result, bail};
use rlx_ir::infer::GraphExt;
use rlx_ir::{DType, NodeId, Op, Shape};
use rlx_runtime::{CompiledGraph, Device, with_param_sharing_scope};

use crate::config::LmConfig;
use crate::graph::{Builder, MASKED, Table, rope_tables, run};
use crate::weights::Weights;

/// Prompt rows read at once. One at a time in wasm32, where a second set of graphs would hold a
/// second copy of the weights.
pub const PREFILL: usize = if cfg!(target_arch = "wasm32") { 1 } else { 32 };
/// The fewest cache rows an attention graph is compiled for.
const MIN_CAPACITY: usize = 512;
/// The epsilon in the norms of queries and keys, in both kinds of layer.
const QK_EPS: f32 = 1e-6;
/// The epsilon of the norm after a gated DeltaNet.
const GDN_NORM_EPS: f32 = 1e-5;

/// What the model remembers of the rows it has read.
#[derive(Debug, Clone, Default)]
pub struct Cache {
    /// Rows read.
    pub position: usize,
    /// Keys and values of each attention layer.
    kv: Vec<[Vec<f32>; 2]>,
    /// State and convolution history of each recurrent layer.
    recurrent: Vec<[Vec<f32>; 2]>,
}

/// A prompt or a step's input, embedded: `[rows, dim]`.
pub type Rows = Vec<f32>;

/// The layers a segment covers, and what is around them.
#[derive(Debug, Clone, Copy)]
struct Segment {
    /// The attention layer whose output comes in, unless this is the first segment.
    from: Option<usize>,
    /// The attention layer this ends before, or none at the end of the network.
    to: Option<usize>,
}

impl Segment {
    fn all(cfg: &LmConfig) -> Vec<Self> {
        let mut out = Vec::new();
        let mut from = None;
        for layer in (0..cfg.n_layers).filter(|&l| !cfg.uses_gdn(l)) {
            out.push(Self {
                from,
                to: Some(layer),
            });
            from = Some(layer);
        }
        out.push(Self { from, to: None });
        out
    }

    /// The recurrent layers inside.
    fn recurrent(self, cfg: &LmConfig) -> std::ops::Range<usize> {
        self.from.map_or(0, |l| l + 1)..self.to.unwrap_or(cfg.n_layers)
    }
}

/// The segments for one number of rows.
struct Segments {
    rows: usize,
    graphs: Vec<CompiledGraph>,
}

/// The attention for a number of rows over a cache of some capacity.
struct Attention {
    rows: usize,
    capacity: usize,
    graph: CompiledGraph,
}

pub struct Lm {
    cfg: LmConfig,
    device: Device,
    segments: Vec<Segment>,
    step: Segments,
    prefill: Option<Segments>,
    head: CompiledGraph,
    attention: Vec<Attention>,
    text: Table,
    audio: Vec<Table>,
    conditions: Vec<Table>,
    speaker_weight: Vec<f32>,
    speaker_bias: Vec<f32>,
}

impl Lm {
    pub fn new(cfg: &LmConfig, w: &Weights, device: Device) -> Result<Self> {
        static MODELS: AtomicUsize = AtomicUsize::new(0);
        let d = cfg.dim;
        let table = |name: &str, rows: usize| Table::new(w.get(name, &[rows, d])?);
        let audio = (0..cfg.n_codebooks)
            .map(|i| table(&format!("audio_embd.{i}"), cfg.audio_vocab()))
            .collect::<Result<_>>()?;
        let conditions = (cfg.conditions.iter().enumerate())
            .map(|(i, c)| table(&format!("cond_embd.{i}"), c.buckets + 1))
            .collect::<Result<_>>()?;
        let segments = Segment::all(cfg);
        let compile = |rows: usize| -> Result<Segments> {
            let graphs = (segments.iter())
                .map(|s| segment(cfg, w, *s, rows)?.compile(device))
                .collect::<Result<_>>()?;
            Ok(Segments { rows, graphs })
        };
        // Graphs of one scope share the pages of equal weights, where the system can.
        let scope = format!("zonos3-{}", MODELS.fetch_add(1, Ordering::Relaxed));
        let (step, prefill) = with_param_sharing_scope(&scope, || -> Result<_> {
            let step = compile(1)?;
            let prefill = (PREFILL > 1).then(|| compile(PREFILL)).transpose()?;
            Ok((step, prefill))
        })?;
        Ok(Self {
            step,
            prefill,
            head: head(cfg, w)?.compile(device)?,
            attention: Vec::new(),
            text: table("text_embd", cfg.text_rows)?,
            audio,
            conditions,
            speaker_weight: w.f32("speaker_proj.weight", &[d, cfg.speaker_embedding_dim])?,
            speaker_bias: w.f32("speaker_proj.bias", &[d])?,
            segments,
            device,
            cfg: cfg.clone(),
        })
    }

    pub fn new_cache(&self) -> Cache {
        let cfg = &self.cfg;
        let global = (0..cfg.n_layers).filter(|&l| !cfg.uses_gdn(l)).count();
        let state = cfg.gdn_heads * cfg.gdn_head_dim * cfg.gdn_head_dim;
        let history = (cfg.gdn_kernel - 1) * 3 * cfg.gdn_inner();
        Cache {
            position: 0,
            kv: vec![Default::default(); global],
            recurrent: vec![[vec![0.0; state], vec![0.0; history]]; cfg.n_layers - global],
        }
    }

    /// Embed rows of `n_codebooks` audio ids and a text id each.
    pub fn embed(&self, ids: &[i32]) -> Result<Rows> {
        let (d, width) = (self.cfg.dim, self.cfg.n_codebooks + 1);
        let mut out = vec![0.0; ids.len() / width * d];
        for (row, ids) in out.chunks_exact_mut(d).zip(ids.chunks_exact(width)) {
            for (id, table) in ids.iter().zip(self.audio.iter().chain([&self.text])) {
                table.add_row(usize::try_from(*id).context("a negative id")?, row)?;
            }
        }
        Ok(out)
    }

    /// The row that stands for value `bucket` of condition `i`.
    pub fn condition(&self, i: usize, bucket: usize) -> Result<Rows> {
        let mut row = vec![0.0; self.cfg.dim];
        let table = self.conditions.get(i).context("no such condition")?;
        table.add_row(bucket, &mut row)?;
        Ok(row)
    }

    /// The row that stands for a speaker embedding.
    pub fn speaker(&self, embedding: &[f32]) -> Result<Rows> {
        let n = self.cfg.speaker_embedding_dim;
        if embedding.len() != n || embedding.iter().any(|x| !x.is_finite()) {
            bail!("a speaker embedding is {n} finite values");
        }
        Ok(
            (self.speaker_weight.chunks_exact(n).zip(&self.speaker_bias))
                .map(|(w, b)| w.iter().zip(embedding).map(|(w, x)| w * x).sum::<f32>() + b)
                .collect(),
        )
    }

    /// Read rows. Returns the last one's hidden state, for [`Self::logits`].
    pub fn feed(&mut self, cache: &mut Cache, rows: &[f32]) -> Result<Vec<f32>> {
        let d = self.cfg.dim;
        let n = rows.len() / d;
        if n == 0 || !rows.len().is_multiple_of(d) {
            bail!("{} values are not rows of {d}", rows.len());
        }
        if cache.position + n > self.cfg.max_seqlen {
            bail!(
                "{} rows, the model reads at most {}",
                cache.position + n,
                self.cfg.max_seqlen
            );
        }
        let mut hidden = Vec::new();
        for part in rows.chunks(PREFILL * d) {
            // A few rows are as fast one by one.
            if part.len() / d <= PREFILL / 8 {
                for row in part.chunks_exact(d) {
                    hidden = self.run(cache, row, 1)?;
                }
            } else {
                hidden = self.run(cache, part, PREFILL)?;
            }
        }
        Ok(hidden)
    }

    /// Logits `[n_codebooks, audio_vocab]` after a hidden state.
    pub fn logits(&mut self, hidden: &[f32]) -> Result<Vec<f32>> {
        let out = run(&mut self.head, &[("x", hidden)], 1)?.remove(0);
        if out.iter().any(|x| !x.is_finite()) {
            bail!("the language model gave a value that is not finite");
        }
        Ok(out)
    }

    /// Run the graphs of `t` rows on at most as many. The cache is only changed when all went
    /// well.
    fn run(&mut self, cache: &mut Cache, rows: &[f32], t: usize) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let (d, n) = (cfg.dim, rows.len() / cfg.dim);
        let mut x = rows.to_vec();
        x.resize(t * d, 0.0);
        let [cos, sin] = rope_tables(cache.position, t, cfg.head_dim, cfg.rope_theta);
        let valid: Vec<f32> = (0..t).map(|i| f32::from(i < n)).collect();
        let capacity = (cache.position + t).max(MIN_CAPACITY).next_power_of_two();
        let row = cfg.n_kv_heads * cfg.head_dim;
        let segments = match &mut self.prefill {
            Some(p) if p.rows == t => p,
            _ => &mut self.step,
        };

        let mut recurrent = Vec::with_capacity(cache.recurrent.len());
        let mut new_kv = Vec::new();
        let mut attended = Vec::new();
        for (i, (seg, graph)) in self.segments.iter().zip(&mut segments.graphs).enumerate() {
            let first = recurrent.len();
            let count = seg.recurrent(cfg).len();
            let names: Vec<[String; 2]> = (0..count)
                .map(|j| [format!("state{j}"), format!("history{j}")])
                .collect();
            let mut inputs: Vec<(&str, &[f32])> = vec![("x", &x)];
            if seg.from.is_some() {
                inputs.push(("attended", &attended));
            }
            if seg.to.is_some() {
                inputs.extend([("cos", &cos[..]), ("sin", &sin[..])]);
            }
            if count > 0 {
                inputs.push(("valid", &valid));
            }
            for ([state, history], values) in names.iter().zip(&cache.recurrent[first..]) {
                inputs.extend([(&state[..], &values[0][..]), (&history[..], &values[1][..])]);
            }
            let heads = if seg.to.is_some() { 5 } else { 1 };
            let mut out = run(graph, &inputs, heads + 2 * count)?;
            for pair in out.split_off(heads).chunks_exact_mut(2) {
                // The rows before the next one, wherever the padding starts.
                let taps = 3 * cfg.gdn_inner();
                let history = pair[1][n * taps..(n + cfg.gdn_kernel - 1) * taps].to_vec();
                recurrent.push([std::mem::take(&mut pair[0]), history]);
            }
            if seg.to.is_none() {
                x = out.remove(0);
                continue;
            }
            let [bank, q, k, v, gate] = &mut out[..] else {
                bail!("a segment's outputs");
            };
            x = std::mem::take(bank);
            let at = cache.position * row;
            let pad = |old: &[f32], new: &[f32]| {
                let mut all = Vec::with_capacity(capacity * row);
                all.extend_from_slice(&old[..at]);
                all.extend_from_slice(new);
                all.resize(capacity * row, 0.0);
                all
            };
            let [old_k, old_v] = &cache.kv[i];
            let (all_k, all_v) = (pad(old_k, k), pad(old_v, v));
            let repeat = cfg.n_heads / cfg.n_kv_heads;
            let mut mask = vec![MASKED; t * repeat * capacity];
            for (j, line) in mask.chunks_exact_mut(capacity).enumerate() {
                line[..=cache.position + j / repeat].fill(0.0);
            }
            let graph = attention(&mut self.attention, cfg, t, capacity, self.device)?;
            let inputs: [(&str, &[f32]); 5] = [
                ("q", q),
                ("k", &all_k),
                ("v", &all_v),
                ("mask", &mask),
                ("gate", gate),
            ];
            attended = run(graph, &inputs, 1)?.remove(0);
            k.truncate(n * row);
            v.truncate(n * row);
            new_kv.push([std::mem::take(k), std::mem::take(v)]);
        }
        for (old, new) in cache.kv.iter_mut().zip(new_kv) {
            for (old, new) in old.iter_mut().zip(new) {
                old.extend(new);
            }
        }
        cache.recurrent = recurrent;
        cache.position += n;
        Ok(x[(n - 1) * d..n * d].to_vec())
    }
}

/// The attention graph for `rows` over `capacity`, compiled when there is none.
fn attention<'g>(
    graphs: &'g mut Vec<Attention>,
    cfg: &LmConfig,
    rows: usize,
    capacity: usize,
    device: Device,
) -> Result<&'g mut CompiledGraph> {
    let found = |a: &Attention| a.rows == rows && a.capacity == capacity;
    let i = match graphs.iter().position(found) {
        Some(i) => i,
        None => {
            // A shorter one for as many rows will not be needed soon.
            graphs.retain(|a| a.rows != rows || a.capacity > capacity);
            let empty = Weights::default();
            let graph = attention_graph(cfg, &empty, rows, capacity).compile(device)?;
            graphs.push(Attention {
                rows,
                capacity,
                graph,
            });
            graphs.len() - 1
        }
    };
    Ok(&mut graphs[i].graph)
}

/// Grouped-query attention of `t` rows over a cache, and the gate on each head's output.
///
/// Queries that share a key head are laid out as more rows of that head.
fn attention_graph<'w>(
    cfg: &LmConfig,
    w: &'w Weights<'static>,
    t: usize,
    capacity: usize,
) -> Builder<'w, 'static> {
    let mut b = Builder::new(&format!("zonos3_attention_{t}_{capacity}"), w);
    let (heads, kv, hd) = (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
    let repeat = heads / kv;
    let q = b.input("q", &[t, heads * hd]);
    let k = b.input("k", &[capacity, kv * hd]);
    let v = b.input("v", &[capacity, kv * hd]);
    let mask = b.input("mask", &[t * repeat, capacity]);
    let gate = b.input("gate", &[t, heads]);
    let q = b.reshape(q, &[t, kv, repeat, hd]);
    let q = b.g.transpose_(q, vec![0, 2, 1, 3]);
    let q = b.reshape(q, &[t * repeat, kv * hd]);
    let y = b.attention(q, k, v, mask, kv);
    let y = b.reshape(y, &[t, repeat, kv, hd]);
    let y = b.g.transpose_(y, vec![0, 2, 1, 3]);
    let y = b.reshape(y, &[t, heads, hd]);
    let gate = b.reshape(gate, &[t, heads, 1]);
    let y = b.g.mul(y, gate);
    let y = b.reshape(y, &[t, heads * hd]);
    b.g.set_outputs(vec![y]);
    b
}

/// The outputs of the sublayers so far, and their scores for every later mixing query.
struct Sources {
    rows: usize,
    dim: usize,
    queries: NodeId,
    n_queries: usize,
    values: Vec<NodeId>,
    scores: Vec<NodeId>,
}

impl Sources {
    /// `x` is `[rows, n, dim]`.
    fn push(&mut self, b: &mut Builder, x: NodeId, eps: f32) -> Result<()> {
        let n = b.dims(x)[1];
        let keys = b.rms_norm(x, None, eps)?;
        let keys = b.reshape(keys, &[self.rows * n, self.dim]);
        let scores = b.g.mm(keys, self.queries);
        let scores = b.reshape(scores, &[self.rows, n, self.n_queries]);
        self.values.push(x);
        self.scores.push(scores);
        Ok(())
    }

    fn bank(&self, b: &mut Builder) -> NodeId {
        match self.values[..] {
            [one] => one,
            _ => b.g.concat_(self.values.clone(), 1),
        }
    }

    /// The mix that query `i` asks for, `[rows, dim]`.
    fn mix(&self, b: &mut Builder, i: usize) -> NodeId {
        let bank = self.bank(b);
        let n = b.dims(bank)[1];
        let scores: Vec<NodeId> = (self.scores.iter())
            .map(|&s| b.g.narrow_(s, 2, i, 1))
            .collect();
        let scores = match scores[..] {
            [one] => one,
            _ => b.g.concat_(scores, 1),
        };
        let scores = b.reshape(scores, &[self.rows, 1, n]);
        let weights = b.g.sm(scores, -1);
        let mixed = b.g.mm(weights, bank);
        b.reshape(mixed, &[self.rows, self.dim])
    }
}

/// The part of the network `seg` covers, for `t` rows.
///
/// Inputs: `x`, the embedded rows `[t, dim]` or the sublayer outputs so far
/// `[t, sources, dim]`; `attended`, the attention's output; `cos` and `sin` for the attention to
/// come; `valid`, one for the rows that are not padding; `state{i}` and `history{i}` of each
/// recurrent layer.
///
/// Outputs: the sublayer outputs, then queries, keys, values and gates; or the normed hidden
/// state. Then each recurrent layer's state and its convolution's input with the history.
fn segment<'w, 'a>(
    cfg: &LmConfig,
    w: &'w Weights<'a>,
    seg: Segment,
    t: usize,
) -> Result<Builder<'w, 'a>> {
    let start = seg.from.unwrap_or(0);
    let mut b = Builder::new(&format!("zonos3_lm{start}_{t}"), w);
    let (d, eps) = (cfg.dim, cfg.norm_eps);

    let n_queries = 2 * cfg.n_layers + 1;
    let mut queries = vec![0.0; d * n_queries];
    for i in 0..n_queries {
        let query = w.f32(&format!("res.{i}"), &[d])?;
        for (row, x) in queries.chunks_exact_mut(n_queries).zip(query) {
            row[i] = x;
        }
    }
    let mut sources = Sources {
        rows: t,
        dim: d,
        queries: b.constant(&queries, &[d, n_queries]),
        n_queries,
        values: Vec::new(),
        scores: Vec::new(),
    };
    match seg.from {
        None => {
            let x = b.input("x", &[t, d]);
            let x = b.rms_norm(x, None, eps)?;
            let x = b.reshape(x, &[t, 1, d]);
            sources.push(&mut b, x, eps)?;
        }
        Some(layer) => {
            let bank = b.input("x", &[t, 2 * layer + 1, d]);
            sources.push(&mut b, bank, eps)?;
            let y = b.input("attended", &[t, cfg.n_heads * cfg.head_dim]);
            let y = b.linear(y, &format!("blk.{layer}.attn_output"), d)?;
            let y = b.reshape(y, &[t, 1, d]);
            sources.push(&mut b, y, eps)?;
            feed_forward(&mut b, cfg, &mut sources, layer)?;
        }
    }

    let recurrent = seg.recurrent(cfg);
    let valid = (!recurrent.is_empty()).then(|| b.input("valid", &[t, 1]));
    let mut states = Vec::new();
    for (i, layer) in recurrent.enumerate() {
        let x = sources.mix(&mut b, 2 * layer);
        let x = b.rms_norm(x, Some(&format!("blk.{layer}.attn_norm")), eps)?;
        let valid = valid.context("a recurrent layer")?;
        let (y, out) = gated_delta_net(&mut b, cfg, x, layer, i, valid)?;
        states.extend(out);
        let y = b.reshape(y, &[t, 1, d]);
        sources.push(&mut b, y, eps)?;
        feed_forward(&mut b, cfg, &mut sources, layer)?;
    }

    let mut outputs = match seg.to {
        Some(layer) => {
            let x = sources.mix(&mut b, 2 * layer);
            let x = b.rms_norm(x, Some(&format!("blk.{layer}.attn_norm")), eps)?;
            let bank = sources.bank(&mut b);
            let bank = b.own(bank);
            let mut out = vec![bank];
            out.extend(attention_inputs(&mut b, cfg, x, layer)?);
            out
        }
        None => {
            let x = sources.mix(&mut b, n_queries - 1);
            vec![b.rms_norm(x, Some("output_norm"), eps)?]
        }
    };
    outputs.extend(states);
    b.g.set_outputs(outputs);
    Ok(b)
}

/// Queries, keys, values and head gates of an attention layer.
fn attention_inputs(
    b: &mut Builder,
    cfg: &LmConfig,
    x: NodeId,
    layer: usize,
) -> Result<[NodeId; 4]> {
    let (t, heads, kv, hd) = (b.dims(x)[0], cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
    let name = |part: &str| format!("blk.{layer}.attn.{part}");
    let cos = b.input("cos", &[t, 1, hd / 2]);
    let sin = b.input("sin", &[t, 1, hd / 2]);

    let gate = b.linear(x, &name("gater"), heads)?;
    let gate = b.g.sigmoid(gate);

    let q = b.linear(x, &name("q"), heads * hd)?;
    let q = b.reshape(q, &[t, heads, hd]);
    let q = b.rms_norm(q, None, QK_EPS)?;
    let temp = b.values(&name("temp"), &[heads])?;
    let temp = b.constant(&temp, &[1, heads, 1]);
    let q = b.g.mul(q, temp);
    let q = b.rope(q, cos, sin);
    let q = b.reshape(q, &[t, heads * hd]);

    let k = b.linear(x, &name("k"), kv * hd)?;
    let k = b.reshape(k, &[t, kv, hd]);
    let k = b.rms_norm(k, None, QK_EPS)?;
    let k = b.rope(k, cos, sin);
    let k = b.reshape(k, &[t, kv * hd]);

    let v = b.linear(x, &name("v"), kv * hd)?;
    Ok([q, k, v, gate])
}

/// The recurrent layer `layer`, the `i`-th of its segment. Returns the output, and the state and
/// the convolution's input to keep.
fn gated_delta_net(
    b: &mut Builder,
    cfg: &LmConfig,
    x: NodeId,
    layer: usize,
    i: usize,
    valid: NodeId,
) -> Result<(NodeId, [NodeId; 2])> {
    let t = b.dims(x)[0];
    let (heads, hd, inner) = (cfg.gdn_heads, cfg.gdn_head_dim, cfg.gdn_inner());
    let name = |part: &str| format!("blk.{layer}.ssm.{part}");
    let state = b.input(&format!("state{i}"), &[1, heads, hd, hd]);
    let history = b.input(&format!("history{i}"), &[cfg.gdn_kernel - 1, 3 * inner]);

    let qkv = b.linear(x, &name("qkv"), 3 * inner)?;
    let seen = b.g.concat_(vec![history, qkv], 0);
    let qkv = b.depthwise(seen, &name("conv"), t)?;
    let qkv = b.g.silu(qkv);
    let mut parts = [qkv; 3];
    for (j, part) in parts.iter_mut().enumerate() {
        let p = b.g.narrow_(qkv, 1, j * inner, inner);
        *part = b.reshape(p, &[1, t, heads, hd]);
    }
    let [q, k, v] = parts;
    let eps = b.scalar(QK_EPS);
    let mut unit = |x: NodeId| {
        let square = b.g.mul(x, x);
        let sum = b.g.sum(square, vec![3], true);
        let sum = b.g.add(sum, eps);
        let r = b.g.rsqrt(sum);
        b.g.mul(x, r)
    };
    let (q, k) = (unit(q), unit(k));

    // Padding neither fades the state nor writes to it.
    let alpha = b.linear(x, &name("alpha"), heads)?;
    let dt = b.param(&name("dt"), &[heads])?;
    let alpha = b.g.add(alpha, dt);
    let rate = softplus(b, alpha);
    let a = b.param(&name("a"), &[heads])?;
    let fade = b.g.mul(rate, a);
    let fade = b.g.mul(fade, valid);
    let fade = b.reshape(fade, &[1, t, heads]);
    let beta = b.linear(x, &name("beta"), heads)?;
    let beta = b.g.sigmoid(beta);
    let beta = b.g.mul(beta, valid);
    let beta = b.reshape(beta, &[1, t, heads]);

    let op = Op::GatedDeltaNet {
        state_size: hd,
        carry_state: true,
        gate_per_channel: false,
    };
    let shape = Shape::new(&[1, t, heads, hd], DType::F32);
    let y = b.g.add_node(op, vec![q, k, v, fade, beta, state], shape);
    // The op updates the state in place. This reads it after the op, on every device.
    let sum = b.g.sum(y, vec![0, 1, 2, 3], false);
    let sum = b.reshape(sum, &[1]);
    let (zero, one) = (b.scalar(0.0), b.scalar(1.0));
    let nothing = b.g.mul(sum, zero);
    let after = b.g.add(one, nothing);
    let state = b.g.mul(state, after);

    let y = b.rms_norm(y, Some(&name("norm")), GDN_NORM_EPS)?;
    let gate = b.linear(x, &name("gate"), inner)?;
    let gate = b.g.silu(gate);
    let y = b.reshape(y, &[t, inner]);
    let y = b.g.mul(y, gate);
    let y = b.linear(y, &format!("blk.{layer}.attn_output"), cfg.dim)?;
    let seen = b.own(seen);
    Ok((y, [state, seen]))
}

/// `ln(1 + eˣ)`, without overflow.
fn softplus(b: &mut Builder, x: NodeId) -> NodeId {
    let one = b.scalar(1.0);
    let size = b.g.abs(x);
    let e = b.g.neg(size);
    let e = b.g.exp(e);
    let e = b.g.add(one, e);
    let e = b.g.log(e);
    let positive = b.g.relu(x);
    b.g.add(positive, e)
}

/// The second half of a layer: gated units in the first, a mixture of experts in the others.
fn feed_forward(
    b: &mut Builder,
    cfg: &LmConfig,
    sources: &mut Sources,
    layer: usize,
) -> Result<()> {
    let (t, d, eps) = (sources.rows, cfg.dim, cfg.norm_eps);
    let name = |part: &str| format!("blk.{layer}.{part}");
    let x = sources.mix(b, 2 * layer + 1);
    let x = b.rms_norm(x, Some(&name("ffn_norm")), eps)?;
    let y = if layer == 0 {
        let up = b.linear(x, &name("ffn.up"), cfg.ffn_hidden)?;
        let gate = b.linear(x, &name("ffn.gate"), cfg.ffn_hidden)?;
        let gate = b.g.silu(gate);
        let y = b.g.mul(up, gate);
        b.linear(y, &name("ffn.down"), d)?
    } else {
        experts(b, cfg, x, layer)?
    };
    let y = b.reshape(y, &[t, 1, d]);
    sources.push(b, y, eps)
}

fn experts(b: &mut Builder, cfg: &LmConfig, x: NodeId, layer: usize) -> Result<NodeId> {
    let t = b.dims(x)[0];
    let (n, top, routed, hidden) = (
        cfg.n_experts,
        cfg.moe_topk,
        cfg.moe_routed_dim,
        cfg.moe_hidden,
    );
    let name = |part: &str| format!("blk.{layer}.{part}");

    // The balancing bias has a say in which experts are asked, not in what they weigh.
    let normed = b.rms_norm(x, None, cfg.norm_eps)?;
    let logits = b.linear(normed, &name("router"), n)?;
    let bias = b.param(&name("router_bias"), &[n])?;
    let biased = b.g.add(logits, bias);
    let chosen = Shape::new(&[t, top], DType::F32);
    let chosen = b.g.add_node(Op::TopK { k: top }, vec![biased], chosen);
    let starts: Vec<f32> = (0..t).map(|i| (i * n) as f32).collect();
    let starts = b.constant(&starts, &[t, 1]);
    let flat = b.g.add(chosen, starts);
    let flat = b.reshape(flat, &[t * top]);
    let logits = b.reshape(logits, &[t * n]);
    let weights = b.g.gather_(logits, flat, 0);
    let weights = b.reshape(weights, &[t, top]);
    let weights = b.g.sm(weights, -1);
    let weights = b.reshape(weights, &[t, top, 1]);

    let latent = b.linear(x, &name("latent.down"), routed)?;
    let latent = b.reshape(latent, &[t, 1, routed]);
    let latent = b.expand(latent, &[t, top, routed]);
    let latent = b.reshape(latent, &[t * top, routed]);
    let index = b.reshape(chosen, &[t * top]);
    let up = b.experts(latent, index, &name("exps.up"), n, hidden)?;
    let gate = b.experts(latent, index, &name("exps.gate"), n, hidden)?;
    let gate = b.g.silu(gate);
    let y = b.g.mul(up, gate);
    let y = b.experts(y, index, &name("exps.down"), n, routed)?;
    let y = b.reshape(y, &[t, top, routed]);
    let y = b.g.mul(y, weights);
    let y = b.g.sum(y, vec![1], false);
    b.linear(y, &name("latent.up"), cfg.dim)
}

/// Logits of one hidden state, bent into `-softcap..softcap`.
fn head<'w, 'a>(cfg: &LmConfig, w: &'w Weights<'a>) -> Result<Builder<'w, 'a>> {
    let mut b = Builder::new("zonos3_head", w);
    let x = b.input("x", &[1, cfg.dim]);
    let y = b.linear(x, "output", cfg.n_codebooks * cfg.audio_vocab())?;
    let (down, up) = (b.scalar(1.0 / cfg.loss_softcap), b.scalar(cfg.loss_softcap));
    let y = b.g.mul(y, down);
    let y = b.g.tanh(y);
    let y = b.g.mul(y, up);
    b.g.set_outputs(vec![y]);
    Ok(b)
}
