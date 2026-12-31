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

//! The language model over latent frames: a causal transformer, an end-of-speech head and a
//! flow head that turns noise into the next latent.
//!
//! Two graphs share one key/value cache, kept on the host with a fixed capacity: [`PREFILL`]
//! prompt rows at once without the heads, and one audio row with them. Cache rows past the
//! filled ones are masked out.

use anyhow::{Result, bail};
use rlx_ir::NodeId;
use rlx_ir::infer::GraphExt;
use rlx_pocket_tts::graph::rope_tables;
use rlx_runtime::{CompiledGraph, Device};

use crate::config::{Conditioner, Config, FlowLm, FlowType, TimeNorm};
use crate::graph::{Builder, MASKED};
use crate::weights::{Data, Weights};

const LN_EPS: f32 = 1e-5;
const HEAD_LN_EPS: f32 = 1e-6;
const TIME_NORM_EPS: f32 = 1e-5;
/// Prompt rows per prefill call.
pub const PREFILL: usize = 32;
/// The smallest cache. A chunk of 50 tokens after a 10 s voice needs 409 rows.
const MIN_CAPACITY: usize = 512;

/// Keys and values of the rows seen so far, layer by layer.
#[derive(Debug, Clone)]
pub struct Cache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    pub len: usize,
    capacity: usize,
    row: usize,
}

impl Cache {
    fn new(layers: usize, row: usize, capacity: usize) -> Self {
        Self {
            k: vec![vec![0.0; capacity * row]; layers],
            v: vec![vec![0.0; capacity * row]; layers],
            len: 0,
            capacity,
            row,
        }
    }

    fn grow(&mut self, capacity: usize) {
        for t in self.k.iter_mut().chain(&mut self.v) {
            t.resize(capacity * self.row, 0.0);
        }
        self.capacity = capacity;
    }

    /// Append the first `n` rows of each new key and value.
    fn append(&mut self, new: &[Vec<f32>], n: usize) {
        let (at, len) = (self.len * self.row, n * self.row);
        for (l, kv) in new.chunks_exact(2).enumerate() {
            self.k[l][at..at + len].copy_from_slice(&kv[0][..len]);
            self.v[l][at..at + len].copy_from_slice(&kv[1][..len]);
        }
        self.len += n;
    }

    /// Forget the rows from `len` on.
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }
}

/// What one audio row gives.
#[derive(Debug, Clone)]
pub struct Step {
    /// The next latent, normalized.
    pub latent: Vec<f32>,
    /// The end-of-speech logit.
    pub eos: f32,
    /// The transformer's normed output.
    pub hidden: Vec<f32>,
}

struct Graphs {
    capacity: usize,
    prefill: CompiledGraph,
    step: CompiledGraph,
}

impl Graphs {
    fn new(
        cfg: &FlowLm,
        weights: &Weights,
        head: (&[f32], usize),
        capacity: usize,
        device: Device,
    ) -> Result<Self> {
        Ok(Self {
            capacity,
            prefill: build(cfg, weights, None, capacity)?.compile(device)?,
            step: build(cfg, weights, Some(head), capacity)?.compile(device)?,
        })
    }
}

pub struct FlowLmModel {
    cfg: FlowLm,
    steps: usize,
    weights: Weights,
    device: Device,
    conditions: Vec<f32>,
    pub bos: Vec<f32>,
    names: Vec<(String, String)>,
    graphs: Graphs,
}

impl FlowLmModel {
    /// Read every tensor the model needs from `weights` and compile for `device`.
    pub fn new(cfg: &Config, weights: Weights, device: Device) -> Result<Self> {
        Self::with_capacity(cfg, weights, device, MIN_CAPACITY)
    }

    /// [`Self::new`] with room for `rows` rows, exactly.
    pub fn with_capacity(
        cfg: &Config,
        weights: Weights,
        device: Device,
        rows: usize,
    ) -> Result<Self> {
        let lm = &cfg.flow_lm;
        let conditions = conditions(cfg, &weights)?;
        let bos = weights.f32("flow_lm.bos_emb", &[lm.ldim])?;
        // Read here so that a missing one is an error now.
        weights.get(
            "flow_lm.conditioner.embed.weight",
            &[lm.n_bins + 1, lm.d_model],
        )?;
        // Not needed by voices stored as prompt rows.
        if weights.has("flow_lm.speaker_proj_weight") {
            weights.get("flow_lm.speaker_proj_weight", &[lm.d_model, cfg.voice_dim])?;
        }
        let steps = match lm.flow_type {
            FlowType::Lsd => cfg.lsd_decode_steps,
            FlowType::Drifting | FlowType::Pointwise => 1,
        };
        let graphs = Graphs::new(lm, &weights, (&conditions, steps), rows, device)?;
        Ok(Self {
            cfg: lm.clone(),
            steps,
            weights,
            device,
            conditions,
            bos,
            names: (0..lm.num_layers)
                .map(|l| (format!("past_k{l}"), format!("past_v{l}")))
                .collect(),
            graphs,
        })
    }

    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    /// Drop the tensors that are only needed to compile.
    pub fn trim(&mut self) {
        self.weights
            .retain(|name| name.contains(".embed.") || name == "flow_lm.speaker_proj_weight");
    }

    pub fn new_cache(&self) -> Cache {
        let row = self.cfg.kv_dim();
        Cache::new(self.cfg.num_layers, row, self.graphs.capacity)
    }

    /// Make room for `rows` rows. If they do not fit, compile longer graphs from the checkpoint
    /// that `load` reads again.
    pub fn reserve(&mut self, rows: usize, load: impl Fn() -> Result<Weights>) -> Result<()> {
        if rows > self.graphs.capacity {
            let head = (self.conditions.as_slice(), self.steps);
            let capacity = rows.max(MIN_CAPACITY).next_power_of_two();
            self.graphs = Graphs::new(&self.cfg, &load()?, head, capacity, self.device)?;
        }
        Ok(())
    }

    /// A voice's stored latents, `[rows, voice_dim]`, as prompt rows.
    pub fn project_voice(&self, latents: &[f32], voice_dim: usize) -> Result<Vec<f32>> {
        let w = self.weights.get(
            "flow_lm.speaker_proj_weight",
            &[self.cfg.d_model, voice_dim],
        )?;
        let mut b = Builder::new("phonon_voice");
        let x = b.input("x", &[PREFILL, voice_dim]);
        let y = b.linear(x, w, None)?;
        b.g.set_outputs(vec![y]);
        let mut graph = b.compile(self.device)?;
        let mut out = Vec::new();
        for part in latents.chunks(PREFILL * voice_dim) {
            let mut x = part.to_vec();
            x.resize(PREFILL * voice_dim, 0.0);
            let y = first(graph.run(&[("x", &x)]))?;
            out.extend_from_slice(&y[..part.len() / voice_dim * self.cfg.d_model]);
        }
        Ok(out)
    }

    /// The embeddings of text tokens, as prompt rows.
    pub fn embed(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let (rows, d) = (self.cfg.n_bins + 1, self.cfg.d_model);
        let table = self
            .weights
            .get("flow_lm.conditioner.embed.weight", &[rows, d])?;
        let mut out = Vec::with_capacity(tokens.len() * d);
        for &t in tokens {
            let t = t as usize;
            if t >= rows {
                bail!("token {t} is outside the vocabulary of {rows}");
            }
            match &table.data {
                Data::F32(v) => out.extend_from_slice(&v[t * d..(t + 1) * d]),
                Data::Bf16(v) => out.extend(v[t * d..(t + 1) * d].iter().map(|x| x.to_f32())),
                Data::Packed(..) => bail!("a quantized text embedding is not supported"),
            }
        }
        Ok(out)
    }

    /// Feed prompt rows, `[n, d_model]`.
    pub fn prefill(&mut self, cache: &mut Cache, rows: &[f32]) -> Result<()> {
        let d = self.cfg.d_model;
        for part in rows.chunks(PREFILL * d) {
            let mut x = part.to_vec();
            x.resize(PREFILL * d, 0.0);
            let out = self.run(cache, PREFILL, part.len() / d, &[("x", &x)])?;
            cache.append(&out, part.len() / d);
        }
        Ok(())
    }

    /// Feed the previous latent, normalized, and make the next one from `noise`.
    pub fn step(&mut self, cache: &mut Cache, prev: &[f32], noise: &[f32]) -> Result<Step> {
        if prev.len() != self.cfg.ldim || noise.len() != self.cfg.ldim {
            bail!("a latent has {} values", self.cfg.ldim);
        }
        let mut out = self.run(cache, 1, 1, &[("x", prev), ("noise", noise)])?;
        cache.append(&out[3..], 1);
        out.truncate(3);
        let [latent, eos, hidden] =
            <[Vec<f32>; 3]>::try_from(out).map_err(|_| anyhow::anyhow!("too few outputs"))?;
        Ok(Step {
            latent,
            eos: eos[0],
            hidden,
        })
    }

    /// Run the graph of `t` rows, of which `n` are real, after the cache's.
    fn run(
        &mut self,
        cache: &mut Cache,
        t: usize,
        n: usize,
        inputs: &[(&str, &[f32])],
    ) -> Result<Vec<Vec<f32>>> {
        let capacity = self.graphs.capacity;
        if cache.capacity < capacity {
            cache.grow(capacity);
        }
        if cache.capacity > capacity || cache.len + n > capacity {
            bail!("{} rows do not fit a cache of {capacity}", cache.len + n);
        }
        let (cos, sin) = rope_tables(
            cache.len..cache.len + t,
            self.cfg.head_dim(),
            self.cfg.max_period,
        );
        let width = capacity + t;
        let mut mask = vec![MASKED; t * width];
        for (i, row) in mask.chunks_exact_mut(width).enumerate() {
            row[..cache.len].fill(0.0);
            row[capacity..=capacity + i].fill(0.0);
        }
        let mask = mask.repeat(self.cfg.num_heads);
        let mut inputs = inputs.to_vec();
        inputs.extend([("mask", &mask[..]), ("rope_cos", &cos), ("rope_sin", &sin)]);
        for (l, (k, v)) in self.names.iter().enumerate() {
            inputs.push((k, &cache.k[l]));
            inputs.push((v, &cache.v[l]));
        }
        let graph = match t {
            1 => &mut self.graphs.step,
            _ => &mut self.graphs.prefill,
        };
        Ok(graph.run(&inputs))
    }
}

/// The first output of a graph.
pub fn first(outputs: Vec<Vec<f32>>) -> Result<Vec<f32>> {
    outputs
        .into_iter()
        .next()
        .ok_or_else(|| anyhow::anyhow!("the graph gave no output"))
}

/// The transformer over a cache of `capacity` rows: one audio row and the heads when `head` has
/// the conditions and the number of flow steps, else [`PREFILL`] prompt rows without them.
///
/// Outputs: the next latent, the end-of-speech logit and the normed hidden state with a head;
/// then the new rows' keys and values, layer by layer.
fn build(
    cfg: &FlowLm,
    w: &Weights,
    head: Option<(&[f32], usize)>,
    capacity: usize,
) -> Result<Builder> {
    let (d, nh, nkv, hd) = (cfg.d_model, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim());
    let (qd, kvd) = (cfg.attn_dim, cfg.kv_dim());
    let t = if head.is_some() { 1 } else { PREFILL };
    let mut b = match head {
        Some(_) => Builder::new("phonon_step"),
        None => Builder::new("phonon_prefill"),
    };
    let mut x = match head {
        Some((conditions, _)) => {
            let latent = b.input("x", &[1, cfg.ldim]);
            let weight = w.get("flow_lm.input_linear.weight", &[d, cfg.ldim])?;
            let row = b.linear(latent, weight, Some(conditions.to_vec()))?;
            b.reshape(row, &[1, 1, d])
        }
        None => b.input("x", &[1, t, d]),
    };
    let mask = b.input("mask", &[1, nh, t, capacity + t]);
    let cos = b.input("rope_cos", &[1, t, 1, hd / 2]);
    let sin = b.input("rope_sin", &[1, t, 1, hd / 2]);

    let mut kv_out = Vec::with_capacity(2 * cfg.num_layers);
    for l in 0..cfg.num_layers {
        let pre = format!("flow_lm.transformer.layers.{l}");
        let n = layer_norm(&mut b, w, x, &format!("{pre}.norm1"), LN_EPS)?;
        let in_proj = format!("{pre}.self_attn.in_proj.weight");
        let qkv = b.linear(n, w.get(&in_proj, &[qd + 2 * kvd, d])?, None)?;
        let q = b.g.narrow_(qkv, 2, 0, qd);
        let k = b.g.narrow_(qkv, 2, qd, kvd);
        let v = b.g.narrow_(qkv, 2, qd + kvd, kvd);
        let q = b.reshape(q, &[1, t, nh, hd]);
        let k = b.reshape(k, &[1, t, nkv, hd]);
        let v = b.reshape(v, &[1, t, nkv, hd]);
        let q = b.rope(q, cos, sin);
        let k = b.rope(k, cos, sin);
        kv_out.push(b.own(k));
        kv_out.push(b.own(v));

        let past_k = b.input(&format!("past_k{l}"), &[1, capacity, nkv, hd]);
        let past_v = b.input(&format!("past_v{l}"), &[1, capacity, nkv, hd]);
        let mut k = b.g.concat_(vec![past_k, k], 1);
        let mut v = b.g.concat_(vec![past_v, v], 1);
        if nkv != nh {
            // Query head h reads key/value head h / (nh / nkv).
            let s = capacity + t;
            for kv in [&mut k, &mut v] {
                let one = b.reshape(*kv, &[1, s, nkv, 1, hd]);
                let all = b.expand(one, &[1, s, nkv, nh / nkv, hd]);
                *kv = b.reshape(all, &[1, s, nh, hd]);
            }
        }
        let y = b.attention(q, k, v, mask);
        let out_proj = format!("{pre}.self_attn.out_proj.weight");
        let y = b.linear(y, w.get(&out_proj, &[d, qd])?, None)?;
        x = b.g.add(x, y);

        let n = layer_norm(&mut b, w, x, &format!("{pre}.norm2"), LN_EPS)?;
        let l1 = w.get(&format!("{pre}.linear1.weight"), &[cfg.ff_dim, d])?;
        let l2 = w.get(&format!("{pre}.linear2.weight"), &[d, cfg.ff_dim])?;
        let h = b.linear(n, l1, None)?;
        let h = b.gelu(h, cfg.gelu);
        let h = b.linear(h, l2, None)?;
        x = b.g.add(x, h);
    }

    let mut outputs = Vec::new();
    if let Some((_, steps)) = head {
        let mut hidden = layer_norm(&mut b, w, x, "flow_lm.out_norm", LN_EPS)?;
        if let Some(z) = cfg.z_dim {
            hidden = b.linear(hidden, w.get("flow_lm.z_proj.weight", &[z, d])?, None)?;
        }
        let hidden = b.reshape(hidden, &[1, cfg.cond_dim()]);
        let eos = linear(&mut b, w, hidden, "flow_lm.out_eos", 1, cfg.cond_dim())?;
        let noise = b.input("noise", &[1, cfg.ldim]);
        let latent = flow_head(&mut b, cfg, w, hidden, noise, steps)?;
        outputs = vec![b.own(latent), eos, b.own(hidden)];
    }
    outputs.extend(kv_out);
    b.g.set_outputs(outputs);
    Ok(b)
}

fn layer_norm(b: &mut Builder, w: &Weights, x: NodeId, name: &str, eps: f32) -> Result<NodeId> {
    let d = *b.dims(x).last().expect("rank >= 1");
    let scale = w.f32(&format!("{name}.weight"), &[d])?;
    let bias = w.f32(&format!("{name}.bias"), &[d])?;
    Ok(b.layer_norm(x, Some((scale, bias)), eps))
}

fn linear(
    b: &mut Builder,
    w: &Weights,
    x: NodeId,
    name: &str,
    out: usize,
    input: usize,
) -> Result<NodeId> {
    let bias = w.f32(&format!("{name}.bias"), &[out])?;
    let weight = w.get(&format!("{name}.weight"), &[out, input])?;
    b.linear(x, weight, Some(bias))
}

/// The flow head, unrolled over its steps: noise `[1, ldim]` to a latent.
fn flow_head(
    b: &mut Builder,
    cfg: &FlowLm,
    w: &Weights,
    hidden: NodeId,
    noise: NodeId,
    steps: usize,
) -> Result<NodeId> {
    let cond_embed = "flow_lm.flow_net.cond_embed";
    let cond = linear(b, w, hidden, cond_embed, cfg.flow_dim, cfg.cond_dim())?;
    if cfg.flow_type != FlowType::Lsd {
        let v = flow_net(b, cfg, w, cond, noise)?;
        return Ok(match cfg.flow_type {
            FlowType::Pointwise => b.g.add(noise, v),
            _ => v,
        });
    }
    let mut x = noise;
    for i in 0..steps {
        let (from, to) = (i as f32 / steps as f32, (i + 1) as f32 / steps as f32);
        // The times are fixed, so their embedding is a constant.
        let a = time_embedding(cfg, w, 0, from)?;
        let z = time_embedding(cfg, w, 1, to)?;
        let time = a.iter().zip(&z).map(|(a, z)| (a + z) / 2.0).collect();
        let time = b.param(time, &[1, cfg.flow_dim]);
        let y = b.g.add(cond, time);
        let v = flow_net(b, cfg, w, y, x)?;
        let dt = b.scalar(1.0 / steps as f32);
        let dv = b.g.mul(v, dt);
        x = b.g.add(x, dv);
    }
    Ok(x)
}

/// The MLP with adaptive layer norms; `y` is the condition.
fn flow_net(b: &mut Builder, cfg: &FlowLm, w: &Weights, y: NodeId, x: NodeId) -> Result<NodeId> {
    let pre = "flow_lm.flow_net";
    let d = cfg.flow_dim;
    let y = b.g.silu(y);
    let mut h = linear(b, w, x, &format!("{pre}.input_proj"), d, cfg.ldim)?;
    for i in 0..cfg.flow_depth {
        let block = format!("{pre}.res_blocks.{i}");
        let m = modulation(b, w, y, &block, 3, d)?;
        let n = layer_norm(b, w, h, &format!("{block}.in_ln"), HEAD_LN_EPS)?;
        let n = b.g.mul(n, m[1]);
        let n = b.g.add(n, m[0]);
        let n = linear(b, w, n, &format!("{block}.mlp.0"), d, d)?;
        let n = b.g.silu(n);
        let n = linear(b, w, n, &format!("{block}.mlp.2"), d, d)?;
        let n = b.g.mul(n, m[2]);
        h = b.g.add(h, n);
    }
    let last = format!("{pre}.final_layer");
    let m = modulation(b, w, y, &last, 2, d)?;
    let n = b.layer_norm(h, None, HEAD_LN_EPS);
    let n = b.g.mul(n, m[1]);
    let n = b.g.add(n, m[0]);
    linear(b, w, n, &format!("{last}.linear"), cfg.ldim, d)
}

/// Shift, one plus scale and, for `parts` 3, gate. The one is folded into the bias.
fn modulation(
    b: &mut Builder,
    w: &Weights,
    y: NodeId,
    block: &str,
    parts: usize,
    d: usize,
) -> Result<Vec<NodeId>> {
    let name = format!("{block}.adaLN_modulation.1");
    let mut bias = w.f32(&format!("{name}.bias"), &[parts * d])?;
    bias[d..2 * d].iter_mut().for_each(|v| *v += 1.0);
    let weight = w.get(&format!("{name}.weight"), &[parts * d, d])?;
    let all = b.linear(y, weight, Some(bias))?;
    Ok((0..parts).map(|i| b.g.narrow_(all, 1, i * d, d)).collect())
}

/// The embedding of time `t` by embedder `i`.
fn time_embedding(cfg: &FlowLm, w: &Weights, i: usize, t: f32) -> Result<Vec<f32>> {
    let pre = format!("flow_lm.flow_net.time_embed.{i}");
    let half = match w.shape(&format!("{pre}.freqs")) {
        Some([n]) => *n,
        _ => bail!("the checkpoint has no {pre}.freqs"),
    };
    let d = cfg.flow_dim;
    let freqs = w.f32(&format!("{pre}.freqs"), &[half])?;
    let mut x: Vec<f32> = freqs.iter().map(|f| (t * f).cos()).collect();
    x.extend(freqs.iter().map(|f| (t * f).sin()));
    let layer = |x: &[f32], name: &str| -> Result<Vec<f32>> {
        let bias = w.f32(&format!("{pre}.{name}.bias"), &[d])?;
        let weight = w.f32(&format!("{pre}.{name}.weight"), &[d, x.len()])?;
        Ok(matvec(&weight, x, Some(&bias)))
    };
    let h = layer(&x, "mlp.0")?;
    let h: Vec<f32> = h.iter().map(|v| v / (1.0 + (-v).exp())).collect();
    let h = layer(&h, "mlp.2")?;
    let alpha = w.f32(&format!("{pre}.mlp.3.alpha"), &[d])?;
    let n = d as f32;
    let power = match cfg.time_norm {
        TimeNorm::Rms => h.iter().map(|v| v * v).sum::<f32>() / n,
        TimeNorm::RmsVar => {
            let mean = h.iter().sum::<f32>() / n;
            h.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (n - 1.0)
        }
    };
    let r = 1.0 / (power + TIME_NORM_EPS).sqrt();
    Ok(h.iter().zip(&alpha).map(|(v, a)| v * a * r).collect())
}

fn matvec(w: &[f32], x: &[f32], bias: Option<&[f32]>) -> Vec<f32> {
    w.chunks_exact(x.len())
        .enumerate()
        .map(|(i, row)| {
            let dot: f32 = row.iter().zip(x).map(|(a, b)| a * b).sum();
            dot + bias.map_or(0.0, |b| b[i])
        })
        .collect()
}

/// The sum of the conditions, added to every audio row. They are constants of a model.
fn conditions(cfg: &Config, w: &Weights) -> Result<Vec<f32>> {
    let d = cfg.flow_lm.d_model;
    let mut sum = vec![0f32; d];
    for c in &cfg.conditioners {
        let (name, x) = match c {
            Conditioner::Lut {
                name,
                n_bins,
                dim,
                row,
            } => {
                let table = format!("flow_lm.condition_provider.conditioners.{name}.embed.weight");
                let table = w.f32(&table, &[n_bins + 1, *dim])?;
                (name, table[row * dim..(row + 1) * dim].to_vec())
            }
            Conditioner::Continuous {
                name,
                dim,
                max_period,
                position,
            } => {
                let half = dim / 2;
                let phase = |i: usize| position / max_period.powf(i as f32 / (half - 1) as f32);
                let mut x: Vec<f32> = (0..half).map(|i| phase(i).cos()).collect();
                x.extend((0..half).map(|i| phase(i).sin()));
                (name, x)
            }
        };
        let proj = format!("flow_lm.condition_provider.conditioners.{name}.output_proj.weight");
        let row = if w.has(&proj) || x.len() != d {
            matvec(&w.f32(&proj, &[d, x.len()])?, &x, None)
        } else {
            x
        };
        for (s, v) in sum.iter_mut().zip(row) {
            *s += v;
        }
    }
    Ok(sum)
}
