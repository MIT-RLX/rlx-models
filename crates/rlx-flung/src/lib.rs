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

//! [FLUNG](https://huggingface.co/black-forest-labs/flung-8b) — Black Forest
//! Labs' flow-map text diffusion model (`model_type: flung`, `TextDiT`).
//!
//! **Denoiser** (one graph per past-capacity bucket, 128 query rows):
//!
//! ```text
//! x = self_cond_proj([x_t ‖ hint])                   embedding space, 3584 wide
//! c = time_mlp(sin(t)) + ref_time_mlp(sin(t_ref))·[t ≠ 0]     per row
//! per block:  shift, scale, gate = mod(silu c)
//!             h += gate · proj(attn(rope(rms(q)), rope(rms(k)), v))   on (1+scale)·LN(h)+shift
//!             h += gate₂ · W₂(silu(a) · b)                            (a, b) = W₁ (…)
//! logits = head(LN(LN h)),  r = flow_velocity_head(LN h)
//! ```
//!
//! RoPE rotates adjacent pairs (FLUX `EmbedND`, [`RopeStyle::GptJ`]); attention
//! is unmasked over the cached clean past plus the current block. The past
//! K/V are fixed-capacity inputs with an additive key mask, so a whole
//! generation compiles a few graphs.
//!
//! **Sampler** ([`Flung::generate`]): the prompt is placed on the 128-token
//! block grid and cached chunk by chunk as clean tokens (`t = 0`,
//! self-conditioned on themselves); each reply block starts from Gaussian
//! noise and is denoised over `t = 1 → 0.01` (linear): SDE backtrack with fresh
//! noise, one flow-map forward to `t_next`, clean estimate `x̂₀ =
//! E[embedding]` under `softmax(top_p(logits / T))`, then re-noise to `t_next`
//! (or, past the last noisy level, the Euler jump with the flow velocity), and
//! commit by argmax — early once the argmax holds for `stable_stop` steps.
//! Gaussian draws come from a [`Noise`] source, so a run can be replayed.

use anyhow::{Context, Result, anyhow, bail};
use rlx_ir::NodeId;
use rlx_ir::infer::GraphExt;
use rlx_ir::op::RopeStyle;
use rlx_lfm3_audio::graph::{self, Gb, WeightStorage};
use rlx_runtime::{CompiledGraph, Device};
use std::path::{Path, PathBuf};

/// Tokens per semi-autoregressive block (the training block size).
pub const BLOCK: usize = 128;
const LN_EPS: f32 = 1e-6;
const SDE_GAMMA: f32 = 5.0;
const T_MIN: f32 = 0.01;
const EPS_MIN: f32 = 0.001;
const FLOW_RESIDUAL_SCALE: f32 = 1.0;
/// Prompt + reply tokens (the training sequence length).
pub const MAX_CONTEXT: usize = 16384;
const MASKED: f32 = -1e30;

/// The structural fields of a FLUNG `config.json`.
#[derive(Clone, Debug)]
pub struct FlungConfig {
    pub d_model: usize,
    pub n_heads: usize,
    pub depth: usize,
    pub vocab_size: usize,
    /// Width of the embedding-space state the denoiser reads and writes.
    pub rep_dim: usize,
    /// Clean states are `normalize(embedding) · embed_scale`.
    pub embed_scale: f32,
    pub time_embed_dim: usize,
    pub rope_theta: f64,
    /// SwiGLU width: `⌊(swiglu_mult · d_model + 63) / 64⌋ · 64`.
    pub mlp_width: usize,
}

impl FlungConfig {
    pub fn from_json(v: &serde_json::Value) -> Result<Self> {
        let s = |k: &str| v[k].as_str().unwrap_or_default().to_string();
        let b = |k: &str| v[k].as_bool();
        if s("model_type") != "flung" {
            bail!("flung: model_type {}", v["model_type"]);
        }
        for (k, want) in [
            ("rep_mode", "embedding"),
            ("input_norm", "none"),
            ("mlp_type", "swiglu"),
        ] {
            if s(k) != want {
                bail!("flung: {k} = {:?}; only {want:?} is wired", s(k));
            }
        }
        for (k, want) in [
            ("self_conditioning", true),
            ("flow_map", true),
            ("linear_bias", false),
        ] {
            if b(k) != Some(want) {
                bail!("flung: {k} = {:?}; only {want} is wired", v[k]);
            }
        }
        let n = |k: &str| {
            v[k].as_u64()
                .map(|x| x as usize)
                .ok_or_else(|| anyhow!("flung: config has no {k}"))
        };
        let cfg = Self {
            d_model: n("d_model")?,
            n_heads: n("n_heads")?,
            depth: n("depth")?,
            vocab_size: n("vocab_size")?,
            rep_dim: n("embed_rep_dim")?,
            embed_scale: v["embed_scale"].as_f64().unwrap_or(1.0) as f32,
            time_embed_dim: n("time_embed_dim")?,
            rope_theta: v["rope_theta"].as_f64().unwrap_or(10000.0),
            mlp_width: 0,
        };
        let mult = v["swiglu_mult"].as_f64().unwrap_or(8.0 / 3.0);
        let cfg = Self {
            mlp_width: (((mult * cfg.d_model as f64 + 63.0) / 64.0).floor() * 64.0) as usize,
            ..cfg
        };
        if !cfg.d_model.is_multiple_of(cfg.n_heads) || !cfg.head_dim().is_multiple_of(2) {
            bail!("flung: d_model {} / {} heads", cfg.d_model, cfg.n_heads);
        }
        Ok(cfg)
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }
}

/// The overridable sampling settings (`generation_config.json`).
#[derive(Clone, Debug)]
pub struct SampleSettings {
    /// Denoising steps per block (≥ 2).
    pub steps: usize,
    /// Commit a block once its argmax is unchanged for this many steps (0 = off).
    pub stable_stop: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub max_new_tokens: usize,
}

impl Default for SampleSettings {
    fn default() -> Self {
        Self {
            steps: 64,
            stable_stop: 4,
            temperature: 0.3,
            top_p: 0.9,
            max_new_tokens: 2048,
        }
    }
}

/// Gaussian draws for the sampler, in the order the reference draws them.
pub trait Noise {
    fn fill(&mut self, out: &mut [f32]);
}

/// A seeded standard-normal source (SplitMix64 + Box–Muller). Not the
/// reference's torch generator: same distribution, different draws.
pub struct SeededNoise(u64);

impl SeededNoise {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
}

impl Noise for SeededNoise {
    fn fill(&mut self, out: &mut [f32]) {
        for pair in out.chunks_mut(2) {
            let (u1, u2) = (self.uniform(), self.uniform());
            let r = (-2.0 * u1.ln()).sqrt();
            let a = std::f64::consts::TAU * u2;
            pair[0] = (r * a.cos()) as f32;
            if let Some(b) = pair.get_mut(1) {
                *b = (r * a.sin()) as f32;
            }
        }
    }
}

/// What a forward returns: logits `[rows, vocab]`, flow velocity
/// `[rows, rep_dim]`, and, for a commit, each layer's K and V `[rows, d_model]`.
struct Out {
    logits: Vec<f32>,
    flow: Vec<f32>,
    kv: Vec<Vec<f32>>,
}

/// The clean K/V cache: per layer, K then V, `len × d_model` each.
struct Cache {
    kv: Vec<Vec<f32>>,
    len: usize,
}

/// A FLUNG checkpoint.
pub struct Flung {
    cfg: FlungConfig,
    dir: PathBuf,
    device: Device,
    storage: WeightStorage,
    /// `normalize(embed_table) · embed_scale`, `vocab × rep_dim`.
    table: Vec<f32>,
    mlp_width: usize,
    /// `(capacity, with_kv, graph)`.
    graphs: Vec<(usize, bool, CompiledGraph)>,
}

impl Flung {
    /// Open a checkpoint directory (`config.json` + `model.safetensors`).
    pub fn open(dir: &Path, device: Device) -> Result<Self> {
        let raw = std::fs::read_to_string(dir.join("config.json"))
            .with_context(|| format!("reading {}", dir.join("config.json").display()))?;
        let cfg = FlungConfig::from_json(&serde_json::from_str(&raw)?)?;
        let mut w = loader(dir)?;
        let (emb, shape) = w.take("embed_table.weight")?;
        if shape != [cfg.vocab_size, cfg.rep_dim] {
            bail!("flung: embed_table is {shape:?}");
        }
        let mut table = emb;
        for row in table.chunks_mut(cfg.rep_dim) {
            let n = row.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            row.iter_mut().for_each(|x| *x *= cfg.embed_scale / n);
        }
        let mlp_width = cfg.mlp_width;
        Ok(Self {
            cfg,
            dir: dir.to_path_buf(),
            device,
            storage: WeightStorage::from_env().unwrap_or(WeightStorage::Auto),
            table,
            mlp_width,
            graphs: Vec::new(),
        })
    }

    pub fn config(&self) -> &FlungConfig {
        &self.cfg
    }

    /// Clean states of `ids`: their normalized, scaled embeddings.
    pub fn clean_states(&self, ids: &[u32]) -> Vec<f32> {
        let r = self.cfg.rep_dim;
        let mut out = Vec::with_capacity(ids.len() * r);
        for &id in ids {
            out.extend_from_slice(&self.table[id as usize * r..][..r]);
        }
        out
    }

    /// One denoiser forward over `rows ≤ 128` rows at positions `pos`, after
    /// the cached past: `x`, `hint` are `rows × rep_dim`; `t_ref` = `None` for
    /// clean tokens.
    fn forward(
        &mut self,
        cache: &Cache,
        x: &[f32],
        hint: &[f32],
        t: f32,
        t_ref: Option<f32>,
        pos: &[usize],
        with_kv: bool,
    ) -> Result<Out> {
        let c = self.cfg.clone();
        let rows = pos.len();
        let (r, d, hd, td) = (c.rep_dim, c.d_model, c.head_dim(), c.time_embed_dim);
        let cap = capacity(cache.len);
        let theta = c.rope_theta;
        let gi = self.ensure(cap, with_kv)?;
        let pad = |v: &[f32], w: usize| {
            let mut p = v.to_vec();
            p.resize(BLOCK * w, 0.0);
            p
        };
        let temb = pad(&time_rows(t, rows, td), td);
        let rtemb = pad(&time_rows(t_ref.unwrap_or(0.0), rows, td), td);
        let gate = vec![
            if t_ref.is_some() && t != 0.0 {
                1.0
            } else {
                0.0
            };
            BLOCK
        ];
        let (cos, sin) = rope_rows(pos, hd, theta);
        let (cos, sin) = (pad(&cos, hd / 2), pad(&sin, hd / 2));
        let mut bias = vec![MASKED; BLOCK * (cap + BLOCK)];
        for row in bias.chunks_mut(cap + BLOCK) {
            row[..cache.len].fill(0.0);
            row[cap..cap + rows].fill(0.0);
        }
        let past: Vec<Vec<f32>> = cache
            .kv
            .iter()
            .map(|v| {
                let mut p = v.clone();
                p.resize(cap * d, 0.0);
                p
            })
            .collect();
        let (xs, hs) = (pad(x, r), pad(hint, r));
        let mut feeds: Vec<(String, &[f32])> = vec![
            ("x".into(), &xs),
            ("hint".into(), &hs),
            ("temb".into(), &temb),
            ("rtemb".into(), &rtemb),
            ("ref_gate".into(), &gate),
            ("cos".into(), &cos),
            ("sin".into(), &sin),
            ("key_bias".into(), &bias),
        ];
        if cap > 0 {
            for (i, kv) in past.iter().enumerate() {
                let tag = if i % 2 == 0 { "k" } else { "v" };
                feeds.push((format!("past_{tag}{}", i / 2), kv));
            }
        }
        let feeds: Vec<(&str, &[f32])> = feeds.iter().map(|(n, v)| (n.as_str(), *v)).collect();
        let mut outs = self.graphs[gi].2.run(&feeds).into_iter();
        let mut next = |what: &str| {
            outs.next()
                .ok_or_else(|| anyhow!("flung: no {what} output"))
        };
        let logits = next("logits")?[..rows * c.vocab_size].to_vec();
        let flow = next("flow")?[..rows * r].to_vec();
        let kv = if with_kv {
            (0..2 * c.depth)
                .map(|_| Ok(next("K/V")?[..rows * d].to_vec()))
                .collect::<Result<_>>()?
        } else {
            Vec::new()
        };
        Ok(Out { logits, flow, kv })
    }

    /// Index of the compiled graph for `(cap, with_kv)`, built on first use.
    fn ensure(&mut self, cap: usize, with_kv: bool) -> Result<usize> {
        if let Some(i) = self
            .graphs
            .iter()
            .position(|(c, k, _)| *c == cap && *k == with_kv)
        {
            return Ok(i);
        }
        let mut w = loader(&self.dir)?;
        let mut gb =
            Gb::new("flung", &mut w, self.storage).dense_only(graph::dense_only(self.device));
        build(&mut gb, &self.cfg, self.mlp_width, cap, with_kv)?;
        let compiled = graph::compile(gb, self.device, &self.dir)?;
        self.graphs.push((cap, with_kv, compiled));
        Ok(self.graphs.len() - 1)
    }

    /// Run clean tokens through the model and append their K/V to `cache`.
    fn commit(&mut self, cache: &mut Cache, ids: &[u32], pos: &[usize]) -> Result<()> {
        let clean = self.clean_states(ids);
        let out = self.forward(cache, &clean, &clean, 0.0, None, pos, true)?;
        for (dst, new) in cache.kv.iter_mut().zip(out.kv) {
            dst.extend_from_slice(&new);
        }
        cache.len += ids.len();
        Ok(())
    }

    /// One denoiser forward for checks: `x`, `hint` over `pos`, after a past of
    /// clean `past_ids` at `past_pos`. Returns logits, flow velocity and, per
    /// layer, this block's K and V.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_once(
        &mut self,
        past_ids: &[u32],
        past_pos: &[usize],
        x: &[f32],
        hint: &[f32],
        t: f32,
        t_ref: f32,
        pos: &[usize],
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<Vec<f32>>)> {
        let mut cache = self.empty_cache();
        if !past_ids.is_empty() {
            self.commit(&mut cache, past_ids, past_pos)?;
        }
        let out = self.forward(&cache, x, hint, t, Some(t_ref), pos, true)?;
        Ok((out.logits, out.flow, out.kv))
    }

    fn empty_cache(&self) -> Cache {
        Cache {
            kv: vec![Vec::new(); 2 * self.cfg.depth],
            len: 0,
        }
    }

    /// Reply to a rendered prompt; stops after the block that contains
    /// `end_id`. Returns every committed id (the block with `end_id` included).
    pub fn generate(
        &mut self,
        prompt: &[u32],
        end_id: u32,
        s: &SampleSettings,
        noise: &mut dyn Noise,
    ) -> Result<Vec<u32>> {
        if s.steps < 2 || s.stable_stop > s.steps {
            bail!("flung: steps ≥ 2 and stable_stop ≤ steps");
        }
        let budget = s
            .max_new_tokens
            .min(MAX_CONTEXT.saturating_sub(prompt.len()));
        if budget == 0 {
            bail!("flung: prompt fills the {MAX_CONTEXT}-token context");
        }
        let pad = (BLOCK - prompt.len() % BLOCK) % BLOCK;
        let mut cache = self.empty_cache();
        let mut start = 0;
        while start < prompt.len() {
            let end = prompt.len().min(start + BLOCK - (pad + start) % BLOCK);
            let pos: Vec<usize> = (pad + start..pad + end).collect();
            self.commit(&mut cache, &prompt[start..end], &pos)?;
            start = end;
        }
        let mut out: Vec<u32> = Vec::new();
        while out.len() < budget {
            let s0 = pad + prompt.len() + out.len();
            let pos: Vec<usize> = (s0..s0 + BLOCK.min(budget - out.len())).collect();
            let ids = self.sample_block(&cache, &pos, s, noise)?;
            out.extend_from_slice(&ids);
            if ids.contains(&end_id) || out.len() >= budget {
                break;
            }
            self.commit(&mut cache, &ids, &pos)?;
        }
        Ok(out)
    }

    fn sample_block(
        &mut self,
        cache: &Cache,
        pos: &[usize],
        s: &SampleSettings,
        noise: &mut dyn Noise,
    ) -> Result<Vec<u32>> {
        let (rows, r, v) = (pos.len(), self.cfg.rep_dim, self.cfg.vocab_size);
        let mut x = vec![0f32; rows * r];
        noise.fill(&mut x);
        let mut hint = vec![0f32; rows * r];
        let mut z = vec![0f32; rows * r];
        let grid: Vec<f32> = linspace(1.0, T_MIN, s.steps + 1);
        let (mut prev, mut unchanged) = (None::<Vec<u32>>, 0usize);
        for i in 0..s.steps {
            let (mut t, tn) = (grid[i], grid[i + 1]);
            if t > EPS_MIN {
                let a = (1.0 - SDE_GAMMA * (t - tn).max(0.0)).clamp(0.0, 1.0);
                let s_ = 1.0 - a * (1.0 - t);
                let std = (s_ * s_ - (a * t) * (a * t)).max(0.0).sqrt();
                noise.fill(&mut z);
                x.iter_mut()
                    .zip(&z)
                    .for_each(|(x, z)| *x = a * *x + std * z);
                t = s_;
            }
            let out = self.forward(cache, &x, &hint, t, Some(tn), pos, false)?;
            let ids: Vec<u32> = out.logits.chunks(v).map(|row| argmax(row) as u32).collect();
            if let Some(p) = &prev {
                unchanged = if *p == ids { unchanged + 1 } else { 0 };
            }
            if i == s.steps - 1 {
                return Ok(ids);
            }
            let x0 = self.clean_estimate(&out.logits, rows, s.temperature, s.top_p);
            if tn > EPS_MIN {
                noise.fill(&mut z);
                for ((x, x0), z) in x.iter_mut().zip(&x0).zip(&z) {
                    *x = (1.0 - tn) * x0 + tn * z;
                }
            } else {
                let tc = t.max(EPS_MIN);
                for ((x, x0), f) in x.iter_mut().zip(&x0).zip(&out.flow) {
                    *x += ((*x - x0) / tc + FLOW_RESIDUAL_SCALE * f) * (tn - t);
                }
            }
            hint = x0;
            let stop = s.stable_stop > 0 && unchanged >= s.stable_stop;
            prev = Some(ids.clone());
            if stop {
                return Ok(ids);
            }
        }
        unreachable!("the last step returns")
    }

    /// `x̂₀ = Σ p_j · table[j]` under `softmax(top_p(logits / T))`, per row.
    fn clean_estimate(&self, logits: &[f32], rows: usize, temp: f32, top_p: f32) -> Vec<f32> {
        let (v, r) = (self.cfg.vocab_size, self.cfg.rep_dim);
        let mut out = vec![0f32; rows * r];
        for (row, dst) in logits.chunks(v).zip(out.chunks_mut(r)) {
            for (j, p) in top_p_probs(row, temp, top_p) {
                let e = &self.table[j * r..][..r];
                dst.iter_mut().zip(e).for_each(|(d, e)| *d += p * e);
            }
        }
        out
    }
}

/// Every tensor of a FLUNG checkpoint, with the shape `cfg` implies (the
/// embedding-space checkpoints this crate reads: `rep_dim == d_model`, so no
/// `input_head`).
pub fn expected_tensors(c: &FlungConfig) -> Vec<(String, Vec<usize>)> {
    let (d, r, v, t, f, hd) = (
        c.d_model,
        c.rep_dim,
        c.vocab_size,
        c.time_embed_dim,
        c.mlp_width,
        c.head_dim(),
    );
    let mut out = vec![
        ("embed_table.weight".to_string(), vec![v, r]),
        ("self_cond_proj.weight".into(), vec![r, 2 * r]),
        ("self_cond_proj.bias".into(), vec![r]),
        ("output_head.proj.weight".into(), vec![v, d]),
        ("output_head.proj.bias".into(), vec![v]),
        ("flow_velocity_head.weight".into(), vec![r, d]),
        ("flow_velocity_head.bias".into(), vec![r]),
    ];
    if r != d {
        out.push(("input_head.proj.weight".into(), vec![d, r]));
    }
    for p in ["time_embed", "ref_time_embed"] {
        out.push((format!("{p}.mlp.in_layer.weight"), vec![d, t]));
        out.push((format!("{p}.mlp.in_layer.bias"), vec![d]));
        out.push((format!("{p}.mlp.out_layer.weight"), vec![d, d]));
        out.push((format!("{p}.mlp.out_layer.bias"), vec![d]));
    }
    for i in 0..c.depth {
        let b = format!("blocks.{i}.");
        out.extend([
            (format!("{b}attn.qkv.weight"), vec![3 * d, d]),
            (format!("{b}attn.proj.weight"), vec![d, d]),
            (format!("{b}attn.norm.query_norm.scale"), vec![hd]),
            (format!("{b}attn.norm.key_norm.scale"), vec![hd]),
            (format!("{b}mlp.0.weight"), vec![2 * f, d]),
            (format!("{b}mlp.2.weight"), vec![d, f]),
            (format!("{b}mod1.lin.weight"), vec![3 * d, d]),
            (format!("{b}mod2.lin.weight"), vec![3 * d, d]),
        ]);
    }
    out
}

/// `(token, probability)` of `softmax(top_p(logits / temp))`: the smallest
/// top-ranked set whose mass (under `softmax(logits / temp)`) reaches `p`,
/// renormalized; the top token is always kept.
pub fn top_p_probs(logits: &[f32], temp: f32, p: f32) -> Vec<(usize, f32)> {
    let z: Vec<f32> = logits.iter().map(|l| l / temp).collect();
    let max = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = z.iter().map(|l| (l - max).exp()).collect();
    let sum: f32 = e.iter().sum();
    let mut order: Vec<usize> = (0..z.len()).collect();
    if p < 1.0 {
        // Only tokens that can fall inside the nucleus need ranking: any token
        // below `(1 − p) / V` of the mass cannot be reached before `p`.
        let floor = sum * (1.0 - p) / z.len() as f32;
        order.retain(|&j| e[j] >= floor);
    }
    order.sort_by(|&a, &b| z[b].total_cmp(&z[a]).then(a.cmp(&b)));
    let mut kept = Vec::new();
    let mut mass = 0f32;
    for &j in &order {
        // Drop rule: cumulative mass *before* this token already exceeds p.
        if !kept.is_empty() && p < 1.0 && mass / sum > p {
            break;
        }
        kept.push(j);
        mass += e[j];
    }
    let total: f32 = kept.iter().map(|&j| e[j]).sum();
    kept.into_iter().map(|j| (j, e[j] / total)).collect()
}

fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in row.iter().enumerate() {
        if x > row[best] {
            best = i;
        }
    }
    best
}

fn linspace(a: f32, b: f32, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| a + (b - a) * i as f32 / (n - 1) as f32)
        .collect()
}

/// Past capacity bucket: 0, then powers of two from 128.
fn capacity(len: usize) -> usize {
    if len == 0 {
        0
    } else {
        len.next_power_of_two().max(BLOCK)
    }
}

/// `[cos(t·f) ‖ sin(t·f)]`, `f_i = 10000^(−i/half)`, for `rows` equal rows.
fn time_rows(t: f32, rows: usize, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut row = vec![0f32; dim];
    for i in 0..half {
        let f = (-(10000f32).ln() * i as f32 / half as f32).exp();
        row[i] = (t * f).cos();
        row[half + i] = (t * f).sin();
    }
    row.repeat(rows)
}

/// cos/sin `[rows, hd/2]` at `pos`; `ω_i = θ^(−2i/hd)` in f64, as the release.
fn rope_rows(pos: &[usize], hd: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = hd / 2;
    let (mut c, mut s) = (
        Vec::with_capacity(pos.len() * half),
        Vec::with_capacity(pos.len() * half),
    );
    for &p in pos {
        for i in 0..half {
            let a = p as f64 / theta.powf((2 * i) as f64 / hd as f64);
            c.push(a.cos() as f32);
            s.push(a.sin() as f32);
        }
    }
    (c, s)
}

fn loader(dir: &Path) -> Result<Box<dyn rlx_core::weight_loader::WeightLoader>> {
    rlx_core::weight_loader::load_from_path(
        dir.to_str()
            .ok_or_else(|| anyhow!("flung: non-UTF-8 path"))?,
    )
}

/// The denoiser over [`BLOCK`] rows after a past of capacity `cap`.
fn build(gb: &mut Gb, c: &FlungConfig, ff: usize, cap: usize, with_kv: bool) -> Result<()> {
    let (l, r, d, h, hd, td) = (
        BLOCK,
        c.rep_dim,
        c.d_model,
        c.n_heads,
        c.head_dim(),
        c.time_embed_dim,
    );
    let x = gb.input("x", &[l, r]);
    let hint = gb.input("hint", &[l, r]);
    let temb = gb.input("temb", &[l, td]);
    let rtemb = gb.input("rtemb", &[l, td]);
    let ref_gate = gb.input("ref_gate", &[l, 1]);
    let cos = gb.input("cos", &[l, hd / 2]);
    let sin = gb.input("sin", &[l, hd / 2]);
    let bias = gb.input("key_bias", &[l, cap + l]);

    let xh = gb.g.concat_(vec![x, hint], 1);
    let xin = gb.linear_bias(xh, "self_cond_proj.weight", "self_cond_proj.bias", l)?;
    let mut hs = if r == d {
        xin
    } else {
        gb.linear(xin, "input_head.proj.weight", l)?
    };
    let t0 = time_mlp(gb, temb, "time_embed", l)?;
    let t1 = time_mlp(gb, rtemb, "ref_time_embed", l)?;
    let t1 = gb.g.mul(t1, ref_gate);
    let cond = gb.g.add(t0, t1);
    let sc = gb.g.silu(cond);

    let mut kv_out = Vec::new();
    for i in 0..c.depth {
        let b = format!("blocks.{i}.");
        let (sh1, s1, g1) = modulation(gb, sc, &format!("{b}mod1.lin.weight"), d, l)?;
        let hn = modulated_ln(gb, hs, s1, sh1, d);
        let qkv = gb.linear(hn, &format!("{b}attn.qkv.weight"), l)?;
        let q = gb.g.narrow_(qkv, 1, 0, d);
        let k = gb.g.narrow_(qkv, 1, d, d);
        let v = gb.g.narrow_(qkv, 1, 2 * d, d);
        let q = head_rms(gb, q, &format!("{b}attn.norm.query_norm.scale"), l, h, hd)?;
        let k = head_rms(gb, k, &format!("{b}attn.norm.key_norm.scale"), l, h, hd)?;
        let q = gb.g.rope_styled(q, cos, sin, hd, RopeStyle::GptJ);
        let k = gb.g.rope_styled(k, cos, sin, hd, RopeStyle::GptJ);
        if with_kv {
            kv_out.push(k);
            kv_out.push(v);
        }
        let (ka, va) = if cap > 0 {
            let pk = gb.input(&format!("past_k{i}"), &[cap, d]);
            let pv = gb.input(&format!("past_v{i}"), &[cap, d]);
            (gb.g.concat_(vec![pk, k], 0), gb.g.concat_(vec![pv, v], 0))
        } else {
            (k, v)
        };
        let a = attention(gb, q, ka, va, bias, l, cap + l, h, hd);
        let o = gb.linear(a, &format!("{b}attn.proj.weight"), l)?;
        let o = gb.g.mul(o, g1);
        hs = gb.g.add(hs, o);

        let (sh2, s2, g2) = modulation(gb, sc, &format!("{b}mod2.lin.weight"), d, l)?;
        let hn = modulated_ln(gb, hs, s2, sh2, d);
        let u = gb.linear(hn, &format!("{b}mlp.0.weight"), l)?;
        let a1 = gb.g.narrow_(u, 1, 0, ff);
        let a2 = gb.g.narrow_(u, 1, ff, ff);
        let a1 = gb.g.silu(a1);
        let act = gb.g.mul(a1, a2);
        let m = gb.linear(act, &format!("{b}mlp.2.weight"), l)?;
        let m = gb.g.mul(m, g2);
        hs = gb.g.add(hs, m);
    }
    let hf = layer_norm(gb, hs, d);
    let hh = layer_norm(gb, hf, d);
    let logits = gb.linear_bias(hh, "output_head.proj.weight", "output_head.proj.bias", l)?;
    let flow = gb.linear_bias(
        hf,
        "flow_velocity_head.weight",
        "flow_velocity_head.bias",
        l,
    )?;
    let mut outs = vec![logits, flow];
    outs.extend(kv_out);
    gb.g.set_outputs(outs);
    Ok(())
}

fn time_mlp(gb: &mut Gb, e: NodeId, p: &str, l: usize) -> Result<NodeId> {
    let a = gb.linear_bias(
        e,
        &format!("{p}.mlp.in_layer.weight"),
        &format!("{p}.mlp.in_layer.bias"),
        l,
    )?;
    let a = gb.g.silu(a);
    gb.linear_bias(
        a,
        &format!("{p}.mlp.out_layer.weight"),
        &format!("{p}.mlp.out_layer.bias"),
        l,
    )
}

fn modulation(
    gb: &mut Gb,
    sc: NodeId,
    key: &str,
    d: usize,
    l: usize,
) -> Result<(NodeId, NodeId, NodeId)> {
    let m = gb.linear(sc, key, l)?;
    Ok((
        gb.g.narrow_(m, 1, 0, d),
        gb.g.narrow_(m, 1, d, d),
        gb.g.narrow_(m, 1, 2 * d, d),
    ))
}

fn layer_norm(gb: &mut Gb, x: NodeId, d: usize) -> NodeId {
    let ones = gb.shared(&format!("flung.ones.{d}"), &[d], || vec![1.0; d]);
    let zeros = gb.shared(&format!("flung.zeros.{d}"), &[d], || vec![0.0; d]);
    let shape = gb.g.shape(x).clone();
    gb.g.layer_norm(x, ones, zeros, -1, LN_EPS, shape)
}

/// `(1 + scale) · LN(x) + shift`.
fn modulated_ln(gb: &mut Gb, x: NodeId, scale: NodeId, shift: NodeId, d: usize) -> NodeId {
    let n = layer_norm(gb, x, d);
    let ns = gb.g.mul(n, scale);
    let a = gb.g.add(n, ns);
    gb.g.add(a, shift)
}

fn head_rms(gb: &mut Gb, x: NodeId, key: &str, l: usize, h: usize, hd: usize) -> Result<NodeId> {
    let r = gb.g.reshape_(x, vec![(l * h) as i64, hd as i64]);
    let n = gb.rms(r, key, 1e-6)?;
    Ok(gb.g.reshape_(n, vec![l as i64, (h * hd) as i64]))
}

/// Unmasked multi-head attention of `l` queries over `kv` keys, plus an
/// additive key bias `[l, kv]` (0 or [`MASKED`]).
#[allow(clippy::too_many_arguments)]
fn attention(
    gb: &mut Gb,
    q: NodeId,
    k: NodeId,
    v: NodeId,
    bias: NodeId,
    l: usize,
    kv: usize,
    h: usize,
    hd: usize,
) -> NodeId {
    let (l, kv, h, hd) = (l as i64, kv as i64, h as i64, hd as i64);
    let q = gb.g.reshape_(q, vec![l, h, hd]);
    let q = gb.g.transpose_(q, vec![1, 0, 2]);
    let k = gb.g.reshape_(k, vec![kv, h, hd]);
    let k = gb.g.transpose_(k, vec![1, 2, 0]);
    let scores = gb.g.mm(q, k);
    let scale = gb.shared(&format!("flung.attn_scale.{hd}"), &[1], || {
        vec![(hd as f32).powf(-0.5)]
    });
    let scores = gb.g.mul(scores, scale);
    let scores = gb.g.add(scores, bias);
    let p = gb.g.sm(scores, -1);
    let v = gb.g.reshape_(v, vec![kv, h, hd]);
    let v = gb.g.transpose_(v, vec![1, 0, 2]);
    let o = gb.g.mm(p, v);
    let o = gb.g.transpose_(o, vec![1, 0, 2]);
    gb.g.reshape_(o, vec![l, h * hd])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_p_keeps_the_nucleus_and_renormalizes() {
        // probs 0.5, 0.3, 0.15, 0.05 at T = 1 (logits are their logs).
        let l: Vec<f32> = [0.5f32, 0.3, 0.15, 0.05].iter().map(|p| p.ln()).collect();
        let k = top_p_probs(&l, 1.0, 0.7);
        assert_eq!(k.iter().map(|x| x.0).collect::<Vec<_>>(), vec![0, 1]);
        assert!((k[0].1 - 0.625).abs() < 1e-6);
        let k = top_p_probs(&l, 1.0, 0.9);
        assert_eq!(k.len(), 3);
        assert_eq!(top_p_probs(&l, 1.0, 0.1).len(), 1);
    }

    #[test]
    fn capacity_buckets() {
        assert_eq!(capacity(0), 0);
        assert_eq!(capacity(5), 128);
        assert_eq!(capacity(129), 256);
    }
}
