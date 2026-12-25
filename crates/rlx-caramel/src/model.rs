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

//! The network over latents. One step makes a patch of latent frames from noise with the flow
//! transformer, encodes the patch and feeds it to two language models, whose outputs steer the
//! next patch and say when to stop.
//!
//! The language models keep their keys and values on the host, in a cache of fixed capacity.
//! There is a graph for one row of each take, and one for [`PREFILL`] rows of text. The
//! second needs the first's weights, so where graphs cannot share them the text goes through
//! the first one row at a time, with the same result.

use std::collections::HashMap;

use anyhow::{Result, bail, ensure};
use rlx_core::AssetSource;
use rlx_ir::infer::GraphExt;
use rlx_ir::op::Activation;
use rlx_runtime::{CompiledGraph, Device};

use crate::config::{Config, Rope};
use crate::graph::{Builder, MASKED, Past, matrix, new_scope, run};
use crate::weights::{Table, Weights};

/// Rows of text for each run of the text graph.
pub const PREFILL: usize = 32;
const SMALLEST: usize = 256;
/// The capacity where only one graph can hold the weights, and the largest that is kept for
/// shorter texts. It has room for the longest piece of text the default options make.
const ONLY: usize = 1024;

/// Whether several graphs of a model can use one copy of its weights.
pub fn shares_weights(device: Device) -> bool {
    device == Device::Cpu && cfg!(unix)
}

/// Keys and values of the rows so far, for `takes` takes that go on at the same pace.
#[derive(Clone)]
pub struct Cache {
    /// Keys, then values, of each layer: `[takes * kv heads, capacity, head]`.
    rows: Vec<Vec<f32>>,
    pub len: usize,
    capacity: usize,
    takes: usize,
    heads: usize,
    width: usize,
}

impl Cache {
    /// Put `n` of the `t` rows of each of `new` after the others, for the takes from `take` on.
    fn write(&mut self, new: &[Vec<f32>], t: usize, n: usize, take: usize) {
        let w = self.width;
        for (all, new) in self.rows.iter_mut().zip(new) {
            for (h, new) in new.chunks_exact(t * w).enumerate() {
                let at = ((take * self.heads + h) * self.capacity + self.len) * w;
                all[at..at + n * w].copy_from_slice(&new[..n * w]);
            }
        }
    }

    /// The same rows for each of `takes` takes, with room for `capacity`.
    fn spread(&self, takes: usize, capacity: usize) -> Self {
        let w = self.width;
        let copy = |x: &Vec<f32>| {
            let mut out = vec![0.0; takes * self.heads * capacity * w];
            for (h, out) in out.chunks_exact_mut(capacity * w).enumerate() {
                let from = (h % (self.takes * self.heads)) * self.capacity * w;
                out[..self.len * w].copy_from_slice(&x[from..from + self.len * w]);
            }
            out
        };
        Self {
            rows: self.rows.iter().map(copy).collect(),
            capacity,
            takes,
            ..*self
        }
    }
}

/// What the language models say after a row, take by take.
#[derive(Debug, Clone, PartialEq)]
pub struct State {
    /// Two rows for the flow transformer.
    pub steer: Vec<f32>,
    /// The scores for going on and for stopping.
    pub stop: Vec<f32>,
}

impl State {
    fn spread(&self, takes: usize) -> Self {
        Self {
            steer: self.steer.repeat(takes),
            stop: self.stop.repeat(takes),
        }
    }

    pub fn stops(&self, take: usize) -> bool {
        self.stop[2 * take + 1] > self.stop[2 * take]
    }
}

/// How noise becomes a patch.
#[derive(Debug, Clone, PartialEq)]
pub struct Schedule {
    /// For each step its time row, guidance and length.
    pub steps: Vec<(Vec<f32>, f32, f32)>,
}

pub struct Model {
    cfg: Config,
    device: Device,
    scope: String,
    weights: Weights<'static>,
    embed: Table,
    time: CompiledGraph,
    /// By takes.
    encoder: HashMap<usize, CompiledGraph>,
    flow: HashMap<usize, CompiledGraph>,
    /// By takes and rows, for the capacity.
    lm: HashMap<(usize, usize), CompiledGraph>,
    capacity: usize,
}

impl Model {
    /// Check and take in all of `weights`. `source` is where to read them again.
    pub fn new(
        cfg: &Config,
        weights: Weights<'_>,
        source: Option<(AssetSource, String)>,
        device: Device,
    ) -> Result<Self> {
        let scope = new_scope();
        let capacity = match shares_weights(device) {
            true => SMALLEST,
            false => ONLY.min(cfg.max_length),
        };
        let w = &weights;
        let embed = w.table("base_lm.embed_tokens.weight", cfg.vocab, cfg.base.hidden)?;
        let lm = lm_graph(cfg, w, 1, 1, capacity, device, &scope)?;
        let encoder = encoder_graph(cfg, w, 1, device, &scope)?;
        let flow = flow_graph(cfg, w, 1, device, &scope)?;
        let time = time_graph(cfg, w, device, &scope)?;
        weights.check_all_used()?;
        Ok(Self {
            cfg: cfg.clone(),
            device,
            scope,
            weights: weights.close(source),
            embed,
            time,
            encoder: HashMap::from([(1, encoder)]),
            flow: HashMap::from([(1, flow)]),
            lm: HashMap::from([((1, 1), lm)]),
            capacity,
        })
    }

    /// The most rows a cache can grow to.
    pub fn longest(&self) -> usize {
        match shares_weights(self.device) {
            true => self.cfg.max_length,
            false => self.capacity,
        }
    }

    /// Compile what `takes` takes of up to `rows` rows need.
    pub fn prepare(&mut self, takes: usize, rows: usize) -> Result<()> {
        ensure!(rows <= self.longest(), "{rows} rows are too many");
        let fitting = rows.next_power_of_two().max(SMALLEST).min(self.longest());
        if rows > self.capacity || (self.capacity > ONLY && fitting < self.capacity) {
            // Before the new ones are made; one stays to hold the weights.
            self.lm.retain(|k, _| *k == (1, 1));
            let graph = self.build_lm(1, 1, fitting)?;
            self.lm.insert((1, 1), graph);
            // Only now, so that after an error the capacity is still that of the graph.
            self.capacity = fitting;
        }
        if shares_weights(self.device) {
            for key in [(1, PREFILL), (takes, 1)] {
                if !self.lm.contains_key(&key) {
                    let graph = self.build_lm(key.0, key.1, self.capacity)?;
                    self.lm.insert(key, graph);
                }
            }
            let (cfg, w, device) = (&self.cfg, &self.weights, self.device);
            if !self.flow.contains_key(&takes) {
                let flow = flow_graph(cfg, w, takes, device, &self.scope)?;
                let encoder = encoder_graph(cfg, w, takes, device, &self.scope)?;
                self.flow.insert(takes, flow);
                self.encoder.insert(takes, encoder);
            }
        }
        self.weights.close_again();
        Ok(())
    }

    fn build_lm(&self, takes: usize, rows: usize, capacity: usize) -> Result<CompiledGraph> {
        let (cfg, w, device) = (&self.cfg, &self.weights, self.device);
        lm_graph(cfg, w, takes, rows, capacity, device, &self.scope)
    }

    /// The published times, guidance from `low` to `high` and lengths of `n` steps. The first
    /// step does nothing and is left out.
    pub fn schedule(&mut self, n: usize, guidance: impl Fn(f64) -> f64) -> Result<Schedule> {
        let times: Vec<f32> = (0..=n)
            .map(|i| {
                let t = (1.0 - i as f64 / n as f64) as f32;
                t + ((std::f32::consts::FRAC_PI_2 * t).cos() - 1.0 + t)
            })
            .collect();
        let idle = (((n + 1) as f64 * 0.04) as usize).max(1);
        let mut steps = Vec::new();
        for i in idle..n {
            let u = (i - idle) as f64 / (n - idle).saturating_sub(1).max(1) as f64;
            let row = self.time_row(times[i])?;
            steps.push((row, guidance(u) as f32, times[i] - times[i + 1]));
        }
        Ok(Schedule { steps })
    }

    fn time_row(&mut self, t: f32) -> Result<Vec<f32>> {
        let half = self.cfg.flow.hidden / 2;
        let rate = -((10000f64).ln() / (half - 1) as f64) as f32;
        let wave = |t: f32| -> Vec<f32> {
            let angle = |i| (1000.0 * f64::from(t)) as f32 * (i as f32 * rate).exp();
            let sin = (0..half).map(|i| angle(i).sin());
            sin.chain((0..half).map(|i| angle(i).cos())).collect()
        };
        let (t, zero) = (wave(t), wave(0.0));
        let out = run(&mut self.time, &[("time", &t), ("delta", &zero)], 1)?;
        Ok(out.into_iter().flatten().collect())
    }

    /// The state after a text, given the rows of a voice.
    pub fn start(&mut self, voice: &Cache, ids: &[u32], takes: usize) -> Result<(Cache, State)> {
        ensure!(!ids.is_empty(), "no text");
        let mut cache = voice.spread(1, self.capacity);
        let step = match self.lm.contains_key(&(1, PREFILL)) {
            true => PREFILL,
            false => 1,
        };
        let d = self.cfg.base.hidden;
        let mut state = None;
        for part in ids.chunks(step) {
            let mut x = Vec::with_capacity(step * d);
            for id in part {
                ensure!(
                    (*id as usize) < self.cfg.vocab,
                    "token {id} is not in the vocabulary"
                );
                x.extend(self.embed.row(*id as usize)?);
            }
            // The rows after the text are not looked at.
            x.resize(step * d, 0.0);
            state = Some(self.advance(&mut cache, &x, step, part.len(), false)?);
        }
        let Some(state) = state else {
            bail!("no text");
        };
        Ok((cache.spread(takes, self.capacity), state.spread(takes)))
    }

    /// Feed one patch for each take.
    pub fn feed(&mut self, cache: &mut Cache, patches: &[f32]) -> Result<State> {
        let size = self.cfg.patch * self.cfg.feat;
        ensure!(
            patches.len() == cache.takes * size,
            "not {} patches",
            cache.takes
        );
        let width = self.width(cache.takes);
        let mut x = Vec::new();
        let graph = self.encoder.get_mut(&width).expect("made by prepare");
        for part in patches.chunks(width * size) {
            x.extend(run(graph, &[("x", part)], 1)?.swap_remove(0));
        }
        self.advance(cache, &x, 1, 1, true)
    }

    /// Takes that go through one graph together.
    fn width(&self, takes: usize) -> usize {
        match self.flow.contains_key(&takes) {
            true => takes,
            false => 1,
        }
    }

    /// Run `t` rows for each take, of which `n` count, and return the state after the last.
    fn advance(
        &mut self,
        cache: &mut Cache,
        x: &[f32],
        t: usize,
        n: usize,
        audio: bool,
    ) -> Result<State> {
        let (cfg, s) = (&self.cfg, self.capacity);
        ensure!(
            cache.capacity == s,
            "a cache from before the graphs changed size"
        );
        ensure!(cache.len + n <= s, "the cache is full");
        let width = match self.lm.contains_key(&(cache.takes, t)) {
            true => cache.takes,
            false => 1,
        };
        let (cos, sin) = rotations(&cfg.rope, cfg.base.head_dim, cache.len..cache.len + t);
        // Each new row sees the filled ones, those before it and itself.
        let group = cfg.base.heads / cfg.base.kv_heads;
        let mut mask = vec![MASKED; t * group * (s + t)];
        for (i, row) in mask.chunks_exact_mut(s + t).enumerate() {
            row[..cache.len].fill(0.0);
            row[s..=s + i / group].fill(0.0);
        }
        let mask = mask.repeat(width * cfg.base.kv_heads);
        let on = f32::from(audio);
        let names: Vec<String> = (0..cache.rows.len() / 2)
            .flat_map(|l| [format!("k{l}"), format!("v{l}")])
            .collect();
        let graph = self.lm.get_mut(&(width, t)).expect("made by prepare");
        let mut state = State {
            steer: Vec::new(),
            stop: Vec::new(),
        };
        let share = cfg.base.kv_heads * s * cfg.base.head_dim * width;
        for (i, x) in x.chunks_exact(width * t * cfg.base.hidden).enumerate() {
            let (audio, text) = ([on], [1.0 - on]);
            let mut inputs: Vec<(&str, &[f32])> = vec![
                ("x", x),
                ("audio", &audio),
                ("text", &text),
                ("mask", &mask),
                ("cos", &cos),
                ("sin", &sin),
            ];
            for (name, rows) in names.iter().zip(&cache.rows) {
                inputs.push((name, &rows[i * share..(i + 1) * share]));
            }
            let out = run(graph, &inputs, 2 + names.len())?;
            for (all, new) in [(&mut state.steer, &out[0]), (&mut state.stop, &out[1])] {
                let row = new.len() / (width * t);
                for take in new.chunks_exact(t * row) {
                    all.extend_from_slice(&take[(n - 1) * row..n * row]);
                }
            }
            cache.write(&out[2..], t, n, i * width);
        }
        cache.len += n;
        Ok(state)
    }

    /// Turn `noise` into the next patch of each take. `before` holds the last ones.
    pub fn patch(
        &mut self,
        state: &State,
        before: &[f32],
        noise: &[f32],
        schedule: &Schedule,
    ) -> Result<Vec<f32>> {
        let size = self.cfg.patch * self.cfg.feat;
        ensure!(
            !noise.is_empty() && noise.len() == before.len() && noise.len().is_multiple_of(size),
            "noise and patches do not match"
        );
        let width = self.width(noise.len() / size);
        let steer = 2 * self.cfg.flow.hidden;
        ensure!(
            state.steer.len() == noise.len() / size * steer,
            "states and patches differ"
        );
        let graph = self.flow.get_mut(&width).expect("made by prepare");
        let mut out = Vec::with_capacity(noise.len());
        for (i, x) in noise.chunks(width * size).enumerate() {
            let mut x = x.to_vec();
            let steer = &state.steer[i * width * steer..(i + 1) * width * steer];
            let before = &before[i * width * size..(i + 1) * width * size];
            for (time, guidance, length) in &schedule.steps {
                let inputs: [(&str, &[f32]); 6] = [
                    ("x", &x),
                    ("steer", steer),
                    ("before", before),
                    ("time", time),
                    ("guidance", &[*guidance]),
                    ("length", &[*length]),
                ];
                x = run(graph, &inputs, 1)?.swap_remove(0);
            }
            out.extend(x);
        }
        Ok(out)
    }

    /// A voice's stored rows: base keys and values, then residual ones,
    /// each `[layers, 1, kv heads, rows, head]`.
    pub fn voice(cfg: &Config, w: &Weights<'_>, name: &str) -> Result<Cache> {
        let first = format!("{name}.bk");
        let rows = w.shape(&first)?.get(3).copied().unwrap_or(0);
        ensure!(
            rows > 0 && rows < cfg.max_length / 2,
            "{first} has {rows} rows"
        );
        let (heads, width) = (cfg.base.kv_heads, cfg.base.head_dim);
        let one = heads * rows * width;
        let mut all = Vec::new();
        for (part, layers) in [("b", cfg.base.layers), ("r", cfg.residual.layers)] {
            // This checks the config's sizes against the file before anything is made of them.
            let read = |what| {
                let shape = [layers, 1, heads, rows, width];
                w.f32(&format!("{name}.{part}{what}"), &shape)
            };
            let (keys, values) = (read("k")?, read("v")?);
            for (k, v) in keys.chunks_exact(one).zip(values.chunks_exact(one)) {
                all.extend([k.to_vec(), v.to_vec()]);
            }
        }
        Ok(Cache {
            rows: all,
            len: rows,
            capacity: rows,
            takes: 1,
            heads,
            width,
        })
    }
}

/// The table of rotations for `positions`: cosines and sines, `[rows, head / 2]`.
fn rotations(rope: &Rope, head: usize, positions: std::ops::Range<usize>) -> (Vec<f32>, Vec<f32>) {
    let (mut cos, mut sin) = (Vec::new(), Vec::new());
    for p in positions {
        for (i, factor) in rope.factors.iter().enumerate() {
            let inverse = 1.0 / rope.theta.powf((2 * i) as f32 / head as f32);
            let angle = p as f32 * (1.0 / factor) * inverse;
            cos.push(angle.cos() * rope.scale);
            sin.push(angle.sin() * rope.scale);
        }
    }
    (cos, sin)
}

/// The rotations of `len` rows from the start, as part of the graph.
fn fixed_rope(
    b: &mut Builder<'_, '_>,
    cfg: &Config,
    len: usize,
) -> (rlx_ir::NodeId, rlx_ir::NodeId) {
    let head = cfg.base.head_dim;
    let (cos, sin) = rotations(&cfg.rope, head, 0..len);
    let shape = [1, len, 1, head / 2];
    (b.values("=cos", cos, &shape), b.values("=sin", sin, &shape))
}

/// Text rows or encoded patches to the two states and the stop scores, for each row.
fn lm_graph(
    cfg: &Config,
    w: &Weights<'_>,
    takes: usize,
    t: usize,
    capacity: usize,
    device: Device,
    scope: &str,
) -> Result<CompiledGraph> {
    let (d, head, kv) = (cfg.base.hidden, cfg.base.head_dim, cfg.base.kv_heads);
    let mut b = Builder::new("caramel_lm", w);
    let x = b.input("x", &[takes, t, d]);
    let audio = b.input("audio", &[1]);
    let text = b.input("text", &[1]);
    let queries = t * cfg.base.heads / kv;
    let mask = b.input("mask", &[takes * kv, 1, queries, capacity + t]);
    let cos = b.input("cos", &[1, t, 1, head / 2]);
    let sin = b.input("sin", &[1, t, 1, head / 2]);
    let mut past = Past {
        mask,
        rows: capacity,
        first: 0,
    };
    let mut fresh = Vec::new();
    let rope = Some((cos, sin));
    let h = b.transformer(x, "base_lm", &cfg.base, rope, Some(&past), &mut fresh)?;

    // After audio the hidden state is rounded to a grid; after text it stays.
    let q = b.linear(h, "fsq_layer.in_proj", cfg.fsq_dim)?;
    let q = b.g.tanh(q);
    let scale = b.number(cfg.fsq_scale);
    let q = b.g.mul(q, scale);
    let q = b.activation(q, Activation::Round);
    let q = b.g.div(q, scale);
    let q = b.linear(q, "fsq_layer.out_proj", d)?;
    let (h, q) = (b.g.mul(h, text), b.g.mul(q, audio));
    let h = b.g.add(h, q);

    // The second model also sees the patch itself, or zeros after text.
    let own = b.g.mul(x, audio);
    let r = b.g.concat_(vec![h, own], 2);
    let r = b.linear(r, "fusion_concat_proj", d)?;
    past.first = cfg.base.layers;
    let rope = rope.filter(|_| cfg.residual_rope);
    let r = b.transformer(
        r,
        "residual_lm",
        &cfg.residual,
        rope,
        Some(&past),
        &mut fresh,
    )?;

    let a = b.linear(h, "lm_to_dit_proj", cfg.flow.hidden)?;
    let r = b.linear(r, "res_to_dit_proj", cfg.flow.hidden)?;
    let steer = b.g.concat_(vec![a, r], 2);
    let s = b.linear(h, "stop_proj", d)?;
    let s = b.g.silu(s);
    let stop = b.matmul(s, matrix(&[("stop_head", 2)], d, false))?;
    let mut outputs = vec![steer, stop];
    outputs.extend(fresh);
    b.compile(outputs, device, scope)
}

/// A patch of frames to one row for the language models.
fn encoder_graph(
    cfg: &Config,
    w: &Weights<'_>,
    takes: usize,
    device: Device,
    scope: &str,
) -> Result<CompiledGraph> {
    let e = &cfg.encoder;
    let mut b = Builder::new("caramel_encoder", w);
    let x = b.input("x", &[takes, cfg.patch, cfg.feat]);
    let x = b.linear(x, "feat_encoder.in_proj", e.hidden)?;
    let shape = [1, 1, e.hidden];
    let special = b.tensor("feat_encoder.special_token", &[1, 1, 1, e.hidden], &shape)?;
    let special = b.g.concat_(vec![special; takes], 0);
    let x = b.g.concat_(vec![special, x], 1);
    let rope = fixed_rope(&mut b, cfg, cfg.patch + 1);
    let name = "feat_encoder.encoder";
    let x = b.transformer(x, name, e, Some(rope), None, &mut Vec::new())?;
    let x = b.g.narrow_(x, 1, 0, 1);
    let x = b.linear(x, "enc_to_lm_proj", cfg.base.hidden)?;
    b.compile(vec![x], device, scope)
}

const FLOW: &str = "feat_decoder.estimator";

/// A step from noise towards the next patch, guided by the difference that `steer` makes.
fn flow_graph(
    cfg: &Config,
    w: &Weights<'_>,
    takes: usize,
    device: Device,
    scope: &str,
) -> Result<CompiledGraph> {
    let h = cfg.flow.hidden;
    let frames = [takes, cfg.patch, cfg.feat];
    let mut b = Builder::new("caramel_flow", w);
    let x = b.input("x", &frames);
    let steer = b.input("steer", &[takes, 2, h]);
    let before = b.input("before", &frames);
    let time = b.input("time", &[1, 1, h]);
    let guidance = b.input("guidance", &[1]);
    let length = b.input("length", &[1]);

    let none = b.values("=unsteered", vec![0.0; takes * 2 * h], &[takes, 2, h]);
    let steer = b.g.concat_(vec![steer, none], 0);
    let times = b.g.concat_(vec![time; 2 * takes], 0);
    let c = b.linear(before, &format!("{FLOW}.cond_proj"), h)?;
    let y = b.linear(x, &format!("{FLOW}.in_proj"), h)?;
    let both = b.g.concat_(vec![c, y], 1);
    let both = b.g.concat_(vec![both, both], 0);
    let y = b.g.concat_(vec![steer, times, both], 1);
    let head = 3 + cfg.patch;
    let rope = fixed_rope(&mut b, cfg, head + cfg.patch);
    let name = format!("{FLOW}.decoder");
    let y = b.transformer(y, &name, &cfg.flow, Some(rope), None, &mut Vec::new())?;
    let y = b.g.narrow_(y, 1, head, cfg.patch);
    let y = b.linear(y, &format!("{FLOW}.out_proj"), cfg.feat)?;

    // Guidance from the unsteered velocity, scaled to fit the steered one.
    let steered = b.g.narrow_(y, 0, 0, takes);
    let free = b.g.narrow_(y, 0, takes, takes);
    let across = b.g.mul(steered, free);
    let across = b.g.sum(across, vec![1, 2], true);
    let square = b.g.mul(free, free);
    let square = b.g.sum(square, vec![1, 2], true);
    let tiny = b.number(1e-8);
    let square = b.g.add(square, tiny);
    let fit = b.g.div(across, square);
    let base = b.g.mul(free, fit);
    let more = b.g.sub(steered, base);
    let more = b.g.mul(more, guidance);
    let v = b.g.add(base, more);
    let v = b.g.mul(v, length);
    let x = b.g.sub(x, v);
    b.compile(vec![x], device, scope)
}

/// The two time embeddings, added.
fn time_graph(cfg: &Config, w: &Weights<'_>, device: Device, scope: &str) -> Result<CompiledGraph> {
    let h = cfg.flow.hidden;
    let mut b = Builder::new("caramel_time", w);
    let mut rows = Vec::new();
    for (input, name) in [("time", "time_mlp"), ("delta", "delta_time_mlp")] {
        let x = b.input(input, &[1, h]);
        let x = b.linear(x, &format!("{FLOW}.{name}.linear_1"), h)?;
        let x = b.g.silu(x);
        rows.push(b.linear(x, &format!("{FLOW}.{name}.linear_2"), h)?);
    }
    let y = b.g.add(rows[0], rows[1]);
    b.compile(vec![y], device, scope)
}
