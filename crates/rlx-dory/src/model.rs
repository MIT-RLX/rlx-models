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

//! An open checkpoint and the token sequences run through it.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use anyhow::{Context, Result, bail, ensure};
use rlx_runtime::{CompiledGraph, Device};
use rlx_z_image::checkpoint::Checkpoint;

use crate::config::{Config, Dory2, Family, KvCache, Mixer};
use crate::graph::{Block, Graphs, HIDDEN, Size, conv_channels, state_shape, trace_widths};
use crate::names;

/// Tokens of a prompt that run at once.
pub const CHUNK: usize = 256;

/// Room in the attention caches of a new sequence.
const FIRST_ROOM: usize = 256;

/// Compiled graphs that are kept.
const MAX_GRAPHS: usize = 24;

/// Largest attention mask, in values. A longer sequence runs its prompt in smaller chunks.
const MAX_MASK: usize = 1 << 26;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Key {
    Block(Block, Size),
    Head(usize),
    Replay(usize),
}

#[derive(Default)]
struct Compiled {
    graphs: HashMap<Key, (CompiledGraph, u64)>,
    clock: u64,
    /// The cache size a sequence has outgrown. Its graphs go when there is one for another size,
    /// which by then has taken over their matrices.
    outgrown: Option<usize>,
}

/// A Dory model.
pub struct Dory {
    cfg: Config,
    ck: Checkpoint,
    device: Device,
    /// Label under which the graphs of this model share their matrices.
    scope: String,
    /// Conditioning vectors of the seam and of every layer after the input block, for each loop
    /// count and step.
    conditioning: Vec<Vec<f32>>,
    compiled: Mutex<Compiled>,
}

/// State of one linear attention layer after some token.
#[derive(Clone)]
struct Linear {
    state: Arc<Vec<f32>>,
    conv: Arc<Vec<f32>>,
}

/// Keys and values of one attention layer, with room for more tokens than there are.
#[derive(Clone, Default)]
struct Kv {
    keys: Vec<f32>,
    values: Vec<f32>,
}

/// What a block's layers remember, in layer order.
#[derive(Clone)]
struct Memory {
    linear: Vec<Linear>,
    kv: Vec<Kv>,
}

/// What one run of a block leaves behind.
struct Ran {
    x: Vec<f32>,
    linear: Vec<Linear>,
    /// New keys and values of each attention layer.
    kv: Vec<[Vec<f32>; 2]>,
    trace: Vec<Vec<Vec<f32>>>,
}

/// One run of a block.
struct Run<'a> {
    block: Block,
    x: &'a [f32],
    /// The input block's output, for a loop.
    input: &'a [f32],
    /// Loop count and step; the step of the output block is the loop count.
    row: (usize, usize),
    linear: &'a [Linear],
    kv: &'a [Kv],
    past: usize,
    trace: bool,
}

/// Number of rows for the loop counts below `count`, plus `step`.
fn table_row((count, step): (usize, usize)) -> usize {
    (count - 1) * (count + 2) / 2 + step
}

/// `cos` and `sin` of `100 · value` at falling frequencies.
fn sinusoid(value: f64, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let arg = |i: usize| {
        // The reference has the frequencies in f32.
        let freq = (-(100f64.ln()) * i as f64 / half as f64).exp() as f32;
        value as f32 * freq * 100.0
    };
    let cos = (0..half).map(|i| arg(i).cos());
    cos.chain((0..half).map(|i| arg(i).sin())).collect()
}

fn largest(row: &[f32]) -> u32 {
    rlx_runtime::samplers::argmax_logits(row)
}

impl Dory {
    /// Open a directory with `config.json` and safetensors files, or a GGUF file.
    pub fn open(path: &Path, device: Device) -> Result<Self> {
        ensure!(
            rlx_runtime::is_available(device),
            "device {device:?} is not available in this build"
        );
        let cfg = Config::open(path)?;
        let ck = Checkpoint::open(path, &[], names::mapping(&cfg, !path.is_dir()))?;
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let mut model = Self {
            cfg,
            ck,
            device,
            scope: format!("rlx-dory-{id}"),
            conditioning: Vec::new(),
            compiled: Mutex::default(),
        };
        if let Family::Dory2(d) = &model.cfg.family {
            model.conditioning = model.condition(d)?;
        }
        Ok(model)
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// Number of compiled graphs that are held. Those of one cache size take about 2 GB for the
    /// published models, next to the matrices they share.
    pub fn compiled_graphs(&self) -> usize {
        let c = self.compiled.lock().unwrap_or_else(PoisonError::into_inner);
        c.graphs.len()
    }

    fn graphs(&self) -> Graphs<'_> {
        Graphs {
            cfg: &self.cfg,
            ck: &self.ck,
            device: self.device,
        }
    }

    /// The conditioning vectors, which only depend on the loop count and the step.
    fn condition(&self, d: &Dory2) -> Result<Vec<Vec<f32>>> {
        let mut embedding = Vec::new();
        let mut first = Vec::new();
        for count in 1..=self.cfg.max_loops {
            let max = d.cond_max_loops;
            let budget = count.min(max) as f64 / max as f64;
            for step in 0..=count {
                let progress = ((step + 1) as f64 / count as f64).min(1.0);
                embedding.extend(sinusoid(progress, d.cond_hidden));
                embedding.extend(sinusoid(budget, d.cond_hidden));
                first.push(step == 0);
            }
        }
        let mut graph = self.graphs().conditioning(d, first.len())?;
        let mut out = graph.run(&[("embedding", &embedding)]);
        let layers = self.cfg.blocks[1] + self.cfg.blocks[2];
        ensure!(
            out.len() == layers + 1,
            "the conditioning graph gave {} tensors",
            out.len()
        );
        // The first loop's exit is open unless the gate closes it.
        let n = self.cfg.hidden;
        for (row, first) in out[0].chunks_exact_mut(4 * n).zip(first) {
            if first {
                row[2 * n..3 * n].iter_mut().for_each(|v| *v += 1.0);
            }
        }
        Ok(out)
    }

    /// Run a compiled graph, compiling it first if it is not there.
    fn run_graph(&self, key: Key, inputs: &[(String, &[f32])]) -> Result<Vec<Vec<f32>>> {
        let mut c = self.compiled.lock().unwrap_or_else(PoisonError::into_inner);
        c.clock += 1;
        let clock = c.clock;
        if !c.graphs.contains_key(&key) {
            if c.graphs.len() >= MAX_GRAPHS {
                let oldest = c.graphs.iter().min_by_key(|(_, (_, used))| *used);
                if let Some(old) = oldest.map(|(k, _)| *k) {
                    c.graphs.remove(&old);
                }
            }
            let graph = rlx_runtime::with_param_sharing_scope(&self.scope, || match key {
                Key::Block(block, size) => self.graphs().block(block, size),
                Key::Head(rows) => self.graphs().head(rows),
                Key::Replay(t) => match &self.cfg.family {
                    Family::Dory2(d) => self.graphs().replay(d, t),
                    Family::Dory1(_) => bail!("Dory 1.0 has no recurrent state"),
                },
            })?;
            if let (Key::Block(block, size), Some(old)) = (key, c.outgrown)
                && size.past != old
            {
                c.graphs
                    .retain(|k, _| !matches!(k, Key::Block(b, s) if *b == block && s.past == old));
            }
            c.graphs.insert(key, (graph, clock));
        }
        let (graph, used) = c.graphs.get_mut(&key).context("graph")?;
        *used = clock;
        let inputs: Vec<(&str, &[f32])> = inputs.iter().map(|(n, v)| (n.as_str(), *v)).collect();
        Ok(graph.run(&inputs))
    }

    /// The tensors of the file that no graph reads, with the reason; an unknown one is an error.
    /// Compiles the graphs a request needs if that has not happened yet.
    pub fn unused(&self) -> Result<Vec<String>> {
        let mut s = Sequence::new(self, &Options::default())?;
        s.push(&[0])?;
        self.outgrow(s.room);
        self.unread()
    }

    /// Give up the graphs for caches of `room` tokens once there are others.
    fn outgrow(&self, room: usize) {
        let mut c = self.compiled.lock().unwrap_or_else(PoisonError::into_inner);
        c.outgrown = Some(room);
    }

    /// As [`Self::unused`], after a prompt has run.
    pub(crate) fn unread(&self) -> Result<Vec<String>> {
        self.ck.unused(|_| None)
    }

    fn embed(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let (vocab, hidden) = (self.cfg.vocab, self.cfg.hidden);
        self.ck.rows("embed_tokens.weight", vocab, hidden, ids)
    }

    /// Logits of `rows` hidden states.
    fn head(&self, x: &[f32]) -> Result<Vec<f32>> {
        let rows = x.len() / self.cfg.hidden;
        let size = bucket(rows);
        let mut x = x.to_vec();
        x.resize(size * self.cfg.hidden, 0.0);
        let out = self.run_graph(Key::Head(size), &[("x".into(), &x)])?;
        let mut out = out.into_iter().next().context("no logits")?;
        out.truncate(rows * self.cfg.vocab);
        ensure!(
            out.iter().all(|v| v.is_finite()),
            "the model returned numbers that are not finite"
        );
        Ok(out)
    }

    /// Kinds of the layers of a block that remember something.
    fn count(&self, block: Block, linear: bool) -> usize {
        let layers = &self.cfg.layers[self.cfg.block(block.index())];
        let kind = |m: &&Mixer| match m {
            Mixer::Linear => linear,
            Mixer::Attention { .. } => !linear,
            Mixer::Mlp => false,
        };
        layers.iter().filter(kind).count()
    }

    fn empty(&self, block: Block, room: usize) -> Memory {
        let width = self.cfg.kv_heads * self.cfg.head_dim;
        let one = match &self.cfg.family {
            Family::Dory2(d) => Linear {
                state: Arc::new(vec![0.0; state_shape(d).iter().product()]),
                conv: Arc::new(vec![0.0; (d.conv_kernel - 1) * conv_channels(d)]),
            },
            Family::Dory1(_) => Linear {
                state: Arc::default(),
                conv: Arc::default(),
            },
        };
        let kv = Kv {
            keys: vec![0.0; room * width],
            values: vec![0.0; room * width],
        };
        Memory {
            linear: vec![one; self.count(block, true)],
            kv: vec![kv; self.count(block, false)],
        }
    }

    /// Run a block over `x`, filled up to a size it is compiled for.
    fn run(&self, r: &Run) -> Result<Ran> {
        let c = &self.cfg;
        let n = c.hidden;
        let tokens = r.x.len() / n;
        let t = bucket(tokens);
        let width = c.kv_heads * c.head_dim;
        let room = r.kv.first().map_or(0, |kv| kv.keys.len() / width);
        let size = Size {
            tokens: t,
            past: room,
            trace: r.trace,
        };
        let fill = |x: &[f32]| {
            let mut x = x.to_vec();
            x.resize(t * n, 0.0);
            x
        };
        let mut inputs: Vec<(String, Vec<f32>)> = vec![("x".into(), fill(r.x))];
        if r.block == Block::Loop {
            inputs.push(("input".into(), fill(r.input)));
        }
        let mut views: Vec<(String, &[f32])> = Vec::new();
        let layers = c.block(r.block.index());
        let kinds = &c.layers[layers.clone()];
        if let Family::Dory2(d) = &c.family {
            if kinds.contains(&Mixer::Linear) {
                inputs.extend(self.fill_masks(d, tokens, t));
            }
            if r.block != Block::Input {
                let at = table_row(r.row);
                if r.block == Block::Loop {
                    views.push(("seam".into(), &self.conditioning[0][at * 4 * n..][..4 * n]));
                    let first = r.row.1 == 0;
                    inputs.push(("first".into(), vec![f32::from(u8::from(first))]));
                    inputs.push(("later".into(), vec![f32::from(u8::from(!first))]));
                }
                let w = 3 * n + d.adapter_rank;
                for i in layers.clone() {
                    let table = &self.conditioning[1 + i - c.blocks[0]];
                    views.push((format!("cond{i}"), &table[at * w..][..w]));
                }
            }
        }
        for window in [false, true] {
            let same = |m: &Mixer| matches!(m, Mixer::Attention { window: w, .. } if *w == window);
            if !kinds.iter().any(same) {
                continue;
            }
            let reach = match &c.family {
                Family::Dory1(d) if window => d.window,
                _ => usize::MAX,
            };
            let mut mask = vec![HIDDEN; t * (room + t)];
            for (i, row) in mask.chunks_exact_mut(room + t).enumerate() {
                let at = r.past + i;
                let first = (at + 1).saturating_sub(reach);
                row[first.min(r.past)..r.past].fill(0.0);
                row[room + first.saturating_sub(r.past)..=room + i].fill(0.0);
            }
            inputs.push((format!("mask{}", usize::from(window)), mask));
        }
        if let Family::Dory1(d) = &c.family {
            for (k, theta) in d.rope_theta.iter().enumerate() {
                let same = |m: &Mixer| matches!(m, Mixer::Attention { rope, .. } if *rope == k);
                if kinds.iter().any(same) {
                    let [cos, sin] = rotary(r.past, t, c.head_dim, *theta);
                    inputs.push((format!("cos{k}"), cos));
                    inputs.push((format!("sin{k}"), sin));
                }
            }
        }
        let (mut linear, mut kv) = (r.linear.iter(), r.kv.iter());
        for i in layers {
            match c.layers[i] {
                Mixer::Linear => {
                    let l = linear.next().context("state")?;
                    views.push((format!("state{i}"), &l.state));
                    views.push((format!("conv{i}"), &l.conv));
                }
                Mixer::Attention { .. } => {
                    let l = kv.next().context("cache")?;
                    views.push((format!("k{i}"), &l.keys));
                    views.push((format!("v{i}"), &l.values));
                }
                Mixer::Mlp => {}
            }
        }
        views.extend(inputs.iter().map(|(name, v)| (name.clone(), &v[..])));

        let mut out = self
            .run_graph(Key::Block(r.block, size), &views)?
            .into_iter();
        let mut next = |len: usize| -> Result<Vec<f32>> {
            let mut v = out.next().context("the graph returned too few tensors")?;
            ensure!(
                v.len() >= len,
                "the graph returned {} values, expected {len}",
                v.len()
            );
            v.truncate(len);
            Ok(v)
        };
        let mut ran = Ran {
            x: next(tokens * n)?,
            linear: Vec::new(),
            kv: Vec::new(),
            trace: Vec::new(),
        };
        for kind in kinds {
            match (kind, &c.family) {
                (Mixer::Linear, Family::Dory2(d)) => {
                    ran.linear.push(Linear {
                        state: Arc::new(next(state_shape(d).iter().product())?),
                        conv: Arc::new(next((d.conv_kernel - 1) * conv_channels(d))?),
                    });
                    if r.trace {
                        let widths = trace_widths(d);
                        let trace = widths.iter().map(|w| next(t * w));
                        ran.trace.push(trace.collect::<Result<_>>()?);
                    }
                }
                (Mixer::Attention { .. }, _) => {
                    ran.kv.push([next(tokens * width)?, next(tokens * width)?]);
                }
                _ => {}
            }
        }
        Ok(ran)
    }

    /// The inputs that say that `tokens` of the block's `t` are real.
    fn fill_masks(&self, d: &Dory2, tokens: usize, t: usize) -> [(String, Vec<f32>); 2] {
        let k = d.conv_kernel - 1;
        let real = (0..t).map(|i| f32::from(u8::from(i < tokens))).collect();
        let mut tail = vec![0.0; k * (t + k)];
        for i in 0..k {
            tail[i * (t + k) + tokens + i] = 1.0;
        }
        [("real".into(), real), ("tail".into(), tail)]
    }

    /// The states after the first `keep` tokens of a run that began at `from`.
    fn rewind(&self, from: &[Linear], ran: &Ran, keep: usize) -> Result<Vec<Linear>> {
        let Family::Dory2(d) = &self.cfg.family else {
            return Ok(Vec::new());
        };
        let mut out = Vec::with_capacity(from.len());
        for (l, trace) in from.iter().zip(&ran.trace) {
            let t = trace[3].len() / d.value_heads;
            let [real, tail] = self.fill_masks(d, keep, t);
            let mut inputs: Vec<(String, &[f32])> =
                vec![("state".into(), &l.state), ("conv".into(), &l.conv)];
            inputs.push((real.0, &real.1));
            inputs.push((tail.0, &tail.1));
            let names = ["mixed", "keys", "values", "decay", "write"];
            inputs.extend(
                names
                    .iter()
                    .zip(trace)
                    .map(|(n, v)| (n.to_string(), &v[..])),
            );
            let mut r = self.run_graph(Key::Replay(t), &inputs)?.into_iter();
            let mut next = || {
                r.next()
                    .map(Arc::new)
                    .context("the replay returned too little")
            };
            out.push(Linear {
                state: next()?,
                conv: next()?,
            });
        }
        Ok(out)
    }
}

/// Sizes the graphs are compiled for: up to 8 tokens the exact number, then powers of two.
fn bucket(tokens: usize) -> usize {
    if tokens <= 8 {
        tokens.max(1)
    } else {
        tokens.next_power_of_two()
    }
}

/// Cosines and sines of `t` positions from `start`.
fn rotary(start: usize, t: usize, dim: usize, theta: f64) -> [Vec<f32>; 2] {
    let half = dim / 2;
    let mut out = [Vec::with_capacity(t * half), Vec::with_capacity(t * half)];
    for p in start..start + t {
        for i in 0..half {
            // As transformers: the frequencies and the angles in f32.
            let freq = (1.0 / theta.powf((2 * i) as f64 / dim as f64)) as f32;
            let angle = p as f32 * freq;
            out[0].push(angle.cos());
            out[1].push(angle.sin());
        }
    }
    out
}

/// How a sequence runs.
#[derive(Clone, Debug)]
pub struct Options {
    /// Passes through the recurrent block; the default is the checkpoint's.
    pub loops: Option<usize>,
    /// The default is the checkpoint's.
    pub kv_cache: Option<KvCache>,
    /// Prompt tokens that run at once. With [`KvCache::LastLoop`] it changes the result.
    pub chunk: usize,
    /// Tokens to make room for at the start.
    pub room: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            loops: None,
            kv_cache: None,
            chunk: CHUNK,
            room: 0,
        }
    }
}

/// The recurrent and output blocks of one loop count, with their caches.
#[derive(Clone)]
struct Branch {
    loops: usize,
    mode: KvCache,
    recurrent: Vec<Memory>,
    output: Memory,
    len: usize,
}

/// What a run of a branch may have to take back.
struct Undo {
    before: Vec<Vec<Linear>>,
    ran: Vec<Ran>,
}

fn write_rows(all: &mut Vec<f32>, at: usize, rows: &[f32]) {
    let end = at + rows.len();
    if all.len() < end {
        all.resize(end, 0.0);
    }
    all[at..end].copy_from_slice(rows);
}

impl Memory {
    fn store(&mut self, ran: &mut Ran, len: usize, width: usize) {
        self.linear = std::mem::take(&mut ran.linear);
        self.store_kv(ran, len, width);
    }

    fn store_kv(&mut self, ran: &mut Ran, len: usize, width: usize) {
        for (kv, [k, v]) in self.kv.iter_mut().zip(std::mem::take(&mut ran.kv)) {
            write_rows(&mut kv.keys, len * width, &k);
            write_rows(&mut kv.values, len * width, &v);
        }
    }

    fn reserve(&mut self, values: usize) {
        for kv in &mut self.kv {
            kv.keys.resize(values, 0.0);
            kv.values.resize(values, 0.0);
        }
    }
}

impl Branch {
    fn new(m: &Dory, loops: usize, mode: KvCache, room: usize) -> Self {
        let mut recurrent = vec![m.empty(Block::Loop, room); loops];
        if mode == KvCache::LastLoop {
            // All loops use the first one's cache.
            recurrent.iter_mut().skip(1).for_each(|r| r.kv.clear());
        }
        Self {
            loops,
            mode,
            recurrent,
            output: m.empty(Block::Output, room),
            len: 0,
        }
    }

    /// Run the hidden states of the input block. With `trace`, the last tokens can be taken back
    /// with [`Self::keep`].
    fn run(&mut self, m: &Dory, input: &[f32], trace: bool) -> Result<(Vec<f32>, Undo)> {
        let c = &m.cfg;
        let width = c.kv_heads * c.head_dim;
        let mut ran = Vec::with_capacity(self.loops + 1);
        let mut x = input.to_vec();
        for k in 0..self.loops {
            let kv = match self.mode {
                KvCache::PerLoop => &self.recurrent[k].kv,
                KvCache::LastLoop => &self.recurrent[0].kv,
            };
            let mut r = m.run(&Run {
                block: Block::Loop,
                x: &x,
                input,
                row: (self.loops, k),
                linear: &self.recurrent[k].linear,
                kv,
                past: self.len,
                trace,
            })?;
            x = std::mem::take(&mut r.x);
            ran.push(r);
        }
        let mut last = m.run(&Run {
            block: Block::Output,
            x: &x,
            input,
            row: (self.loops, self.loops),
            linear: &self.output.linear,
            kv: &self.output.kv,
            past: self.len,
            trace,
        })?;
        let x = std::mem::take(&mut last.x);

        // Nothing fails from here on: a sequence is never left with half of a step.
        let stages = self.recurrent.iter().chain([&self.output]);
        let before = stages.map(|m| m.linear.clone()).collect();
        for (k, r) in ran.iter_mut().enumerate() {
            match self.mode {
                KvCache::PerLoop => self.recurrent[k].store(r, self.len, width),
                KvCache::LastLoop => {
                    self.recurrent[k].linear = std::mem::take(&mut r.linear);
                    if k + 1 == self.loops {
                        self.recurrent[0].store_kv(r, self.len, width);
                    }
                }
            }
        }
        self.output.store(&mut last, self.len, width);
        ran.push(last);
        self.len += input.len() / c.hidden;
        Ok((x, Undo { before, ran }))
    }

    /// Keep only the first `keep` of the `tokens` tokens of the last run.
    fn keep(&mut self, m: &Dory, undo: &Undo, tokens: usize, keep: usize) -> Result<()> {
        let mut states = Vec::with_capacity(undo.ran.len());
        for (before, ran) in undo.before.iter().zip(&undo.ran) {
            states.push(m.rewind(before, ran, keep)?);
        }
        let stages = self.recurrent.iter_mut().chain([&mut self.output]);
        for (stage, state) in stages.zip(states) {
            stage.linear = state;
        }
        self.len -= tokens - keep;
        Ok(())
    }

    fn reserve(&mut self, values: usize) {
        self.recurrent.iter_mut().for_each(|r| r.reserve(values));
        self.output.reserve(values);
    }

    /// Bytes of the caches and states.
    fn bytes(&self) -> usize {
        self.recurrent
            .iter()
            .chain([&self.output])
            .map(Memory::bytes)
            .sum()
    }
}

impl Memory {
    fn bytes(&self) -> usize {
        let kv = self.kv.iter().map(|kv| kv.keys.len() + kv.values.len());
        let linear = self.linear.iter().map(|l| l.state.len() + l.conv.len());
        4 * kv.chain(linear).sum::<usize>()
    }
}

/// A token sequence with its caches.
pub struct Sequence<'m> {
    model: &'m Dory,
    input: Memory,
    branch: Branch,
    /// The one-loop branch that proposes tokens.
    draft: Option<Drafter>,
    chunk: usize,
    room: usize,
    len: usize,
}

struct Drafter {
    branch: Branch,
    /// Outputs of the input block that the branch has not seen.
    pending: Vec<f32>,
}

impl<'m> Sequence<'m> {
    pub fn new(model: &'m Dory, options: &Options) -> Result<Self> {
        let c = &model.cfg;
        let loops = options.loops.unwrap_or(c.loops);
        ensure!(
            (1..=c.max_loops).contains(&loops),
            "{loops} loops, expected 1 to {}",
            c.max_loops
        );
        ensure!(options.chunk >= 1, "a prompt chunk of no tokens");
        ensure!(
            options.room <= c.context,
            "{} tokens, but the model takes {}",
            options.room,
            c.context
        );
        let mode = options.kv_cache.unwrap_or(c.kv_cache);
        let room = options.room.max(FIRST_ROOM).next_power_of_two();
        Ok(Self {
            model,
            input: model.empty(Block::Input, room),
            branch: Branch::new(model, loops, mode, room),
            draft: None,
            chunk: options.chunk,
            room,
            len: 0,
        })
    }

    /// Also keep the caches of a one-loop pass, for [`Self::speculate`].
    pub(crate) fn with_draft(mut self) -> Result<Self> {
        ensure!(
            self.branch.loops > 1,
            "speculative decoding drafts with one loop, so it needs at least two"
        );
        ensure!(
            self.branch.mode == KvCache::PerLoop,
            "speculative decoding needs a KV cache per loop: with last_loop, tokens that are \
             verified together see each other as an earlier loop left them, and the text would \
             not be that of plain decoding"
        );
        self.draft = Some(Drafter {
            branch: Branch::new(self.model, 1, KvCache::PerLoop, self.room),
            pending: Vec::new(),
        });
        Ok(self)
    }

    /// Number of tokens so far.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Bytes of the attention caches and recurrent states.
    pub fn cache_bytes(&self) -> usize {
        let draft = self.draft.as_ref().map_or(0, |d| d.branch.bytes());
        self.input.bytes() + self.branch.bytes() + draft
    }

    fn check(&self, ids: &[u32]) -> Result<()> {
        let c = &self.model.cfg;
        ensure!(!ids.is_empty(), "no tokens");
        if let Some(id) = ids.iter().find(|&&i| i as usize >= c.vocab) {
            bail!("token {id}, but the vocabulary has {}", c.vocab);
        }
        ensure!(
            self.len + ids.len() <= c.context,
            "{} tokens, but the model takes {}",
            self.len + ids.len(),
            c.context
        );
        Ok(())
    }

    fn reserve(&mut self, tokens: usize) {
        if self.len + tokens <= self.room {
            return;
        }
        self.model.outgrow(self.room);
        self.room = (self.len + tokens).next_power_of_two();
        let c = &self.model.cfg;
        let values = self.room * c.kv_heads * c.head_dim;
        self.input.reserve(values);
        self.branch.reserve(values);
        if let Some(d) = &mut self.draft {
            d.branch.reserve(values);
        }
    }

    /// Run the input block and keep what it leaves behind.
    fn enter(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let m = self.model;
        let x = m.embed(ids)?;
        let mut ran = m.run(&Run {
            block: Block::Input,
            x: &x,
            input: &[],
            row: (1, 0),
            linear: &self.input.linear,
            kv: &self.input.kv,
            past: self.len,
            trace: false,
        })?;
        let width = m.cfg.kv_heads * m.cfg.head_dim;
        self.input.store(&mut ran, self.len, width);
        self.len += ids.len();
        Ok(ran.x)
    }

    /// Append tokens; returns the logits after the last one.
    pub fn push(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let x = self.advance(ids)?;
        self.model.head(&x[x.len() - self.model.cfg.hidden..])
    }

    /// Append tokens; returns the logits after each, `[tokens, vocabulary]`.
    pub fn push_all(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let x = self.advance(ids)?;
        let mut out = Vec::with_capacity(ids.len() * self.model.cfg.vocab);
        for x in x.chunks(8 * self.model.cfg.hidden) {
            out.extend(self.model.head(x)?);
        }
        Ok(out)
    }

    /// Append tokens; returns the hidden states before the final norm.
    fn advance(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.check(ids)?;
        self.reserve(ids.len());
        let c = &self.model.cfg;
        // Chunks must not depend on the length where they change the result.
        let limit = (MAX_MASK / (c.heads * self.room)).max(16);
        let chunk = match self.branch.mode {
            KvCache::PerLoop => self.chunk.min(limit),
            KvCache::LastLoop => self.chunk,
        };
        let mut out = Vec::new();
        for ids in ids.chunks(chunk) {
            let (input, len) = (self.input.clone_linear(), self.len);
            let h = self.enter(ids)?;
            match self.branch.run(self.model, &h, false) {
                Ok((x, _)) => out.extend(x),
                Err(e) => {
                    // Keys and values after `len` are not looked at.
                    self.input.linear = input;
                    self.len = len;
                    return Err(e);
                }
            }
            if let Some(d) = &mut self.draft {
                d.pending.extend(h);
            }
        }
        Ok(out)
    }

    /// Greedy decoding of what follows `next`, a token that has been chosen but not run: draft up
    /// to `count` tokens with one loop, then run them all at once with the sequence's loop count.
    /// Returns the drafted tokens the full model agrees with and the one it chooses after them.
    /// The sequence then ends with the last drafted token that was accepted.
    pub(crate) fn speculate(&mut self, next: u32, count: usize) -> Result<Round> {
        self.check(&vec![next; count + 1])?;
        self.reserve(count + 1);
        let m = self.model;
        let n = m.cfg.hidden;
        let mut d = self.draft.take().context("a sequence without a draft")?;
        let (start, start_draft) = (self.len, d.branch.len + d.pending.len() / n);
        ensure!(
            start == start_draft,
            "the draft is not where the sequence is"
        );
        // What the draft has not seen yet: the prompt, or the last accepted token.
        for h in std::mem::take(&mut d.pending).chunks(self.chunk * n) {
            d.branch.run(m, h, false)?;
        }

        // The states of the input block and the draft after each token.
        let mut inputs = vec![self.input.clone_linear()];
        let mut drafts: Vec<Vec<Vec<Linear>>> = Vec::new();
        let mut tokens = vec![next];
        let mut hidden = Vec::new();
        loop {
            let h = self.enter(&tokens[tokens.len() - 1..])?;
            inputs.push(self.input.clone_linear());
            hidden.extend_from_slice(&h);
            if tokens.len() > count {
                break;
            }
            let (x, undo) = d.branch.run(m, &h, false)?;
            drafts.push(undo.before);
            tokens.push(largest(&m.head(&x)?));
        }

        let (x, undo) = self.branch.run(m, &hidden, true)?;
        let logits = m.head(&x)?;
        let chosen: Vec<u32> = logits.chunks_exact(m.cfg.vocab).map(largest).collect();
        let accepted = tokens[1..]
            .iter()
            .zip(&chosen)
            .take_while(|(a, b)| a == b)
            .count();
        let keep = accepted + 1;
        if keep < tokens.len() {
            self.branch.keep(m, &undo, tokens.len(), keep)?;
            self.input.linear = inputs.swap_remove(keep);
            self.len = start + keep;
        }
        if keep < drafts.len() {
            let stages = d.branch.recurrent.iter_mut().chain([&mut d.branch.output]);
            for (stage, state) in stages.zip(drafts.swap_remove(keep)) {
                stage.linear = state;
            }
            d.branch.len = start + keep;
        } else if keep > count {
            // Every draft was accepted, and the last one has only been through the input block.
            d.pending = hidden[count * n..].to_vec();
        }
        self.draft = Some(d);
        tokens.truncate(keep);
        tokens.remove(0);
        Ok(Round {
            tokens,
            next: chosen[accepted],
        })
    }
}

/// What a round of speculative decoding gave.
pub(crate) struct Round {
    /// Accepted drafts.
    pub tokens: Vec<u32>,
    /// The token after them.
    pub next: u32,
}

impl Memory {
    fn clone_linear(&self) -> Vec<Linear> {
        self.linear.clone()
    }
}
