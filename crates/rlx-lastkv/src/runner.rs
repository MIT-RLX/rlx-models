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

//! Tokens in, logits out: the [`LmRunner`] side of this crate.
//!
//! The step graph is compiled once and reused for every run; the host splits
//! input at chunk boundaries (a step never crosses one) and threads the
//! [`LastKvState`] through. With [`RunnerOptions::prefill_step`] above 1, a
//! second graph consumes the prompt that many tokens per run — at the price of
//! a second resident copy of the weights, so the default is 1.

use anyhow::{Context, Result, bail};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

use rlx_core::flow_util::{WeightMapSource, compile_built};
use rlx_core::safetensors_checkpoint::SafetensorsCheckpoint;
use rlx_core::weight_map::WeightMap;
use rlx_flow::WeightStorage;
use rlx_runtime::{CompiledGraph, Device, LmRunner};

use crate::cache::LastKvState;
use crate::config::LastKvConfig;
use crate::source::CheckpointSource;
use crate::step::{StepDims, StepLayout, build_lastkv_step_flow};

/// How to build a [`LastKvRunner`].
#[derive(Debug, Clone)]
pub struct RunnerOptions {
    pub device: Device,
    /// Context capacity in positions. `0` takes `min(max_position_embeddings,
    /// 8192)`. The deep history is sized from it, and every step attends over
    /// the full capacity (masked), so a larger value costs per-token time.
    pub max_ctx: usize,
    /// Tokens per prefill run. `1` shares the decode graph.
    pub prefill_step: usize,
    /// With `prefill_step > 1`, compile **only** the prefill graph and decode
    /// through it too (each decode token right-padded to `prefill_step`). One
    /// resident copy of the weights instead of two, at `prefill_step`× the
    /// decode compute.
    pub single_graph: bool,
    /// Weight storage for the projections. `Auto` keeps a BF16 checkpoint in
    /// BF16.
    pub storage: WeightStorage,
}

impl RunnerOptions {
    pub fn new(device: Device) -> Self {
        Self {
            device,
            max_ctx: 0,
            prefill_step: 1,
            single_graph: false,
            storage: WeightStorage::Auto,
        }
    }
    pub fn max_ctx(mut self, n: usize) -> Self {
        self.max_ctx = n;
        self
    }
    pub fn prefill_step(mut self, n: usize) -> Self {
        self.prefill_step = n;
        self
    }
    pub fn single_graph(mut self, on: bool) -> Self {
        self.single_graph = on;
        self
    }
    pub fn storage(mut self, s: WeightStorage) -> Self {
        self.storage = s;
        self
    }
}

fn compile_step(
    cfg: &LastKvConfig,
    src: &mut dyn rlx_flow::WeightSource,
    dims: StepDims,
    opts: &RunnerOptions,
) -> Result<Step> {
    let (built, layout) = build_lastkv_step_flow(cfg, src, dims, opts.storage)?;
    Ok(Step {
        graph: compile_built(built, opts.device)?,
        layout,
        resident: None,
        fed: false,
    })
}

struct Step {
    graph: CompiledGraph,
    layout: StepLayout,
    /// What the graph holds of the cache on the device: the state epoch it
    /// was bound at and the `cur` rows uploaded since. `None` until bound, and
    /// for good where the backend cannot keep inputs on the device (then the
    /// whole cache is fed on every run).
    resident: Option<(u64, usize)>,
    /// The backend refused to keep the cache on the device.
    fed: bool,
}

impl Step {
    /// Bring the device copy of the cache up to `state`. Returns false when
    /// the cache has to be fed with this run instead.
    fn sync(&mut self, state: &LastKvState) -> bool {
        if self.fed {
            return false;
        }
        let (epoch, rows) = (state.epoch(), state.cur_rows());
        if let Some((e, r)) = self.resident
            && e == epoch
        {
            if r < rows {
                let ok = state
                    .cur_row_updates(r, rows)
                    .into_iter()
                    .all(|(name, at, data)| self.graph.update_gpu_handle_slice(name, at, data));
                if !ok {
                    // Rebind below.
                    self.resident = None;
                    return self.sync(state);
                }
            }
            self.resident = Some((epoch, rows));
            return true;
        }
        let bound = state
            .cache_inputs()
            .into_iter()
            .all(|(name, data)| self.graph.bind_gpu_handle(name, data));
        if !bound {
            self.fed = true;
            self.resident = None;
            return false;
        }
        self.resident = Some((epoch, rows));
        true
    }
}

/// A compiled LastKV language model plus one sequence's cache.
pub struct LastKvRunner {
    cfg: LastKvConfig,
    inv_freq: Vec<f64>,
    max_ctx: usize,
    dims: StepDims,
    /// One-token graph; `None` under [`RunnerOptions::single_graph`].
    decode: Option<Step>,
    prefill: Option<Step>,
    state: LastKvState,
}

impl LastKvRunner {
    /// Open an HF checkpoint directory (`config.json` + safetensors shards).
    ///
    /// Loading is strict, as in the reference: a missing or unexpected tensor
    /// is an error. Tensors are read lazily from the memory-mapped shards and
    /// BF16 projections stay BF16 end to end (see [`crate::source`]).
    pub fn open(dir: impl AsRef<Path>, opts: RunnerOptions) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let cfg = LastKvConfig::from_file(dir.join("config.json"))?;
        let want: HashSet<String> = cfg.tensor_names().into_iter().collect();
        let ckpt = SafetensorsCheckpoint::open(&dir)
            .with_context(|| format!("lastkv: opening safetensors in {dir:?}"))?;
        let have: HashSet<String> = ckpt.keys().map(str::to_string).collect();
        let mut missing: Vec<_> = want.difference(&have).collect();
        let mut extra: Vec<_> = have.difference(&want).collect();
        if !missing.is_empty() || !extra.is_empty() {
            missing.sort();
            extra.sort();
            bail!(
                "lastkv: checkpoint is not a strict LastKV match — missing {missing:?}, \
                 unexpected {extra:?}"
            );
        }
        let c = cfg.clone();
        let o = opts.clone();
        Self::assemble(cfg, opts, |dims| {
            let mut src = CheckpointSource::new(&ckpt);
            let step = compile_step(&c, &mut src, dims, &o)?;
            let left = src.untaken();
            if !left.is_empty() {
                bail!("lastkv: the step graph did not read {left:?}");
            }
            Ok(step)
        })
    }

    /// Build from in-memory weights. `load` is called once per compiled graph
    /// (twice with a separate prefill graph), since building consumes them.
    pub fn from_loader(
        cfg: LastKvConfig,
        mut load: impl FnMut() -> Result<WeightMap>,
        opts: RunnerOptions,
    ) -> Result<Self> {
        let c = cfg.clone();
        let o = opts.clone();
        Self::assemble(cfg, opts, |dims| {
            let mut w = load()?;
            let step = compile_step(&c, &mut WeightMapSource(&mut w), dims, &o)?;
            if !w.is_empty() {
                let mut left: Vec<&str> = w.keys().collect();
                left.sort();
                bail!("lastkv: the step graph did not read {left:?}");
            }
            Ok(step)
        })
    }

    fn assemble(
        cfg: LastKvConfig,
        opts: RunnerOptions,
        mut compile: impl FnMut(StepDims) -> Result<Step>,
    ) -> Result<Self> {
        let max_ctx = if opts.max_ctx == 0 {
            cfg.base.max_position_embeddings.min(8192)
        } else {
            opts.max_ctx
        };
        let dims = StepDims::for_context(&cfg, 1, max_ctx);
        let prefill_step = opts.prefill_step.clamp(1, cfg.chunk_size);
        let single = opts.single_graph && prefill_step > 1;
        let decode = if single { None } else { Some(compile(dims)?) };
        let prefill = if prefill_step > 1 {
            Some(compile(StepDims {
                step: prefill_step,
                ..dims
            })?)
        } else {
            None
        };
        Ok(Self {
            inv_freq: cfg.inv_freq(),
            state: LastKvState::new(&cfg, dims),
            cfg,
            max_ctx,
            dims,
            decode,
            prefill,
        })
    }

    pub fn config(&self) -> &LastKvConfig {
        &self.cfg
    }
    /// Context capacity in positions.
    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }
    /// Tokens consumed by the current sequence.
    pub fn position(&self) -> usize {
        self.state.seen()
    }
    /// Bytes of cache state the graph reads (its device copy, or what is fed
    /// on every run where [`Self::cache_on_device`] is false).
    pub fn state_bytes(&self) -> usize {
        self.state.input_bytes()
    }

    /// Keep the cache on the device between runs (the default where the
    /// backend can), or feed all of it on every run. The results are the
    /// same; off is for measuring what residency saves.
    pub fn set_cache_on_device(&mut self, on: bool) {
        for s in [&mut self.decode, &mut self.prefill].into_iter().flatten() {
            s.fed = !on;
            s.resident = None;
        }
    }

    /// Every graph that has run keeps the cache on the device, so a run
    /// uploads only the new rows of the current chunk (and the whole cache
    /// once per chunk boundary) instead of feeding [`Self::state_bytes`].
    pub fn cache_on_device(&self) -> bool {
        let steps = [&self.decode, &self.prefill];
        let ran: Vec<&Step> = steps
            .iter()
            .filter_map(|s| s.as_ref())
            .filter(|s| s.resident.is_some() || s.fed)
            .collect();
        !ran.is_empty() && ran.iter().all(|s| !s.fed)
    }

    /// Start a new sequence.
    pub fn reset(&mut self) {
        self.state = LastKvState::new(&self.cfg, self.dims);
    }

    /// Consume `tokens` after whatever the sequence already holds; returns the
    /// logits after each of them, `[tokens.len()][vocab]`.
    pub fn feed_all(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(tokens.len());
        self.feed_with(tokens, |row| out.push(row.to_vec()))?;
        Ok(out)
    }

    /// [`Self::feed_all`] keeping only the final logits.
    pub fn feed(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut last = Vec::new();
        let vocab = self.cfg.vocab();
        self.feed_with(tokens, |rows| {
            last.clear();
            last.extend_from_slice(&rows[rows.len() - vocab..]);
        })?;
        Ok(last)
    }

    /// Consume `tokens`, handing the logits after each one to `sink` in order
    /// without collecting them.
    pub fn feed_each(&mut self, tokens: &[u32], sink: impl FnMut(&[f32])) -> Result<()> {
        self.feed_with(tokens, sink)
    }

    fn feed_with(&mut self, tokens: &[u32], mut sink: impl FnMut(&[f32])) -> Result<()> {
        if tokens.is_empty() {
            bail!("lastkv: at least one new token is required");
        }
        if self.state.seen() + tokens.len() > self.max_ctx {
            bail!(
                "lastkv: {} + {} tokens exceed the context capacity of {}",
                self.state.seen(),
                tokens.len(),
                self.max_ctx
            );
        }
        let vocab = self.cfg.vocab();
        let mut rest = tokens;
        while !rest.is_empty() {
            let step = match (&mut self.decode, &mut self.prefill) {
                (Some(d), Some(_)) if rest.len() == 1 => d,
                (_, Some(p)) => p,
                (Some(d), None) => d,
                (None, None) => unreachable!("assemble compiles at least one graph"),
            };
            let take = rest.len().min(step.layout.step).min(self.state.room());
            if self.state.step() != step.layout.step {
                self.state.set_step(step.layout.step);
            }
            self.state.prepare(&rest[..take], &self.inv_freq)?;
            let packed = {
                // The cache stays on the device between runs where the
                // backend allows; only the step inputs are fed then.
                let inputs = if step.sync(&self.state) {
                    self.state.step_inputs()
                } else {
                    self.state.inputs()
                };
                let outs = step.graph.run(&inputs);
                outs.into_iter()
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("lastkv: step graph produced no output"))?
            };
            let logits = self.state.commit(&step.layout, &packed)?;
            // One row per real token.
            for row in logits.chunks_exact(vocab) {
                sink(row);
            }
            rest = &rest[take..];
        }
        Ok(())
    }

    /// Reset, consume `prompt`, and return the last-token logits.
    pub fn prefill_logits(&mut self, prompt: &[u32]) -> Result<Vec<f32>> {
        self.reset();
        self.feed(prompt)
    }

    /// Consume one more token and return its logits.
    pub fn decode_logits(&mut self, token: u32) -> Result<Vec<f32>> {
        self.feed(&[token])
    }

    /// Greedy generation with the cache.
    pub fn generate_greedy(
        &mut self,
        prompt: &[u32],
        n_new: usize,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        let mut out = Vec::with_capacity(n_new);
        if n_new == 0 {
            return Ok(out);
        }
        let mut logits = self.prefill_logits(prompt)?;
        for i in 0..n_new {
            let t = rlx_runtime::search::argmax_u32(&logits);
            out.push(t);
            if !on_token(t) || i + 1 == n_new || self.position() >= self.max_ctx {
                break;
            }
            logits = self.decode_logits(t)?;
        }
        Ok(out)
    }
}

impl LmRunner for LastKvRunner {
    fn family(&self) -> &'static str {
        "lastkv"
    }
    fn vocab_size(&self) -> usize {
        self.cfg.vocab()
    }
    fn predict_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
        LastKvRunner::prefill_logits(self, prompt_ids)
    }
    fn extend_logits(&mut self, prefix: &[u32], new: &[u32]) -> Result<Vec<Vec<f32>>> {
        self.reset();
        if !prefix.is_empty() {
            self.feed(prefix)?;
        }
        self.feed_all(new)
    }
    fn prefill_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
        LastKvRunner::prefill_logits(self, prompt_ids)
    }
    fn decode_logits(&mut self, token: u32) -> Result<Vec<f32>> {
        LastKvRunner::decode_logits(self, token)
    }
    fn generate(
        &mut self,
        prompt_ids: &[u32],
        n_new: usize,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        self.generate_greedy(prompt_ids, n_new, on_token)
    }
}

/// `true` when `dir` holds a LastKV `config.json`.
pub fn is_lastkv_dir(dir: &Path) -> bool {
    let p: PathBuf = dir.join("config.json");
    std::fs::read_to_string(p)
        .map(|t| t.contains(crate::config::MODEL_TYPE))
        .unwrap_or(false)
}
