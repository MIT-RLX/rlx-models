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

//! [`Gpt2Model`]: load, KV-cached decoding, and [`LmRunner`].

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, ensure};
use rlx_core::autoregressive::past_kv_input_names;
use rlx_core::flow_bridge::compile_options_for_profile;
use rlx_core::flow_util::graph_from_built;
use rlx_core::gpu_kv::device_supports_resident_kv_row_feed;
use rlx_core::validate_standard_device;
use rlx_runtime::lm::LmRunner;
use rlx_runtime::{CompiledGraph, Device, Session, with_param_sharing_scope};

use crate::config::{Arch, Gpt2Config};
use crate::flow::{self, Built};
use crate::generate::{GenerateOptions, Generation, Sampling, StopReason};
use crate::weights::Weights;

/// Runner name in `rlx_core::lm_registry`, for both architectures.
pub const RUNNER: &str = "gpt2";

/// Prompt tokens run together, by default.
const CHUNK: usize = 64;

/// Fewest cached rows a step graph is compiled for; it grows by doubling.
const MIN_CAPACITY: usize = 128;

/// Two models in one process must not share weights by name.
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone)]
pub struct Gpt2Builder {
    weights: Option<PathBuf>,
    config: Option<Gpt2Config>,
    device: Device,
    max_seq: Option<usize>,
    chunk: usize,
    resident: bool,
}

impl Default for Gpt2Builder {
    fn default() -> Self {
        Self {
            weights: None,
            config: None,
            device: Device::Cpu,
            max_seq: None,
            chunk: CHUNK,
            resident: true,
        }
    }
}

impl Gpt2Builder {
    /// A checkpoint directory, or its `.safetensors` / `.bin` file.
    pub fn weights(mut self, p: impl Into<PathBuf>) -> Self {
        self.weights = Some(p.into());
        self
    }

    /// Default: `config.json` beside the weights.
    pub fn config(mut self, c: Gpt2Config) -> Self {
        self.config = Some(c);
        self
    }

    pub fn device(mut self, d: Device) -> Self {
        self.device = d;
        self
    }

    /// Longest sequence, prompt included (default and most: the model's
    /// position table). Memory follows the sequence actually reached.
    pub fn max_seq(mut self, n: usize) -> Self {
        self.max_seq = Some(n);
        self
    }

    /// Prompt tokens run together (default 64).
    pub fn chunk(mut self, n: usize) -> Self {
        self.chunk = n.max(1);
        self
    }

    /// Keep the K/V cache in the compiled graph where the device can (default).
    /// Off, it is passed in at every step.
    pub fn resident_cache(mut self, on: bool) -> Self {
        self.resident = on;
        self
    }

    pub fn build(self) -> Result<Gpt2Model> {
        let path = self.weights.context(".weights(...) is required")?;
        validate_standard_device(RUNNER, self.device)?;
        let dir = if path.is_dir() {
            path.as_path()
        } else {
            path.parent().unwrap_or(Path::new("."))
        };
        let cfg = match self.config {
            Some(c) => c,
            None => Gpt2Config::from_dir(dir)?,
        };
        cfg.validate()?;
        let max_seq = self.max_seq.unwrap_or(cfg.max_positions);
        ensure!(
            (1..=cfg.max_positions).contains(&max_seq),
            "max_seq {max_seq}: the model has {} positions",
            cfg.max_positions
        );
        let weights = Weights::open(&path, &cfg)?;
        Ok(Gpt2Model {
            cache: vec![vec![]; 2 * cfg.num_layers],
            cfg,
            device: self.device,
            max_seq,
            chunk: self.chunk.min(max_seq),
            resident: self.resident && device_supports_resident_kv_row_feed(self.device),
            weights,
            scope: format!("rlx-gpt2-{}", NEXT_ID.fetch_add(1, Ordering::Relaxed)),
            tokens: vec![],
            single: None,
            chunked: None,
            full: None,
        })
    }
}

/// A compiled [`flow::step`].
struct Step {
    width: usize,
    capacity: usize,
    /// Leading rows of its resident cache that are those of the model's.
    synced: usize,
    graph: CompiledGraph,
}

/// A loaded GPT-2 or OPT model with one decoding session.
pub struct Gpt2Model {
    cfg: Gpt2Config,
    device: Device,
    max_seq: usize,
    chunk: usize,
    resident: bool,
    weights: Weights,
    scope: String,
    /// The tokens in the cache.
    tokens: Vec<u32>,
    /// K and V of every layer, `[tokens, hidden]` each.
    cache: Vec<Vec<f32>>,
    /// Step graphs of one token and of a prompt chunk.
    single: Option<Step>,
    chunked: Option<Step>,
    /// The uncached graph of [`Self::logits`] and its length.
    full: Option<(usize, CompiledGraph)>,
}

/// `n` rounded up to `min · 2^k`, at most `max`.
fn bucket(n: usize, min: usize, max: usize) -> usize {
    n.next_power_of_two().max(min).min(max)
}

impl Gpt2Model {
    pub fn builder() -> Gpt2Builder {
        Gpt2Builder::default()
    }

    /// A checkpoint directory (or weights file) on `device`.
    pub fn open(path: impl Into<PathBuf>, device: Device) -> Result<Self> {
        Self::builder().weights(path).device(device).build()
    }

    pub fn config(&self) -> &Gpt2Config {
        &self.cfg
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Checkpoint tensors that are not read, with the reason.
    pub fn unused_tensors(&self) -> &[(String, &'static str)] {
        &self.weights.unused
    }

    /// The tokens the cache holds.
    pub fn cached_tokens(&self) -> &[u32] {
        &self.tokens
    }

    fn compile(&mut self, built: Built) -> Result<CompiledGraph> {
        let options = compile_options_for_profile(built.model.profile(), self.device);
        let (graph, _) = graph_from_built(built.model)?;
        let device = self.device;
        let mut g = with_param_sharing_scope(&self.scope, || {
            Session::new(device).compile_with(graph, &options)
        });
        for name in &built.weights {
            // already there when another graph of this model holds it
            if !g.param_already_set(name) {
                g.set_param(name, &self.weights.load(name)?);
            }
        }
        for (name, data) in &built.constants {
            g.set_param(name, data);
        }
        Ok(g)
    }

    fn check_ids(&self, ids: &[u32]) -> Result<()> {
        let v = self.cfg.vocab_size;
        match ids.iter().find(|&&t| t as usize >= v) {
            Some(t) => anyhow::bail!("token {t} is outside the vocabulary of {v}"),
            None => Ok(()),
        }
    }

    /// `ids` and their rows in the position table from `first` on, padded to `n`.
    fn inputs(&self, ids: &[u32], first: usize, n: usize) -> (Vec<f32>, Vec<f32>) {
        let mut tokens: Vec<f32> = ids.iter().map(|&t| t as f32).collect();
        let at = first + self.cfg.position_offset;
        let mut rows: Vec<f32> = (at..at + ids.len()).map(|p| p as f32).collect();
        tokens.resize(n, 0.0);
        rows.resize(n, 0.0);
        (tokens, rows)
    }

    /// Logits at every position of `ids`, `[len, vocab]`, in one run without the
    /// cache (which is left as it was).
    pub fn logits(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        ensure!(!ids.is_empty(), "no tokens");
        ensure!(
            ids.len() <= self.max_seq,
            "{} tokens exceed the context of {}",
            ids.len(),
            self.max_seq
        );
        self.check_ids(ids)?;
        // padding goes at the end, where no real token sees it
        let n = bucket(ids.len(), 16, self.max_seq);
        if self.full.as_ref().is_none_or(|(m, _)| *m != n) {
            let g = self.compile(flow::full(&self.cfg, n)?)?;
            self.full = Some((n, g));
        }
        let (tokens, rows) = self.inputs(ids, 0, n);
        let (_, g) = self.full.as_mut().context("no graph")?;
        let out = g.run(&[("ids", &tokens), ("positions", &rows)]);
        let mut y = out.into_iter().next().context("the graph has no output")?;
        y.truncate(ids.len() * self.cfg.vocab_size);
        Ok(y)
    }

    /// Append `ids` to the cache; the logits after the last one.
    pub fn feed(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        ensure!(!ids.is_empty(), "no tokens");
        let total = self.tokens.len() + ids.len();
        ensure!(
            total <= self.max_seq,
            "{total} tokens exceed the context of {}",
            self.max_seq
        );
        self.check_ids(ids)?;
        let mut logits = vec![];
        for part in ids.chunks(self.chunk) {
            logits = self.step(part)?;
        }
        Ok(logits)
    }

    fn step(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let (n, past, d) = (ids.len(), self.tokens.len(), self.cfg.hidden_size);
        let width = if n == 1 { 1 } else { self.chunk };
        // taken out for the run: an error leaves no half-updated graph behind
        let slot = if width == 1 {
            self.single.take()
        } else {
            self.chunked.take()
        };
        let mut s = match slot.filter(|s| s.capacity >= past + n) {
            Some(s) => s,
            None => {
                let capacity = bucket(past + n, MIN_CAPACITY, self.max_seq);
                Step {
                    width,
                    capacity,
                    synced: 0,
                    graph: self.compile(flow::step(&self.cfg, width, capacity)?)?,
                }
            }
        };
        let (tokens, rows) = self.inputs(ids, past, width);
        let mask = flow::mask(width, s.capacity, past);
        let last = [(n - 1) as f32];
        let fixed: [(&str, &[f32]); 4] = [
            ("ids", &tokens),
            ("positions", &rows),
            ("mask", &mask),
            ("last", &last),
        ];
        let names = past_kv_input_names(self.cfg.num_layers);
        let padded = |rows: &Vec<f32>| {
            let mut v = rows.clone();
            v.resize(s.capacity * d, 0.0);
            v
        };
        let logits = if self.resident {
            if s.synced < past || !s.graph.has_gpu_handle(&names[0]) {
                for (i, (name, rows)) in names.iter().zip(&self.cache).enumerate() {
                    ensure!(
                        s.graph.bind_gpu_handle(name, &padded(rows))
                            && s.graph.register_kv_row_feed(name, 1 + i),
                        "{:?} did not take the cache {name}",
                        self.device
                    );
                }
            }
            let out = s.graph.run_read_outputs(&fixed, Some(&[0]));
            for (i, cache) in self.cache.iter_mut().enumerate() {
                for r in 0..n {
                    let new = s.graph.read_output_row(1 + i, r, d);
                    let new = new.with_context(|| format!("reading {} back", names[i]))?;
                    cache.extend_from_slice(&new);
                }
            }
            let fed = (0..n).all(|r| s.graph.feed_kv_row(r, past + r, d));
            s.synced = if fed { past + n } else { 0 };
            out.into_iter().next()
        } else {
            let past: Vec<Vec<f32>> = self.cache.iter().map(padded).collect();
            let mut inputs = fixed.to_vec();
            inputs.extend(names.iter().zip(&past).map(|(n, p)| (n.as_str(), &p[..])));
            let mut out = s.graph.run(&inputs).into_iter();
            let logits = out.next();
            for (cache, new) in self.cache.iter_mut().zip(out) {
                cache.extend_from_slice(&new[..n * d]);
            }
            logits
        };
        self.tokens.extend_from_slice(ids);
        if s.width == 1 {
            self.single = Some(s);
        } else {
            self.chunked = Some(s);
        }
        logits.context("the graph has no output")
    }

    /// Forget all but the first `n` cached tokens.
    pub fn truncate(&mut self, n: usize) {
        self.tokens.truncate(n);
        for c in &mut self.cache {
            c.truncate(n * self.cfg.hidden_size);
        }
        for s in [&mut self.single, &mut self.chunked].into_iter().flatten() {
            s.synced = s.synced.min(n);
        }
    }

    /// Make the cache hold exactly `ids` and return the logits after the last:
    /// what it already has of them is kept, only the rest is run.
    pub fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        ensure!(!ids.is_empty(), "an empty prompt");
        let common = self.tokens.iter().zip(ids).take_while(|(a, b)| a == b);
        let keep = common.count().min(ids.len() - 1);
        self.truncate(keep);
        self.feed(&ids[keep..])
    }

    /// Continue `prompt`. `on_token` sees every token as it is chosen and stops
    /// the generation by returning false.
    pub fn generate_with(
        &mut self,
        prompt: &[u32],
        opts: &GenerateOptions,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Generation> {
        let mut sampling = Sampling::new(opts)?;
        let stop = opts.stop.clone().unwrap_or_else(|| self.cfg.eos.clone());
        let mut tokens = vec![];
        let mut logits = self.prefill(prompt)?;
        let reason = loop {
            if tokens.len() == opts.max_new_tokens {
                break StopReason::MaxNewTokens;
            }
            let t = sampling.next(&mut logits);
            tokens.push(t);
            let go_on = on_token(t);
            if stop.contains(&t) {
                break StopReason::StopToken;
            }
            if !go_on {
                break StopReason::Callback;
            }
            if tokens.len() == opts.max_new_tokens {
                break StopReason::MaxNewTokens;
            }
            if self.tokens.len() == self.max_seq {
                break StopReason::ContextFull;
            }
            logits = self.feed(&[t])?;
        };
        Ok(Generation { tokens, reason })
    }
}

impl LmRunner for Gpt2Model {
    fn family(&self) -> &'static str {
        match self.cfg.arch {
            Arch::Gpt2 => "gpt2",
            Arch::Opt => "opt",
        }
    }

    fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }

    fn predict_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
        self.prefill(prompt_ids)
    }

    /// Greedy, cached; ends after an end token of the checkpoint, when
    /// `on_token` returns false, or when the context is full.
    fn generate(
        &mut self,
        prompt_ids: &[u32],
        n_new: usize,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        let opts = GenerateOptions::greedy(n_new);
        Ok(self.generate_with(prompt_ids, &opts, on_token)?.tokens)
    }

    fn prefill_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
        self.prefill(prompt_ids)
    }

    fn decode_logits(&mut self, token: u32) -> Result<Vec<f32>> {
        self.feed(&[token])
    }
}

/// Make [`RUNNER`] constructible through `rlx_core::lm_registry`.
pub fn register() {
    use rlx_core::lm_registry::{LmRunnerRegistration, register_lm_runner};
    register_lm_runner(
        LmRunnerRegistration::new(RUNNER, |path, opts| {
            let mut b = Gpt2Model::builder()
                .weights(path)
                .device(opts.device_or_auto());
            if let Some(n) = opts.max_seq {
                b = b.max_seq(n);
            }
            Ok(Box::new(b.build()?))
        })
        .mmproj_note("GPT-2 and OPT are text-only"),
    );
}

#[cfg(test)]
mod tests {
    use super::bucket;

    #[test]
    fn buckets() {
        assert_eq!(bucket(1, 128, 1024), 128);
        assert_eq!(bucket(129, 128, 1024), 256);
        assert_eq!(bucket(600, 128, 1000), 1000);
        assert_eq!(bucket(5, 128, 64), 64);
    }
}
