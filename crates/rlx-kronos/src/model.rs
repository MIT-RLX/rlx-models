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

//! The autoregressive model, decoding a batch of series side by side.
//!
//! A forecast is `start`, then `second` and `push` for every candle. While the window has
//! room, a candle costs one step over cached keys and values. Once it is full the oldest
//! candle leaves, every hidden state that had seen it changes, and the window is run anew.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use rlx_core::validate_standard_device;
use rlx_runtime::Device;

use crate::candles::{TIME_FEATURES, TimeFeatures};
use crate::config::ModelConfig;
use crate::graph::{self, Size, TIME_TABLES};
use crate::net::{Cached, Graphs, bucket, chunks, finite};
use crate::tokenizer::Codes;
use crate::weights::{Manifest, Weights};

/// One series' candles in the window.
#[derive(Clone, Default)]
struct Row {
    s1: Vec<u32>,
    s2: Vec<u32>,
    time: Vec<TimeFeatures>,
}

/// What a run over whole windows returns.
#[derive(Default)]
struct WindowOut {
    logits: Vec<f32>,
    /// Per tensor, `[rows, stride, d]`: the second head's pair, then every layer's.
    second: Vec<Vec<f32>>,
    layers: Vec<Vec<f32>>,
    hidden: Vec<f32>,
    stride: usize,
}

/// Kronos-mini, Kronos-small or Kronos-base, with one decoding session.
pub struct KronosModel {
    cfg: ModelConfig,
    weights: Weights,
    device: Device,
    max_context: usize,
    /// Reuse keys and values where that is exact (default). Off, every candle runs the
    /// whole window, as the published code does.
    pub cache: bool,
    /// Keep the caches inside the compiled graphs where the device can (default).
    pub resident: bool,
    windows: Graphs,
    windows_with_caches: Graphs,
    step: Option<Cached>,
    second: Option<Cached>,
    rows: Vec<Row>,
    /// Hidden state of the last candle, `[rows, d]`.
    hidden: Vec<f32>,
    /// Candles the caches of `step` and of `second` hold; 0 when they are of another window.
    cached: usize,
    cached_second: usize,
}

impl KronosModel {
    /// A folder with `config.json` and `model.safetensors`.
    pub fn load(dir: impl AsRef<Path>, device: Device) -> Result<Self> {
        let dir = dir.as_ref();
        let cfg = ModelConfig::from_file(dir.join("config.json"))?;
        let weights = Weights::open(dir, Manifest::model(&cfg))?;
        Self::new(cfg, weights, device)
    }

    /// From a safetensors file in memory.
    pub fn from_bytes(cfg: ModelConfig, file: Vec<u8>, device: Device) -> Result<Self> {
        let weights = Weights::from_bytes(file, Manifest::model(&cfg))?;
        Self::new(cfg, weights, device)
    }

    fn new(cfg: ModelConfig, weights: Weights, device: Device) -> Result<Self> {
        validate_standard_device("kronos", device)?;
        Ok(Self {
            max_context: cfg.context(),
            cfg,
            weights,
            device,
            cache: true,
            resident: true,
            windows: Graphs::default(),
            windows_with_caches: Graphs::default(),
            step: None,
            second: None,
            rows: vec![],
            hidden: vec![],
            cached: 0,
            cached_second: 0,
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    /// Checkpoint tensors that no graph reads, with the reason.
    pub fn unused_tensors(&self) -> Vec<(String, &'static str)> {
        let unused = Manifest::model(&self.cfg).unused;
        unused.into_iter().map(|(n, _, why)| (n, why)).collect()
    }

    /// Candles the model looks back on.
    pub fn max_context(&self) -> usize {
        self.max_context
    }

    /// Look back on fewer candles than the model was trained for.
    pub fn set_max_context(&mut self, n: usize) -> Result<()> {
        let most = self.cfg.context();
        ensure!(
            (1..=most).contains(&n),
            "a context of {n} candles: this model has 1 to {most}"
        );
        self.max_context = n;
        self.rows.clear();
        Ok(())
    }

    fn check(&self, s1: &[u32], s2: &[u32], time: &[TimeFeatures]) -> Result<()> {
        let v = self.cfg.vocab();
        for &t in s1.iter().chain(s2) {
            ensure!(
                (t as usize) < v,
                "token {t} is outside the vocabulary of {v}"
            );
        }
        for t in time {
            for (column, name, size) in TIME_TABLES {
                ensure!(
                    (t[column] as usize) < size,
                    "{name} {} in a timestamp",
                    t[column]
                );
            }
        }
        Ok(())
    }

    /// Inputs s1, s2 and time features of the candles `at(row, step)`.
    fn inputs(&self, picks: impl Iterator<Item = Option<(usize, usize)>>) -> Vec<Vec<f32>> {
        let mut out = vec![vec![]; 2 + TIME_FEATURES];
        for pick in picks {
            let (s1, s2, time) = match pick {
                Some((r, t)) => {
                    let row = &self.rows[r];
                    (row.s1[t], row.s2[t], row.time[t])
                }
                None => (0, 0, [0; TIME_FEATURES]),
            };
            out[0].push(s1 as f32);
            out[1].push(s2 as f32);
            for (o, (column, _, _)) in out[2..].iter_mut().zip(TIME_TABLES) {
                o.push(time[column] as f32);
            }
        }
        out
    }

    fn named(inputs: &[Vec<f32>]) -> Vec<(&'static str, &[f32])> {
        let names = ["s1", "s2"].into_iter();
        let names = names.chain(TIME_TABLES.map(|(_, name, _)| name));
        names.zip(inputs.iter().map(Vec::as_slice)).collect()
    }

    /// Run the windows of every `every`-th row.
    fn window(&mut self, every: usize, caches: bool) -> Result<WindowOut> {
        let rows: Vec<usize> = (0..self.rows.len()).step_by(every).collect();
        let len = self.rows[0].s1.len();
        let (n, runs) = chunks(rows.len());
        // padding goes on the right, where no real candle sees it
        let size = Size {
            rows: n,
            steps: bucket(len, self.max_context),
        };
        let mut graphs = std::mem::take(if caches {
            &mut self.windows_with_caches
        } else {
            &mut self.windows
        });
        let (cfg, w, device) = (&self.cfg, &self.weights, self.device);
        let graph = graphs.get(size, |s| graph::window(cfg, w, s, caches, device))?;
        let mut out = WindowOut {
            stride: size.steps,
            second: vec![vec![]; 2],
            layers: vec![vec![]; if caches { 2 * cfg.n_layers } else { 0 }],
            ..Default::default()
        };
        let last: Vec<f32> = (0..n).map(|r| (r * size.steps + len - 1) as f32).collect();
        for run in runs {
            let picks = (0..n * size.steps).map(|i| {
                let (r, t) = (run.start + i / size.steps, i % size.steps);
                (r < run.end && t < len).then(|| (rows[r], t))
            });
            let inputs = self.inputs(picks);
            let mut named = Self::named(&inputs);
            named.push(("last", &last));
            let y = graph.run(&named);
            ensure!(y.len() == 4 + out.layers.len(), "outputs are missing");
            let to = [&mut out.logits, &mut out.hidden].into_iter();
            let to = to.chain(&mut out.second).chain(&mut out.layers);
            for (to, y) in to.zip(y) {
                to.extend_from_slice(&y[..y.len() / n * run.len()]);
            }
        }
        finite(&out.logits)?;
        finite(&out.hidden)?;
        *(if caches {
            &mut self.windows_with_caches
        } else {
            &mut self.windows
        }) = graphs;
        Ok(out)
    }

    /// A cached graph for `need` candles before the current one.
    fn cached_graph(&mut self, second: bool, need: usize) -> Result<Cached> {
        let rows = self.rows.len();
        let old = if second {
            self.second.take()
        } else {
            self.step.take()
        };
        if let Some(c) = old.filter(|c| c.size.rows == rows && c.size.steps >= need) {
            return Ok(c);
        }
        let steps = bucket(need, self.max_context);
        let size = Size { rows, steps };
        let (cfg, w, device) = (&self.cfg, &self.weights, self.device);
        let (graph, layers, heads) = if second {
            (graph::second(cfg, w, size, device)?, 1, 1)
        } else {
            (graph::step(cfg, w, size, device)?, cfg.n_layers, 2)
        };
        let shape = [layers, cfg.d_model, heads];
        Ok(Cached::new(size, graph, shape, device, self.resident))
    }

    /// Run the window of every row, `copies` neighbours being equal; s1 logits.
    fn rerun(&mut self, copies: usize, caches: bool, reserve: usize) -> Result<Vec<f32>> {
        (self.cached, self.cached_second) = (0, 0);
        let len = self.rows[0].s1.len();
        let need = (len + reserve).min(self.max_context);
        let mut out = self.window(copies, caches)?;
        // the second head adds the last candle itself
        let mut second = self.cached_graph(true, need)?;
        second.fill(&out.second, out.stride, len - 1, copies)?;
        self.second = Some(second);
        self.cached_second = len - 1;
        out.second.clear();
        if caches {
            let mut step = self.cached_graph(false, need)?;
            step.fill(&out.layers, out.stride, len, copies)?;
            self.step = Some(step);
            self.cached = len;
        }
        let repeat = |x: &[f32]| -> Vec<f32> {
            let rows = x.chunks_exact(x.len() * copies / self.rows.len());
            rows.flat_map(|r| r.repeat(copies)).collect()
        };
        self.hidden = repeat(&out.hidden);
        Ok(repeat(&out.logits))
    }

    /// Begin with histories of equal length, each continued `copies` times: the rows are
    /// the copies of the first history, then those of the next. `horizon` candles are
    /// expected to follow; more are possible. Returns the s1 logits, `[rows, vocab]`.
    pub fn start(
        &mut self,
        codes: &Codes,
        time: &[TimeFeatures],
        histories: usize,
        copies: usize,
        horizon: usize,
    ) -> Result<Vec<f32>> {
        let n = codes.s1.len();
        ensure!(histories > 0 && copies > 0 && n > 0, "nothing to continue");
        ensure!(
            n.is_multiple_of(histories) && codes.s2.len() == n && time.len() == n,
            "{n} s1, {} s2 and {} timestamps for {histories} histories",
            codes.s2.len(),
            time.len()
        );
        self.check(&codes.s1, &codes.s2, time)?;
        let len = n / histories;
        let keep = len.min(self.max_context);
        self.rows.clear();
        for h in 0..histories {
            let range = (h + 1) * len - keep..(h + 1) * len;
            let row = Row {
                s1: codes.s1[range.clone()].to_vec(),
                s2: codes.s2[range.clone()].to_vec(),
                time: time[range].to_vec(),
            };
            self.rows.extend(std::iter::repeat_n(row, copies));
        }
        // of no use when the first new candle already pushes one out, or none follows
        let caches = self.cache && keep < self.max_context && horizon > 1;
        self.rerun(copies, caches, horizon)
    }

    /// The s2 logits of the next candle, given the s1 chosen for each row.
    pub fn second(&mut self, s1: &[u32]) -> Result<Vec<f32>> {
        let n = self.rows.len();
        ensure!(n > 0 && s1.len() == n, "{} tokens for {n} rows", s1.len());
        self.check(s1, &[], &[])?;
        let past = self.rows[0].s1.len() - 1;
        let s1: Vec<f32> = s1.iter().map(|&t| t as f32).collect();
        // taken out for the run: an error leaves no half-updated graph behind
        let mut graph = self.second.take().context("start comes first")?;
        let out = graph.run(&[("s1", &s1), ("hidden", &self.hidden)], past)?;
        self.cached_second = past + 1;
        self.second = Some(graph);
        out.into_iter().next().context("no logits")
    }

    /// Append the chosen candle and its time to each row; the s1 logits of the next.
    pub fn push(&mut self, chosen: &Codes, time: &[TimeFeatures]) -> Result<Vec<f32>> {
        let n = self.rows.len();
        ensure!(
            n > 0 && chosen.s1.len() == n && chosen.s2.len() == n && time.len() == n,
            "{} tokens and {} timestamps for {n} rows",
            chosen.s1.len(),
            time.len()
        );
        self.check(&chosen.s1, &chosen.s2, time)?;
        let past = self.rows[0].s1.len();
        let slides = past == self.max_context;
        for (r, row) in self.rows.iter_mut().enumerate() {
            if slides {
                row.s1.remove(0);
                row.s2.remove(0);
                row.time.remove(0);
            }
            row.s1.push(chosen.s1[r]);
            row.s2.push(chosen.s2[r]);
            row.time.push(time[r]);
        }
        let holds =
            |c: &Option<Cached>, n| n == past && c.as_ref().is_some_and(|c| c.size.steps >= n);
        if slides || !self.cache {
            return self.rerun(1, false, 1);
        }
        if !holds(&self.step, self.cached) || !holds(&self.second, self.cached_second) {
            return self.rerun(1, true, past.max(32));
        }
        self.cached = 0;
        let inputs = self.inputs((0..n).map(|r| Some((r, past))));
        let (cos, sin) = graph::rotary(past..past + 1, &self.weights.frequencies);
        let mut named = Self::named(&inputs);
        named.extend([("cos", &cos[..]), ("sin", &sin[..])]);
        let mut step = self.step.take().context("no step graph")?;
        let mut out = step.run(&named, past)?.into_iter();
        // more than the graph has places for when it is full: `holds` then says no
        self.cached = past + 1;
        self.step = Some(step);
        let logits = out.next().context("no logits")?;
        self.hidden = out.next().context("no hidden state")?;
        Ok(logits)
    }
}
