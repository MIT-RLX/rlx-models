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

//! [`TextEncoder`]: load, compile, run.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use rlx_core::validate_standard_device;
use rlx_core::weight_map::WeightMap;
use rlx_runtime::{CompiledGraph, Device};

use crate::config::{Family, TextEncoderConfig};
use crate::flow::{INPUT_IDS, INPUT_MASK, INPUT_POSITIONS, INPUT_TYPES, build_flow};
use crate::tensors::{Names, Task};

/// Where the weights are read from at each compilation.
#[derive(Debug, Clone)]
enum Source {
    File(PathBuf),
    Bytes(Arc<[u8]>),
}

impl Source {
    fn open(&self) -> Result<WeightMap> {
        match self {
            Self::File(p) => WeightMap::from_file(p.to_str().context("non-UTF-8 weights path")?),
            Self::Bytes(b) => WeightMap::from_bytes(b),
        }
    }
}

/// Token rows of one length, padded on the right, row after row.
#[derive(Debug, Clone, Copy)]
pub struct Tokens<'a> {
    pub ids: &'a [u32],
    /// 1 for a token, 0 for padding.
    pub mask: &'a [u32],
    /// Segment ids, for models with token types (GTE); zeros when `None`.
    pub types: Option<&'a [u32]>,
    /// Tokens per row, padding included.
    pub seq: usize,
}

#[derive(Debug, Clone)]
pub struct TextEncoderBuilder {
    source: Option<Source>,
    config: Option<TextEncoderConfig>,
    task: Option<Task>,
    device: Device,
    buckets: bool,
}

impl TextEncoderBuilder {
    /// A checkpoint folder (`config.json`, `model.safetensors`), or the weights file.
    pub fn weights(mut self, path: impl Into<PathBuf>) -> Self {
        self.source = Some(Source::File(path.into()));
        self
    }
    /// The contents of a safetensors file; needs [`Self::config`].
    pub fn weight_bytes(mut self, bytes: impl Into<Arc<[u8]>>) -> Self {
        self.source = Some(Source::Bytes(bytes.into()));
        self
    }
    /// Default: `config.json` beside the weights.
    pub fn config(mut self, c: TextEncoderConfig) -> Self {
        self.config = Some(c);
        self
    }
    /// Default: what the checkpoint was saved for ([`Task::detect`]).
    pub fn task(mut self, t: Task) -> Self {
        self.task = Some(t);
        self
    }
    pub fn device(mut self, d: Device) -> Self {
        self.device = d;
        self
    }
    /// Whether to round lengths up so that near lengths share a graph
    /// (default true). The result is the same.
    pub fn buckets(mut self, on: bool) -> Self {
        self.buckets = on;
        self
    }

    pub fn build(self) -> Result<TextEncoder> {
        validate_standard_device("text-encoders", self.device)?;
        let mut source = self.source.context(".weights(...) is required")?;
        let cfg = match (self.config, &mut source) {
            (Some(c), Source::File(p)) if p.is_dir() => {
                p.push("model.safetensors");
                c
            }
            (Some(c), _) => c,
            (None, Source::Bytes(_)) => anyhow::bail!(".weight_bytes(...) needs .config(...)"),
            (None, Source::File(p)) => {
                if p.is_dir() {
                    p.push("model.safetensors");
                }
                let dir = p.parent().unwrap_or(Path::new("."));
                TextEncoderConfig::from_file(&dir.join("config.json"))?
            }
        };
        let w = source.open()?;
        let task = match self.task {
            Some(t) => t,
            None => Task::detect(&cfg, &w)?,
        };
        let unread = Names::detect(cfg.family, &w)?.check(&cfg, task, &w)?;
        Ok(TextEncoder {
            cfg,
            source,
            task,
            device: self.device,
            buckets: self.buckets,
            unread,
            graph: None,
        })
    }
}

/// A checkpoint and the graph compiled for the last batch shape it ran.
pub struct TextEncoder {
    cfg: TextEncoderConfig,
    source: Source,
    task: Task,
    device: Device,
    buckets: bool,
    unread: Vec<(String, &'static str)>,
    graph: Option<((usize, usize), CompiledGraph)>,
}

/// `seq` rounded up to a multiple of 16, or of an eighth of its power of two.
fn bucket(seq: usize, max: usize) -> usize {
    let step = (seq.next_power_of_two() / 8).max(16);
    seq.next_multiple_of(step).min(max)
}

impl TextEncoder {
    pub fn builder() -> TextEncoderBuilder {
        TextEncoderBuilder {
            source: None,
            config: None,
            task: None,
            device: Device::Cpu,
            buckets: true,
        }
    }

    pub fn config(&self) -> &TextEncoderConfig {
        &self.cfg
    }

    pub fn task(&self) -> Task {
        self.task
    }

    /// Tensors of the checkpoint the graph does not read, with the reason.
    pub fn unread_tensors(&self) -> &[(String, &'static str)] {
        &self.unread
    }

    /// Runs the model: `[rows, seq, hidden]`, `[rows, seq, vocab]`,
    /// `[rows, labels]` or `[rows, seq, labels]` by [`Self::task`]. Values at
    /// padding positions have no meaning.
    pub fn run(&mut self, x: Tokens<'_>) -> Result<Vec<f32>> {
        let (n, s) = (x.ids.len(), x.seq);
        ensure!(
            s > 0 && n > 0 && n.is_multiple_of(s),
            "{n} ids are not rows of {s}"
        );
        ensure!(
            x.mask.len() == n,
            "{} mask values for {n} ids",
            x.mask.len()
        );
        ensure!(
            s <= self.cfg.max_seq(),
            "{s} tokens; the model takes {}",
            self.cfg.max_seq()
        );
        if let Some(id) = x.ids.iter().find(|&&i| i as usize >= self.cfg.vocab_size) {
            anyhow::bail!(
                "token {id} is outside the vocabulary of {}",
                self.cfg.vocab_size
            );
        }
        let rows = n / s;
        let padded = match self.buckets {
            true => bucket(s, self.cfg.max_seq()),
            false => s,
        };
        let pad = |v: &mut dyn Iterator<Item = u32>, fill: usize| -> Vec<f32> {
            let v: Vec<f32> = v.map(|i| i as f32).collect();
            let mut out = vec![fill as f32; rows * padded];
            for (o, r) in out.chunks_exact_mut(padded).zip(v.chunks_exact(s)) {
                o[..s].copy_from_slice(r);
            }
            out
        };
        let mut inputs = vec![
            (
                INPUT_IDS,
                pad(&mut x.ids.iter().copied(), self.cfg.pad_token_id),
            ),
            (
                INPUT_MASK,
                pad(&mut x.mask.iter().map(|&m| (m != 0) as u32), 0),
            ),
        ];
        if self.cfg.rope.is_none() {
            inputs.push((INPUT_POSITIONS, self.positions(&inputs[0].1, padded)));
        }
        if self.cfg.type_vocab_size > 1 {
            let zeros;
            let t = match x.types {
                Some(t) => t,
                None => {
                    zeros = vec![0; n];
                    &zeros
                }
            };
            ensure!(
                t.len() == n && t.iter().all(|&t| (t as usize) < self.cfg.type_vocab_size),
                "token types must be {n} values below {}",
                self.cfg.type_vocab_size
            );
            inputs.push((INPUT_TYPES, pad(&mut t.iter().copied(), 0)));
        }
        let graph = self.graph(rows, padded)?;
        let inputs: Vec<(&str, &[f32])> = inputs.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        let out = graph.run(&inputs);
        let mut y = out.into_iter().next().context("the graph has no output")?;
        if padded != s && !matches!(self.task, Task::SequenceClassification { .. }) {
            let width = y.len() / (rows * padded);
            for r in 0..rows {
                let from = r * padded * width;
                y.copy_within(from..from + s * width, r * s * width);
            }
            y.truncate(n * width);
        }
        Ok(y)
    }

    /// Position-table rows. MPNet counts the tokens that are not its padding
    /// token, starting after the padding index; DistilBERT counts places.
    fn positions(&self, ids: &[f32], seq: usize) -> Vec<f32> {
        let pad = self.cfg.pad_token_id;
        ids.chunks_exact(seq)
            .flat_map(|row| {
                let mut seen = 0;
                row.iter()
                    .enumerate()
                    .map(move |(i, &id)| match self.cfg.family {
                        Family::MpNet if id as usize == pad => pad as f32,
                        Family::MpNet => {
                            seen += 1;
                            (pad + seen) as f32
                        }
                        _ => i as f32,
                    })
            })
            .collect()
    }

    fn graph(&mut self, batch: usize, seq: usize) -> Result<&mut CompiledGraph> {
        if self.graph.as_ref().is_none_or(|(s, _)| *s != (batch, seq)) {
            self.graph = None; // free the old one before building the next
            let built = build_flow(&self.cfg, &mut self.source.open()?, self.task, batch, seq)?;
            let g = rlx_core::flow_util::compile_built(built, self.device)?;
            self.graph = Some(((batch, seq), g));
        }
        Ok(&mut self.graph.as_mut().expect("just compiled").1)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn buckets_are_close_above() {
        for (seq, want) in [
            (1, 16),
            (16, 16),
            (17, 32),
            (130, 160),
            (513, 640),
            (8000, 8192),
        ] {
            assert_eq!(super::bucket(seq, 8192), want);
        }
        assert_eq!(super::bucket(510, 512), 512);
        assert_eq!(super::bucket(500, 510), 510);
    }
}
