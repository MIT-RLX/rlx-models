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

//! `BartForConditionalGeneration` / `MBartForConditionalGeneration`:
//! encoder, cross-attention K/V computed once per source, and a decoder that
//! runs one cached token at a time.

use crate::config::{BartConfig, Task};
use crate::graph::{self, Keys};
use crate::weights::Weights;
use anyhow::{Context, Result, bail, ensure};
use rlx_core::flow_bridge::compile_options_for_profile;
use rlx_core::flow_util::graph_from_built;
use rlx_flow::{BuiltModel, WeightSource};
use rlx_nllb::weight_source::ShapeRecorder;
use rlx_runtime::{CompiledGraph, Device, Session};
use rlx_t5::TokenBatch;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

/// Position `p` is row `p + 2` of the learned table.
pub(crate) const POSITION_OFFSET: usize = 2;
/// Compiled encoder graphs kept (most recent first).
const RESIDENT: usize = 2;
/// Fewest source rows a step graph is built for. Masked rows are cheap there,
/// and one graph then serves every short source.
const MIN_STEP_SRC: usize = 64;
/// Decoder cache rows to start with; doubled whenever they run out.
const MIN_CAPACITY: usize = 32;

/// Names a parameter-sharing scope per loaded model.
static NEXT_MODEL: AtomicU64 = AtomicU64::new(1);
static NEXT_STATE: AtomicU64 = AtomicU64::new(1);

/// Source lengths are padded (masked) to a multiple of a quarter of the next
/// power of two, and of 16, so nearby lengths reuse one graph.
pub(crate) fn bucket(len: usize) -> usize {
    len.next_multiple_of((len.next_power_of_two() / 4).max(16))
}

/// Config and weights: what every graph of a model is built from.
pub(crate) struct Net {
    pub cfg: BartConfig,
    pub weights: Weights,
    device: Device,
    keys: Keys,
    scope: String,
}

impl Net {
    pub fn load(dir: &Path, device: Device, task: Task) -> Result<Self> {
        rlx_core::validate_standard_device("bart", device)?;
        let cfg = BartConfig::from_file(dir)?;
        ensure!(
            cfg.task == task,
            "bart: {} is a {:?} checkpoint, not {task:?}",
            dir.display(),
            cfg.task
        );
        let weights = Weights::open(dir, &cfg)?;
        Ok(Self {
            keys: Keys::of(&weights),
            cfg,
            weights,
            device,
            scope: format!("rlx-bart-{}", NEXT_MODEL.fetch_add(1, Ordering::Relaxed)),
        })
    }

    /// The `ids` and `positions` inputs for `rows` equal rows of ids, the first
    /// column at position `start`, padded to `to` columns. What the padding
    /// reads does not matter: it is masked.
    pub fn inputs(
        &self,
        ids: &[u32],
        rows: usize,
        start: usize,
        to: usize,
    ) -> Result<[Vec<f32>; 2]> {
        let len = ids.len() / rows;
        ensure!(
            start + len <= self.cfg.max_position_embeddings,
            "bart: {} tokens, but the model has {} positions",
            start + len,
            self.cfg.max_position_embeddings
        );
        if let Some(id) = ids.iter().find(|&&id| id as usize >= self.cfg.vocab_size) {
            bail!(
                "bart: token id {id} is outside the vocabulary ({})",
                self.cfg.vocab_size
            );
        }
        let ids: Vec<f32> = ids.iter().map(|&t| t as f32).collect();
        let row = (0..len).map(|i| (start + i + POSITION_OFFSET) as f32);
        let positions: Vec<f32> = row.collect::<Vec<_>>().repeat(rows);
        Ok([ids, positions].map(|x| pad_rows(&x, rows, 1, to)))
    }

    /// Compile what `build` returns and stream the weights it took into it.
    /// Graphs of one model share weight pages where the backend can.
    pub fn compile(
        &mut self,
        build: impl FnOnce(&BartConfig, &Keys, &mut dyn WeightSource) -> Result<BuiltModel>,
    ) -> Result<CompiledGraph> {
        let mut rec = ShapeRecorder::new(&self.weights.src);
        let built = build(&self.cfg, &self.keys, &mut rec)?;
        let taken = rec.into_taken();
        let options = compile_options_for_profile(built.profile(), self.device);
        let (graph, params) = graph_from_built(built)?;
        let session = Session::new(self.device);
        let mut g = rlx_runtime::with_param_sharing_scope(&self.scope, || {
            session.compile_with(graph, &options)
        });
        self.weights.src.stream_into(&mut g, &taken)?;
        self.weights.release()?;
        // The recorder left checkpoint tensors empty; these are the builder's.
        for (name, data) in params.iter().filter(|(_, data)| !data.is_empty()) {
            g.set_param(name, data);
        }
        Ok(g)
    }
}

/// `rows` of `len` items of `width` values, zero-padded to `to` items each.
pub(crate) fn pad_rows(x: &[f32], rows: usize, width: usize, to: usize) -> Vec<f32> {
    let row = x.len() / rows;
    let mut out = vec![0.0; rows * to * width];
    for (dst, src) in out.chunks_mut(to * width).zip(x.chunks(row)) {
        dst[..row].copy_from_slice(src);
    }
    out
}

pub(crate) fn keep_f32(tokens: &TokenBatch) -> Vec<f32> {
    tokens.keep.iter().map(|&k| k as u8 as f32).collect()
}

/// An encoded batch of sources.
pub struct Encoded {
    pub batch: usize,
    /// Source length (padded, as given).
    pub len: usize,
    /// `[batch, len, d_model]`.
    pub hidden: Vec<f32>,
    /// `[batch, len]`, 1 = attend.
    keep: Vec<f32>,
    /// Source rows of the K/V below.
    src: usize,
    /// `[K, V]` per decoder layer, `[batch, src, d_model]`.
    cross: Vec<[Vec<f32>; 2]>,
}

/// Decoder cache for `rows` sequences.
pub struct DecodeState {
    id: u64,
    rows: usize,
    src: usize,
    capacity: usize,
    past: usize,
    width: usize,
    /// `[K, V]` per layer, `[rows, capacity, d_model]`, `past` rows filled.
    kv: Vec<[Vec<f32>; 2]>,
    cross: Vec<[Vec<f32>; 2]>,
    src_mask: Vec<f32>,
}

impl DecodeState {
    /// Tokens fed so far.
    pub fn len(&self) -> usize {
        self.past
    }

    pub fn is_empty(&self) -> bool {
        self.past == 0
    }

    /// Sequence `i` continues from old sequence `parents[i]`. Both must
    /// belong to the same source.
    pub fn reorder(&mut self, parents: &[usize]) {
        assert_eq!(parents.len(), self.rows);
        if parents.iter().enumerate().all(|(i, &p)| i == p) {
            return;
        }
        let (row, used) = (self.capacity * self.width, self.past * self.width);
        for buf in self.kv.iter_mut().flatten() {
            let old = buf.clone();
            for (i, &p) in parents.iter().enumerate() {
                buf[i * row..][..used].copy_from_slice(&old[p * row..][..used]);
            }
        }
    }

    fn grow(&mut self) {
        self.capacity *= 2;
        for buf in self.kv.iter_mut().flatten() {
            *buf = pad_rows(buf, self.rows, self.width, self.capacity);
        }
    }
}

struct Slot {
    batch: usize,
    len: usize,
    graph: CompiledGraph,
}

/// The step graphs of one `(rows, src)`, by cache capacity.
#[derive(Default)]
struct Steps {
    rows: usize,
    src: usize,
    graphs: Vec<(usize, CompiledGraph)>,
    /// [`DecodeState::id`] and capacity whose source was bound last. The
    /// graphs may share the pages it was written to.
    bound: (u64, usize),
}

/// BART or mBART with its language-model head.
pub struct BartModel {
    net: Net,
    encoders: Vec<Slot>,
    cross: Option<Slot>,
    steps: Steps,
}

impl BartModel {
    /// Load from a model directory (`config.json` and weights).
    pub fn load(dir: &Path, device: Device) -> Result<Self> {
        Ok(Self {
            net: Net::load(dir, device, Task::Generation)?,
            encoders: Vec::new(),
            cross: None,
            steps: Steps::default(),
        })
    }

    pub fn config(&self) -> &BartConfig {
        &self.net.cfg
    }

    /// Checkpoint tensors that are not read, with the reason.
    pub fn unused_tensors(&self) -> &[(String, &'static str)] {
        &self.net.weights.unused
    }

    fn encoder_hidden(&mut self, tokens: &TokenBatch) -> Result<Vec<f32>> {
        let (batch, len, d) = (tokens.batch, tokens.len, self.net.cfg.d_model);
        let padded = bucket(len);
        let [ids, positions] = self.net.inputs(&tokens.ids, batch, 0, padded)?;
        let mask = pad_rows(&keep_f32(tokens), batch, 1, padded);
        let key = (batch, padded);
        match self.encoders.iter().position(|s| (s.batch, s.len) == key) {
            Some(i) => self.encoders[..=i].rotate_right(1),
            None => {
                let graph = self
                    .net
                    .compile(|cfg, k, w| graph::encoder(cfg, k, w, batch, padded))?;
                self.encoders.truncate(RESIDENT - 1);
                let slot = Slot {
                    batch,
                    len: padded,
                    graph,
                };
                self.encoders.insert(0, slot);
            }
        }
        let out = self.encoders[0]
            .graph
            .run(&[("ids", &ids), ("positions", &positions), ("mask", &mask)])
            .into_iter()
            .next()
            .filter(|o| o.len() == batch * padded * d)
            .context("bart: encoder graph produced no output")?;
        let rows = out.chunks(padded * d);
        Ok(rows.flat_map(|r| &r[..len * d]).copied().collect())
    }

    /// Run the encoder and project its output to cross-attention K/V.
    pub fn encode(&mut self, tokens: &TokenBatch) -> Result<Encoded> {
        let (batch, len, d) = (tokens.batch, tokens.len, self.net.cfg.d_model);
        let hidden = self.encoder_hidden(tokens)?;
        let src = bucket(len).max(MIN_STEP_SRC);
        if self.cross.as_ref().map(|c| (c.batch, c.len)) != Some((batch, src)) {
            let graph = self
                .net
                .compile(|cfg, k, w| graph::cross_kv(cfg, k, w, batch, src))?;
            self.cross = Some(Slot {
                batch,
                len: src,
                graph,
            });
        }
        let padded = pad_rows(&hidden, batch, d, src);
        let graph = &mut self.cross.as_mut().expect("compiled above").graph;
        let mut out = graph.run(&[("hidden", &padded)]).into_iter();
        let mut cross = Vec::new();
        for i in 0..self.net.cfg.decoder_layers {
            let kv = [out.next(), out.next()].map(|t| t.filter(|t| t.len() == batch * src * d));
            let [Some(k), Some(v)] = kv else {
                bail!("bart: cross-attention K/V of layer {i} missing");
            };
            cross.push([k, v]);
        }
        Ok(Encoded {
            batch,
            len,
            hidden,
            keep: keep_f32(tokens),
            src,
            cross,
        })
    }

    /// Fresh cache for `beams` sequences per source.
    pub fn start_decode(&self, enc: &Encoded, beams: usize) -> Result<DecodeState> {
        ensure!(beams > 0, "bart: need at least one beam");
        let repeat = |t: &[f32]| -> Vec<f32> {
            t.chunks(t.len() / enc.batch)
                .flat_map(|item| item.repeat(beams))
                .collect()
        };
        let rows = enc.batch * beams;
        let width = self.net.cfg.d_model;
        let empty = || vec![0.0; rows * MIN_CAPACITY * width];
        Ok(DecodeState {
            id: NEXT_STATE.fetch_add(1, Ordering::Relaxed),
            rows,
            src: enc.src,
            capacity: MIN_CAPACITY,
            past: 0,
            width,
            kv: enc.cross.iter().map(|_| [empty(), empty()]).collect(),
            cross: enc
                .cross
                .iter()
                .map(|[k, v]| [repeat(k), repeat(v)])
                .collect(),
            src_mask: repeat(&pad_rows(&enc.keep, enc.batch, 1, enc.src)),
        })
    }

    /// The step graph for `state`, with its source bound.
    fn step_graph(&mut self, state: &DecodeState) -> Result<&mut CompiledGraph> {
        let (rows, src, capacity) = (state.rows, state.src, state.capacity);
        // Kept until the new graph has mapped the weights they share.
        let mut stale = None;
        if (self.steps.rows, self.steps.src) != (rows, src) {
            let fresh = Steps {
                rows,
                src,
                ..Steps::default()
            };
            stale = Some(std::mem::replace(&mut self.steps, fresh));
        }
        let known = self.steps.graphs.iter().position(|(c, _)| *c == capacity);
        let at = match known {
            Some(i) => i,
            None => {
                let graph = self
                    .net
                    .compile(|cfg, k, w| graph::step(cfg, k, w, rows, src, capacity))?;
                self.steps.graphs.push((capacity, graph));
                self.steps.graphs.len() - 1
            }
        };
        drop(stale);
        let graph = &mut self.steps.graphs[at].1;
        if self.steps.bound != (state.id, capacity) {
            graph.set_param(graph::SRC_MASK, &state.src_mask);
            for (i, kv) in state.cross.iter().enumerate() {
                for (name, t) in graph::cross_names(i).iter().zip(kv) {
                    graph.set_param(name, t);
                }
            }
            self.steps.bound = (state.id, capacity);
        }
        Ok(graph)
    }

    /// Feed one token per sequence; returns the next-token logits
    /// `[rows, vocab]`.
    pub fn step(&mut self, state: &mut DecodeState, tokens: &[u32]) -> Result<Vec<f32>> {
        let rows = state.rows;
        ensure!(
            tokens.len() == rows,
            "bart: {} tokens for {rows} sequences",
            tokens.len()
        );
        let [ids, positions] = self.net.inputs(tokens, rows, state.past, 1)?;
        if state.past == state.capacity {
            state.grow();
        }
        let (past, capacity, d) = (state.past, state.capacity, state.width);
        let mask: Vec<f32> = (0..=capacity)
            .map(|i| (i < past || i == capacity) as u8 as f32)
            .collect();
        let mask = mask.repeat(rows);
        let vocab = self.net.cfg.vocab_size;
        let graph = self.step_graph(state)?;
        let names: Vec<[String; 2]> = (0..state.kv.len()).map(graph::past_names).collect();
        let mut inputs: Vec<(&str, &[f32])> =
            vec![("ids", &ids), ("positions", &positions), ("mask", &mask)];
        for (name, t) in names.iter().flatten().zip(state.kv.iter().flatten()) {
            inputs.push((name, t));
        }
        let mut out = graph.run(&inputs).into_iter();
        let logits = out
            .next()
            .filter(|l| l.len() == rows * vocab)
            .context("bart: step graph produced no logits")?;
        for buf in state.kv.iter_mut().flatten() {
            let new = out
                .next()
                .filter(|t| t.len() == rows * d)
                .context("bart: step graph produced no K/V row")?;
            for (r, row) in new.chunks(d).enumerate() {
                buf[(r * capacity + past) * d..][..d].copy_from_slice(row);
            }
        }
        state.past += 1;
        Ok(logits)
    }

    /// Teacher forcing: logits `[batch, len, vocab]` for `batch` decoder
    /// prefixes of equal length, in one causal pass without the cache. The
    /// graph is compiled for this call and dropped.
    pub fn decode_logits(&mut self, enc: &Encoded, ids: &[u32]) -> Result<Vec<f32>> {
        ensure!(
            !ids.is_empty() && ids.len().is_multiple_of(enc.batch),
            "bart: {} decoder ids for {} sources",
            ids.len(),
            enc.batch
        );
        let len = ids.len() / enc.batch;
        let [x, positions] = self.net.inputs(ids, enc.batch, 0, len)?;
        let mut graph = self
            .net
            .compile(|cfg, k, w| graph::decoder(cfg, k, w, enc.batch, len, enc.len))?;
        graph
            .run(&[
                ("ids", &x),
                ("positions", &positions),
                ("hidden", &enc.hidden),
                ("src_mask", &enc.keep),
            ])
            .into_iter()
            .next()
            .context("bart: decoder graph produced no output")
    }
}

#[cfg(test)]
mod tests {
    use super::bucket;

    #[test]
    fn buckets_cover_lengths() {
        for (len, want) in [
            (1, 16),
            (16, 16),
            (17, 32),
            (100, 128),
            (129, 192),
            (600, 768),
            (1024, 1024),
        ] {
            assert_eq!(bucket(len), want, "{len}");
        }
    }
}
