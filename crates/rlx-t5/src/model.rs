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

//! `T5ForConditionalGeneration`: encoder, cross-attention K/V computed once
//! per source, and a decoder that runs one cached token at a time.

use crate::batch::TokenBatch;
use crate::bias::{causal_bias, step_bias};
use crate::config::T5Config;
use crate::encoder::T5Encoder;
use crate::graph;
use crate::weights::{Weights, decoder_bias_key};
use anyhow::{Context, Result, ensure};
use rlx_runtime::{CompiledGraph, Device};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

/// Fewest source rows a step graph is built for. Masked rows are cheap there,
/// and one graph then serves every short source.
const MIN_STEP_SRC: usize = 64;

static NEXT_STATE: AtomicU64 = AtomicU64::new(1);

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
    /// `[K, V]` per decoder layer, `[batch, src, inner]`.
    cross: Vec<[Vec<f32>; 2]>,
}

/// Decoder cache for `rows` sequences.
pub struct DecodeState {
    id: u64,
    rows: usize,
    src: usize,
    capacity: usize,
    past: usize,
    inner: usize,
    /// `[K, V]` per layer, `[rows, capacity, inner]`, `past` rows filled.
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
        let (row, used) = (self.capacity * self.inner, self.past * self.inner);
        for buf in self.kv.iter_mut().flatten() {
            let old = buf.clone();
            for (i, &p) in parents.iter().enumerate() {
                buf[i * row..][..used].copy_from_slice(&old[p * row..][..used]);
            }
        }
    }
}

/// The compiled step graph and what it was compiled for.
struct Step {
    rows: usize,
    src: usize,
    capacity: usize,
    /// [`DecodeState::id`] whose source is bound.
    bound: u64,
    graph: CompiledGraph,
}

struct Cross {
    batch: usize,
    len: usize,
    graph: CompiledGraph,
}

pub struct T5Model {
    encoder: T5Encoder,
    /// `[buckets, heads]` per decoder layer that owns one.
    tables: Vec<Vec<f32>>,
    cross: Option<Cross>,
    step: Option<Step>,
}

impl T5Model {
    /// Load from a model directory (`config.json` and weights).
    pub fn load(dir: &Path, device: Device) -> Result<Self> {
        let cfg = T5Config::from_file(dir)?;
        let mut weights = Weights::open(dir, &cfg, true)?;
        let tables = (0..cfg.num_decoder_layers)
            .filter(|&i| cfg.owns_bias(i))
            .map(|i| Ok(weights.src.read(&decoder_bias_key(i))?.0))
            .collect::<Result<_>>()?;
        Ok(Self {
            encoder: T5Encoder::from_weights(cfg, weights, device)?,
            tables,
            cross: None,
            step: None,
        })
    }

    pub fn config(&self) -> &T5Config {
        &self.encoder.cfg
    }

    /// The encoder half.
    pub fn encoder(&mut self) -> &mut T5Encoder {
        &mut self.encoder
    }

    /// Checkpoint tensors that are not read, with the reason.
    pub fn unused_tensors(&self) -> &[(String, &'static str)] {
        self.encoder.unused_tensors()
    }

    /// Run the encoder and project its output to cross-attention K/V.
    pub fn encode(&mut self, tokens: &TokenBatch) -> Result<Encoded> {
        let (batch, len) = (tokens.batch, tokens.len);
        let (d, inner) = (self.config().d_model, self.config().inner_dim());
        let hidden = self.encoder.encode(tokens)?;
        let src = len.next_power_of_two().max(MIN_STEP_SRC);
        if self.cross.as_ref().map(|c| (c.batch, c.len)) != Some((batch, src)) {
            self.cross = None;
            let graph = self
                .encoder
                .compile(false, |cfg, w| graph::cross_kv(cfg, w, batch, src))?;
            self.cross = Some(Cross {
                batch,
                len: src,
                graph,
            });
        }
        let mut padded = vec![0.0; batch * src * d];
        for b in 0..batch {
            padded[b * src * d..][..len * d].copy_from_slice(&hidden[b * len * d..][..len * d]);
        }
        let graph = &mut self.cross.as_mut().expect("compiled above").graph;
        let mut out = graph.run(&[("hidden", &padded)]).into_iter();
        let mut cross = Vec::new();
        for i in 0..self.config().num_decoder_layers {
            let kv = [out.next(), out.next()].map(|t| t.filter(|t| t.len() == batch * src * inner));
            let [Some(k), Some(v)] = kv else {
                anyhow::bail!("t5: cross-attention K/V of layer {i} missing");
            };
            cross.push([k, v]);
        }
        Ok(Encoded {
            batch,
            len,
            hidden,
            keep: tokens.keep.iter().map(|&k| k as u8 as f32).collect(),
            src,
            cross,
        })
    }

    /// Fresh cache for `beams` sequences per source, holding up to `max_len`
    /// decoder tokens.
    pub fn start_decode(&self, enc: &Encoded, beams: usize, max_len: usize) -> Result<DecodeState> {
        ensure!(
            beams > 0 && max_len > 0,
            "t5: need at least one beam and one decoder token"
        );
        let repeat = |t: &[f32]| -> Vec<f32> {
            t.chunks(t.len() / enc.batch)
                .flat_map(|item| item.repeat(beams))
                .collect()
        };
        let rows = enc.batch * beams;
        let inner = self.config().inner_dim();
        let capacity = max_len.next_power_of_two().max(32);
        let mut src_mask = vec![0.0; enc.batch * enc.src];
        for b in 0..enc.batch {
            src_mask[b * enc.src..][..enc.len].copy_from_slice(&enc.keep[b * enc.len..][..enc.len]);
        }
        let empty = || vec![0.0; rows * capacity * inner];
        Ok(DecodeState {
            id: NEXT_STATE.fetch_add(1, Ordering::Relaxed),
            rows,
            src: enc.src,
            capacity,
            past: 0,
            inner,
            kv: enc.cross.iter().map(|_| [empty(), empty()]).collect(),
            cross: enc
                .cross
                .iter()
                .map(|[k, v]| [repeat(k), repeat(v)])
                .collect(),
            src_mask: repeat(&src_mask),
        })
    }

    /// Feed one token per sequence; returns the next-token logits
    /// `[rows, vocab]`.
    pub fn step(&mut self, state: &mut DecodeState, tokens: &[u32]) -> Result<Vec<f32>> {
        let (rows, src, capacity, past) = (state.rows, state.src, state.capacity, state.past);
        ensure!(
            tokens.len() == rows,
            "t5: {} tokens for {rows} sequences",
            tokens.len()
        );
        ensure!(
            past < capacity,
            "t5: the decoder cache is full ({capacity})"
        );
        let key = Some((rows, src, capacity));
        if self.step.as_ref().map(|s| (s.rows, s.src, s.capacity)) != key {
            self.step = None;
            let head = self.encoder.weights.head_key;
            let graph = self.encoder.compile(false, |cfg, w| {
                graph::step(cfg, w, head, rows, src, capacity)
            })?;
            self.step = Some(Step {
                rows,
                src,
                capacity,
                bound: 0,
                graph,
            });
        }
        let cfg = &self.encoder.cfg;
        let slot = self.step.as_mut().expect("compiled above");
        if slot.bound != state.id {
            slot.graph.set_param(graph::SRC_MASK, &state.src_mask);
            for (i, kv) in state.cross.iter().enumerate() {
                for (name, t) in graph::cross_names(i).iter().zip(kv) {
                    slot.graph.set_param(name, t);
                }
            }
            slot.bound = state.id;
        }

        let x = self.encoder.embed(tokens)?;
        let biases: Vec<(String, Vec<f32>)> = (0..cfg.num_decoder_layers)
            .filter(|&i| cfg.owns_bias(i))
            .zip(&self.tables)
            .map(|(i, t)| {
                let bias = step_bias(cfg, t, past, capacity);
                (graph::step_bias_name(i), bias.repeat(rows))
            })
            .collect();
        let names: Vec<[String; 2]> = (0..state.kv.len()).map(graph::past_names).collect();
        let mut inputs: Vec<(&str, &[f32])> = vec![("x", &x)];
        inputs.extend(biases.iter().map(|(n, b)| (n.as_str(), b.as_slice())));
        for (names, kv) in names.iter().zip(&state.kv) {
            inputs.extend(
                names
                    .iter()
                    .zip(kv)
                    .map(|(n, t)| (n.as_str(), t.as_slice())),
            );
        }
        let mut out = slot.graph.run(&inputs).into_iter();
        let logits = out
            .next()
            .filter(|l| l.len() == rows * cfg.vocab_size)
            .context("t5: step graph produced no logits")?;
        let inner = state.inner;
        for buf in state.kv.iter_mut().flatten() {
            let new = out
                .next()
                .filter(|t| t.len() == rows * inner)
                .context("t5: step graph produced no K/V row")?;
            for (r, row) in new.chunks(inner).enumerate() {
                buf[(r * capacity + past) * inner..][..inner].copy_from_slice(row);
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
            "t5: {} decoder ids for {} sources",
            ids.len(),
            enc.batch
        );
        let len = ids.len() / enc.batch;
        let x = self.encoder.embed(ids)?;
        let biases = self
            .tables
            .iter()
            .map(|t| causal_bias(&self.encoder.cfg, t, len))
            .collect();
        let head = self.encoder.weights.head_key;
        let mut graph = self.encoder.compile(false, |cfg, w| {
            graph::decoder(cfg, w, head, biases, enc.batch, len, enc.len)
        })?;
        graph
            .run(&[("x", &x), ("hidden", &enc.hidden), ("src_mask", &enc.keep)])
            .into_iter()
            .next()
            .context("t5: decoder graph produced no output")
    }
}
