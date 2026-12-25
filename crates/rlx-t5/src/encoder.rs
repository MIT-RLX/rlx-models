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

//! The encoder on its own (`T5EncoderModel`), which is also the first half of
//! [`crate::T5Model`].

use crate::batch::TokenBatch;
use crate::bias::{MASKED, encoder_bias};
use crate::config::T5Config;
use crate::graph;
use crate::weights::{Weights, encoder_bias_key};
use anyhow::{Context, Result, ensure};
use rlx_core::flow_bridge::compile_options_for_profile;
use rlx_core::flow_util::graph_from_built;
use rlx_flow::{BuiltModel, WeightSource};
use rlx_nllb::weight_source::ShapeRecorder;
use rlx_runtime::{CompiledGraph, Device, Session};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

/// Compiled encoder graphs kept (most recent first); they share weight pages.
const RESIDENT: usize = 2;

/// Names a parameter-sharing scope per loaded model.
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Source lengths are padded (masked) to a power of two from 16, so nearby
/// lengths reuse one graph.
fn bucket(len: usize) -> usize {
    len.next_power_of_two().max(16)
}

struct Slot {
    batch: usize,
    len: usize,
    graph: CompiledGraph,
}

/// T5 / mT5 / UMT5 encoder.
pub struct T5Encoder {
    pub(crate) cfg: T5Config,
    pub(crate) device: Device,
    pub(crate) weights: Weights,
    /// `[vocab, d_model]`, looked up on the host.
    embed: Vec<f32>,
    /// `[buckets, heads]` per layer that owns one.
    tables: Vec<Vec<f32>>,
    slots: Vec<Slot>,
    scope: String,
}

impl T5Encoder {
    /// Load from a model directory (`config.json` and weights). Decoder
    /// tensors, if any, are left unread.
    pub fn load(dir: &Path, device: Device) -> Result<Self> {
        let cfg = T5Config::from_file(dir)?;
        let weights = Weights::open(dir, &cfg, false)?;
        Self::from_weights(cfg, weights, device)
    }

    pub(crate) fn from_weights(
        cfg: T5Config,
        mut weights: Weights,
        device: Device,
    ) -> Result<Self> {
        rlx_core::validate_standard_device("t5", device)?;
        let (embed, _) = weights.src.read(weights.embed_key)?;
        let tables = (0..cfg.num_layers)
            .filter(|&i| cfg.owns_bias(i))
            .map(|i| Ok(weights.src.read(&encoder_bias_key(i))?.0))
            .collect::<Result<_>>()?;
        Ok(Self {
            cfg,
            device,
            weights,
            embed,
            tables,
            slots: Vec::new(),
            scope: format!("rlx-t5-{}", NEXT_ID.fetch_add(1, Ordering::Relaxed)),
        })
    }

    pub fn config(&self) -> &T5Config {
        &self.cfg
    }

    /// Checkpoint tensors that are not read, with the reason.
    pub fn unused_tensors(&self) -> &[(String, &'static str)] {
        &self.weights.unused
    }

    /// Token embeddings of `ids`, `[ids, d_model]`.
    pub(crate) fn embed(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let d = self.cfg.d_model;
        let mut out = Vec::with_capacity(ids.len() * d);
        for &id in ids {
            let at = id as usize * d;
            let row = self.embed.get(at..at + d).with_context(|| {
                format!(
                    "t5: token id {id} is outside the vocabulary ({})",
                    self.cfg.vocab_size
                )
            })?;
            out.extend_from_slice(row);
        }
        Ok(out)
    }

    /// Compile what `build` returns and stream the weights it took into it.
    pub(crate) fn compile(
        &mut self,
        share: bool,
        build: impl FnOnce(&T5Config, &mut dyn WeightSource) -> Result<BuiltModel>,
    ) -> Result<CompiledGraph> {
        let mut rec = ShapeRecorder::new(&self.weights.src);
        let built = build(&self.cfg, &mut rec)?;
        let taken = rec.into_taken();
        let options = compile_options_for_profile(built.profile(), self.device);
        let (graph, params) = graph_from_built(built)?;
        let session = Session::new(self.device);
        let mut g = if share {
            rlx_runtime::with_param_sharing_scope(&self.scope, || {
                session.compile_with(graph, &options)
            })
        } else {
            session.compile_with(graph, &options)
        };
        self.weights.src.stream_into(&mut g, &taken)?;
        for (name, data) in params {
            // Recorded checkpoint weights are empty here.
            if !data.is_empty() {
                g.set_param(&name, &data);
            }
        }
        Ok(g)
    }

    /// Hidden states `[batch, len, d_model]` after the final norm. Masked
    /// positions are computed too, as in transformers.
    pub fn encode(&mut self, tokens: &TokenBatch) -> Result<Vec<f32>> {
        let d = self.cfg.d_model;
        let (batch, len) = (tokens.batch, tokens.len);
        let padded = bucket(len);
        let embeds = self.embed(&tokens.ids)?;
        let mut x = vec![0.0; batch * padded * d];
        let mut mask = vec![MASKED; batch * padded];
        for b in 0..batch {
            x[b * padded * d..][..len * d].copy_from_slice(&embeds[b * len * d..][..len * d]);
            for i in 0..len {
                if tokens.keep[b * len + i] {
                    mask[b * padded + i] = 0.0;
                }
            }
        }
        match self
            .slots
            .iter()
            .position(|s| (s.batch, s.len) == (batch, padded))
        {
            Some(i) => self.slots[..=i].rotate_right(1),
            None => {
                self.slots.truncate(RESIDENT - 1);
                let biases = self
                    .tables
                    .iter()
                    .map(|t| encoder_bias(&self.cfg, t, padded))
                    .collect();
                let graph =
                    self.compile(true, |cfg, w| graph::encoder(cfg, w, biases, batch, padded))?;
                let slot = Slot {
                    batch,
                    len: padded,
                    graph,
                };
                self.slots.insert(0, slot);
            }
        }
        let out = self.slots[0]
            .graph
            .run(&[("x", &x), ("mask", &mask)])
            .into_iter()
            .next()
            .context("t5: encoder graph produced no output")?;
        ensure!(
            out.len() == batch * padded * d,
            "t5: encoder output has {} values",
            out.len()
        );
        let mut hidden = Vec::with_capacity(batch * len * d);
        for row in out.chunks(padded * d) {
            hidden.extend_from_slice(&row[..len * d]);
        }
        Ok(hidden)
    }
}

#[cfg(test)]
mod tests {
    use super::bucket;

    #[test]
    fn buckets_cover_lengths() {
        for (len, want) in [(1, 16), (16, 16), (17, 32), (100, 128), (513, 1024)] {
            assert_eq!(bucket(len), want);
        }
    }
}
