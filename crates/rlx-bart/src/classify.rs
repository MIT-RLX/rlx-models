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

//! `BartForSequenceClassification`, and zero-shot classification over an NLI
//! checkpoint as transformers' `zero-shot-classification` pipeline does it.

use crate::config::{BartConfig, Task};
use crate::graph;
use crate::model::{Net, bucket, keep_f32, pad_rows};
use crate::tokenizer::BartTokenizer;
use anyhow::{Context, Result, ensure};
use rlx_runtime::{CompiledGraph, Device};
use rlx_t5::TokenBatch;
use std::path::Path;

/// The pipeline's default `hypothesis_template`.
pub const DEFAULT_TEMPLATE: &str = "This example is {}.";

/// Hypotheses judged in one pass.
const MAX_BATCH: usize = 8;

/// BART with a classification head on the decoder state at the last
/// end-of-sequence token.
pub struct BartClassifier {
    net: Net,
    /// The last graph compiled and its `(batch, len)`.
    graph: Option<(usize, usize, CompiledGraph)>,
}

pub(crate) fn softmax(v: &[f32]) -> Vec<f32> {
    let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = v.iter().map(|x| (x - max).exp()).collect();
    let sum: f32 = e.iter().sum();
    e.iter().map(|x| x / sum).collect()
}

impl BartClassifier {
    /// Load from a model directory (`config.json` and weights).
    pub fn load(dir: &Path, device: Device) -> Result<Self> {
        Ok(Self {
            net: Net::load(dir, device, Task::Classification)?,
            graph: None,
        })
    }

    pub fn config(&self) -> &BartConfig {
        &self.net.cfg
    }

    /// Checkpoint tensors that are not read, with the reason.
    pub fn unused_tensors(&self) -> &[(String, &'static str)] {
        &self.net.weights.unused
    }

    /// Class logits `[batch, labels]`. Every row needs the same number of
    /// end-of-sequence tokens, as in transformers.
    pub fn logits(&mut self, tokens: &TokenBatch) -> Result<Vec<f32>> {
        let cfg = &self.net.cfg;
        let (batch, len) = (tokens.batch, tokens.len);
        let &[eos] = cfg.eos_token_ids.as_slice() else {
            anyhow::bail!("bart: a classifier needs exactly one eos_token_id");
        };
        let padded = bucket(len);
        let mut pick = vec![0.0; batch * padded];
        let mut shifted = Vec::with_capacity(tokens.ids.len());
        let mut count = None;
        for (b, row) in tokens.ids.chunks(len).enumerate() {
            let n = row.iter().filter(|&&t| t == eos).count();
            ensure!(
                n > 0 && *count.get_or_insert(n) == n,
                "bart: every row needs the same non-zero number of </s> tokens (row {b} has {n})"
            );
            let last = row.iter().rposition(|&t| t == eos).expect("counted above");
            pick[b * padded + last] = 1.0;
            shifted.push(cfg.decoder_start_token_id);
            shifted.extend_from_slice(&row[..len - 1]);
        }
        let labels = cfg.labels.len();
        let [ids, positions] = self.net.inputs(&tokens.ids, batch, 0, padded)?;
        // Pads are visible to the decoder, which only matters on the left.
        let [shifted, shifted_positions] = self.net.inputs(&shifted, batch, 0, padded)?;
        let mask = pad_rows(&keep_f32(tokens), batch, 1, padded);
        if self.graph.as_ref().map(|g| (g.0, g.1)) != Some((batch, padded)) {
            let graph = self
                .net
                .compile(|cfg, k, w| graph::classifier(cfg, k, w, batch, padded))?;
            self.graph = Some((batch, padded, graph));
        }
        let graph = &mut self.graph.as_mut().expect("compiled above").2;
        graph
            .run(&[
                ("ids", &ids),
                ("positions", &positions),
                ("shifted", &shifted),
                ("shifted_positions", &shifted_positions),
                ("mask", &mask),
                ("pick", &pick),
            ])
            .into_iter()
            .next()
            .filter(|o| o.len() == batch * labels)
            .context("bart: classifier graph produced no logits")
    }

    /// Whether `text` fits each of `labels`, best first, with its score.
    ///
    /// Each label is put into `template` and judged as a hypothesis about
    /// `text`. With `multi_label` false the entailment logits are normalised
    /// over the labels; with it true (or for a single label) each label is
    /// entailment against contradiction on its own. An over-long text is cut
    /// at its end, never the hypothesis.
    pub fn zero_shot(
        &mut self,
        tokenizer: &BartTokenizer,
        text: &str,
        labels: &[String],
        template: &str,
        multi_label: bool,
    ) -> Result<Vec<(String, f32)>> {
        ensure!(!labels.is_empty(), "bart: no candidate labels");
        ensure!(
            template.matches("{}").count() == 1,
            "bart: the hypothesis template {template:?} needs one {{}}"
        );
        let cfg = &self.net.cfg;
        let entail = cfg
            .labels
            .iter()
            .position(|l| l.to_lowercase().starts_with("entail"))
            .with_context(|| format!("bart: no entailment class among {:?}", cfg.labels))?;
        let classes = cfg.labels.len();
        let contradict = if entail == 0 { classes - 1 } else { 0 };
        let max_len = cfg.max_position_embeddings.min(tokenizer.max_len());
        let pad = cfg.pad_token_id;
        let rows = labels
            .iter()
            .map(|l| tokenizer.encode_pair(text, &template.replace("{}", l), max_len))
            .collect::<Result<Vec<_>>>()?;
        let mut logits = Vec::with_capacity(rows.len() * classes);
        for part in rows.chunks(MAX_BATCH) {
            logits.extend(self.logits(&TokenBatch::pad(part, pad)?)?);
        }
        let rows = logits.chunks(classes);
        let scores: Vec<f32> = if multi_label || labels.len() == 1 {
            rows.map(|r| softmax(&[r[contradict], r[entail]])[1])
                .collect()
        } else {
            softmax(&rows.map(|r| r[entail]).collect::<Vec<_>>())
        };
        let mut out: Vec<(String, f32)> = labels.iter().cloned().zip(scores).collect();
        // The pipeline reverses an ascending sort, so ties come last first.
        out.reverse();
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::softmax;

    #[test]
    fn softmax_survives_large_logits() {
        assert_eq!(softmax(&[1000.0, 1000.0]), [0.5, 0.5]);
        let s = softmax(&[0.0, 3f32.ln()]);
        assert!((s[1] - 0.75).abs() < 1e-6, "{s:?}");
    }
}
