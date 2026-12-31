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

//! Greedy and beam search, following transformers' `GenerationMixin` step for
//! step so the same settings give the same tokens.

use crate::config::{BartConfig, ids};
use crate::model::{BartModel, Encoded};
use anyhow::{Context, Result, bail, ensure};
use rlx_t5::{EarlyStopping, TokenBatch};
use serde_json::Value;
use std::path::Path;

#[derive(Debug, Clone, PartialEq)]
pub struct GenerateConfig {
    /// Generated tokens, end-of-sequence included.
    pub max_new_tokens: usize,
    /// 1 is greedy search.
    pub num_beams: usize,
    /// Finished beams score `sum(log p) / generated_len^length_penalty`.
    pub length_penalty: f64,
    pub early_stopping: EarlyStopping,
    /// No n-gram of this size may repeat in the output; 0 is off.
    pub no_repeat_ngram_size: usize,
    /// No end-of-sequence before this many decoder tokens, the start token
    /// included (transformers' `min_length`).
    pub min_length: usize,
    /// The first generated token: `<s>` for summarisation checkpoints, the
    /// target language for mBART-50.
    pub forced_bos_token_id: Option<u32>,
    /// What the last token `max_new_tokens` allows may be; empty for any.
    /// Several score the same and the lowest id wins, where transformers'
    /// beam search leaves the choice to `torch.topk`.
    pub forced_eos_token_ids: Vec<u32>,
    /// First decoder input; `None` is the config's. The target language for
    /// the first mBART.
    pub decoder_start_token_id: Option<u32>,
    /// `None` is the config's.
    pub eos_token_ids: Option<Vec<u32>>,
}

impl Default for GenerateConfig {
    /// transformers' defaults.
    fn default() -> Self {
        Self {
            max_new_tokens: 20,
            num_beams: 1,
            length_penalty: 1.0,
            early_stopping: EarlyStopping::Heuristic,
            no_repeat_ngram_size: 0,
            min_length: 0,
            forced_bos_token_id: None,
            forced_eos_token_ids: Vec::new(),
            decoder_start_token_id: None,
            eos_token_ids: None,
        }
    }
}

impl GenerateConfig {
    /// The settings `generate` uses for the checkpoint in `dir`: those of
    /// `generation_config.json`, or without one those in `config.json`.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let mut path = dir.join("generation_config.json");
        let from_model = !path.is_file();
        if from_model {
            path = dir.join("config.json");
        }
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("bart: reading {}", path.display()))?;
        let mut out = Self::default();
        let mut read = || -> Result<()> {
            let v: Value = serde_json::from_str(&text)?;
            out.apply(&v)?;
            // The name `forced_bos_token_id` had before transformers 4.
            if from_model && v["force_bos_token_to_be_generated"] == true {
                out.forced_bos_token_id = ids(&v, "bos_token_id")?.first().copied();
            }
            Ok(())
        };
        read().with_context(|| format!("bart: {}", path.display()))?;
        Ok(out)
    }

    /// Apply entry `task` of the config's `task_specific_params` and return
    /// its prompt prefix.
    pub fn apply_task(&mut self, cfg: &BartConfig, task: &str) -> Result<String> {
        let tasks = cfg.task_specific_params.as_ref().and_then(Value::as_object);
        let Some(t) = tasks.and_then(|t| t.get(task)) else {
            let known: Vec<&String> = tasks.into_iter().flat_map(|t| t.keys()).collect();
            bail!("bart: the config has no task `{task}` (it has {known:?})");
        };
        self.apply(t)
            .with_context(|| format!("bart: task {task}"))?;
        Ok(t["prefix"].as_str().unwrap_or_default().to_string())
    }

    /// Take the settings present in `v`; one that would change the output and
    /// is not implemented is an error.
    fn apply(&mut self, v: &Value) -> Result<()> {
        for (key, neutral) in [
            ("do_sample", Value::from(false)),
            ("repetition_penalty", Value::from(1.0)),
            ("encoder_repetition_penalty", Value::from(1.0)),
            ("encoder_no_repeat_ngram_size", Value::from(0)),
            ("diversity_penalty", Value::from(0.0)),
            ("num_beam_groups", Value::from(1)),
            ("num_return_sequences", Value::from(1)),
            ("remove_invalid_values", Value::from(false)),
            ("renormalize_logits", Value::from(false)),
            ("min_new_tokens", Value::Null),
            ("penalty_alpha", Value::Null),
            ("bad_words_ids", Value::Null),
            ("force_words_ids", Value::Null),
            ("constraints", Value::Null),
            ("exponential_decay_length_penalty", Value::Null),
            ("suppress_tokens", Value::Null),
            ("begin_suppress_tokens", Value::Null),
            ("sequence_bias", Value::Null),
            ("guidance_scale", Value::Null),
            ("watermarking_config", Value::Null),
        ] {
            let set = &v[key];
            let same = set.is_null() || *set == neutral || {
                set.as_f64().is_some() && set.as_f64() == neutral.as_f64()
            };
            ensure!(same, "generation setting {key} = {set} is not supported");
        }
        let int = |key: &str| -> Result<Option<usize>> {
            match &v[key] {
                Value::Null => Ok(None),
                n => Ok(Some(
                    n.as_u64().with_context(|| format!("{key} = {n}"))? as usize
                )),
            }
        };
        let id = |key: &str| -> Result<Option<u32>> {
            let list = ids(v, key)?;
            ensure!(list.len() < 2, "{key} is a list");
            Ok(list.first().copied())
        };
        if let Some(n) = int("max_length")? {
            // Counts the decoder start token.
            self.max_new_tokens = n.saturating_sub(1);
        }
        if let Some(n) = int("max_new_tokens")? {
            self.max_new_tokens = n;
        }
        if let Some(n) = int("num_beams")? {
            self.num_beams = n;
        }
        if let Some(n) = int("no_repeat_ngram_size")? {
            self.no_repeat_ngram_size = n;
        }
        if let Some(n) = int("min_length")? {
            self.min_length = n;
        }
        if !v["length_penalty"].is_null() {
            self.length_penalty = v["length_penalty"].as_f64().context("length_penalty")?;
        }
        self.early_stopping = match &v["early_stopping"] {
            Value::Null => self.early_stopping,
            Value::Bool(true) => EarlyStopping::Full,
            Value::Bool(false) => EarlyStopping::Heuristic,
            Value::String(s) if s == "never" => EarlyStopping::Never,
            other => bail!("early_stopping = {other}"),
        };
        if let Some(t) = id("forced_bos_token_id")? {
            self.forced_bos_token_id = Some(t);
        }
        if let Some(t) = id("decoder_start_token_id")? {
            self.decoder_start_token_id = Some(t);
        }
        let list = ids(v, "forced_eos_token_id")?;
        if !list.is_empty() {
            self.forced_eos_token_ids = list;
        }
        let list = ids(v, "eos_token_id")?;
        if !list.is_empty() {
            self.eos_token_ids = Some(list);
        }
        Ok(())
    }
}

/// [`GenerateConfig`] with the config's special tokens filled in.
struct Search<'a> {
    opts: &'a GenerateConfig,
    start: u32,
    pad: u32,
    eos: Vec<u32>,
}

fn log_softmax(row: &mut [f32]) {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = row.iter().map(|&l| ((l - max) as f64).exp()).sum();
    let lse = max as f64 + sum.ln();
    for l in row {
        *l = (*l as f64 - lse) as f32;
    }
}

/// Indices of the `k` largest values, best first.
fn top_k(v: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    let order = |a: &usize, b: &usize| v[*b].total_cmp(&v[*a]).then(a.cmp(b));
    if k < idx.len() {
        idx.select_nth_unstable_by(k, order);
        idx.truncate(k);
    }
    idx.sort_unstable_by(order);
    idx
}

/// Every score to -inf but those of `tokens`, which become 0.
fn force(scores: &mut [f32], tokens: &[u32]) {
    scores.fill(f32::NEG_INFINITY);
    for &t in tokens {
        scores[t as usize] = 0.0;
    }
}

impl Search<'_> {
    /// Logits processors for the token after `seq`, in transformers' order.
    fn process(&self, scores: &mut [f32], seq: &[u32]) {
        let n = self.opts.no_repeat_ngram_size;
        if n > 0 && seq.len() >= n {
            let prefix = &seq[seq.len() + 1 - n..];
            for gram in seq.windows(n) {
                if gram[..n - 1] == *prefix {
                    scores[gram[n - 1] as usize] = f32::NEG_INFINITY;
                }
            }
        }
        if seq.len() < self.opts.min_length {
            for &e in &self.eos {
                scores[e as usize] = f32::NEG_INFINITY;
            }
        }
        if seq.len() == 1
            && let Some(bos) = self.opts.forced_bos_token_id
        {
            force(scores, &[bos]);
        }
        if seq.len() == self.opts.max_new_tokens && !self.opts.forced_eos_token_ids.is_empty() {
            force(scores, &self.opts.forced_eos_token_ids);
        }
    }
}

type Hypothesis = (Vec<u32>, f32);

/// Beam search over one source; sources of a batch are independent.
struct Beams {
    /// Exactly `num_beams`. Only the first counts at the start.
    running: Vec<Hypothesis>,
    /// At most `num_beams`, best first.
    finished: Vec<Hypothesis>,
    done: bool,
}

impl Beams {
    fn new(start: u32, beams: usize) -> Self {
        Self {
            running: (0..beams)
                .map(|i| (vec![start], if i == 0 { 0.0 } else { -1e9 }))
                .collect(),
            finished: Vec::new(),
            done: false,
        }
    }

    /// Extend by one token from `logits` `[beams, vocab]`; returns the parent
    /// of each running beam.
    fn advance(&mut self, logits: &mut [f32], s: &Search<'_>) -> Vec<usize> {
        let opts = s.opts;
        let nb = self.running.len();
        let keep = nb * (1 + s.eos.len()).max(2);
        let vocab = logits.len() / nb;
        // (beam, token, summed log-prob)
        let mut cands: Vec<(usize, u32, f32)> = Vec::with_capacity(nb * keep);
        for (b, (seq, score)) in self.running.iter().enumerate() {
            let row = &mut logits[b * vocab..][..vocab];
            log_softmax(row);
            s.process(row, seq);
            cands.extend(
                top_k(row, keep)
                    .into_iter()
                    .map(|t| (b, t as u32, score + row[t])),
            );
        }
        cands.sort_by(|a, b| b.2.total_cmp(&a.2));
        cands.truncate(keep);

        // Tokens generated once this step is done.
        let len = self.running[0].0.len();
        let last = len >= opts.max_new_tokens;
        let norm = |score: f32, len: usize| score / (len as f64).powf(opts.length_penalty) as f32;
        // Fullness is judged before this step's hypotheses join.
        let full = opts.early_stopping == EarlyStopping::Full && self.finished.len() >= nb;
        let mut next = Vec::with_capacity(nb);
        let mut parents = Vec::with_capacity(nb);
        for (rank, &(b, tok, score)) in cands.iter().enumerate() {
            let ends = last || s.eos.contains(&tok);
            // Only the top `num_beams` candidates may finish.
            if (ends && (rank >= nb || full)) || (!ends && next.len() == nb) {
                continue;
            }
            let mut seq = self.running[b].0.clone();
            seq.push(tok);
            if ends {
                self.finished.push((seq, norm(score, len)));
            } else {
                next.push((seq, score));
                parents.push(b);
            }
        }
        self.finished.sort_by(|a, b| b.1.total_cmp(&a.1));
        self.finished.truncate(nb);
        if last {
            self.done = true;
            return (0..nb).collect();
        }
        self.running = next;
        if self.finished.len() >= nb {
            let best_len = match opts.early_stopping {
                EarlyStopping::Never if opts.length_penalty > 0.0 => opts.max_new_tokens,
                _ => len,
            };
            self.done = opts.early_stopping == EarlyStopping::Full
                || norm(self.running[0].1, best_len) <= self.finished[nb - 1].1;
        }
        parents
    }
}

impl BartModel {
    /// Generate for every source of the batch. Each result starts with the
    /// decoder start token and ends with end-of-sequence unless it was cut at
    /// `max_new_tokens`; nothing is padded.
    pub fn generate(
        &mut self,
        tokens: &TokenBatch,
        opts: &GenerateConfig,
    ) -> Result<Vec<Vec<u32>>> {
        let cfg = self.config();
        ensure!(opts.num_beams > 0, "bart: num_beams must be at least 1");
        ensure!(
            (1..=cfg.max_position_embeddings).contains(&opts.max_new_tokens),
            "bart: max_new_tokens {} is not in 1..={} (max_position_embeddings)",
            opts.max_new_tokens,
            cfg.max_position_embeddings
        );
        let search = Search {
            opts,
            start: opts
                .decoder_start_token_id
                .unwrap_or(cfg.decoder_start_token_id),
            pad: cfg.pad_token_id,
            eos: opts
                .eos_token_ids
                .clone()
                .unwrap_or_else(|| cfg.eos_token_ids.clone()),
        };
        for &t in search
            .eos
            .iter()
            .chain(&opts.forced_eos_token_ids)
            .chain(&opts.forced_bos_token_id)
        {
            ensure!(
                (t as usize) < cfg.vocab_size,
                "bart: special token {t} is outside the vocabulary"
            );
        }
        ensure!(
            cfg.vocab_size >= opts.num_beams * (1 + search.eos.len()).max(2),
            "bart: {} beams need a larger vocabulary",
            opts.num_beams
        );
        let enc = self.encode(tokens)?;
        if opts.num_beams == 1 {
            self.greedy(&enc, &search)
        } else {
            self.beam(&enc, &search)
        }
    }

    fn greedy(&mut self, enc: &Encoded, s: &Search<'_>) -> Result<Vec<Vec<u32>>> {
        let vocab = self.config().vocab_size;
        let mut seqs = vec![vec![s.start]; enc.batch];
        let mut done = vec![false; enc.batch];
        let mut state = self.start_decode(enc, 1)?;
        for _ in 0..s.opts.max_new_tokens {
            let feed: Vec<u32> = seqs
                .iter()
                .zip(&done)
                .map(|(seq, &d)| if d { s.pad } else { seq[seq.len() - 1] })
                .collect();
            let mut logits = self.step(&mut state, &feed)?;
            for (b, row) in logits.chunks_mut(vocab).enumerate() {
                if !done[b] {
                    s.process(row, &seqs[b]);
                    let next = top_k(row, 1)[0] as u32;
                    seqs[b].push(next);
                    done[b] = s.eos.contains(&next);
                }
            }
            if done.iter().all(|&d| d) {
                break;
            }
        }
        Ok(seqs)
    }

    fn beam(&mut self, enc: &Encoded, s: &Search<'_>) -> Result<Vec<Vec<u32>>> {
        let nb = s.opts.num_beams;
        let vocab = self.config().vocab_size;
        let mut items: Vec<Beams> = (0..enc.batch).map(|_| Beams::new(s.start, nb)).collect();
        let mut state = self.start_decode(enc, nb)?;
        while items.iter().any(|i| !i.done) {
            // Finished sources keep their rows; what they compute is ignored.
            let feed: Vec<u32> = items
                .iter()
                .flat_map(|i| i.running.iter().map(|(seq, _)| seq[seq.len() - 1]))
                .collect();
            let mut logits = self.step(&mut state, &feed)?;
            let mut parents = Vec::with_capacity(items.len() * nb);
            for (b, (item, rows)) in items
                .iter_mut()
                .zip(logits.chunks_mut(nb * vocab))
                .enumerate()
            {
                let own: Vec<usize> = if item.done {
                    (0..nb).collect()
                } else {
                    item.advance(rows, s)
                };
                parents.extend(own.into_iter().map(|p| b * nb + p));
            }
            state.reorder(&parents);
        }
        items
            .into_iter()
            .map(|i| {
                let best = i.finished.into_iter().next();
                Ok(best.context("bart: beam search finished nothing")?.0)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn search(opts: &GenerateConfig) -> Search<'_> {
        Search {
            opts,
            start: 2,
            pad: 1,
            eos: vec![2],
        }
    }

    #[test]
    fn top_k_orders_and_breaks_ties_by_index() {
        let v = [0.1, f32::NEG_INFINITY, 0.5, 0.3, 0.5];
        assert_eq!(top_k(&v, 3), vec![2, 4, 3]);
        assert_eq!(top_k(&v, 9), vec![2, 4, 3, 0, 1]);
    }

    #[test]
    fn processors_ban_and_force() {
        let opts = GenerateConfig {
            max_new_tokens: 6,
            no_repeat_ngram_size: 2,
            min_length: 5,
            forced_bos_token_id: Some(0),
            forced_eos_token_ids: vec![2],
            ..Default::default()
        };
        let allowed = |seq: &[u32]| -> Vec<usize> {
            let mut s = vec![-1.0; 8];
            search(&opts).process(&mut s, seq);
            (0..8).filter(|&i| s[i].is_finite()).collect()
        };
        assert_eq!(allowed(&[2]), vec![0]);
        // Bigrams (2,0) (0,5) (5,0); after 0, 5 would repeat one.
        assert_eq!(allowed(&[2, 0, 5, 0]), vec![0, 1, 3, 4, 6, 7]);
        assert_eq!(allowed(&[2, 0, 5, 0, 3]).len(), 8);
        assert_eq!(allowed(&[2, 0, 5, 0, 3, 4]), vec![2]);
    }

    #[test]
    fn settings_are_applied_or_refused() {
        let mut g = GenerateConfig::default();
        g.apply(
            &serde_json::from_str(
                r#"{"max_length": 142, "min_length": 56, "num_beams": 4, "do_sample": false,
                    "length_penalty": 2.0, "early_stopping": true, "no_repeat_ngram_size": 3,
                    "forced_bos_token_id": 0, "forced_eos_token_id": 2,
                    "decoder_start_token_id": 2, "eos_token_id": 2}"#,
            )
            .unwrap(),
        )
        .unwrap();
        let want = GenerateConfig {
            max_new_tokens: 141,
            num_beams: 4,
            length_penalty: 2.0,
            early_stopping: EarlyStopping::Full,
            no_repeat_ngram_size: 3,
            min_length: 56,
            forced_bos_token_id: Some(0),
            forced_eos_token_ids: vec![2],
            decoder_start_token_id: Some(2),
            eos_token_ids: Some(vec![2]),
        };
        assert_eq!(g, want);
        for bad in [
            r#"{"do_sample": true}"#,
            r#"{"repetition_penalty": 1.2}"#,
            r#"{"forced_bos_token_id": [3, 4]}"#,
            r#"{"early_stopping": 1}"#,
        ] {
            assert!(g.apply(&serde_json::from_str(bad).unwrap()).is_err());
        }
    }
}
