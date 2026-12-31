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

use crate::batch::TokenBatch;
use crate::config::T5Config;
use crate::model::T5Model;
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::path::Path;

/// When beam search stops looking (`early_stopping`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EarlyStopping {
    /// `false`: once the best running beam, scored at its current length,
    /// cannot beat the worst finished one.
    Heuristic,
    /// `true`: once `num_beams` hypotheses have finished.
    Full,
    /// `"never"`: once no running beam can still win at any allowed length.
    Never,
}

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
}

impl Default for GenerateConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            num_beams: 1,
            length_penalty: 1.0,
            early_stopping: EarlyStopping::Heuristic,
            no_repeat_ngram_size: 0,
            min_length: 0,
        }
    }
}

impl GenerateConfig {
    /// Settings of `generation_config.json` in `dir`; the defaults if there is
    /// none.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("generation_config.json");
        let mut out = Self::default();
        if path.is_file() {
            let v: Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
            out.apply(&v)
                .with_context(|| format!("t5: {}", path.display()))?;
        }
        Ok(out)
    }

    /// Apply entry `task` of the config's `task_specific_params` and return
    /// its prompt prefix.
    pub fn apply_task(&mut self, cfg: &T5Config, task: &str) -> Result<String> {
        let tasks = cfg.task_specific_params.as_ref().and_then(Value::as_object);
        let Some(t) = tasks.and_then(|t| t.get(task)) else {
            let known: Vec<&String> = tasks.into_iter().flat_map(|t| t.keys()).collect();
            bail!("t5: the config has no task `{task}` (it has {known:?})");
        };
        self.apply(t).with_context(|| format!("t5: task {task}"))?;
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
            ("min_new_tokens", Value::Null),
            ("penalty_alpha", Value::Null),
            ("bad_words_ids", Value::Null),
            ("force_words_ids", Value::Null),
            ("constraints", Value::Null),
            ("forced_bos_token_id", Value::Null),
            ("forced_eos_token_id", Value::Null),
            ("exponential_decay_length_penalty", Value::Null),
            ("suppress_tokens", Value::Null),
            ("begin_suppress_tokens", Value::Null),
            ("sequence_bias", Value::Null),
            ("guidance_scale", Value::Null),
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
        Ok(())
    }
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

/// Logits processors for the token after `seq`.
fn process(scores: &mut [f32], seq: &[u32], eos: &[u32], opts: &GenerateConfig) {
    let n = opts.no_repeat_ngram_size;
    if n > 0 && seq.len() >= n {
        let prefix = &seq[seq.len() + 1 - n..];
        for gram in seq.windows(n) {
            if gram[..n - 1] == *prefix {
                scores[gram[n - 1] as usize] = f32::NEG_INFINITY;
            }
        }
    }
    if seq.len() < opts.min_length {
        for &e in eos {
            scores[e as usize] = f32::NEG_INFINITY;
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
    fn advance(&mut self, logits: &mut [f32], eos: &[u32], opts: &GenerateConfig) -> Vec<usize> {
        let nb = self.running.len();
        let keep = nb * (1 + eos.len()).max(2);
        let vocab = logits.len() / nb;
        // (beam, token, summed log-prob)
        let mut cands: Vec<(usize, u32, f32)> = Vec::with_capacity(nb * keep);
        for (b, (seq, score)) in self.running.iter().enumerate() {
            let row = &mut logits[b * vocab..][..vocab];
            log_softmax(row);
            process(row, seq, eos, opts);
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
            let ends = last || eos.contains(&tok);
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

impl T5Model {
    /// Generate for every source of the batch. Each result starts with the
    /// decoder start token and ends with end-of-sequence unless it was cut at
    /// `max_new_tokens`; nothing is padded.
    pub fn generate(
        &mut self,
        tokens: &TokenBatch,
        opts: &GenerateConfig,
    ) -> Result<Vec<Vec<u32>>> {
        ensure!(opts.num_beams > 0, "t5: num_beams must be at least 1");
        ensure!(
            opts.max_new_tokens > 0,
            "t5: max_new_tokens must be at least 1"
        );
        let eos = self.config().eos_token_ids.clone();
        ensure!(
            self.config().vocab_size >= opts.num_beams * (1 + eos.len()).max(2),
            "t5: {} beams need a larger vocabulary",
            opts.num_beams
        );
        let enc = self.encode(tokens)?;
        if opts.num_beams == 1 {
            self.greedy(&enc, &eos, opts)
        } else {
            self.beam(&enc, &eos, opts)
        }
    }

    fn greedy(
        &mut self,
        enc: &crate::Encoded,
        eos: &[u32],
        opts: &GenerateConfig,
    ) -> Result<Vec<Vec<u32>>> {
        let (vocab, pad) = (self.config().vocab_size, self.config().pad_token_id);
        let mut seqs = vec![vec![self.config().decoder_start_token_id]; enc.batch];
        let mut done = vec![false; enc.batch];
        let mut state = self.start_decode(enc, 1, opts.max_new_tokens)?;
        for _ in 0..opts.max_new_tokens {
            let feed: Vec<u32> = seqs
                .iter()
                .zip(&done)
                .map(|(s, &d)| if d { pad } else { s[s.len() - 1] })
                .collect();
            let mut logits = self.step(&mut state, &feed)?;
            for (b, row) in logits.chunks_mut(vocab).enumerate() {
                if !done[b] {
                    process(row, &seqs[b], eos, opts);
                    let next = top_k(row, 1)[0] as u32;
                    seqs[b].push(next);
                    done[b] = eos.contains(&next);
                }
            }
            if done.iter().all(|&d| d) {
                break;
            }
        }
        Ok(seqs)
    }

    fn beam(
        &mut self,
        enc: &crate::Encoded,
        eos: &[u32],
        opts: &GenerateConfig,
    ) -> Result<Vec<Vec<u32>>> {
        let nb = opts.num_beams;
        let vocab = self.config().vocab_size;
        let start = self.config().decoder_start_token_id;
        let mut items: Vec<Beams> = (0..enc.batch).map(|_| Beams::new(start, nb)).collect();
        let mut state = self.start_decode(enc, nb, opts.max_new_tokens)?;
        while items.iter().any(|i| !i.done) {
            // Finished sources keep their rows; what they compute is ignored.
            let feed: Vec<u32> = items
                .iter()
                .flat_map(|i| i.running.iter().map(|(s, _)| s[s.len() - 1]))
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
                    item.advance(rows, eos, opts)
                };
                parents.extend(own.into_iter().map(|p| b * nb + p));
            }
            state.reorder(&parents);
        }
        items
            .into_iter()
            .map(|i| {
                let best = i.finished.into_iter().next();
                Ok(best.context("t5: beam search finished nothing")?.0)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_k_orders_and_breaks_ties_by_index() {
        let v = [0.1, f32::NEG_INFINITY, 0.5, 0.3, 0.5];
        assert_eq!(top_k(&v, 3), vec![2, 4, 3]);
        assert_eq!(top_k(&v, 9), vec![2, 4, 3, 0, 1]);
    }

    #[test]
    fn processors_ban_repeats_and_early_eos() {
        let opts = GenerateConfig {
            no_repeat_ngram_size: 2,
            min_length: 5,
            ..Default::default()
        };
        let banned = |seq: &[u32]| -> Vec<usize> {
            let mut s = vec![0.0; 10];
            process(&mut s, seq, &[1], &opts);
            (0..10).filter(|&i| s[i] != 0.0).collect()
        };
        // Bigrams (2,5) (5,7) (7,5); after 5, 7 would repeat one.
        assert_eq!(banned(&[2, 5, 7, 5]), vec![1, 7]);
        assert_eq!(banned(&[2, 5, 7, 5, 3]), Vec::<usize>::new());
    }

    #[test]
    fn settings_are_applied_or_refused() {
        let mut g = GenerateConfig::default();
        g.apply(
            &serde_json::from_str(
                r#"{"max_length": 200, "min_length": 30, "num_beams": 4, "do_sample": false,
                    "length_penalty": 2.0, "early_stopping": true, "no_repeat_ngram_size": 3}"#,
            )
            .unwrap(),
        )
        .unwrap();
        let want = GenerateConfig {
            max_new_tokens: 199,
            num_beams: 4,
            length_penalty: 2.0,
            early_stopping: EarlyStopping::Full,
            no_repeat_ngram_size: 3,
            min_length: 30,
        };
        assert_eq!(g, want);
        for bad in [
            r#"{"do_sample": true}"#,
            r#"{"repetition_penalty": 1.2}"#,
            r#"{"forced_bos_token_id": 3}"#,
        ] {
            assert!(g.apply(&serde_json::from_str(bad).unwrap()).is_err());
        }
    }
}
