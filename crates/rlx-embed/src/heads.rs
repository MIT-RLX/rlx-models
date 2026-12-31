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

//! Classification and fill-mask from text, for the `rlx-text-encoders` families.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rlx_runtime::Device;
use rlx_text_encoders::{Task, TextEncoder, Tokens};

use crate::tokenizer::BertTokenizer;

/// The checkpoint with the head it was saved for, and its tokenizer.
fn open(dir: &Path, device: Device) -> Result<(TextEncoder, BertTokenizer)> {
    let model = TextEncoder::builder().weights(dir).device(device).build()?;
    let tok = BertTokenizer::from_dir(dir, model.config().max_seq())?;
    Ok((model, tok))
}

/// Labels a text, or a pair of texts, with a `*ForSequenceClassification`
/// checkpoint such as distilbert-base-uncased-finetuned-sst-2-english.
pub struct TextClassifier {
    model: TextEncoder,
    tok: BertTokenizer,
    labels: Vec<String>,
    /// Labels are independent (sigmoid), not exclusive (softmax).
    independent: bool,
}

impl TextClassifier {
    pub fn from_dir(dir: &Path, device: Device) -> Result<Self> {
        let (model, tok) = open(dir, device)?;
        let Task::SequenceClassification { labels } = model.task() else {
            bail!("{} is not a sequence classifier", dir.display());
        };
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
        let kind = config.get("problem_type").and_then(|v| v.as_str());
        ensure!(
            kind != Some("regression"),
            "a regression head has no label probabilities; use TextEncoder"
        );
        let mut names = model.config().labels.clone();
        if names.is_empty() {
            names = (0..labels).map(|i| format!("LABEL_{i}")).collect();
        }
        Ok(Self {
            independent: labels == 1 || kind == Some("multi_label_classification"),
            labels: names,
            model,
            tok,
        })
    }

    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    /// Probability of each label, in the order of [`Self::labels`].
    pub fn classify(&mut self, text: &str) -> Result<Vec<f32>> {
        let t = self.tok.encode_batch(&[text])?;
        self.run(&t.input_ids[0], &t.attention_mask[0], &t.token_type_ids[0])
    }

    /// [`Self::classify`] of two texts, for entailment and the like.
    pub fn classify_pair(&mut self, a: &str, b: &str) -> Result<Vec<f32>> {
        let (ids, mask, types) = self.tok.encode_pair(a, b)?;
        self.run(&ids, &mask, &types)
    }

    fn run(&mut self, ids: &[u32], mask: &[u32], types: &[u32]) -> Result<Vec<f32>> {
        let types = (self.model.config().type_vocab_size > 1).then_some(types);
        let seq = ids.len();
        let logits = self.model.run(Tokens {
            ids,
            mask,
            types,
            seq,
        })?;
        Ok(match self.independent {
            true => logits.iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect(),
            false => softmax(&logits),
        })
    }
}

fn softmax(x: &[f32]) -> Vec<f32> {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = x.iter().map(|v| (v - max).exp()).collect();
    let sum: f32 = e.iter().sum();
    e.iter().map(|v| v / sum).collect()
}

/// Fills the mask token of a text with a `*ForMaskedLM` checkpoint.
pub struct MaskFiller {
    model: TextEncoder,
    tok: BertTokenizer,
    mask: (&'static str, u32),
}

impl MaskFiller {
    pub fn from_dir(dir: &Path, device: Device) -> Result<Self> {
        let (model, tok) = open(dir, device)?;
        ensure!(
            model.task() == Task::MaskedLm,
            "{} has no masked-LM head",
            dir.display()
        );
        // MPNet's vocabulary extends BERT's, so it may hold both
        let mask = ["<mask>", "[MASK]"]
            .into_iter()
            .find_map(|t| Some((t, tok.token_id(t)?)))
            .context("the vocabulary has no mask token")?;
        Ok(Self { model, tok, mask })
    }

    /// `<mask>` or `[MASK]`, as the text must have it.
    pub fn mask_token(&self) -> &str {
        self.mask.0
    }

    /// For each mask in `text`, the `top` likeliest tokens and their probabilities.
    pub fn fill(&mut self, text: &str, top: usize) -> Result<Vec<Vec<(String, f32)>>> {
        let t = self.tok.encode_batch(&[text])?;
        let (ids, mask) = (&t.input_ids[0], &t.attention_mask[0]);
        ensure!(
            ids.contains(&self.mask.1),
            "the text has no {}",
            self.mask.0
        );
        let seq = ids.len();
        let logits = self.model.run(Tokens {
            ids,
            mask,
            types: None,
            seq,
        })?;
        let vocab = self.model.config().vocab_size;
        let at = ids.iter().enumerate().filter(|(_, id)| **id == self.mask.1);
        at.map(|(i, _)| {
            let p = softmax(&logits[i * vocab..][..vocab]);
            let mut order: Vec<u32> = (0..vocab as u32).collect();
            order.sort_by(|&a, &b| p[b as usize].total_cmp(&p[a as usize]));
            order[..top.min(vocab)]
                .iter()
                .map(|&t| Ok((self.tok.decode(&[t])?.trim().to_string(), p[t as usize])))
                .collect()
        })
        .collect()
    }
}
