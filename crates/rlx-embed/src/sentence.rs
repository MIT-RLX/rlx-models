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

//! A sentence-transformers folder run as it declares itself.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rlx_runtime::Device;
use serde_json::Value;

use crate::arch::{Arch, detect_arch};
use crate::bert::RlxBertModel;
use crate::pooling::{Pooling, l2_normalize_in_place, pool_raw};
use crate::tokenizer::BertTokenizer;

/// Texts per forward pass.
const BATCH: usize = 16;

/// Text to vectors with the pooling, normalization, length limit and default
/// prompt of a sentence-transformers checkpoint (`modules.json`,
/// `1_Pooling/config.json`, `sentence_bert_config.json`,
/// `config_sentence_transformers.json`). BERT, XLM-RoBERTa and the
/// `rlx-text-encoders` families; for NomicBERT see [`crate::RlxNomicModel`].
pub struct SentenceEncoder {
    model: RlxBertModel,
    tok: BertTokenizer,
    pooling: Pooling,
    normalize: bool,
    lowercase: bool,
    prompt: String,
    max_length: usize,
}

/// A JSON file that may be absent.
fn json(path: &Path) -> Result<Option<Value>> {
    match std::fs::read(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        r => {
            let raw = r.with_context(|| format!("reading {}", path.display()))?;
            let v = serde_json::from_slice(&raw).with_context(|| path.display().to_string())?;
            Ok(Some(v))
        }
    }
}

/// Pooling and normalization from `modules.json`. A module this crate does not
/// run (a dense projection, say) is an error.
fn modules(dir: &Path) -> Result<(Pooling, bool)> {
    let list = json(&dir.join("modules.json"))?
        .with_context(|| format!("{} has no modules.json: choose a pooling", dir.display()))?;
    let (mut pooling, mut normalize) = (None, false);
    for m in list.as_array().context("modules.json is not a list")? {
        let kind = m.get("type").and_then(Value::as_str).unwrap_or_default();
        match kind.rsplit('.').next() {
            Some("Transformer") => {}
            Some("Pooling") => {
                let path = m.get("path").and_then(Value::as_str).unwrap_or_default();
                let raw = std::fs::read(dir.join(path).join("config.json"))
                    .with_context(|| format!("reading {path}/config.json"))?;
                pooling = Some((Pooling::from_config(&raw)?, serde_json::from_slice(&raw)?));
            }
            Some("Normalize") => normalize = true,
            _ => bail!("module {kind:?} is not supported"),
        }
    }
    let (pooling, config): (Pooling, Value) = pooling.context("modules.json has no pooling")?;
    ensure!(
        config.get("include_prompt").and_then(Value::as_bool) != Some(false),
        "pooling without the prompt's tokens is not supported"
    );
    Ok((pooling, normalize))
}

impl SentenceEncoder {
    /// A sentence-transformers folder: `config.json`, `model.safetensors`,
    /// `modules.json`, tokenizer.
    pub fn from_dir(dir: &Path, device: Device) -> Result<Self> {
        let (pooling, normalize) = modules(dir)?;
        Self::with_pooling(dir, pooling, normalize, device)
    }

    /// A checkpoint without `modules.json`, or against what it says.
    pub fn with_pooling(
        dir: &Path,
        pooling: Pooling,
        normalize: bool,
        device: Device,
    ) -> Result<Self> {
        let config = dir.join("config.json");
        match detect_arch(&config)? {
            Arch::Bert | Arch::TextEncoder(_) => {}
            a => bail!("{a:?} is not run by SentenceEncoder"),
        }
        let weights = dir.join("model.safetensors");
        let weights = weights.to_str().context("non-UTF-8 weights path")?;
        let model = RlxBertModel::load_sized_on(&config, weights, 1, 8, device)?;
        let st = json(&dir.join("sentence_bert_config.json"))?.unwrap_or_default();
        let limit = st.get("max_seq_length").and_then(Value::as_u64);
        let max_length = model
            .max_seq()
            .min(limit.map_or(usize::MAX, |n| n as usize));
        let prompts = json(&dir.join("config_sentence_transformers.json"))?.unwrap_or_default();
        let prompt = match prompts.get("default_prompt_name").and_then(Value::as_str) {
            None => String::new(),
            Some(name) => prompts["prompts"][name]
                .as_str()
                .with_context(|| format!("default prompt {name:?} is not among the prompts"))?
                .to_string(),
        };
        Ok(Self {
            tok: BertTokenizer::from_dir(dir, max_length)?,
            model,
            pooling,
            normalize,
            lowercase: st.get("do_lower_case").and_then(Value::as_bool) == Some(true),
            prompt,
            max_length,
        })
    }

    /// Embedding width.
    pub fn dim(&self) -> usize {
        self.model.hidden_size()
    }

    pub fn pooling(&self) -> Pooling {
        self.pooling
    }

    /// Whether the vectors have unit length.
    pub fn normalizes(&self) -> bool {
        self.normalize
    }

    /// Tokens per text beyond which it is cut.
    pub fn max_length(&self) -> usize {
        self.max_length
    }

    /// One vector per text, in order, after the checkpoint's default prompt if it
    /// names one.
    pub fn embed(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let texts: Vec<String> = texts
            .iter()
            .map(|t| {
                let t = format!("{}{t}", self.prompt);
                if self.lowercase { t.to_lowercase() } else { t }
            })
            .collect();
        // near lengths together: a batch costs its longest text
        let mut order: Vec<usize> = (0..texts.len()).collect();
        order.sort_by_key(|&i| texts[i].len());
        let mut out = vec![Vec::new(); texts.len()];
        for batch in order.chunks(BATCH) {
            let rows: Vec<&str> = batch.iter().map(|&i| texts[i].as_str()).collect();
            for (&i, v) in batch.iter().zip(self.forward(&rows)?) {
                out[i] = v;
            }
        }
        Ok(out)
    }

    fn forward(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let t = self.tok.encode_batch(texts)?;
        let (b, n) = (texts.len(), t.seq_len);
        ensure!(n > 0, "the tokenizer returned no tokens");
        let step = (n.next_power_of_two() / 8).max(16);
        let seq = n.next_multiple_of(step).min(self.max_length).max(n);
        self.model.recompile(b, seq)?;
        let pad = |rows: &[Vec<u32>]| -> Vec<Vec<u32>> {
            let mut rows = rows.to_vec();
            rows.iter_mut().for_each(|r| r.resize(seq, 0));
            rows
        };
        let flat =
            |rows: &[Vec<u32>]| -> Vec<f32> { rows.iter().flatten().map(|&v| v as f32).collect() };
        let mask = pad(&t.attention_mask);
        let off = self.model.position_offset();
        let pos: Vec<f32> = (0..b * seq).map(|i| (i % seq + off) as f32).collect();
        let hidden = self.model.forward(
            &flat(&pad(&t.input_ids)),
            &flat(&mask),
            &flat(&pad(&t.token_type_ids)),
            &pos,
        );
        let masks: Vec<&[u32]> = mask.iter().map(Vec::as_slice).collect();
        let mut out = pool_raw(&hidden, &masks, b, seq, self.dim(), self.pooling);
        if self.normalize {
            out.iter_mut().for_each(|v| l2_normalize_in_place(v));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(modules: &str, pooling: &str) -> tempfile::TempDir {
        let d = tempfile::tempdir().unwrap();
        std::fs::create_dir(d.path().join("1_Pooling")).unwrap();
        std::fs::write(d.path().join("modules.json"), modules).unwrap();
        std::fs::write(d.path().join("1_Pooling/config.json"), pooling).unwrap();
        d
    }

    #[test]
    fn declared_modules_decide() {
        let t = r#"{"path":"","type":"sentence_transformers.models.Transformer"}"#;
        let p = r#"{"path":"1_Pooling","type":"sentence_transformers.models.Pooling"}"#;
        let n = r#"{"path":"2_Normalize","type":"sentence_transformers.models.Normalize"}"#;
        let mean = r#"{"pooling_mode_cls_token":false,"pooling_mode_mean_tokens":true}"#;
        let get = |m: String, p| modules(dir(&m, p).path());
        assert_eq!(
            get(format!("[{t},{p},{n}]"), mean).unwrap(),
            (Pooling::Mean, true)
        );
        let cls = r#"{"pooling_mode":"cls"}"#;
        assert_eq!(
            get(format!("[{t},{p}]"), cls).unwrap(),
            (Pooling::Cls, false)
        );
        let max = r#"{"pooling_mode_cls_token":true,"pooling_mode_max_tokens":true}"#;
        assert!(get(format!("[{t},{p}]"), max).is_err(), "two modes");
        let dense = r#"{"path":"2_Dense","type":"sentence_transformers.models.Dense"}"#;
        assert!(get(format!("[{t},{p},{dense}]"), mean).is_err());
        let bare = r#"{"pooling_mode_mean_tokens":true,"include_prompt":false}"#;
        assert!(get(format!("[{t},{p}]"), bare).is_err());
    }
}
