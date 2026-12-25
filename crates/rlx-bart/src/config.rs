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

//! `config.json` of `bart` and `mbart` checkpoints.

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::path::Path;

/// Which `model_type` the checkpoint declares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// Layer norm after each residual sum, none at the end of a stack.
    Bart,
    /// Layer norm before each sub-layer and one more after each stack.
    MBart,
}

/// Feed-forward activation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    Relu,
    /// Exact (erf) GELU.
    Gelu,
    /// tanh-approximated GELU.
    GeluNew,
    Silu,
}

/// What the checkpoint was saved as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Task {
    /// `*ForConditionalGeneration`, or a bare `*Model` (its head is tied).
    Generation,
    /// `BartForSequenceClassification`.
    Classification,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BartConfig {
    pub family: Family,
    pub task: Task,
    pub vocab_size: usize,
    pub d_model: usize,
    pub encoder_layers: usize,
    pub decoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub decoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    pub decoder_ffn_dim: usize,
    /// Longest source and longest decoder input.
    pub max_position_embeddings: usize,
    pub act: Act,
    /// Multiply token embeddings by `sqrt(d_model)`.
    pub scale_embedding: bool,
    pub tie_word_embeddings: bool,
    pub bos_token_id: u32,
    pub pad_token_id: u32,
    pub eos_token_ids: Vec<u32>,
    /// Falls back to the start token, as in transformers.
    pub decoder_start_token_id: u32,
    /// Class names by index (`id2label`).
    pub labels: Vec<String>,
    /// `task_specific_params`: prompt prefix and generation settings by task.
    pub task_specific_params: Option<Value>,
}

/// One id or a list of them; empty when absent.
pub(crate) fn ids(v: &Value, key: &str) -> Result<Vec<u32>> {
    let id = |n: &Value| -> Result<u32> {
        let n = n.as_u64().and_then(|n| u32::try_from(n).ok());
        n.with_context(|| format!("{key} = {}", v[key]))
    };
    match &v[key] {
        Value::Null => Ok(Vec::new()),
        Value::Array(a) => a.iter().map(id).collect(),
        one => Ok(vec![id(one)?]),
    }
}

/// Settings of the original fairseq models that transformers has no code
/// for; anything but the value its graph implements is refused.
fn check_legacy(v: &Value, family: Family) -> Result<()> {
    let pre = family == Family::MBart;
    for (key, want) in [
        ("normalize_before", pre),
        ("add_final_layer_norm", pre),
        ("normalize_embedding", true),
        ("static_position_embeddings", false),
        ("do_blenderbot_90_layernorm", false),
    ] {
        let set = &v[key];
        ensure!(
            set.is_null() || *set == want,
            "bart: {key} = {set} is not supported for {family:?}"
        );
    }
    Ok(())
}

impl BartConfig {
    /// Read `config.json` (or the one inside directory `path`).
    pub fn from_file(path: &Path) -> Result<Self> {
        let path = if path.is_dir() {
            path.join("config.json")
        } else {
            path.to_path_buf()
        };
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("bart: reading {}", path.display()))?;
        Self::from_json(&text).with_context(|| format!("bart: parsing {}", path.display()))
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(text)?;
        let family = match v["model_type"].as_str() {
            Some("bart") => Family::Bart,
            Some("mbart") => Family::MBart,
            other => bail!("bart: model_type {other:?} is not supported (bart, mbart)"),
        };
        // Early mBART checkpoints name the BART class.
        let task = match v["architectures"][0].as_str() {
            None
            | Some(
                "BartForConditionalGeneration"
                | "MBartForConditionalGeneration"
                | "BartModel"
                | "MBartModel",
            ) => Task::Generation,
            Some("BartForSequenceClassification") if family == Family::Bart => Task::Classification,
            Some(other) => bail!("bart: architecture {other} is not supported"),
        };
        ensure!(
            v["quantization_config"].is_null(),
            "bart: checkpoints with a quantization_config are not supported"
        );
        ensure!(
            v["is_decoder"] != true && v["is_encoder_decoder"] != false,
            "bart: decoder-only configs are not supported"
        );
        check_legacy(&v, family)?;

        let int = |key: &str| -> Result<usize> {
            let n = v[key].as_u64().filter(|&n| n > 0);
            Ok(n.with_context(|| format!("bart: {key} = {}", v[key]))? as usize)
        };
        let flag = |key: &str, default: bool| -> Result<bool> {
            match &v[key] {
                Value::Null => Ok(default),
                Value::Bool(b) => Ok(*b),
                other => bail!("bart: {key} = {other}"),
            }
        };
        let id = |key: &str| -> Result<Option<u32>> {
            let list = ids(&v, key)?;
            ensure!(list.len() < 2, "bart: {key} is a list");
            Ok(list.first().copied())
        };
        let act = match v["activation_function"].as_str() {
            Some("gelu") => Act::Gelu,
            None if v["activation_function"].is_null() => Act::Gelu,
            Some("relu") => Act::Relu,
            Some("gelu_new") => Act::GeluNew,
            Some("silu" | "swish") => Act::Silu,
            _ => bail!(
                "bart: activation_function {} is not supported (relu, gelu, gelu_new, silu)",
                v["activation_function"]
            ),
        };
        let labels = match &v["id2label"] {
            Value::Object(m) => (0..m.len())
                .map(|i| {
                    let name = m.get(&i.to_string()).and_then(Value::as_str);
                    Ok(name
                        .with_context(|| format!("bart: id2label has no entry {i}"))?
                        .to_string())
                })
                .collect::<Result<Vec<_>>>()?,
            _ => {
                let n = v["num_labels"].as_u64().unwrap_or(3);
                (0..n).map(|i| format!("LABEL_{i}")).collect()
            }
        };
        let bos_token_id = id("bos_token_id")?.unwrap_or(0);
        let mut eos_token_ids = ids(&v, "eos_token_id")?;
        if eos_token_ids.is_empty() {
            eos_token_ids.push(2);
        }
        // Only BartConfig has a default of its own.
        let start = match family {
            Family::Bart => 2,
            Family::MBart => bos_token_id,
        };
        let cfg = Self {
            family,
            task,
            vocab_size: int("vocab_size")?,
            d_model: int("d_model")?,
            encoder_layers: int("encoder_layers")?,
            decoder_layers: int("decoder_layers")?,
            encoder_attention_heads: int("encoder_attention_heads")?,
            decoder_attention_heads: int("decoder_attention_heads")?,
            encoder_ffn_dim: int("encoder_ffn_dim")?,
            decoder_ffn_dim: int("decoder_ffn_dim")?,
            max_position_embeddings: int("max_position_embeddings")?,
            act,
            scale_embedding: flag("scale_embedding", false)?,
            tie_word_embeddings: flag("tie_word_embeddings", true)?,
            bos_token_id,
            pad_token_id: id("pad_token_id")?.unwrap_or(1),
            eos_token_ids,
            decoder_start_token_id: id("decoder_start_token_id")?.unwrap_or(start),
            labels,
            task_specific_params: v.get("task_specific_params").cloned(),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<()> {
        for (side, heads) in [
            ("encoder", self.encoder_attention_heads),
            ("decoder", self.decoder_attention_heads),
        ] {
            ensure!(
                self.d_model.is_multiple_of(heads),
                "bart: d_model {} is not divisible by {heads} {side} heads",
                self.d_model
            );
        }
        for &id in self.eos_token_ids.iter().chain([
            &self.bos_token_id,
            &self.pad_token_id,
            &self.decoder_start_token_id,
        ]) {
            ensure!(
                (id as usize) < self.vocab_size,
                "bart: special token {id} is outside the vocabulary"
            );
        }
        ensure!(
            self.task == Task::Generation || !self.labels.is_empty(),
            "bart: a classifier needs at least one label"
        );
        Ok(())
    }

    /// Factor on token embeddings.
    pub fn embed_scale(&self) -> f32 {
        if self.scale_embedding {
            (self.d_model as f64).sqrt() as f32
        } else {
            1.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn json(extra: &str) -> String {
        format!(
            r#"{{"vocab_size": 32, "d_model": 8, "encoder_layers": 1, "decoder_layers": 2,
                "encoder_attention_heads": 2, "decoder_attention_heads": 4,
                "encoder_ffn_dim": 16, "decoder_ffn_dim": 12,
                "max_position_embeddings": 20 {extra}}}"#
        )
    }

    #[test]
    fn defaults() {
        let c = BartConfig::from_json(&json(r#", "model_type": "bart""#)).unwrap();
        assert_eq!((c.act, c.task), (Act::Gelu, Task::Generation));
        assert_eq!((c.decoder_start_token_id, c.pad_token_id), (2, 1));
        assert_eq!((c.embed_scale(), c.labels.len()), (1.0, 3));
        let c = BartConfig::from_json(&json(
            r#", "model_type": "mbart", "scale_embedding": true, "normalize_before": true"#,
        ))
        .unwrap();
        assert_eq!(c.decoder_start_token_id, 0);
        assert_eq!(c.embed_scale(), 8f32.sqrt());
    }

    #[test]
    fn unsupported_configs_are_errors() {
        for (extra, want) in [
            (r#", "model_type": "pegasus""#, "pegasus"),
            (
                r#", "model_type": "bart", "architectures": ["BartForQuestionAnswering"]"#,
                "BartForQuestionAnswering",
            ),
            (
                r#", "model_type": "mbart", "architectures": ["MBartForSequenceClassification"]"#,
                "MBartForSequenceClassification",
            ),
            (
                r#", "model_type": "bart", "activation_function": "mish""#,
                "mish",
            ),
            (
                r#", "model_type": "bart", "normalize_before": true"#,
                "normalize_before",
            ),
            (
                r#", "model_type": "bart", "static_position_embeddings": true"#,
                "static_position",
            ),
            (
                r#", "model_type": "bart", "is_decoder": true"#,
                "decoder-only",
            ),
            (
                r#", "model_type": "bart", "quantization_config": {"bits": 8}"#,
                "quantization_config",
            ),
            (r#", "model_type": "bart", "eos_token_id": 32"#, "outside"),
            (
                r#", "model_type": "bart", "decoder_attention_heads": 3"#,
                "divisible",
            ),
        ] {
            let text = json(extra).replacen(
                r#""decoder_attention_heads": 4,"#,
                if extra.contains("decoder_attention_heads") {
                    ""
                } else {
                    r#""decoder_attention_heads": 4,"#
                },
                1,
            );
            let e = format!("{:#}", BartConfig::from_json(&text).unwrap_err());
            assert!(e.contains(want), "{extra}: {e}");
        }
    }
}
