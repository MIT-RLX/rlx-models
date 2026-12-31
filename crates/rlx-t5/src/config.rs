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

//! `config.json` of the T5 family (`t5`, `mt5`, `umt5`).

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::path::Path;

/// Which `model_type` the checkpoint declares. The graphs differ in two
/// places: UMT5 gives every layer its own relative-position table, and mT5
/// never scales the decoder output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    T5,
    Mt5,
    Umt5,
}

/// Feed-forward activation (`dense_act_fn`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    Relu,
    /// Exact (erf) GELU.
    Gelu,
    /// tanh-approximated GELU (`gelu_new`, what `gated-gelu` means).
    GeluNew,
    Silu,
}

impl Act {
    fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "relu" => Self::Relu,
            "gelu" => Self::Gelu,
            "gelu_new" => Self::GeluNew,
            "silu" | "swish" => Self::Silu,
            other => {
                bail!("t5: activation `{other}` is not supported (relu, gelu, gelu_new, silu)")
            }
        })
    }
}

#[derive(Debug, Clone)]
pub struct T5Config {
    pub family: Family,
    pub vocab_size: usize,
    pub d_model: usize,
    /// Per-head width; `d_kv * num_heads` need not equal `d_model`.
    pub d_kv: usize,
    pub d_ff: usize,
    /// Encoder layers.
    pub num_layers: usize,
    pub num_decoder_layers: usize,
    pub num_heads: usize,
    pub relative_attention_num_buckets: usize,
    pub relative_attention_max_distance: usize,
    pub layer_norm_epsilon: f32,
    pub act: Act,
    /// `wo(act(wi_0 x) * wi_1 x)` instead of `wo(act(wi x))`.
    pub gated: bool,
    /// `tie_word_embeddings` as written, if at all.
    pub tie_word_embeddings: Option<bool>,
    /// Multiply the decoder output by `d_model^-0.5` before the LM head.
    pub scale_decoder_outputs: bool,
    pub pad_token_id: u32,
    pub eos_token_ids: Vec<u32>,
    pub decoder_start_token_id: u32,
    /// `task_specific_params`: prompt prefix and generation settings by task.
    pub task_specific_params: Option<Value>,
}

#[derive(Deserialize)]
#[serde(untagged)]
pub(crate) enum OneOrMany {
    One(u32),
    Many(Vec<u32>),
}

impl OneOrMany {
    pub(crate) fn into_vec(self) -> Vec<u32> {
        match self {
            Self::One(v) => vec![v],
            Self::Many(v) => v,
        }
    }
}

#[derive(Deserialize)]
struct Raw {
    model_type: Option<String>,
    architectures: Option<Vec<String>>,
    vocab_size: usize,
    d_model: usize,
    d_kv: usize,
    d_ff: usize,
    num_layers: usize,
    num_decoder_layers: Option<usize>,
    num_heads: usize,
    relative_attention_num_buckets: Option<usize>,
    relative_attention_max_distance: Option<usize>,
    layer_norm_epsilon: Option<f64>,
    feed_forward_proj: Option<String>,
    dense_act_fn: Option<String>,
    is_gated_act: Option<bool>,
    tie_word_embeddings: Option<bool>,
    scale_decoder_outputs: Option<bool>,
    pad_token_id: Option<u32>,
    eos_token_id: Option<OneOrMany>,
    decoder_start_token_id: Option<u32>,
    is_decoder: Option<bool>,
    quantization_config: Option<Value>,
    task_specific_params: Option<Value>,
}

impl T5Config {
    /// Read `config.json` (or the one inside directory `path`).
    pub fn from_file(path: &Path) -> Result<Self> {
        let path = if path.is_dir() {
            path.join("config.json")
        } else {
            path.to_path_buf()
        };
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("t5: reading {}", path.display()))?;
        Self::from_json(&text).with_context(|| format!("t5: parsing {}", path.display()))
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let r: Raw = serde_json::from_str(text)?;
        // google/umt5-* have no model_type, only `architectures`.
        let model_type = r.model_type.or_else(|| {
            let arch = r.architectures?.into_iter().next()?;
            let name = arch.split_once("For").or(arch.split_once("Encoder"))?.0;
            Some(name.to_lowercase())
        });
        let model_type = model_type.context("t5: config has no model_type or architectures")?;
        let family = match model_type.as_str() {
            "t5" => Family::T5,
            "mt5" => Family::Mt5,
            "umt5" => Family::Umt5,
            other => bail!("t5: model_type `{other}` is not supported (t5, mt5, umt5)"),
        };
        ensure!(
            r.quantization_config.is_none(),
            "t5: checkpoints with a quantization_config are not supported"
        );
        ensure!(
            r.is_decoder != Some(true),
            "t5: decoder-only configs (is_decoder: true) are not supported"
        );

        let proj = r.feed_forward_proj.unwrap_or_else(|| {
            match family {
                Family::T5 => "relu",
                Family::Mt5 | Family::Umt5 => "gated-gelu",
            }
            .to_string()
        });
        let (gated, act) = match proj.split_once('-') {
            Some(("gated", act)) => (true, act),
            None => (false, proj.as_str()),
            Some(_) => bail!("t5: feed_forward_proj `{proj}` is neither ACT nor gated-ACT"),
        };
        let act = if proj == "gated-gelu" {
            "gelu_new"
        } else {
            act
        };
        // transformers lets these two override what feed_forward_proj implies.
        let act = Act::parse(r.dense_act_fn.as_deref().unwrap_or(act))?;
        let gated = r.is_gated_act.unwrap_or(gated);

        let scale_decoder_outputs = match family {
            // MT5ForConditionalGeneration has no scaling at all.
            Family::Mt5 => false,
            Family::T5 | Family::Umt5 => r
                .scale_decoder_outputs
                .unwrap_or(r.tie_word_embeddings != Some(false)),
        };
        let pad_token_id = r.pad_token_id.unwrap_or(0);
        let cfg = Self {
            family,
            vocab_size: r.vocab_size,
            d_model: r.d_model,
            d_kv: r.d_kv,
            d_ff: r.d_ff,
            num_layers: r.num_layers,
            num_decoder_layers: r.num_decoder_layers.unwrap_or(r.num_layers),
            num_heads: r.num_heads,
            relative_attention_num_buckets: r.relative_attention_num_buckets.unwrap_or(32),
            relative_attention_max_distance: r.relative_attention_max_distance.unwrap_or(128),
            layer_norm_epsilon: r.layer_norm_epsilon.unwrap_or(1e-6) as f32,
            act,
            gated,
            tie_word_embeddings: r.tie_word_embeddings,
            scale_decoder_outputs,
            pad_token_id,
            eos_token_ids: r.eos_token_id.map_or(vec![1], OneOrMany::into_vec),
            decoder_start_token_id: r.decoder_start_token_id.unwrap_or(pad_token_id),
            task_specific_params: r.task_specific_params,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<()> {
        for (name, v) in [
            ("vocab_size", self.vocab_size),
            ("d_model", self.d_model),
            ("d_kv", self.d_kv),
            ("d_ff", self.d_ff),
            ("num_layers", self.num_layers),
            ("num_decoder_layers", self.num_decoder_layers),
            ("num_heads", self.num_heads),
        ] {
            ensure!(v > 0, "t5: {name} must be positive");
        }
        let b = self.relative_attention_num_buckets;
        ensure!(
            b >= 4 && b.is_multiple_of(4),
            "t5: relative_attention_num_buckets {b} must be a positive multiple of 4"
        );
        ensure!(
            self.relative_attention_max_distance > b / 2,
            "t5: relative_attention_max_distance {} must exceed the {} exact buckets",
            self.relative_attention_max_distance,
            b / 2
        );
        ensure!(
            self.layer_norm_epsilon > 0.0,
            "t5: layer_norm_epsilon must be positive"
        );
        for &id in self
            .eos_token_ids
            .iter()
            .chain([&self.pad_token_id, &self.decoder_start_token_id])
        {
            ensure!(
                (id as usize) < self.vocab_size,
                "t5: special token {id} is outside the vocabulary"
            );
        }
        Ok(())
    }

    /// Width of the concatenated heads.
    pub fn inner_dim(&self) -> usize {
        self.d_kv * self.num_heads
    }

    /// Whether self-attention of `layer` owns a relative-position table.
    pub fn owns_bias(&self, layer: usize) -> bool {
        layer == 0 || self.family == Family::Umt5
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn json(extra: &str) -> String {
        format!(
            r#"{{"vocab_size": 32, "d_model": 8, "d_kv": 4, "d_ff": 16,
                "num_layers": 2, "num_heads": 3 {extra}}}"#
        )
    }

    #[test]
    fn family_defaults() {
        let c = T5Config::from_json(&json(r#", "model_type": "t5""#)).unwrap();
        assert_eq!((c.act, c.gated), (Act::Relu, false));
        assert!(c.scale_decoder_outputs);
        assert_eq!((c.inner_dim(), c.num_decoder_layers), (12, 2));
        let c = T5Config::from_json(&json(
            r#", "model_type": "t5", "feed_forward_proj": "gated-gelu", "tie_word_embeddings": false"#,
        ))
        .unwrap();
        assert_eq!((c.act, c.gated), (Act::GeluNew, true));
        assert!(!c.scale_decoder_outputs);
        let c = T5Config::from_json(&json(r#", "model_type": "mt5""#)).unwrap();
        assert_eq!((c.act, c.gated), (Act::GeluNew, true));
        assert!(!c.scale_decoder_outputs);
        for (arch, want) in [
            ("UMT5ForConditionalGeneration", Family::Umt5),
            ("T5EncoderModel", Family::T5),
        ] {
            let c = T5Config::from_json(&json(&format!(r#", "architectures": ["{arch}"]"#)));
            assert_eq!(c.unwrap().family, want);
        }
        assert!(T5Config::from_json(&json("")).is_err());
        // What transformers 5 writes back for a v1.1 model.
        let c = T5Config::from_json(&json(
            r#", "model_type": "umt5", "tie_word_embeddings": true, "scale_decoder_outputs": false"#,
        ))
        .unwrap();
        assert!(!c.scale_decoder_outputs);
        assert!(c.owns_bias(1));
    }

    #[test]
    fn unsupported_configs_are_errors() {
        for (extra, want) in [
            (r#", "model_type": "longt5""#, "longt5"),
            (
                r#", "model_type": "t5", "feed_forward_proj": "gated-tanh""#,
                "tanh",
            ),
            (
                r#", "model_type": "t5", "feed_forward_proj": "glu-relu""#,
                "glu-relu",
            ),
            (
                r#", "model_type": "t5", "is_decoder": true"#,
                "decoder-only",
            ),
            (
                r#", "model_type": "t5", "quantization_config": {"bits": 8}"#,
                "quantization_config",
            ),
            (r#", "model_type": "t5", "eos_token_id": 32"#, "outside"),
        ] {
            let e = format!("{:#}", T5Config::from_json(&json(extra)).unwrap_err());
            assert!(e.contains(want), "{extra}: {e}");
        }
    }
}
