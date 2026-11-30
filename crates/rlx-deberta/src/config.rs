// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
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

//! `config.json` of a DeBERTa (`model_type: deberta`) or DeBERTa-v2 / v3
//! (`deberta-v2`) checkpoint, with the defaults `DebertaConfig` /
//! `DebertaV2Config` and the modeling code apply.

use anyhow::{Result, bail};
use serde_json::Value;

/// Which modeling code the checkpoint is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Version {
    /// `model_type: deberta`: one `in_proj` for q, k and v (head-major, no
    /// bias) plus `q_bias` / `v_bias`; `pos_proj` (no bias) and `pos_q_proj`
    /// for the position terms; no log buckets, no relative-table norm.
    V1,
    /// `model_type: deberta-v2` (v2 and v3): separate projections with bias,
    /// optional log buckets, shared position keys, a normed relative table and
    /// a conv layer after the first block.
    V2,
}

/// A Hugging Face activation (`ACT2FN`) by its config name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    /// `gelu`: the erf form.
    Gelu,
    /// `gelu_new`, `gelu_pytorch_tanh`, `gelu_fast`: the tanh approximation.
    GeluTanh,
    /// `quick_gelu`: `x · σ(1.702 x)`.
    QuickGelu,
    Relu,
    /// `silu`, `swish`.
    Silu,
    Tanh,
    Sigmoid,
    /// `mish`: `x · tanh(softplus x)`.
    Mish,
    /// `linear`: the identity.
    Linear,
}

impl Act {
    pub fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "gelu" => Self::Gelu,
            "gelu_new" | "gelu_pytorch_tanh" | "gelu_fast" => Self::GeluTanh,
            "quick_gelu" => Self::QuickGelu,
            "relu" => Self::Relu,
            "silu" | "swish" => Self::Silu,
            "tanh" => Self::Tanh,
            "sigmoid" => Self::Sigmoid,
            "mish" => Self::Mish,
            "linear" => Self::Linear,
            other => bail!(
                "deberta: activation {other:?} is not supported (gelu, gelu_new, \
                 gelu_pytorch_tanh, gelu_fast, quick_gelu, relu, silu, swish, tanh, sigmoid, \
                 mish, linear)"
            ),
        })
    }
}

/// The conv layer v2 configs with `conv_kernel_size > 0` add after the first
/// block (`ConvLayer`): a same-length 1-D conv over the embeddings, added to
/// the block's output and normalized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvConfig {
    pub kernel: usize,
    pub groups: usize,
    pub act: Act,
}

/// A resolved DeBERTa configuration: every optional field defaulted the way
/// `transformers` does, and the derived sizes stated once.
#[derive(Debug, Clone, PartialEq)]
pub struct DebertaConfig {
    pub version: Version,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    /// Per-head width (`attention_head_size`, else `hidden / heads`).
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub hidden_act: Act,
    /// Token-table width; an `embed_proj` lifts it to `hidden_size` when they differ.
    pub embedding_size: usize,
    pub layer_norm_eps: f32,
    pub max_position_embeddings: usize,
    /// Absolute position embeddings added to the input (`position_biased_input`).
    pub position_biased_input: bool,
    pub type_vocab_size: usize,
    pub relative_attention: bool,
    /// `position_buckets`; `<= 0` means no log bucketing (always so for v1).
    pub position_buckets: i64,
    /// `max_relative_positions`, with `< 1` resolved to `max_position_embeddings`.
    pub max_relative_positions: i64,
    /// Content → position term.
    pub c2p: bool,
    /// Position → content term.
    pub p2c: bool,
    /// `1 + #position terms`: content scores and each position term are
    /// divided by `sqrt(head_dim * scale_factor)`. As in the reference, the
    /// terms count even with `relative_attention` off; v2 counts `c2p` and
    /// `p2c`, v1 every `pos_att_type` entry.
    pub scale_factor: usize,
    /// The position projections reuse `query_proj` / `key_proj` (v2).
    pub share_att_key: bool,
    /// `norm_rel_ebd` contains `layer_norm`: the relative table goes through
    /// `encoder.LayerNorm` first (v2).
    pub norm_rel_ebd: bool,
    /// The conv layer after the first block (v2).
    pub conv: Option<ConvConfig>,
    /// Talking-heads attention (v1 `talking_head`): `head_logits_proj` mixes
    /// the heads' scores before the softmax, `head_weights_proj` their
    /// probabilities after it.
    pub talking_head: bool,
    pub pad_token_id: u32,
    /// `ContextPooler` of a sequence classifier: width and activation.
    pub pooler_hidden_size: usize,
    pub pooler_hidden_act: Act,
    /// Label names by index (`id2label`); empty when the config has none.
    pub labels: Vec<String>,
    /// `architectures[0]`, e.g. `DebertaV2ForSequenceClassification`.
    pub architecture: String,
    /// Deviation of the reference's weight initialization (a new head's).
    pub initializer_range: f32,
    /// Training dropout: `hidden_dropout_prob` (embeddings, block outputs,
    /// the relative table, the conv, a token classifier's input).
    pub hidden_dropout: f32,
    /// `attention_probs_dropout_prob`.
    pub attention_dropout: f32,
    /// `pooler_dropout` (a sequence / multiple-choice pooler's first token).
    pub pooler_dropout: f32,
    /// `cls_dropout`, else `hidden_dropout_prob` (a sequence /
    /// multiple-choice classifier's input).
    pub cls_dropout: f32,
}

impl DebertaConfig {
    /// Parse and validate a `config.json`.
    pub fn from_json_str(s: &str) -> Result<Self> {
        Self::from_value(&serde_json::from_str(s)?)
    }

    pub fn from_value(v: &Value) -> Result<Self> {
        let model_type = v["model_type"].as_str().unwrap_or("");
        let version = match model_type {
            "deberta-v2" => Version::V2,
            "deberta" => Version::V1,
            _ => {
                bail!("deberta: model_type {model_type:?}, expected \"deberta-v2\" or \"deberta\"")
            }
        };
        let v2 = version == Version::V2;
        let req = |k: &str| -> Result<usize> {
            v[k].as_u64()
                .map(|n| n as usize)
                .ok_or_else(|| anyhow::anyhow!("deberta: config.json missing {k}"))
        };
        let int = |k: &str, d: i64| v[k].as_i64().unwrap_or(d);
        let flag = |k: &str, d: bool| v[k].as_bool().unwrap_or(d);
        let act = |k: &str, d: &str| Act::parse(v[k].as_str().unwrap_or(d));

        let hidden_size = req("hidden_size")?;
        let num_attention_heads = req("num_attention_heads")?;
        if hidden_size % num_attention_heads != 0 && v["attention_head_size"].is_null() {
            bail!(
                "deberta: hidden_size {hidden_size} not divisible by {num_attention_heads} heads"
            );
        }
        let head_dim = v["attention_head_size"]
            .as_u64()
            .map(|n| n as usize)
            .unwrap_or(hidden_size / num_attention_heads);
        let max_position_embeddings = req("max_position_embeddings")?;

        // `pos_att_type` is a list in v3 configs and `"p2c|c2p"` in older ones.
        let pos_att: Vec<String> = match &v["pos_att_type"] {
            Value::Array(a) => a
                .iter()
                .filter_map(|x| x.as_str())
                .map(|s| s.trim().to_lowercase())
                .collect(),
            Value::String(s) => s.split('|').map(|x| x.trim().to_lowercase()).collect(),
            _ => Vec::new(),
        };
        let norm_rel_ebd = v2
            && v["norm_rel_ebd"]
                .as_str()
                .unwrap_or("none")
                .to_lowercase()
                .split('|')
                .any(|x| x.trim() == "layer_norm");

        let mut max_relative_positions = int("max_relative_positions", -1);
        if max_relative_positions < 1 {
            max_relative_positions = max_position_embeddings as i64;
        }

        let kernel = int("conv_kernel_size", 0);
        let conv = if v2 && kernel > 0 {
            let kernel = kernel as usize;
            if kernel.is_multiple_of(2) {
                bail!("deberta: an even conv_kernel_size ({kernel}) changes the sequence length");
            }
            let groups = int("conv_groups", 1).max(1) as usize;
            if hidden_size % groups != 0 {
                bail!("deberta: conv_groups {groups} does not divide hidden_size {hidden_size}");
            }
            Some(ConvConfig {
                kernel,
                groups,
                act: act("conv_act", "tanh")?,
            })
        } else {
            None
        };
        let labels = match &v["id2label"] {
            Value::Object(m) => {
                let mut l: Vec<(usize, String)> = m
                    .iter()
                    .filter_map(|(k, n)| Some((k.parse().ok()?, n.as_str()?.to_string())))
                    .collect();
                l.sort();
                l.into_iter().map(|(_, n)| n).collect()
            }
            _ => Vec::new(),
        };

        Ok(Self {
            version,
            vocab_size: req("vocab_size")?,
            hidden_size,
            num_hidden_layers: req("num_hidden_layers")?,
            num_attention_heads,
            head_dim,
            intermediate_size: req("intermediate_size")?,
            hidden_act: act("hidden_act", "gelu")?,
            embedding_size: v["embedding_size"]
                .as_u64()
                .map(|n| n as usize)
                .unwrap_or(hidden_size),
            layer_norm_eps: v["layer_norm_eps"].as_f64().unwrap_or(1e-7) as f32,
            max_position_embeddings,
            position_biased_input: flag("position_biased_input", true),
            type_vocab_size: int("type_vocab_size", 0).max(0) as usize,
            relative_attention: flag("relative_attention", false),
            position_buckets: if v2 { int("position_buckets", -1) } else { -1 },
            max_relative_positions,
            c2p: pos_att.iter().any(|s| s == "c2p"),
            p2c: pos_att.iter().any(|s| s == "p2c"),
            scale_factor: 1 + if v2 {
                usize::from(pos_att.iter().any(|s| s == "c2p"))
                    + usize::from(pos_att.iter().any(|s| s == "p2c"))
            } else {
                pos_att.len()
            },
            share_att_key: v2 && flag("share_att_key", false),
            norm_rel_ebd,
            conv,
            talking_head: !v2 && flag("talking_head", false),
            pad_token_id: int("pad_token_id", 0).max(0) as u32,
            pooler_hidden_size: v["pooler_hidden_size"]
                .as_u64()
                .map(|n| n as usize)
                .unwrap_or(hidden_size),
            pooler_hidden_act: act("pooler_hidden_act", "gelu")?,
            labels,
            architecture: v["architectures"][0].as_str().unwrap_or("").to_string(),
            initializer_range: v["initializer_range"].as_f64().unwrap_or(0.02) as f32,
            hidden_dropout: v["hidden_dropout_prob"].as_f64().unwrap_or(0.1) as f32,
            attention_dropout: v["attention_probs_dropout_prob"].as_f64().unwrap_or(0.1) as f32,
            pooler_dropout: v["pooler_dropout"].as_f64().unwrap_or(0.0) as f32,
            cls_dropout: v["cls_dropout"]
                .as_f64()
                .or(v["hidden_dropout_prob"].as_f64())
                .unwrap_or(0.1) as f32,
        })
    }

    /// Half-width of the relative table, `pos_ebd_size` in the reference:
    /// the table has `2 * att_span` rows.
    pub fn att_span(&self) -> usize {
        if self.position_buckets > 0 {
            self.position_buckets as usize
        } else {
            self.max_relative_positions as usize
        }
    }

    /// The relative-position terms are present at all.
    pub fn has_position_terms(&self) -> bool {
        self.relative_attention && (self.c2p || self.p2c)
    }
}
