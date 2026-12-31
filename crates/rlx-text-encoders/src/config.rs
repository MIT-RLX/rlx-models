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

//! One description for the four architectures, read from `config.json`.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

/// The architectures of this crate, by `model_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Family {
    /// `mpnet`: BERT with a bucketed relative-position bias shared by all layers.
    MpNet,
    /// `distilbert`: BERT without token types or pooler.
    DistilBert,
    /// `modernbert`: pre-norm, rotary, GLU, local attention in most layers.
    ModernBert,
    /// `gte`, or `new` as the remote code calls it: post-norm, rotary, GLU.
    Gte,
}

impl Family {
    /// The family of a `model_type`, if it is one of this crate's.
    pub fn from_model_type(model_type: &str) -> Option<Self> {
        Some(match model_type {
            "mpnet" => Self::MpNet,
            "distilbert" => Self::DistilBert,
            "modernbert" => Self::ModernBert,
            "gte" | "new" => Self::Gte,
            _ => return None,
        })
    }

    /// Prefixes the encoder's tensors may have in a checkpoint.
    pub(crate) fn prefixes(self) -> &'static [&'static str] {
        match self {
            Self::MpNet => &["", "mpnet."],
            Self::DistilBert => &["", "distilbert."],
            Self::ModernBert => &["", "model."],
            Self::Gte => &["", "new.", "gte."],
        }
    }

    /// The word table, below the prefix.
    pub(crate) fn word_table(self) -> &'static str {
        match self {
            Self::ModernBert => "embeddings.tok_embeddings.weight",
            _ => "embeddings.word_embeddings.weight",
        }
    }
}

/// Feed-forward and head activations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    Gelu,
    GeluTanh,
    Relu,
    Silu,
}

impl Act {
    fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "gelu" => Self::Gelu,
            "gelu_new" | "gelu_pytorch_tanh" => Self::GeluTanh,
            "relu" => Self::Relu,
            "silu" | "swish" => Self::Silu,
            _ => bail!("activation {name:?} is not supported (gelu, gelu_new, relu, silu)"),
        })
    }
}

/// Rotary frequencies: `1 / (theta^(2i/d) · factor)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rope {
    pub theta: f64,
    pub factor: f64,
}

impl Rope {
    pub fn inv_freq(&self, head_dim: usize) -> Vec<f64> {
        (0..head_dim / 2)
            .map(|i| 1.0 / (self.theta.powf((2 * i) as f64 / head_dim as f64) * self.factor))
            .collect()
    }

    /// From a `rope_parameters` object, or the default when it is absent.
    fn parse(v: Option<&Value>, default_theta: f64) -> Result<Self> {
        let v = v.unwrap_or(&Value::Null);
        let theta = f64_or(v, "rope_theta", default_theta)?;
        let factor = match str_or(v, "rope_type", "default")? {
            "default" => 1.0,
            "linear" => f64_or(v, "factor", 1.0)?,
            t => bail!("rope_type {t:?} is not supported (default, linear)"),
        };
        Ok(Self { theta, factor })
    }
}

/// How a ModernBERT classifier reduces the tokens to one vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClassifierPooling {
    Cls,
    Mean,
}

/// A validated `config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct TextEncoderConfig {
    pub family: Family,
    pub architectures: Vec<String>,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    /// Rows of the token-type table; 0 without one.
    pub type_vocab_size: usize,
    pub pad_token_id: usize,
    pub layer_norm_eps: f32,
    pub act: Act,
    /// Activation of the masked-LM (ModernBERT: any) head's dense layer.
    pub head_act: Act,
    pub classifier_pooling: ClassifierPooling,
    /// Rotary embedding of the global layers; `None` with a position table.
    pub rope: Option<Rope>,
    /// Rotary embedding of the local layers.
    pub local_rope: Option<Rope>,
    /// Which layers attend locally, and how far to either side (inclusive).
    pub local_layers: Vec<bool>,
    pub local_reach: usize,
    /// Bias terms ModernBERT makes optional.
    pub norm_bias: bool,
    pub attention_bias: bool,
    pub mlp_bias: bool,
    pub head_bias: bool,
    pub decoder_bias: bool,
    /// The masked-LM decoder is the word table.
    pub tie_word_embeddings: bool,
    /// `id2label`, by index; empty when the config has none.
    pub labels: Vec<String>,
}

fn present<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    v.get(key).filter(|x| !x.is_null())
}

fn usize_at(v: &Value, key: &str) -> Result<usize> {
    let x = present(v, key).with_context(|| format!("config.json: no {key}"))?;
    let n = x.as_u64();
    Ok(n.with_context(|| format!("config.json: {key} is {x}, not a count"))? as usize)
}

fn usize_or(v: &Value, key: &str, default: usize) -> Result<usize> {
    present(v, key).map_or(Ok(default), |_| usize_at(v, key))
}

fn f64_or(v: &Value, key: &str, default: f64) -> Result<f64> {
    present(v, key).map_or(Ok(default), |x| {
        x.as_f64()
            .with_context(|| format!("config.json: {key} is {x}, not a number"))
    })
}

fn bool_or(v: &Value, key: &str, default: bool) -> Result<bool> {
    present(v, key).map_or(Ok(default), |x| {
        x.as_bool()
            .with_context(|| format!("config.json: {key} is {x}, not a boolean"))
    })
}

fn str_or<'a>(v: &'a Value, key: &str, default: &'a str) -> Result<&'a str> {
    present(v, key).map_or(Ok(default), |x| {
        x.as_str()
            .with_context(|| format!("config.json: {key} is {x}, not a string"))
    })
}

impl TextEncoderConfig {
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_json(&raw).with_context(|| format!("in {}", path.display()))
    }

    pub fn from_json(raw: &[u8]) -> Result<Self> {
        let v: Value = serde_json::from_slice(raw).context("config.json")?;
        let model_type = str_or(&v, "model_type", "")?;
        let family = Family::from_model_type(model_type).with_context(|| {
            format!(
                "model_type {model_type:?} is not one of mpnet, distilbert, modernbert, gte, new"
            )
        })?;
        let c = match family {
            Family::MpNet => Self::mpnet(&v)?,
            Family::DistilBert => Self::distilbert(&v)?,
            Family::ModernBert => Self::modernbert(&v)?,
            Family::Gte => Self::gte(&v, model_type == "new")?,
        };
        c.validate()?;
        Ok(c)
    }

    /// The fields every family spells alike; the rest at BERT's values.
    fn common(v: &Value, family: Family, act_key: &str) -> Result<Self> {
        let act = Act::parse(str_or(v, act_key, "gelu")?)?;
        let architectures = present(v, "architectures")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|s| Some(s.as_str()?.into())).collect())
            .unwrap_or_default();
        let labels = match present(v, "id2label").and_then(Value::as_object) {
            None => Vec::new(),
            Some(m) => (0..m.len())
                .map(|i| {
                    let l = m.get(&i.to_string()).and_then(Value::as_str);
                    Ok(
                        l.with_context(|| format!("config.json: id2label has no {i}"))?
                            .into(),
                    )
                })
                .collect::<Result<_>>()?,
        };
        let distil = family == Family::DistilBert;
        let key = |hf: &'static str, d: &'static str| if distil { d } else { hf };
        let layers = usize_at(v, key("num_hidden_layers", "n_layers"))?;
        Ok(Self {
            family,
            architectures,
            vocab_size: usize_at(v, "vocab_size")?,
            hidden_size: usize_at(v, key("hidden_size", "dim"))?,
            num_hidden_layers: layers,
            num_attention_heads: usize_at(v, key("num_attention_heads", "n_heads"))?,
            intermediate_size: usize_at(v, key("intermediate_size", "hidden_dim"))?,
            max_position_embeddings: usize_at(v, "max_position_embeddings")?,
            type_vocab_size: 0,
            pad_token_id: usize_or(v, "pad_token_id", 0)?,
            layer_norm_eps: 1e-12,
            act,
            head_act: act,
            classifier_pooling: ClassifierPooling::Cls,
            rope: None,
            local_rope: None,
            local_layers: vec![false; layers],
            local_reach: 0,
            norm_bias: true,
            attention_bias: true,
            mlp_bias: true,
            head_bias: true,
            decoder_bias: true,
            tie_word_embeddings: bool_or(v, "tie_word_embeddings", true)?,
            labels,
        })
    }

    fn mpnet(v: &Value) -> Result<Self> {
        // the reference calls its bucket function with 32 whatever the config says
        let buckets = usize_or(v, "relative_attention_num_buckets", 32)?;
        ensure!(
            buckets == crate::flow::MPNET_BUCKETS,
            "relative_attention_num_buckets {buckets} is not supported (32)"
        );
        Ok(Self {
            layer_norm_eps: f64_or(v, "layer_norm_eps", 1e-12)? as f32,
            // fixed in the reference, as is the padding index
            head_act: Act::Gelu,
            pad_token_id: 1,
            ..Self::common(v, Family::MpNet, "hidden_act")?
        })
    }

    fn distilbert(v: &Value) -> Result<Self> {
        Self::common(v, Family::DistilBert, "activation")
    }

    fn modernbert(v: &Value) -> Result<Self> {
        let base = Self::common(v, Family::ModernBert, "hidden_activation")?;
        ensure!(
            present(v, "rope_scaling").is_none(),
            "modernbert with rope_scaling is not supported"
        );
        let local_layers = match present(v, "layer_types") {
            Some(t) => t
                .as_array()
                .context("config.json: layer_types is not a list")?
                .iter()
                .map(|t| match t.as_str() {
                    Some("full_attention") => Ok(false),
                    Some("sliding_attention") => Ok(true),
                    _ => bail!("layer type {t} is not supported"),
                })
                .collect::<Result<Vec<_>>>()?,
            None => {
                let every = usize_or(v, "global_attn_every_n_layers", 3)?;
                ensure!(every > 0, "global_attn_every_n_layers is 0");
                (0..base.num_hidden_layers)
                    .map(|i| i % every != 0)
                    .collect()
            }
        };
        let rope = |kind: &str, key: &str, default: f64| {
            let p = present(v, "rope_parameters").and_then(|p| present(p, kind));
            Rope::parse(p, f64_or(v, key, default)?)
        };
        Ok(Self {
            layer_norm_eps: f64_or(v, "norm_eps", 1e-5)? as f32,
            pad_token_id: usize_or(v, "pad_token_id", 50283)?,
            head_act: Act::parse(str_or(v, "classifier_activation", "gelu")?)?,
            classifier_pooling: match str_or(v, "classifier_pooling", "cls")? {
                "cls" => ClassifierPooling::Cls,
                "mean" => ClassifierPooling::Mean,
                p => bail!("classifier_pooling {p:?} is not supported (cls, mean)"),
            },
            rope: Some(rope("full_attention", "global_rope_theta", 160_000.0)?),
            local_rope: Some(rope("sliding_attention", "local_rope_theta", 10_000.0)?),
            local_layers,
            local_reach: usize_or(v, "local_attention", 128)? / 2,
            norm_bias: bool_or(v, "norm_bias", false)?,
            attention_bias: bool_or(v, "attention_bias", false)?,
            mlp_bias: bool_or(v, "mlp_bias", false)?,
            head_bias: bool_or(v, "classifier_bias", false)?,
            decoder_bias: bool_or(v, "decoder_bias", true)?,
            ..base
        })
    }

    fn gte(v: &Value, remote: bool) -> Result<Self> {
        let base = Self::common(v, Family::Gte, "hidden_act")?;
        let rope = if remote {
            for (key, want) in [
                ("position_embedding_type", "rope"),
                ("layer_norm_type", "layer_norm"),
            ] {
                let got = str_or(v, key, want)?;
                ensure!(got == want, "{key} {got:?} is not supported ({want:?})");
            }
            ensure!(
                bool_or(v, "pack_qkv", true)? && !bool_or(v, "logn_attention_scale", false)?,
                "pack_qkv = false and logn_attention_scale are not supported"
            );
            let theta = f64_or(v, "rope_theta", 10_000.0)?;
            match present(v, "rope_scaling") {
                None => Rope { theta, factor: 1.0 },
                // NTK scaling of the remote code, equation (6): for a factor above 1 the
                // base grows by it and every frequency shrinks by factor^(2/d)
                Some(s) => {
                    let kind = str_or(s, "type", "")?;
                    ensure!(
                        kind == "ntk" && present(s, "mixed_b").is_none(),
                        "rope_scaling {s} is not supported (ntk without mixed_b)"
                    );
                    let f = f64_or(s, "factor", 1.0)?;
                    ensure!(f >= 1.0, "rope_scaling factor {f} is below 1");
                    let d = base.hidden_size as f64 / base.num_attention_heads.max(1) as f64;
                    Rope {
                        theta: theta * f,
                        factor: f.powf(2.0 / d),
                    }
                }
            }
        } else {
            Rope::parse(present(v, "rope_parameters"), 160_000.0)?
        };
        Ok(Self {
            layer_norm_eps: f64_or(v, "layer_norm_eps", 1e-12)? as f32,
            pad_token_id: usize_or(v, "pad_token_id", if remote { 0 } else { 1 })?,
            type_vocab_size: usize_or(v, "type_vocab_size", 1)?,
            // the native class fixes gelu in its masked-LM head, the remote code does not
            head_act: if remote { base.act } else { Act::Gelu },
            rope: Some(rope),
            ..base
        })
    }

    fn validate(&self) -> Result<()> {
        for (name, n) in [
            ("vocab_size", self.vocab_size),
            ("hidden size", self.hidden_size),
            ("layer count", self.num_hidden_layers),
            ("head count", self.num_attention_heads),
            ("feed-forward size", self.intermediate_size),
            ("max_position_embeddings", self.max_position_embeddings),
        ] {
            ensure!(n > 0, "config.json: the {name} is 0");
        }
        ensure!(
            self.hidden_size.is_multiple_of(self.num_attention_heads),
            "hidden size {} is not a multiple of {} heads",
            self.hidden_size,
            self.num_attention_heads
        );
        ensure!(
            self.rope.is_none() || self.head_dim().is_multiple_of(2),
            "rotary embedding needs an even head size, not {}",
            self.head_dim()
        );
        ensure!(
            self.local_layers.len() == self.num_hidden_layers,
            "{} layer types for {} layers",
            self.local_layers.len(),
            self.num_hidden_layers
        );
        ensure!(
            self.local_reach > 0 || !self.local_layers.contains(&true),
            "local_attention is below 2"
        );
        Ok(())
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    /// The position id of a sequence's first token in the position table:
    /// MPNet, like RoBERTa, starts after its padding index.
    pub fn position_offset(&self) -> usize {
        match self.family {
            Family::MpNet => self.pad_token_id + 1,
            _ => 0,
        }
    }

    /// The longest sequence the model takes.
    pub fn max_seq(&self) -> usize {
        self.max_position_embeddings
            .saturating_sub(self.position_offset())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(s: &str) -> Result<TextEncoderConfig> {
        TextEncoderConfig::from_json(s.as_bytes())
    }

    const GTE: &str = r#""vocab_size":30528,"hidden_size":1024,"num_hidden_layers":24,
        "num_attention_heads":16,"intermediate_size":4096,"max_position_embeddings":8192,
        "type_vocab_size":2,"hidden_act":"gelu""#;

    /// gte-large-en-v1.5 was published with the remote code's fields and later
    /// rewritten for the native class; both describe the same frequencies.
    #[test]
    fn remote_and_native_gte_rope_agree() {
        let new = parse(&format!(
            r#"{{"model_type":"new",{GTE},"rope_theta":160000,"rope_scaling":{{"type":"ntk","factor":2.0}}}}"#
        ))
        .unwrap();
        let native = parse(&format!(
            r#"{{"model_type":"gte",{GTE},"rope_parameters":{{"rope_type":"linear",
                "rope_theta":320000.0,"factor":1.0218971486541166}}}}"#
        ))
        .unwrap();
        for (a, b) in new
            .rope
            .unwrap()
            .inv_freq(64)
            .iter()
            .zip(native.rope.unwrap().inv_freq(64))
        {
            assert!((a / b - 1.0).abs() < 1e-12, "{a} {b}");
        }
    }

    #[test]
    fn unsupported_options_are_errors() {
        for (extra, why) in [
            (r#""layer_norm_type":"rms_norm""#, "layer_norm_type"),
            (
                r#""position_embedding_type":"absolute""#,
                "position_embedding_type",
            ),
            (r#""logn_attention_scale":true"#, "logn_attention_scale"),
            (r#""pack_qkv":false"#, "pack_qkv"),
            (
                r#""rope_scaling":{"type":"yarn","factor":2.0}"#,
                "rope_scaling",
            ),
        ] {
            let e = parse(&format!(r#"{{"model_type":"new",{GTE},{extra}}}"#)).unwrap_err();
            assert!(format!("{e:#}").contains(why), "{e:#}");
        }
        let e = parse(r#"{"model_type":"bert"}"#).unwrap_err();
        assert!(format!("{e:#}").contains("model_type"), "{e:#}");
        let bad = GTE.replace("\"gelu\"", "\"mish\"").replace("1024", "1000");
        assert!(parse(&format!(r#"{{"model_type":"gte",{bad}}}"#)).is_err());
    }
}
