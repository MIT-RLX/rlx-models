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

//! Both architectures' `config.json` as one description of the shared decoder.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rlx_ir::op::Activation;
use serde_json::Value;

/// Which checkpoint layout (tensor names, Conv1D or Linear) a config describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    Gpt2,
    Opt,
}

/// A causal decoder with learned positions: GPT-2 or OPT.
#[derive(Debug, Clone, PartialEq)]
pub struct Gpt2Config {
    pub arch: Arch,
    pub vocab_size: usize,
    /// Longest sequence; the position table has `position_offset` more rows.
    pub max_positions: usize,
    /// Rows of the position table before position 0 (OPT: 2).
    pub position_offset: usize,
    pub hidden_size: usize,
    /// Width of the token embedding and of the LM head's input. Differs from
    /// `hidden_size` in opt-350m, which projects in and out.
    pub embed_dim: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub ffn_dim: usize,
    pub activation: Activation,
    pub layer_norm_eps: f32,
    /// Layer norms before attention and MLP (after the residual when false).
    pub norm_before: bool,
    pub final_norm: bool,
    /// Whether the linear layers have biases.
    pub bias: bool,
    /// Whether the layer norms have weights.
    pub norm_affine: bool,
    /// The LM head is the token embedding.
    pub tied: bool,
    /// Attention scores are divided by `sqrt(head_dim)`.
    pub scale_attn: bool,
    /// Attention scores of layer `i` are also divided by `i + 1`.
    pub scale_attn_by_layer: bool,
    /// Ids generation stops at.
    pub eos: Vec<u32>,
}

/// The first of `keys` that is present and not null.
fn field<'a>(v: &'a Value, keys: &[&str]) -> Option<&'a Value> {
    keys.iter().find_map(|k| v.get(k).filter(|x| !x.is_null()))
}

fn int(v: &Value, keys: &[&str], default: usize) -> Result<usize> {
    match field(v, keys) {
        None => Ok(default),
        Some(x) => x
            .as_u64()
            .map(|n| n as usize)
            .with_context(|| format!("config: {} is not a size: {x}", keys[0])),
    }
}

fn flag(v: &Value, key: &str, default: bool) -> Result<bool> {
    match field(v, &[key]) {
        None => Ok(default),
        Some(x) => x
            .as_bool()
            .with_context(|| format!("config: {key} is not a bool: {x}")),
    }
}

fn activation(v: &Value, default: &str) -> Result<Activation> {
    let name = match field(v, &["activation_function"]) {
        None => default,
        Some(x) => x.as_str().context("config: activation_function")?,
    };
    Ok(match name {
        "gelu_new" | "gelu_pytorch_tanh" | "gelu_fast" => Activation::GeluApprox,
        "gelu" => Activation::Gelu,
        "relu" => Activation::Relu,
        "silu" | "swish" => Activation::Silu,
        "tanh" => Activation::Tanh,
        other => bail!("config: unsupported activation_function {other:?}"),
    })
}

/// Token ids of an `eos_token_id` field: a number, a list, or nothing.
fn token_ids(v: &Value) -> Result<Option<Vec<u32>>> {
    let one = |x: &Value| -> Result<u32> {
        let id = x.as_u64().and_then(|n| u32::try_from(n).ok());
        id.with_context(|| format!("config: eos_token_id {x}"))
    };
    match field(v, &["eos_token_id"]) {
        None => Ok(None),
        Some(Value::Array(a)) => a.iter().map(one).collect::<Result<_>>().map(Some),
        Some(x) => Ok(Some(vec![one(x)?])),
    }
}

impl Gpt2Config {
    /// Parse a Hugging Face `config.json` (`model_type` `gpt2` or `opt`).
    /// Absent fields take the defaults of `GPT2Config` / `OPTConfig`.
    pub fn from_json(text: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(text).context("parsing config.json")?;
        for key in ["quantization_config", "pruned_heads"] {
            if let Some(x) = field(&v, &[key]) {
                let empty = x.as_object().is_some_and(|o| o.is_empty());
                ensure!(empty, "config: {key} is not supported");
            }
        }
        ensure!(
            !flag(&v, "add_cross_attention", false)?,
            "config: add_cross_attention is not supported (a decoder of an encoder-decoder pair)"
        );
        let cfg = match v.get("model_type").and_then(Value::as_str) {
            Some("gpt2") => Self::gpt2(&v)?,
            Some("opt") => Self::opt(&v)?,
            other => bail!("config: model_type {other:?} is neither \"gpt2\" nor \"opt\""),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// `config.json` of a checkpoint directory; `generation_config.json`
    /// beside it, when present, names the end tokens.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let mut cfg = Self::from_json(&text).with_context(|| path.display().to_string())?;
        let path = dir.join("generation_config.json");
        if path.is_file() {
            let v: Value = serde_json::from_str(&std::fs::read_to_string(&path)?)
                .with_context(|| format!("parsing {}", path.display()))?;
            if let Some(ids) = token_ids(&v)? {
                cfg.eos = ids;
            }
        }
        Ok(cfg)
    }

    fn gpt2(v: &Value) -> Result<Self> {
        let hidden_size = int(v, &["n_embd", "hidden_size"], 768)?;
        // reorder_and_upcast_attn only matters below f32: same result here.
        Ok(Self {
            arch: Arch::Gpt2,
            vocab_size: int(v, &["vocab_size"], 50257)?,
            max_positions: int(v, &["n_positions", "max_position_embeddings"], 1024)?,
            position_offset: 0,
            hidden_size,
            embed_dim: hidden_size,
            num_layers: int(v, &["n_layer", "num_hidden_layers"], 12)?,
            num_heads: int(v, &["n_head", "num_attention_heads"], 12)?,
            ffn_dim: int(v, &["n_inner"], 4 * hidden_size)?,
            activation: activation(v, "gelu_new")?,
            layer_norm_eps: match field(v, &["layer_norm_epsilon"]) {
                None => 1e-5,
                Some(x) => x.as_f64().context("config: layer_norm_epsilon")? as f32,
            },
            norm_before: true,
            final_norm: true,
            bias: true,
            norm_affine: true,
            tied: flag(v, "tie_word_embeddings", true)?,
            scale_attn: flag(v, "scale_attn_weights", true)?,
            scale_attn_by_layer: flag(v, "scale_attn_by_inverse_layer_idx", false)?,
            eos: token_ids(v)?.unwrap_or_else(|| vec![50256]),
        })
    }

    fn opt(v: &Value) -> Result<Self> {
        let hidden_size = int(v, &["hidden_size"], 768)?;
        let norm_before = flag(v, "do_layer_norm_before", true)?;
        Ok(Self {
            arch: Arch::Opt,
            vocab_size: int(v, &["vocab_size"], 50272)?,
            max_positions: int(v, &["max_position_embeddings"], 2048)?,
            position_offset: 2,
            hidden_size,
            embed_dim: int(v, &["word_embed_proj_dim"], hidden_size)?,
            num_layers: int(v, &["num_hidden_layers"], 12)?,
            num_heads: int(v, &["num_attention_heads"], 12)?,
            ffn_dim: int(v, &["ffn_dim"], 3072)?,
            activation: activation(v, "relu")?,
            layer_norm_eps: 1e-5,
            norm_before,
            final_norm: norm_before && !flag(v, "_remove_final_layer_norm", false)?,
            bias: flag(v, "enable_bias", true)?,
            norm_affine: flag(v, "layer_norm_elementwise_affine", true)?,
            tied: flag(v, "tie_word_embeddings", true)?,
            scale_attn: true,
            scale_attn_by_layer: false,
            eos: token_ids(v)?.unwrap_or_else(|| vec![2]),
        })
    }

    pub fn validate(&self) -> Result<()> {
        for (name, n) in [
            ("vocab_size", self.vocab_size),
            ("max positions", self.max_positions),
            ("hidden size", self.hidden_size),
            ("embedding width", self.embed_dim),
            ("layers", self.num_layers),
            ("heads", self.num_heads),
            ("ffn width", self.ffn_dim),
        ] {
            ensure!(n > 0, "config: {name} is 0");
        }
        ensure!(
            self.hidden_size.is_multiple_of(self.num_heads),
            "config: hidden size {} is not a multiple of {} heads",
            self.hidden_size,
            self.num_heads
        );
        Ok(())
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    /// Whether the embedding is projected to the hidden size and back.
    pub fn projects(&self) -> bool {
        self.embed_dim != self.hidden_size
    }

    /// Attention scores of layer `i` relative to the usual `q·k / sqrt(head_dim)`.
    pub(crate) fn score_ratio(&self, i: usize) -> f32 {
        let s = if self.scale_attn {
            1.0
        } else {
            (self.head_dim() as f64).sqrt()
        };
        let by_layer = if self.scale_attn_by_layer { i + 1 } else { 1 };
        (s / by_layer as f64) as f32
    }
}
