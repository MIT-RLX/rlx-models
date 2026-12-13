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

//! HF safetensors LFM3 text models (`model_type = lfm3`, `Lfm3ForCausalLM`:
//! `LiquidAI/LFM3-1.7B` and its fine-tunes), read through the llama.cpp names
//! the [`trunk`](crate::trunk) is written against.
//!
//! The two layouts carry the same values: HF's RMSNorms scale by `w` like the
//! GGUF's, its partial RoPE is the same zero-tail rotation over the whole
//! head (`Lfm3RotaryEmbedding.compute_default_rope_parameters`), and the
//! final norm is the one HF calls `embedding_norm` (applied after the last
//! layer). The only reshape is the depthwise convolution's unit middle axis,
//! `[C, 1, K]` → `[C, K]`.

use anyhow::{Context, Result, anyhow, bail};
use rlx_core::SafetensorsMmapLoader;
use rlx_core::weight_loader::WeightLoader;
use serde_json::Value;
use std::path::Path;

use crate::trunk::{LM_NAMES, Mixer, Rope, TrunkSpec};

/// An HF LFM3 text model's trunk and the facts around it.
#[derive(Debug, Clone)]
pub struct HfLfm3Config {
    pub spec: TrunkSpec,
    pub vocab_size: usize,
    /// `lm_head` is the embedding table (no `lm_head.weight` stored).
    pub tied: bool,
    pub eos: Vec<u32>,
    pub pad: Option<u32>,
}

impl HfLfm3Config {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).with_context(|| format!("reading {path:?}"))?;
        Self::from_json(&text)
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(text)?;
        if v["model_type"].as_str() != Some("lfm3") {
            bail!("lfm3: model_type is {}, expected \"lfm3\"", v["model_type"]);
        }
        let u = |k: &str| -> Result<usize> {
            v[k].as_u64()
                .map(|n| n as usize)
                .ok_or_else(|| anyhow!("lfm3: config.json lacks {k}"))
        };
        let hidden = u("hidden_size")?;
        let heads = u("num_attention_heads")?;
        let types: Vec<&str> = v["layer_types"]
            .as_array()
            .ok_or_else(|| anyhow!("lfm3: config.json lacks layer_types"))?
            .iter()
            .map(|t| t.as_str().unwrap_or(""))
            .collect();
        if types.len() != u("num_hidden_layers")? {
            bail!(
                "lfm3: {} layer_types for {} layers",
                types.len(),
                u("num_hidden_layers")?
            );
        }
        let window = u("sliding_window")?;
        let layers = types
            .iter()
            .map(|t| match *t {
                "conv" => Ok(Mixer::Conv),
                "full_attention" => Ok(Mixer::Attn {
                    rope: 0,
                    window: None,
                }),
                "sliding_attention" => Ok(Mixer::Attn {
                    rope: 1,
                    window: Some(window),
                }),
                other => bail!("lfm3: unknown layer type {other:?}"),
            })
            .collect::<Result<Vec<_>>>()?;
        let rope = |kind: &str| -> Result<Rope> {
            let p = &v["rope_parameters"][kind];
            if p["rope_type"].as_str().is_some_and(|t| t != "default") {
                bail!("lfm3: {kind} rope_type {} is not supported", p["rope_type"]);
            }
            Ok(Rope {
                theta: p["rope_theta"]
                    .as_f64()
                    .ok_or_else(|| anyhow!("lfm3: rope_parameters.{kind} lacks rope_theta"))?,
                partial: p["partial_rotary_factor"].as_f64().unwrap_or(1.0),
            })
        };
        let ids = |k: &str| -> Vec<u32> {
            match &v[k] {
                Value::Number(n) => n.as_u64().map(|n| vec![n as u32]).unwrap_or_default(),
                Value::Array(a) => a
                    .iter()
                    .filter_map(|n| n.as_u64())
                    .map(|n| n as u32)
                    .collect(),
                _ => Vec::new(),
            }
        };
        let spec = TrunkSpec {
            prefix: "blk.".into(),
            final_norm: "output_norm.weight".into(),
            names: LM_NAMES,
            hidden,
            heads,
            kv_heads: u("num_key_value_heads")?,
            head_dim: v["head_dim"]
                .as_u64()
                .map_or(hidden / heads, |n| n as usize),
            conv_kernel: u("conv_L_cache")?,
            eps: v["norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            layers,
            ropes: vec![rope("full_attention")?, rope("sliding_attention")?],
            causal: true,
            gate: true,
            sandwich: v["use_sandwich_norm"].as_bool().unwrap_or(false),
        };
        Ok(Self {
            spec,
            vocab_size: u("vocab_size")?,
            tied: v["tie_word_embeddings"].as_bool().unwrap_or(true),
            eos: ids("eos_token_id"),
            pad: ids("pad_token_id").first().copied(),
        })
    }
}

/// The HF name of llama.cpp `lfm3` tensor `key`, and whether it is the
/// depthwise convolution (stored `[C, 1, K]`).
pub fn hf_name(key: &str) -> Option<(String, bool)> {
    let global = match key {
        "token_embd.weight" => Some("model.embed_tokens.weight"),
        "output.weight" => Some("lm_head.weight"),
        "output_norm.weight" => Some("model.embedding_norm.weight"),
        _ => None,
    };
    if let Some(g) = global {
        return Some((g.into(), false));
    }
    let rest = key.strip_prefix("blk.")?;
    let (i, tail) = rest.split_once('.')?;
    let i: usize = i.parse().ok()?;
    let hf = match tail.strip_suffix(".weight")? {
        "attn_norm" => "operator_norm",
        "ffn_norm" => "ffn_norm",
        "post_attention_norm" => "post_operator_norm",
        "post_ffw_norm" => "post_ffn_norm",
        "shortconv.conv" => "conv.conv",
        "shortconv.in_proj" => "conv.in_proj",
        "shortconv.out_proj" => "conv.out_proj",
        "attn_q" => "self_attn.q_proj",
        "attn_k" => "self_attn.k_proj",
        "attn_v" => "self_attn.v_proj",
        "attn_q_norm" => "self_attn.q_norm",
        "attn_k_norm" => "self_attn.k_norm",
        "attn_gate" => "self_attn.gate_proj",
        "attn_output" => "self_attn.o_proj",
        "ffn_gate" => "feed_forward.w1",
        "ffn_up" => "feed_forward.w3",
        "ffn_down" => "feed_forward.w2",
        _ => return None,
    };
    Some((
        format!("model.layers.{i}.{hf}.weight"),
        tail == "shortconv.conv.weight",
    ))
}

/// [`WeightLoader`] over an HF LFM3 directory answering llama.cpp names.
pub struct HfLfm3Loader {
    inner: SafetensorsMmapLoader,
}

impl HfLfm3Loader {
    pub fn open(dir: &Path) -> Result<Self> {
        Ok(Self {
            inner: SafetensorsMmapLoader::open(dir)?,
        })
    }

    fn name(key: &str) -> Result<(String, bool)> {
        hf_name(key).ok_or_else(|| anyhow!("lfm3: no HF tensor for {key}"))
    }
}

impl WeightLoader for HfLfm3Loader {
    fn format_id(&self) -> &'static str {
        "safetensors"
    }

    fn len(&self) -> usize {
        self.inner.len()
    }

    fn take(&mut self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let (hf, conv) = Self::name(key)?;
        let (d, s) = self.inner.take(&hf)?;
        Ok(match (conv, &s[..]) {
            (true, [c, 1, k]) => (d, vec![*c, *k]),
            (true, _) => bail!("lfm3: {hf} has shape {s:?}, expected [C, 1, K]"),
            (false, _) => (d, s),
        })
    }

    fn take_transposed(&mut self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let (hf, _) = Self::name(key)?;
        self.inner.take_transposed(&hf)
    }

    fn stored_dtype(&self, key: &str) -> Option<rlx_ir::DType> {
        self.inner.stored_dtype(&hf_name(key)?.0)
    }

    fn remaining_keys(&self) -> Vec<String> {
        self.inner.remaining_keys()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_trunk_tensor_has_an_hf_name() {
        for t in [
            "attn_norm",
            "ffn_norm",
            "post_attention_norm",
            "post_ffw_norm",
            "shortconv.conv",
            "shortconv.in_proj",
            "shortconv.out_proj",
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_q_norm",
            "attn_k_norm",
            "attn_gate",
            "attn_output",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
        ] {
            assert!(hf_name(&format!("blk.3.{t}.weight")).is_some(), "{t}");
        }
        assert_eq!(
            hf_name("blk.0.shortconv.conv.weight"),
            Some(("model.layers.0.conv.conv.weight".into(), true))
        );
        assert!(hf_name("blk.0.unknown.weight").is_none());
    }
}
