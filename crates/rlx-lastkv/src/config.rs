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

//! `custom_recurrent_marin_akv254_reusekv` — the released LastKV config.
//!
//! The checkpoint's `config.json` is a `LlamaConfig` plus the chunk-recurrence
//! fields. The Llama half (dims, `rope_theta`, the Llama-3 `rope_scaling`) is
//! read into [`Llama32Config`] so the RoPE frequencies come from the same code
//! as every other Llama-3 port; the rest is validated here exactly as the
//! reference `CustomRecurrentMarinAKV254ReuseKVConfig.__init__` does, so a
//! checkpoint this port cannot run is refused rather than run differently.

use anyhow::{Context, Result, bail};
use rlx_llama32::Llama32Config;
use serde_json::Value;
use std::path::Path;

/// HF `model_type` of the released checkpoints.
pub const MODEL_TYPE: &str = "custom_recurrent_marin_akv254_reusekv";
/// HF `architectures[0]` of the released checkpoints.
pub const ARCHITECTURE: &str = "CustomRecurrentMarinAKV254ReuseKVForCausalLM";

/// A validated LastKV language-model config.
#[derive(Debug, Clone)]
pub struct LastKvConfig {
    /// The Llama-shaped half: dims, norms, RoPE.
    pub base: Llama32Config,
    /// Tokens per recurrence chunk (1024 in the release).
    pub chunk_size: usize,
    /// Apply RoPE to q/k (`use_nope = false`).
    pub use_rope: bool,
    /// Per-head RMSNorm on q and k **after** RoPE.
    pub use_qk_norm: bool,
    /// Learned per-(layer, kv-head) scale on incoming deep values.
    pub deep_kv_rescale: bool,
}

impl LastKvConfig {
    /// Parse and validate a HF `config.json` file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {path:?}"))?;
        Self::from_hf_json(&text)
    }

    /// Parse and validate HF `config.json` text.
    pub fn from_hf_json(text: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(text).context("lastkv: config.json is not JSON")?;
        let base: Llama32Config = rlx_core::config::from_hf_json(text)?;
        Self::from_parts(base, &v)
    }

    /// Validate the recurrence fields of `v` against `base`.
    pub fn from_parts(base: Llama32Config, v: &Value) -> Result<Self> {
        if let Some(mt) = v.get("model_type").and_then(Value::as_str)
            && mt != MODEL_TYPE
        {
            bail!("lastkv: model_type `{mt}` is not `{MODEL_TYPE}`");
        }
        let get_bool = |k: &str, d: bool| v.get(k).and_then(Value::as_bool).unwrap_or(d);
        let chunk_size =
            match v.get("chunk_size") {
                None => 1024,
                Some(c) => c.as_u64().filter(|&c| c >= 1).ok_or_else(|| {
                    anyhow::anyhow!("lastkv: chunk_size must be a positive integer")
                })? as usize,
            };
        let layers = base.num_hidden_layers;
        // `v_gap >= num_layers - 1` means every layer reads the *final* layer's
        // KV. Smaller gaps are a different model (deep KV from a middle layer).
        match v.get("v_gap") {
            Some(Value::Null) => bail!("lastkv: v_gap = null is not a final-layer KV model"),
            Some(g) => {
                let g = g
                    .as_i64()
                    .ok_or_else(|| anyhow::anyhow!("lastkv: v_gap must be an integer"))?;
                if g < layers as i64 - 1 {
                    bail!(
                        "lastkv: v_gap = {g} < num_hidden_layers - 1 = {} — only \
                         final-layer KV reuse is implemented",
                        layers - 1
                    );
                }
            }
            None => {} // reference default 95
        }
        let mode = v
            .get("deep_rescale_mode")
            .and_then(Value::as_str)
            .unwrap_or("v");
        if mode != "v" || get_bool("deep_scale_frozen", false) {
            bail!("lastkv: the released checkpoints use a learnable deep_rescale_mode = \"v\"");
        }
        if let Some(m) = v.get("akv254_kv_mode").and_then(Value::as_str)
            && m != "reusekv"
        {
            bail!("lastkv: akv254_kv_mode `{m}` is not `reusekv`");
        }
        if base.num_key_value_heads == 0
            || !base
                .num_attention_heads
                .is_multiple_of(base.num_key_value_heads)
        {
            bail!("lastkv: num_attention_heads must be divisible by num_key_value_heads");
        }
        if base.attention_bias || get_bool("mlp_bias", false) {
            bail!("lastkv: attention/MLP biases are not part of the released architecture");
        }
        if base.hidden_act != "silu" {
            bail!("lastkv: hidden_act `{}` is not silu", base.hidden_act);
        }
        Ok(Self {
            base,
            chunk_size,
            use_rope: !get_bool("use_nope", false),
            use_qk_norm: get_bool("use_qk_norm", true),
            deep_kv_rescale: get_bool("deep_kv_rescale", true),
        })
    }

    pub fn layers(&self) -> usize {
        self.base.num_hidden_layers
    }
    pub fn hidden(&self) -> usize {
        self.base.hidden_size
    }
    pub fn head_dim(&self) -> usize {
        self.base.head_dim()
    }
    pub fn heads(&self) -> usize {
        self.base.num_attention_heads
    }
    pub fn kv_heads(&self) -> usize {
        self.base.num_key_value_heads
    }
    /// Width of one packed K (or V) row: `kv_heads · head_dim`.
    pub fn kv_width(&self) -> usize {
        self.kv_heads() * self.head_dim()
    }
    pub fn vocab(&self) -> usize {
        self.base.vocab_size
    }
    pub fn eps(&self) -> f32 {
        self.base.rms_norm_eps as f32
    }

    /// RoPE inverse frequencies (Llama-3 scaling when the config has it).
    pub fn inv_freq(&self) -> Vec<f64> {
        rlx_llama32::rope::llama3_inv_freq(&self.base)
    }

    /// Weight name of the LM head (the embedding when tied).
    pub fn lm_head_key(&self) -> &'static str {
        if self.base.tie_word_embeddings {
            EMBED_KEY
        } else {
            "lm_head.weight"
        }
    }

    /// Every tensor name a checkpoint of this config must contain — and, since
    /// loading is strict, the only ones it may contain.
    pub fn tensor_names(&self) -> Vec<String> {
        let mut names = vec![EMBED_KEY.to_string(), "model.norm.weight".to_string()];
        if !self.base.tie_word_embeddings {
            names.push("lm_head.weight".to_string());
        }
        for l in 0..self.layers() {
            let p = format!("model.layers.{l}");
            for s in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
                "self_attn.prev_chunk_alphas",
            ] {
                names.push(format!("{p}.{s}"));
            }
            if self.use_qk_norm {
                names.push(format!("{p}.self_attn.q_norm.weight"));
                names.push(format!("{p}.self_attn.k_norm.weight"));
            }
            if self.deep_kv_rescale {
                names.push(format!("{p}.self_attn.deep_v_scale"));
            }
        }
        names
    }
}

/// HF token-embedding tensor name.
pub const EMBED_KEY: &str = "model.embed_tokens.weight";
