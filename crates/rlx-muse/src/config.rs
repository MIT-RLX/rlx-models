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

//! Text-model configuration, from `config.json` or GGUF metadata.

use anyhow::{Context, Result, anyhow, bail};
use rlx_gguf::{GgufFile, MetaValue};
use serde_json::Value;
use std::path::Path;

/// Which Muse release a checkpoint belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// Dense 30B (1.0 and 1.5): four norms a layer, plain residuals.
    Glimmer,
    /// 816B-A42B mixture of experts: gated residuals, experts in a latent space.
    Spark,
}

/// Special tokens shared by every published Muse checkpoint.
pub const BOS: u32 = 200000;
pub const IMAGE_TOKEN: u32 = 200092;
pub const VIDEO_TOKEN: u32 = 200091;
pub const AUDIO_TOKEN: u32 = 200038;

/// The routed-expert half of [`Family::Spark`].
#[derive(Debug, Clone, PartialEq)]
pub struct MoeConfig {
    pub experts: usize,
    pub top_k: usize,
    /// Width the experts work in.
    pub latent: usize,
    pub inter: usize,
    pub route_scale: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MuseConfig {
    pub family: Family,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Dense SwiGLU width (unused by [`Family::Spark`]).
    pub inter: usize,
    pub vocab: usize,
    pub context: usize,
    pub eps: f32,
    pub post_eps: f32,
    pub window: usize,
    /// Per layer: sliding-window attention (else global).
    pub swa: Vec<bool>,
    /// Per layer: rotary positions (the global layers have none).
    pub rope: Vec<bool>,
    pub theta: f64,
    /// Scale of the normalized queries (HF; a GGUF folds it into `attn_q_norm`).
    pub qk_scale: f32,
    /// Factor on the logits, before the soft cap.
    pub logit_scale: f32,
    pub logit_softcap: f32,
    /// Temperature of the residual gates (HF; a GGUF stores the resolved factors).
    pub gate_temperature: f32,
    pub moe: Option<MoeConfig>,
    pub eos: Vec<u32>,
    pub image_token: u32,
    pub video_token: u32,
    pub audio_token: u32,
}

fn bools(v: &MetaValue) -> Option<Vec<bool>> {
    let MetaValue::Array(items) = v else {
        return None;
    };
    items
        .iter()
        .map(|x| match x {
            MetaValue::Bool(b) => Some(*b),
            other => other.as_u32().map(|n| n != 0),
        })
        .collect()
}

impl MuseConfig {
    /// `true` when `model_type` names a Muse checkpoint.
    pub fn is_hf_model_type(t: &str) -> bool {
        matches!(
            t,
            "muse_glimmer" | "muse_glimmer_text" | "muse_spark" | "muse_spark_text"
        )
    }

    pub fn from_json_path(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let s = std::fs::read_to_string(path)
            .with_context(|| format!("muse: reading {}", path.display()))?;
        Self::from_json(&serde_json::from_str(&s)?)
    }

    pub fn from_json(root: &Value) -> Result<Self> {
        let c = root.get("text_config").unwrap_or(root);
        let mt = root
            .get("model_type")
            .or_else(|| c.get("model_type"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let family = match mt {
            "muse_glimmer" | "muse_glimmer_text" => Family::Glimmer,
            "muse_spark" | "muse_spark_text" => Family::Spark,
            other => bail!("muse: model_type `{other}` is not a Muse model"),
        };
        let u = |k: &str| -> Result<usize> {
            c.get(k)
                .and_then(Value::as_u64)
                .map(|x| x as usize)
                .ok_or_else(|| anyhow!("muse: config has no `{k}`"))
        };
        let f = |k: &str| -> Result<f64> {
            c.get(k)
                .and_then(Value::as_f64)
                .ok_or_else(|| anyhow!("muse: config has no `{k}`"))
        };
        let layers = u("num_hidden_layers")?;
        let types = c
            .get("layer_types")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow!("muse: config has no `layer_types`"))?;
        let swa = types
            .iter()
            .map(|t| match t.as_str() {
                Some("sliding_attention") => Ok(true),
                Some("full_attention") => Ok(false),
                other => bail!("muse: layer type {other:?}"),
            })
            .collect::<Result<Vec<bool>>>()?;
        // `layer_rope_theta[i] == 0` turns the rotation of layer i off.
        let base = c
            .pointer("/rope_parameters/rope_theta")
            .and_then(Value::as_f64);
        let thetas: Vec<f64> = match c.get("layer_rope_theta").and_then(Value::as_array) {
            Some(a) => a
                .iter()
                .map(|x| x.as_f64().ok_or_else(|| anyhow!("muse: layer_rope_theta")))
                .collect::<Result<_>>()?,
            None => {
                let b = base.ok_or_else(|| anyhow!("muse: config has no RoPE base"))?;
                swa.iter().map(|&s| if s { b } else { 0.0 }).collect()
            }
        };
        let theta = thetas
            .iter()
            .copied()
            .find(|&t| t != 0.0)
            .or(base)
            .unwrap_or(500_000.0);
        if thetas.iter().any(|&t| t != 0.0 && t != theta) {
            bail!("muse: layers rotate with different RoPE bases");
        }
        let moe = match family {
            Family::Glimmer => None,
            Family::Spark => {
                if c.get("num_shared_experts")
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
                    != 0
                {
                    bail!("muse: shared experts are not supported (no release has any)");
                }
                if let Some(t) = c.get("mlp_layer_types").and_then(Value::as_array)
                    && t.iter().any(|x| x.as_str() != Some("sparse"))
                {
                    bail!("muse: dense feed-forward layers in Muse Spark are not supported");
                }
                Some(MoeConfig {
                    experts: u("num_local_experts")?,
                    top_k: u("num_experts_per_tok")?,
                    latent: u("moe_hidden_size")?,
                    inter: u("moe_intermediate_size")?,
                    route_scale: f("routed_scaling_factor").unwrap_or(1.0) as f32,
                })
            }
        };
        let eos = match c.get("eos_token_id") {
            Some(Value::Array(a)) => a
                .iter()
                .filter_map(|x| x.as_u64())
                .map(|x| x as u32)
                .collect(),
            Some(v) => v.as_u64().map(|x| x as u32).into_iter().collect(),
            None => Vec::new(),
        };
        let tok = |k: &str, d: u32| root.get(k).and_then(Value::as_u64).map_or(d, |x| x as u32);
        let cfg = Self {
            family,
            hidden: u("hidden_size")?,
            layers,
            heads: u("num_attention_heads")?,
            kv_heads: u("num_key_value_heads")?,
            head_dim: u("head_dim")?,
            inter: u("intermediate_size").unwrap_or(0),
            vocab: u("vocab_size")?,
            context: u("max_position_embeddings")?,
            eps: f("rms_norm_eps")? as f32,
            post_eps: f("post_norm_eps")? as f32,
            window: u("sliding_window")?,
            rope: thetas.iter().map(|&t| t != 0.0).collect(),
            swa,
            theta,
            qk_scale: f("qk_scale_factor")? as f32,
            logit_scale: f("output_multiplier")? as f32,
            logit_softcap: f("final_logit_softcapping").unwrap_or(0.0) as f32,
            gate_temperature: f("residual_gate_temperature").unwrap_or(1.0) as f32,
            moe,
            eos: with_turn_end(eos),
            image_token: tok("image_token_id", IMAGE_TOKEN),
            video_token: tok("video_token_id", VIDEO_TOKEN),
            audio_token: tok("audio_token_id", AUDIO_TOKEN),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_gguf(file: &GgufFile) -> Result<Self> {
        let arch = file
            .metadata
            .get("general.architecture")
            .and_then(MetaValue::as_str)
            .unwrap_or("");
        let family = match arch {
            "muse-glimmer" => Family::Glimmer,
            "muse-spark" => Family::Spark,
            other => bail!("muse: GGUF architecture `{other}` is not a Muse model"),
        };
        let get = |k: &str| file.metadata.get(&format!("{arch}.{k}"));
        let u = |k: &str| -> Result<usize> {
            get(k)
                .and_then(MetaValue::as_u32)
                .map(|x| x as usize)
                .ok_or_else(|| anyhow!("muse: GGUF has no `{arch}.{k}`"))
        };
        let fo = |k: &str| match get(k) {
            Some(MetaValue::F32(x)) => Some(*x),
            _ => None,
        };
        let f = |k: &str| fo(k).ok_or_else(|| anyhow!("muse: GGUF has no `{arch}.{k}`"));
        let layers = u("block_count")?;
        let key = "attention.sliding_window_pattern";
        let v = get(key).ok_or_else(|| anyhow!("muse: GGUF has no `{arch}.{key}`"))?;
        let swa = match (bools(v), v.as_u32()) {
            (Some(b), _) => b,
            // Early Glimmer conversions store the period.
            (None, Some(p)) if p > 1 => (0..layers as u32).map(|i| i % p < p - 1).collect(),
            _ => bail!("muse: unreadable `{arch}.{key}`"),
        };
        let theta = f("rope.freq_base")? as f64;
        if let Some(s) = fo("rope.freq_base_swa")
            && s as f64 != theta
        {
            bail!("muse: sliding layers rotate with base {s}, the file's base is {theta}");
        }
        let moe = match family {
            Family::Glimmer => None,
            Family::Spark => {
                // 2 = sigmoid (llama.cpp `llama_expert_gating_func_type`).
                if u("expert_gating_func")? != 2 {
                    bail!("muse: Muse Spark routes with sigmoid scores; the file says otherwise");
                }
                Some(MoeConfig {
                    experts: u("expert_count")?,
                    top_k: u("expert_used_count")?,
                    latent: u("moe_latent_size")?,
                    inter: u("expert_feed_forward_length")?,
                    route_scale: fo("expert_weights_scale").unwrap_or(1.0),
                })
            }
        };
        let tok = |k: &str| {
            file.metadata
                .get(&format!("tokenizer.ggml.{k}"))
                .and_then(MetaValue::as_u32)
        };
        let vocab = match (u("vocab_size"), file.metadata.get("tokenizer.ggml.tokens")) {
            (Ok(v), _) => v,
            (_, Some(MetaValue::Array(t))) => t.len(),
            _ => file
                .get("token_embd.weight")
                .and_then(|t| t.shape.last().copied())
                .ok_or_else(|| anyhow!("muse: GGUF says no vocabulary size"))?,
        };
        let cfg = Self {
            family,
            hidden: u("embedding_length")?,
            layers,
            heads: u("attention.head_count")?,
            kv_heads: u("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?,
            inter: u("feed_forward_length").unwrap_or(0),
            vocab,
            context: u("context_length")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            post_eps: fo("post_norm_epsilon").unwrap_or(1e-8),
            window: u("attention.sliding_window")?,
            rope: swa.clone(),
            swa,
            theta,
            qk_scale: 1.0,
            logit_scale: f("logit_scale")?,
            logit_softcap: fo("final_logit_softcapping").unwrap_or(0.0),
            gate_temperature: 1.0,
            moe,
            eos: with_turn_end(
                [tok("eos_token_id"), tok("eot_token_id")]
                    .into_iter()
                    .flatten()
                    .collect(),
            ),
            image_token: IMAGE_TOKEN,
            video_token: VIDEO_TOKEN,
            audio_token: AUDIO_TOKEN,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.swa.len() != self.layers || self.rope.len() != self.layers {
            bail!(
                "muse: {} attention kinds and {} RoPE flags for {} layers",
                self.swa.len(),
                self.rope.len(),
                self.layers
            );
        }
        if self.hidden == 0 || self.head_dim == 0 || !self.head_dim.is_multiple_of(2) {
            bail!("muse: head_dim {} must be even", self.head_dim);
        }
        if self.kv_heads == 0 || !self.heads.is_multiple_of(self.kv_heads) {
            bail!("muse: {} heads over {} KV heads", self.heads, self.kv_heads);
        }
        if self.window == 0 {
            bail!("muse: empty sliding window");
        }
        if let Some(m) = &self.moe
            && (m.top_k == 0 || m.top_k > m.experts)
        {
            bail!("muse: top-{} of {} experts", m.top_k, m.experts);
        }
        if (self.family == Family::Spark) != self.moe.is_some() {
            bail!("muse: {:?} with the wrong feed-forward kind", self.family);
        }
        Ok(())
    }

    /// Whether `id` stands for one row of an encoder's output.
    pub fn is_media(&self, id: u32) -> bool {
        [self.image_token, self.video_token, self.audio_token].contains(&id)
    }

    pub fn is_spark(&self) -> bool {
        self.family == Family::Spark
    }

    /// Every canonical (GGUF) tensor of the text model with its row-major shape.
    pub fn expected_tensors(&self) -> Vec<(String, Vec<usize>)> {
        let (d, v) = (self.hidden, self.vocab);
        let (hw, kw) = (self.heads * self.head_dim, self.kv_heads * self.head_dim);
        let mut out = vec![
            ("token_embd.weight".to_string(), vec![v, d]),
            ("output_norm.weight".to_string(), vec![d]),
            ("output.weight".to_string(), vec![v, d]),
        ];
        for l in 0..self.layers {
            let mut p = |s: &str, sh: Vec<usize>| out.push((format!("blk.{l}.{s}"), sh));
            p("attn_norm.weight", vec![d]);
            p("attn_q.weight", vec![hw, d]);
            p("attn_k.weight", vec![kw, d]);
            p("attn_v.weight", vec![kw, d]);
            p("attn_gate.weight", vec![hw, d]);
            p("attn_output.weight", vec![d, hw]);
            p("attn_q_norm.weight", vec![self.head_dim]);
            p("attn_k_norm.weight", vec![self.head_dim]);
            p("ffn_norm.weight", vec![d]);
            p("post_ffw_norm.weight", vec![d]);
            match &self.moe {
                None => {
                    p("post_attention_norm.weight", vec![d]);
                    p("ffn_gate.weight", vec![self.inter, d]);
                    p("ffn_up.weight", vec![self.inter, d]);
                    p("ffn_down.weight", vec![d, self.inter]);
                }
                Some(m) => {
                    for s in [
                        "attn_resid_alpha",
                        "attn_resid_beta",
                        "ffn_resid_alpha",
                        "ffn_resid_beta",
                    ] {
                        p(&format!("{s}.weight"), vec![d]);
                    }
                    p("ffn_gate_inp.weight", vec![m.experts, d]);
                    p("exp_probs_b.bias", vec![m.experts]);
                    p("ffn_latent_down.weight", vec![m.latent, d]);
                    p("ffn_latent_up.weight", vec![d, m.latent]);
                    p("ffn_pre_exp_norm.weight", vec![m.latent]);
                    p("ffn_post_exp_norm.weight", vec![m.latent]);
                    p("ffn_gate_exps.weight", vec![m.experts, m.inter, m.latent]);
                    p("ffn_up_exps.weight", vec![m.experts, m.inter, m.latent]);
                    p("ffn_down_exps.weight", vec![m.experts, m.latent, m.inter]);
                }
            }
        }
        out
    }
}

/// `config.json` lists only `<|end_of_text|>`; a chat turn ends with `<|eot|>`
/// (`generation_config.json`).
fn with_turn_end(mut eos: Vec<u32>) -> Vec<u32> {
    const END_OF_TEXT: u32 = 200001;
    const EOT: u32 = 200008;
    if eos.contains(&END_OF_TEXT) && !eos.contains(&EOT) {
        eos.push(EOT);
    }
    eos.dedup();
    eos
}
