// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: GPL-3.0-only
//
//! Kimi-K3 configuration (`KimiK3Config` = multimodal wrapper over the
//! `KimiLinearConfig` text model + `KimiVisionConfig` ViT tower).
//!
//! The text model interleaves **KDA** (Kimi Delta Attention, a gated delta-net
//! linear attention) and **MLA** (NoPE multi-head latent attention) layers, with
//! a **LatentMoE** FFN (896 experts / 16 active / 2 shared, sigmoid noaux_tc
//! grouped-topk). `hidden_act = "situ"` — a custom gated activation.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::Path;

/// KDA / full-attention layer schedule + KDA hyper-params (`linear_attn_config`).
#[derive(Debug, Clone, Deserialize)]
pub struct LinearAttnConfig {
    /// 1-indexed layer numbers that use full MLA attention.
    #[serde(default)]
    pub full_attn_layers: Vec<usize>,
    /// 1-indexed layer numbers that use KDA linear attention.
    #[serde(default)]
    pub kda_layers: Vec<usize>,
    #[serde(default = "d_kda_head_dim")]
    pub head_dim: usize,
    #[serde(default = "d_kda_heads")]
    pub num_heads: usize,
    #[serde(default = "d_conv")]
    pub short_conv_kernel_size: usize,
    #[serde(default)]
    pub gate_lower_bound: Option<f32>,
    #[serde(default)]
    pub use_full_rank_gate: bool,
}

fn d_kda_head_dim() -> usize {
    128
}
fn d_kda_heads() -> usize {
    96
}
fn d_conv() -> usize {
    4
}

/// The KimiLinear text-decoder config (`config.json["text_config"]`).
#[derive(Debug, Clone, Deserialize)]
pub struct KimiLinearConfig {
    #[serde(default = "d_vocab")]
    pub vocab_size: usize,
    #[serde(default = "d_hidden")]
    pub hidden_size: usize,
    #[serde(default = "d_inter")]
    pub intermediate_size: usize,
    #[serde(default = "d_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "d_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "d_heads")]
    pub num_key_value_heads: usize,
    #[serde(default = "d_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "d_situ")]
    pub hidden_act: String,

    // ── MLA (NoPE) ──────────────────────────────────────────
    #[serde(default)]
    pub q_lora_rank: Option<usize>,
    #[serde(default = "d_kv_lora")]
    pub kv_lora_rank: usize,
    #[serde(default = "d_nope")]
    pub qk_nope_head_dim: usize,
    #[serde(default = "d_rope")]
    pub qk_rope_head_dim: usize,
    #[serde(default = "d_vdim")]
    pub v_head_dim: usize,
    #[serde(default)]
    pub mla_use_nope: bool,
    #[serde(default)]
    pub mla_use_output_gate: bool,

    // ── LatentMoE ───────────────────────────────────────────
    #[serde(default)]
    pub num_experts: Option<usize>,
    #[serde(default = "d_topk")]
    pub num_experts_per_token: usize,
    #[serde(default)]
    pub num_shared_experts: usize,
    #[serde(default = "d_scaling")]
    pub routed_scaling_factor: f32,
    #[serde(default = "d_true")]
    pub moe_renormalize: bool,
    #[serde(default = "d_sigmoid")]
    pub moe_router_activation_func: String,
    #[serde(default = "d_moe_inter")]
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub routed_expert_hidden_size: Option<usize>,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    #[serde(default = "d_one")]
    pub moe_layer_freq: usize,
    #[serde(default = "d_true")]
    pub use_grouped_topk: bool,
    #[serde(default = "d_one")]
    pub num_expert_group: usize,
    #[serde(default = "d_one")]
    pub topk_group: usize,
    #[serde(default = "d_noaux")]
    pub topk_method: String,
    #[serde(default)]
    pub latent_moe_use_norm: bool,

    // ── situ activation + attention residuals ───────────────
    #[serde(default)]
    pub activation_situ_beta: Option<f32>,
    #[serde(default)]
    pub activation_situ_linear_beta: Option<f32>,
    #[serde(default)]
    pub attn_res_block_size: Option<usize>,

    #[serde(default = "d_maxpos")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,

    /// KDA/full-attn schedule. Absent ⇒ every layer is full MLA.
    #[serde(default)]
    pub linear_attn_config: Option<LinearAttnConfig>,

    /// Kimi-K3.1's sparse attention: a lightning indexer on these MLA layers
    /// picks each query's top-`index_topk` keys. Absent on Kimi-K3.
    #[serde(default)]
    pub dsa_config: Option<DsaConfig>,
}

/// `dsa_config` (Kimi-K3.1, "Gated DSA"): the lightning indexer's shape and
/// which layers carry one.
#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct DsaConfig {
    /// 1-indexed layers with an indexer (every full-attention layer on K3.1).
    #[serde(alias = "layers")]
    pub dsa_layers: Vec<usize>,
    #[serde(default = "d_index_heads")]
    pub index_num_heads: usize,
    #[serde(default = "d_index_dim")]
    pub index_head_dim: usize,
    #[serde(default = "d_index_topk")]
    pub index_topk: usize,
    /// Eps of the indexer's key LayerNorm (default `rms_norm_eps`).
    #[serde(default)]
    pub index_norm_eps: Option<f32>,
    /// Layers per selection; vLLM and llama.cpp only implement 1 (every
    /// indexer layer scores its own).
    #[serde(default = "d_one")]
    pub index_topk_freq: usize,
}

fn d_index_heads() -> usize {
    64
}
fn d_index_dim() -> usize {
    128
}
fn d_index_topk() -> usize {
    2048
}

fn d_vocab() -> usize {
    163840
}
fn d_hidden() -> usize {
    7168
}
fn d_inter() -> usize {
    33792
}
fn d_layers() -> usize {
    93
}
fn d_heads() -> usize {
    96
}
fn d_eps() -> f32 {
    1e-5
}
fn d_situ() -> String {
    "situ".into()
}
fn d_kv_lora() -> usize {
    512
}
fn d_nope() -> usize {
    128
}
fn d_rope() -> usize {
    64
}
fn d_vdim() -> usize {
    128
}
fn d_topk() -> usize {
    16
}
fn d_scaling() -> f32 {
    1.0
}
fn d_true() -> bool {
    true
}
fn d_sigmoid() -> String {
    "sigmoid".into()
}
fn d_moe_inter() -> usize {
    3072
}
fn d_one() -> usize {
    1
}
fn d_noaux() -> String {
    "noaux_tc".into()
}
fn d_maxpos() -> usize {
    1_048_576
}

impl KimiLinearConfig {
    /// MLA per-head query dim = nope + rope carried dims.
    pub fn q_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    /// The indexer shape if layer `i` (0-indexed) is a DSA layer (Kimi-K3.1).
    pub fn dsa_layer(&self, i: usize) -> Option<&DsaConfig> {
        self.dsa_config
            .as_ref()
            .filter(|c| c.dsa_layers.contains(&(i + 1)) && !self.is_kda_layer(i))
    }

    /// `true` if layer `i` (0-indexed) uses KDA linear attention. The config
    /// lists layers 1-indexed, so we test `i + 1`. No `linear_attn_config`
    /// ⇒ every layer is full MLA.
    pub fn is_kda_layer(&self, i: usize) -> bool {
        self.linear_attn_config
            .as_ref()
            .is_some_and(|c| c.kda_layers.contains(&(i + 1)))
    }

    /// `true` if layer `i` uses the MoE FFN (dense for the first
    /// `first_k_dense_replace` layers).
    pub fn is_moe_layer(&self, i: usize) -> bool {
        self.num_experts.is_some() && i >= self.first_k_dense_replace
    }

    pub fn situ_beta(&self) -> f32 {
        self.activation_situ_beta.unwrap_or(1.0)
    }
    pub fn situ_linear_beta(&self) -> Option<f32> {
        self.activation_situ_linear_beta
    }

    /// The graph-builder shapes for a `[batch, seq]` input, all read off this
    /// config (KDA heads/conv from `linear_attn_config`, MLA ranks, LatentMoE
    /// widths, situ betas). The routed-expert latent width is
    /// `routed_expert_hidden_size`, falling back to `hidden_size` for a
    /// non-latent MoE.
    pub fn flow_config(&self, batch: usize, seq: usize) -> crate::flow::FlowConfig {
        let hidden = self.hidden_size;
        let eps = self.rms_norm_eps;
        let la = self.linear_attn_config.as_ref();
        let situ_beta = self.situ_beta();
        let situ_linear_beta = self.situ_linear_beta();
        crate::flow::FlowConfig {
            hidden,
            vocab: self.vocab_size,
            attn_res_block_size: self.attn_res_block_size.unwrap_or(12).max(1),
            eps,
            kda: crate::kda::KdaDims {
                hidden,
                num_heads: la.map_or(96, |c| c.num_heads),
                head_dim: la.map_or(128, |c| c.head_dim),
                conv_kernel: la.map_or(4, |c| c.short_conv_kernel_size),
                gate_lower_bound: la.and_then(|c| c.gate_lower_bound),
                eps,
                batch,
                seq,
            },
            mla: crate::mla::MlaDims {
                hidden,
                num_heads: self.num_attention_heads,
                q_lora_rank: self.q_lora_rank.unwrap_or(hidden),
                kv_lora_rank: self.kv_lora_rank,
                qk_nope_head_dim: self.qk_nope_head_dim,
                qk_rope_head_dim: self.qk_rope_head_dim,
                v_head_dim: self.v_head_dim,
                eps,
                batch,
                seq,
            },
            moe: crate::moe::MoeDims {
                hidden,
                latent: self.routed_expert_hidden_size.unwrap_or(hidden),
                moe_inter: self.moe_intermediate_size,
                num_experts: self.num_experts.unwrap_or(0),
                top_k: self.num_experts_per_token,
                num_shared: self.num_shared_experts,
                routed_scaling: self.routed_scaling_factor,
                eps,
                situ_beta,
                situ_linear_beta,
                batch,
                seq,
            },
            dense_inter: self.intermediate_size,
            situ_beta,
            situ_linear_beta,
            batch,
            seq,
        }
    }
}

/// The vision ViT tower config (`config.json["vision_config"]`).
#[derive(Debug, Clone, Deserialize)]
pub struct KimiVisionConfig {
    // Kimi-K3's `config.json` names these `vt_*` / `qkv_hidden_size` / etc.; the
    // `alias`es accept the real HF keys (without them serde silently used the
    // defaults — loading 24 not 27 blocks and the wrong head count).
    #[serde(default = "d_vis_hidden", alias = "vt_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "d_vis_layers", alias = "vt_num_hidden_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "d_vis_heads", alias = "vt_num_attention_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "d_vis_inter", alias = "vt_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "d_patch")]
    pub patch_size: usize,
    #[serde(default = "d_mm_hidden")]
    pub mm_hidden_size: usize,
    #[serde(default = "d_merge")]
    pub merge_kernel_size: Vec<usize>,
    #[serde(default = "d_eps", alias = "projector_ln_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "d_pos")]
    pub init_pos_emb_height: usize,
    #[serde(default = "d_pos")]
    pub init_pos_emb_width: usize,
    #[serde(default = "d_pos_t")]
    pub init_pos_emb_time: usize,
}

fn d_vis_hidden() -> usize {
    1024
}
fn d_vis_layers() -> usize {
    24
}
fn d_vis_heads() -> usize {
    16
}
fn d_vis_inter() -> usize {
    4096
}
fn d_patch() -> usize {
    14
}
fn d_mm_hidden() -> usize {
    1024
}
fn d_merge() -> Vec<usize> {
    vec![2, 2]
}
fn d_pos() -> usize {
    64
}
fn d_pos_t() -> usize {
    4
}

/// Top-level multimodal config.
#[derive(Debug, Clone, Deserialize)]
pub struct KimiK3Config {
    pub text_config: KimiLinearConfig,
    #[serde(default)]
    pub vision_config: Option<KimiVisionConfig>,
    #[serde(default)]
    pub media_placeholder_token_id: Option<i64>,
    #[serde(default)]
    pub bos_token_id: Option<i64>,
    #[serde(default)]
    pub eos_token_id: Option<i64>,
}

impl KimiK3Config {
    /// Load `config.json` from a model directory (or a direct file path).
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let file = if p.is_dir() {
            p.join("config.json")
        } else {
            p.to_path_buf()
        };
        let text = std::fs::read_to_string(&file)
            .with_context(|| format!("reading Kimi-K3 config {file:?}"))?;
        serde_json::from_str(&text).with_context(|| format!("parsing Kimi-K3 config {file:?}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_layer_schedule() {
        let cfg: KimiLinearConfig = serde_json::from_str(
            r#"{"num_hidden_layers":6,"first_k_dense_replace":1,"num_experts":8,
                "linear_attn_config":{"kda_layers":[1,2,3,5],"full_attn_layers":[4,6],
                "head_dim":32,"num_heads":4,"short_conv_kernel_size":4,"gate_lower_bound":-5.0,
                "use_full_rank_gate":true}}"#,
        )
        .unwrap();
        // 1-indexed schedule: layers 0,1,2,4 are KDA; 3,5 are MLA.
        assert!(cfg.is_kda_layer(0) && cfg.is_kda_layer(1) && cfg.is_kda_layer(2));
        assert!(!cfg.is_kda_layer(3) && cfg.is_kda_layer(4) && !cfg.is_kda_layer(5));
        // layer 0 dense, 1..5 MoE.
        assert!(!cfg.is_moe_layer(0) && cfg.is_moe_layer(1));
    }
}
