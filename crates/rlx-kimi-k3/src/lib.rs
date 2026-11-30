// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: GPL-3.0-only
//
//! # rlx-kimi-k3 — Kimi-K3 (Moonshot AI) for RLX
//!
//! Kimi-K3 is a multimodal MoE model whose text backbone (`KimiLinear`) interleaves
//! two attention mechanisms across its 93 layers:
//!
//! * **KDA** (Kimi Delta Attention) — a gated delta-net linear attention with a
//!   short causal conv on q/k/v, L2-normed keys, and a gated-RMSNorm output. Runs
//!   on RLX's [`rlx_ir::op::Op::GatedDeltaNet`].
//! * **MLA** (NoPE) — DeepSeek-style multi-head latent attention with **no** rotary
//!   embedding (`mla_use_nope`) and an optional sigmoid output gate.
//!
//! The FFN is a **LatentMoE**: 896 routed experts (16 active, MXFP4-packed) with a
//! shared latent up/down projection, plus 2 always-on shared experts, gated by a
//! sigmoid `noaux_tc` grouped-topk router. Activation is the custom **situ** GLU.
//!
//! Layers are stitched with **Attention Residuals** (a block-residual refreshed
//! every `attn_res_block_size` layers). A ViT vision tower + patch-merger projector
//! feed image/video embeddings into the text stream (multimodal wrapper).

pub mod common;
pub mod config;
pub mod dist;
#[cfg(feature = "cluster")]
pub mod dist_experts;
pub mod export;
pub mod flow;
pub mod inspect;
pub mod io_opt;
pub mod kda;
pub mod kda_chunk;
pub mod layer_exec;
pub mod loader;
pub mod mla;
pub mod moe;
pub mod prelude;
pub mod runner;
pub mod serve;
pub mod sizing;
pub mod source;
#[cfg(feature = "state-log")]
pub mod state_log;
pub mod synth;
pub mod tp;
pub mod train;
pub mod train_stream;
pub mod vision;
pub mod wrapper;

pub use config::{KimiK3Config, KimiLinearConfig, KimiVisionConfig, LinearAttnConfig};
