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

//! Qwen3 graph builder — packed weights and legacy probes.
//!
//! Prefill and decode graphs are assembled via [`crate::flow::Qwen3Flow`]
//! (native `ModelFlow`). This module retains the packed-weight prefill
//! entry point, which now delegates to the family-generic
//! [`rlx_core::build_standard_decoder_packed`] (Qwen3 is one member of the
//! standard causal-decoder family it covers).

use crate::config::Qwen3Config;
use anyhow::Result;
use rlx_core::weight_loader::WeightLoader;
use rlx_core::{DecoderSpec, RopeScaling};
use rlx_ir::op::MaskKind;
use rlx_ir::*;
use std::collections::HashMap;

/// Build a Qwen3 causal-LM IR graph.
///
/// When `with_lm_head` is `false`, the output is the post-norm hidden
/// state `[batch, seq, hidden_size]` (useful for embedding-style
/// pooling or for inserting a custom head). When `true`, the output is
/// logits `[batch, seq, vocab_size]`.
///
/// When `with_kv_outputs` is `true`, each layer's post-RoPE K and post-projection
/// V tensors (both shape `[batch, seq, kv_proj_dim]`, pre-GQA-repeat) are appended
/// to the graph outputs in order `[main, k_0, v_0, k_1, v_1, ..., k_{N-1}, v_{N-1}]`.
/// Used to seed the KV cache for decode mode.
///
/// Tied embeddings (`cfg.tie_word_embeddings = true`) are handled by
/// reusing the `model.embed_tokens.weight` parameter node via a
/// graph-level transpose — no data duplication, one extra `Transpose`
/// op per model.
pub fn build_qwen3_graph_sized(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    batch: usize,
    seq: usize,
    with_lm_head: bool,
    with_kv_outputs: bool,
) -> Result<(Graph, HashMap<String, Vec<f32>>)> {
    let opts = crate::flow::Qwen3PrefillOpts {
        batch,
        seq,
        with_lm_head,
        with_kv_outputs,
        with_qk_outputs: false,
        last_logits_only: false,
        last_token_from_input: false,
        packed: false,
        profile: None,
        rope_cos: None,
        rope_sin: None,
    };
    rlx_core::flow_util::graph_from_built(crate::flow::build_qwen3_prefill_built(
        cfg, weights, &opts,
    )?)
}

pub fn build_qwen3_graph_sized_last_logits(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    batch: usize,
    seq: usize,
    with_kv_outputs: bool,
) -> Result<(Graph, HashMap<String, Vec<f32>>)> {
    build_qwen3_graph_sized_last_logits_with(cfg, weights, batch, seq, with_kv_outputs, false)
}

/// Like [`build_qwen3_graph_sized_last_logits`], but `last_token_from_input`
/// declares a `last_token_idx` input and gathers *that* row instead of `seq - 1`.
///
/// This is what makes one compiled prefill graph reusable across prompt lengths:
/// right-pad the ids up to `seq` and point `last_token_idx` at the real final
/// position. Under causal masking the pad columns cannot influence any earlier
/// row, so the gathered logits — and the KV rows below `last_token_idx` — are
/// identical to an exactly-sized run. The caller is responsible for trimming the
/// pad rows off the exported KV.
pub fn build_qwen3_graph_sized_last_logits_with(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    batch: usize,
    seq: usize,
    with_kv_outputs: bool,
    last_token_from_input: bool,
) -> Result<(Graph, HashMap<String, Vec<f32>>)> {
    let opts = crate::flow::Qwen3PrefillOpts {
        batch,
        seq,
        with_lm_head: true,
        with_kv_outputs,
        with_qk_outputs: false,
        last_logits_only: true,
        last_token_from_input,
        packed: false,
        profile: None,
        rope_cos: None,
        rope_sin: None,
    };
    rlx_core::flow_util::graph_from_built(crate::flow::build_qwen3_prefill_built(
        cfg, weights, &opts,
    )?)
}

/// **Native packed** prefill-seed graph **with its packed parts**: last-position
/// logits + per-layer K/V side outputs, with the linear projections lowered to
/// `Op::DequantMatMul` straight from the GGUF (weights stay packed). Returns the
/// triple `(graph, f32_params, packed_params)` — the U8 K-quant blobs bind via
/// `set_param_typed`. Seeds a native-packed decode with no F32 weight residency.
#[allow(clippy::type_complexity)]
pub fn build_qwen3_graph_sized_last_logits_packed(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    batch: usize,
    seq: usize,
    with_kv_outputs: bool,
) -> Result<(Graph, HashMap<String, Vec<f32>>, Vec<(String, Vec<u8>)>)> {
    build_qwen3_graph_sized_last_logits_packed_ext(cfg, weights, batch, seq, with_kv_outputs, false)
}

/// [`build_qwen3_graph_sized_last_logits_packed`] that, with `host_embed`,
/// takes an `inputs_embeds` `[batch, seq, hidden]` input instead of holding
/// the token-embedding table (see `HostEmbed` in the generator).
pub fn build_qwen3_graph_sized_last_logits_packed_ext(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    batch: usize,
    seq: usize,
    with_kv_outputs: bool,
    host_embed: bool,
) -> Result<(Graph, HashMap<String, Vec<f32>>, Vec<(String, Vec<u8>)>)> {
    build_qwen3_graph_sized_last_logits_packed_dyn(
        cfg,
        weights,
        batch,
        seq,
        with_kv_outputs,
        host_embed,
        false,
    )
}

/// [`build_qwen3_graph_sized_last_logits_packed_ext`] that can read the
/// last real position from a `last_token_idx` input, so one graph compiled
/// at a bucketed length serves every shorter, end-padded prompt.
pub fn build_qwen3_graph_sized_last_logits_packed_dyn(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    batch: usize,
    seq: usize,
    with_kv_outputs: bool,
    host_embed: bool,
    last_token_from_input: bool,
) -> Result<(Graph, HashMap<String, Vec<f32>>, Vec<(String, Vec<u8>)>)> {
    let opts = crate::flow::Qwen3PrefillOpts {
        batch,
        seq,
        with_lm_head: true,
        with_kv_outputs,
        with_qk_outputs: false,
        last_logits_only: true,
        last_token_from_input,
        packed: true,
        profile: None,
        rope_cos: None,
        rope_sin: None,
    };
    let mut built = crate::flow::build_qwen3_prefill_built_with(cfg, weights, &opts, host_embed)?;
    let packed_params: Vec<(String, Vec<u8>)> = std::mem::take(&mut built.typed_params)
        .into_iter()
        .map(|(name, bytes, _dtype)| (name, bytes))
        .collect();
    let (graph, params) = rlx_core::flow_util::graph_from_built(built)?;
    Ok((graph, params, packed_params))
}

/// Layer `layer`'s attention mask: a sliding window when the model enables one
/// and the layer is past `max_window_layers`, else full causal. `Op::Attention` lowers
/// `SlidingWindow` on CPU/Metal/MLX; a `window >= seq` is equivalent to
/// causal. (CUDA/ROCm/wgpu decompose attention and currently honor only the
/// causal mask — sliding window there is future work.)
pub(crate) fn attn_mask_kind(cfg: &Qwen3Config, layer: usize) -> MaskKind {
    match cfg.layer_window(layer) {
        // `w` tokens with the query's own (HF, vLLM); the mask counts the ones
        // before it.
        Some(w) => MaskKind::SlidingWindow(w - 1),
        None => MaskKind::Causal,
    }
}

/// Build a Qwen3 decode-mode IR graph for a single new token given
/// a cached past of `past_seq` tokens. Inputs are:
///
///   - `input_ids` shape `[batch, 1]`
///   - `rope_cos` shape `[1, head_dim/2]` — host pre-narrows the full
///     cos table at the new token's absolute position (= `past_seq`).
///   - `rope_sin` shape `[1, head_dim/2]` — likewise.
///   - For each layer `i` in `0..num_hidden_layers`:
///     - `past_k_{i}` shape `[batch, past_seq, kv_proj_dim]`
///     - `past_v_{i}` shape `[batch, past_seq, kv_proj_dim]`
///
/// Outputs in order:
///
///   - `logits` shape `[batch, 1, vocab_size]`
///   - For each layer `i`: `new_k_{i}`, `new_v_{i}` — both
///     `[batch, past_seq + 1, kv_proj_dim]` — the cache to feed back
///     in on the next decode step.
///
/// The IR's `Op::Attention` with `MaskKind::Causal` correctly handles
/// `Lq=1` vs `Lk=past_seq+1` after the kernel fix in
/// `rlx-cpu/src/executor.rs` (Q's absolute position = `past_seq`, so
/// all `Lk` positions ≤ past_seq are attended; the upper-triangular
/// fill becomes a no-op).
pub fn build_qwen3_decode_graph_sized(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    batch: usize,
    past_seq: usize,
) -> Result<(Graph, HashMap<String, Vec<f32>>)> {
    build_qwen3_decode_graph_sized_ext(cfg, weights, batch, past_seq, false)
}

pub fn build_qwen3_decode_hir_sized(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    batch: usize,
    past_seq: usize,
) -> Result<(HirModule, HashMap<String, Vec<f32>>)> {
    build_qwen3_decode_hir_sized_ext(cfg, weights, batch, past_seq, false)
}

pub fn build_qwen3_decode_hir_sized_ext(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    batch: usize,
    past_seq: usize,
    use_custom_mask: bool,
) -> Result<(HirModule, HashMap<String, Vec<f32>>)> {
    use crate::flow::{Qwen3DecodeOpts, build_qwen3_decode_flow};

    let opts = Qwen3DecodeOpts {
        batch,
        past_seq,
        dynamic_past: false,
        use_custom_mask,
        ragged_rope: false,
        export_qk: false,
        tap_layers: Vec::new(),
        packed: false,
        profile: None,
    };
    build_qwen3_decode_flow(cfg, weights, &opts)
}

/// Extended decode-mode builder.
///
/// `use_custom_mask`:
///   - `false` (default): use `MaskKind::Causal`, no mask input. Behavior
///     identical to [`build_qwen3_decode_graph_sized`]. Graph shape is
///     specialized to the exact `past_seq`.
///   - `true`: take a `mask` input of shape `[batch, past_seq + 1]` and
///     apply it via `MaskKind::Custom`. Lets a bucketed compile cache
///     pad `past_k`/`past_v` up to the bucket's upper bound and mask
///     the padded positions so they don't contribute to attention. The
///     graph is then reusable for any actual past length ≤ `past_seq`.
pub fn build_qwen3_decode_graph_sized_ext(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    batch: usize,
    past_seq: usize,
    use_custom_mask: bool,
) -> Result<(Graph, HashMap<String, Vec<f32>>)> {
    use crate::flow::{Qwen3DecodeOpts, build_qwen3_decode_graph};

    let opts = Qwen3DecodeOpts {
        batch,
        past_seq,
        dynamic_past: false,
        use_custom_mask,
        ragged_rope: false,
        export_qk: false,
        tap_layers: Vec::new(),
        packed: false,
        profile: None,
    };
    let built = build_qwen3_decode_graph(cfg, weights, &opts);
    if let Ok((g, _)) = &built
        && rlx_ir::env::flag("RLX_QWEN3_DUMP_GRAPH")
    {
        dump_graph_summary(g, past_seq);
    }
    built
}

/// Op histogram + output shapes for a built graph.
///
/// Exists to diff the graph a real model builds against the one a test builds:
/// when a test reproduces the model's config and still passes, the difference is
/// in the graph, and this is the cheapest way to see which op differs.
fn dump_graph_summary(g: &Graph, past_seq: usize) {
    use std::collections::BTreeMap;
    let mut hist: BTreeMap<String, usize> = BTreeMap::new();
    for node in g.nodes() {
        *hist.entry(format!("{:?}", node.op.kind())).or_default() += 1;
    }
    let shapes: Vec<String> = g
        .outputs
        .iter()
        .take(5)
        .map(|id| format!("{:?}", g.node(*id).shape.dims()))
        .collect();
    eprintln!(
        "[qwen3-decode-graph] past_seq={past_seq} nodes={} outputs={} first_shapes={} ops={:?}",
        g.nodes().len(),
        g.outputs.len(),
        shapes.join(" "),
        hist
    );
}

/// Emit a sized `(batch, past_seq)` decode-graph builder: fill a
/// [`Qwen3DecodeOpts`](crate::flow::Qwen3DecodeOpts) with the listed field
/// overrides (everything else defaulted) and delegate to
/// [`build_qwen3_decode_graph`](crate::flow::build_qwen3_decode_graph). One
/// line per variant keeps the near-identical wrappers in sync — adding a new
/// axis (e.g. `packed`) is a `Default` field plus one override here.
macro_rules! sized_decode_graph {
    (
        $(#[$meta:meta])*
        $name:ident $(, $field:ident : $val:expr)* $(,)?
    ) => {
        $(#[$meta])*
        pub fn $name(
            cfg: &Qwen3Config,
            weights: &mut dyn WeightLoader,
            batch: usize,
            past_seq: usize,
        ) -> Result<(Graph, HashMap<String, Vec<f32>>)> {
            let opts = crate::flow::Qwen3DecodeOpts {
                batch,
                past_seq,
                $($field: $val,)*
                ..Default::default()
        };
            crate::flow::build_qwen3_decode_graph(cfg, weights, &opts)
        }
    };
}

sized_decode_graph!(
    /// Oneshot decode builder that ALSO exports the per-layer post-RoPE query
    /// (`q_rope`) after logits + K + V. Output order is:
    /// `logits, K_0, V_0, …, K_{L-1}, V_{L-1}, q_0, q_1, …, q_{L-1}` — read the
    /// trailing `L` q tensors with `split_decode_logits_kv_aux` (`num_aux = L`).
    ///
    /// Used by the retrieval KV-store path to score cached blocks by the model's
    /// actual attention query (Q·K) instead of a key-self-similarity proxy (K·K).
    /// Specialized to the exact `past_seq` (causal mask, no mask input).
    build_qwen3_decode_graph_sized_qk,
    export_qk: true,
);

sized_decode_graph!(
    /// Decode builder for **ragged** batched decode: a per-sequence RoPE table
    /// (`rope_cos`/`rope_sin` shaped `[batch, head_dim/2]`) plus the custom mask,
    /// so each sequence in the batch may sit at a different absolute position /
    /// cache length. Otherwise identical to `_ext` with `use_custom_mask = true`.
    build_qwen3_decode_graph_sized_ragged,
    use_custom_mask: true,
    ragged_rope: true,
);

/// **Native packed** m=1 decode graph **with its packed parts**. The linear
/// projections lower to fused `Op::DequantMatMul` over the GGUF/MLX quant blobs
/// (weights stay packed) instead of dequantizing to F32 — the low-memory,
/// no-rewrite decode graph that replaces re-running the prefill graph each token
/// in packed mode.
///
/// Unlike the F32 sized builders this returns a **triple**: the MIR graph, the
/// F32 params (embeddings / norms / RoPE), and the U8 K-quant blobs
/// (`name → bytes`) for the DequantMatMul weights. Feed it straight into
/// `rlx_core::run_bucketed_kv_decode_packed`. Requires a packed-capable
/// `WeightLoader` (K-quant tensors); non-quant keys fall back to F32.
#[allow(clippy::type_complexity)]
pub fn build_qwen3_decode_graph_sized_packed(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    batch: usize,
    past_seq: usize,
) -> Result<(Graph, HashMap<String, Vec<f32>>, Vec<(String, Vec<u8>)>)> {
    build_qwen3_decode_graph_sized_packed_ext(cfg, weights, batch, past_seq, false, false)
}

/// [`build_qwen3_decode_graph_sized_packed`] with an optional host-gathered
/// embedding (`inputs_embeds` `[batch, 1, hidden]` replaces `input_ids`) and
/// an optional `mask` input `[batch, past_seq + 1]` (as the F32
/// [`build_qwen3_decode_graph_sized_ext`] takes).
///
/// A bucketed caller needs the mask: without it the graph's causal mask hides
/// nothing from the one decode query, so the zero-padded rows between the real
/// context and the bucket's top attend too — each a score-0 key that takes a
/// share of the softmax. Small next to real scores, but it grows with the
/// padding and changes the generated text with the bucket size.
pub fn build_qwen3_decode_graph_sized_packed_ext(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    batch: usize,
    past_seq: usize,
    host_embed: bool,
    use_custom_mask: bool,
) -> Result<(Graph, HashMap<String, Vec<f32>>, Vec<(String, Vec<u8>)>)> {
    use crate::flow::{Qwen3DecodeOpts, build_qwen3_decode_built_with};

    let opts = Qwen3DecodeOpts {
        batch,
        past_seq,
        packed: true,
        use_custom_mask,
        ..Default::default()
    };
    let mut built = build_qwen3_decode_built_with(cfg, weights, &opts, host_embed)?;
    // Move the U8 blobs out before lowering (the graph keeps only the U8 param
    // *placeholders*; the bytes ride alongside for the runner to bind).
    let packed_params: Vec<(String, Vec<u8>)> = std::mem::take(&mut built.typed_params)
        .into_iter()
        .map(|(name, bytes, _dtype)| (name, bytes))
        .collect();
    let (graph, params) = rlx_core::flow_util::graph_from_built(built)?;
    Ok((graph, params, packed_params))
}

/// The native packed decode graph of `tokens` tokens a step
/// ([`crate::flow::build_qwen3_check_built`]), writing its K/V rows in place:
/// the caches are `[1, past_seq + tokens, kv_dim]`, and the rows go in from row
/// `start` (an extra input, `f32[1]`). `mask` covers those same rows.
#[allow(clippy::type_complexity)]
pub(crate) fn build_qwen3_several_graph_packed(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    past_seq: usize,
    host_embed: bool,
    tokens: usize,
) -> Result<(Graph, HashMap<String, Vec<f32>>, Vec<(String, Vec<u8>)>)> {
    use rlx_ir::{DType, Op, Shape};
    let opts = crate::flow::Qwen3DecodeOpts {
        batch: 1,
        past_seq,
        packed: true,
        use_custom_mask: true,
        ..Default::default()
    };
    let mut built =
        crate::flow::build_qwen3_decode_tokens(cfg, weights, &opts, host_embed, tokens)?;
    let packed = std::mem::take(&mut built.typed_params)
        .into_iter()
        .map(|(name, bytes, _dtype)| (name, bytes))
        .collect();
    let (graph, params) = rlx_core::flow_util::graph_from_built(built)?;
    let is_cache =
        |id| matches!(&graph.node(id).op, Op::Input { name } if name.starts_with("past_"));
    let mut start = None;
    let graph = rlx_ir::stateful::rebuild(&graph, |g, _, node, inputs| {
        Ok(match &node.op {
            Op::Input { name } if is_cache(node.id) => {
                let mut dims = node.shape.dims().to_vec();
                dims[1] = rlx_ir::Dim::Static(past_seq + tokens);
                let shape = Shape::from_dims(&dims, node.shape.dtype());
                Some(g.input(name.clone(), shape))
            }
            Op::Concat { axis: 1 } if is_cache(node.inputs[0]) => {
                let start =
                    *start.get_or_insert_with(|| g.input("start", Shape::new(&[1], DType::F32)));
                Some(g.add_node(
                    Op::DynamicUpdateSlice { axis: 1 },
                    vec![inputs[0], inputs[1], start],
                    node.shape.clone(),
                ))
            }
            _ => None,
        })
    })
    .map_err(anyhow::Error::msg)?;
    anyhow::ensure!(start.is_some(), "no K/V cache to write in");
    Ok((graph, params, packed))
}

/// **Native packed** ragged decode graph: per-sequence RoPE (`[batch, half]`) +
/// custom mask (like [`build_qwen3_decode_graph_sized_ragged`]) with
/// `Op::DequantMatMul` projections over the packed GGUF blobs. The ragged
/// analogue of [`build_qwen3_decode_graph_sized_packed`] — fuses concurrent
/// requests at MIXED cache lengths without F32 weight residency.
#[allow(clippy::type_complexity)]
pub fn build_qwen3_decode_graph_sized_ragged_packed(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    batch: usize,
    past_seq: usize,
) -> Result<(Graph, HashMap<String, Vec<f32>>, Vec<(String, Vec<u8>)>)> {
    use crate::flow::{Qwen3DecodeOpts, build_qwen3_decode_built};

    let opts = Qwen3DecodeOpts {
        batch,
        past_seq,
        packed: true,
        use_custom_mask: true,
        ragged_rope: true,
        ..Default::default()
    };
    let mut built = build_qwen3_decode_built(cfg, weights, &opts)?;
    let packed_params: Vec<(String, Vec<u8>)> = std::mem::take(&mut built.typed_params)
        .into_iter()
        .map(|(name, bytes, _dtype)| (name, bytes))
        .collect();
    let (graph, params) = rlx_core::flow_util::graph_from_built(built)?;
    Ok((graph, params, packed_params))
}

// ────────────────────────────────────────────────────────────────
// Packed-weights mode — Op::DequantMatMul for the big projections.
//
// The default builder dequants every K-quant tensor to F32 at load
// (~7-9× memory expansion). For models that won't fit in unified
// memory after that — Qwen3-14B+, Qwen3.6-27B-MTP, etc. — this
// alternate builder keeps the per-layer + LM-head matmul weights
// as packed bytes in the arena and emits `Op::DequantMatMul` so
// the kernel dequants per matmul invocation.
//
// The block topology (RMSNorm → q/k/v (+bias) → opt QK-norm → RoPE →
// GQA → attention → o_proj → residual → RMSNorm → SwiGLU) is shared
// with the whole Llama / Qwen2 / Mistral / SmolLM family, so the body
// lives in `rlx_core::build_standard_decoder_packed`; here we only map
// `Qwen3Config` → `DecoderSpec` and forward.
// ────────────────────────────────────────────────────────────────

/// Normalized [`DecoderSpec`] for a [`Qwen3Config`]. Qwen3 sets
/// `rope_scaling: null`, so this is [`RopeScaling::None`] and the RoPE
/// table matches the historical qwen3 packed builder bit-for-bit.
pub fn qwen3_decoder_spec(cfg: &Qwen3Config) -> DecoderSpec {
    DecoderSpec {
        arch: "qwen3".to_string(),
        vocab_size: cfg.vocab_size,
        hidden_size: cfg.hidden_size,
        intermediate_size: cfg.intermediate_size,
        num_hidden_layers: cfg.num_hidden_layers,
        num_attention_heads: cfg.num_attention_heads,
        num_key_value_heads: cfg.num_key_value_heads,
        head_dim: cfg.head_dim,
        rms_norm_eps: cfg.rms_norm_eps as f32,
        rope_theta: cfg.rope_theta,
        rope_scaling: RopeScaling::None,
        hidden_act: cfg.hidden_act.clone(),
        attention_bias: cfg.attention_bias,
        fused_qkv: false,
        fused_gate_up: false,
        qk_norm: cfg.qk_norm,
        qk_norm_full: false,
        tie_word_embeddings: cfg.tie_word_embeddings,
        sliding_window: cfg.sliding_window,
        use_sliding_window: cfg.use_sliding_window,
        max_window_layers: cfg.max_window_layers,
        num_experts: cfg.num_experts,
        num_experts_used: 0,
        norm_topk_prob: false,
        moe_intermediate_size: 0,
        shared_expert_intermediate_size: 0,
        // Qwen3 is not a Gemma-family model: all Gemma axes are no-ops.
        norm_gain_offset: 0.0,
        sandwich_norms: false,
        embed_scale: 1.0,
        gelu_gate: false,
        rope_dual: None,
        attn_score_scale: None,
        attn_logit_softcap: None,
        final_logit_softcap: None,
        residual_multiplier: 1.0,
        logits_scaling: 1.0,
        // Qwen3 uses full RoPE over the entire head_dim.
        partial_rotary_factor: 1.0,
    }
}

/// Companion to [`build_qwen3_graph_sized`] that keeps quantized weights
/// packed in the arena (MLX affine → 4-input `Op::DequantMatMul`, GGUF
/// K-quant → 2-input). Pass an empty `packed` map; it is filled with the
/// U8 codes for every per-layer + LM-head matmul weight. Cuts load-time
/// memory ~7-9× — the loadable-but-slow path for large checkpoints.
///
/// Thin wrapper over [`rlx_core::build_standard_decoder_packed`] via
/// [`qwen3_decoder_spec`]; see that function for the block topology.
pub fn build_qwen3_graph_sized_packed(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    batch: usize,
    seq: usize,
    with_lm_head: bool,
    last_token_from_input: bool,
    packed: &mut HashMap<String, (Vec<u8>, rlx_ir::quant::QuantScheme, Vec<usize>)>,
) -> Result<(Graph, HashMap<String, Vec<f32>>)> {
    let spec = qwen3_decoder_spec(cfg);
    rlx_core::build_standard_decoder_packed(
        &spec,
        weights,
        batch,
        seq,
        with_lm_head,
        last_token_from_input,
        /*embeds_input*/ false,
        packed,
    )
}
