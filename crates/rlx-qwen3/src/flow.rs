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

//! Tier-0 Qwen3 flow — native [`ModelFlow`] assembly (QK-norm + GQA + RoPE).
//!
//! ```rust,ignore
//! use rlx_models::qwen3::Qwen3Flow;
//!
//! // Prefill hidden states
//! let built = Qwen3Flow::for_prefill(&cfg, 1, 128).build(&mut weights)?;
//!
//! // Decode step with KV side outputs
//! let built = Qwen3Flow::for_decode(&cfg, 1, 256)
//!     .custom_mask()
//!     .build(&mut weights)?;
//! ```

use anyhow::{Result, anyhow};
use rlx_flow::blocks::{
    LmHeadStage, Qwen3DecodeLayerSpec, Qwen3DecoderSpec, RopeTablesStage, qwen3_decode_layer_fused,
    qwen3_decode_layer_side_tap, qwen3_prefill_layer_side,
};
use rlx_flow::{BuiltModel, CompileProfile, FlowStage, ModelFlow, SideOutputs};
use rlx_ir::dynamic::sym;
use rlx_ir::shape::Dim;
use rlx_ir::{DType, Shape};

use super::config::Qwen3Config;
use rlx_core::flow_bridge::{PackedWeightLoaderSource, WeightLoaderSource};
use rlx_core::weight_loader::WeightLoader;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen3Mode {
    Prefill,
    Decode,
}

#[derive(Debug, Clone)]
pub struct Qwen3PrefillOpts {
    pub batch: usize,
    pub seq: usize,
    pub with_lm_head: bool,
    pub with_kv_outputs: bool,
    /// Export post-RoPE Q and GQA-expanded K per layer (AIF / attention probe).
    pub with_qk_outputs: bool,
    pub last_logits_only: bool,
    /// Take the gathered row index from a `last_token_idx` input instead of
    /// hard-coding `seq - 1`. Lets one compiled graph serve every prompt whose
    /// length rounds up to the same `seq` (right-pad the ids, point
    /// `last_token_idx` at the real final position) — see the generator's
    /// prefill bucketing. Only meaningful with `last_logits_only`.
    pub last_token_from_input: bool,
    /// Lower the linear projections to fused `Op::DequantMatMul` over packed
    /// GGUF/MLX blobs instead of dequantizing to F32 (see the same flag on
    /// [`Qwen3DecodeOpts`]). Requires a packed-capable `WeightLoader`.
    pub packed: bool,
    pub profile: Option<CompileProfile>,
    /// When set, use these tables (`[seq, head_dim/2]`) instead of config-derived RoPE.
    pub rope_cos: Option<Vec<f32>>,
    pub rope_sin: Option<Vec<f32>>,
}

impl Qwen3PrefillOpts {
    pub fn static_prefill(batch: usize, seq: usize) -> Self {
        Self {
            batch,
            seq,
            with_lm_head: false,
            with_kv_outputs: false,
            with_qk_outputs: false,
            last_logits_only: false,
            last_token_from_input: false,
            packed: false,
            profile: None,
            rope_cos: None,
            rope_sin: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Qwen3DecodeOpts {
    pub batch: usize,
    pub past_seq: usize,
    pub dynamic_past: bool,
    pub use_custom_mask: bool,
    /// When `true`, declare the RoPE inputs as `[batch, head_dim/2]` (one row
    /// per sequence) instead of the default `[1, head_dim/2]` shared row. This
    /// lets **ragged** batched decode give each sequence its own absolute
    /// position — the rows of the cos/sin tables are indexed per batch element.
    /// Requires `batch > 1` to differ from the shared default.
    pub ragged_rope: bool,
    /// Export post-RoPE Q and GQA-expanded K side outputs per layer (AIF decode probe).
    pub export_qk: bool,
    /// Layers whose **residual-stream input** to export, after the KV (and Q/K)
    /// outputs and in ascending layer order.
    ///
    /// This is the target-side hook Eagle-style drafters need: EAGLE3, DFlash
    /// and DSpark read the target's residual stream at a few depths
    /// (`dflash.target_layers`) and fuse them instead of embedding tokens
    /// themselves. Indices at or past `num_hidden_layers` are dropped at build
    /// time, and an empty list costs nothing.
    pub tap_layers: Vec<usize>,
    /// Lower the linear projections to fused `Op::DequantMatMul` over packed
    /// GGUF/MLX quant blobs instead of dequantizing to F32. Requires a
    /// packed-capable `WeightLoader` (K-quant tensors). Gives an m=1 decode
    /// graph that keeps the big projection weights packed — the low-memory,
    /// no-rewrite alternative to re-running the prefill graph each token.
    pub packed: bool,
    pub profile: Option<CompileProfile>,
}

impl Default for Qwen3DecodeOpts {
    fn default() -> Self {
        Self {
            batch: 1,
            past_seq: 0,
            dynamic_past: false,
            use_custom_mask: false,
            ragged_rope: false,
            export_qk: false,
            tap_layers: Vec::new(),
            packed: false,
            profile: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Qwen3Flow<'a> {
    cfg: &'a Qwen3Config,
    mode: Qwen3Mode,
    batch: usize,
    seq: usize,
    past_seq: usize,
    dynamic_past: bool,
    with_lm_head: bool,
    with_kv_outputs: bool,
    tap_layers: Vec<usize>,
    with_qk_outputs: bool,
    last_logits_only: bool,
    use_custom_mask: bool,
    profile: Option<CompileProfile>,
}

impl<'a> Qwen3Flow<'a> {
    pub fn new(cfg: &'a Qwen3Config) -> Self {
        Self {
            cfg,
            mode: Qwen3Mode::Prefill,
            batch: 1,
            seq: 128,
            past_seq: 0,
            dynamic_past: false,
            with_lm_head: false,
            with_kv_outputs: false,
            tap_layers: Vec::new(),
            with_qk_outputs: false,
            last_logits_only: false,
            use_custom_mask: false,
            profile: None,
        }
    }

    pub fn for_prefill(cfg: &'a Qwen3Config, batch: usize, seq: usize) -> Self {
        Self::new(cfg).prefill().batch(batch).seq(seq)
    }

    pub fn for_decode(cfg: &'a Qwen3Config, batch: usize, past_seq: usize) -> Self {
        Self::new(cfg)
            .decode()
            .batch(batch)
            .past(past_seq)
            .lm_head()
    }

    pub fn prefill(mut self) -> Self {
        self.mode = Qwen3Mode::Prefill;
        self
    }

    pub fn decode(mut self) -> Self {
        self.mode = Qwen3Mode::Decode;
        self
    }

    pub fn batch(mut self, batch: usize) -> Self {
        self.batch = batch;
        self
    }

    pub fn seq(mut self, seq: usize) -> Self {
        self.seq = seq;
        self
    }

    pub fn past(mut self, past_seq: usize) -> Self {
        self.past_seq = past_seq;
        self
    }

    pub fn dynamic_past(mut self) -> Self {
        self.dynamic_past = true;
        self
    }

    pub fn lm_head(mut self) -> Self {
        self.with_lm_head = true;
        self
    }

    pub fn last_token_logits(mut self) -> Self {
        self.with_lm_head = true;
        self.last_logits_only = true;
        self
    }

    pub fn export_kv(mut self) -> Self {
        self.with_kv_outputs = true;
        self
    }

    /// Export per-layer Q/K side outputs (requires [`Self::export_kv`]).
    /// Export the residual-stream input of each listed layer, after the KV
    /// outputs and in ascending layer order.
    ///
    /// The target-side half of Eagle-style speculative decoding: a DFlash or
    /// EAGLE3 drafter reads these instead of embedding tokens itself. Pass the
    /// drafter's `target_layers` verbatim.
    pub fn with_tap_layers(mut self, ids: impl IntoIterator<Item = usize>) -> Self {
        let mut v: Vec<usize> = ids.into_iter().collect();
        v.sort_unstable();
        v.dedup();
        self.tap_layers = v;
        self
    }

    pub fn export_qk(mut self) -> Self {
        self.with_kv_outputs = true;
        self.with_qk_outputs = true;
        self
    }

    pub fn custom_mask(mut self) -> Self {
        self.use_custom_mask = true;
        self
    }

    pub fn profile(mut self, profile: CompileProfile) -> Self {
        self.profile = Some(profile);
        self
    }

    pub fn build(self, weights: &mut dyn WeightLoader) -> Result<BuiltModel> {
        match self.mode {
            Qwen3Mode::Prefill => {
                build_qwen3_prefill_built(self.cfg, weights, &self.into_prefill_opts())
            }
            Qwen3Mode::Decode => {
                build_qwen3_decode_built(self.cfg, weights, &self.into_decode_opts())
            }
        }
    }
}

impl Qwen3Flow<'_> {
    fn into_prefill_opts(self) -> Qwen3PrefillOpts {
        Qwen3PrefillOpts {
            batch: self.batch,
            seq: self.seq,
            with_lm_head: self.with_lm_head,
            with_kv_outputs: self.with_kv_outputs,
            with_qk_outputs: self.with_qk_outputs,
            last_logits_only: self.last_logits_only,
            last_token_from_input: false,
            packed: false,
            profile: self.profile,
            rope_cos: None,
            rope_sin: None,
        }
    }

    fn into_decode_opts(self) -> Qwen3DecodeOpts {
        Qwen3DecodeOpts {
            batch: self.batch,
            past_seq: self.past_seq,
            dynamic_past: self.dynamic_past,
            use_custom_mask: self.use_custom_mask,
            ragged_rope: false,
            export_qk: false,
            tap_layers: self.tap_layers.clone(),
            packed: false,
            profile: self.profile,
        }
    }
}

pub fn build_qwen3_prefill_built(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    opts: &Qwen3PrefillOpts,
) -> Result<BuiltModel> {
    build_qwen3_prefill_built_with(cfg, weights, opts, false)
}

/// The flow's first input: token ids, or (`embeds`, the hidden size) the rows a
/// host gathered for them, which then need no embedding stage.
fn token_input(flow: ModelFlow, batch: usize, tokens: usize, embeds: Option<usize>) -> ModelFlow {
    match embeds {
        Some(h) => flow.input("inputs_embeds", Shape::new(&[batch, tokens, h], DType::F32)),
        // input_ids declared I32 — backends convert from f32 host buffers at
        // the input boundary (Metal arena.write_from_f32, MLX mc::astype).
        // Declaring F32 here bit-reinterpreted the float bytes as ints inside
        // the gather kernel, producing garbled-token streams.
        None => flow.input("input_ids", Shape::new(&[batch, tokens], DType::I32)),
    }
}

/// [`build_qwen3_prefill_built`] with the token embedding optionally gathered
/// on the host: `host_embed` swaps the in-graph table + gather for an
/// `inputs_embeds` `[batch, seq, hidden]` input ([`token_input`]),
/// so the graph holds no copy of the vocab-sized table.
pub(crate) fn build_qwen3_prefill_built_with(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    opts: &Qwen3PrefillOpts,
    host_embed: bool,
) -> Result<BuiltModel> {
    validate_cfg(cfg)?;

    let profile = opts
        .profile
        .clone()
        .unwrap_or_else(CompileProfile::llama32_prefill);
    let f = DType::F32;
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let nkv = cfg.num_key_value_heads;
    let dh = cfg.head_dim;
    let eps = cfg.rms_norm_eps as f32;
    let batch = opts.batch;
    let seq = opts.seq;

    let hidden_shape = Shape::new(&[batch, seq, h], f);
    let decoder_spec = Qwen3DecoderSpec {
        num_heads: nh,
        num_kv_heads: nkv,
        head_dim: dh,
        eps,
        hidden_shape: hidden_shape.clone(),
        batch,
        seq,
        qk_norm: cfg.qk_norm,
        attention_bias: cfg.attention_bias,
        // Each layer's own below.
        mask: rlx_ir::op::MaskKind::Causal,
        moe: None,
    };

    let kv_sink = SideOutputs::new();
    let qk_sink = SideOutputs::new();

    let mut flow = ModelFlow::new("qwen3").with_profile(profile);
    flow = token_input(flow, batch, seq, host_embed.then_some(h))
        .rope_tables(rope_stage(cfg))
        .zero_beta_named("zero_beta", h)
        .zero_beta_named("zero_beta.head", dh);
    if !host_embed {
        flow = flow.token_embed();
    }

    flow = flow.repeat_layers(cfg.num_hidden_layers, {
        let moes: Vec<_> = (0..cfg.num_hidden_layers)
            .map(|l| cfg.layer_moe(l))
            .collect();
        let masks: Vec<_> = (0..cfg.num_hidden_layers)
            .map(|l| crate::builder::attn_mask_kind(cfg, l))
            .collect();
        let spec = decoder_spec.clone();
        let sink = kv_sink.clone();
        let qk = qk_sink.clone();
        let export_kv = opts.with_kv_outputs;
        let export_qk = opts.with_qk_outputs;
        move |i| {
            qwen3_prefill_layer_side(
                i,
                {
                    let mut spec = spec.clone();
                    spec.moe = moes[i].clone();
                    spec.mask = masks[i];
                    spec
                },
                &sink,
                &qk,
                export_kv,
                export_qk,
            )
        }
    });

    if opts.with_lm_head && opts.last_logits_only {
        flow = if opts.last_token_from_input {
            flow.gather_last_token_dynamic(batch)
        } else {
            flow.gather_last_token_at(batch, seq)
        };
    }

    flow = flow.final_norm(eps);

    let mut built = if opts.with_lm_head {
        flow.raw_stage(qwen3_lm_head_stage(cfg))
            .output("logits")
            .build(decode_weight_source(weights, opts.packed).as_mut())?
    } else {
        flow.output("hidden_states")
            .build(decode_weight_source(weights, opts.packed).as_mut())?
    };

    if opts.with_kv_outputs {
        let mut extra = kv_sink.drain();
        if opts.with_qk_outputs {
            extra.extend(qk_sink.drain());
        }
        built = built.with_extra_hir_outputs(extra);
    }
    Ok(built)
}

/// Pick the flow weight source for a decode build: packed lowers the linear
/// projections to `Op::DequantMatMul` (K-quant blobs stay packed), F32
/// dequantizes as before. Boxed so both arms share one call site.
fn decode_weight_source<'a>(
    weights: &'a mut dyn WeightLoader,
    packed: bool,
) -> Box<dyn rlx_flow::WeightSource + 'a> {
    if packed {
        Box::new(PackedWeightLoaderSource(weights))
    } else {
        Box::new(WeightLoaderSource(weights))
    }
}

/// Rows of spare capacity to declare on the decode K/V cache inputs.
///
/// Thin wrapper over [`rlx_flow::blocks::kv_spare_rows`] for this crate's
/// `[batch, seq, kv_dim]` cache layout. It MUST stay the shared predicate: the
/// decode layer decides whether to emit `Op::KvAppend` from the same function
/// (via `blocks::append_kv_row`), and if the two ever disagree the cache gets a
/// spare row that `concat` then fills at the wrong index — readers see zeros,
/// the cache stops growing, and decode repeats the previous token.
///
/// `batch > 1` yields 0 (keeps `concat`): the `[..pos + 1]` output of a strided
/// prefix cannot alias the cache. Declaring the spare row anyway corrupts every
/// sequence after the first, which
/// `generator::tests::batched_decode_matches_single_sequence` catches.
pub(crate) fn kv_spare_rows(batch: usize) -> usize {
    rlx_flow::blocks::kv_spare_rows(&[batch])
}

/// Bind the decode inputs, declaring the CACHE CONTRACT when the caches were
/// given spare capacity (see [`kv_spare_rows`]).
///
/// A dynamic-`past_seq` cache has no spare row to write into, so it keeps the
/// plain binding and its layers keep emitting `concat`.
fn bind_decode_inputs_for(
    flow: ModelFlow,
    num_layers: usize,
    opts: &Qwen3DecodeOpts,
    tokens: usize,
) -> ModelFlow {
    // A dynamic-`past_seq` cache has no fixed slot to write into, so it keeps
    // `concat` regardless of the predicate; nor does a step of several
    // tokens (`KvAppend` writes one row).
    let spare = if opts.dynamic_past || tokens > 1 {
        0
    } else {
        kv_spare_rows(opts.batch)
    };
    flow.bind_decode_inputs_for_kv_spare(num_layers, opts.use_custom_mask, opts.past_seq, spare)
}

pub fn build_qwen3_decode_built(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    opts: &Qwen3DecodeOpts,
) -> Result<BuiltModel> {
    build_qwen3_decode_built_with(cfg, weights, opts, false)
}

/// [`build_qwen3_decode_built`] with an optional host-gathered embedding
/// (`inputs_embeds` `[batch, 1, hidden]`); see [`build_qwen3_prefill_built_with`].
pub(crate) fn build_qwen3_decode_built_with(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    opts: &Qwen3DecodeOpts,
    host_embed: bool,
) -> Result<BuiltModel> {
    build_qwen3_decode_tokens(cfg, weights, opts, host_embed, 1)
}

/// A decode step of `tokens` tokens after a `past_seq`-row cache: what a
/// speculative decoder checks its draft with. Their logits `[batch,
/// tokens, vocab]`; each cache `concat(past, the tokens' rows)`. With
/// `use_custom_mask`, `mask` is an additive `[batch, heads, tokens,
/// past_seq + tokens]` bias (each token its own row: causal within the
/// draft, the cache's padding left out).
pub fn build_qwen3_check_built(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    opts: &Qwen3DecodeOpts,
    tokens: usize,
) -> Result<BuiltModel> {
    build_qwen3_decode_tokens(cfg, weights, opts, false, tokens)
}

pub(crate) fn build_qwen3_decode_tokens(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    opts: &Qwen3DecodeOpts,
    host_embed: bool,
    tokens: usize,
) -> Result<BuiltModel> {
    validate_cfg(cfg)?;

    let profile = opts
        .profile
        .clone()
        .unwrap_or_else(CompileProfile::llama32_decode);
    let f = DType::F32;
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let nkv = cfg.num_key_value_heads;
    let dh = cfg.head_dim;
    let eps = cfg.rms_norm_eps as f32;
    let batch = opts.batch;
    let half = dh / 2;
    let kv_dim = cfg.kv_proj_dim();

    let hidden_shape = Shape::new(&[batch, tokens, h], f);
    // F16-resident KV cache matches the F16 K/V the decode layer stores.
    let kv_dt = if rlx_ir::env::flag("RLX_QWEN3_F16_KV") {
        DType::F16
    } else {
        f
    };
    let past_kv_shape = if opts.dynamic_past {
        Shape::from_dims(
            &[
                Dim::Static(batch),
                Dim::Dynamic(sym::PAST_SEQ),
                Dim::Static(kv_dim),
            ],
            kv_dt,
        )
    } else {
        // `past_seq` rows plus `kv_spare_rows()`, so `Op::KvAppend`'s output can
        // alias this buffer and the decode layer writes the new token's row in
        // place instead of `concat`-copying the whole O(context) cache every
        // token. That concat was 16% of decode GPU time at ctx 256, 30% at 1024
        // and ~33% at 2048 — a constant 2 dispatches/layer whose cost grows with
        // context while the real work is one row.
        //
        // The shape here and the CACHE CONTRACT at `bind_decode_inputs_for`
        // below both come from `kv_spare_rows()`, which reads the same env var
        // the layer gates on, so the declared shape and the emitted op cannot
        // disagree. That matters: a spare row WITHOUT the contract leaves the
        // layer on `concat_`, which then yields `[batch, past_seq + 2, kv_dim]`
        // with the new row at `past_seq + 1` while every consumer reads it at
        // `past_seq` (`feed_kv_row`, `read_output_row`,
        // `split_bucketed_decode_kv_per_layer`) and the mask is only
        // `past_seq + 1` wide — readers get the untouched spare row, zeros, the
        // cache never grows, and decode repeats the previous token.
        let spare = if tokens > 1 { 0 } else { kv_spare_rows(batch) };
        Shape::new(&[batch, opts.past_seq + spare, kv_dim], kv_dt)
    };

    let decode_windows: Vec<_> = (0..cfg.num_hidden_layers)
        .map(|l| cfg.layer_window(l))
        .collect();
    let decode_spec = Qwen3DecodeLayerSpec {
        num_heads: nh,
        num_kv_heads: nkv,
        head_dim: dh,
        kv_group_size: cfg.kv_group_size(),
        eps,
        use_custom_mask: opts.use_custom_mask,
        hidden_shape: hidden_shape.clone(),
        batch,
        qk_norm: cfg.qk_norm,
        attention_bias: cfg.attention_bias,
        window: None,
        moe: None,
    };

    let kv_out = SideOutputs::new();
    let qk_out = SideOutputs::new();
    let tap_out = SideOutputs::new();
    // Layers are built in ascending order, so a sorted, deduped tap list makes
    // the drained sink line up with the drafter's expected concat order.
    let tap_layers: Vec<usize> = {
        let mut v: Vec<usize> = opts
            .tap_layers
            .iter()
            .copied()
            .filter(|i| *i < cfg.num_hidden_layers)
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    };

    // Ragged decode supplies one RoPE row per sequence (`[batch, half]`); the
    // default shares a single row across the batch (`[1, half]`).
    let rope_rows = if opts.ragged_rope { batch } else { tokens };
    let mut flow = ModelFlow::new("qwen3_decode").with_profile(profile);
    flow = token_input(flow, batch, tokens, host_embed.then_some(h))
        .input("rope_cos", Shape::new(&[rope_rows, half], f))
        .input("rope_sin", Shape::new(&[rope_rows, half], f));

    if opts.use_custom_mask {
        let mask = if tokens > 1 {
            Shape::new(&[batch, nh, tokens, opts.past_seq + tokens], f)
        } else {
            Shape::new(&[batch, opts.past_seq + 1], f)
        };
        flow = flow.input("mask", mask);
    }

    for layer_idx in 0..cfg.num_hidden_layers {
        flow = flow
            .input(format!("past_k_{layer_idx}"), past_kv_shape.clone())
            .input(format!("past_v_{layer_idx}"), past_kv_shape.clone());
    }

    let export_qk = opts.export_qk;
    let flow = bind_decode_inputs_for(flow, cfg.num_hidden_layers, opts, tokens)
        .zero_beta_named("zero_beta", h)
        .zero_beta_named("zero_beta.head", dh);
    let flow = if host_embed { flow } else { flow.token_embed() };
    let built = flow
        .repeat_layers(cfg.num_hidden_layers, {
            let moes: Vec<_> = (0..cfg.num_hidden_layers)
                .map(|l| cfg.layer_moe(l))
                .collect();
            let windows = decode_windows.clone();
            let spec = decode_spec.clone();
            let kv = kv_out.clone();
            let qk = qk_out.clone();
            let tap = tap_out.clone();
            let taps = tap_layers.clone();
            move |i| {
                qwen3_decode_layer_side_tap(
                    i,
                    {
                        let mut spec = spec.clone();
                        spec.moe = moes[i].clone();
                        spec.window = windows[i];
                        spec
                    },
                    &kv,
                    &qk,
                    &tap,
                    export_qk,
                    &taps,
                )
            }
        })
        .final_norm(eps)
        .raw_stage(qwen3_lm_head_stage(cfg))
        .output("logits")
        .build(decode_weight_source(weights, opts.packed).as_mut())?;
    let mut extra = kv_out.drain();
    if opts.export_qk {
        extra.extend(qk_out.drain());
    }
    extra.extend(tap_out.drain());
    Ok(built.with_extra_hir_outputs(extra))
}

/// Decode one step from a precomputed embedding (`[batch, 1, hidden]`).
/// Outputs `hidden_states` and per-layer K/V (no LM head — use an external codec head for TTS).
pub fn build_qwen3_decode_embeds_built(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    opts: &Qwen3DecodeOpts,
) -> Result<BuiltModel> {
    validate_cfg(cfg)?;

    let profile = opts
        .profile
        .clone()
        .unwrap_or_else(CompileProfile::llama32_decode);
    let f = DType::F32;
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let nkv = cfg.num_key_value_heads;
    let dh = cfg.head_dim;
    let eps = cfg.rms_norm_eps as f32;
    let batch = opts.batch;
    let half = dh / 2;
    let kv_dim = cfg.kv_proj_dim();

    let hidden_shape = Shape::new(&[batch, 1, h], f);
    // F16-resident KV cache matches the F16 K/V the decode layer stores.
    let kv_dt = if rlx_ir::env::flag("RLX_QWEN3_F16_KV") {
        DType::F16
    } else {
        f
    };
    let past_kv_shape = if opts.dynamic_past {
        Shape::from_dims(
            &[
                Dim::Static(batch),
                Dim::Dynamic(sym::PAST_SEQ),
                Dim::Static(kv_dim),
            ],
            kv_dt,
        )
    } else {
        // `past_seq` rows plus `kv_spare_rows()`, so `Op::KvAppend`'s output can
        // alias this buffer and the decode layer writes the new token's row in
        // place instead of `concat`-copying the whole O(context) cache every
        // token. That concat was 16% of decode GPU time at ctx 256, 30% at 1024
        // and ~33% at 2048 — a constant 2 dispatches/layer whose cost grows with
        // context while the real work is one row.
        //
        // The shape here and the CACHE CONTRACT at `bind_decode_inputs_for`
        // below both come from `kv_spare_rows()`, which reads the same env var
        // the layer gates on, so the declared shape and the emitted op cannot
        // disagree. That matters: a spare row WITHOUT the contract leaves the
        // layer on `concat_`, which then yields `[batch, past_seq + 2, kv_dim]`
        // with the new row at `past_seq + 1` while every consumer reads it at
        // `past_seq` (`feed_kv_row`, `read_output_row`,
        // `split_bucketed_decode_kv_per_layer`) and the mask is only
        // `past_seq + 1` wide — readers get the untouched spare row, zeros, the
        // cache never grows, and decode repeats the previous token.
        Shape::new(
            &[batch, opts.past_seq + kv_spare_rows(batch), kv_dim],
            kv_dt,
        )
    };

    let decode_windows: Vec<_> = (0..cfg.num_hidden_layers)
        .map(|l| cfg.layer_window(l))
        .collect();
    let decode_spec = Qwen3DecodeLayerSpec {
        num_heads: nh,
        num_kv_heads: nkv,
        head_dim: dh,
        kv_group_size: cfg.kv_group_size(),
        eps,
        use_custom_mask: opts.use_custom_mask,
        hidden_shape: hidden_shape.clone(),
        batch,
        qk_norm: cfg.qk_norm,
        attention_bias: cfg.attention_bias,
        window: None,
        moe: None,
    };

    let kv_out = SideOutputs::new();

    let mut flow = ModelFlow::new("qwen3_decode_embeds")
        .with_profile(profile)
        .input("inputs_embeds", hidden_shape)
        .input("rope_cos", Shape::new(&[1, half], f))
        .input("rope_sin", Shape::new(&[1, half], f));

    if opts.use_custom_mask {
        flow = flow.input("mask", Shape::new(&[batch, opts.past_seq + 1], f));
    }

    for layer_idx in 0..cfg.num_hidden_layers {
        flow = flow
            .input(format!("past_k_{layer_idx}"), past_kv_shape.clone())
            .input(format!("past_v_{layer_idx}"), past_kv_shape.clone());
    }

    let built = bind_decode_inputs_for(flow, cfg.num_hidden_layers, opts, 1)
        .zero_beta_named("zero_beta", h)
        .zero_beta_named("zero_beta.head", dh)
        .repeat_layers(cfg.num_hidden_layers, {
            let moes: Vec<_> = (0..cfg.num_hidden_layers)
                .map(|l| cfg.layer_moe(l))
                .collect();
            let windows = decode_windows.clone();
            let spec = decode_spec.clone();
            let sink = kv_out.clone();
            move |i| {
                qwen3_decode_layer_fused(
                    i,
                    {
                        let mut spec = spec.clone();
                        spec.moe = moes[i].clone();
                        spec.window = windows[i];
                        spec
                    },
                    sink.inner(),
                )
            }
        })
        .final_norm(eps)
        .output("hidden_states")
        .build(&mut WeightLoaderSource(weights))?
        .with_extra_hir_outputs(kv_out.drain());

    Ok(built)
}

/// Prefill from `inputs_embeds` (`[batch, seq, hidden]`) with optional K/V export.
pub fn build_qwen3_prefill_embeds_built(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    opts: &Qwen3PrefillOpts,
) -> Result<BuiltModel> {
    validate_cfg(cfg)?;

    let profile = opts
        .profile
        .clone()
        .unwrap_or_else(CompileProfile::llama32_prefill);
    let f = DType::F32;
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let nkv = cfg.num_key_value_heads;
    let dh = cfg.head_dim;
    let eps = cfg.rms_norm_eps as f32;
    let batch = opts.batch;
    let seq = opts.seq;

    let hidden_shape = Shape::new(&[batch, seq, h], f);
    let half = dh / 2;
    let rope = match (&opts.rope_cos, &opts.rope_sin) {
        (Some(c), Some(s)) => {
            RopeTablesStage::param(cfg.max_position_embeddings, half, c.clone(), s.clone())
        }
        _ => rope_stage(cfg),
    };
    let decoder_spec = Qwen3DecoderSpec {
        num_heads: nh,
        num_kv_heads: nkv,
        head_dim: dh,
        eps,
        hidden_shape: hidden_shape.clone(),
        batch,
        seq,
        qk_norm: cfg.qk_norm,
        attention_bias: cfg.attention_bias,
        // Each layer's own below.
        mask: rlx_ir::op::MaskKind::Causal,
        moe: None,
    };

    let kv_sink = SideOutputs::new();
    let qk_sink = SideOutputs::new();

    let mut flow = ModelFlow::new("qwen3_prefill_embeds")
        .with_profile(profile)
        .input("inputs_embeds", hidden_shape)
        .rope_tables(rope)
        .zero_beta_named("zero_beta", h)
        .zero_beta_named("zero_beta.head", dh);

    flow = flow.repeat_layers(cfg.num_hidden_layers, {
        let moes: Vec<_> = (0..cfg.num_hidden_layers)
            .map(|l| cfg.layer_moe(l))
            .collect();
        let masks: Vec<_> = (0..cfg.num_hidden_layers)
            .map(|l| crate::builder::attn_mask_kind(cfg, l))
            .collect();
        let spec = decoder_spec.clone();
        let sink = kv_sink.clone();
        let qk = qk_sink.clone();
        let export_kv = opts.with_kv_outputs;
        let export_qk = opts.with_qk_outputs;
        move |i| {
            qwen3_prefill_layer_side(
                i,
                {
                    let mut spec = spec.clone();
                    spec.moe = moes[i].clone();
                    spec.mask = masks[i];
                    spec
                },
                &sink,
                &qk,
                export_kv,
                export_qk,
            )
        }
    });

    if opts.last_logits_only {
        flow = flow.gather_last_token_at(batch, seq);
    }

    flow = flow.final_norm(eps);

    // `with_lm_head`: the logits, as the ids prefill makes them.
    let mut built = if opts.with_lm_head {
        flow.raw_stage(qwen3_lm_head_stage(cfg))
            .output("logits")
            .build(&mut WeightLoaderSource(weights))?
    } else {
        flow.output("hidden_states")
            .build(&mut WeightLoaderSource(weights))?
    };

    if opts.with_kv_outputs {
        let mut extra = kv_sink.drain();
        if opts.with_qk_outputs {
            extra.extend(qk_sink.drain());
        }
        built = built.with_extra_hir_outputs(extra);
    }
    Ok(built)
}

pub fn build_qwen3_prefill_flow(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    opts: &Qwen3PrefillOpts,
) -> Result<(
    rlx_ir::hir::HirModule,
    std::collections::HashMap<String, Vec<f32>>,
)> {
    build_qwen3_prefill_built(cfg, weights, opts)?.into_parts()
}

pub fn build_qwen3_decode_flow(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    opts: &Qwen3DecodeOpts,
) -> Result<(
    rlx_ir::hir::HirModule,
    std::collections::HashMap<String, Vec<f32>>,
)> {
    build_qwen3_decode_built(cfg, weights, opts)?.into_parts()
}

pub fn build_qwen3_prefill_graph(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    opts: &Qwen3PrefillOpts,
) -> Result<(rlx_ir::Graph, std::collections::HashMap<String, Vec<f32>>)> {
    rlx_core::flow_util::graph_from_built(build_qwen3_prefill_built(cfg, weights, opts)?)
}

pub fn build_qwen3_decode_graph(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    opts: &Qwen3DecodeOpts,
) -> Result<(rlx_ir::Graph, std::collections::HashMap<String, Vec<f32>>)> {
    rlx_core::flow_util::graph_from_built(build_qwen3_decode_built(cfg, weights, opts)?)
}

pub fn build_qwen3_prefill_hir(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    opts: &Qwen3PrefillOpts,
) -> Result<(
    rlx_ir::hir::HirModule,
    std::collections::HashMap<String, Vec<f32>>,
)> {
    build_qwen3_prefill_flow(cfg, weights, opts)
}

pub fn build_qwen3_decode_hir(
    cfg: &Qwen3Config,
    weights: &mut dyn WeightLoader,
    opts: &Qwen3DecodeOpts,
) -> Result<(
    rlx_ir::hir::HirModule,
    std::collections::HashMap<String, Vec<f32>>,
)> {
    build_qwen3_decode_flow(cfg, weights, opts)
}

pub(crate) fn qwen3_lm_head_stage(cfg: &Qwen3Config) -> FlowStage {
    if cfg.tie_word_embeddings {
        FlowStage::LmHead(LmHeadStage {
            weight_key: None,
            tie_word_embeddings: true,
            vocab_size: cfg.vocab_size,
            hidden_size: cfg.hidden_size,
            tied_param_name: "qwen3.lm_head.tied_t".into(),
        })
    } else {
        FlowStage::LmHead(LmHeadStage::separate(
            "lm_head.weight",
            cfg.vocab_size,
            cfg.hidden_size,
        ))
    }
}

pub(crate) fn validate_cfg(cfg: &Qwen3Config) -> Result<()> {
    if !cfg
        .num_attention_heads
        .is_multiple_of(cfg.num_key_value_heads)
    {
        return Err(anyhow!(
            "num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
            cfg.num_attention_heads,
            cfg.num_key_value_heads
        ));
    }
    // Qwen 2 / 2.5 ship `attention_bias=true` (explicit bias on Q/K/V);
    // the builder loads + adds the bias vectors. Qwen 3 sets `false`.
    Ok(())
}

/// `1 / θ^(2i/d)` for each rotated pair.
fn rope_inv_freq(cfg: &Qwen3Config) -> Vec<f64> {
    let dh = cfg.head_dim;
    (0..dh / 2)
        .map(|i| 1.0 / cfg.rope_theta.powf((2 * i) as f64 / dh as f64))
        .collect()
}

/// The prefill RoPE tables, with their f64 residual under the f64 format.
pub(crate) fn rope_stage(cfg: &Qwen3Config) -> RopeTablesStage {
    RopeTablesStage::from_inv_freq(cfg.max_position_embeddings, &rope_inv_freq(cfg))
}

pub(crate) fn rope_tables(cfg: &Qwen3Config) -> (Vec<f32>, Vec<f32>) {
    let dh = cfg.head_dim;
    let half = dh / 2;
    let mut cos_data = vec![0f32; cfg.max_position_embeddings * half];
    let mut sin_data = vec![0f32; cfg.max_position_embeddings * half];
    for pos in 0..cfg.max_position_embeddings {
        for i in 0..half {
            let freq = 1.0 / cfg.rope_theta.powf((2 * i) as f64 / dh as f64);
            let angle = pos as f64 * freq;
            let (s, c) = angle.sin_cos();
            cos_data[pos * half + i] = c as f32;
            sin_data[pos * half + i] = s as f32;
        }
    }
    (cos_data, sin_data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlx_core::weight_map::WeightMap;
    use std::collections::HashMap;

    fn tiny_cfg() -> Qwen3Config {
        Qwen3Config {
            vocab_size: 32,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            max_position_embeddings: 16,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            hidden_act: "silu".into(),
            tie_word_embeddings: false,
            attention_bias: false,
            qk_norm: true,
            sliding_window: None,
            max_window_layers: usize::MAX,
            use_sliding_window: false,
            num_experts: 0,
            num_experts_used: 0,
            expert_ffn_size: 0,
            shared_expert_ffn_size: 0,
            expert_weights_scale: 1.0,
        }
    }

    fn synthetic_weights(cfg: &Qwen3Config) -> WeightMap {
        let h = cfg.hidden_size;
        let q_dim = cfg.q_proj_dim();
        let kv_dim = cfg.kv_proj_dim();
        let int_dim = cfg.intermediate_size;
        let dh = cfg.head_dim;
        let mut t: HashMap<String, (Vec<f32>, Vec<usize>)> = HashMap::new();
        let z = |n: usize| vec![0.0f32; n];
        t.insert(
            "model.embed_tokens.weight".into(),
            (z(cfg.vocab_size * h), vec![cfg.vocab_size, h]),
        );
        let lp = "model.layers.0";
        t.insert(format!("{lp}.input_layernorm.weight"), (z(h), vec![h]));
        t.insert(
            format!("{lp}.post_attention_layernorm.weight"),
            (z(h), vec![h]),
        );
        t.insert(
            format!("{lp}.self_attn.q_proj.weight"),
            (z(q_dim * h), vec![q_dim, h]),
        );
        t.insert(
            format!("{lp}.self_attn.k_proj.weight"),
            (z(kv_dim * h), vec![kv_dim, h]),
        );
        t.insert(
            format!("{lp}.self_attn.v_proj.weight"),
            (z(kv_dim * h), vec![kv_dim, h]),
        );
        t.insert(
            format!("{lp}.self_attn.o_proj.weight"),
            (z(h * q_dim), vec![h, q_dim]),
        );
        t.insert(format!("{lp}.self_attn.q_norm.weight"), (z(dh), vec![dh]));
        t.insert(format!("{lp}.self_attn.k_norm.weight"), (z(dh), vec![dh]));
        t.insert(
            format!("{lp}.mlp.gate_proj.weight"),
            (z(int_dim * h), vec![int_dim, h]),
        );
        t.insert(
            format!("{lp}.mlp.up_proj.weight"),
            (z(int_dim * h), vec![int_dim, h]),
        );
        t.insert(
            format!("{lp}.mlp.down_proj.weight"),
            (z(h * int_dim), vec![h, int_dim]),
        );
        t.insert("model.norm.weight".into(), (z(h), vec![h]));
        t.insert(
            "lm_head.weight".into(),
            (z(cfg.vocab_size * h), vec![cfg.vocab_size, h]),
        );
        WeightMap::from_tensors(t)
    }

    /// Two layers with distinguishable weights, so a tap can be checked by
    /// value rather than by shape.
    fn tiny_cfg_2l() -> Qwen3Config {
        Qwen3Config {
            num_hidden_layers: 2,
            ..tiny_cfg()
        }
    }

    fn synthetic_weights_2l(cfg: &Qwen3Config) -> WeightMap {
        let h = cfg.hidden_size;
        let q_dim = cfg.q_proj_dim();
        let kv_dim = cfg.kv_proj_dim();
        let int_dim = cfg.intermediate_size;
        let dh = cfg.head_dim;
        let mut t: HashMap<String, (Vec<f32>, Vec<usize>)> = HashMap::new();
        // Deterministic, non-zero: all-zero weights would make every layer's
        // residual identical and a tap test vacuous.
        let r = |n: usize, salt: u64| -> Vec<f32> {
            let mut st = salt.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
            (0..n)
                .map(|_| {
                    st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    (((st >> 40) as f32 / (1u32 << 23) as f32) - 1.0) * 0.1
                })
                .collect()
        };
        t.insert(
            "model.embed_tokens.weight".into(),
            (r(cfg.vocab_size * h, 1), vec![cfg.vocab_size, h]),
        );
        for i in 0..cfg.num_hidden_layers {
            let lp = format!("model.layers.{i}");
            let s = i as u64 + 2;
            t.insert(
                format!("{lp}.input_layernorm.weight"),
                (vec![1.0; h], vec![h]),
            );
            t.insert(
                format!("{lp}.post_attention_layernorm.weight"),
                (vec![1.0; h], vec![h]),
            );
            t.insert(
                format!("{lp}.self_attn.q_proj.weight"),
                (r(q_dim * h, s * 10), vec![q_dim, h]),
            );
            t.insert(
                format!("{lp}.self_attn.k_proj.weight"),
                (r(kv_dim * h, s * 11), vec![kv_dim, h]),
            );
            t.insert(
                format!("{lp}.self_attn.v_proj.weight"),
                (r(kv_dim * h, s * 12), vec![kv_dim, h]),
            );
            t.insert(
                format!("{lp}.self_attn.o_proj.weight"),
                (r(h * q_dim, s * 13), vec![h, q_dim]),
            );
            t.insert(
                format!("{lp}.self_attn.q_norm.weight"),
                (vec![1.0; dh], vec![dh]),
            );
            t.insert(
                format!("{lp}.self_attn.k_norm.weight"),
                (vec![1.0; dh], vec![dh]),
            );
            t.insert(
                format!("{lp}.mlp.gate_proj.weight"),
                (r(int_dim * h, s * 14), vec![int_dim, h]),
            );
            t.insert(
                format!("{lp}.mlp.up_proj.weight"),
                (r(int_dim * h, s * 15), vec![int_dim, h]),
            );
            t.insert(
                format!("{lp}.mlp.down_proj.weight"),
                (r(h * int_dim, s * 16), vec![h, int_dim]),
            );
        }
        t.insert("model.norm.weight".into(), (vec![1.0; h], vec![h]));
        t.insert(
            "lm_head.weight".into(),
            (r(cfg.vocab_size * h, 99), vec![cfg.vocab_size, h]),
        );
        WeightMap::from_tensors(t)
    }

    /// Taps come after logits + K/V, one per requested layer, ascending.
    #[test]
    fn decode_tap_layers_append_one_output_each() {
        let cfg = tiny_cfg_2l();
        let mut wm = synthetic_weights_2l(&cfg);
        let opts = Qwen3DecodeOpts {
            batch: 1,
            past_seq: 2,
            tap_layers: vec![1, 0, 1], // unsorted + duplicate on purpose
            ..Default::default()
        };
        let built = build_qwen3_decode_built(&cfg, &mut wm, &opts).unwrap();
        let hir = built.into_hir().unwrap();
        // logits + K/V per layer + one tap per DISTINCT in-range layer.
        assert_eq!(hir.outputs.len(), 1 + 2 * cfg.num_hidden_layers + 2);
    }

    /// Out-of-range tap ids are dropped, not fatal — a drafter's
    /// `target_layers` may name a depth this config does not have.
    #[test]
    fn decode_tap_layers_out_of_range_are_dropped() {
        let cfg = tiny_cfg_2l();
        let mut wm = synthetic_weights_2l(&cfg);
        let opts = Qwen3DecodeOpts {
            batch: 1,
            past_seq: 2,
            tap_layers: vec![0, 99],
            ..Default::default()
        };
        let built = build_qwen3_decode_built(&cfg, &mut wm, &opts).unwrap();
        let hir = built.into_hir().unwrap();
        assert_eq!(hir.outputs.len(), 1 + 2 * cfg.num_hidden_layers + 1);
    }

    /// **The tap must be the residual stream, not just a tensor of the right
    /// shape.** Layer 0's input is the token embedding by definition, so that
    /// row is checkable against the weight table; layer 1's must differ, or the
    /// tap is the same node repeated.
    #[test]
    fn decode_tap_is_the_layer_input_residual() {
        use rlx_runtime::{Device, Session};

        let cfg = tiny_cfg_2l();
        let h = cfg.hidden_size;
        let mut wm = synthetic_weights_2l(&cfg);
        let embed = wm.take("model.embed_tokens.weight").unwrap().0;
        let mut wm = synthetic_weights_2l(&cfg);

        let opts = Qwen3DecodeOpts {
            batch: 1,
            past_seq: 2,
            tap_layers: vec![0, 1],
            ..Default::default()
        };
        let built = build_qwen3_decode_built(&cfg, &mut wm, &opts).unwrap();
        let (graph, params) = built.into_graph_parts().unwrap();
        let n_out = graph.outputs.len();
        let mut c = Session::new(Device::Cpu).compile(graph);
        for (k, v) in &params {
            c.set_param(k, v);
        }

        let token = 7usize;
        let half = cfg.head_dim / 2;
        let past = vec![0.0f32; 2 * cfg.kv_proj_dim()];
        let mut inputs: Vec<(String, Vec<f32>)> = vec![
            ("input_ids".into(), vec![token as f32]),
            ("rope_cos".into(), vec![1.0; half]),
            ("rope_sin".into(), vec![0.0; half]),
        ];
        for i in 0..cfg.num_hidden_layers {
            inputs.push((format!("past_k_{i}"), past.clone()));
            inputs.push((format!("past_v_{i}"), past.clone()));
        }
        let refs: Vec<(&str, &[f32])> = inputs
            .iter()
            .map(|(n, d)| (n.as_str(), d.as_slice()))
            .collect();
        let out = c.run(&refs);

        let tap0 = &out[n_out - 2];
        let tap1 = &out[n_out - 1];
        assert_eq!(tap0.len(), h, "tap is one hidden row per decoded token");

        // Layer 0's residual input IS the embedding row for this token.
        let want = &embed[token * h..(token + 1) * h];
        for (i, (g, w)) in tap0.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() < 1e-5,
                "tap[layer 0][{i}] = {g}, embedding row = {w}"
            );
        }
        // Layer 1 saw a whole transformer block; it cannot match layer 0.
        let delta: f32 = tap0.iter().zip(tap1).map(|(a, b)| (a - b).abs()).sum();
        assert!(delta > 1e-4, "layer 1 tap equals layer 0 (delta {delta})");
    }

    #[test]
    fn prefill_flow_builds() {
        let cfg = tiny_cfg();
        let mut wm = synthetic_weights(&cfg);
        let built = Qwen3Flow::for_prefill(&cfg, 1, 4).build(&mut wm).unwrap();
        assert_eq!(built.primary_shape().rank(), 3);
    }

    #[test]
    fn prefill_flow_export_kv_qk() {
        let cfg = tiny_cfg();
        let mut wm = synthetic_weights(&cfg);
        let built = Qwen3Flow::for_prefill(&cfg, 1, 4)
            .export_qk()
            .build(&mut wm)
            .unwrap();
        let hir = built.into_hir().unwrap();
        // primary + K/V + Q/K per layer
        assert_eq!(hir.outputs.len(), 1 + 4 * cfg.num_hidden_layers);
    }

    #[test]
    fn prefill_flow_export_kv() {
        let cfg = tiny_cfg();
        let mut wm = synthetic_weights(&cfg);
        let built = Qwen3Flow::for_prefill(&cfg, 1, 4)
            .export_kv()
            .build(&mut wm)
            .unwrap();
        let hir = built.into_hir().unwrap();
        assert!(hir.outputs.len() >= 3);
    }

    #[test]
    fn decode_flow_builds() {
        let cfg = tiny_cfg();
        let mut wm = synthetic_weights(&cfg);
        let built = Qwen3Flow::for_decode(&cfg, 1, 4).build(&mut wm).unwrap();
        let hir = built.into_hir().unwrap();
        assert!(hir.outputs.len() >= 3, "logits + new K/V");
    }

    /// The in-place KV contract must stay WIRED, not merely implemented.
    ///
    /// This optimisation landed once and then silently reverted: the decode
    /// layer started gating `Op::KvAppend` on the cache contract, neither decode
    /// flow was migrated to `bind_decode_inputs_with_capacity`, and the runner
    /// went on setting a flag nothing read any more. No test failed — decode
    /// just quietly went back to `concat`-copying the whole O(context) cache
    /// every token (measured 16% of decode GPU time at ctx 256, 30% at 1024,
    /// ~33% at 2048). Only a graph-level assertion catches that class of
    /// regression, because the slow path is perfectly CORRECT.
    #[test]
    fn decode_graph_appends_kv_in_place() {
        let cfg = tiny_cfg();
        let mut wm = synthetic_weights(&cfg);
        let past_seq = 4;
        let opts = Qwen3DecodeOpts {
            batch: 1,
            past_seq,
            ..Default::default()
        };
        let (graph, _) = build_qwen3_decode_graph(&cfg, &mut wm, &opts).unwrap();

        let appends = graph
            .nodes()
            .iter()
            .filter(|n| matches!(n.op, rlx_ir::Op::KvAppend { .. }))
            .count();
        assert_eq!(
            appends,
            2 * cfg.num_hidden_layers,
            "decode fell back to concat: expected one KvAppend per K and per V cache"
        );

        // The other half of the contract. A spare row without the op, or the op
        // without the spare row, is the silent-corruption case `kv_spare_rows`
        // documents — so assert the shape too, not just the op.
        let past_k = graph.input_id("past_k_0").expect("past_k_0 input");
        assert_eq!(
            graph.node(past_k).shape.dim(1).unwrap_static(),
            past_seq + 1,
            "cache must declare the spare row the in-place append writes into"
        );
    }

    /// `batch > 1` cannot alias a `[batch, seq, kv_dim]` cache at axis 1 (the
    /// `[..pos + 1]` prefix is strided), so batched decode must stay on `concat`
    /// — and must not declare a spare row nothing ever writes.
    #[test]
    fn batched_decode_graph_keeps_concat() {
        let cfg = tiny_cfg();
        let mut wm = synthetic_weights(&cfg);
        let past_seq = 4;
        let opts = Qwen3DecodeOpts {
            batch: 2,
            past_seq,
            ..Default::default()
        };
        let (graph, _) = build_qwen3_decode_graph(&cfg, &mut wm, &opts).unwrap();
        assert!(
            !graph
                .nodes()
                .iter()
                .any(|n| matches!(n.op, rlx_ir::Op::KvAppend { .. })),
            "batched decode must not emit KvAppend: the strided prefix cannot alias"
        );
        let past_k = graph.input_id("past_k_0").expect("past_k_0 input");
        assert_eq!(
            graph.node(past_k).shape.dim(1).unwrap_static(),
            past_seq,
            "batched cache must not carry an unused spare row"
        );
    }

    #[test]
    fn decode_flow_export_qk() {
        let cfg = tiny_cfg();
        let mut wm = synthetic_weights(&cfg);
        let opts = Qwen3DecodeOpts {
            batch: 1,
            past_seq: 4,
            export_qk: true,
            tap_layers: Vec::new(),
            ..Default::default()
        };
        let built = build_qwen3_decode_built(&cfg, &mut wm, &opts).unwrap();
        let hir = built.into_hir().unwrap();
        assert_eq!(hir.outputs.len(), 1 + 4 * cfg.num_hidden_layers);
    }
}
