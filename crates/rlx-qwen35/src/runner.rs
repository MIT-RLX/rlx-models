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

//! High-level runner for Qwen3.5 / Qwen3.6 (qwen35 architecture).

use crate::cache::{
    Qwen35DecodeCache, Qwen35LayerState, advance_cache_from_decode_outputs,
    advance_cache_from_decode_outputs_n, advance_cache_resident_inplace, build_verify_bias_mask,
    decode_step_feeds, decode_step_feeds_resident, full_attn_kv_f32, last_token_indices,
    logit_output_count, maybe_pack_full_attn_kv, pack_input_ids, pad_kv_to_bucket, pad_kv_to_rows,
    recurrent_output_count, seed_cache_from_outputs, trunk_layer_kinds, zero_prompt_padding_kv,
    zero_recurrent_inputs,
};
use crate::capabilities::validate_device;
use crate::config::Qwen35Config;
use crate::encode_prompt_auto;
use crate::hf;
use crate::lm_head::{
    greedy_lm_head_argmax, lm_head_logits_row, sample_lm_cap, sample_lm_head_from_hidden,
};
use crate::moe_offload::{MoeOffloadState, build_moe_offload};
use crate::moe_store::{build_moe_expert_store, moe_host_bind_from_store};
use crate::rope::{mrope_prefill_feeds, mrope_row_for_sections, text_section_pos};
use crate::vision::{
    MmProjConfig, MmProjWeights, MultimodalPrefill, MultimodalPrompt, Qwen35VisionEncoder,
    load_vision_encoder,
};
use crate::weights::Qwen35Weights;
use crate::{
    PackedParams, build_qwen35_decode_hir_dynamic_ext, build_qwen35_decode_hir_ext,
    build_qwen35_hir_sized_ext, build_qwen35_prefill_cache_hir_dynamic_ext,
    build_qwen35_prefill_hidden_cache_hir_dynamic_ext, build_qwen35_prefill_hidden_cache_hir_ext,
    build_qwen35_verify_hir,
};
use rlx_core::WeightLoader;
use rlx_runtime::MoeExpertStore;

fn push_moe_residency(compiled: &mut rlx_runtime::CompiledGraph, layers: &[Vec<bool>]) {
    let refs: Vec<&[bool]> = layers.iter().map(|m| m.as_slice()).collect();
    compiled.set_moe_resident_experts_per_layer(&refs);
}

/// Minimal NumPy `.npy` writer for F32 row-major dumps (layer parity).
fn write_npy_f32_row_major(path: &Path, rows: usize, cols: usize, data: &[f32]) -> Result<()> {
    use std::io::Write;
    anyhow::ensure!(
        data.len() == rows * cols,
        "npy len {} != {rows}*{cols}",
        data.len()
    );
    let header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {cols}), }}");
    let mut header_bytes = header.into_bytes();
    while (10 + header_bytes.len() + 1) % 16 != 0 {
        header_bytes.push(b' ');
    }
    header_bytes.push(b'\n');
    let mut file = std::fs::File::create(path)?;
    file.write_all(b"\x93NUMPY\x01\x00")?;
    file.write_all(&(header_bytes.len() as u16).to_le_bytes())?;
    file.write_all(&header_bytes)?;
    for &x in data {
        file.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

fn refresh_moe_from_capture(
    mo: &mut MoeOffloadState,
    store: Option<&MoeExpertStore>,
    compiled: &mut rlx_runtime::CompiledGraph,
    layer_indices: &[Vec<u32>],
    denoise_step: usize,
    is_prefill_block: bool,
) -> bool {
    let refreshed = if let Some(store) = store {
        mo.refresh_from_capture_with_store(store, layer_indices, denoise_step, is_prefill_block)
    } else {
        mo.refresh_from_capture(layer_indices, denoise_step, is_prefill_block)
    };
    if refreshed {
        push_moe_residency(compiled, &mo.per_layer_resident_masks());
    }
    refreshed
}
use crate::execution::{
    Qwen35CompileCache, decode_config, get_or_specialize_hir_with_options, hidden_prefill_config,
    prefill_config,
};
use crate::flow::{Qwen35PrefillCacheOpts, build_qwen35_prefill_cache_built};
use crate::profile::{qwen35_profile_default, qwen35_profile_near_weights};
use anyhow::{Context, Result, anyhow, bail};
use rlx_core::flow_bridge::{
    compile_options_for_packed_gguf_prefill_with_profile, compile_options_from_profile,
};
use rlx_core::gguf_support::{GgufModelFamily, resolve_weights_file};
use rlx_core::weight_loader::GgufLoader;
use rlx_core::{packed_prefill_active_extent_enabled, run_packed_prefill};
use rlx_flow::ModelExecutionConfig;
use rlx_flow::{CompileProfile, ExecutionPreset};
use rlx_ir::CompilationMode;
use rlx_ir::logical_kernel::KernelDispatchConfig;
use rlx_qwen3::sampling::{SampleOpts, sample_token_at};
use rlx_runtime::compile_cache::BucketedCompileCache;
use rlx_runtime::{AotCache, CompileOptions, Device, Session, trim_accelerator_arena_pool};
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use web_time::Instant;

/// Source for the Qwen3.5 / 3.6 config. Mirrors `Qwen3ConfigSource`
/// so callers using `Qwen35RunnerBuilder` have the same shape as
/// `Qwen3RunnerBuilder` (PLAN.md M1).
///
/// `JsonFile` and `Explicit` are wired into the future safetensors
/// load path (catalog rows: `qwen35-{4b,9b,27b}-hauhau-aggressive`).
/// Until the safetensors load lands, `build()` errors with a clear
/// M1 follow-up message when these variants are used.
/// Alias of `rlx_runtime::ConfigSource<Qwen35Config>`. `JsonFile` /
/// `Explicit` variants are wired into the future safetensors load path
/// (catalog rows: `qwen35-{4b,9b,27b}-hauhau-aggressive`). Until that
/// path lands, `build()` errors with a clear M1 follow-up message when
/// these variants are used.
pub type Qwen35ConfigSource = rlx_runtime::ConfigSource<Qwen35Config>;

#[derive(Default, Debug)]
pub struct Qwen35RunnerBuilder {
    /// A GGUF already in memory ([`Self::gguf_loader`]); takes the place of
    /// `weights` where there is no file system (the browser).
    gguf_loader: Option<InMemoryGguf>,
    weights: Option<PathBuf>,
    config: Option<Qwen35ConfigSource>,
    device: Option<Device>,
    max_seq: Option<usize>,
    /// Compile static prefill at this seq (≤ max_seq). `--fast` sets this to
    /// the prompt length so prefill GEMMs are not padded to decode capacity.
    prefill_seq: Option<usize>,
    enable_mtp: bool,
    last_logits_only: bool,
    /// `None` = auto-detect (packed when GGUF ≥ 256 MB to avoid the
    /// F32-dequant memory explosion — a 4B Q3_K_S file is ~2 GB on
    /// disk but ~16 GB dense-F32). `Some(true)` / `Some(false)` are
    /// explicit user overrides.
    packed_weights: Option<bool>,
    runtime_mrope: bool,
    mrope_interleaved: Option<bool>,
    mrope_section_positions: Option<Vec<[usize; 4]>>,
    batch: Option<usize>,
    bucketed_decode: Option<bool>,
    /// Emit/consume MTP logits on the prefill-cache + decode path (draft speculator).
    mtp_logits_path: bool,
    fast_mtp: bool,
    /// Skip LM head in decode graphs; argmax on host (default: true).
    fast_greedy_lm_head: Option<bool>,
    /// Persist optimized LIR under this directory (warm-start / AOT).
    aot_cache_dir: Option<PathBuf>,
    /// Compile prefill once with `sym::SEQ`, specialize per prompt length.
    dynamic_prefill: bool,
    /// Compile decode once with `sym::PAST_SEQ`, specialize per prefix length.
    dynamic_decode: bool,
    inline_weights: Option<(Qwen35Config, Qwen35Weights)>,
    /// Optional mmproj GGUF for VLM vision encoding.
    mmproj: Option<PathBuf>,
    /// Inline mmproj weights (tests; mutually exclusive with [`Self::mmproj`]).
    inline_mmproj: Option<(crate::vision::MmProjConfig, crate::vision::MmProjWeights)>,
    /// Skip auto-loading HF `model.visual.*` (text-only / low-mem probes).
    skip_auto_mmproj: bool,
    /// Override tier-1 prefill profile (else `qwen35.rlx.toml` or defaults).
    prefill_profile: Option<CompileProfile>,
    /// Override tier-1 decode profile.
    decode_profile: Option<CompileProfile>,
    /// TIDE-style cap on GPU-resident experts per MoE layer (`max_gpu_experts_per_layer`).
    max_gpu_experts_per_layer: Option<usize>,
    /// Unified RAM / VRAM budget for auto expert cap (optional).
    moe_memory_budget_bytes: Option<usize>,
    /// Refresh expert placement every N decode/denoise steps (TIDE `jump_steps` τ).
    expert_refresh_every_decode_steps: Option<usize>,
    /// TIDE `jump_steps` alias (preferred name).
    jump_steps: Option<usize>,
    /// TIDE `reserve_vram_gb` (default 1.5).
    reserve_vram_gb: Option<f64>,
    /// TIDE `collect_stats` on MoE forwards.
    moe_collect_stats: bool,
    /// Build hidden-state prefill graphs without loading mmproj (Gepard TTS).
    hidden_prefill: bool,
    /// Force host-gathered `inputs_embeds` on decode (custom per-step embeddings).
    force_host_embed: bool,
    /// Skip eager decode/predict warm (Gepard / low-mem).
    skip_warm: bool,
    /// Run only stage `.0` of `.1` of a layer pipeline ([`Self::pipeline_stage`]).
    pipeline_stage: Option<(usize, usize)>,
    /// Rows per step-at-a-time decode run ([`Self::decode_rows`]); 0 = 1.
    decode_rows: usize,
}

impl Qwen35RunnerBuilder {
    pub fn weights(mut self, path: impl Into<PathBuf>) -> Self {
        self.weights = Some(path.into());
        self
    }

    /// Build from a GGUF already parsed into memory instead of a path —
    /// `GgufLoader::from_gguf_file(GgufFile::from_reader(&mut Cursor::new(bytes))?)`.
    /// Quantized weights stay packed (`DequantMatMul`); nothing is expanded to
    /// f32 on the host, which is what lets Qwen3.5-0.8B fit in a wasm32 page.
    pub fn gguf_loader(mut self, loader: GgufLoader) -> Self {
        self.gguf_loader = Some(InMemoryGguf(loader));
        self
    }

    /// Source for the Qwen3.5 / 3.6 config. Default
    /// `Qwen35ConfigSource::Embedded` (GGUF metadata). PLAN.md M1
    /// — `JsonFile` / `Explicit` reserve the API shape for the
    /// safetensors load path; today they error in `build()` with a
    /// follow-up message.
    pub fn config(mut self, src: Qwen35ConfigSource) -> Self {
        self.config = Some(src);
        self
    }

    /// Convenience: explicit `Qwen35Config` (shorthand for
    /// `.config(Qwen35ConfigSource::Explicit(cfg))`).
    pub fn config_value(self, cfg: Qwen35Config) -> Self {
        self.config(Qwen35ConfigSource::Explicit(cfg))
    }
    pub fn device(mut self, d: Device) -> Self {
        self.device = Some(d);
        self
    }
    pub fn max_seq(mut self, n: usize) -> Self {
        self.max_seq = Some(n);
        self
    }

    /// [`Self::max_seq`] from an `Option`, leaving the default on `None`.
    /// For callers forwarding an optional context (`LmBuildOptions::max_seq`).
    pub fn max_seq_opt(mut self, n: Option<usize>) -> Self {
        if let Some(n) = n {
            self.max_seq = Some(n);
        }
        self
    }

    /// Compile the static prefill graph at `n` (must be ≤ [`Self::max_seq`]).
    /// Decode capacity stays at `max_seq`. Used by `--fast` so a short prompt
    /// does not pay full-`max_seq` packed GEMMs.
    pub fn prefill_seq(mut self, n: usize) -> Self {
        self.prefill_seq = Some(n);
        self
    }

    pub fn enable_mtp(mut self, on: bool) -> Self {
        self.enable_mtp = on;
        self
    }
    pub fn last_logits_only(mut self, on: bool) -> Self {
        self.last_logits_only = on;
        self
    }
    pub fn packed_weights(mut self, on: bool) -> Self {
        self.packed_weights = Some(on);
        self
    }
    /// Use runtime MRoPE cos/sin inputs instead of a baked table. Required
    /// for multimodal prompts where section positions differ from `[p,p,p,0]`.
    pub fn runtime_mrope(mut self, on: bool) -> Self {
        self.runtime_mrope = on;
        self
    }
    /// Override whether M-RoPE sections are interleaved (`t h w t h w …`)
    /// rather than contiguous. A GGUF does not record it — llama.cpp derives
    /// it from the architecture (`qwen35` → `LLAMA_ROPE_TYPE_IMROPE`), and
    /// [`Qwen35Config::from_gguf`] leaves it off — so a caller feeding real
    /// 2-D image positions through a GGUF trunk sets it here. Text-only
    /// prompts (`t = h = w`) rotate the same either way.
    pub fn mrope_interleaved(mut self, on: bool) -> Self {
        self.mrope_interleaved = Some(on);
        self
    }
    /// Per-token MRoPE section positions `[t,h,w,extra]` (length = prompt seq).
    pub fn mrope_section_positions(mut self, positions: Vec<[usize; 4]>) -> Self {
        self.mrope_section_positions = Some(positions);
        self
    }
    /// Batch size for compiled graphs (default 1).
    pub fn batch(mut self, n: usize) -> Self {
        self.batch = Some(n);
        self
    }
    /// Use power-of-two bucketed decode compile cache (default: true).
    pub fn bucketed_decode(mut self, on: bool) -> Self {
        self.bucketed_decode = Some(on);
        self
    }
    /// Use MTP head logits on prefill-cache seeding and decode steps.
    pub fn mtp_logits_path(mut self, on: bool) -> Self {
        self.mtp_logits_path = on;
        self
    }
    /// Trim MTP LM head to 32K vocab (llama.cpp FastMTP draft path).
    pub fn fast_mtp(mut self, on: bool) -> Self {
        self.fast_mtp = on;
        self
    }
    /// Decode without graph LM head — host argmax over tied embedding.
    ///
    /// Default is **on** for CPU / small models. For packed GGUF on discrete
    /// GPUs the host Q1/K-quant vocab scan is minute-scale (Bonsai-27B), so
    /// the builder defaults to **off** and keeps the LM head in the decode
    /// graph (fused on-device GEMV).
    pub fn fast_greedy_lm_head(mut self, on: bool) -> Self {
        self.fast_greedy_lm_head = Some(on);
        self
    }
    /// Cache optimized LIR on disk for faster subsequent runs.
    pub fn aot_cache_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.aot_cache_dir = Some(path.into());
        self
    }
    /// Use dynamic prefill specialization (symbolic seq; batch=1).
    pub fn dynamic_prefill(mut self, on: bool) -> Self {
        self.dynamic_prefill = on;
        self
    }
    /// Use dynamic decode specialization (symbolic past_seq; batch=1).
    pub fn dynamic_decode(mut self, on: bool) -> Self {
        self.dynamic_decode = on;
        self
    }
    /// Supply config + weights directly (tests/benches; no GGUF on disk).
    pub fn inline_weights(mut self, cfg: Qwen35Config, weights: Qwen35Weights) -> Self {
        self.inline_weights = Some((cfg, weights));
        self
    }

    /// Compile hidden-state prefill graphs without mmproj (Gepard / custom embed prefill).
    /// The token-id prefill graph then compiles on its first prompt rather
    /// than at build.
    pub fn hidden_prefill(mut self, on: bool) -> Self {
        self.hidden_prefill = on;
        self
    }

    /// Always feed decode `inputs_embeds` from the host (required for custom embeddings).
    pub fn force_host_embed(mut self, on: bool) -> Self {
        self.force_host_embed = on;
        self
    }

    /// Skip warming decode buckets / predict graph at build time.
    /// Load and run only stage `index` of a `count`-stage layer pipeline: a
    /// contiguous run of whole `full_attention_interval` groups of trunk
    /// layers ([`pipeline_stage_layers`]), renumbered from `blk.0`, plus the
    /// token embedding (first stage) and the final norm and LM head (last
    /// stage). Every other tensor is dropped from the GGUF, so the stage holds
    /// roughly `1/count` of the weights. Drive it with [`Qwen35Runner::stage_prefill`]
    /// and [`Qwen35Runner::stage_decode`], passing each stage's
    /// [`StageOutput::Hidden`] to the next. GGUF only; batch 1; no MTP.
    pub fn pipeline_stage(mut self, index: usize, count: usize) -> Self {
        self.pipeline_stage = Some((index, count));
        self
    }

    pub fn skip_warm(mut self, on: bool) -> Self {
        self.skip_warm = on;
        self
    }

    /// Run step-at-a-time decode ([`Qwen35Runner::stage_rows`]) as fixed
    /// `rows`-row graphs: up to `rows` tokens per run — several prompt
    /// tokens at once, or a token and the drafts that follow it for a
    /// speculative check — at somewhat more than the cost of one. Rows past
    /// a step's real ones are padding the graph leaves out of the state.
    /// Batch 1; 1 (the default) keeps one-token decode.
    pub fn decode_rows(mut self, rows: usize) -> Self {
        self.decode_rows = rows;
        self
    }

    /// Load vision encoder weights from an mmproj GGUF (enables multimodal prefill).
    pub fn mmproj(mut self, path: impl Into<PathBuf>) -> Self {
        self.mmproj = Some(path.into());
        self
    }

    /// Do not auto-attach HF vision weights from the model dir (text-only).
    pub fn skip_auto_mmproj(mut self, on: bool) -> Self {
        self.skip_auto_mmproj = on;
        self
    }

    /// Supply mmproj config + weights directly (tests; no mmproj GGUF on disk).
    pub fn inline_mmproj(
        mut self,
        cfg: crate::vision::MmProjConfig,
        weights: crate::vision::MmProjWeights,
    ) -> Self {
        self.inline_mmproj = Some((cfg, weights));
        self
    }

    /// Override tier-1 compile profiles (skips `qwen35.rlx.toml` discovery).
    pub fn with_compile_profiles(
        mut self,
        prefill: CompileProfile,
        decode: CompileProfile,
    ) -> Self {
        self.prefill_profile = Some(prefill);
        self.decode_profile = Some(decode);
        self
    }

    /// Enable MoE expert offload (TIDE). Caps GPU-resident experts per layer; remainder on host.
    pub fn max_gpu_experts_per_layer(mut self, n: usize) -> Self {
        self.max_gpu_experts_per_layer = Some(n);
        self
    }

    /// Memory budget for automatic expert cap (macOS: unified RAM when unset).
    pub fn moe_memory_budget_bytes(mut self, bytes: usize) -> Self {
        self.moe_memory_budget_bytes = Some(bytes);
        self
    }

    /// Refresh expert GPU set every N decode steps (TIDE `jump_steps` for AR).
    pub fn expert_refresh_every_decode_steps(mut self, n: usize) -> Self {
        self.expert_refresh_every_decode_steps = Some(n);
        self.jump_steps = Some(n);
        self
    }

    /// TIDE `jump_steps` (τ): refresh expert placement every N denoise/decode steps.
    pub fn jump_steps(mut self, n: usize) -> Self {
        self.jump_steps = Some(n);
        self.expert_refresh_every_decode_steps = Some(n);
        self
    }

    /// TIDE `reserve_vram_gb` for GPU expert budget sizing (default 1.5).
    pub fn reserve_vram_gb(mut self, gb: f64) -> Self {
        self.reserve_vram_gb = Some(gb);
        self
    }

    /// TIDE `collect_stats` — aggregate token/compute counters per forward.
    pub fn moe_collect_stats(mut self, on: bool) -> Self {
        self.moe_collect_stats = on;
        self
    }

    /// TIDE `enable_predictive_expert_offload(max_gpu_experts_per_layer=…)`.
    pub fn enable_predictive_expert_offload(mut self, max_gpu_experts_per_layer: usize) -> Self {
        self.max_gpu_experts_per_layer = Some(max_gpu_experts_per_layer);
        self
    }

    pub fn build(self) -> Result<Qwen35Runner> {
        let rows = self.decode_rows.max(1);
        let mut runner = self.build_inner()?;
        if rows > 1 {
            if runner.batch != 1 || runner.decode_compile_cache.is_none() {
                bail!("qwen35: decode_rows needs batch 1 and bucketed decode");
            }
            if rows > 8 {
                bail!("qwen35: decode_rows is at most 8 (the GEMV kernels' row group)");
            }
            // Graphs compiled while building (warm-up) are one-row graphs.
            if let Some(cache) = runner.decode_compile_cache.as_mut() {
                cache.clear_compiled();
            }
            runner.decode_rows = rows;
        }
        Ok(runner)
    }

    fn build_inner(mut self) -> Result<Qwen35Runner> {
        let device = self.device.unwrap_or(Device::Cpu);
        let max_seq = self.max_seq.unwrap_or(128);
        let prefill_seq = self.prefill_seq.unwrap_or(max_seq).clamp(1, max_seq);
        if self.prefill_seq.is_some() && prefill_seq < max_seq {
            eprintln!("[qwen35] prefill_seq={prefill_seq} (decode max_seq={max_seq})");
        }
        let batch = self.batch.unwrap_or(1);
        if batch == 0 {
            bail!("qwen35: batch must be >= 1");
        }
        if let Some((index, count)) = self.pipeline_stage {
            if index >= count {
                bail!("qwen35: pipeline stage {index} of {count}");
            }
            if batch != 1 || self.enable_mtp || self.mtp_logits_path {
                bail!("qwen35: a pipeline stage runs batch 1 without MTP");
            }
            if self.inline_weights.is_some() {
                bail!("qwen35: pipeline_stage needs a GGUF (path or gguf_loader)");
            }
            // Every stage but the first takes hidden states, not token ids.
            self.force_host_embed = true;
        }

        // PLAN.md M1: safetensors load path for HauhauCS catalog rows
        // (and any other Qwen3.5 / 3.6 HF safetensors checkpoint,
        // including nested multimodal Fara / Qwen3.5-VL model dirs).
        // When the caller picks `JsonFile(p)` or `Explicit(cfg)`, we
        // detect a safetensors weights path, parse the HF config (or
        // use the explicit one), open the file via the weight registry,
        // wrap it in `HfTranslatingLoader` so GGUF-named lookups
        // succeed against HF tensor names, and run the standard
        // `Qwen35Weights::from_loader` drain.
        //
        // With no config source, an HF directory (`config.json`, safetensors,
        // no `.gguf`) such as `Qwen/Qwen3.5-0.8B` takes this path too, reading
        // its own `config.json`.
        let detected_hf = match (self.config.as_ref(), self.weights.as_deref()) {
            (None | Some(Qwen35ConfigSource::Embedded), Some(w)) => hf_config_path(w),
            _ => None,
        };
        let config_src = detected_hf
            .clone()
            .map(Qwen35ConfigSource::JsonFile)
            .or_else(|| self.config.clone());
        if let Some(src) = config_src.as_ref()
            && !matches!(src, Qwen35ConfigSource::Embedded)
        {
            if self.pipeline_stage.is_some() {
                bail!("qwen35: pipeline_stage needs a GGUF, not a safetensors checkpoint");
            }
            let weights_path = self
                .weights
                .as_ref()
                .ok_or_else(|| anyhow!("weights path required (call .weights(...))"))?
                .clone();
            if self.packed_weights == Some(true) {
                if detected_hf.is_none() {
                    bail!("qwen35: packed_weights requires GGUF; safetensors path is dequant-only");
                }
                eprintln!("[qwen35] HF safetensors dir: packed weights need GGUF, loading dense");
            }
            let (model_dir, resolved, mut mmap_loader) = load_hf_mmap_loader(&weights_path)?;
            let cfg = match src {
                Qwen35ConfigSource::Embedded => unreachable!(),
                Qwen35ConfigSource::JsonFile(p) => {
                    let mut cfg = Qwen35Config::from_hf_config_json(p)
                        .with_context(|| format!("qwen35: parse HF config {p:?}"))?;
                    // `from_hf_config_json` subtracts the MTP depth, which is
                    // right for a GGUF-derived layout but drops the last real
                    // layer of an HF checkpoint, where MTP is a separate
                    // `mtp.*` module (see `hf::hf_decoder_layer_count`).
                    let keys = mmap_loader.remaining_keys();
                    if let Some(found) = hf::hf_decoder_layer_count(keys.iter().map(String::as_str))
                    {
                        cfg.num_hidden_layers = found;
                        cfg.nextn_predict_layers = 0;
                    }
                    cfg
                }
                Qwen35ConfigSource::Explicit(cfg) => cfg.clone(),
            };
            if self.enable_mtp && cfg.nextn_predict_layers == 0 {
                bail!(
                    "qwen35: enable_mtp(true) but config has \
                     nextn_predict_layers=0 (no MTP heads to wire)"
                );
            }
            validate_device(&cfg, device, false)?;

            // Auto-attach HF vision tower when present and the caller
            // did not already supply mmproj / inline_mmproj.
            let mut inline_mmproj = self.inline_mmproj.clone();
            let mmproj_path = self.mmproj.clone();
            if !self.skip_auto_mmproj && mmproj_path.is_none() && inline_mmproj.is_none() {
                let cfg_path = match src {
                    Qwen35ConfigSource::JsonFile(p) => Some(p.clone()),
                    _ => {
                        let p = model_dir.join("config.json");
                        p.is_file().then_some(p)
                    }
                };
                if let Some(cp) = cfg_path.as_ref()
                    && let Ok(vcfg) = crate::vision::MmProjConfig::from_hf_config_json(cp)
                {
                    let has_visual = mmap_loader
                        .remaining_keys()
                        .iter()
                        .any(|k| k.starts_with("model.visual."));
                    if has_visual {
                        let t_vis = Instant::now();
                        let vweights =
                            crate::vision::MmProjWeights::from_hf_visual(&vcfg, &mut *mmap_loader)
                                .with_context(|| {
                                    format!("qwen35: load HF vision from {}", model_dir.display())
                                })?;
                        eprintln!(
                            "[qwen35] read HF vision weights in {:.2?} \
                             (layers={}, n_embd={}, llm_hidden={})",
                            t_vis.elapsed(),
                            vcfg.n_layer,
                            vcfg.n_embd,
                            vcfg.llm_hidden_size,
                        );
                        inline_mmproj = Some((vcfg, vweights));
                    }
                }
            }

            // HF stores `A_log`; the GGUF-shaped builder wants `-exp(A_log)`.
            let mut loader = hf::hf_weight_loader_for(mmap_loader, &cfg);
            let t = Instant::now();
            let weights = Qwen35Weights::from_loader(&mut loader, &cfg)?;
            eprintln!(
                "[qwen35] read safetensors weights in {:.2?} \
                 (layers={}, hidden={}) [mmap-on-take]",
                t.elapsed(),
                cfg.num_hidden_layers,
                cfg.hidden_size,
            );
            return finish_build(
                cfg,
                weights,
                resolved,
                None,
                device,
                max_seq,
                prefill_seq,
                batch,
                self.enable_mtp,
                self.last_logits_only,
                self.runtime_mrope,
                self.mrope_section_positions,
                self.bucketed_decode,
                self.mtp_logits_path,
                self.fast_mtp,
                self.fast_greedy_lm_head.unwrap_or(true),
                self.aot_cache_dir.clone(),
                self.dynamic_prefill,
                self.dynamic_decode,
                mmproj_path,
                inline_mmproj,
                self.prefill_profile,
                self.decode_profile,
                self.max_gpu_experts_per_layer,
                self.moe_memory_budget_bytes,
                self.jump_steps.or(self.expert_refresh_every_decode_steps),
                self.reserve_vram_gb.unwrap_or(1.5),
                self.moe_collect_stats,
                self.hidden_prefill,
                self.force_host_embed,
                self.skip_warm,
                false,
            );
        }

        if let Some((cfg, weights)) = self.inline_weights {
            if self.packed_weights == Some(true) {
                bail!("qwen35: inline_weights and packed_weights are mutually exclusive");
            }
            if self.enable_mtp && cfg.nextn_predict_layers == 0 {
                bail!(
                    "qwen35: enable_mtp(true) but config has \
                     nextn_predict_layers=0 (no MTP heads to wire)"
                );
            }
            if self.mmproj.is_some() && self.inline_mmproj.is_some() {
                bail!("qwen35: mmproj and inline_mmproj are mutually exclusive");
            }
            validate_device(&cfg, device, false)?;
            return finish_build(
                cfg,
                weights,
                PathBuf::new(),
                None,
                device,
                max_seq,
                prefill_seq,
                batch,
                self.enable_mtp,
                self.last_logits_only,
                self.runtime_mrope,
                self.mrope_section_positions,
                self.bucketed_decode,
                self.mtp_logits_path,
                self.fast_mtp,
                self.fast_greedy_lm_head.unwrap_or(true),
                self.aot_cache_dir.clone(),
                self.dynamic_prefill,
                self.dynamic_decode,
                self.mmproj.clone(),
                self.inline_mmproj,
                self.prefill_profile,
                self.decode_profile,
                self.max_gpu_experts_per_layer,
                self.moe_memory_budget_bytes,
                self.jump_steps.or(self.expert_refresh_every_decode_steps),
                self.reserve_vram_gb.unwrap_or(1.5),
                self.moe_collect_stats,
                self.hidden_prefill,
                self.force_host_embed,
                self.skip_warm,
                false,
            );
        }

        let in_memory = self.gguf_loader.take().map(|g| g.0);
        // An in-memory GGUF has no path; an empty one reads as "no file next to
        // the weights" everywhere downstream (profiles, re-reads, mmproj).
        let weights_path = if in_memory.is_some() {
            PathBuf::new()
        } else {
            resolve_weights_file(
                self.weights
                    .as_ref()
                    .ok_or_else(|| anyhow!("weights path required (call .weights(...))"))?,
            )?
        };
        let _t_total = Instant::now();
        let t = Instant::now();
        // Build the loader FIRST, then validate and read config off the file it
        // already parsed. `assert_gguf_family` used to parse its own copy, so
        // this prologue parsed the same GGUF twice — ~0.5s of the 1.45s
        // "loaded GGUF metadata" phase on a 0.5 GB checkpoint — to compare one
        // architecture string. `GgufLoader::file()`'s own docs ask callers not
        // to "re-parse 800+ tensor headers a second time"; this is that caller.
        let mut loader = match in_memory {
            Some(loader) => loader,
            None => GgufLoader::from_file(
                weights_path
                    .to_str()
                    .ok_or_else(|| anyhow!("non-utf8 weights path"))?,
            )?,
        };
        loader.include_mtp(true);
        rlx_core::assert_gguf_family_of(loader.file(), &weights_path, GgufModelFamily::Qwen35)?;
        if !Qwen35Config::gguf_attention_causal(loader.file()) {
            bail!(
                "qwen35: {} declares non-causal full attention \
                 (`attention.causal = false`), so it is a classifier, not a text \
                 generator; run it with its own crate (pplx-decider: `rlx-pplx-decider`)",
                weights_path.display()
            );
        }
        let mut cfg = Qwen35Config::from_gguf(loader.file())?;
        if let Some(on) = self.mrope_interleaved {
            cfg.mrope_interleaved = on;
        }
        let residual_out = match self.pipeline_stage {
            Some((index, count)) => {
                slice_pipeline_stage(&mut loader, &mut cfg, index, count)?;
                index + 1 < count
            }
            None => false,
        };
        eprintln!(
            "[qwen35] loaded GGUF metadata in {:.2?} \
             (layers={}, hidden={}, ssm_state={})",
            t.elapsed(),
            cfg.num_hidden_layers,
            cfg.hidden_size,
            cfg.ssm_state_size,
        );

        if self.enable_mtp && cfg.nextn_predict_layers == 0 {
            bail!(
                "qwen35: enable_mtp(true) but the file has \
                 nextn_predict_layers=0 (no MTP heads to wire)"
            );
        }
        // Resolve auto-default. Llama.cpp keeps K-quant tensors packed
        // in memory and dequantises per block inside the matmul kernel —
        // it never materialises a dense F32 weight matrix. Mirror that:
        // when *any* tensor in the GGUF is a K-quant block format
        // (Q2_K..Q8_K), force the packed path. Otherwise fall back to
        // the size heuristic (≥ 256 MB → packed) for legacy quant
        // formats. Explicit `.packed_weights(_)` overrides.
        let packed = self.packed_weights.unwrap_or_else(|| {
            if loader.file().tensors.values().any(|t| {
                matches!(
                    t.dtype,
                    rlx_gguf::GgmlType::Q2K
                        | rlx_gguf::GgmlType::Q3K
                        | rlx_gguf::GgmlType::Q4K
                        | rlx_gguf::GgmlType::Q5K
                        | rlx_gguf::GgmlType::Q6K
                        | rlx_gguf::GgmlType::Q8K
                        | rlx_gguf::GgmlType::Q1_0
                        | rlx_gguf::GgmlType::Q2_0
                        | rlx_gguf::GgmlType::PQ2_0
                )
            }) {
                return true;
            }
            // An in-memory GGUF has no file to stat; size it from the tensor
            // table instead, or a BF16 file would load dense F32.
            let bytes = if weights_path.as_os_str().is_empty() {
                loader
                    .file()
                    .tensors
                    .values()
                    .filter_map(|t| rlx_gguf::bytes_for_public(t.dtype, t.n_elements()))
                    .sum::<usize>() as u64
            } else {
                std::fs::metadata(&weights_path)
                    .ok()
                    .map(|m| m.len())
                    .unwrap_or(0)
            };
            bytes >= 256 * 1024 * 1024
        });
        // Packed GGUF stays on the requested device by default (see
        // `packed_gguf_execution_device`). Opt into CPU with
        // `RLX_PACKED_GGUF_{WGPU,VULKAN,COREML}_HOST=1`.
        let device = if packed {
            let redirected = rlx_core::flow_bridge::packed_gguf_execution_device(device);
            if redirected != device {
                eprintln!(
                    "[qwen35] packed GGUF: redirecting device {device:?} → {redirected:?} \
                     (host override via RLX_PACKED_GGUF_*_HOST=1)"
                );
            }
            redirected
        } else {
            device
        };
        validate_device(&cfg, device, packed)?;

        let t = Instant::now();
        let weights = if packed {
            Qwen35Weights::from_loader_packed(&mut loader, &cfg)?
        } else {
            Qwen35Weights::from_loader(&mut loader, &cfg)?
        };
        eprintln!(
            "[qwen35] read weights ({}) in {:.2?}",
            if packed { "packed" } else { "F32" },
            t.elapsed(),
        );
        finish_build(
            cfg,
            weights,
            weights_path,
            Some(loader),
            device,
            max_seq,
            prefill_seq,
            batch,
            self.enable_mtp,
            self.last_logits_only,
            self.runtime_mrope,
            self.mrope_section_positions,
            self.bucketed_decode,
            self.mtp_logits_path,
            self.fast_mtp,
            self.fast_greedy_lm_head.unwrap_or_else(|| {
                // Env override for Metal↔CUDA tap compares.
                match rlx_ir::env::var("RLX_QWEN35_FAST_GREEDY_LM").as_deref() {
                    Some("0") | Some("false") | Some("off") => return false,
                    Some("1") | Some("true") | Some("on") => return true,
                    _ => {}
                }
                // Packed GPU/accelerator: host tied-head Q1 vocab scan is far
                // slower than a fused on-device DequantMatMul + argmax (Metal
                // host path was ~1–2 tok/s vs Prism ~26 on M4 Pro). Keep host
                // fast-greedy for CPU / CoreML / MLX.
                //
                // MLX: in-graph packed LM head (tied Q4_K embd ≈ vocab×hidden)
                // currently yields all-zero logits on large GGUFs (trunk layers
                // match; only the final DequantMatMul collapses). Use host
                // tied-head until that path is fixed.
                !(packed
                    && matches!(
                        device,
                        Device::Cuda | Device::Rocm | Device::Gpu | Device::Vulkan | Device::Metal
                    ))
            }),
            self.aot_cache_dir.clone(),
            self.dynamic_prefill,
            self.dynamic_decode,
            self.mmproj.clone(),
            self.inline_mmproj,
            self.prefill_profile,
            self.decode_profile,
            self.max_gpu_experts_per_layer,
            self.moe_memory_budget_bytes,
            self.jump_steps.or(self.expert_refresh_every_decode_steps),
            self.reserve_vram_gb.unwrap_or(1.5),
            self.moe_collect_stats,
            self.hidden_prefill,
            self.force_host_embed,
            self.skip_warm,
            residual_out,
        )
    }
}

/// Trunk layers stage `index` of a `count`-stage pipeline runs: the trunk
/// split into whole `full_attention_interval` groups (each group ends in its
/// one full-attention layer, so every stage sees the same layer pattern from
/// its own `blk.0`), the groups shared out as evenly as they go. Qwen3.5-0.8B
/// has 24 layers in groups of 4, so at most 6 stages.
pub fn pipeline_stage_layers(
    cfg: &Qwen35Config,
    index: usize,
    count: usize,
) -> Result<std::ops::Range<usize>> {
    let interval = cfg.full_attention_interval.max(1);
    let n_main = cfg.num_hidden_layers - cfg.nextn_predict_layers;
    if !n_main.is_multiple_of(interval) {
        bail!("qwen35: {n_main} trunk layers do not split into groups of {interval}");
    }
    let groups = n_main / interval;
    if count == 0 || count > groups || index >= count {
        bail!("qwen35: stage {index} of {count}, but the trunk has {groups} layer groups");
    }
    let start = index * groups / count * interval;
    let end = (index + 1) * groups / count * interval;
    Ok(start..end)
}

/// The tensor a pipeline stage keeps under `name`, renamed for the stage
/// (`blk.N` → `blk.{N - start}`), or `None` if the stage does not hold it.
fn stage_tensor_name(
    name: &str,
    layers: &std::ops::Range<usize>,
    first: bool,
    last: bool,
    tied: bool,
) -> Option<String> {
    if let Some(rest) = name.strip_prefix("blk.") {
        let (n, tail) = rest.split_once('.')?;
        let n: usize = n.parse().ok()?;
        return layers
            .contains(&n)
            .then(|| format!("blk.{}.{tail}", n - layers.start));
    }
    let keep = match name {
        // A tied LM head reads the embedding table, so the last stage keeps it too.
        "token_embd.weight" => first || (last && tied),
        "output.weight" => last,
        _ => true,
    };
    keep.then(|| name.to_string())
}

/// Which tensors of a Qwen3.5 GGUF stage `index` of `count` reads
/// ([`Qwen35RunnerBuilder::pipeline_stage`]), from the header alone — so a
/// stage can fetch just those ([`rlx_gguf::GgufFile::tensor_ranges`]) instead
/// of the whole file.
pub fn pipeline_stage_keeps(
    file: &rlx_gguf::GgufFile,
    index: usize,
    count: usize,
) -> Result<impl Fn(&str) -> bool + use<>> {
    let layers = pipeline_stage_layers(&Qwen35Config::from_gguf(file)?, index, count)?;
    let (first, last) = (index == 0, index + 1 == count);
    let tied = file.get("output.weight").is_none();
    Ok(move |name: &str| stage_tensor_name(name, &layers, first, last, tied).is_some())
}

/// Cut a GGUF down to one pipeline stage (see
/// [`Qwen35RunnerBuilder::pipeline_stage`]) and shrink `cfg` to match.
fn slice_pipeline_stage(
    loader: &mut GgufLoader,
    cfg: &mut Qwen35Config,
    index: usize,
    count: usize,
) -> Result<()> {
    let layers = pipeline_stage_layers(cfg, index, count)?;
    let (first, last) = (index == 0, index + 1 == count);
    let tied = loader.file().get("output.weight").is_none();
    loader.retain_tensors(|name| stage_tensor_name(name, &layers, first, last, tied))?;
    eprintln!(
        "[qwen35] pipeline stage {index}/{count}: layers {}..{} ({} tensors kept)",
        layers.start,
        layers.end,
        loader.file().tensors.len()
    );
    cfg.num_hidden_layers = layers.len();
    cfg.nextn_predict_layers = 0;
    Ok(())
}

/// Smallest decode bucket on wgpu (see the ladder in `finish_build`).
const WGPU_DECODE_MIN_BUCKET: usize = 256;

fn make_qwen35_dyn_cache(
    device: Device,
    capacity: usize,
    aot_cache_dir: Option<&std::path::Path>,
) -> Qwen35CompileCache {
    if let Some(dir) = aot_cache_dir {
        Qwen35CompileCache::with_aot(device, capacity, dir)
    } else {
        Qwen35CompileCache::new(device, capacity)
    }
}

fn trunk_has_dense_f32_mats(weights: &Qwen35Weights) -> bool {
    weights.has_dense_f32_projections()
}

/// Drop host F32 projections after param extract / Metal upload (default on
/// for **dense HF** checkpoints on Metal/MLX that can remmap from a model dir).
/// Packed GGUF keeps a few host-F32 side projections (`ssm_alpha`, …) that later
/// HIR rebuilds still need — auto-release is off when any packed mat remains.
/// Override with `RLX_QWEN35_RELEASE_HOST_WEIGHTS=0|1`.
fn release_host_dense_enabled(device: Device, weights: &Qwen35Weights) -> bool {
    match rlx_ir::env::var("RLX_QWEN35_RELEASE_HOST_WEIGHTS").as_deref() {
        Some("0") | Some("false") | Some("off") => false,
        Some("1") | Some("true") | Some("on") => true,
        _ => {
            weights.has_dense_f32_projections()
                && !weights.has_packed_projections()
                && matches!(device, Device::Metal | Device::Mlx)
        }
    }
}

/// Static prefill-cache compile via tier-0 [`BuiltModel`] + [`Qwen35CompileCache`].
/// Width to compile the static text-prefill graph at for a prompt of `need`
/// tokens. Delegates to the SHARED policy so this family buckets like every
/// other — see `rlx_core::prefill_bucket_for` for why pow2 and why not `cap`.
fn prefill_bucket_for(need: usize, cap: usize, device: Device) -> usize {
    rlx_core::prefill_bucket_for_device(need, cap, device)
}

fn compile_static_prefill_cache(
    cfg: &Qwen35Config,
    weights: Arc<Qwen35Weights>,
    batch: usize,
    max_seq: usize,
    device: Device,
    prefill_profile: &CompileProfile,
    runtime_mrope: bool,
    enable_mtp_head: bool,
    fast_mtp: bool,
    fast_greedy_lm_head: bool,
    residual_out: bool,
    aot_cache_dir: Option<&std::path::Path>,
) -> Result<(
    rlx_runtime::CompiledGraph,
    HashMap<String, Vec<f32>>,
    PackedParams,
)> {
    let mut flow_opts = Qwen35PrefillCacheOpts::static_cache(batch, max_seq);
    flow_opts.with_lm_head = !fast_greedy_lm_head;
    flow_opts.runtime_mrope = runtime_mrope;
    flow_opts.enable_mtp_head = enable_mtp_head;
    flow_opts.fast_mtp = fast_mtp;
    flow_opts.fast_greedy_lm_head = fast_greedy_lm_head;
    flow_opts.residual_out = residual_out;
    flow_opts.profile = Some(prefill_profile.clone());

    let t_build = Instant::now();
    let (built, packed) = build_qwen35_prefill_cache_built(cfg, weights, &flow_opts)?;
    let build_s = t_build.elapsed();
    // (c)+(d) low-mem: the static compiled arena already embeds the F32
    // params (via `compile_built` below); the returned copy is only used
    // for *dynamic* prefill re-specialization, which the static path never
    // takes. Skipping the clone saves ~5 GB at compile AND avoids retaining
    // a redundant embed copy for the runner's lifetime.
    let params = if rlx_core::gguf_support::low_mem_compile() {
        HashMap::new()
    } else {
        built.params().clone()
    };
    let config = prefill_config(batch, max_seq);
    // Packed GGUF: skip fusion (same as llama32/qwen3) — fusion into F32 RMS
    // assumptions skews K-quant and burns minutes of CUDA compile time.
    let compile_opts = if !packed.is_empty() {
        compile_options_for_packed_gguf_prefill_with_profile(prefill_profile, device)
    } else {
        compile_options_from_profile(prefill_profile, device, KernelDispatchConfig::default())
    };

    let mut cache = match aot_cache_dir {
        Some(dir) => Qwen35CompileCache::with_aot(device, 1, dir),
        None => Qwen35CompileCache::new(device, 1),
    };
    let mut config = config;
    if aot_cache_dir.is_some() {
        config = config.with_compilation_mode(CompilationMode::Aot);
    }
    let built = built.with_execution_config(&config);
    let t_compile = Instant::now();
    let compiled = cache.compile_built(built, &config, &compile_opts)?;
    let compile_s = t_compile.elapsed();
    eprintln!(
        "[qwen35] prefill-cache stages: flow_build={build_s:.2?}, hir+backend={compile_s:.2?} (params={}, packed={})",
        params.len(),
        packed.len()
    );
    Ok((compiled, params, packed))
}

/// `config.json` of an HF Qwen3.5 directory: `weights` is a directory (or a
/// `.safetensors` file in one) holding `config.json` and no `.gguf`.
fn hf_config_path(weights: &Path) -> Option<PathBuf> {
    let dir = if weights.is_dir() {
        weights
    } else if weights.extension().and_then(|s| s.to_str()) == Some("safetensors") {
        weights.parent()?
    } else {
        return None;
    };
    let cfg = dir.join("config.json");
    let has_gguf = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .any(|e| e.path().extension().and_then(|s| s.to_str()) == Some("gguf"));
    (cfg.is_file() && !has_gguf).then_some(cfg)
}

/// Open a checkpoint directory as either an mlx-community affine-quantized
/// loader (`config.json` `quantization` block → [`rlx_core::weight_loader::MlxLoader`],
/// which dequantizes packed 4/8-bit affine weights → F32 on take) or a plain
/// HF safetensors mmap loader. Both satisfy [`WeightLoader`], so downstream
/// `HfTranslatingLoader` + `Qwen35Weights::from_loader` are unchanged.
fn open_dir_loader(dir: &Path) -> Result<Box<dyn WeightLoader>> {
    if rlx_core::weight_registry::dir_is_mlx_quant(dir) {
        let path = dir
            .to_str()
            .ok_or_else(|| anyhow!("qwen35: non-UTF8 mlx weights dir {dir:?}"))?;
        let loader = rlx_core::weight_loader::MlxLoader::open(path)
            .with_context(|| format!("qwen35: open mlx-affine dir {dir:?}"))?;
        return Ok(Box::new(loader));
    }
    let loader = rlx_core::SafetensorsMmapLoader::open(dir)
        .with_context(|| format!("qwen35: open safetensors dir {dir:?}"))?;
    Ok(Box::new(loader))
}

#[allow(clippy::too_many_arguments)]
/// Open a HuggingFace safetensors or mlx-community checkpoint via mmap
/// (F32 on take only; mlx-affine weights are dequantized on take).
fn load_hf_mmap_loader(weights_path: &Path) -> Result<(PathBuf, PathBuf, Box<dyn WeightLoader>)> {
    if weights_path.is_dir() {
        let loader = open_dir_loader(weights_path)?;
        return Ok((
            weights_path.to_path_buf(),
            weights_path.to_path_buf(),
            loader,
        ));
    }
    let resolved = resolve_weights_file(weights_path)?;
    let ext = resolved
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "gguf" {
        bail!(
            "qwen35: non-Embedded config source supplied with a GGUF weights file at \
             {resolved:?} — drop the config source (use the default Embedded) so the GGUF \
             metadata is the source of truth"
        );
    }
    let parent = resolved
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    // Sharded sibling layout: prefer loading the whole directory when an
    // index is present next to the resolved shard.
    if parent.join("model.safetensors.index.json").is_file() || weights_path.is_file() {
        let dir = if parent.join("model.safetensors.index.json").is_file() {
            parent.clone()
        } else {
            // Single-file: open the parent if it only has this shard, else
            // fall back to a temp dir view via index_from_dir on parent.
            parent.clone()
        };
        let loader = open_dir_loader(&dir)?;
        return Ok((dir, resolved, loader));
    }
    let loader = open_dir_loader(&parent)?;
    Ok((parent, resolved, loader))
}

/// Backend for the vision tower.
///
/// Default = the **LM device** (e.g. Metal): with the decomposed SDPA path
/// (`RLX_QWEN35_VISION_SDPA_DECOMP`, auto-on for GPU backends) the ViT rides the
/// fast batched-GEMM route, so Metal now beats CPU (~5.0s vs ~5.5s for Fara-4B, and
/// ~3× faster than the old fused-attention Metal path at ~15.5s) while avoiding a
/// CPU→GPU embedding copy. `RLX_QWEN35_VISION_DEVICE=cpu|metal|mlx|coreml|ane|cuda`
/// forces a backend; `auto` also follows the LM device. Unparseable values fall
/// back to the LM device. The encoder additionally falls back to CPU per-backend
/// if the chosen one can't compile the tower.
fn resolve_vision_device(lm_device: Device) -> Device {
    match rlx_ir::env::var_result("RLX_QWEN35_VISION_DEVICE")
        .ok()
        .as_deref()
        .map(str::trim)
    {
        Some("auto") | Some("lm") => lm_device,
        Some(s) if !s.is_empty() => rlx_runtime::parse_device(s).unwrap_or(lm_device),
        _ => lm_device,
    }
}

fn finish_build(
    cfg: Qwen35Config,
    weights: Qwen35Weights,
    weights_path: PathBuf,
    gguf_loader: Option<GgufLoader>,
    device: Device,
    max_seq: usize,
    prefill_seq: usize,
    batch: usize,
    enable_mtp: bool,
    last_logits_only: bool,
    runtime_mrope: bool,
    mrope_section_positions: Option<Vec<[usize; 4]>>,
    bucketed_decode: Option<bool>,
    mtp_logits_path: bool,
    fast_mtp: bool,
    fast_greedy_lm_head: bool,
    aot_cache_dir: Option<PathBuf>,
    dynamic_prefill: bool,
    dynamic_decode: bool,
    mmproj_path: Option<PathBuf>,
    inline_mmproj: Option<(MmProjConfig, MmProjWeights)>,
    prefill_profile_override: Option<CompileProfile>,
    decode_profile_override: Option<CompileProfile>,
    max_gpu_experts_per_layer: Option<usize>,
    moe_memory_budget_bytes: Option<usize>,
    jump_steps: Option<usize>,
    reserve_vram_gb: f64,
    moe_collect_stats: bool,
    hidden_prefill: bool,
    force_host_embed: bool,
    skip_warm: bool,
    residual_out: bool,
) -> Result<Qwen35Runner> {
    let weights = Arc::new(weights);
    // wgpu/WebGPU can't bind a large F32 `token_embd` as one storage buffer —
    // nor WebGL hold it in one texture —
    // force host-gathered embeds via the runner flag (not a process-wide env)
    // so parallel backend tests don't poison each other.
    let caller_force_host_embed = force_host_embed;
    let force_host_embed =
        force_host_embed || matches!(device, Device::Gpu | Device::WebGpu | Device::OpenGl);
    if caller_force_host_embed {
        rlx_ir::env::set("RLX_QWEN35_HOST_EMBED", "1");
    }
    // The browser backends cannot hold the table at all (WebGL: one texture of
    // at most 16384 texels a side; it is 248320 x 1024 for Qwen3.5-0.8B), and
    // the prefill paths read this setting rather than the device. An
    // in-process override — wasm32 has no process environment to set.
    if matches!(device, Device::OpenGl | Device::WebGpu) {
        rlx_ir::env::set("RLX_QWEN35_HOST_EMBED", "1");
    }
    // Metal decode optimizations, both token-identical (measured on qwen3.5-0.8B
    // packed @2K): in-place KV append (`Op::KvAppend` instead of concat-copying
    // the O(ctx) padded cache each token, +~5%) and fused GDN ssm_alpha/ssm_beta
    // projections (one `[n_embd, 2*n_v]` matmul vs two tiny GEMVs, +~18%).
    // Default-on; set the vars to `0` to disable.
    if matches!(device, Device::Metal) {
        // Resident KV (RLX_QWEN35_GPU_KV) RELIES on in-place KV: the past_k/v
        // handles are bound resident once per bucket (arena = source of truth),
        // and `Op::KvAppend` accumulates new rows in-place in the arena — no
        // per-token host feed, no `feed_kv_row`. So keep inplace ON.
        if rlx_ir::env::var_result("RLX_QWEN35_INPLACE_KV").is_err() {
            rlx_ir::env::set("RLX_QWEN35_INPLACE_KV", "1");
        }
        if rlx_ir::env::var_result("RLX_QWEN35_FUSE_SSM").is_err() {
            rlx_ir::env::set("RLX_QWEN35_FUSE_SSM", "1");
        }
        // GQA-native: skip the K/V head-widening narrow+concat (the SDPA
        // kernels index shared kv heads internally). Token-identical; removes
        // an O(ctx) concat that was ~18% of decode GPU-time @8K (+17% @8K).
        if rlx_ir::env::var_result("RLX_QWEN35_GQA_NATIVE").is_err() {
            rlx_ir::env::set("RLX_QWEN35_GQA_NATIVE", "1");
        }
        // Resident KV: bind past_k/v as resident arena handles once, grow them
        // in-place with Op::KvAppend + an O(1) intra-buffer row relocate — no
        // per-token host KV re-upload (`pad_kv_to_bucket`, the O(ctx) IO cost).
        // batch==1 only (batch>1 falls back to the host feed path). Token-
        // identical; +42% @4K, +68% @8K (grows with ctx).
        if rlx_ir::env::var_result("RLX_QWEN35_GPU_KV").is_err() {
            rlx_ir::env::set("RLX_QWEN35_GPU_KV", "1");
        }
    } else if matches!(device, Device::Cuda) {
        // Declare the parameter-sharing scope: this runner compiles a prefill
        // graph plus one decode bucket per context length, all from the same
        // weights, so they may share device-resident params instead of each
        // re-uploading ~3 GB. Keyed on the weights path so a second model loaded
        // in the same process gets its own region. No-op unless
        // `RLX_CUDA_SHARED_PARAMS=1`.
        rlx_runtime::set_param_sharing_scope(&weights_path.to_string_lossy());
        // Resident KV on CUDA (rlx-cuda gained `Op::KvAppend`). Same rationale
        // as the Metal block: bind past_k/v as resident arena handles and grow
        // them in place rather than re-uploading the padded cache every token
        // — measured at ~91 MB/token of HtoD on qwen3.5-0.8B @ctx 320.
        // Resident KV REQUIRES in-place KV append, so both go together.
        // `FUSE_SSM` / `GQA_NATIVE` are measured on Metal only and stay off
        // here until they are validated on CUDA.
        if rlx_ir::env::var_result("RLX_QWEN35_INPLACE_KV").is_err() {
            rlx_ir::env::set("RLX_QWEN35_INPLACE_KV", "1");
        }
        if rlx_ir::env::var_result("RLX_QWEN35_GPU_KV").is_err() {
            rlx_ir::env::set("RLX_QWEN35_GPU_KV", "1");
        }
    } else {
        // rlx-rocm / rlx-wgpu / rlx-cpu / rlx-mlx still lack `Op::KvAppend` and
        // reject it at legalization, so they must not COMPILE a resident-shaped
        // graph either.
        //
        // Devices without a resident-KV decode driver must also not COMPILE a
        // resident-shaped graph: `cache.rs` decides whether to emit the O(ctx)
        // host KV feed purely from `RLX_QWEN35_GPU_KV`, while the runner used to
        // re-check the device separately. Forcing the var on such a device gave a
        // resident graph driven by the host-feed path — no `feed_kv_row`, stale
        // past_k/v, silently wrong tokens. Pin the var off so the graph and the
        // runner can never disagree. (Same pattern cli.rs uses to disable it.)
        //
        // Also clear Metal-only opts that poison later runners in the same
        // process (backend matrix / parallel tests): GQA-native Attention is
        // Metal SDPA-only — MLX cannot reshape shared-KV heads that way.
        rlx_ir::env::set("RLX_QWEN35_GPU_KV", "0");
        rlx_ir::env::set("RLX_QWEN35_GQA_NATIVE", "0");
        rlx_ir::env::set("RLX_QWEN35_INPLACE_KV", "0");
        rlx_ir::env::set("RLX_QWEN35_FUSE_SSM", "0");
        // rlx-wgpu does implement `Op::KvAppend` now, and its step-at-a-time
        // decode keeps the KV cache in resident handles grown in place
        // (`keep_state_resident`) — which needs the in-place graph. The
        // host-fed driver above stays off.
        if matches!(device, Device::Gpu | Device::WebGpu)
            && rlx_core::device_supports_gpu_kv(device)
        {
            rlx_ir::env::set("RLX_QWEN35_INPLACE_KV", "1");
        }
    }
    // Auto-enable the low-mem compile/upload path for large models: it skips the
    // redundant F32 param clone, streams packed weights straight from the mmap
    // instead of a multi-GB owned cache copy, and drops the decode-bucket warm —
    // roughly halving peak RSS (Qwen3.6-27B: ~33 GB → ~18–24 GB) so the model
    // survives concurrent memory pressure. Explicit `RLX_LOW_MEM_COMPILE` wins.
    if cfg.hidden_size >= 4096 && rlx_ir::env::var_result("RLX_LOW_MEM_COMPILE").is_err() {
        rlx_ir::env::set("RLX_LOW_MEM_COMPILE", "1");
        eprintln!(
            "[qwen35] large model (hidden={}): auto-enabling low-mem compile \
             (lower peak RSS; set RLX_LOW_MEM_COMPILE=0 to disable)",
            cfg.hidden_size
        );
    }
    let host_embed =
        force_host_embed || crate::flow::host_embed_enabled_for_bytes(weights.embd_elems() * 4);
    let prefill_profile = prefill_profile_override.unwrap_or_else(|| {
        if weights_path.as_os_str().is_empty() {
            qwen35_profile_default(false)
        } else {
            qwen35_profile_near_weights(&weights_path, false)
        }
    });
    let decode_profile = decode_profile_override.unwrap_or_else(|| {
        if weights_path.as_os_str().is_empty() {
            qwen35_profile_default(true)
        } else {
            qwen35_profile_near_weights(&weights_path, true)
        }
    });

    if fast_mtp && !mtp_logits_path && !enable_mtp {
        bail!("qwen35: fast_mtp requires enable_mtp(true) or mtp_logits_path(true)");
    }
    if mtp_logits_path && !enable_mtp {
        bail!("qwen35: mtp_logits_path requires enable_mtp(true)");
    }

    if dynamic_prefill && batch != 1 {
        bail!("qwen35: dynamic_prefill requires batch=1");
    }
    if dynamic_decode && batch != 1 {
        bail!("qwen35: dynamic_decode requires batch=1");
    }
    if dynamic_decode && bucketed_decode.unwrap_or(true) {
        eprintln!("[qwen35] dynamic_decode enabled — disabling bucketed decode cache");
    }
    let bucketed_decode = if dynamic_decode {
        false
    } else {
        match rlx_ir::env::var("RLX_QWEN35_BUCKETED_DECODE").as_deref() {
            Some("0") | Some("false") | Some("off") => false,
            Some("1") | Some("true") | Some("on") => true,
            _ => bucketed_decode.unwrap_or(true),
        }
    };

    // Vision tower backend (CPU by default — see `resolve_vision_device`;
    // `RLX_QWEN35_VISION_DEVICE=metal|mlx|coreml|auto` to override).
    let vision_device = resolve_vision_device(device);
    let vision_encoder = if let Some(ref path) = mmproj_path {
        Some(load_vision_encoder(
            path.to_str()
                .ok_or_else(|| anyhow!("non-utf8 mmproj path"))?,
            224,
            224,
            vision_device,
        )?)
    } else if let Some((vcfg, vweights)) = inline_mmproj {
        // Placeholder compile size — `encode_rgb` recompiles for the real
        // smart-resized dims. Must satisfy `patch_size * 2` (HF Fara uses 16→32).
        let step = vcfg.patch_size.saturating_mul(2).max(2);
        let side = 224usize.next_multiple_of(step).max(step);
        Some(Qwen35VisionEncoder::from_parts(
            vcfg,
            vweights,
            side,
            side,
            vision_device,
        )?)
    } else {
        None
    };
    let runtime_mrope = runtime_mrope || vision_encoder.is_some();
    if vision_encoder.is_some() && batch != 1 {
        bail!("qwen35: VLM (mmproj) requires batch=1");
    }
    // NOTE: mmproj does NOT force `dynamic_prefill`. Image turns run through the
    // hidden-embed prefill (`prefill_seed_from_hidden`, built below for any mmproj
    // runner), which is independent of this flag. TEXT turns on a VLM runner then
    // use the *static* prefill cache — one fixed-size graph compiled once at
    // `prefill_seq` and reused for any prompt length (Metal computes the full
    // bucket on the validated MPSGraph path; MLX/CPU trim to the active extent) —
    // so they don't recompile per prompt length (the ~6s dynamic-prefill TTFT).
    // The static cache is also safe to keep resident across turns (see
    // `keep_prefill` in `prefill_seed_decode_cache`), unlike the seq-symbolic
    // dynamic cache. Net: VLM text TTFT ~6.3s → ~3.2s (flat across lengths).

    let t = Instant::now();
    let aot = aot_cache_dir.as_ref().map(AotCache::new);
    // Start the static prefill graph NARROW and let it grow per prompt. It used
    // to be compiled at `prefill_seq` (= the context setting), so both load and
    // every first token paid a full-context prefill no matter how short the
    // prompt. `RLX_QWEN35_PREFILL_BUCKET0` pins the starting width for an A/B.
    let initial_prefill_bucket = rlx_ir::env::var("RLX_QWEN35_PREFILL_BUCKET0")
        .and_then(|v| v.parse::<usize>().ok())
        .map(|v| v.clamp(1, prefill_seq))
        .unwrap_or_else(|| {
            prefill_bucket_for(rlx_core::min_prefill_bucket(device), prefill_seq, device)
        });

    // A hidden-prefill runner takes its prompts as embeddings: the text
    // prefill graph may never run, and compiled at load it holds a whole copy
    // of the weights (on CPU, where graphs cannot share them, ~5 GB of the
    // MiniCPM-V-1B runner's peak). `ensure_static_prefill_cache` compiles it
    // on the first token-id prompt instead.
    let defer_static_prefill = hidden_prefill && !dynamic_prefill;
    let (cache_params, cache_packed, mut prefill_cache, prefill_dynamic_cache) = if dynamic_prefill
    {
        // Dense F32 (HF BF16→F32) already lives in `weights`. Eagerly
        // extracting the same tensors into `cache_params` doubles host RAM
        // (~17 GiB extra for Fara-4B). Defer extract to first specialize.
        let dense_f32 = trunk_has_dense_f32_mats(&weights);
        let (cache_params, cache_packed) = if dense_f32 {
            eprintln!(
                "[qwen35] dynamic prefill: deferring F32 param extract \
                 (avoids duplicating host weights)"
            );
            (HashMap::new(), HashMap::new())
        } else {
            let (_cache_hir, cache_params, cache_packed) =
                build_qwen35_prefill_cache_hir_dynamic_ext(
                    &cfg,
                    weights.clone(),
                    batch,
                    max_seq,
                    runtime_mrope,
                    mtp_logits_path,
                    fast_mtp,
                    fast_greedy_lm_head,
                )?;
            eprintln!(
                "[qwen35] built prefill-cache IR in {:.2?} (params={}, packed={})",
                t.elapsed(),
                cache_params.len(),
                cache_packed.len(),
            );
            (cache_params, cache_packed)
        };
        eprintln!("[qwen35] dynamic prefill template ready (compile on first prompt)");
        (
            cache_params,
            cache_packed,
            None,
            Some(make_qwen35_dyn_cache(device, 32, aot_cache_dir.as_deref())),
        )
    } else if defer_static_prefill {
        eprintln!("[qwen35] hidden prefill: text prefill graph compiles on first use");
        (HashMap::new(), HashMap::new(), None, None)
    } else {
        // Compile at the NARROW bucket, not `prefill_seq`. This graph is what
        // the first turn runs on, so sizing it to the whole context made both
        // load and first-token latency scale with a setting rather than with
        // the prompt. It grows on demand in `ensure_static_prefill_cache`.
        let (compiled, cache_params, cache_packed) = compile_static_prefill_cache(
            &cfg,
            weights.clone(),
            batch,
            initial_prefill_bucket,
            device,
            &prefill_profile,
            runtime_mrope,
            mtp_logits_path,
            fast_mtp,
            fast_greedy_lm_head,
            residual_out,
            aot_cache_dir.as_deref(),
        )?;
        eprintln!(
            "[qwen35] compiled prefill-cache via BuiltModel in {:.2?} (params={}, packed={}, seq={initial_prefill_bucket} of cap {prefill_seq})",
            t.elapsed(),
            cache_params.len(),
            cache_packed.len(),
        );
        (cache_params, cache_packed, Some(compiled), None)
    };

    let (prefill_hidden_dynamic_cache, prefill_hidden_cache_params, prefill_hidden_cache_packed) =
        if vision_encoder.is_some() || hidden_prefill {
            let dense_f32 = trunk_has_dense_f32_mats(&weights);
            let (hidden_params, hidden_packed) = if dense_f32 {
                eprintln!(
                    "[qwen35] hidden prefill: deferring F32 param extract \
                     (avoids duplicating host weights)"
                );
                (HashMap::new(), HashMap::new())
            } else {
                let (hidden_hir, hidden_params, hidden_packed) =
                    build_qwen35_prefill_hidden_cache_hir_dynamic_ext(
                        &cfg,
                        weights.clone(),
                        batch,
                        max_seq,
                        runtime_mrope,
                        mtp_logits_path,
                        fast_mtp,
                        fast_greedy_lm_head,
                    )?;
                let _ = hidden_hir;
                (hidden_params, hidden_packed)
            };
            (
                Some(make_qwen35_dyn_cache(device, 32, aot_cache_dir.as_deref())),
                hidden_params,
                hidden_packed,
            )
        } else {
            (None, HashMap::new(), HashMap::new())
        };

    let t = Instant::now();
    if let Some(ref mut compiled) = prefill_cache {
        for (name, data) in &cache_params {
            compiled.set_param(name, data);
        }
    }

    let decode_compile_cache = if bucketed_decode {
        if matches!(device, Device::Gpu | Device::WebGpu) && max_seq > WGPU_DECODE_MIN_BUCKET {
            // wgpu: a power-of-two ladder from 256. A single bucket at
            // `max_seq` made every step attend over (and feed, mask and copy)
            // the whole context: the browser's 2048-token context decoded at
            // ~20 tok/s where the 256-token one ran ~39, for the same short
            // answer. Each rung reached compiles once (and holds its own copy
            // of the packed weights — wgpu does not share them); the
            // step-at-a-time decode carries its resident state across rungs.
            Some(
                rlx_runtime::compile_cache::BucketedCompileCache::power_of_two_ladder(
                    device,
                    WGPU_DECODE_MIN_BUCKET as u64,
                    max_seq as u64,
                ),
            )
        } else {
            // Single bucket at exact `max_seq`. Decode pins to that upper bound
            // (avoids mid-stream recompiles under low-mem); a power-of-two ladder
            // would only pad further (e.g. 39→64) with no benefit under pinning.
            Some(rlx_core::flow_util::single_bucket_decode_cache(
                device,
                max_seq.max(1),
            ))
        }
    } else {
        None
    };
    let decode_dynamic_cache = if dynamic_decode {
        Some(make_qwen35_dyn_cache(device, 32, aot_cache_dir.as_deref()))
    } else {
        None
    };
    let (decode_dynamic_params, decode_dynamic_packed) = if dynamic_decode {
        let (_, p, packed) = build_qwen35_decode_hir_dynamic_ext(
            &cfg,
            weights.clone(),
            batch,
            max_seq,
            mtp_logits_path,
            fast_mtp,
            fast_greedy_lm_head,
            host_embed,
        )?;
        (p, packed)
    } else {
        (HashMap::new(), HashMap::new())
    };

    if dynamic_decode {
        eprintln!("[qwen35] dynamic decode template ready (compile on first step)");
    }

    let moe_offload = build_moe_offload(
        &cfg,
        &weights,
        max_gpu_experts_per_layer,
        moe_memory_budget_bytes,
        jump_steps,
        reserve_vram_gb,
        moe_collect_stats,
    );
    let moe_store = if moe_offload.is_some() {
        build_moe_expert_store(&cfg, &weights).ok()
    } else {
        None
    };
    if let Some(ref mo) = moe_offload {
        eprintln!(
            "[qwen35] TIDE MoE offload: layers={} gpu_budget={}/{} jump_steps={} reserve_bytes={}",
            mo.num_layers(),
            mo.info.gpu_expert_budget_per_layer,
            mo.pools[0].num_experts(),
            mo.jump_steps,
            mo.info.reserve_bytes,
        );
    }

    // 0 when there is no static graph (dynamic prefill), so the first
    // `ensure_static_prefill_cache` compiles rather than trusting a stale width.
    let prefill_cache_seq = if prefill_cache.is_some() {
        initial_prefill_bucket
    } else {
        0
    };
    let mut runner = Qwen35Runner {
        compiled: None,
        prefill_cache,
        prefill_dynamic_cache,
        prefill_hidden_dynamic_cache,
        prefill_cache_params: cache_params,
        prefill_cache_packed: cache_packed,
        _prefill_hidden_cache_params: prefill_hidden_cache_params,
        _prefill_hidden_cache_packed: prefill_hidden_cache_packed,
        decode_graphs: HashMap::new(),
        verify_graphs: HashMap::new(),
        decode_compile_cache,
        decode_dynamic_cache,
        predict_hir_cache: None,
        decode_dynamic_params,
        decode_dynamic_packed,
        verify_shared_params: HashMap::new(),
        verify_shared_packed: PackedParams::new(),
        verify_bucket_graphs: HashMap::new(),
        packed_bytes_cache: HashMap::new(),
        cfg,
        device,
        batch,
        max_seq,
        prefill_seq,
        prefill_cache_seq,
        last_logits_only,
        enable_mtp,
        mtp_logits_path,
        fast_mtp,
        fast_greedy_lm_head,
        host_embed,
        weights,
        weights_path,
        gguf_loader,
        decode_cache: None,
        runtime_mrope,
        mrope_section_positions,
        aot_cache: aot,
        dynamic_prefill,
        dynamic_decode,
        exact_prefill: rlx_ir::env::flag("RLX_QWEN35_EXACT_PREFILL"),
        vision_encoder,
        mmproj_path,
        prefill_profile,
        decode_profile,
        moe_offload,
        moe_store,
        moe_refresh_step: 0,
        // Single source of truth with `cache.rs`, which gates the O(ctx) host KV
        // feed on this env var alone. The device allowlist is applied once, above,
        // by pinning the var off for unsupported devices.
        use_gpu_kv: rlx_ir::env::flag("RLX_QWEN35_GPU_KV"),
        gpu_kv_upper: 0,
        kv_sink: 0,
        kv_window: 0,
        kv_slack: 0,
        multimodal_phase_cb: None,
        residual_out,
        stage_generated: 0,
        stage_last_trunk: None,
        gdn_resident: None,
        prefix_snapshot: None,
        stage_sampler: None,
        decode_rows: 1,
        rows_undo: None,
    };

    if let Some(ref mut compiled) = runner.prefill_cache {
        upload_packed_opt(
            compiled,
            runner.gguf_loader.as_mut(),
            &runner.prefill_cache_packed,
            &mut runner.packed_bytes_cache,
        )?;
    }
    eprintln!(
        "[qwen35] uploaded prefill-cache {} F32 + {} packed params in {:.2?}",
        runner.prefill_cache_params.len(),
        runner.prefill_cache_packed.len(),
        t.elapsed(),
    );

    // (e) Decode warm policy for packed GGUF:
    // - Default: skip eager warm on low-mem / discrete-GPU packed builds
    //   (prefill already pins a large arena).
    // - Short max_seq (≤128) on Metal / MLX / CUDA: keep prefill and warm one
    //   decode bucket (~1s) so the first generate is not cold.
    // - `RLX_QWEN35_WARM_DECODE=1`: force warm; drops prefill first unless the
    //   short-context keep-prefill rule applies.
    let force_warm = matches!(
        rlx_ir::env::var_result("RLX_QWEN35_WARM_DECODE").as_deref(),
        Ok("1")
    );
    let short_ctx = runner.max_seq <= 128
        && matches!(runner.device, Device::Metal | Device::Mlx | Device::Cuda);
    // `RLX_QWEN35_SKIP_WARM=1` skips the eager decode/predict warm without the
    // other side effects of `RLX_LOW_MEM_COMPILE`, so the warm's cost can be
    // weighed against what it actually saves on the first request.
    let skip_warm = skip_warm
        || rlx_ir::env::flag("RLX_QWEN35_SKIP_WARM")
        || rlx_core::gguf_support::low_mem_compile()
        || (runner.gguf_loader.is_some()
            && matches!(
                runner.device,
                Device::Cuda | Device::Rocm | Device::Gpu | Device::Vulkan
            ));
    let skip_warm = skip_warm && !short_ctx && !force_warm;
    if force_warm || short_ctx {
        let keep_prefill = short_ctx;
        if force_warm && !keep_prefill {
            runner.drop_prefill_cache();
        }
        runner.warm_decode_graphs()?;
        if rlx_ir::env::flag("RLX_QWEN35_WARM_PREDICT") {
            runner.warm_predict_graph()?;
        }
    } else if !skip_warm {
        let t_warm = Instant::now();
        runner.warm_decode_graphs()?;
        eprintln!("[qwen35] warmed decode graphs in {:.2?}", t_warm.elapsed());
        // Prefill-cache generate never touches the predict graph; warming it
        // is wasted work unless explicitly requested.
        if (runner.prefill_cache.is_none() && !defer_static_prefill)
            || rlx_ir::env::flag("RLX_QWEN35_WARM_PREDICT")
        {
            runner.warm_predict_graph()?;
        }
    }
    // Warm the STATIC hidden-prefill graph at load so the FIRST image doesn't pay
    // the ~5.6s MPSGraph compile inline (mirrors the eager text static-prefill
    // compile). Only for packed VLM runners on unified memory, where the graph is
    // kept resident + reused across images. Non-fatal + opt-out via
    // RLX_QWEN35_WARM_HIDDEN_PREFILL=0.
    let warm_hidden = runner.prefill_hidden_dynamic_cache.is_some()
        && runner.weights.has_packed_projections()
        && matches!(runner.device, Device::Metal | Device::Mlx)
        && rlx_ir::env::var("RLX_QWEN35_WARM_HIDDEN_PREFILL").as_deref() != Some("0");
    if warm_hidden {
        let bucket = runner.prefill_seq;
        let t = Instant::now();
        match runner.specialize_hidden_prefill(bucket) {
            Ok(()) => eprintln!(
                "[qwen35] warmed static hidden-prefill graph at load (seq={bucket}) in {:.2?}",
                t.elapsed()
            ),
            Err(e) => eprintln!(
                "[qwen35] hidden-prefill warm at load failed ({e}); will compile on first image"
            ),
        }
    }
    Ok(runner)
}

impl Qwen35Runner {
    /// Decide how a decode step feeds embeddings.
    ///
    /// Returns `(dense table, pre-gathered rows)`. `decode_step_feeds` indexes
    /// a materialized table, and under a lazy table there is none — so gather
    /// this step's rows here and hand them over as `inputs_embeds` instead.
    fn embed_feed_for(
        &self,
        tokens: &[u32],
        custom: Option<&[f32]>,
    ) -> Result<(Option<&[f32]>, Option<Vec<f32>>)> {
        if !self.host_embed || custom.is_some() {
            return Ok((None, None));
        }
        if self.weights.embed_is_lazy() {
            let ids: Vec<f32> = tokens.iter().map(|&t| t as f32).collect();
            return Ok((None, Some(self.gather_host_embeds(&ids)?)));
        }
        Ok((Some(self.weights.token_embd()), None))
    }

    /// `[ids.len(), hidden_size]` input embeddings, from the dense or the lazy
    /// packed table — for callers that splice their own rows in before
    /// [`Self::generate_from_assembled_with_opts`].
    pub fn embed_tokens(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let ids: Vec<f32> = ids.iter().map(|&t| t as f32).collect();
        self.gather_host_embeds(&ids)
    }

    /// Gather `[ids.len(), n_embd]` embeddings for `inputs_embeds`.
    ///
    /// Handles both the materialized table and the lazy packed one; the lazy
    /// path decodes one row per id straight from the GGUF bytes (and restores
    /// the primal basis when the rows are stored rotated), which is what lets
    /// the 4.74 GiB F32 expansion of a 278 MB table stay unbuilt.
    fn gather_host_embeds(&self, ids: &[f32]) -> Result<Vec<f32>> {
        let n_embd = self.cfg.hidden_size;
        let mut v = vec![0f32; ids.len() * n_embd];
        if self.weights.embed_is_lazy() {
            let loader = self
                .lm_loader()
                .map(|l| l as &dyn rlx_core::weight_loader::WeightLoader);
            for (pos, &id_f) in ids.iter().enumerate() {
                self.weights.embed_row_into(
                    loader,
                    id_f as u32,
                    &mut v[pos * n_embd..(pos + 1) * n_embd],
                )?;
            }
            return Ok(v);
        }
        let tbl = self.weights.token_embd();
        for (pos, &id_f) in ids.iter().enumerate() {
            let src = (id_f as usize) * n_embd;
            if src + n_embd <= tbl.len() {
                v[pos * n_embd..pos * n_embd + n_embd].copy_from_slice(&tbl[src..src + n_embd]);
            }
        }
        Ok(v)
    }
}

fn ensure_packed_cache(
    loader: &mut GgufLoader,
    packed: &PackedParams,
    cache: &mut HashMap<String, Arc<[u8]>>,
) -> Result<()> {
    for (loader_key, _, _) in packed.values() {
        if cache.contains_key(loader_key) {
            continue;
        }
        let bytes = loader
            .tensor_bytes_borrowed(loader_key)
            .ok_or_else(|| anyhow!("packed cache: {loader_key} bytes missing"))?;
        cache.insert(loader_key.clone(), Arc::from(bytes));
    }
    Ok(())
}

fn upload_packed_opt(
    compiled: &mut rlx_runtime::CompiledGraph,
    loader: Option<&mut GgufLoader>,
    packed: &PackedParams,
    cache: &mut HashMap<String, Arc<[u8]>>,
) -> Result<usize> {
    if packed.is_empty() {
        return Ok(0);
    }
    let loader = loader
        .ok_or_else(|| anyhow!("packed params require a GGUF loader (missing weights path)"))?;
    let mut total = 0usize;
    // (b) low-mem: feed each packed tensor straight into the arena without
    // retaining a multi-GB owned copy in `cache`.
    //
    // `pread` into one reused scratch, NOT a borrow from the mmap. Borrowing
    // is what the arena copy reads through, so it faults in every page of the
    // checkpoint and leaves a second full-size copy resident — and on macOS
    // that is unreclaimable short of `munmap` (`release_mapped_pages` is a
    // no-op there). Streaming caps the resident cost at the largest single
    // tensor instead of the whole file. rlx-llama32 measured the same trade
    // at 5.93 GB vs 0.07 GB on a 6 GB checkpoint.
    //
    // Falls back to borrowing when the loader has no streaming backing.
    // Revert with RLX_QWEN35_MMAP_UPLOAD=1.
    if rlx_core::gguf_support::low_mem_compile() {
        let stream = !rlx_ir::env::flag("RLX_QWEN35_MMAP_UPLOAD");
        let mut scratch: Vec<u8> = Vec::new();
        for (param_name, (loader_key, _scheme, _shape)) in packed {
            if stream && loader.read_tensor_bytes_into(loader_key, &mut scratch)? {
                total = total.saturating_add(scratch.len());
                compiled.set_param_typed(param_name, &scratch, rlx_ir::DType::U8);
                continue;
            }
            let bytes = loader
                .tensor_bytes_borrowed(loader_key)
                .ok_or_else(|| anyhow!("packed upload: bytes missing for {loader_key}"))?;
            total = total.saturating_add(bytes.len());
            compiled.set_param_typed(param_name, bytes, rlx_ir::DType::U8);
        }
        return Ok(total);
    }
    ensure_packed_cache(loader, packed, cache)?;
    for (param_name, (loader_key, _scheme, _shape)) in packed {
        let bytes = cache
            .get(loader_key)
            .ok_or_else(|| anyhow!("packed upload: cache miss for {loader_key}"))?;
        total = total.saturating_add(bytes.len());
        compiled.set_param_typed(param_name, bytes, rlx_ir::DType::U8);
    }
    Ok(total)
}

/// Byte size of packed tensors (for resident accounting after weight-buffer share).
fn packed_param_bytes(loader: Option<&GgufLoader>, packed: &PackedParams) -> usize {
    let Some(loader) = loader else {
        return 0;
    };
    packed
        .values()
        .filter_map(|(loader_key, _, _)| loader.tensor_bytes_borrowed(loader_key))
        .map(|b| b.len())
        .sum()
}

#[allow(dead_code)]
fn upload_decode_packed(
    weights_path: &std::path::Path,
    compiled: &mut rlx_runtime::CompiledGraph,
    packed: &PackedParams,
) -> Result<()> {
    if packed.is_empty() {
        return Ok(());
    }
    let path = weights_path
        .to_str()
        .filter(|p| !p.is_empty())
        .ok_or_else(|| anyhow!("packed decode params require a GGUF weights path"))?;
    let mut loader = GgufLoader::from_file(path)?;
    loader.include_mtp(true);
    upload_packed_opt(compiled, Some(&mut loader), packed, &mut HashMap::new()).map(|_| ())
}

/// A processed prompt and the decode state right after it (before any token
/// was generated), for prefix reuse.
#[derive(Clone)]
struct PrefixSnapshot {
    tokens: Vec<u32>,
    cache: Qwen35DecodeCache,
    /// The last position's output: hidden state when `hidden`, else logits.
    trunk: Vec<f32>,
    hidden: bool,
}

pub struct Qwen35Runner {
    compiled: Option<rlx_runtime::CompiledGraph>,
    prefill_cache: Option<rlx_runtime::CompiledGraph>,
    prefill_dynamic_cache: Option<Qwen35CompileCache>,
    prefill_hidden_dynamic_cache: Option<Qwen35CompileCache>,
    prefill_cache_params: HashMap<String, Vec<f32>>,
    prefill_cache_packed: PackedParams,
    _prefill_hidden_cache_params: HashMap<String, Vec<f32>>,
    _prefill_hidden_cache_packed: PackedParams,
    decode_graphs: HashMap<usize, rlx_runtime::CompiledGraph>,
    /// Continued multi-token verify graphs, keyed by `(past_seq, n_new, mtp)`.
    verify_graphs: HashMap<(usize, usize, bool), rlx_runtime::CompiledGraph>,
    decode_compile_cache: Option<BucketedCompileCache>,
    decode_dynamic_cache: Option<Qwen35CompileCache>,
    /// Predict / reprefill HIR (must not share a template with decode graphs).
    predict_hir_cache: Option<Qwen35CompileCache>,
    decode_dynamic_params: HashMap<String, Vec<f32>>,
    decode_dynamic_packed: PackedParams,
    /// BUCKETED verify/chunk (the speculative-decode memory fix). Shared weights
    /// (F32 params + packed) built ONCE and uploaded into each bucket graph —
    /// packed upload is zero-copy from the mmap'd GGUF, so no per-past_seq weight
    /// copy. Graphs are keyed by `(bucket_upper, n_new)`: past_seq is padded up to
    /// a coarse bucket + an additive per-query bias mask blocks the pad slots, so
    /// the graph count is bounded by (#buckets × #draft-lengths), not #past_seq.
    verify_shared_params: HashMap<String, Vec<f32>>,
    verify_shared_packed: PackedParams,
    verify_bucket_graphs: HashMap<(usize, usize), rlx_runtime::CompiledGraph>,
    packed_bytes_cache: HashMap<String, Arc<[u8]>>,
    cfg: Qwen35Config,
    device: Device,
    batch: usize,
    max_seq: usize,
    /// CAP on the static prefill width (≤ max_seq). The graph actually
    /// compiled may be narrower — see `prefill_cache_seq`.
    prefill_seq: usize,
    /// Width the live `prefill_cache` graph was compiled at, or 0 for none.
    ///
    /// Grows monotonically towards `prefill_seq` as prompts get longer, and a
    /// wider graph serves a shorter prompt, so a session recompiles at most
    /// log2(prefill_seq / MIN_PREFILL_BUCKET) times — a few hundred ms each
    /// (compile ~540ms + upload ~150ms), against seconds saved per turn.
    prefill_cache_seq: usize,
    last_logits_only: bool,
    enable_mtp: bool,
    mtp_logits_path: bool,
    fast_mtp: bool,
    fast_greedy_lm_head: bool,
    host_embed: bool,
    weights: Arc<Qwen35Weights>,
    weights_path: PathBuf,
    gguf_loader: Option<GgufLoader>,
    decode_cache: Option<Qwen35DecodeCache>,
    runtime_mrope: bool,
    mrope_section_positions: Option<Vec<[usize; 4]>>,
    aot_cache: Option<AotCache>,
    dynamic_prefill: bool,
    dynamic_decode: bool,
    /// Process the prompt through the DECODE path (bit-identical to sequential
    /// decode) instead of the parallel prefill flow. Env `RLX_QWEN35_EXACT_PREFILL`.
    exact_prefill: bool,
    vision_encoder: Option<Qwen35VisionEncoder>,
    mmproj_path: Option<PathBuf>,
    prefill_profile: CompileProfile,
    decode_profile: CompileProfile,
    /// TIDE-style per-layer expert offload.
    moe_offload: Option<MoeOffloadState>,
    /// Host expert stacks (migration source; F32 MoE only).
    moe_store: Option<MoeExpertStore>,
    /// Decode-step counter for MoE refresh scheduling (TIDE τ).
    moe_refresh_step: usize,
    /// GPU-resident KV decode (`RLX_QWEN35_GPU_KV`, Metal): full-attn K/V stays
    /// on-device via bound handles + `feed_kv_row`; only logits + O(1) GDN state
    /// leave the device. `gpu_kv_upper` tracks the bucket the handles are bound
    /// for (0 = unbound; rebind on bucket change).
    use_gpu_kv: bool,
    gpu_kv_upper: u64,
    /// StreamingLLM sink+window KV bound. `kv_window == 0` disables it (default).
    /// When set, decode evicts the middle of the full-attn KV, keeping `kv_sink`
    /// sinks + the most recent `kv_window` rows, so long-context decode attention
    /// stays bounded instead of O(context). Forces the non-resident decode path
    /// (host K/V mirror is the source of truth for eviction).
    kv_sink: usize,
    kv_window: usize,
    kv_slack: usize,
    /// Progress callback fired at multimodal phase boundaries ("vision" before
    /// the image is encoded, "prefill" before the LM prefill). See
    /// [`rlx_cli::LmRunner::set_multimodal_phase_callback`].
    multimodal_phase_cb: Option<std::sync::Arc<dyn Fn(&str) + Send + Sync>>,
    /// A pipeline stage other than the last: graphs end at the residual stream.
    residual_out: bool,
    /// Decode steps since the last stage prefill ([`Self::stage_decode`]).
    stage_generated: usize,
    /// The last stage's output for the last position of its latest
    /// `stage_prefill` (logits, or the hidden row under
    /// `fast_greedy_lm_head`), for [`Qwen35Runner::stage_scores`].
    stage_last_trunk: Option<Vec<f32>>,
    /// Upper bound of the decode bucket whose graph holds this sequence's
    /// state as GPU handles (wgpu step-at-a-time decode); the host copy in the
    /// decode cache is stale meanwhile. `None` after a prefill.
    gdn_resident: Option<u64>,
    /// The last processed prompt and the state right after it, for
    /// [`Qwen35Runner::prefill_or_reuse`]. Chat sends the same tool prompt and
    /// history again every round; a prompt that extends this one processes only
    /// its new tokens.
    prefix_snapshot: Option<PrefixSnapshot>,
    /// Sampling for the step-at-a-time drivers ([`Qwen35Runner::set_sampling`]);
    /// `None` = greedy.
    stage_sampler: Option<StageSampler>,
    /// Rows per decode run ([`Qwen35RunnerBuilder::decode_rows`]).
    decode_rows: usize,
    /// What [`Qwen35Runner::stage_rows_undo`] needs to cut the last
    /// [`Qwen35Runner::stage_rows`] back.
    rows_undo: Option<RowsUndo>,
}

/// The state before a multi-row step, and the step's input, kept so the step
/// can be cut back to its first rows (a speculative check that only partly
/// held).
struct RowsUndo {
    cache: Qwen35DecodeCache,
    /// The decode bucket the step ran on, and whether that graph copied its
    /// recurrent inputs aside on the device. Otherwise `cache` holds them: the
    /// step was host-fed, or it seeded the device from `cache` itself.
    bucket_key: u64,
    saved_on_device: bool,
    tokens: Vec<u32>,
    hidden: Option<Vec<f32>>,
}

/// Host-side sampling state for step-at-a-time decode: the chain built from a
/// `rlx_runtime::SampleOpts`, its RNG, and this sequence's generated tokens
/// (the history repetition / presence penalties look at).
struct StageSampler {
    chain: rlx_runtime::samplers::SamplerChain,
    state: rlx_runtime::samplers::SamplerState,
    rng: rlx_ir::Philox4x32,
    history: Vec<u32>,
    greedy: bool,
}

impl StageSampler {
    /// The next token where `guess` was guessed, from one row of logits:
    /// greedy, the most likely token (after the chain's penalties); sampling,
    /// `guess` with the probability the chain gives it, else a draw from the
    /// chain's distribution without it — together exactly the distribution
    /// of an ordinary draw. Recorded in the history either way.
    fn judge(&mut self, logits: &mut [f32], guess: u32) -> u32 {
        use rlx_runtime::samplers::{sample_from_probs, softmax_inplace};
        for step in &self.chain.steps {
            step.apply(logits, &self.history, &mut self.state, &mut self.rng);
        }
        let t = if self.greedy {
            rlx_runtime::samplers::argmax_logits(logits)
        } else {
            softmax_inplace(logits);
            let g = guess as usize;
            let p = logits.get(g).copied().unwrap_or(0.0);
            if self.rng.next_f32() < p {
                guess
            } else {
                // The rest of the distribution, renormalized.
                if g < logits.len() {
                    logits[g] = 0.0;
                }
                let sum: f32 = logits.iter().sum();
                if sum > 0.0 {
                    logits.iter_mut().for_each(|x| *x /= sum);
                }
                sample_from_probs(logits, &mut self.rng)
            }
        };
        self.history.push(t);
        t
    }
}

#[derive(Debug, Clone)]
pub struct Qwen35PrefillSeed {
    pub trunk_logits: Vec<f32>,
    pub mtp_logits: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct Qwen35PrefillOutput {
    pub logits: Vec<f32>,
    pub mtp_logits: Option<Vec<f32>>,
    pub vocab_size: usize,
}

impl Qwen35Runner {
    pub fn builder() -> Qwen35RunnerBuilder {
        Qwen35RunnerBuilder::default()
    }

    /// Drop the static prefill compiled graph to free its device arena.
    /// Free prefill device arena before decode when both arenas may not fit.
    ///
    /// Packed Bonsai-27B prefill is ~4 GiB; keeping it while compiling a
    /// decode bucket OOMs 16 GB CUDA cards. Dense HF F32 (Fara-4B ~17 GiB)
    /// has the same problem on unified memory. Prefill is rebuilt lazily on
    /// the next `Self::prefill_seed_decode_cache` call.
    pub fn drop_prefill_cache(&mut self) {
        let mut dropped = false;
        if self.prefill_cache.take().is_some() {
            dropped = true;
        }
        if let Some(cache) = self.prefill_dynamic_cache.as_mut() {
            let device = cache.device();
            *cache = Qwen35CompileCache::new(device, 32);
            dropped = true;
        }
        // VLM path specializes into this cache; leaving it live with decode
        // doubles dense F32 residency on unified memory (Fara-4B ≈ +17 GiB).
        if let Some(cache) = self.prefill_hidden_dynamic_cache.as_mut() {
            let device = cache.device();
            *cache = Qwen35CompileCache::new(device, 32);
            dropped = true;
        }
        if dropped {
            trim_accelerator_arena_pool(self.device);
            eprintln!("[qwen35] dropped prefill cache (free VRAM for decode)");
        }
    }

    /// Free ONLY the hidden (VLM) prefill arena, preserving the static *text*
    /// `prefill_cache`. The hidden cache is seq-symbolic (its lookup key does not
    /// encode the concrete seq), so it is rebuilt per image turn regardless — but
    /// the static text prefill is a fixed-size graph worth keeping resident so
    /// interleaved text turns don't pay a ~6s rebuild after every image turn.
    pub fn drop_hidden_prefill_cache(&mut self) {
        if let Some(cache) = self.prefill_hidden_dynamic_cache.as_mut() {
            let device = cache.device();
            *cache = Qwen35CompileCache::new(device, 32);
            trim_accelerator_arena_pool(self.device);
            eprintln!("[qwen35] dropped hidden prefill cache (free VRAM for decode)");
        }
    }

    /// Reload dense F32 projections when they were released after a prior
    /// Metal/MLX upload. Supports safetensors model dirs and packed GGUF files.
    fn ensure_dense_projections_resident(&mut self) -> Result<()> {
        // Reload when anything was released, not only when everything was: the
        // LM head stays resident through a release, so a "still has some dense
        // weight" test would skip the reload and build the next graph from
        // emptied layer matrices.
        if !self.weights.has_cleared_f32_projection_shells() {
            return Ok(());
        }
        if self.weights_path.as_os_str().is_empty() {
            bail!(
                "qwen35: host F32 projections were released and cannot be \
                 reloaded (no weights path)"
            );
        }
        let emb = self.weights.token_embd_arc();
        let t = Instant::now();
        if self.weights_path.is_file()
            && self
                .weights_path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            let mut loader = GgufLoader::from_file(
                self.weights_path
                    .to_str()
                    .ok_or_else(|| anyhow!("non-utf8 weights path"))?,
            )?;
            loader.include_mtp(true);
            let mut fresh = Qwen35Weights::from_loader_packed(&mut loader, &self.cfg)?;
            fresh.set_token_embd(emb);
            self.weights = std::sync::Arc::new(fresh);
            // Keep the live GGUF loader in sync for packed byte uploads.
            self.gguf_loader = Some(loader);
            eprintln!(
                "[qwen35] reloaded host F32 projections from GGUF {} in {:.2?}",
                self.weights_path.display(),
                t.elapsed()
            );
            return Ok(());
        }
        if !self.weights_path.is_dir() {
            bail!(
                "qwen35: host F32 projections were released and cannot be \
                 reloaded (need a safetensors model dir or .gguf file)"
            );
        }
        let (_model_dir, _resolved, mmap_loader) = load_hf_mmap_loader(&self.weights_path)?;
        let mut loader = hf::hf_weight_loader_for(mmap_loader, &self.cfg);
        let mut fresh = Qwen35Weights::from_loader(&mut loader, &self.cfg)?;
        // Keep the live embedding table (host-embed / multimodal splice).
        fresh.set_token_embd(emb);
        self.weights = std::sync::Arc::new(fresh);
        eprintln!(
            "[qwen35] reloaded host F32 projections from {} in {:.2?}",
            self.weights_path.display(),
            t.elapsed()
        );
        Ok(())
    }

    fn clear_host_dense_projections(&mut self) {
        if !self.weights.has_dense_f32_projections() {
            return;
        }
        // Inline weights (`.inline_weights(...)`, e.g. Gepard) have no on-disk
        // source, so once released `ensure_dense_projections_resident` bails
        // ("host F32 projections were released and cannot be reloaded — no
        // weights path") and Metal/MLX decode crashes. Only release when there
        // IS a weights_path to remap from; otherwise keep them resident.
        if self.weights_path.as_os_str().is_empty() {
            return;
        }
        let Some(w) = std::sync::Arc::get_mut(&mut self.weights) else {
            eprintln!(
                "[qwen35] skip host F32 release (weights Arc still shared; \
                 avoid weights.clone() across extract)"
            );
            return;
        };
        w.clear_dense_f32_projections();
        eprintln!(
            "[qwen35] released host F32 projections (device keeps uploaded copy; \
             set RLX_QWEN35_RELEASE_HOST_WEIGHTS=0 to keep host)"
        );
    }

    /// Ensure a static prefill graph wide enough for `need` tokens.
    ///
    /// Reuses the live graph when it is already at least as wide — a wider
    /// graph computes more padding but is correct, and recompiling to shrink
    /// would thrash on alternating prompt lengths. Only growth recompiles.
    fn ensure_static_prefill_cache(&mut self, need: usize) -> Result<()> {
        if self.dynamic_prefill {
            return Ok(());
        }
        let bucket = prefill_bucket_for(need, self.prefill_seq, self.device);
        if self.prefill_cache.is_some() && self.prefill_cache_seq >= bucket {
            return Ok(());
        }
        if self.prefill_cache.is_some() {
            eprintln!(
                "[qwen35] prefill bucket {} → {bucket} (prompt {need} tokens, cap {})",
                self.prefill_cache_seq, self.prefill_seq
            );
            self.drop_prefill_cache();
        }
        // The first compile may have released the host F32 projections
        // (`release_host_dense_enabled`); a wider bucket needs them again.
        self.ensure_dense_projections_resident()?;
        let aot_dir = self.aot_cache.as_ref().map(|c| c.root().to_path_buf());
        let (compiled, params, packed) = compile_static_prefill_cache(
            &self.cfg,
            self.weights.clone(),
            self.batch,
            bucket,
            self.device,
            &self.prefill_profile,
            self.runtime_mrope,
            self.enable_mtp || self.mtp_logits_path,
            self.fast_mtp,
            self.fast_greedy_lm_head,
            self.residual_out,
            aot_dir.as_deref(),
        )?;
        self.prefill_cache = Some(compiled);
        self.prefill_cache_seq = bucket;
        if !params.is_empty() {
            self.prefill_cache_params = params;
        }
        if !packed.is_empty() {
            self.prefill_cache_packed = packed;
        }
        if let Some(ref mut compiled) = self.prefill_cache {
            upload_packed_opt(
                compiled,
                self.gguf_loader.as_mut(),
                &self.prefill_cache_packed,
                &mut self.packed_bytes_cache,
            )?;
        }
        eprintln!("[qwen35] rebuilt static prefill cache");
        Ok(())
    }

    /// Whether an mmproj vision encoder (or its weights) is wired up,
    /// allowing [`Self::generate_multimodal`] to splice image embeddings
    /// into the prefill. Backs the `LmRunner::supports_multimodal` hook.
    pub fn has_mmproj(&self) -> bool {
        self.mmproj_path.is_some() || self.vision_encoder.is_some()
    }

    /// Apply runner AOT settings and build compile options for a dynamic specialize path.
    fn execution_config(&self, config: ModelExecutionConfig) -> ModelExecutionConfig {
        if self.aot_cache.is_some() {
            config.with_compilation_mode(CompilationMode::Aot)
        } else {
            config
        }
    }

    pub fn prefill_profile(&self) -> &CompileProfile {
        &self.prefill_profile
    }

    pub fn decode_profile(&self) -> &CompileProfile {
        &self.decode_profile
    }

    /// MoE offload state when enabled at build time.
    pub fn moe_offload(&self) -> Option<&MoeOffloadState> {
        self.moe_offload.as_ref()
    }

    /// TIDE `enable_predictive_expert_offload` return payload (when offload is active).
    pub fn predictive_offload_info(&self) -> Option<&rlx_llada2::tide::PredictiveOffloadInfo> {
        self.moe_offload.as_ref().map(|m| &m.info)
    }

    /// TIDE `get_offload_stats()` — pool promotions/demotions + last-forward residency (CPU).
    pub fn get_offload_stats(
        &self,
        residency: Option<&rlx_runtime::MoeResidencyStats>,
    ) -> rlx_llada2::tide::TideOffloadStats {
        self.moe_offload
            .as_ref()
            .map(|m| m.tide_offload_stats(residency))
            .unwrap_or_default()
    }

    pub fn jump_steps(&self) -> usize {
        self.moe_offload.as_ref().map(|m| m.jump_steps).unwrap_or(1)
    }

    pub fn predictive_offload_enabled(&self) -> bool {
        self.moe_offload
            .as_ref()
            .is_some_and(|m| m.predictive_enabled)
    }

    pub fn moe_offload_mut(&mut self) -> Option<&mut MoeOffloadState> {
        self.moe_offload.as_mut()
    }

    /// MoE refresh step index (TIDE `step` in block denoise / decode loop).
    pub fn moe_refresh_step(&self) -> usize {
        self.moe_refresh_step
    }

    /// Enable TopK capture on a compiled graph (CPU; call once after compile).
    pub fn enable_moe_topk_on(&self, compiled: &mut rlx_runtime::CompiledGraph) {
        if self.moe_offload.is_some() {
            compiled.enable_moe_topk_capture(self.cfg.num_experts);
        }
    }

    /// Push per-layer TIDE residency masks into the compiled graph.
    pub fn sync_moe_residency(&self, compiled: &mut rlx_runtime::CompiledGraph) {
        if let Some(mo) = &self.moe_offload {
            push_moe_residency(compiled, &mo.per_layer_resident_masks());
        }
    }

    #[allow(dead_code)]
    fn moe_prepare_forward(&self, compiled: &mut rlx_runtime::CompiledGraph) {
        self.bind_moe_host_weights();
        if self.moe_offload.is_some() {
            compiled.enable_moe_topk_capture(self.cfg.num_experts);
            self.sync_moe_residency(compiled);
        }
    }

    #[allow(dead_code)]
    fn moe_finish_forward(
        &mut self,
        compiled: &mut rlx_runtime::CompiledGraph,
        denoise_step: usize,
        is_prefill_block: bool,
    ) -> bool {
        let Some(layers) = compiled.take_moe_topk_capture() else {
            return false;
        };
        let store = self.moe_store.clone();
        let Some(mo) = self.moe_offload.as_mut() else {
            return false;
        };
        let refreshed = if let Some(store) = store.as_ref() {
            mo.refresh_from_capture_with_store(store, &layers, denoise_step, is_prefill_block)
        } else {
            mo.refresh_from_capture(&layers, denoise_step, is_prefill_block)
        };
        if refreshed {
            push_moe_residency(compiled, &mo.per_layer_resident_masks());
        }
        refreshed
    }

    /// Install per-expert host pointers for CPU GroupedMatMul fallback (TIDE).
    fn bind_moe_host_weights(&self) {
        if self.moe_offload.is_none() {
            rlx_cpu::moe_residency::bind_host_weights(None);
            return;
        }
        if let Some(store) = &self.moe_store {
            rlx_cpu::moe_residency::bind_host_weights(Some(moe_host_bind_from_store(store)));
        } else {
            rlx_cpu::moe_residency::bind_host_weights(None);
        }
    }

    /// After forward: refresh pools from captured TopK and update graph mask.
    pub fn moe_offload_after_forward(&mut self, compiled: &mut rlx_runtime::CompiledGraph) -> bool {
        let Some(mo) = self.moe_offload.as_mut() else {
            return false;
        };
        let Some(layers) = compiled.take_moe_topk_capture() else {
            return false;
        };
        let refreshed = mo.refresh_from_capture(&layers, self.moe_refresh_step, false);
        if refreshed {
            self.sync_moe_residency(compiled);
        }
        self.moe_refresh_step = self.moe_refresh_step.saturating_add(1);
        refreshed
    }

    /// Manual refresh from flat expert indices (single shared indices for all layers).
    pub fn moe_refresh_after_forward(&mut self, expert_idx: &[u32]) -> bool {
        let Some(mo) = self.moe_offload.as_mut() else {
            return false;
        };
        let refresh = mo.pools[0].should_refresh(
            rlx_runtime::MoEExecMode::Reuse,
            self.moe_refresh_step,
            false,
        );
        if refresh {
            for pool in &mut mo.pools {
                pool.refresh_from_indices(expert_idx);
            }
        }
        self.moe_refresh_step = self.moe_refresh_step.saturating_add(1);
        refresh
    }

    /// Override tier-1 profiles after build (e.g. tests).
    pub fn with_compile_profiles(
        mut self,
        prefill: CompileProfile,
        decode: CompileProfile,
    ) -> Self {
        self.prefill_profile = prefill;
        self.decode_profile = decode;
        self
    }

    fn profile_compile_options(&self, decode: bool) -> CompileOptions {
        let profile = if decode {
            &self.decode_profile
        } else {
            &self.prefill_profile
        };
        // Packed Q1_0 / K-quant: disable fusion for both prefill and decode.
        if self.gguf_loader.is_some() {
            let mut opts =
                compile_options_for_packed_gguf_prefill_with_profile(profile, self.device);
            // wgpu still fuses element-wise chains: the pattern fusions that
            // made packed graphs skip fusion rewrite matmuls and norms, and
            // these leave both alone. Without them a Qwen3.5 decode step ran
            // ~470 separate unary / binary / expand dispatches.
            if matches!(self.device, Device::Gpu | Device::WebGpu) {
                opts.fusion_opts.skip_fusion = false;
                opts.fusion_opts.elementwise_only = true;
            }
            opts
        } else {
            compile_options_from_profile(profile, self.device, KernelDispatchConfig::default())
        }
    }

    fn dyn_compile_options(&self, config: &ModelExecutionConfig) -> CompileOptions {
        let decode = matches!(config.preset, ExecutionPreset::Qwen35Decode);
        let mut opts = self.profile_compile_options(decode);
        opts.kernel_dispatch = config.component().kernel_dispatch;
        opts.dim_binding(config.dim_binding())
    }

    fn bucketed_decode_compile_options(&self) -> CompileOptions {
        self.profile_compile_options(true)
    }

    /// Compile a tier-0 prefill [`rlx_flow::BuiltModel`] through [`Qwen35CompileCache`].
    pub fn compile_prefill_built(
        &self,
        cache: &mut Qwen35CompileCache,
        built: rlx_flow::BuiltModel,
        batch: usize,
        seq: usize,
    ) -> Result<rlx_runtime::CompiledGraph> {
        let config = self.execution_config(prefill_config(batch, seq));
        let opts = self.dyn_compile_options(&config);
        cache.compile_built(built, &config, &opts)
    }

    pub fn cfg(&self) -> &Qwen35Config {
        &self.cfg
    }
    pub fn device(&self) -> Device {
        self.device
    }
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }
    pub fn lm_vocab_size(&self) -> usize {
        self.weights.lm_vocab_size(&self.cfg)
    }
    /// True when decode steps can return MTP head logits.
    pub fn has_mtp_logits_path(&self) -> bool {
        self.mtp_logits_path
    }

    /// True when an mmproj vision encoder was loaded at build time.
    pub fn has_vision(&self) -> bool {
        self.vision_encoder.is_some()
    }

    /// Optional path to the mmproj GGUF (if configured).
    pub fn mmproj_path(&self) -> Option<&std::path::Path> {
        self.mmproj_path.as_deref()
    }

    fn effective_vocab(&self, graph_vocab: usize) -> usize {
        self.lm_vocab_size().min(graph_vocab)
    }

    fn compile_hir_for_config(
        &mut self,
        config: ModelExecutionConfig,
        aot_disk_key: &str,
        hir: rlx_ir::hir::HirModule,
    ) -> Result<rlx_runtime::CompiledGraph> {
        let config = self.execution_config(config);
        let opts = self.dyn_compile_options(&config);
        if let Some(aot) = self.aot_cache.as_ref() {
            return Ok(aot.compile_hir_cached(aot_disk_key, self.device, hir, &opts)?);
        }
        // Per-`past_seq` decode HIR is concrete (not symbolic). Sharing one
        // `ModelCompilePipeline` template across variants reuses the wrong graph.
        if config.preset == ExecutionPreset::Qwen35Decode {
            return Ok(Session::new(self.device).compile_hir_with(hir, &opts)?);
        }
        // `predict_hir_cache` is only ever READ on the CPU path (it is written
        // here and nowhere else), so populate it only there.
        //
        // This used to specialize into the cache unconditionally and discard the
        // result, then — on every non-CPU device — compile the whole graph a
        // second time to get something to return. Both compiles are full ones:
        // measured on Qwen3.5-0.8B-Q4_K_M/Metal, rlx-metal ran its pipeline
        // twice over the same 1648 nodes, down to byte-identical plans
        // (66298834948 B planned, 9777934340 B accepted) and identical scratch
        // offsets, allocating **10.80 GB of Metal buffers each time**. One of
        // those arenas was never reachable — 42% of the process's entire 25.9 GB
        // of buffers, on a 532 MB model — plus ~2s of duplicate compile.
        let device = self.device;
        if device == Device::Cpu {
            let cache = self
                .predict_hir_cache
                .get_or_insert_with(|| make_qwen35_dyn_cache(device, 64, None));
            let compiled = get_or_specialize_hir_with_options(
                cache,
                &config,
                || hir.clone(),
                &opts,
                |_| Ok(()),
            )?;
            return Ok(compiled.clone());
        }
        Ok(Session::new(device).compile_hir_with(hir, &opts)?)
    }

    fn lm_loader(&self) -> Option<&GgufLoader> {
        self.gguf_loader.as_ref()
    }

    fn argmax_batch_from_hidden(&self, hidden: &[f32]) -> Result<Vec<u32>> {
        crate::trace::log_lm_head_path("host_parallel_or_serial");
        let n_embd = self.cfg.hidden_size;
        let mut toks = Vec::with_capacity(self.batch);
        for b in 0..self.batch {
            let h = &hidden[b * n_embd..(b + 1) * n_embd];
            let (idx, _) = greedy_lm_head_argmax(&self.weights, &self.cfg, h, self.lm_loader())?;
            toks.push(idx);
        }
        Ok(toks)
    }

    /// `steps[b]`: tokens row `b` has generated so far (see [`row_sampler`]).
    fn sample_batch_from_hidden(
        &self,
        hidden: &[f32],
        opts: SampleOpts,
        steps: &[usize],
    ) -> Result<Vec<u32>> {
        let n_embd = self.cfg.hidden_size;
        let mut toks = Vec::with_capacity(self.batch);
        for b in 0..self.batch {
            let h = &hidden[b * n_embd..(b + 1) * n_embd];
            let (row_opts, step) = row_sampler(opts, b, steps);
            toks.push(sample_lm_head_from_hidden(
                &self.weights,
                &self.cfg,
                h,
                self.lm_loader(),
                row_opts,
                step,
            )?);
        }
        Ok(toks)
    }

    fn decode_step_trunk_raw(
        &mut self,
        cache: &mut Qwen35DecodeCache,
        tokens: &[u32],
        generated_per_row: &[usize],
        custom_embed: Option<&[f32]>,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        if self.dynamic_decode {
            return self.decode_step_dynamic_raw(cache, tokens, generated_per_row, custom_embed);
        }
        let past_seq = cache.past_seq;
        let (cos, sin) = self.mrope_decode_rope_at_past(cache.abs_pos);
        let use_bucket = self
            .decode_compile_cache
            .as_ref()
            .and_then(|c| c.bucket_for(past_seq as u64))
            .is_some();
        if use_bucket {
            self.decode_step_bucketed_raw(
                cache,
                tokens,
                generated_per_row,
                &cos,
                &sin,
                custom_embed,
            )
        } else {
            // Lazy table: decode one row per batch entry here and hand it
            // over as `inputs_embeds`, since `decode_step_feeds` gathers from
            // a materialized slice and there is none.
            let lazy_embed_rows: Option<Vec<f32>> =
                if self.host_embed && self.weights.embed_is_lazy() && custom_embed.is_none() {
                    let ids: Vec<f32> = tokens.iter().map(|&t| t as f32).collect();
                    Some(self.gather_host_embeds(&ids)?)
                } else {
                    None
                };
            let feeds_owned = decode_step_feeds(
                &self.cfg,
                cache,
                tokens,
                &cos,
                &sin,
                None,
                generated_per_row,
                (self.host_embed && !self.weights.embed_is_lazy())
                    .then(|| self.weights.token_embd()),
                custom_embed.or(lazy_embed_rows.as_deref()),
            )?;
            let feeds: Vec<(&str, &[f32])> = feeds_owned
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_slice()))
                .collect();
            if !self.decode_graphs.contains_key(&past_seq) {
                let (hir, params, packed) = build_qwen35_decode_hir_ext(
                    &self.cfg,
                    self.weights.clone(),
                    self.batch,
                    past_seq,
                    false,
                    self.mtp_logits_path,
                    self.fast_mtp,
                    self.fast_greedy_lm_head,
                    self.host_embed,
                )?;
                let mut compiled = self.compile_hir_for_config(
                    decode_config(self.batch, past_seq),
                    &format!("decode_{past_seq}"),
                    hir,
                )?;
                for (name, data) in &params {
                    compiled.set_param(name, data);
                }
                upload_packed_opt(
                    &mut compiled,
                    self.gguf_loader.as_mut(),
                    &packed,
                    &mut self.packed_bytes_cache,
                )?;
                self.decode_graphs.insert(past_seq, compiled);
            }
            let step = self.moe_refresh_step;
            let has_moe = self.moe_offload.is_some();
            let num_experts = self.cfg.num_experts;
            let moe_masks = self
                .moe_offload
                .as_ref()
                .map(|m| m.per_layer_resident_masks());
            self.bind_moe_host_weights();
            let outs = {
                let compiled = self.decode_graphs.get_mut(&past_seq).unwrap();
                if has_moe {
                    compiled.enable_moe_topk_capture(num_experts);
                    if let Some(layers) = &moe_masks {
                        push_moe_residency(compiled, layers);
                    }
                }
                compiled.run(&feeds)
            };
            if has_moe {
                let layers = {
                    let compiled = self.decode_graphs.get_mut(&past_seq).unwrap();
                    compiled.take_moe_topk_capture()
                };
                if let (Some(mo), Some(layers)) = (self.moe_offload.as_mut(), layers) {
                    let store = self.moe_store.as_ref();
                    let compiled = self.decode_graphs.get_mut(&past_seq).unwrap();
                    if refresh_moe_from_capture(mo, store, compiled, &layers, step, false)
                        && let Some(store) = self.moe_store.as_ref()
                    {
                        store.apply_to_compiled(compiled);
                    }
                }
            }
            self.moe_refresh_step = step.saturating_add(1);
            advance_cache_from_decode_outputs(
                &self.cfg,
                cache,
                outs,
                None,
                self.mtp_logits_path,
                false,
                self.fast_greedy_lm_head,
            )
        }
    }

    fn decode_step_dynamic_raw(
        &mut self,
        cache: &mut Qwen35DecodeCache,
        tokens: &[u32],
        generated_per_row: &[usize],
        custom_embed: Option<&[f32]>,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let past_seq = cache.past_seq;
        let (cos, sin) = self.mrope_decode_rope_at_past(cache.abs_pos);
        let (embed_tbl, lazy_rows) = self.embed_feed_for(tokens, custom_embed)?;
        let feeds_owned = decode_step_feeds(
            &self.cfg,
            cache,
            tokens,
            &cos,
            &sin,
            None,
            generated_per_row,
            embed_tbl,
            custom_embed.or(lazy_rows.as_deref()),
        )?;
        let feeds: Vec<(&str, &[f32])> = feeds_owned
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_slice()))
            .collect();

        let config = self.execution_config(decode_config(self.batch, past_seq));
        let compile_opts = self.dyn_compile_options(&config);
        let dyn_cache = self
            .decode_dynamic_cache
            .as_mut()
            .ok_or_else(|| anyhow!("dynamic decode without cache"))?;
        let cfg = self.cfg.clone();
        let weights = self.weights.clone();
        let max_seq = self.max_seq;
        let mtp_logits_path = self.mtp_logits_path;
        let fast_mtp = self.fast_mtp;
        let fast_greedy = self.fast_greedy_lm_head;
        let batch = self.batch;
        let host_embed = self.host_embed;
        let decode_params = &self.decode_dynamic_params;
        let decode_packed = &self.decode_dynamic_packed;
        let gguf_loader = &mut self.gguf_loader;
        let packed_bytes_cache = &mut self.packed_bytes_cache;
        let compiled = get_or_specialize_hir_with_options(
            dyn_cache,
            &config,
            || {
                build_qwen35_decode_hir_dynamic_ext(
                    &cfg,
                    weights,
                    batch,
                    max_seq,
                    mtp_logits_path,
                    fast_mtp,
                    fast_greedy,
                    host_embed,
                )
                .expect("dynamic decode HIR")
                .0
            },
            &compile_opts,
            |c| {
                for (name, data) in decode_params {
                    c.set_param(name, data);
                }
                upload_packed_opt(c, gguf_loader.as_mut(), decode_packed, packed_bytes_cache)
                    .map(|_| ())
            },
        )?;
        let outs = compiled.run(&feeds);
        advance_cache_from_decode_outputs(
            &self.cfg,
            cache,
            outs,
            None,
            self.mtp_logits_path,
            false,
            self.fast_greedy_lm_head,
        )
    }

    fn trunk_to_logits(&self, trunk: Vec<f32>, is_hidden: bool) -> Result<Vec<f32>> {
        if !is_hidden {
            return Ok(trunk);
        }
        let n_embd = self.cfg.hidden_size;
        let vocab = self.lm_vocab_size();
        let mut logits = Vec::with_capacity(self.batch * vocab);
        for b in 0..self.batch {
            let h = &trunk[b * n_embd..(b + 1) * n_embd];
            logits.extend(lm_head_logits_row(
                &self.weights,
                &self.cfg,
                h,
                self.lm_loader(),
            )?);
        }
        Ok(logits)
    }

    /// Bucket lookup key for monotonic decode: prefer the largest rung.
    ///
    /// With `RLX_LOW_MEM_COMPILE` we skip eager warm, so using `past_seq` as
    /// the key climbed every power-of-two rung (multi-second Metal recompiles
    /// mid-stream). Pinning to the max bucket compiles once and pads masks to
    /// `upper` (already supported by `decode_step_feeds`).
    /// Whether bucketed decode graphs end with the greedy token as an extra
    /// output (`Qwen35DecodeOpts::greedy_token`): on wgpu, where the step-at-a-
    /// time decode then reads back one id per step instead of the logits
    /// (~1 MB for a 248k vocabulary). Needs the in-graph LM head.
    fn greedy_token_output(&self) -> bool {
        matches!(self.device, Device::Gpu | Device::WebGpu)
            && !self.fast_greedy_lm_head
            && !self.residual_out
            && !self.mtp_logits_path
    }

    fn decode_bucket_key(&self, past_seq: u64) -> u64 {
        let Some(cache) = self.decode_compile_cache.as_ref() else {
            return past_seq;
        };
        // A ladder (wgpu): the position picks its rung. Pinning to the largest
        // rung, as for a single bucket, ran every step at full context.
        if cache.buckets().count() > 1 {
            return past_seq;
        }
        match cache.buckets().map(|r| r.end.saturating_sub(1)).max() {
            Some(u) if u >= past_seq => u,
            _ => past_seq,
        }
    }

    /// The decode bucket's upper bound for a cache of `past_seq` tokens.
    fn decode_bucket_upper(&self, past_seq: u64) -> Option<u64> {
        let key = self.decode_bucket_key(past_seq);
        self.decode_compile_cache
            .as_ref()?
            .bucket_upper_for_key(key)
    }

    /// Compile decode HIR for `key`'s bucket (if needed) and upload packed GGUF params once.
    ///
    /// After the first bucket upload, later rungs
    /// [`BucketedCompileCache::try_share_params_from_donor`] the Metal/CUDA
    /// weight buffer (no second ~3.9 GB Q1_0 copy). With
    /// `RLX_KV_CACHE_MAX_RESIDENT=1`, only one decode arena stays resident —
    /// share runs before peer eviction so weights are not re-uploaded.
    fn ensure_decode_bucket_compiled(&mut self, key: u64) -> Result<usize> {
        let key = self.decode_bucket_key(key);
        let upper = {
            let cache = self
                .decode_compile_cache
                .as_ref()
                .ok_or_else(|| anyhow!("bucketed decode without cache"))?;
            cache
                .bucket_upper_for_key(key)
                .ok_or_else(|| anyhow!("past_seq {key} outside decode buckets"))?
        };
        if self
            .decode_compile_cache
            .as_ref()
            .and_then(|c| c.compiled_for_upper(upper))
            .is_some()
        {
            return Ok(upper as usize);
        }

        self.ensure_dense_projections_resident()?;
        let release = release_host_dense_enabled(self.device, &self.weights);
        let decode_opts = self.bucketed_decode_compile_options();
        let cfg = self.cfg.clone();
        let batch = self.batch;
        let mtp_logits_path = self.mtp_logits_path;
        let fast_mtp = self.fast_mtp;
        let fast_greedy = self.fast_greedy_lm_head;
        let host_embed = self.host_embed;
        let mut opts = crate::flow::Qwen35DecodeOpts::step(batch, upper as usize);
        opts.use_custom_mask = true;
        opts.force_host_embed = host_embed;
        opts.enable_mtp_head = mtp_logits_path;
        opts.fast_mtp = fast_mtp;
        opts.fast_greedy_lm_head = fast_greedy;
        opts.residual_out = self.residual_out;
        opts.greedy_token = self.greedy_token_output();
        if self.decode_rows > 1 {
            // A fixed-row step: every row scored, an additive per-row mask
            // (causal among the new rows, padding of the bucket blocked) and
            // a row mask for the recurrent layers.
            opts.seq = self.decode_rows;
            opts.verify_all = true;
            opts.bias_mask = true;
            opts.multi_row = true;
        }
        let (hir, params, packed) = crate::flow::build_qwen35_decode_model_flow(
            &cfg,
            std::sync::Arc::clone(&self.weights),
            &opts,
        )
        .context("qwen35 decode HIR")?;
        if release {
            self.clear_host_dense_projections();
        }
        let hir_cell = RefCell::new(Some(hir));
        let params_cell = RefCell::new(Some(params));
        let packed_slot = RefCell::new(Some(packed));
        let mut packed_nbytes = 0usize;
        let upper = {
            let cache_mut = self
                .decode_compile_cache
                .as_mut()
                .ok_or_else(|| anyhow!("bucketed decode without cache"))?;
            let (upper, _) = cache_mut
                .ensure_hir_with_params(
                    key,
                    |_upper| {
                        (
                            hir_cell
                                .borrow_mut()
                                .take()
                                .expect("decode HIR already taken"),
                            params_cell
                                .borrow_mut()
                                .take()
                                .expect("decode params already taken"),
                        )
                    },
                    &decode_opts,
                )
                .ok_or_else(|| anyhow!("past_seq {key} outside decode buckets"))?;
            if let Some(packed) = packed_slot.take()
                && !packed.is_empty()
            {
                if cache_mut.try_share_params_from_donor(upper) {
                    packed_nbytes = packed_param_bytes(self.gguf_loader.as_ref(), &packed);
                } else if let Some(prefill) = self.prefill_cache.as_ref()
                    && cache_mut
                        .compiled_for_key_mut(key)
                        .is_some_and(|c| c.share_params_from(prefill))
                {
                    // The first rung takes the prefill graph's copy of the
                    // packed weights where the backend can share it; later
                    // rungs then take it from this one.
                    packed_nbytes = packed_param_bytes(self.gguf_loader.as_ref(), &packed);
                    cache_mut.set_weight_donor(upper);
                } else {
                    let compiled = cache_mut
                        .compiled_for_key_mut(key)
                        .ok_or_else(|| anyhow!("decode bucket missing after ensure"))?;
                    packed_nbytes = upload_packed_opt(
                        compiled,
                        self.gguf_loader.as_mut(),
                        &packed,
                        &mut self.packed_bytes_cache,
                    )?;
                    if packed_nbytes > 0 {
                        cache_mut.set_weight_donor(upper);
                    }
                }
            }
            upper
        };
        if packed_nbytes > 0
            && let Some(cache) = self.decode_compile_cache.as_mut()
        {
            cache.note_resident_bytes(key, packed_nbytes);
        }
        Ok(upper as usize)
    }

    /// Pre-compile the largest decode bucket (covers growth up to `max_seq`).
    ///
    /// Warming the full power-of-two ladder used to cost N× multi-minute CUDA
    /// compiles and OOM 16 GB cards. Monotonic decode only needs the rung that
    /// contains the current `past_seq`; the top rung covers the whole run once
    /// the prompt is longer than the previous power-of-two boundary.
    fn warm_decode_graphs(&mut self) -> Result<()> {
        let upper = match self.decode_compile_cache.as_ref() {
            Some(cache) => cache
                .buckets()
                .map(|r| (r.end - 1) as usize)
                .max()
                .unwrap_or(0),
            None => return Ok(()),
        };
        if upper == 0 {
            return Ok(());
        }
        let t = Instant::now();
        self.ensure_decode_bucket_compiled(upper as u64)?;
        eprintln!(
            "[qwen35] warmed decode bucket upper={upper} in {:.2?}",
            t.elapsed()
        );
        Ok(())
    }

    /// Pre-compile the predict (prefill logits) graph at build time.
    fn warm_predict_graph(&mut self) -> Result<()> {
        if self.compiled.is_some() {
            return Ok(());
        }
        let t = Instant::now();
        self.ensure_predict_compiled()?;
        eprintln!("[qwen35] warmed predict graph in {:.2?}", t.elapsed());
        Ok(())
    }

    /// Clear the decode KV / recurrent cache (e.g. before a fresh prefill in spec decode).
    pub fn reset_decode_cache(&mut self) {
        self.decode_cache = None;
    }

    /// Enable StreamingLLM sink+window KV eviction for long-context decode: keep
    /// `sinks` attention-sink rows + the most recent `window` rows of the
    /// full-attn KV, bounding decode attention at ~`sinks+window` rows instead
    /// of O(context). `slack` (0 → `max(window/8, 32)`) is how far `past_seq`
    /// may grow past the bound before compaction, amortizing the memcpy. Forces
    /// the non-resident decode path (the host mirror drives eviction). batch==1.
    /// `window == 0` disables (the default). Set before generating.
    pub fn set_kv_sink_window(&mut self, sinks: usize, window: usize, slack: usize) {
        self.kv_sink = sinks;
        self.kv_window = window;
        self.kv_slack = if slack > 0 {
            slack
        } else {
            (window / 8).max(32)
        };
        if window > 0 {
            self.use_gpu_kv = false;
            // Bounded `past_seq` → shrink the decode bucket from `max_seq` to
            // ~`sinks+window+slack` so decode attention runs over the bound
            // instead of the whole (prompt-sized) bucket. THIS is what turns the
            // eviction into a speed win. Safe to rebuild: the decode graph
            // compiles lazily on first decode (after this call).
            if self.decode_compile_cache.is_some() {
                let bound = sinks + window + self.kv_slack + 16;
                // One exact bucket at the eviction bound.
                self.decode_compile_cache = Some(rlx_core::flow_util::single_bucket_decode_cache(
                    self.device,
                    bound,
                ));
            }
            // The decode graph reads RLX_QWEN35_GPU_KV at (lazy) compile time and
            // the resident graph shape is incompatible with host-fed eviction;
            // force non-resident at the env level too. Best-effort — for a
            // guaranteed effect, set it before the runner is built.
            rlx_ir::env::set("RLX_QWEN35_GPU_KV", "0");
        }
    }

    /// Apply sink+window KV eviction to `cache` if enabled (no-op otherwise).
    fn maybe_evict_kv(&self, cache: &mut Qwen35DecodeCache) {
        if self.kv_window > 0 {
            crate::cache::evict_kv_sink_window(
                &self.cfg,
                cache,
                self.kv_sink,
                self.kv_window,
                self.kv_slack,
            );
        }
    }

    /// Snapshot the current decode cache (for two-phase MTP draft propose).
    pub fn decode_cache_checkpoint(&self) -> Option<Qwen35DecodeCache> {
        self.decode_cache.clone()
    }

    /// Rope/mrope config accessors (diagnostics).
    pub fn cfg_key_length(&self) -> usize {
        self.cfg.key_length
    }
    pub fn cfg_rope_dim_count(&self) -> usize {
        self.cfg.rope_dim_count
    }
    pub fn is_runtime_mrope(&self) -> bool {
        self.runtime_mrope
    }

    /// Restore a decode cache snapshot (discards uncommitted draft steps).
    pub fn restore_decode_cache(&mut self, cache: Option<Qwen35DecodeCache>) {
        self.decode_cache = cache;
    }

    /// Advance the decode cache by `tokens` without returning logits (MTP commit path).
    pub fn commit_decode_tokens(&mut self, tokens: &[u32]) -> Result<()> {
        for &tok in tokens {
            let _ = self.decode_get_logits(tok)?;
        }
        Ok(())
    }

    fn ensure_predict_compiled(&mut self) -> Result<()> {
        if self.compiled.is_some() {
            return Ok(());
        }
        // RLX_QWEN35_DEBUG_LAYERS=1 makes the predict graph emit every
        // trunk layer's hidden state as an extra output (gathered at
        // last_token_idx → shape `[batch, n_embd]` per layer). Combined
        // with the per-output stats dump in `predict_logits_batch` this
        // is the bisection harness for "all-zero logits" symptoms: the
        // log shows which layer first emits zero/NaN. Requires
        // `last_logits_only=true` (the assertion is in the builder).
        let debug_layers = rlx_ir::env::var_result("RLX_QWEN35_DEBUG_LAYERS")
            .map(|v| v == "1")
            .unwrap_or(false);
        self.ensure_dense_projections_resident()?;
        let t = Instant::now();
        // Predict graph must match the runner's LM-head mode: when
        // `fast_greedy_lm_head` is on, emit normed hidden and score on host
        // (see generate path). Hard-coding `with_lm_head=true` here made
        // `RLX_QWEN35_FAST_GREEDY_LM=1` a no-op for `predict_logits`.
        let with_lm_head = !self.fast_greedy_lm_head;
        let (hir, params, packed) = build_qwen35_hir_sized_ext(
            &self.cfg,
            (*self.weights).clone(),
            self.batch,
            self.max_seq,
            with_lm_head,
            self.last_logits_only,
            self.enable_mtp,
            false,
            None,
            self.runtime_mrope,
            self.fast_mtp,
            self.fast_greedy_lm_head,
            debug_layers,
        )?;
        eprintln!(
            "[qwen35] built predict IR (lazy) in {:.2?} (params={}, packed={})",
            t.elapsed(),
            params.len(),
            packed.len(),
        );
        let t = Instant::now();
        let mut compiled = self.compile_hir_for_config(
            prefill_config(self.batch, self.max_seq),
            "predict_logits",
            hir,
        )?;
        eprintln!(
            "[qwen35] compiled predict graph (lazy) in {:.2?}",
            t.elapsed()
        );
        let t = Instant::now();
        for (name, data) in &params {
            compiled.set_param(name, data);
        }
        if !packed.is_empty() {
            upload_packed_opt(
                &mut compiled,
                self.gguf_loader.as_mut(),
                &packed,
                &mut self.packed_bytes_cache,
            )?;
        }
        eprintln!(
            "[qwen35] uploaded predict {} F32 + {} packed params in {:.2?}",
            params.len(),
            packed.len(),
            t.elapsed(),
        );
        self.compiled = Some(compiled);
        Ok(())
    }

    pub fn predict_logits(&mut self, prompt_ids: &[u32]) -> Result<Qwen35PrefillOutput> {
        let out = self
            .predict_logits_batch(&[prompt_ids.to_vec()])
            .map(|v| v.into_iter().next().unwrap())?;
        // Preflight guard: a degenerate all-zero (or all-equal) logits
        // tensor is the signature of a broken forward pass — a buggy
        // op writing zeros, a packed-K-quant dispatch mis-routed, an
        // arena slot being read from the wrong offset, etc. Fail fast
        // with a clear error rather than silently returning argmax =
        // vocab_size − 1.
        if !out.logits.is_empty() {
            let mut min = f32::INFINITY;
            let mut max = f32::NEG_INFINITY;
            for &v in &out.logits {
                if v.is_finite() {
                    if v < min {
                        min = v;
                    }
                    if v > max {
                        max = v;
                    }
                }
            }
            if (max - min).abs() < 1e-6 {
                bail!(
                    "qwen35: predict_logits returned degenerate output \
                     (min={min}, max={max}) — the forward pass produced \
                     all-equal logits, which indicates a broken op or a \
                     mis-routed weight tensor in the trunk. Re-run with \
                     RUST_LOG=debug to capture the offending layer."
                );
            }
        }
        Ok(out)
    }

    /// Prefill forward for `batch` prompts (must equal `self.batch()`).
    /// Each row may have a different length; all are zero-padded to
    /// `max_seq` in the compiled graph.
    pub fn predict_logits_batch(
        &mut self,
        batch_prompts: &[Vec<u32>],
    ) -> Result<Vec<Qwen35PrefillOutput>> {
        if batch_prompts.len() != self.batch {
            bail!(
                "qwen35: expected {} prompts (batch={}), got {}",
                self.batch,
                self.batch,
                batch_prompts.len()
            );
        }
        let max_prompt = batch_prompts.iter().map(|p| p.len()).max().unwrap_or(0);
        if max_prompt > self.max_seq {
            bail!(
                "qwen35: prompt length {max_prompt} exceeds compiled max_seq={}",
                self.max_seq
            );
        }
        let padded = pack_input_ids(batch_prompts, self.max_seq)?;
        let prompt_lens: Vec<usize> = batch_prompts.iter().map(|p| p.len()).collect();
        let last_idx = last_token_indices(&prompt_lens);

        // Match decode/prefill: when the predict graph uses host embed
        // (Fara BF16 / large vocab), gather rows here — do not leave
        // `inputs_embeds` unset (that yields all-zero logits).
        let host_embeds: Vec<f32> = if self.host_embed && self.weights.embd_elems() != 0 {
            self.gather_host_embeds(&padded)?
        } else {
            Vec::new()
        };

        let mut feeds: Vec<(&str, &[f32])> = vec![("input_ids", padded.as_slice())];
        if self.last_logits_only {
            feeds.push(("last_token_idx", last_idx.as_slice()));
        }
        if !host_embeds.is_empty() {
            feeds.push(("inputs_embeds", host_embeds.as_slice()));
        }
        let zero_in = zero_recurrent_inputs(&self.cfg, self.batch);
        for (name, data) in &zero_in {
            feeds.push((name, data.as_slice()));
        }
        // Prefill RoPE table must cover the compiled sequence extent
        // (`max_seq`), not only the unpadded prompt length.
        let rope_owned = self.mrope_prefill_rope_feeds(self.max_seq);
        for (name, data) in &rope_owned {
            feeds.push((name.as_str(), data.as_slice()));
        }
        self.ensure_predict_compiled()?;
        let outs = self.compiled.as_mut().unwrap().run(&feeds);
        if outs.is_empty() {
            bail!("qwen35: forward produced no outputs");
        }
        // RLX_QWEN35_DEBUG_LAYERS=1 enabled extra per-layer outputs in
        // the predict graph (see `ensure_predict_compiled`). Dump stats
        // here so the next debugger can locate which layer first emits
        // zero/NaN values without re-running the entire 18-min cycle.
        if rlx_ir::env::var_result("RLX_QWEN35_DEBUG_LAYERS").as_deref() == Ok("1") {
            // When `export_trunk_layer_hiddens` is on, builder emits:
            //   outs[0] = post-embed last token [batch, n_embd]
            //   outs[1..n_layers] = after trunk layers 0..n_layers-1
            //   outs[n_layers+1] = logits [batch, vocab]
            // (layer hiddens are pushed *before* the LM head — see builder).
            let n_layers = self.cfg.num_hidden_layers - self.cfg.nextn_predict_layers;
            let n_embd = self.cfg.hidden_size;
            let dump_dir = rlx_ir::env::var_result("RLX_QWEN35_DUMP_LAYERS")
                .ok()
                .map(PathBuf::from);
            if let Some(ref dir) = dump_dir {
                std::fs::create_dir_all(dir).with_context(|| {
                    format!("create RLX_QWEN35_DUMP_LAYERS dir {}", dir.display())
                })?;
            }
            let n_hidden_outs = n_layers + 1; // embed + one per layer
            for i in 0..outs.len() {
                let v = &outs[i];
                let mut min = f32::INFINITY;
                let mut max = f32::NEG_INFINITY;
                let mut sum = 0.0f64;
                let mut nan = 0usize;
                let mut nnz = 0usize;
                for &x in v {
                    if x.is_nan() {
                        nan += 1;
                        continue;
                    }
                    sum += x as f64;
                    if x < min {
                        min = x;
                    }
                    if x > max {
                        max = x;
                    }
                    if x != 0.0 {
                        nnz += 1;
                    }
                }
                let mean = sum / v.len().max(1) as f64;
                let is_logits = i >= n_hidden_outs;
                let label = if is_logits {
                    if i == n_hidden_outs {
                        "logits".to_string()
                    } else {
                        format!("extra_{:02}", i - n_hidden_outs)
                    }
                } else if i == 0 {
                    "embed".to_string()
                } else {
                    format!("layer_{:02}", i - 1)
                };
                eprintln!(
                    "[qwen35][debug-layers] {label}: len={} nnz={} nan={} min={} max={} mean={:.6}",
                    v.len(),
                    nnz,
                    nan,
                    min,
                    max,
                    mean
                );
                if let Some(ref dir) = dump_dir {
                    let path = dir.join(format!("{label}.npy"));
                    let (rows, cols) = if is_logits {
                        (self.batch, v.len() / self.batch.max(1))
                    } else {
                        (self.batch, n_embd)
                    };
                    write_npy_f32_row_major(&path, rows, cols, v)
                        .with_context(|| format!("write layer dump {}", path.display()))?;
                }
            }
            if let Some(ref dir) = dump_dir {
                eprintln!(
                    "[qwen35][debug-layers] wrote {} tensors under {}",
                    outs.len(),
                    dir.display()
                );
            }
        }
        let n_layers = self.cfg.num_hidden_layers - self.cfg.nextn_predict_layers;
        // With DEBUG_LAYERS, layer hiddens precede logits in `outs`.
        let logits_idx = if rlx_ir::env::var_result("RLX_QWEN35_DEBUG_LAYERS").as_deref() == Ok("1")
        {
            n_layers + 1
        } else {
            0
        };
        anyhow::ensure!(
            logits_idx < outs.len(),
            "qwen35: missing logits output (idx={logits_idx}, outs={})",
            outs.len()
        );

        // Host tied-head: graph emitted normed hidden; score against the
        // F32 embedding table (or packed GGUF LM head via lm_loader).
        if self.fast_greedy_lm_head {
            let n_embd = self.cfg.hidden_size;
            // The predict graph emits EITHER the last position's hidden row per
            // sequence (`[batch, n_embd]`) or every padded position
            // (`[batch, max_seq, n_embd]`), and which one is a property of the
            // BACKEND, not of this call: Metal narrows to the last row inside
            // the graph, while the CPU thunk path hands back the whole tensor.
            //
            // Assuming the narrow shape made `predict_logits` fail outright on
            // CPU — `expected hidden [1, 1024], got len=86016`, which is
            // max_seq x n_embd — so `LmRunner::predict_logits` was unusable for
            // this family on CPU even though `generate` worked, and anything
            // comparing prefill logits across devices could not run at all.
            //
            // Take each sequence's last REAL token (`last_idx`), not the last
            // padded row: the padding is zeros, so scoring it would return the
            // same meaningless argmax for every prompt.
            let full = &outs[logits_idx];
            let hidden_owned: Vec<f32> = if full.len() == self.batch * n_embd {
                full.clone()
            } else if full.len() == self.batch * self.max_seq * n_embd {
                let mut v = Vec::with_capacity(self.batch * n_embd);
                for b in 0..self.batch {
                    let row = b * self.max_seq + last_idx[b] as usize;
                    let off = row * n_embd;
                    anyhow::ensure!(
                        off + n_embd <= full.len(),
                        "qwen35: last-token row {row} out of range in hidden len={}",
                        full.len()
                    );
                    v.extend_from_slice(&full[off..off + n_embd]);
                }
                v
            } else {
                anyhow::bail!(
                    "qwen35: fast_greedy predict expected hidden [{}, {}] or [{}, {}, {}], \
                     got len={}",
                    self.batch,
                    n_embd,
                    self.batch,
                    self.max_seq,
                    n_embd,
                    full.len()
                );
            };
            let hidden = &hidden_owned;
            let mut per_batch = Vec::with_capacity(self.batch);
            for b in 0..self.batch {
                let h = &hidden[b * n_embd..(b + 1) * n_embd];
                let row = lm_head_logits_row(&self.weights, &self.cfg, h, self.lm_loader())?;
                let sample_vocab = self.effective_vocab(row.len());
                let mut row = row;
                row.truncate(sample_vocab);
                per_batch.push(Qwen35PrefillOutput {
                    logits: row,
                    mtp_logits: None,
                    vocab_size: sample_vocab,
                });
            }
            return Ok(per_batch);
        }

        let vocab_size = if self.last_logits_only {
            outs[logits_idx].len() / self.batch
        } else {
            outs[logits_idx].len() / (self.batch * self.max_seq)
        };
        let sample_vocab = self.effective_vocab(vocab_size);
        let mtp_logits = if self.enable_mtp && outs.len() >= 2 && logits_idx == 0 {
            Some(outs[1].clone())
        } else {
            None
        };
        let mut per_batch = Vec::with_capacity(self.batch);
        for b in 0..self.batch {
            // `last_logits_only` graphs already gathered the final position,
            // so their output is [batch, vocab]. Otherwise it is
            // [batch, max_seq, vocab] and the caller wants the row for the
            // last *prompt* token — indexing at `b * vocab` would return
            // position 0 for every prompt, which reads as a model that
            // ignores everything after its first token.
            let start = if self.last_logits_only {
                b * vocab_size
            } else {
                let last = prompt_lens[b].saturating_sub(1);
                (b * self.max_seq + last) * vocab_size
            };
            let mut row = outs[logits_idx][start..start + vocab_size].to_vec();
            row.truncate(sample_vocab);
            per_batch.push(Qwen35PrefillOutput {
                logits: row,
                mtp_logits: mtp_logits.as_ref().map(|m| {
                    let m_vocab = m.len() / self.batch.max(1);
                    let mut mv = m[b * m_vocab..(b + 1) * m_vocab].to_vec();
                    mv.truncate(sample_vocab);
                    mv
                }),
                vocab_size: sample_vocab,
            });
        }
        Ok(per_batch)
    }

    /// Greedy autoregressive generation with decode-state caching (batch=1).
    pub fn generate<F>(&mut self, prompt_ids: &[u32], n_new: usize, on_token: F) -> Result<Vec<u32>>
    where
        F: FnMut(u32) -> bool,
    {
        self.generate_with_opts(prompt_ids, n_new, SampleOpts::greedy(), on_token)
    }

    /// Autoregressive generation with sampling options (batch=1).
    pub fn generate_with_opts<F>(
        &mut self,
        prompt_ids: &[u32],
        n_new: usize,
        opts: SampleOpts,
        mut on_token: F,
    ) -> Result<Vec<u32>>
    where
        F: FnMut(u32) -> bool,
    {
        if self.batch != 1 {
            bail!(
                "qwen35::generate: runner batch={} — use generate_batch() instead",
                self.batch
            );
        }
        let generated = self
            .generate_batch_with_opts(&[prompt_ids.to_vec()], n_new, None, opts, |_, tok| {
                on_token(tok)
            })?
            .into_iter()
            .next()
            .unwrap_or_default();
        Ok(generated)
    }

    /// Batched greedy generation. `prompts.len()` must equal `self.batch()`.
    pub fn generate_batch<F>(
        &mut self,
        prompts: &[Vec<u32>],
        n_new: usize,
        on_token: F,
    ) -> Result<Vec<Vec<u32>>>
    where
        F: FnMut(usize, u32) -> bool,
    {
        self.generate_batch_with_opts(prompts, n_new, None, SampleOpts::greedy(), on_token)
    }

    /// Batched generation with per-row token limits and sampling.
    ///
    /// `n_new_per_row`: optional per-row max new tokens (defaults to `n_new`).
    pub fn generate_batch_with_opts<F>(
        &mut self,
        prompts: &[Vec<u32>],
        n_new: usize,
        n_new_per_row: Option<&[usize]>,
        opts: SampleOpts,
        mut on_token: F,
    ) -> Result<Vec<Vec<u32>>>
    where
        F: FnMut(usize, u32) -> bool,
    {
        if prompts.is_empty() {
            bail!("qwen35::generate_batch: prompts must be non-empty");
        }
        if prompts.len() != self.batch {
            bail!(
                "qwen35::generate_batch: expected {} prompts, got {}",
                self.batch,
                prompts.len()
            );
        }
        if let Some(limits) = n_new_per_row
            && limits.len() != self.batch
        {
            bail!(
                "qwen35::generate_batch: n_new_per_row len {} != batch {}",
                limits.len(),
                self.batch
            );
        }
        for (i, p) in prompts.iter().enumerate() {
            if p.is_empty() {
                bail!("qwen35::generate_batch: prompt row {i} is empty");
            }
        }

        self.decode_cache = None;

        let _prompt_lens: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
        let row_limits: Vec<usize> = if let Some(limits) = n_new_per_row {
            limits.to_vec()
        } else {
            vec![n_new; self.batch]
        };

        crate::trace::reset_tap_step();
        crate::trace::log_generate_header(
            self.device,
            self.fast_greedy_lm_head,
            crate::flow::host_embed_enabled_for_bytes(self.weights.embd_elems() * 4),
            self.gguf_loader.is_some(),
            self.max_seq,
            self.lm_vocab_size(),
            n_new,
        );

        let bench = rlx_ir::env::flag("RLX_QWEN35_BENCH");
        let t_all = Instant::now();
        let t_prefill = Instant::now();
        let (trunk, mut cache, trunk_is_hidden) = self.prefill_or_reuse(prompts, &opts)?;
        // Bound a long prompt's KV immediately so the first decode steps read a
        // capped cache (sink+window). No-op unless enabled.
        self.maybe_evict_kv(&mut cache);
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1e3;

        if crate::trace::tap_enabled() {
            let n_embd = self.cfg.hidden_size;
            let row = if trunk.len() >= n_embd {
                &trunk[..n_embd]
            } else {
                trunk.as_slice()
            };
            // Prefill trunk is hidden when fast_greedy, else logits.
            let kind = if self.fast_greedy_lm_head {
                "hidden"
            } else {
                "logits"
            };
            let fp = crate::trace::fingerprint(row, 16);
            crate::trace::emit_tap("prefill", Some(0), None, kind, &fp);
        }

        let mut generated: Vec<Vec<u32>> = vec![Vec::new(); self.batch];
        let mut active = vec![true; self.batch];
        let mut row_gen_count = vec![0usize; self.batch];

        let t_decode = Instant::now();
        let mut step_timer = crate::trace::StepTimer::start();
        let mut next_tokens = if trunk_is_hidden && opts.greedy {
            crate::trace::log_lm_head_path("host_greedy");
            step_timer.time_lm(|| self.argmax_batch_from_hidden(&trunk))?
        } else if trunk_is_hidden
            && sample_lm_cap(&opts, self.lm_vocab_size()) < self.lm_vocab_size()
        {
            crate::trace::log_lm_head_path("host_sample");
            step_timer.time_lm(|| self.sample_batch_from_hidden(&trunk, opts, &row_gen_count))?
        } else {
            crate::trace::log_lm_head_path("graph_or_logits");
            let logits = step_timer.time_lm(|| self.trunk_to_logits(trunk, trunk_is_hidden))?;
            if crate::trace::tap_enabled() && !logits.is_empty() {
                let row = &logits[..logits.len().min(self.lm_vocab_size())];
                let fp = crate::trace::fingerprint(row, 16);
                crate::trace::emit_tap("prefill", Some(0), None, "logits", &fp);
            }
            sample_logits_batch(
                &logits,
                self.lm_vocab_size(),
                self.batch,
                opts,
                &row_gen_count,
            )
        };
        if n_new > 0 {
            for b in 0..self.batch {
                if row_gen_count[b] >= row_limits[b] {
                    active[b] = false;
                    continue;
                }
                let tok = next_tokens[b];
                generated[b].push(tok);
                row_gen_count[b] += 1;
                active[b] = on_token(b, tok) && row_gen_count[b] < row_limits[b];
            }
            if self.batch == 1 {
                step_timer.finish(0, next_tokens[0]);
                if crate::trace::tap_enabled() {
                    crate::trace::emit_tap(
                        "token",
                        Some(0),
                        Some(next_tokens[0]),
                        "chosen",
                        &crate::trace::fingerprint(&[next_tokens[0] as f32], 1),
                    );
                }
            }
        }

        for step in 1..n_new {
            if !active.iter().any(|&a| a) {
                break;
            }
            if cache.past_seq >= self.max_seq - 1 {
                bail!("qwen35: decode cache reached max_seq={}", self.max_seq);
            }
            let mut step_timer = crate::trace::StepTimer::start();
            next_tokens = step_timer
                .time_run(|| self.decode_step(&mut cache, &next_tokens, &row_gen_count, opts))?;
            self.maybe_evict_kv(&mut cache);
            step_timer.time_cache(|| {
                self.decode_cache = Some(cache.clone());
            });
            for b in 0..self.batch {
                if !active[b] || row_gen_count[b] >= row_limits[b] {
                    active[b] = false;
                    continue;
                }
                let tok = next_tokens[b];
                generated[b].push(tok);
                row_gen_count[b] += 1;
                active[b] = on_token(b, tok) && row_gen_count[b] < row_limits[b];
            }
            if self.batch == 1 {
                step_timer.finish(step, next_tokens[0]);
                if crate::trace::tap_enabled() {
                    crate::trace::emit_tap(
                        "token",
                        Some(step),
                        Some(next_tokens[0]),
                        "chosen",
                        &crate::trace::fingerprint(&[next_tokens[0] as f32], 1),
                    );
                }
            }
        }
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1e3;
        let total_ms = t_all.elapsed().as_secs_f64() * 1e3;
        if bench {
            let prompt_tokens: usize = prompts.iter().map(|p| p.len()).sum();
            let new_tokens: usize = generated.iter().map(|g| g.len()).sum();
            let ms_per_tok = if new_tokens > 0 {
                decode_ms / new_tokens as f64
            } else {
                0.0
            };
            let tok_s = if decode_ms > 0.0 {
                new_tokens as f64 / (decode_ms / 1e3)
            } else {
                0.0
            };
            eprintln!(
                "[qwen35][bench] device={:?} prompt_tokens={prompt_tokens} new_tokens={new_tokens} \
                 prefill_ms={prefill_ms:.1} decode_ms={decode_ms:.1} total_ms={total_ms:.1} \
                 ms/tok={ms_per_tok:.1} tok/s={tok_s:.3}",
                self.device
            );
        }
        Ok(generated)
    }

    /// Continue generation from the LIVE decode cache seeded by a prior
    /// [`Self::generate_with_opts`]/[`Self::generate_batch_with_opts`] call
    /// (batch==1), **without re-prefilling the history**. This is the
    /// incremental / streaming-continuation path: instead of paying an
    /// `O(prompt + generated + close)` prefill to append a few tokens, each
    /// `feed` token is folded into the KV + GDN state with one decode step
    /// (`O(feed)`), then up to `n_new` tokens are generated and streamed via
    /// `on_token` (return `false` to stop early).
    ///
    /// `feed` must lead with the **pending** token — the last token returned by
    /// the previous generation, which was sampled but not yet folded into the
    /// cache (the generation loop always leaves its final token pending). For a
    /// thinking-budget close that is `[last_generated, <close tokens>…]`.
    ///
    /// The returned tokens are the newly generated ones (not `feed`). On return
    /// the cache again has its final token pending, so `generate_continue` can be
    /// chained (lead the next `feed` with the last returned token).
    pub fn generate_continue<F>(
        &mut self,
        feed: &[u32],
        n_new: usize,
        opts: SampleOpts,
        mut on_token: F,
    ) -> Result<Vec<u32>>
    where
        F: FnMut(u32) -> bool,
    {
        if self.batch != 1 {
            bail!(
                "qwen35::generate_continue: requires batch=1 (runner batch={})",
                self.batch
            );
        }
        if feed.is_empty() {
            bail!(
                "qwen35::generate_continue: `feed` must be non-empty \
                 (lead it with the pending last-generated token)"
            );
        }
        let mut cache = self.decode_cache.take().ok_or_else(|| {
            anyhow!("qwen35::generate_continue: no live decode cache; run generate first")
        })?;

        // Fold all-but-last feed tokens into the cache: advance KV + GDN state
        // one decode step each, discarding the sampled prediction (the true next
        // token is known — it's the following `feed` entry). This is the O(feed)
        // incremental prefill that replaces re-running the full prompt.
        for &tok in &feed[..feed.len() - 1] {
            if cache.past_seq >= self.max_seq - 1 {
                self.decode_cache = Some(cache);
                bail!(
                    "qwen35::generate_continue: cache reached max_seq={} while feeding",
                    self.max_seq
                );
            }
            let row_gen = dense_generated_per_row(&cache);
            self.decode_step(&mut cache, &[tok], &row_gen, opts)?;
        }

        // The last feed token is the current input; its decode step yields the
        // first generated token. From there the loop mirrors the main decode
        // loop, leaving the final token pending for chained continuation.
        let mut next = *feed.last().unwrap();
        let mut generated = Vec::with_capacity(n_new);
        for _ in 0..n_new {
            if cache.past_seq >= self.max_seq - 1 {
                break;
            }
            let row_gen = dense_generated_per_row(&cache);
            let preds = self.decode_step(&mut cache, &[next], &row_gen, opts)?;
            next = preds[0];
            generated.push(next);
            if !on_token(next) {
                break;
            }
        }
        self.decode_cache = Some(cache);
        Ok(generated)
    }

    /// Prefill and return trunk logits for the last prompt position.
    /// Seeds the decode cache so subsequent [`Self::decode_get_logits`] calls work.
    pub fn prefill_get_last_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
        Ok(self.prefill_seed_for_decode(prompt_ids)?.trunk_logits)
    }

    /// Prefill-cache seed + decode cache for spec decode / MTP draft paths.
    pub fn prefill_seed_for_decode(&mut self, prompt_ids: &[u32]) -> Result<Qwen35PrefillSeed> {
        if self.batch != 1 {
            bail!(
                "qwen35: prefill_seed_for_decode requires batch=1 (runner batch={})",
                self.batch
            );
        }
        // Opt-in: process the prompt through the DECODE path so the prompt KV/GDN
        // state is bit-identical to sequential decode (prefill↔decode consistency,
        // at higher TTFT). The default parallel prefill flow computes the prompt
        // with a different (faster) attention/GDN accumulation.
        if self.exact_prefill {
            return self.exact_prefill_seed(prompt_ids);
        }
        let (trunk, _, mtp_logits) = self.prefill_seed_decode_cache(&[prompt_ids.to_vec()])?;
        Ok(Qwen35PrefillSeed {
            trunk_logits: self.trunk_to_logits(trunk, self.fast_greedy_lm_head)?,
            mtp_logits,
        })
    }

    /// Bit-exact-to-decode prompt prefill: seed an EMPTY decode cache and run the
    /// whole prompt through `prefill_chunk` (the decode trunk-layer graph verify
    /// validated as bit-identical to sequential decode). The resulting cache +
    /// seed logits match what token-by-token decoding of the prompt would produce.
    /// Slower TTFT than the parallel prefill flow; use when prefill↔decode must be
    /// bit-consistent (e.g. exact prefix caching / spec-decode from a fresh prompt).
    pub fn exact_prefill_seed(&mut self, prompt_ids: &[u32]) -> Result<Qwen35PrefillSeed> {
        if self.batch != 1 {
            bail!("qwen35: exact_prefill_seed requires batch=1");
        }
        if prompt_ids.is_empty() {
            bail!("qwen35: exact_prefill_seed empty prompt");
        }
        let mut cache = Qwen35DecodeCache::empty(&self.cfg, 1);
        let trunk = self.prefill_chunk(&mut cache, prompt_ids)?;
        self.decode_cache = Some(cache);
        Ok(Qwen35PrefillSeed {
            trunk_logits: trunk,
            mtp_logits: None,
        })
    }

    /// Multimodal prefill: vision-encode `rgb`, splice into `prompt` at
    /// [`MEDIA_MARKER`](crate::MEDIA_MARKER), seed decode cache.
    pub fn prefill_multimodal(
        &mut self,
        prompt: &str,
        rgb: &[u8],
        img_w: usize,
        img_h: usize,
        tokenizer: Option<&std::path::Path>,
    ) -> Result<Qwen35PrefillSeed> {
        let (trunk, mtp_logits) =
            self.prefill_multimodal_trunk(prompt, rgb, img_w, img_h, tokenizer)?;
        Ok(Qwen35PrefillSeed {
            trunk_logits: self.trunk_to_logits(trunk, self.fast_greedy_lm_head)?,
            mtp_logits,
        })
    }

    /// Prefill from an already-assembled multimodal payload (tests / custom tokenizers).
    pub fn prefill_from_assembled(
        &mut self,
        prefill: MultimodalPrefill,
    ) -> Result<Qwen35PrefillSeed> {
        if self.batch != 1 {
            bail!(
                "qwen35: prefill_from_assembled requires batch=1 (runner batch={})",
                self.batch
            );
        }
        self.mrope_section_positions = Some(prefill.mrope_sections.clone());
        let (trunk, _, mtp_logits) = self.prefill_seed_from_hidden(prefill)?;
        Ok(Qwen35PrefillSeed {
            trunk_logits: self.trunk_to_logits(trunk, self.fast_greedy_lm_head)?,
            mtp_logits,
        })
    }

    fn prefill_multimodal_trunk(
        &mut self,
        prompt: &str,
        rgb: &[u8],
        img_w: usize,
        img_h: usize,
        tokenizer: Option<&std::path::Path>,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        if self.batch != 1 {
            bail!(
                "qwen35: prefill_multimodal requires batch=1 (runner batch={})",
                self.batch
            );
        }
        // Clone the phase callback up front so we can report progress without
        // holding a borrow of `self` across the vision-encode / prefill calls.
        let phase = self.multimodal_phase_cb.clone();
        if let Some(p) = &phase {
            p("vision");
        }
        let t_vis = Instant::now();
        let vision = {
            let enc = self
                .vision_encoder
                .as_mut()
                .ok_or_else(|| anyhow!("qwen35: prefill_multimodal requires .mmproj(...)"))?;
            enc.encode_rgb(rgb, img_w, img_h)?
        };
        eprintln!(
            "[qwen35] vision encode: grid={}x{} tokens={} (src={}x{}) in {:.1}ms",
            vision.grid_x,
            vision.grid_y,
            vision.n_tokens,
            img_w,
            img_h,
            t_vis.elapsed().as_secs_f64() * 1e3
        );
        // Vision tower is only needed for encode; drop it before the dense
        // LLM graphs so its F32 param clone is not resident with prefill.
        if release_host_dense_enabled(self.device, &self.weights) {
            self.vision_encoder = None;
            eprintln!("[qwen35] dropped vision encoder after encode (low-mem)");
        }
        if self.weights.token_embd().is_empty() {
            bail!("qwen35: multimodal prefill requires token_embd weights");
        }
        let weights_path = self.weights_path.as_path();
        if weights_path.as_os_str().is_empty() {
            bail!("qwen35: multimodal prefill requires a GGUF weights path (for tokenizer)");
        }
        let n_embd = self.cfg.hidden_size;
        let mm = MultimodalPrompt {
            prompt,
            vision: &vision,
        };
        let prefill = mm.assemble(
            |text| encode_prompt_auto(weights_path, tokenizer, text),
            self.weights.token_embd(),
            n_embd,
            0,
        )?;
        eprintln!(
            "[qwen35] multimodal seq={} (vision_tokens={})",
            prefill.seq.len(),
            vision.n_tokens
        );
        self.mrope_section_positions = Some(prefill.mrope_sections.clone());
        if let Some(p) = &phase {
            p("prefill");
        }
        let (trunk, _, mtp_logits) = self.prefill_seed_from_hidden(prefill)?;
        Ok((trunk, mtp_logits))
    }

    /// Autoregressive generation from a multimodal prompt (batch=1).
    pub fn generate_multimodal_with_opts<F>(
        &mut self,
        prompt: &str,
        rgb: &[u8],
        img_w: usize,
        img_h: usize,
        tokenizer: Option<&std::path::Path>,
        n_new: usize,
        opts: SampleOpts,
        on_token: F,
    ) -> Result<Vec<u32>>
    where
        F: FnMut(u32) -> bool,
    {
        if self.batch != 1 {
            bail!(
                "qwen35: generate_multimodal requires batch=1 (runner batch={})",
                self.batch
            );
        }
        self.reset_for_multimodal_sequence();
        let (trunk, _) = self.prefill_multimodal_trunk(prompt, rgb, img_w, img_h, tokenizer)?;
        self.generate_after_multimodal_prefill(trunk, n_new, opts, on_token)
    }

    /// Autoregressive generation (batch=1) from a prompt whose embeddings and
    /// M-RoPE positions were assembled by the caller — for VLM families that
    /// put their own vision tower in front of this trunk (`rlx-minicpm-v`).
    ///
    /// Decode continues from the last prefill position (`sections.last()[0] +
    /// 1`), which equals HF's `max(position_ids) + 1` whenever the prompt ends
    /// in text, as every chat template does.
    pub fn generate_from_assembled_with_opts<F>(
        &mut self,
        prefill: MultimodalPrefill,
        n_new: usize,
        opts: SampleOpts,
        on_token: F,
    ) -> Result<Vec<u32>>
    where
        F: FnMut(u32) -> bool,
    {
        if self.batch != 1 {
            bail!(
                "qwen35: generate_from_assembled requires batch=1 (runner batch={})",
                self.batch
            );
        }
        self.reset_for_multimodal_sequence();
        self.mrope_section_positions = Some(prefill.mrope_sections.clone());
        let (trunk, _, _) = self.prefill_seed_from_hidden(prefill)?;
        self.generate_after_multimodal_prefill(trunk, n_new, opts, on_token)
    }

    /// Fresh sequence — invalidate any GPU-resident K/V binding so the first
    /// decode step re-seeds from this prompt's cache (see the same reset in
    /// `prefill_seed_decode_cache`). The hidden prefill does not route through
    /// that function, so without this a second multimodal turn would decode
    /// against the previous turn's resident K/V.
    fn reset_for_multimodal_sequence(&mut self) {
        self.decode_cache = None;
        self.gpu_kv_upper = 0;
        self.gdn_resident = None;
    }

    /// Decode loop shared by the multimodal entry points: sample from the
    /// prefill trunk, then step the cache the hidden prefill seeded.
    fn generate_after_multimodal_prefill<F>(
        &mut self,
        trunk: Vec<f32>,
        n_new: usize,
        opts: SampleOpts,
        mut on_token: F,
    ) -> Result<Vec<u32>>
    where
        F: FnMut(u32) -> bool,
    {
        let mut cache = self
            .decode_cache
            .take()
            .ok_or_else(|| anyhow!("qwen35: multimodal prefill did not seed decode cache"))?;
        if rlx_ir::env::flag("RLX_QWEN35_DEBUG_LOGITS") {
            let n_embd = self.cfg.hidden_size;
            let h = &trunk[..n_embd.min(trunk.len())];
            let (norm_sq, abs_max) = h
                .iter()
                .fold((0f32, 0f32), |(s, m), &x| (s + x * x, m.max(x.abs())));
            eprintln!(
                "[qwen35][debug] trunk_l2={:.4} absmax={:.4} n_embd={} mrope_interleaved={}",
                norm_sq.sqrt(),
                abs_max,
                n_embd,
                self.cfg.mrope_interleaved
            );
            if let Ok((idx, score)) =
                greedy_lm_head_argmax(&self.weights, &self.cfg, h, self.lm_loader())
            {
                eprintln!("[qwen35][debug] lm_argmax id={idx} score={score:.4}");
            }
        }
        let mut next_tokens = if self.fast_greedy_lm_head && opts.greedy {
            self.argmax_batch_from_hidden(&trunk)?
        } else if self.fast_greedy_lm_head
            && sample_lm_cap(&opts, self.lm_vocab_size()) < self.lm_vocab_size()
        {
            self.sample_batch_from_hidden(&trunk, opts, &[0])?
        } else {
            let logits = self.trunk_to_logits(trunk, self.fast_greedy_lm_head)?;
            sample_logits_batch(&logits, self.lm_vocab_size(), 1, opts, &[0])
        };
        let mut generated = Vec::new();
        if n_new > 0 {
            let tok = next_tokens[0];
            generated.push(tok);
            if !on_token(tok) {
                return Ok(generated);
            }
        }
        for _ in 1..n_new {
            if cache.past_seq >= self.max_seq - 1 {
                bail!("qwen35: decode cache reached max_seq={}", self.max_seq);
            }
            // Dense batch=1: derive generated count from cache so bucketed masks
            // keep every prior token visible (do not freeze at 0).
            let row_gen = dense_generated_per_row(&cache);
            next_tokens = self.decode_step(&mut cache, &next_tokens, &row_gen, opts)?;
            let tok = next_tokens[0];
            generated.push(tok);
            self.decode_cache = Some(cache.clone());
            if !on_token(tok) {
                break;
            }
        }
        Ok(generated)
    }

    /// Greedy multimodal generation (batch=1).
    pub fn generate_multimodal<F>(
        &mut self,
        prompt: &str,
        rgb: &[u8],
        img_w: usize,
        img_h: usize,
        tokenizer: Option<&std::path::Path>,
        n_new: usize,
        on_token: F,
    ) -> Result<Vec<u32>>
    where
        F: FnMut(u32) -> bool,
    {
        self.generate_multimodal_with_opts(
            prompt,
            rgb,
            img_w,
            img_h,
            tokenizer,
            n_new,
            SampleOpts::greedy(),
            on_token,
        )
    }

    /// Run the prefill-cache graph, seed decode state, return flattened batch logits.
    /// Padded KV rows for a reuse chunk ending at `rows`: the prefill bucket
    /// of that length (`RLX_QWEN35_REUSE_UPPER=max` pads to `max_seq`, as
    /// speculative verify does).
    fn reuse_chunk_upper(&self, rows: usize) -> usize {
        if std::env::var("RLX_QWEN35_REUSE_UPPER").is_ok_and(|v| v == "max") {
            return self.verify_bucket_upper(rows);
        }
        rlx_core::prefill_bucket_for_device(rows, self.max_seq, self.device).max(rows)
    }

    /// Free the reuse chunk graphs compiled for narrower padding than `upper`:
    /// a conversation only grows, so they would sit idle, each with its own
    /// arena. (Speculative verify compiles at `max_seq`, never below this.)
    fn drop_chunk_graphs_below(&mut self, upper: usize) {
        let before = self.verify_bucket_graphs.len();
        self.verify_bucket_graphs.retain(|&(u, _), _| u >= upper);
        if self.verify_bucket_graphs.len() < before {
            trim_accelerator_arena_pool(self.device);
        }
    }

    /// Process `prompts` for generation, reusing the last processed prompt
    /// when this one extends it: only the new tokens go through the model
    /// ([`Self::prefill_chunk`], in chunks of a few fixed sizes so each size
    /// compiles once), and decode then re-seeds its GPU state from the result.
    /// Measured on Qwen3.5-0.8B (Metal, a 1,911-token prompt plus 16 new
    /// tokens): first token 2.86 s cold, 0.46 s reusing; whole chat rounds of
    /// ~36 new tokens 3x faster, ~150 new tokens 2.5-3.5x, token for token the
    /// same. Only up to `RLX_QWEN35_PREFIX_REUSE_MAX_NEW` (512) new tokens:
    /// past that, the prompt is processed in full (and kept for the next one).
    ///
    /// Returns the last position's output (`hidden` = it is a hidden state,
    /// not logits) and the decode cache, as [`Self::prefill_seed_decode_cache`]
    /// does. Greedy, batch-1 text only; `RLX_QWEN35_PREFIX_REUSE=0` turns it off.
    fn prefill_or_reuse(
        &mut self,
        prompts: &[Vec<u32>],
        opts: &SampleOpts,
    ) -> Result<(Vec<f32>, Qwen35DecodeCache, bool)> {
        /// Fewer tokens than this are not worth keeping.
        const MIN_PREFIX: usize = 64;
        let eligible = self.batch == 1
            && opts.greedy
            && self.kv_window == 0
            && self.moe_offload.is_none()
            && !self.residual_out
            && std::env::var("RLX_QWEN35_PREFIX_REUSE").map_or(true, |v| v != "0");
        if !eligible {
            self.prefix_snapshot = None;
            let (trunk, cache, _) = self.prefill_seed_decode_cache(prompts)?;
            return Ok((trunk, cache, self.fast_greedy_lm_head));
        }
        let prompt = &prompts[0];

        // (taken, not cloned: the snapshot is replaced below either way, and
        // its cache is the largest thing here, ~24 KB a token)
        // Chunks are padded to the prefill bucket of the prompt so far
        // ([`Self::reuse_chunk_upper`]); padded to `max_seq` (8192) instead, a
        // 128-token chunk took 0.73-1.04 s against 0.37-0.44 s at 3072. With
        // that, measured on a ~2.1k-token chat (Qwen3.5-0.8B, Metal, loaded
        // machine): ~150 new tokens a round 1.2-1.8 s reusing against 4.3-4.6 s
        // in full; ~470 new, 3.3-4.4 s against 3.4-6.2 s. Past ~512 the chunks
        // (a fixed ~0.13 s each, plus the padded KV feed) stop paying.
        let max_new: usize = std::env::var("RLX_QWEN35_PREFIX_REUSE_MAX_NEW")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(512);
        let usable = self.prefix_snapshot.as_ref().is_some_and(|s| {
            let new = prompt.len().saturating_sub(s.tokens.len());
            new != 1 && new <= max_new && prompt.starts_with(&s.tokens)
        });
        if let Some(snap) = usable.then(|| self.prefix_snapshot.take()).flatten() {
            let suffix = &prompt[snap.tokens.len()..];
            if rlx_ir::env::flag("RLX_QWEN35_BENCH") {
                eprintln!(
                    "[qwen35] prefix reuse: {} of {} tokens cached, {} new",
                    snap.tokens.len(),
                    prompt.len(),
                    suffix.len()
                );
            }
            let mut cache = snap.cache;
            let (trunk, hidden) = if suffix.is_empty() {
                (snap.trunk, snap.hidden)
            } else {
                let mut last = Vec::new();
                let mut at = 0;
                for n in reuse_chunks(suffix.len()) {
                    let upper = self.reuse_chunk_upper(cache.past_seq + n);
                    self.drop_chunk_graphs_below(upper);
                    last = self.prefill_chunk_at(&mut cache, &suffix[at..at + n], upper)?;
                    at += n;
                }
                (last, false)
            };
            // Decode masks with `prompt_lens + generated`: left at the cached
            // prompt's length, the new tokens are masked out of every step after
            // the first (the model answered the new question's first word, then
            // went on from the old one).
            cache.prompt_lens = vec![prompt.len()];
            // As a fresh prefill: decode re-seeds its GPU-resident KV and GDN
            // state from this host cache.
            self.gpu_kv_upper = 0;
            self.gdn_resident = None;
            self.prefix_snapshot = snapshot_within_cap(PrefixSnapshot {
                tokens: prompt.clone(),
                cache: cache.clone(),
                trunk: trunk.clone(),
                hidden,
            });
            return Ok((trunk, cache, hidden));
        }

        let (trunk, cache, _) = self.prefill_seed_decode_cache(prompts)?;
        self.prefix_snapshot = (prompt.len() >= MIN_PREFIX)
            .then(|| PrefixSnapshot {
                tokens: prompt.clone(),
                cache: cache.clone(),
                trunk: trunk.clone(),
                hidden: self.fast_greedy_lm_head,
            })
            .and_then(snapshot_within_cap);
        Ok((trunk, cache, self.fast_greedy_lm_head))
    }

    fn prefill_seed_decode_cache(
        &mut self,
        prompts: &[Vec<u32>],
    ) -> Result<(Vec<f32>, Qwen35DecodeCache, Option<Vec<f32>>)> {
        let job = self.prefill_prepare(prompts)?;
        let seq = job.seq;
        let feeds = job.feed_refs();
        let has_moe = self.moe_offload.is_some();
        let num_experts = self.cfg.num_experts;
        let moe_masks = self
            .moe_offload
            .as_ref()
            .map(|m| m.per_layer_resident_masks());
        self.bind_moe_host_weights();

        let outs = if self.dynamic_prefill {
            let config = self.execution_config(prefill_config(self.batch, seq));
            let compile_opts = self.dyn_compile_options(&config);
            let compiled = {
                let cache = self
                    .prefill_dynamic_cache
                    .as_mut()
                    .expect("dynamic prefill cache");
                let cfg = self.cfg.clone();
                let weights = self.weights.clone();
                let runtime_mrope = self.runtime_mrope;
                let mtp_logits_path = self.mtp_logits_path;
                let fast_mtp = self.fast_mtp;
                let fast_greedy = self.fast_greedy_lm_head;
                let max_seq = self.max_seq;
                let need_extract =
                    self.prefill_cache_params.is_empty() && self.prefill_cache_packed.is_empty();
                let captured =
                    std::cell::RefCell::new(None::<(HashMap<String, Vec<f32>>, PackedParams)>);
                let cache_params = &self.prefill_cache_params;
                let cache_packed = &self.prefill_cache_packed;
                let gguf_loader = &mut self.gguf_loader;
                let packed_bytes_cache = &mut self.packed_bytes_cache;
                get_or_specialize_hir_with_options(
                    cache,
                    &config,
                    || {
                        // The cache builds this ONCE and specializes it per
                        // length, so it must be the dynamic-SEQ HIR. A static
                        // HIR at the first prompt's length was reused verbatim
                        // for every later length (its KV export stayed that
                        // long). The conv-state concat that motivated it is now
                        // laid out per piece (`build_linear_layer`).
                        let (hir, params, packed) = build_qwen35_prefill_cache_hir_dynamic_ext(
                            &cfg,
                            weights.clone(),
                            1,
                            max_seq,
                            runtime_mrope,
                            mtp_logits_path,
                            fast_mtp,
                            fast_greedy,
                        )
                        .expect("dynamic prefill HIR");
                        if need_extract {
                            *captured.borrow_mut() = Some((params, packed));
                        }
                        hir
                    },
                    &compile_opts,
                    |c| {
                        // Deferred extract (dense F32): only the specialization
                        // that built the template captured the params. Every
                        // later prompt length is a new compiled graph that
                        // needs them too — re-extract rather than keep a
                        // second host copy, which the deferral exists to avoid.
                        let fresh = captured.borrow_mut().take().map(Ok).or_else(|| {
                            need_extract.then(|| {
                                build_qwen35_prefill_cache_hir_dynamic_ext(
                                    &cfg,
                                    weights.clone(),
                                    1,
                                    max_seq,
                                    runtime_mrope,
                                    mtp_logits_path,
                                    fast_mtp,
                                    fast_greedy,
                                )
                                .map(|(_, params, packed)| (params, packed))
                            })
                        });
                        if let Some(extracted) = fresh {
                            let (params, packed) = extracted?;
                            for (name, data) in &params {
                                c.set_param(name, data);
                            }
                            upload_packed_opt(c, gguf_loader.as_mut(), &packed, packed_bytes_cache)
                                .map(|_| ())
                        } else {
                            for (name, data) in cache_params {
                                c.set_param(name, data);
                            }
                            upload_packed_opt(
                                c,
                                gguf_loader.as_mut(),
                                cache_packed,
                                packed_bytes_cache,
                            )
                            .map(|_| ())
                        }
                    },
                )?
            };
            if has_moe {
                compiled.enable_moe_topk_capture(num_experts);
                if let Some(layers) = &moe_masks {
                    push_moe_residency(compiled, layers);
                }
            }
            let outs = compiled.run(&feeds);
            if let Some(layers) = compiled.take_moe_topk_capture()
                && let Some(mo) = self.moe_offload.as_mut()
            {
                let store = self.moe_store.as_ref();
                if refresh_moe_from_capture(mo, store, compiled, &layers, 0, true)
                    && let Some(store) = self.moe_store.as_ref()
                {
                    store.apply_to_compiled(compiled);
                }
            }
            outs
        } else {
            let compiled = self.prefill_cache.as_mut().expect("static prefill cache");
            if has_moe {
                compiled.enable_moe_topk_capture(num_experts);
                if let Some(layers) = &moe_masks {
                    push_moe_residency(compiled, layers);
                }
            }
            // wgpu / Vulkan implement active extent by shrinking EVERY step's
            // leading dimension by `seq / prefill_cache_seq` — right for
            // sequence-major tensors only. The exported GDN `ssm_state`
            // `[B, H, D, D]` and conv window are not, so half of them came back
            // zero and generation was wrong from the first token (Qwen3.5-0.8B
            // HF dir). Run the full bucket there; the graph masks the padding.
            let outs = if packed_prefill_active_extent_enabled(self.device)
                && !matches!(self.device, Device::Gpu | Device::WebGpu | Device::Vulkan)
                && seq > 0
                && seq < self.prefill_cache_seq
            {
                run_packed_prefill(compiled, self.device, seq, self.prefill_cache_seq, &feeds)
            } else {
                compiled.run(&feeds)
            };
            let layers = if has_moe {
                compiled.take_moe_topk_capture()
            } else {
                None
            };
            if let (Some(mo), Some(layers)) = (self.moe_offload.as_mut(), layers) {
                let store = self.moe_store.as_ref();
                if refresh_moe_from_capture(mo, store, compiled, &layers, 0, true)
                    && let Some(store) = self.moe_store.as_ref()
                {
                    store.apply_to_compiled(compiled);
                }
            }
            outs
        };
        self.prefill_finish(&job, outs)
    }

    /// Everything a prefill run needs, before it runs: the static graph
    /// compiled for the prompt length and the owned feeds. Split from
    /// [`Self::prefill_seed_decode_cache`] so the browser can `await` the run.
    fn prefill_prepare(&mut self, prompts: &[Vec<u32>]) -> Result<PrefillJob> {
        if prompts.len() != self.batch {
            bail!(
                "qwen35: expected {} prompts (batch={}), got {}",
                self.batch,
                self.batch,
                prompts.len()
            );
        }
        for (i, p) in prompts.iter().enumerate() {
            if p.is_empty() {
                bail!("qwen35: prompt row {i} is empty");
            }
        }

        // A fresh prefill starts a NEW sequence whose KV must be pushed into the
        // GPU-resident handles. Those handles are re-seeded by
        // `decode_step_bucketed_resident` only when `gpu_kv_upper != upper`
        // (a bucket change). Without this reset a second `generate()` that lands
        // in the SAME decode bucket keeps `need_rebind=false`, so the resident K/V
        // still holds the PREVIOUS prompt — the new prompt decodes against stale
        // attention (its answer follows the earlier turn's topic). Invalidate the
        // binding so the first decode step of this sequence re-seeds from the fresh
        // host cache below.
        self.gpu_kv_upper = 0;
        // Likewise the resident Gated DeltaNet state of the step-at-a-time path.
        self.gdn_resident = None;

        let prompt_lens: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
        let seq = prompt_lens.iter().copied().max().unwrap();
        if seq > self.max_seq {
            bail!(
                "qwen35: prompt length {seq} exceeds compiled max_seq={}",
                self.max_seq
            );
        }
        // After the length check: the prefill width is chosen FROM `seq`, and a
        // rejected prompt should not trigger a recompile.
        self.ensure_static_prefill_cache(seq)?;
        let prefill_pad = if self.dynamic_prefill {
            seq
        } else {
            if seq > self.prefill_seq {
                bail!(
                    "qwen35: prompt length {seq} exceeds compiled prefill_seq={}",
                    self.prefill_seq
                );
            }
            self.prefill_cache_seq
        };

        let input_ids = pack_input_ids(prompts, prefill_pad)?;
        let last_idx = last_token_indices(&prompt_lens);

        // Host-gathered token embeddings (RLX_QWEN35_HOST_EMBED): the graph
        // takes an `inputs_embeds` input instead of a resident `[vocab,hidden]`
        // F32 table param. We index `token_embd` (already an F32 host `Vec`) by
        // the SAME packed `input_ids` the graph gather would use — so padding
        // rows (token 0) match bit-for-bit. Keeps the 4.7 GiB Bonsai table off
        // the accelerator.
        let host_embeds: Vec<f32> =
            if crate::flow::host_embed_enabled_for_bytes(self.weights.embd_elems() * 4)
                && self.weights.embd_elems() != 0
            {
                self.gather_host_embeds(&input_ids)?
            } else {
                Vec::new()
            };

        let mut feeds: Vec<(&str, &[f32])> = vec![("input_ids", input_ids.as_slice())];
        feeds.push(("last_token_idx", last_idx.as_slice()));
        if !host_embeds.is_empty() {
            feeds.push(("inputs_embeds", host_embeds.as_slice()));
        }
        let zero_in = zero_recurrent_inputs(&self.cfg, self.batch);
        for (name, data) in &zero_in {
            feeds.push((name, data.as_slice()));
        }
        // Tell the GDN scan which trailing positions are padding, or its
        // exported state describes the prompt plus a run of pad tokens.
        //
        // The extent is the COMPILED one, which is `max_seq` — not `seq`,
        // the prompt length. The prefill-cache graph is built once at the
        // full extent and every shorter prompt is padded up to it, so
        // `seq` here would report "nothing is padded" for exactly the
        // prompts that are.
        let padded_seq = input_ids.len() / self.batch.max(1);
        let pad_owned =
            crate::cache::prompt_pad_mask_feeds(&self.cfg, self.batch, padded_seq, &prompt_lens);
        for (name, data) in &pad_owned {
            feeds.push((name.as_str(), data.as_slice()));
        }
        let rope_owned = self.mrope_prefill_rope_feeds(seq);
        for (name, data) in &rope_owned {
            feeds.push((name.as_str(), data.as_slice()));
        }

        let feeds: Vec<(String, Vec<f32>)> = feeds
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_vec()))
            .collect();
        Ok(PrefillJob {
            seq,
            prompt_lens,
            feeds,
        })
    }

    /// Seed the decode cache from a prefill run's outputs.
    fn prefill_finish(
        &mut self,
        job: &PrefillJob,
        outs: Vec<Vec<f32>>,
    ) -> Result<(Vec<f32>, Qwen35DecodeCache, Option<Vec<f32>>)> {
        let (seq, prompt_lens) = (job.seq, &job.prompt_lens);
        let (trunk, mut cache, mtp_logits) = seed_cache_from_outputs(
            &self.cfg,
            self.batch,
            seq,
            prompt_lens,
            outs,
            self.mtp_logits_path,
            self.fast_greedy_lm_head || self.residual_out,
        )?;
        zero_prompt_padding_kv(&self.cfg, &mut cache, seq);
        crate::trace::emit_cache_tap(&cache);
        self.decode_cache = Some(cache.clone());
        // Free prefill device arena before decode on discrete GPUs when both
        // arenas may not fit. Short Metal/MLX/CUDA contexts keep prefill —
        // avoids a multi-second rebuild on the next turn / after warm.
        // Override: RLX_QWEN35_KEEP_PREFILL=1|0.
        //
        // The STATIC prefill path (`!dynamic_prefill`, `prefill_cache` present) is
        // a single fixed-size graph compiled once at `prefill_seq` and reused for
        // any prompt length (padded up to the bucket; MLX trims to the active
        // extent, Metal computes the full bucket on the validated MPSGraph path).
        // Keeping it resident across turns is both correct (no stale seq-symbolic
        // graph) and the whole TTFT win — without it, every turn drops and rebuilds
        // (~6s). Keep by default on unified-memory Metal/MLX regardless of
        // `max_seq`. Gate on PACKED weights: a dense-F32 static prefill graph pins
        // the F32 projections on device (Fara-4B ≈ +17 GiB), which is exactly what
        // the drop exists to avoid — only packed graphs (borrowed mmap bytes) are
        // cheap to keep. Use `has_packed_projections()` (a packed GGUF still keeps a
        // few host-F32 *side* projections, so `has_dense_f32_projections()` is a
        // false-positive here). The seq-symbolic *dynamic* cache is never kept by
        // default (stale-graph hazard); only the explicit env override forces it.
        let static_prefill_kept = !self.dynamic_prefill
            && matches!(self.device, Device::Metal | Device::Mlx)
            && self.weights.has_packed_projections();
        let keep_prefill = match rlx_ir::env::var("RLX_QWEN35_KEEP_PREFILL").as_deref() {
            Some("1") | Some("true") | Some("on") => true,
            Some("0") | Some("false") | Some("off") => false,
            _ => {
                static_prefill_kept
                    || (self.max_seq <= 128
                        && matches!(self.device, Device::Metal | Device::Mlx | Device::Cuda))
            }
        };
        if !keep_prefill
            && matches!(
                self.device,
                Device::Cuda
                    | Device::Rocm
                    | Device::Gpu
                    | Device::Vulkan
                    | Device::Metal
                    | Device::Mlx
            )
        {
            self.drop_prefill_cache();
        }
        Ok((trunk, cache, mtp_logits))
    }

    /// Build + compile (NO run) the static hidden-prefill graph at `bucket` and
    /// cache it. Idempotent: a no-op once the bucket graph is resident. Called
    /// eagerly at model load (`finish_build`) so the first image skips the ~5.6s
    /// MPSGraph compile, and lazily on the first image otherwise.
    pub fn specialize_hidden_prefill(&mut self, bucket: usize) -> Result<()> {
        let config = self.execution_config(hidden_prefill_config(self.batch, bucket));
        let compile_opts = self.dyn_compile_options(&config);
        let already = self
            .prefill_hidden_dynamic_cache
            .as_ref()
            .is_some_and(|c| c.contains(&config));
        if already {
            return Ok(());
        }
        self.ensure_dense_projections_resident()?;
        let release = release_host_dense_enabled(self.device, &self.weights);
        let (hir, params, packed) = build_qwen35_prefill_hidden_cache_hir_ext(
            &self.cfg,
            std::sync::Arc::clone(&self.weights),
            1,
            bucket,
            self.runtime_mrope,
            self.mtp_logits_path,
            self.fast_mtp,
            self.fast_greedy_lm_head,
        )
        .context("hidden prefill HIR at bucket seq")?;
        // Free host before Metal compile; decode reloads from mmap after the
        // prefill arena is dropped. The LM head is kept (see
        // `clear_dense_f32_projections`): `trunk_to_logits` runs it on the host
        // as soon as this graph returns.
        if release {
            self.clear_host_dense_projections();
        }
        let hir_cell = std::cell::RefCell::new(Some(hir));
        let capt = std::cell::RefCell::new(Some((params, packed)));
        let gguf_loader = &mut self.gguf_loader;
        let packed_bytes_cache = &mut self.packed_bytes_cache;
        let cache = self
            .prefill_hidden_dynamic_cache
            .as_mut()
            .ok_or_else(|| anyhow!("qwen35: hidden prefill cache missing (mmproj not loaded?)"))?;
        get_or_specialize_hir_with_options(
            cache,
            &config,
            || {
                hir_cell
                    .borrow_mut()
                    .take()
                    .expect("hidden prefill HIR already taken")
            },
            &compile_opts,
            |c| {
                let (params, packed) = capt
                    .borrow_mut()
                    .take()
                    .expect("hidden prefill params already taken");
                for (name, data) in params {
                    c.set_param(&name, &data);
                }
                upload_packed_opt(c, gguf_loader.as_mut(), &packed, packed_bytes_cache).map(|_| ())
            },
        )?;
        Ok(())
    }

    /// VLM prefill-cache path: host-spliced hidden states + runtime MRoPE sections.
    fn prefill_seed_from_hidden(
        &mut self,
        prefill: MultimodalPrefill,
    ) -> Result<(Vec<f32>, Qwen35DecodeCache, Option<Vec<f32>>)> {
        let seq = prefill.seq.len();
        if seq == 0 {
            bail!("qwen35: multimodal prefill seq is empty");
        }
        if seq > self.max_seq {
            bail!(
                "qwen35: multimodal seq {seq} exceeds compiled max_seq={}",
                self.max_seq
            );
        }
        let n_embd = self.cfg.hidden_size;
        if prefill.hidden.len() != seq * n_embd {
            bail!(
                "qwen35: prefill hidden len {} != seq*n_embd {}*{}",
                prefill.hidden.len(),
                seq,
                n_embd
            );
        }

        // Static hidden-prefill bucket: compile ONE hidden-prefill graph at
        // `prefill_seq` and pad every image's feeds up to it, so the expensive
        // (~5.6s) MPSGraph compile happens once and is reused across images —
        // mirrors the static TEXT prefill. Correctness matches the text path:
        // attention is causal and the recurrent (GDN) state is gathered at
        // `last_token_idx`, so the zero-padded tail (positions `seq..bucket`) can't
        // contaminate the real prompt, and its KV is sliced off at `seq` by
        // `seed_cache_from_outputs`. Gate on packed weights + unified memory (a
        // dense-F32 kept graph would pin the F32 projections — the very thing the
        // per-turn drop exists to avoid); fall back to a concrete-seq graph when the
        // prompt exceeds the bucket.
        let use_static_hidden = self.weights.has_packed_projections()
            && matches!(self.device, Device::Metal | Device::Mlx)
            && seq <= self.prefill_seq;
        let bucket = if use_static_hidden {
            self.prefill_seq
        } else {
            seq
        };
        // The hidden cache key is seq-symbolic (one slot), so a kept static graph
        // would be wrongly returned for an oversized concrete-seq turn. Drop it
        // first in that (rare) case so this turn rebuilds at its own size.
        if !use_static_hidden {
            self.drop_hidden_prefill_cache();
        }

        let last_idx = vec![prefill.last_token_idx as f32];
        let zero_in = zero_recurrent_inputs(&self.cfg, self.batch);
        let input_ids = if self.mtp_logits_path || self.enable_mtp {
            Some(pack_input_ids(std::slice::from_ref(&prefill.seq), bucket)?)
        } else {
            None
        };
        // Own the hidden buffer so it can be zero-padded up to the bucket extent.
        let mut hidden = prefill.hidden;
        if bucket != seq {
            hidden.resize(bucket * n_embd, 0.0);
        }
        let mut feeds: Vec<(&str, &[f32])> = vec![("prefill_hidden", hidden.as_slice())];
        feeds.push(("last_token_idx", last_idx.as_slice()));
        for (name, data) in &zero_in {
            feeds.push((name, data.as_slice()));
        }
        if let Some(ref ids) = input_ids {
            feeds.push(("input_ids", ids.as_slice()));
        }
        // The GDN scan needs to know which trailing positions are padding —
        // the hidden is padded from `seq` up to `bucket` above. The text
        // prefill path feeds these; this multimodal one did not, so MLX (which
        // does not default unbound inputs) refused the graph outright with
        // `missing input 'gdn_pad_l0'`, and every other backend silently
        // scanned the zero-padded tail as if it were prompt.
        let pad_owned = crate::cache::prompt_pad_mask_feeds(&self.cfg, self.batch, bucket, &[seq]);
        for (name, data) in &pad_owned {
            feeds.push((name.as_str(), data.as_slice()));
        }
        let rope_owned = self.mrope_prefill_rope_feeds(bucket);
        for (name, data) in &rope_owned {
            feeds.push((name.as_str(), data.as_slice()));
        }

        // Ensure the hidden-prefill graph for this bucket is compiled + resident.
        // For static VLM runners this was warmed at model load (see `finish_build`),
        // so on the hot path it's a no-op; otherwise it compiles here on first use.
        self.specialize_hidden_prefill(bucket)?;
        let config = self.execution_config(hidden_prefill_config(self.batch, bucket));
        let compile_opts = self.dyn_compile_options(&config);
        let cache = self
            .prefill_hidden_dynamic_cache
            .as_mut()
            .ok_or_else(|| anyhow!("qwen35: hidden prefill cache missing (mmproj not loaded?)"))?;
        let compiled = get_or_specialize_hir_with_options(
            cache,
            &config,
            || panic!("qwen35: hidden prefill cache miss after specialize"),
            &compile_opts,
            |_| Ok(()),
        )?;
        // Compute only the real `seq` rows out of the `bucket` compile extent where
        // the backend supports it (MLX active-extent); Metal stays on the full
        // bucket. Measured: forcing active-extent on Metal is CORRECT for qwen3.5
        // (no Gemma-Q4 arena NaN) but ~10% SLOWER — it flips off the MPSGraph-hybrid
        // path onto the per-op MSL path, so the full-bucket MPSGraph run wins even
        // though it computes more rows. See `packed_prefill_active_extent_enabled`.
        let outs = run_packed_prefill(compiled, self.device, seq, bucket, &feeds);
        let prompt_lens = vec![seq];
        let (trunk, mut cache, mtp_logits) = seed_cache_from_outputs(
            &self.cfg,
            self.batch,
            seq,
            &prompt_lens,
            outs,
            self.mtp_logits_path,
            self.fast_greedy_lm_head,
        )?;
        zero_prompt_padding_kv(&self.cfg, &mut cache, seq);
        self.decode_cache = Some(cache.clone());
        // Same policy as token-id prefill: free the specialized hidden-prefill
        // arena before decode so dense F32 Metal/MLX builds fit in RAM.
        // Note: host projections may already be cleared — do not gate on
        // `has_dense_f32_projections()` here.
        //
        // Use the HIDDEN-ONLY drop (never touches the static text prefill_cache).
        // When the hidden prefill is STATIC+bucketed (`use_static_hidden`), keep it
        // resident across turns exactly like the static text cache — that reuse is
        // the whole point (skips the ~5.6s MPSGraph recompile per image). Otherwise
        // (concrete-seq fallback, or non-packed / discrete GPU) fall back to the
        // per-turn drop so a stale wrong-seq graph can't be reused.
        let keep_prefill = match rlx_ir::env::var("RLX_QWEN35_KEEP_PREFILL").as_deref() {
            Some("1") | Some("true") | Some("on") => true,
            Some("0") | Some("false") | Some("off") => false,
            _ => {
                use_static_hidden
                    || (self.max_seq <= 128
                        && matches!(self.device, Device::Metal | Device::Mlx | Device::Cuda))
            }
        };
        // A concrete-seq graph (`!use_static_hidden`) is dropped on entry by
        // the next turn whatever the device, so holding it through decode buys
        // nothing — on CPU it was a whole copy of the weights (~4 GB of the
        // MiniCPM-V-1B runner) resident beside the decode graph.
        if !keep_prefill
            && (!use_static_hidden
                || matches!(
                    self.device,
                    Device::Cuda
                        | Device::Rocm
                        | Device::Gpu
                        | Device::Vulkan
                        | Device::Metal
                        | Device::Mlx
                ))
        {
            self.drop_hidden_prefill_cache();
        }
        Ok((trunk, cache, mtp_logits))
    }

    /// Single cached decode step returning trunk logits for `token`.
    pub fn decode_get_logits(&mut self, token: u32) -> Result<Vec<f32>> {
        self.decode_forward_logits(token, false)
    }

    /// Single cached decode step returning MTP head logits for `token`.
    pub fn decode_get_mtp_logits(&mut self, token: u32) -> Result<Vec<f32>> {
        if !self.mtp_logits_path {
            bail!("qwen35: decode_get_mtp_logits requires mtp_logits_path(true)");
        }
        self.decode_forward_logits(token, true)
    }

    /// Prefill and return optional MTP logits (requires `enable_mtp`).
    pub fn prefill_get_mtp_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
        self.predict_logits(prompt_ids)?
            .mtp_logits
            .ok_or_else(|| anyhow!("qwen35: MTP logits unavailable (enable_mtp?)"))
    }

    /// Prefill from host-assembled hidden states. Returns last-token hidden + decode cache.
    pub fn prefill_hidden_state(
        &mut self,
        hidden: &[f32],
        seq_len: usize,
    ) -> Result<(Vec<f32>, Qwen35DecodeCache)> {
        let n_embd = self.cfg.hidden_size;
        if hidden.len() != seq_len * n_embd {
            bail!(
                "qwen35: prefill hidden len {} != seq*n_embd {}*{}",
                hidden.len(),
                seq_len,
                n_embd
            );
        }
        let prefill = MultimodalPrefill {
            hidden: hidden.to_vec(),
            mrope_sections: (0..seq_len).map(crate::rope::text_section_pos).collect(),
            last_token_idx: seq_len.saturating_sub(1),
            seq: vec![0u32; seq_len],
        };
        let (trunk, cache, _) = self.prefill_seed_from_hidden(prefill)?;
        Ok((trunk, cache))
    }

    /// One decode step from a custom embedding vector (Gepard audio-frame path).
    pub fn decode_hidden_state(
        &mut self,
        cache: &mut Qwen35DecodeCache,
        embed: &[f32],
    ) -> Result<Vec<f32>> {
        if embed.len() != self.cfg.hidden_size {
            bail!(
                "qwen35: decode embed len {} != hidden {}",
                embed.len(),
                self.cfg.hidden_size
            );
        }
        if !self.host_embed {
            bail!("qwen35: decode_hidden_state requires force_host_embed(true) on the builder");
        }
        let tokens = vec![0u32];
        // Bucketed custom-mask decode needs `prompt_len + generated == past_seq`
        // so every cached row stays visible (not just the original prompt).
        let row_gen = dense_generated_per_row(cache);
        let (trunk, _) = self.decode_step_trunk_raw(cache, &tokens, &row_gen, Some(embed))?;
        Ok(trunk)
    }

    fn decode_step(
        &mut self,
        cache: &mut Qwen35DecodeCache,
        tokens: &[u32],
        generated_per_row: &[usize],
        opts: SampleOpts,
    ) -> Result<Vec<u32>> {
        if self.fast_greedy_lm_head {
            let vocab = self.lm_vocab_size();
            let (trunk, _mtp) =
                self.decode_step_trunk_raw(cache, tokens, generated_per_row, None)?;
            if opts.greedy {
                return self.argmax_batch_from_hidden(&trunk);
            }
            if sample_lm_cap(&opts, vocab) < vocab {
                return self.sample_batch_from_hidden(&trunk, opts, generated_per_row);
            }
        }
        let logits = self.decode_forward_logits_batch(cache, tokens, generated_per_row, false)?;
        if crate::trace::tap_enabled() && self.batch == 1 && !logits.is_empty() {
            let row = &logits[..logits.len().min(self.lm_vocab_size())];
            let fp = crate::trace::fingerprint(row, 16);
            crate::trace::emit_tap("decode", None, None, "logits", &fp);
        }
        Ok(sample_logits_batch(
            &logits,
            self.lm_vocab_size(),
            self.batch,
            opts,
            generated_per_row,
        ))
    }

    fn decode_forward_logits(&mut self, token: u32, want_mtp: bool) -> Result<Vec<f32>> {
        let mut cache = self
            .decode_cache
            .take()
            .ok_or_else(|| anyhow!("qwen35: decode requires seeded cache"))?;
        let row_gen = dense_generated_per_row(&cache);
        let logits = self.decode_forward_logits_batch(&mut cache, &[token], &row_gen, want_mtp)?;
        self.decode_cache = Some(cache);
        Ok(logits)
    }

    fn decode_forward_logits_batch(
        &mut self,
        cache: &mut Qwen35DecodeCache,
        tokens: &[u32],
        generated_per_row: &[usize],
        want_mtp: bool,
    ) -> Result<Vec<f32>> {
        let past_seq = cache.past_seq;
        let (cos, sin) = self.mrope_decode_rope_at_past(cache.abs_pos);

        let use_bucket = self
            .decode_compile_cache
            .as_ref()
            .and_then(|c| c.bucket_for(past_seq as u64))
            .is_some();

        if use_bucket {
            let (logits, mtp_logits) =
                self.decode_step_bucketed(cache, tokens, generated_per_row, &cos, &sin)?;
            if want_mtp {
                mtp_logits.ok_or_else(|| anyhow!("mtp decode logits missing from bucketed graph"))
            } else {
                Ok(logits)
            }
        } else {
            let feeds_owned = decode_step_feeds(
                &self.cfg,
                cache,
                tokens,
                &cos,
                &sin,
                None,
                generated_per_row,
                self.host_embed.then(|| self.weights.token_embd()),
                None,
            )?;
            let feeds: Vec<(&str, &[f32])> = feeds_owned
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_slice()))
                .collect();
            if !self.decode_graphs.contains_key(&past_seq) {
                let (hir, params, packed) = build_qwen35_decode_hir_ext(
                    &self.cfg,
                    self.weights.clone(),
                    self.batch,
                    past_seq,
                    false,
                    self.mtp_logits_path,
                    self.fast_mtp,
                    self.fast_greedy_lm_head,
                    self.host_embed,
                )?;
                let mut compiled = self.compile_hir_for_config(
                    decode_config(self.batch, past_seq),
                    &format!("decode_{past_seq}"),
                    hir,
                )?;
                for (name, data) in &params {
                    compiled.set_param(name, data);
                }
                upload_packed_opt(
                    &mut compiled,
                    self.gguf_loader.as_mut(),
                    &packed,
                    &mut self.packed_bytes_cache,
                )?;
                self.decode_graphs.insert(past_seq, compiled);
            }
            let step = self.moe_refresh_step;
            let has_moe = self.moe_offload.is_some();
            let num_experts = self.cfg.num_experts;
            let moe_masks = self
                .moe_offload
                .as_ref()
                .map(|m| m.per_layer_resident_masks());
            self.bind_moe_host_weights();
            let outs = {
                let compiled = self.decode_graphs.get_mut(&past_seq).unwrap();
                if has_moe {
                    compiled.enable_moe_topk_capture(num_experts);
                    if let Some(layers) = &moe_masks {
                        push_moe_residency(compiled, layers);
                    }
                }
                compiled.run(&feeds)
            };
            if has_moe {
                let layers = {
                    let compiled = self.decode_graphs.get_mut(&past_seq).unwrap();
                    compiled.take_moe_topk_capture()
                };
                if let (Some(mo), Some(layers)) = (self.moe_offload.as_mut(), layers) {
                    let store = self.moe_store.as_ref();
                    let compiled = self.decode_graphs.get_mut(&past_seq).unwrap();
                    if refresh_moe_from_capture(mo, store, compiled, &layers, step, false)
                        && let Some(store) = self.moe_store.as_ref()
                    {
                        store.apply_to_compiled(compiled);
                    }
                }
            }
            self.moe_refresh_step = step.saturating_add(1);
            let (trunk, mtp_logits) = advance_cache_from_decode_outputs(
                &self.cfg,
                cache,
                outs,
                None,
                self.mtp_logits_path,
                want_mtp,
                self.fast_greedy_lm_head,
            )?;
            let logits = self.trunk_to_logits(trunk, self.fast_greedy_lm_head)?;
            if want_mtp {
                mtp_logits.ok_or_else(|| anyhow!("mtp decode logits missing from decode graph"))
            } else {
                Ok(logits)
            }
        }
    }

    /// Continued multi-token **verify** forward: run all `tokens` (N of them)
    /// through ONE forward continuing from `cache` — the `m=N` projections read
    /// each weight once (the speculative-decode amortization), the GDN state
    /// scans the N tokens, and full-attn attends N causal queries against the
    /// past KV. Returns per-position trunk logits `[N][vocab]`. Does NOT mutate
    /// `cache` (the caller decides how many to accept). batch==1.
    /// Sink+window evict a caller-owned cache (bounds `past_seq` so the
    /// continued-forward graph keys stabilize → compiled once, no per-step
    /// recompile). Lossy on middle context.
    pub fn evict_kv_window(&self, cache: &mut Qwen35DecodeCache, sinks: usize, window: usize) {
        crate::cache::evict_kv_sink_window(&self.cfg, cache, sinks, window, 0);
    }

    /// Bucket upper for a multi-token verify prefix: a SINGLE bucket at `max_seq`.
    /// Pow-2 sub-buckets multiplied the graph count (bucket × n_new) and each graph
    /// holds its own resident packed weights; one `max_seq` bucket compiles at most
    /// one graph per draft length `n_new` instead — bounded by #draft-lengths, not
    /// context. KV is padded up to `max_seq` and the bias mask blocks the pad slots.
    fn verify_bucket_upper(&self, past_seq: usize) -> usize {
        self.max_seq.max(past_seq)
    }

    /// Assemble the input feed for a continued m=N forward (input_ids, N rope rows,
    /// host embeds, GDN state + full-attn KV) for a BUCKETED verify graph compiled
    /// at `bucket_upper`: full-attn K/V is zero-padded from `past_seq` up to
    /// `bucket_upper` rows and an additive per-query bias `mask`
    /// `[1, n_head, n, upper+n]` blocks the pad slots + enforces causality among
    /// the `n` new tokens (`MaskKind::Bias`). batch==1 only.
    fn build_continued_feed_bucketed(
        &self,
        cache: &Qwen35DecodeCache,
        tokens: &[u32],
        bucket_upper: usize,
    ) -> Result<Vec<(String, Vec<f32>)>> {
        let n = tokens.len();
        let abs0 = cache.abs_pos;
        let head_dim = self.cfg.key_length;
        let kv_cols = self.cfg.num_key_value_heads * head_dim;
        let n_head = self.cfg.num_attention_heads;
        let past_seq = cache.past_seq;
        let mut cos = Vec::new();
        let mut sin = Vec::new();
        for i in 0..n {
            let (c, s) = self.mrope_decode_rope_at_past(abs0 + i);
            cos.extend_from_slice(&c);
            sin.extend_from_slice(&s);
        }
        let ids: Vec<f32> = tokens.iter().map(|&t| t as f32).collect();
        let mut owned: Vec<(String, Vec<f32>)> = vec![
            ("input_ids".into(), ids),
            ("rope_cos".into(), cos),
            ("rope_sin".into(), sin),
            (
                "mask".into(),
                build_verify_bias_mask(1, n_head, past_seq, n, bucket_upper),
            ),
        ];
        // Verify graphs are built with `force_host_embed` → always feed embeddings.
        {
            let tbl = self.weights.token_embd();
            let n_embd = self.cfg.hidden_size;
            let mut e = vec![0f32; n * n_embd];
            for (i, &t) in tokens.iter().enumerate() {
                let src = (t as usize) * n_embd;
                if src + n_embd <= tbl.len() {
                    e[i * n_embd..(i + 1) * n_embd].copy_from_slice(&tbl[src..src + n_embd]);
                }
            }
            owned.push(("inputs_embeds".into(), e));
        }
        // Pad K/V to exactly `bucket_upper` rows (concat layout — in-place KV is
        // forced off under the bias mask, so no +1 row).
        let pad_to_upper = |src: &[f32]| -> Vec<f32> {
            let mut out = vec![0f32; bucket_upper * kv_cols];
            let copy = past_seq * kv_cols;
            out[..copy].copy_from_slice(&src[..copy]);
            out
        };
        let kinds = trunk_layer_kinds(&self.cfg);
        for (il, layer) in cache.layers.iter().enumerate() {
            if kinds[il] {
                let (k, v) = full_attn_kv_f32(layer)?;
                owned.push((format!("past_k_l{il}"), pad_to_upper(&k)));
                owned.push((format!("past_v_l{il}"), pad_to_upper(&v)));
            } else if let Qwen35LayerState::Linear {
                conv_state,
                ssm_state,
            } = layer
            {
                owned.push((format!("conv_state_l{il}"), conv_state.clone()));
                owned.push((format!("ssm_state_l{il}"), ssm_state.clone()));
            }
        }
        Ok(owned)
    }

    /// Build/cache the BUCKETED verify graph at `(bucket_upper, n_new)`
    /// (verify_all + additive bias mask, in-place KV off). The weight layout is
    /// shape-independent, so every bucket after the first RETAINS the first
    /// bucket's GPU weight buffer via [`CompiledGraph::share_params_from`] instead
    /// of uploading its own ~GBs of packed weights — ONE weight copy backs all
    /// verify buckets (bounds RSS to O(1) in context length, not O(#buckets)).
    fn ensure_verify_bucket(&mut self, bucket_upper: usize, n_new: usize) -> Result<()> {
        let key = (bucket_upper, n_new);
        if self.verify_bucket_graphs.contains_key(&key) {
            return Ok(());
        }
        if self.verify_shared_params.is_empty() {
            let (_, params, packed) = build_qwen35_verify_hir(
                &self.cfg,
                self.weights.clone(),
                1,
                bucket_upper,
                n_new,
                true,
                false,
                false,
                true,
            )?;
            self.verify_shared_params = params;
            self.verify_shared_packed = packed;
        }
        let (hir, _p, _pk) = build_qwen35_verify_hir(
            &self.cfg,
            self.weights.clone(),
            1,
            bucket_upper,
            n_new,
            true,
            false,
            false,
            true,
        )?;
        let mut compiled = self.compile_hir_for_config(
            decode_config(1, bucket_upper),
            &format!("verify_bkt_{bucket_upper}_{n_new}"),
            hir,
        )?;
        // Retain an existing bucket's weight buffer (same weights, different shape)
        // → no second packed-weight copy. Falls back to a full upload on any layout
        // mismatch (still correct).
        let shared = self
            .verify_bucket_graphs
            .values()
            .next()
            .map(|donor| compiled.share_params_from(donor))
            .unwrap_or(false);
        if !shared {
            for (name, data) in &self.verify_shared_params {
                compiled.set_param(name, data);
            }
            upload_packed_opt(
                &mut compiled,
                self.gguf_loader.as_mut(),
                &self.verify_shared_packed,
                &mut self.packed_bytes_cache,
            )?;
        }
        self.verify_bucket_graphs.insert(key, compiled);
        Ok(())
    }

    /// Build/cache the verify graph for `(past_seq, n, mtp)` (verify_all=true).
    fn ensure_verify_graph(&mut self, past_seq: usize, n: usize, mtp: bool) -> Result<()> {
        let key = (past_seq, n, mtp);
        if self.verify_graphs.contains_key(&key) {
            return Ok(());
        }
        let (hir, params, packed) = build_qwen35_verify_hir(
            &self.cfg,
            self.weights.clone(),
            1,
            past_seq,
            n,
            true,
            mtp,
            false,
            false,
        )?;
        let mut compiled = self.compile_hir_for_config(
            decode_config(1, past_seq),
            &format!("verify_{past_seq}_{n}_{mtp}"),
            hir,
        )?;
        for (name, data) in &params {
            compiled.set_param(name, data);
        }
        upload_packed_opt(
            &mut compiled,
            self.gguf_loader.as_mut(),
            &packed,
            &mut self.packed_bytes_cache,
        )?;
        self.verify_graphs.insert(key, compiled);
        Ok(())
    }

    /// Like [`Self::verify_forward`] but COMMITS the `n` tokens into `cache` in
    /// the SAME forward (verify + commit merged — accept-N then costs one forward
    /// instead of two). Returns per-position logits `[n][vocab]`. On accept < n
    /// the caller must roll back (restore a pre-call checkpoint), since the GDN
    /// state + KV advanced by the full `n`.
    pub fn verify_and_commit(
        &mut self,
        cache: &mut Qwen35DecodeCache,
        tokens: &[u32],
    ) -> Result<(Vec<Vec<f32>>, Option<u32>)> {
        if self.batch != 1 {
            bail!("qwen35::verify_and_commit: batch==1 only");
        }
        let n = tokens.len();
        if n == 0 {
            return Ok((vec![], None));
        }
        // BUCKETED verify graph: pad the prefix up to `upper` (a coarse pow-2
        // bucket), block the pad slots with an additive per-query bias mask, and
        // slice the KV output back to `past_seq + n`. ONE graph per (bucket, n) with
        // weights shared (packed zero-copy) — no per-past_seq weight copy.
        let upper = self.verify_bucket_upper(cache.past_seq);
        self.ensure_verify_bucket(upper, n)?;
        let owned = self.build_continued_feed_bucketed(cache, tokens, upper)?;
        let feeds: Vec<(&str, &[f32])> = owned
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_slice()))
            .collect();
        let outs = {
            let compiled = self.verify_bucket_graphs.get_mut(&(upper, n)).unwrap();
            compiled.run(&feeds)
        };
        // Commit the n tokens (KV + GDN state); recover per-position trunk logits.
        // `Some(upper)` slices the bucketed KV output back to the dense prefix.
        let (trunk, _mtp) = advance_cache_from_decode_outputs_n(
            &self.cfg,
            cache,
            n,
            outs,
            Some(upper),
            false,
            false,
            false,
        )?;
        let vocab = self.lm_vocab_size();
        if trunk.len() < n * vocab {
            bail!(
                "verify_and_commit: trunk len {} < n*vocab {}*{}",
                trunk.len(),
                n,
                vocab
            );
        }
        let logits: Vec<Vec<f32>> = (0..n)
            .map(|i| trunk[i * vocab..(i + 1) * vocab].to_vec())
            .collect();
        Ok((logits, None))
    }

    pub fn verify_forward(
        &mut self,
        cache: &Qwen35DecodeCache,
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        if self.batch != 1 {
            bail!("qwen35::verify_forward: batch==1 only");
        }
        let n = tokens.len();
        if n == 0 {
            return Ok(vec![]);
        }
        let past_seq = cache.past_seq;
        let abs0 = cache.abs_pos;
        let head_dim = self.cfg.key_length;
        let kv_cols = self.cfg.num_key_value_heads * head_dim;

        // RoPE: one row per new absolute position abs0..abs0+n-1.
        let mut cos = Vec::new();
        let mut sin = Vec::new();
        for i in 0..n {
            let (c, s) = self.mrope_decode_rope_at_past(abs0 + i);
            cos.extend_from_slice(&c);
            sin.extend_from_slice(&s);
        }

        let ids: Vec<f32> = tokens.iter().map(|&t| t as f32).collect();
        let mut owned: Vec<(String, Vec<f32>)> = vec![
            ("input_ids".into(), ids),
            ("rope_cos".into(), cos),
            ("rope_sin".into(), sin),
        ];
        if self.host_embed {
            let tbl = self.weights.token_embd();
            let n_embd = self.cfg.hidden_size;
            let mut e = vec![0f32; n * n_embd];
            for (i, &t) in tokens.iter().enumerate() {
                let src = (t as usize) * n_embd;
                if src + n_embd <= tbl.len() {
                    e[i * n_embd..(i + 1) * n_embd].copy_from_slice(&tbl[src..src + n_embd]);
                }
            }
            owned.push(("inputs_embeds".into(), e));
        }

        // Feed the recurrent state + full-attn KV (padded to past_seq+n rows so
        // the in-place KvAppend of the n new rows fits).
        let _ = kv_cols;
        let kinds = trunk_layer_kinds(&self.cfg);
        for (il, layer) in cache.layers.iter().enumerate() {
            if kinds[il] {
                // seq>1 uses the concat KV path: feed exactly `past_seq` rows.
                let (k, v) = full_attn_kv_f32(layer)?;
                owned.push((format!("past_k_l{il}"), k));
                owned.push((format!("past_v_l{il}"), v));
            } else if let Qwen35LayerState::Linear {
                conv_state,
                ssm_state,
            } = layer
            {
                owned.push((format!("conv_state_l{il}"), conv_state.clone()));
                owned.push((format!("ssm_state_l{il}"), ssm_state.clone()));
            }
        }

        self.ensure_verify_graph(past_seq, n, false)?;
        let feeds: Vec<(&str, &[f32])> = owned
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_slice()))
            .collect();
        let outs = {
            let compiled = self.verify_graphs.get_mut(&(past_seq, n, false)).unwrap();
            compiled.run(&feeds)
        };
        let vocab = self.lm_vocab_size();
        let logits_flat = outs
            .first()
            .ok_or_else(|| anyhow!("verify_forward: no logits output"))?;
        if logits_flat.len() < n * vocab {
            bail!(
                "verify_forward: logits len {} < n*vocab {}*{}",
                logits_flat.len(),
                n,
                vocab
            );
        }
        Ok((0..n)
            .map(|i| logits_flat[i * vocab..(i + 1) * vocab].to_vec())
            .collect())
    }

    /// Commit a chunk of `tokens` (C of them) into `cache` via ONE continued m=C
    /// forward (all C projections read each weight once). Advances the cache by C
    /// (KV + GDN state) and returns the last position's logits. batch==1;
    /// requires the host KV mirror (non-resident) + in-place KV (Metal default).
    /// Feed a prompt SUFFIX (`tokens`) into an existing prefix `cache` via one
    /// continued m=N forward — the prefix's KV is reused (not re-prefilled), so
    /// this is the prefix-caching primitive: TTFT for a shared-prefix prompt
    /// becomes O(suffix) matmul instead of O(prefix+suffix). Returns the
    /// next-token logits. batch==1; non-resident host KV mirror.
    pub fn prefill_chunk(
        &mut self,
        cache: &mut Qwen35DecodeCache,
        tokens: &[u32],
    ) -> Result<Vec<f32>> {
        let n = tokens.len();
        if n == 0 {
            return Ok(vec![]);
        }
        // n==1 (the common speculative-reject rollback): route through the EXACT
        // decode kernel greedy uses (custom-mask bucketed decode), so the committed
        // token is bit-identical to sequential decode — preserves spec-decode
        // exactness. The bias-mask verify graph is a different kernel and can flip
        // near-tie argmaxes, so only use it for the genuine multi-token (n>1) case.
        if n == 1 {
            let generated = dense_generated_per_row(cache);
            return self.decode_forward_logits_batch(cache, tokens, &generated, false);
        }
        let upper = self.verify_bucket_upper(cache.past_seq);
        self.prefill_chunk_at(cache, tokens, upper)
    }

    /// [`Self::prefill_chunk`] for `n >= 2` tokens through the verify graph
    /// compiled at `upper` rows of padded KV (at least `past_seq + n`).
    fn prefill_chunk_at(
        &mut self,
        cache: &mut Qwen35DecodeCache,
        tokens: &[u32],
        upper: usize,
    ) -> Result<Vec<f32>> {
        let n = tokens.len();
        // Same BUCKETED graph as `verify_and_commit` (verify_all=true, bias mask):
        // pad KV up to a coarse bucket, block pad slots, commit the C tokens, and
        // return the LAST position's next-token logits.
        let bench = rlx_ir::env::flag("RLX_QWEN35_BENCH");
        let t_compile = Instant::now();
        let compiled_now = !self.verify_bucket_graphs.contains_key(&(upper, n));
        self.ensure_verify_bucket(upper, n)?;
        if bench && compiled_now {
            eprintln!(
                "[qwen35] chunk graph ({upper} rows, {n} tokens) compiled in {:.2?}",
                t_compile.elapsed()
            );
        }
        let t_run = Instant::now();
        let owned = self.build_continued_feed_bucketed(cache, tokens, upper)?;
        let feeds: Vec<(&str, &[f32])> = owned
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_slice()))
            .collect();
        let outs = {
            let compiled = self.verify_bucket_graphs.get_mut(&(upper, n)).unwrap();
            compiled.run(&feeds)
        };
        let (trunk, _mtp) = advance_cache_from_decode_outputs_n(
            &self.cfg,
            cache,
            n,
            outs,
            Some(upper),
            false,
            false,
            false,
        )?;
        // verify_all=true → trunk is `[n*vocab]`; the chunk's next-token prediction
        // is the LAST position's logits.
        let vocab = self.lm_vocab_size();
        if trunk.len() < n * vocab {
            bail!(
                "prefill_chunk: trunk len {} < n*vocab {}",
                trunk.len(),
                n * vocab
            );
        }
        if bench {
            eprintln!(
                "[qwen35] chunk of {n} at {upper} rows ran in {:.2?}",
                t_run.elapsed()
            );
        }
        Ok(trunk[(n - 1) * vocab..n * vocab].to_vec())
    }

    /// Chunked prefill: process `prompt` in chunks of `chunk_size`, evicting the
    /// KV to `sinks`+`window` between chunks so each chunk's attention stays
    /// bounded → TTFT ~LINEAR in prompt length instead of O(seq²). Returns
    /// `(last_logits, cache)`. Lossy on middle context (GDN state is exact; only
    /// the full-attn KV is windowed). batch==1; forces non-resident.
    pub fn prefill_chunked(
        &mut self,
        prompt: &[u32],
        chunk_size: usize,
        sinks: usize,
        window: usize,
    ) -> Result<(Vec<f32>, Qwen35DecodeCache)> {
        if self.batch != 1 {
            bail!("qwen35::prefill_chunked: batch==1 only");
        }
        if prompt.is_empty() {
            bail!("qwen35::prefill_chunked: empty prompt");
        }
        let c = chunk_size.max(1);
        let first = c.min(prompt.len());
        // Chunk 0 through the normal prefill (from zero state).
        let (trunk0, mut cache, _) = self.prefill_seed_decode_cache(&[prompt[..first].to_vec()])?;
        let mut last = self.trunk_to_logits(trunk0, self.fast_greedy_lm_head)?;
        let mut pos = first;
        while pos < prompt.len() {
            // Bound the KV before the next chunk (attention stays ~window-sized).
            crate::cache::evict_kv_sink_window(&self.cfg, &mut cache, sinks, window, 0);
            if rlx_ir::env::var_os("RLX_QWEN35_CHUNK_DBG").is_some() {
                eprintln!(
                    "[chunk-dbg] past_seq={} (bounded?) pos={pos}",
                    cache.past_seq
                );
            }
            let end = (pos + c).min(prompt.len());
            last = self.prefill_chunk(&mut cache, &prompt[pos..end])?;
            pos = end;
        }
        crate::cache::evict_kv_sink_window(&self.cfg, &mut cache, sinks, window, 0);
        Ok((last, cache))
    }

    fn decode_step_bucketed(
        &mut self,
        cache: &mut Qwen35DecodeCache,
        tokens: &[u32],
        generated_per_row: &[usize],
        cos: &[f32],
        sin: &[f32],
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let (trunk, mtp) =
            self.decode_step_bucketed_raw(cache, tokens, generated_per_row, cos, sin, None)?;
        let logits = self.trunk_to_logits(trunk, self.fast_greedy_lm_head)?;
        Ok((logits, mtp))
    }

    fn decode_step_bucketed_raw(
        &mut self,
        cache: &mut Qwen35DecodeCache,
        tokens: &[u32],
        generated_per_row: &[usize],
        cos: &[f32],
        sin: &[f32],
        custom_embed: Option<&[f32]>,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        // GPU-resident KV: full-attn K/V stays on-device (bound handles +
        // feed_kv_row); only logits + O(1) GDN state leave the device. batch==1.
        if self.use_gpu_kv && cache.batch == 1 {
            return self.decode_step_bucketed_resident(
                cache,
                tokens,
                generated_per_row,
                cos,
                sin,
                custom_embed,
            );
        }
        let past_seq = cache.past_seq;
        let bucket_key = self.decode_bucket_key(past_seq as u64);
        let upper = self.ensure_decode_bucket_compiled(past_seq as u64)?;

        let (embed_tbl, lazy_rows) = self.embed_feed_for(tokens, custom_embed)?;
        let feeds_owned = decode_step_feeds(
            &self.cfg,
            cache,
            tokens,
            cos,
            sin,
            Some(upper),
            generated_per_row,
            embed_tbl,
            custom_embed.or(lazy_rows.as_deref()),
        )?;
        let feeds: Vec<(&str, &[f32])> = feeds_owned
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_slice()))
            .collect();

        let decode_opts = self.bucketed_decode_compile_options();
        let cache_mut = self.decode_compile_cache.as_mut().unwrap();
        let (_u, compiled) = cache_mut
            .ensure_hir_with_params(
                bucket_key,
                |_| panic!("decode bucket must be compiled"),
                &decode_opts,
            )
            .expect("decode bucket missing after ensure");
        // Custom-mask bucketed decode places the new K/V row at index `upper`,
        // not at `past_seq`. Scaling launch dims by `(past_seq+1)/(upper+1)`
        // truncates hidden-sized elementwise ops mid-vector on CUDA. The binary
        // mask already zeros padding slots — leave full compiled extent.
        let outs = compiled.run(&feeds);
        advance_cache_from_decode_outputs(
            &self.cfg,
            cache,
            outs,
            Some(upper),
            self.mtp_logits_path,
            self.mtp_logits_path,
            self.fast_greedy_lm_head,
        )
    }

    /// Feeds for one host-fed bucketed decode step (the bucket compiled if it
    /// was not). The browser driver's half of [`Self::decode_step_bucketed_raw`].
    fn decode_bucketed_prepare(
        &mut self,
        cache: &Qwen35DecodeCache,
        tokens: &[u32],
        generated_per_row: &[usize],
        custom_embed: Option<&[f32]>,
    ) -> Result<DecodeJob> {
        let past_seq = cache.past_seq;
        let (cos, sin) = self.mrope_decode_rope_at_past(cache.abs_pos);
        let bucket_key = self.decode_bucket_key(past_seq as u64);
        let upper = self.ensure_decode_bucket_compiled(past_seq as u64)?;
        // Step-at-a-time decode on wgpu keeps its state on the device
        // (`keep_state_resident`); the host copies are not fed then.
        let resident = self.batch == 1
            && matches!(self.device, Device::Gpu | Device::WebGpu)
            && rlx_core::device_supports_gpu_kv(self.device);
        let kv_resident = resident && rlx_ir::env::flag("RLX_QWEN35_INPLACE_KV");
        let (embed_tbl, lazy_rows) = self.embed_feed_for(tokens, custom_embed)?;
        let feeds = decode_step_feeds_resident(
            &self.cfg,
            cache,
            tokens,
            &cos,
            &sin,
            Some(upper),
            generated_per_row,
            embed_tbl,
            custom_embed.or(lazy_rows.as_deref()),
            resident,
            kv_resident,
        )?;
        let mut job = DecodeJob {
            bucket_key,
            upper,
            feeds,
            read: None,
            n_outputs: logit_output_count(self.mtp_logits_path) + recurrent_output_count(&self.cfg),
            kv_feed: None,
            kv_rows: 1,
            token_out: None,
        };
        if self.greedy_token_output() {
            // Sampling reads the logits; the token output is then left unread.
            if self.stage_sampler.is_none() {
                job.token_out = Some(job.n_outputs);
            }
            job.n_outputs += 1;
        }
        if resident {
            let pad = rlx_ir::env::flag("RLX_QWEN35_INPLACE_KV") as usize;
            self.keep_state_resident(&mut job, cache, kv_resident, pad, cache.past_seq as u64 + 1)?;
        }
        Ok(job)
    }

    /// Keep the decode state on the device across step-at-a-time decode steps
    /// (wgpu), so it is neither uploaded nor read back each token:
    ///
    /// - each Gated DeltaNet layer's `conv_state` / `ssm_state` input becomes a
    ///   GPU handle fed from its own output after every run (~19 MB each way
    ///   per token for Qwen3.5-0.8B);
    /// - with in-place KV (`RLX_QWEN35_INPLACE_KV`, on for wgpu), each
    ///   full-attention layer's `past_k` / `past_v` becomes a handle the graph
    ///   appends to: it writes the new row at the bucket's last row, and
    ///   `feed_kv_row` moves that row to the cache's next position after the
    ///   run (the cache grows with the context, so this matters more the longer
    ///   the conversation).
    ///
    /// Each length bucket is its own graph. The handles are seeded from the
    /// host cache when a bucket's graph is first used for this sequence, so the
    /// step BEFORE a bucket change reads everything back (the host copy is
    /// stale otherwise). `RLX_DISABLE_GPU_KV` turns this off.
    ///
    /// `kv_pad` is how many rows past the bucket the graph declares its KV
    /// inputs with (1 for an in-place append, 0 for a multi-row step), and
    /// `next_key` the bucket key of the step after this one.
    fn keep_state_resident(
        &mut self,
        job: &mut DecodeJob,
        cache: &Qwen35DecodeCache,
        kv_resident: bool,
        kv_pad: usize,
        next_key: u64,
    ) -> Result<()> {
        let base = logit_output_count(self.mtp_logits_path);
        let kinds = trunk_layer_kinds(&self.cfg);
        let kv_cols = self.cfg.num_key_value_heads * self.cfg.key_length;
        // Rungs are identified by their upper bound: the key is the position
        // itself on a ladder, so it changes every step.
        let rung = job.upper as u64;
        if self.gdn_resident != Some(rung) {
            let (past, upper, batch) = (cache.past_seq, job.upper, cache.batch);
            let compiled = self.decode_bucket_graph(job.bucket_key);
            for (il, &is_full) in kinds.iter().enumerate() {
                let (a, b, out) = if is_full {
                    if !kv_resident {
                        continue;
                    }
                    let (pk, pv) = full_attn_kv_f32(&cache.layers[il])?;
                    (
                        (
                            format!("past_k_l{il}"),
                            pad_kv_to_rows(&pk, batch, past, upper + kv_pad, kv_cols),
                        ),
                        (
                            format!("past_v_l{il}"),
                            pad_kv_to_rows(&pv, batch, past, upper + kv_pad, kv_cols),
                        ),
                        base + 2 * il,
                    )
                } else {
                    let Qwen35LayerState::Linear {
                        conv_state,
                        ssm_state,
                    } = &cache.layers[il]
                    else {
                        bail!("qwen35: layer {il} holds no Gated DeltaNet state");
                    };
                    (
                        (format!("conv_state_l{il}"), conv_state.clone()),
                        (format!("ssm_state_l{il}"), ssm_state.clone()),
                        base + 2 * il,
                    )
                };
                for ((name, data), out) in [(a, out), (b, out + 1)] {
                    if !compiled.bind_gpu_handle(&name, &data) {
                        bail!("qwen35: the decode graph has no input {name} to keep resident");
                    }
                    if is_full {
                        compiled.register_kv_row_feed(&name, out);
                    } else {
                        compiled.set_gpu_handle_feed(&name, out);
                    }
                }
            }
            self.gdn_resident = Some(rung);
        }
        if kv_resident {
            job.kv_feed = Some((job.upper, cache.past_seq, kv_cols));
        }
        // Read everything back on the last step in this rung: the next one's
        // graph is seeded from the host copy.
        if self.decode_bucket_upper(next_key) == Some(rung) {
            // The greedy token, when the graph has it, stands in for the logits.
            let token_out = job.token_out;
            job.read = Some(
                (0..job.n_outputs)
                    .filter(|&i| match token_out {
                        Some(t) if i == t => true,
                        _ if i >= base + kinds.len() * 2 => false,
                        Some(_) if i < base => false,
                        _ => i < base || (kinds[(i - base) / 2] && !kv_resident),
                    })
                    .collect(),
            );
        }
        Ok(())
    }

    /// Run a prepared decode step: read back what the job asks for, fold the
    /// new KV rows into resident handles, and return the outputs at their graph
    /// positions.
    fn run_decode_job(&mut self, job: &DecodeJob) -> Vec<Vec<f32>> {
        let feeds = job.feed_refs();
        let compiled = self.decode_bucket_graph(job.bucket_key);
        let outs = compiled.run_read_outputs(&feeds, job.read.as_deref());
        if let Some((src, dst, cols)) = job.kv_feed {
            for i in 0..job.kv_rows {
                compiled.feed_kv_row(src + i, dst + i, cols);
            }
        }
        job.expand(outs)
    }

    /// [`Self::run_decode_job`] for the browser, where a WebGPU readback
    /// cannot block.
    #[cfg(target_family = "wasm")]
    async fn run_decode_job_async(&mut self, job: &DecodeJob) -> Result<Vec<Vec<f32>>> {
        let feeds = job.feed_refs();
        let compiled = self.decode_bucket_graph(job.bucket_key);
        let outs = compiled
            .run_read_outputs_async(&feeds, job.read.as_deref())
            .await
            .map_err(|e| anyhow!("qwen35: {e}"))?;
        if let Some((src, dst, cols)) = job.kv_feed {
            for i in 0..job.kv_rows {
                compiled.feed_kv_row(src + i, dst + i, cols);
            }
        }
        Ok(job.expand(outs))
    }

    /// The compiled bucket a [`DecodeJob`] runs on.
    fn decode_bucket_graph(&mut self, bucket_key: u64) -> &mut rlx_runtime::CompiledGraph {
        let decode_opts = self.bucketed_decode_compile_options();
        let cache_mut = self.decode_compile_cache.as_mut().expect("bucketed decode");
        cache_mut
            .ensure_hir_with_params(
                bucket_key,
                |_| panic!("decode bucket must be compiled"),
                &decode_opts,
            )
            .expect("decode bucket missing after ensure")
            .1
    }

    /// The one configuration the step-at-a-time drivers implement: batch 1,
    /// static prefill, host-fed bucketed decode, no MoE offload.
    fn stepwise_supported(&self) -> Result<()> {
        if self.batch != 1
            || self.dynamic_prefill
            || self.dynamic_decode
            || self.decode_compile_cache.is_none()
            || self.use_gpu_kv
            || self.moe_offload.is_some()
        {
            bail!(
                "qwen35: step-at-a-time generation needs batch 1, static prefill, \
                 host-fed bucketed decode and no MoE offload"
            );
        }
        Ok(())
    }

    /// Sample the step-at-a-time drivers' tokens ([`Self::generate_stepwise`],
    /// `generate_async`, [`Self::stage_prefill`] / [`Self::stage_decode`] on
    /// the last pipeline stage) with `opts` — temperature, top-k / top-p,
    /// repetition / presence penalties over this sequence's own tokens — from
    /// a `seed`; `None` goes back to greedy. Greedy decoding is what the
    /// on-device token output computes; sampling reads the logits back
    /// instead (~1 MB per token for a 248k vocabulary). Small models need it:
    /// greedy Qwen3.5-0.8B often repeats itself and never ends its turn.
    /// With the host LM head (`fast_greedy_lm_head`: WebGL, which cannot hold
    /// the vocabulary table in a texture) the logits are computed on the host
    /// from the step's hidden output — the same vocab scan greedy already does.
    pub fn set_sampling(&mut self, opts: Option<(rlx_runtime::SampleOpts, u64)>) -> Result<()> {
        self.stage_sampler = match opts {
            None => None,
            Some((o, seed)) => {
                Some(StageSampler {
                    chain: o.into_chain(),
                    state: rlx_runtime::samplers::SamplerState::new(),
                    rng: rlx_ir::Philox4x32::new(seed),
                    history: Vec::new(),
                    greedy: o.is_greedy(),
                })
            }
        };
        Ok(())
    }

    /// The next token from a prefill trunk or a decode step's first output:
    /// sampled when [`Self::set_sampling`] is on, else the on-device greedy
    /// `token` when the graph produced one, else a host argmax.
    fn pick_token(&mut self, out0: Vec<f32>, token: Option<u32>) -> Result<u32> {
        let vocab = self.lm_vocab_size();
        // Host LM head: the output is the normed hidden state, not logits.
        let out0 = if self.stage_sampler.is_some() && self.fast_greedy_lm_head && !self.residual_out {
            let n_embd = self.cfg.hidden_size;
            let h = out0
                .get(..n_embd)
                .ok_or_else(|| anyhow!("qwen35: hidden output shorter than n_embd"))?;
            lm_head_logits_row(&self.weights, &self.cfg, h, self.lm_loader())?
        } else {
            out0
        };
        if let Some(s) = self.stage_sampler.as_mut() {
            let mut logits = out0;
            logits.truncate(vocab);
            let t = if s.greedy {
                s.chain
                    .sample_argmax(&mut logits, &s.history, &mut s.state, &mut s.rng)
            } else {
                s.chain
                    .sample(&mut logits, &s.history, &mut s.state, &mut s.rng)
            };
            s.history.push(t);
            return Ok(t);
        }
        match token {
            Some(t) => Ok(t),
            None => self.greedy_from(out0),
        }
    }

    /// A new sequence: the sampler's history starts empty.
    fn reset_sampler_history(&mut self) {
        if let Some(s) = self.stage_sampler.as_mut() {
            s.history.clear();
        }
    }

    /// Greedy token from a prefill trunk or a decode step's first output.
    fn greedy_from(&self, out0: Vec<f32>) -> Result<u32> {
        let ids = if self.fast_greedy_lm_head {
            self.argmax_batch_from_hidden(&out0)?
        } else {
            sample_logits_batch(&out0, self.lm_vocab_size(), 1, SampleOpts::greedy(), &[0])
        };
        ids.first()
            .copied()
            .ok_or_else(|| anyhow!("qwen35: no token"))
    }

    /// Greedy generation one graph run at a time — static prefill, then one
    /// host-fed bucketed decode run per token. The same loop as
    /// `generate_async` (wasm32) with blocking runs; it exists so that loop has
    /// a native twin to test against [`Self::generate`].
    pub fn generate_stepwise(
        &mut self,
        prompt: &[u32],
        n_new: usize,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        self.stepwise_supported()?;
        let job = self.prefill_prepare(&[prompt.to_vec()])?;
        let outs = {
            let feeds = job.feed_refs();
            let compiled = self.prefill_cache.as_mut().expect("static prefill cache");
            compiled.run(&feeds)
        };
        let (trunk, mut cache, _) = self.prefill_finish(&job, outs)?;
        let mut out = Vec::with_capacity(n_new);
        self.reset_sampler_history();
        let mut tok = self.pick_token(trunk, None)?;
        while out.len() < n_new {
            out.push(tok);
            if !on_token(tok) || out.len() >= n_new {
                break;
            }
            if cache.past_seq >= self.max_seq - 1 {
                bail!("qwen35: decode cache reached max_seq={}", self.max_seq);
            }
            let job = self.decode_bucketed_prepare(&cache, &[tok], &[out.len()], None)?;
            let mut outs = self.run_decode_job(&job);
            let token = job.take_token(&mut outs);
            let (first, _) = advance_cache_from_decode_outputs(
                &self.cfg,
                &mut cache,
                outs,
                Some(job.upper),
                self.mtp_logits_path,
                self.mtp_logits_path,
                self.fast_greedy_lm_head,
            )?;
            tok = self.pick_token(first, token)?;
        }
        Ok(out)
    }

    /// [`Self::generate_stepwise`] for the browser, where a WebGPU readback
    /// cannot block: every graph run is awaited.
    #[cfg(target_family = "wasm")]
    pub async fn generate_async(
        &mut self,
        prompt: &[u32],
        n_new: usize,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        self.stepwise_supported()?;
        let job = self.prefill_prepare(&[prompt.to_vec()])?;
        let outs = {
            let feeds = job.feed_refs();
            let compiled = self.prefill_cache.as_mut().expect("static prefill cache");
            compiled
                .run_async(&feeds)
                .await
                .map_err(|e| anyhow!("qwen35: {e}"))?
        };
        let (trunk, mut cache, _) = self.prefill_finish(&job, outs)?;
        let mut out = Vec::with_capacity(n_new);
        self.reset_sampler_history();
        let mut tok = self.pick_token(trunk, None)?;
        while out.len() < n_new {
            out.push(tok);
            if !on_token(tok) || out.len() >= n_new {
                break;
            }
            if cache.past_seq >= self.max_seq - 1 {
                bail!("qwen35: decode cache reached max_seq={}", self.max_seq);
            }
            let job = self.decode_bucketed_prepare(&cache, &[tok], &[out.len()], None)?;
            let mut outs = self.run_decode_job_async(&job).await?;
            let token = job.take_token(&mut outs);
            let (first, _) = advance_cache_from_decode_outputs(
                &self.cfg,
                &mut cache,
                outs,
                Some(job.upper),
                self.mtp_logits_path,
                self.mtp_logits_path,
                self.fast_greedy_lm_head,
            )?;
            tok = self.pick_token(first, token)?;
        }
        Ok(out)
    }

    /// A pipeline stage's prefill input as a prepared run: token ids for the
    /// first stage, the previous stage's hidden rows (zero-padded to the
    /// compiled width) for the rest.
    fn stage_prefill_prepare(&mut self, input: StageInput<'_>) -> Result<PrefillJob> {
        self.stepwise_supported()?;
        let n_embd = self.cfg.hidden_size;
        let (prompt, hidden) = match input {
            StageInput::Tokens(t) => (t.to_vec(), None),
            StageInput::Hidden(h) => {
                if h.is_empty() || !h.len().is_multiple_of(n_embd) {
                    bail!(
                        "qwen35: stage hidden input of {} floats, not [n, {n_embd}]",
                        h.len()
                    );
                }
                // Placeholder ids: they size the prompt and its padding mask;
                // the rows themselves come from `inputs_embeds`.
                (vec![0u32; h.len() / n_embd], Some(h))
            }
        };
        let mut job = self.prefill_prepare(&[prompt])?;
        if let Some(h) = hidden {
            let padded = job
                .feeds
                .iter()
                .find(|(k, _)| k == "input_ids")
                .map(|(_, v)| v.len())
                .ok_or_else(|| anyhow!("qwen35: prefill feeds have no input_ids"))?;
            let mut rows = h.to_vec();
            rows.resize(padded * n_embd, 0.0);
            job.feeds.retain(|(k, _)| k != "inputs_embeds");
            job.feeds.push(("inputs_embeds".into(), rows));
        }
        Ok(job)
    }

    /// Seed this stage's decode cache from its prefill run and produce what
    /// goes downstream.
    fn stage_prefill_finish(
        &mut self,
        job: &PrefillJob,
        outs: Vec<Vec<f32>>,
    ) -> Result<StageOutput> {
        let rows = job.prompt_lens[0] * self.cfg.hidden_size;
        let hidden = match (self.residual_out, outs.first()) {
            (true, Some(h)) if h.len() >= rows => Some(h[..rows].to_vec()),
            (true, _) => bail!("qwen35: stage prefill returned no hidden rows"),
            (false, _) => None,
        };
        let (trunk, _, _) = self.prefill_finish(job, outs)?;
        self.stage_generated = 0;
        match hidden {
            Some(h) => Ok(StageOutput::Hidden(h)),
            None => {
                self.reset_sampler_history();
                self.stage_last_trunk = Some(trunk.clone());
                Ok(StageOutput::Token(self.pick_token(trunk, None)?))
            }
        }
    }

    /// Logits of `ids` at the position after the last stage's latest
    /// [`Self::stage_prefill`]: prefill-path values, for scoring a few
    /// candidate tokens (the decode path's logits are not scaled like the
    /// full model's; see the `LmRunner` impl). Last stage only.
    pub fn stage_scores(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let trunk = self
            .stage_last_trunk
            .clone()
            .ok_or_else(|| anyhow!("qwen35: stage_scores before a last-stage prefill"))?;
        let logits = self.trunk_to_logits(trunk, self.fast_greedy_lm_head)?;
        ids.iter()
            .map(|&i| {
                logits
                    .get(i as usize)
                    .copied()
                    .ok_or_else(|| anyhow!("qwen35: token {i} is past the vocabulary"))
            })
            .collect()
    }

    /// One decode step's run for this stage; hands back the cache it advances.
    fn stage_decode_prepare(
        &mut self,
        input: StageInput<'_>,
    ) -> Result<(DecodeJob, Qwen35DecodeCache)> {
        let cache = self
            .decode_cache
            .take()
            .ok_or_else(|| anyhow!("qwen35: stage_decode before stage_prefill"))?;
        let n_embd = self.cfg.hidden_size;
        let (tok, embed) = match input {
            StageInput::Tokens(&[t]) => (t, None),
            StageInput::Hidden(h) if h.len() == n_embd => (0, Some(h)),
            _ => {
                self.decode_cache = Some(cache);
                bail!("qwen35: a stage decode step takes one token or one [{n_embd}] row");
            }
        };
        if cache.past_seq >= self.max_seq - 1 {
            self.decode_cache = Some(cache);
            bail!("qwen35: decode cache reached max_seq={}", self.max_seq);
        }
        self.stage_generated += 1;
        match self.decode_bucketed_prepare(&cache, &[tok], &[self.stage_generated], embed) {
            Ok(job) => Ok((job, cache)),
            Err(e) => {
                self.decode_cache = Some(cache);
                Err(e)
            }
        }
    }

    fn stage_decode_finish(
        &mut self,
        job: &DecodeJob,
        mut cache: Qwen35DecodeCache,
        mut outs: Vec<Vec<f32>>,
    ) -> Result<StageOutput> {
        let token = job.take_token(&mut outs);
        let (first, _) = advance_cache_from_decode_outputs(
            &self.cfg,
            &mut cache,
            outs,
            Some(job.upper),
            false,
            false,
            self.fast_greedy_lm_head || self.residual_out,
        )?;
        self.decode_cache = Some(cache);
        if self.residual_out {
            Ok(StageOutput::Hidden(first))
        } else {
            Ok(StageOutput::Token(self.pick_token(first, token)?))
        }
    }

    /// Prefill a prompt through this pipeline stage
    /// ([`Qwen35RunnerBuilder::pipeline_stage`]; a whole model is the one-stage
    /// case). Starts a new sequence. The first stage takes the prompt's token
    /// ids; each later one the previous stage's [`StageOutput::Hidden`]. The
    /// last stage answers with the first generated token.
    pub fn stage_prefill(&mut self, input: StageInput<'_>) -> Result<StageOutput> {
        let job = self.stage_prefill_prepare(input)?;
        let outs = {
            let feeds = job.feed_refs();
            let compiled = self.prefill_cache.as_mut().expect("static prefill cache");
            compiled.run(&feeds)
        };
        self.stage_prefill_finish(&job, outs)
    }

    /// One decode step through this stage: the newest token (first stage) or
    /// the previous stage's one hidden row; the last stage answers with the
    /// next token.
    pub fn stage_decode(&mut self, input: StageInput<'_>) -> Result<StageOutput> {
        let (job, cache) = self.stage_decode_prepare(input)?;
        let outs = self.run_decode_job(&job);
        self.stage_decode_finish(&job, cache, outs)
    }

    /// Rows per decode run ([`Qwen35RunnerBuilder::decode_rows`]).
    pub fn decode_rows(&self) -> usize {
        self.decode_rows
    }

    /// One multi-row step through this stage ([`Qwen35RunnerBuilder::decode_rows`]):
    /// up to `decode_rows` new positions at once — prompt tokens, or a token
    /// and the drafts after it — as token ids (first stage) or the previous
    /// stage's hidden rows. All of them enter the context. The last stage
    /// answers with the next token after every row ([`StageOutput::Tokens`]),
    /// the others with their hidden rows. With `undo`, the state before the
    /// step is kept for [`Self::stage_rows_undo`].
    ///
    /// `guesses`: the token ids rows 1.. stand for, when they are guesses to
    /// check rather than prompt tokens (`None` = none). Greedy, a guess holds
    /// when it is the most likely token; with [`Self::set_sampling`] it is
    /// kept with the probability the sampler gives it, and a rejected one is
    /// replaced by a draw from the rest — the same distribution as sampling
    /// one token at a time. The tokens stop after the first rejected guess.
    pub fn stage_rows(
        &mut self,
        input: StageInput<'_>,
        undo: bool,
        guesses: Option<&[u32]>,
    ) -> Result<StageOutput> {
        let (job, cache, rows) = self.stage_rows_prepare(input, undo)?;
        let outs = self.run_decode_job(&job);
        self.stage_rows_finish(&job, cache, rows, outs, Some(guesses.unwrap_or(&[])))
    }

    /// [`Self::stage_rows`] for the browser, where a WebGPU readback cannot block.
    #[cfg(target_family = "wasm")]
    pub async fn stage_rows_async(
        &mut self,
        input: StageInput<'_>,
        undo: bool,
        guesses: Option<&[u32]>,
    ) -> Result<StageOutput> {
        let (job, cache, rows) = self.stage_rows_prepare(input, undo)?;
        match self.run_decode_job_async(&job).await {
            Ok(outs) => {
                self.stage_rows_finish(&job, cache, rows, outs, Some(guesses.unwrap_or(&[])))
            }
            Err(e) => {
                self.decode_cache = Some(cache);
                Err(e)
            }
        }
    }

    /// Cut the last [`Self::stage_rows`] (run with `undo`) back to its first
    /// `keep` rows: the state goes back to before it, and those rows run again.
    /// `keep` equal to the step's rows leaves it as it was.
    pub fn stage_rows_undo(&mut self, keep: usize) -> Result<()> {
        let Some(input) = self.rows_undo_begin(keep)? else {
            return Ok(());
        };
        let (job, cache, rows) = self.stage_rows_prepare(input.as_input(), false)?;
        let outs = self.run_decode_job(&job);
        self.stage_rows_finish(&job, cache, rows, outs, None)
            .map(|_| ())
    }

    /// [`Self::stage_rows_undo`] for the browser.
    #[cfg(target_family = "wasm")]
    pub async fn stage_rows_undo_async(&mut self, keep: usize) -> Result<()> {
        let Some(input) = self.rows_undo_begin(keep)? else {
            return Ok(());
        };
        let (job, cache, rows) = self.stage_rows_prepare(input.as_input(), false)?;
        let outs = self.run_decode_job_async(&job).await;
        match outs {
            Ok(outs) => self
                .stage_rows_finish(&job, cache, rows, outs, None)
                .map(|_| ()),
            Err(e) => {
                self.decode_cache = Some(cache);
                Err(e)
            }
        }
    }

    /// Restore the state from before the last undoable step; the first `keep`
    /// rows of its input, to run again (`None` when all of them stand).
    fn rows_undo_begin(&mut self, keep: usize) -> Result<Option<OwnedStageInput>> {
        let undo = self
            .rows_undo
            .take()
            .ok_or_else(|| anyhow!("qwen35: stage_rows_undo without an undoable step"))?;
        let rows = undo
            .hidden
            .as_ref()
            .map_or(undo.tokens.len(), |h| h.len() / self.cfg.hidden_size.max(1));
        if keep == 0 || keep > rows {
            bail!("qwen35: stage_rows_undo keeps {keep} of {rows} rows");
        }
        if keep == rows {
            return Ok(None);
        }
        if !undo.saved_on_device {
            // Seed the device from the host copy again on the re-run.
            self.gdn_resident = None;
        } else {
            let restored = self
                .decode_compile_cache
                .as_mut()
                .and_then(|c| c.compiled_for_key_mut(undo.bucket_key))
                .is_some_and(|g| g.restore_inputs());
            if !restored {
                bail!("qwen35: the decode graph lost the state saved before the step");
            }
        }
        self.decode_cache = Some(undo.cache);
        let n_embd = self.cfg.hidden_size;
        Ok(Some(match undo.hidden {
            Some(h) => OwnedStageInput::Hidden(h[..keep * n_embd].to_vec()),
            None => OwnedStageInput::Tokens(undo.tokens[..keep].to_vec()),
        }))
    }

    /// A multi-row step's run, the cache it advances, and its real row count.
    fn stage_rows_prepare(
        &mut self,
        input: StageInput<'_>,
        undo: bool,
    ) -> Result<(DecodeJob, Qwen35DecodeCache, usize)> {
        let r = self.decode_rows;
        if r < 2 {
            bail!("qwen35: stage_rows needs a runner built with decode_rows(2..=8)");
        }
        let n_embd = self.cfg.hidden_size;
        let (tokens, hidden): (Vec<u32>, Option<&[f32]>) = match input {
            StageInput::Tokens(t) => (t.to_vec(), None),
            StageInput::Hidden(h) if h.len().is_multiple_of(n_embd) => {
                (vec![0; h.len() / n_embd], Some(h))
            }
            StageInput::Hidden(h) => {
                bail!(
                    "qwen35: stage hidden input of {} floats, not [n, {n_embd}]",
                    h.len()
                )
            }
        };
        let rows = tokens.len();
        if rows == 0 || rows > r {
            bail!("qwen35: a multi-row step takes 1..={r} rows, not {rows}");
        }
        let cache = self
            .decode_cache
            .take()
            .ok_or_else(|| anyhow!("qwen35: stage_rows before stage_prefill"))?;
        match self.rows_job(&cache, &tokens, hidden, rows, undo) {
            Ok((job, saved_on_device)) => {
                self.rows_undo = undo.then(|| RowsUndo {
                    cache: cache.clone(),
                    bucket_key: job.bucket_key,
                    saved_on_device,
                    tokens: tokens.clone(),
                    hidden: hidden.map(<[f32]>::to_vec),
                });
                Ok((job, cache, rows))
            }
            Err(e) => {
                self.decode_cache = Some(cache);
                Err(e)
            }
        }
    }

    /// Feeds and read-back plan for a multi-row step of `rows` real rows, and
    /// whether the device copied the state aside for an undo.
    fn rows_job(
        &mut self,
        cache: &Qwen35DecodeCache,
        tokens: &[u32],
        hidden: Option<&[f32]>,
        rows: usize,
        undo: bool,
    ) -> Result<(DecodeJob, bool)> {
        let r = self.decode_rows;
        let past = cache.past_seq;
        if past + r > self.max_seq {
            bail!("qwen35: decode cache reached max_seq={}", self.max_seq);
        }
        // The bucket must hold the context plus every row of the step.
        let key = (past + r) as u64;
        let bucket_key = self.decode_bucket_key(key);
        let upper = self.ensure_decode_bucket_compiled(key)?;
        let n_embd = self.cfg.hidden_size;

        let mut ids: Vec<u32> = tokens.to_vec();
        ids.resize(r, 0);
        let (mut cos, mut sin) = (Vec::new(), Vec::new());
        for i in 0..r {
            let (c, s) = self.mrope_decode_rope_at_past(cache.abs_pos + i);
            cos.extend_from_slice(&c);
            sin.extend_from_slice(&s);
        }
        let mut feeds: Vec<(String, Vec<f32>)> = vec![
            ("input_ids".into(), ids.iter().map(|&t| t as f32).collect()),
            ("rope_cos".into(), cos),
            ("rope_sin".into(), sin),
            (
                "mask".into(),
                build_verify_bias_mask(1, self.cfg.num_attention_heads, past, r, upper),
            ),
        ];
        // Rows past the real ones leave the recurrent state alone.
        feeds.extend(crate::cache::prompt_pad_mask_feeds(
            &self.cfg,
            1,
            r,
            &[rows],
        ));
        if let Some(h) = hidden {
            let mut e = h.to_vec();
            e.resize(r * n_embd, 0.0);
            feeds.push(("inputs_embeds".into(), e));
        } else if self.host_embed {
            let id_f: Vec<f32> = ids.iter().map(|&t| t as f32).collect();
            feeds.push(("inputs_embeds".into(), self.gather_host_embeds(&id_f)?));
        }

        let resident = matches!(self.device, Device::Gpu | Device::WebGpu)
            && rlx_core::device_supports_gpu_kv(self.device);
        let kv_cols = self.cfg.num_key_value_heads * self.cfg.key_length;
        if !resident {
            for (il, layer) in cache.layers.iter().enumerate() {
                match layer {
                    Qwen35LayerState::Linear {
                        conv_state,
                        ssm_state,
                    } => {
                        feeds.push((format!("conv_state_l{il}"), conv_state.clone()));
                        feeds.push((format!("ssm_state_l{il}"), ssm_state.clone()));
                    }
                    _ => {
                        let (k, v) = full_attn_kv_f32(layer)?;
                        feeds.push((
                            format!("past_k_l{il}"),
                            pad_kv_to_rows(&k, 1, past, upper, kv_cols),
                        ));
                        feeds.push((
                            format!("past_v_l{il}"),
                            pad_kv_to_rows(&v, 1, past, upper, kv_cols),
                        ));
                    }
                }
            }
        }
        let mut job = DecodeJob {
            bucket_key,
            upper,
            feeds,
            read: None,
            n_outputs: logit_output_count(false) + recurrent_output_count(&self.cfg),
            kv_feed: None,
            kv_rows: rows,
            token_out: None,
        };
        if self.greedy_token_output() {
            if self.stage_sampler.is_none() {
                job.token_out = Some(job.n_outputs);
            }
            job.n_outputs += 1;
        }
        let mut saved_on_device = false;
        if resident {
            // A bucket's first step seeds its state from the host copy at the
            // run; until then the device holds something else, so an undo
            // re-seeds from that copy rather than restoring the device's.
            let seeding = self.gdn_resident != Some(upper as u64);
            // Read everything back when the step after this one may need the
            // next bucket. Judged from the most rows either step can take, not
            // this one's count: a step and its undo re-run (fewer rows, same
            // position) then decide alike, and the host copy an undo restores
            // is never left stale for the bucket change.
            let _ = rows;
            self.keep_state_resident(&mut job, cache, true, 0, (past + 2 * r) as u64)?;
            if undo && !seeding {
                let names: Vec<String> = trunk_layer_kinds(&self.cfg)
                    .iter()
                    .enumerate()
                    .filter(|(_, is_full)| !**is_full)
                    .flat_map(|(il, _)| [format!("conv_state_l{il}"), format!("ssm_state_l{il}")])
                    .collect();
                let refs: Vec<&str> = names.iter().map(String::as_str).collect();
                let graph = self.decode_bucket_graph(bucket_key);
                if !graph.save_inputs(&refs) {
                    bail!("qwen35: this backend cannot keep the decode state for an undo");
                }
                saved_on_device = true;
            }
        }
        Ok((job, saved_on_device))
    }

    /// Fold a multi-row step's run into the cache and produce what goes on.
    /// `score`: the guesses to judge (see [`Self::stage_rows`]); `None` for an
    /// undo's re-run, whose tokens were already chosen — it must not draw again.
    fn stage_rows_finish(
        &mut self,
        job: &DecodeJob,
        mut cache: Qwen35DecodeCache,
        rows: usize,
        mut outs: Vec<Vec<f32>>,
        score: Option<&[u32]>,
    ) -> Result<StageOutput> {
        let n_embd = self.cfg.hidden_size;
        let tokens = match job.token_out {
            Some(t) if outs.len() > t => outs
                .pop()
                .map(|v| v.iter().take(rows).map(|&x| x as u32).collect::<Vec<u32>>()),
            _ => None,
        };
        let first = std::mem::take(&mut outs[0]);
        // The cache update only needs the state outputs; a one-row stand-in
        // keeps its shape check happy.
        outs[0] = vec![0.0; n_embd];
        advance_cache_from_decode_outputs_n(
            &self.cfg,
            &mut cache,
            rows,
            outs,
            Some(job.upper),
            false,
            false,
            true,
        )?;
        self.decode_cache = Some(cache);
        if self.residual_out {
            if first.len() < rows * n_embd {
                bail!(
                    "qwen35: multi-row step returned {} floats of hidden rows",
                    first.len()
                );
            }
            return Ok(StageOutput::Hidden(first[..rows * n_embd].to_vec()));
        }
        let Some(guesses) = score else {
            return Ok(StageOutput::Tokens(Vec::new()));
        };
        if let Some(t) = tokens {
            return Ok(StageOutput::Tokens(t));
        }
        // Sampling, or no on-device token: every row's next token from its
        // logits (or, under `fast_greedy_lm_head`, its normed hidden row).
        let stride = first.len() / self.decode_rows.max(1);
        let vocab = self.lm_vocab_size().min(stride);
        let mut out = Vec::with_capacity(rows);
        for i in 0..rows {
            let row = first[i * stride..(i + 1) * stride].to_vec();
            if i + 1 == rows {
                out.push(self.pick_token(row, None)?);
            } else if let (Some(&guess), Some(s)) = (guesses.get(i), self.stage_sampler.as_mut()) {
                let mut row = row;
                row.truncate(vocab);
                let t = s.judge(&mut row, guess);
                out.push(t);
                if t != guess {
                    break;
                }
            } else {
                out.push(self.greedy_from(row)?);
            }
        }
        Ok(StageOutput::Tokens(out))
    }

    /// [`Self::stage_prefill`] for the browser, where a WebGPU readback cannot
    /// block.
    #[cfg(target_family = "wasm")]
    pub async fn stage_prefill_async(&mut self, input: StageInput<'_>) -> Result<StageOutput> {
        let job = self.stage_prefill_prepare(input)?;
        let outs = {
            let feeds = job.feed_refs();
            let compiled = self.prefill_cache.as_mut().expect("static prefill cache");
            compiled
                .run_async(&feeds)
                .await
                .map_err(|e| anyhow!("qwen35: {e}"))?
        };
        self.stage_prefill_finish(&job, outs)
    }

    /// [`Self::stage_decode`] for the browser.
    #[cfg(target_family = "wasm")]
    pub async fn stage_decode_async(&mut self, input: StageInput<'_>) -> Result<StageOutput> {
        let (job, cache) = self.stage_decode_prepare(input)?;
        match self.run_decode_job_async(&job).await {
            Ok(outs) => self.stage_decode_finish(&job, cache, outs),
            Err(e) => {
                self.decode_cache = Some(cache);
                Err(e)
            }
        }
    }

    /// GPU-resident KV bucketed decode step (Metal, batch==1). Full-attn K/V
    /// never leaves the device: the padded cache is bound once per bucket as
    /// GPU handles, `feed_kv_row` folds the new token's row (graph output row
    /// `upper`) into each handle at row `past_seq` on-device, and only logits +
    /// O(1) GDN state are read back. Eliminates the per-token host re-upload
    /// (`pad_kv_to_bucket`) and O(ctx) readback (`slice_kv_from_bucket`).
    /// Requires the concat KV form (in-place KV is forced off — see finish_build).
    fn decode_step_bucketed_resident(
        &mut self,
        cache: &mut Qwen35DecodeCache,
        tokens: &[u32],
        generated_per_row: &[usize],
        cos: &[f32],
        sin: &[f32],
        custom_embed: Option<&[f32]>,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let past_seq = cache.past_seq;
        let bucket_key = self.decode_bucket_key(past_seq as u64);
        let upper = self.ensure_decode_bucket_compiled(past_seq as u64)?;
        let head_dim = self.cfg.key_length;
        let kv_cols = self.cfg.num_key_value_heads * head_dim;
        let kinds = trunk_layer_kinds(&self.cfg);
        // Output layout: [0]=logits, [1]=mtp (iff mtp_logits_path), then
        // layer_side (2 slots/layer, layer order). base = first side-output index.
        let base = 1 + self.mtp_logits_path as usize;
        let mtp_path = self.mtp_logits_path;
        let need_rebind = self.gpu_kv_upper != upper as u64;

        // On a bucket change with a prior binding, pull the accumulated K/V out of
        // the OLD resident handles (rows [0..past_seq)) into the host mirror so we
        // can re-seed the new bucket's [upper+1] buffer.
        if need_rebind && self.gpu_kv_upper != 0 {
            let old_upper = self.gpu_kv_upper;
            let n = past_seq * kv_cols;
            let mut synced: Vec<(usize, Vec<f32>, Vec<f32>)> = Vec::new();
            {
                let cache_mut = self.decode_compile_cache.as_mut().unwrap();
                if let Some(old) = cache_mut.compiled_for_upper(old_upper) {
                    for (il, &is_full) in kinds.iter().enumerate() {
                        if !is_full {
                            continue;
                        }
                        let k = old
                            .read_gpu_handle(&format!("past_k_l{il}"))
                            .unwrap_or_default();
                        let v = old
                            .read_gpu_handle(&format!("past_v_l{il}"))
                            .unwrap_or_default();
                        synced.push((
                            il,
                            k[..n.min(k.len())].to_vec(),
                            v[..n.min(v.len())].to_vec(),
                        ));
                    }
                }
            }
            for (il, k, v) in synced {
                cache.layers[il] = maybe_pack_full_attn_kv(k, v, kv_cols)?;
            }
        }

        // Feeds minus the resident handles (past_k_l*/past_v_l* live on-device).
        let (embed_tbl, lazy_rows) = self.embed_feed_for(tokens, custom_embed)?;
        let feeds_owned = decode_step_feeds(
            &self.cfg,
            cache,
            tokens,
            cos,
            sin,
            Some(upper),
            generated_per_row,
            embed_tbl,
            custom_embed.or(lazy_rows.as_deref()),
        )?;
        let feeds_owned: Vec<(String, Vec<f32>)> = feeds_owned
            .into_iter()
            .filter(|(k, _)| !(k.starts_with("past_k_l") || k.starts_with("past_v_l")))
            .collect();

        // Seed buffers padded to [upper+1] (pad_kv_to_bucket adds the inplace +1
        // row). Computed up front so the cache borrow ends before `compiled`.
        let handle_bufs: Vec<(usize, Vec<f32>, Vec<f32>)> = if need_rebind {
            let mut v = Vec::new();
            for (il, &is_full) in kinds.iter().enumerate() {
                if !is_full {
                    continue;
                }
                let (pk, pv) = full_attn_kv_f32(&cache.layers[il])?;
                v.push((
                    il,
                    pad_kv_to_bucket(&pk, cache.batch, past_seq, upper, kv_cols),
                    pad_kv_to_bucket(&pv, cache.batch, past_seq, upper, kv_cols),
                ));
            }
            v
        } else {
            Vec::new()
        };

        // logits(0) + mtp(1?) + GDN conv/ssm outputs. Full-attn K/V are resident
        // (NOT read back — only their new row via read_output_row below).
        let mut read_indices: Vec<usize> = vec![0];
        if mtp_path {
            read_indices.push(1);
        }
        for (il, &is_full) in kinds.iter().enumerate() {
            if !is_full {
                read_indices.push(base + 2 * il);
                read_indices.push(base + 2 * il + 1);
            }
        }

        let feeds: Vec<(&str, &[f32])> = feeds_owned
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_slice()))
            .collect();
        let decode_opts = self.bucketed_decode_compile_options();

        let outputs = {
            let cache_mut = self.decode_compile_cache.as_mut().unwrap();
            let (_u, compiled) = cache_mut
                .ensure_hir_with_params(
                    bucket_key,
                    |_| panic!("decode bucket must be compiled"),
                    &decode_opts,
                )
                .expect("decode bucket missing after ensure");

            let first_full = kinds.iter().position(|&f| f);
            let handles_live = first_full
                .map(|il| compiled.has_gpu_handle(&format!("past_k_l{il}")))
                .unwrap_or(false);
            if need_rebind || !handles_live {
                // bind_gpu_handle writes the seed once + marks the handle resident
                // (later runs skip the host→arena copy). register_kv_row_feed maps
                // each handle to its k_out/v_out output; with in-place KvAppend that
                // output ALIASES the handle, so the post-run `feed_kv_row` does an
                // intra-buffer relocate of the new token (written at the fixed
                // `upper` row) → the growing `past_seq` row, accumulating in-place.
                for (il, kp, vp) in &handle_bufs {
                    compiled.bind_gpu_handle(&format!("past_k_l{il}"), kp);
                    compiled.register_kv_row_feed(&format!("past_k_l{il}"), base + 2 * il);
                    compiled.bind_gpu_handle(&format!("past_v_l{il}"), vp);
                    compiled.register_kv_row_feed(&format!("past_v_l{il}"), base + 2 * il + 1);
                }
            }
            // Resident handles skipped on upload; only logits + GDN state D2H'd.
            let outs = compiled.run_read_outputs(&feeds, Some(&read_indices));
            // Relocate the new token row `upper` → `past_seq` in each resident
            // handle (host memcpy on unified memory, O(1)) so it accumulates.
            compiled.feed_kv_row(upper, past_seq, kv_cols);
            outs
        };
        if need_rebind {
            self.gpu_kv_upper = upper as u64;
        }

        advance_cache_resident_inplace(&self.cfg, cache, outputs, mtp_path, mtp_path)
    }

    fn mrope_prefill_rope_feeds(&self, seq: usize) -> Vec<(String, Vec<f32>)> {
        if !self.runtime_mrope {
            return Vec::new();
        }
        // rot_half (= n_rot/2) row stride to match the RoPE kernel (partial rope).
        let head_half = self.cfg.rope_dim_count / 2;
        let sections = self.mrope_section_positions.as_deref();
        let (cos, sin) = mrope_prefill_feeds(&self.cfg, seq, sections, head_half);
        vec![("rope_cos".into(), cos), ("rope_sin".into(), sin)]
    }

    /// Decode-step MRoPE at the next absolute position after the multimodal
    /// (or text) prefix. Vision tokens compress positions (`max(nx,ny)` for
    /// `nx*ny` tokens); using raw `past_seq` desyncs queries from cached K.
    fn mrope_decode_rope_at_past(&self, past_seq: usize) -> (Vec<f32>, Vec<f32>) {
        // rot_half (= n_rot/2) per token, matching the RoPE kernel's row stride —
        // NOT key_length/2. A head_half feed rotates only seq position 0 correctly
        // (partial rope); position ≥ 1 reads identity padding (breaks m>1 verify).
        let head_half = self.cfg.rope_dim_count / 2;
        let next_sec = if let Some(sections) = self.mrope_section_positions.as_deref() {
            if past_seq == 0 {
                text_section_pos(0)
            } else if let Some(last) = sections.get(past_seq.saturating_sub(1)) {
                // Continue from the last prefill/decode section's temporal pos.
                let t = last[0] + 1;
                [t, t, t, 0]
            } else {
                // Past the assembled prefix: step from the last known section.
                let last = sections.last().copied().unwrap_or(text_section_pos(0));
                let extra = past_seq.saturating_sub(sections.len()) + 1;
                let t = last[0] + extra;
                [t, t, t, 0]
            }
        } else {
            text_section_pos(past_seq)
        };
        mrope_row_for_sections(&self.cfg, next_sec, head_half)
    }
}

impl rlx_cli::LmRunner for Qwen35Runner {
    fn family(&self) -> &'static str {
        "qwen35"
    }
    fn vocab_size(&self) -> usize {
        self.lm_vocab_size()
    }
    fn predict_logits(&mut self, prompt_ids: &[u32]) -> anyhow::Result<Vec<f32>> {
        let out = Qwen35Runner::predict_logits(self, prompt_ids)?;
        Ok(out.logits)
    }

    // The host-driven pair is deliberately NOT forwarded, though
    // `prefill_get_last_logits` and `decode_get_logits` exist and would
    // make this family fast through a server.
    //
    // This decode path's logits are scaled about 10-11x smaller than
    // prefill's, and the factor is data-dependent. Fitting the two against
    // each other as `reprefill ~ k*decode + c`, on real weights with the
    // model's own token ids:
    //
    //   step 0 (prefill vs prefill)   k = 1.0000   residual 0.00002
    //   step 1 (decode vs re-prefill) k = 10.9819  residual 3.28
    //   step 2                        k = 11.3600  residual 3.47
    //   step 3                        k = 10.0883  residual 3.74
    //
    // A varying k is what a final-norm discrepancy looks like: the divisor
    // depends on the hidden state, so it moves per step. k = 1 exactly for
    // prefill-against-prefill says the comparison is sound.
    //
    // Greedy decoding survives this, because scaling by a positive factor
    // keeps the argmax: all four tokens match re-prefill AND match
    // llama.cpp on the same gguf and the same ids. So the family's own
    // `generate` has always produced the right tokens at temperature 0.
    // Anything that reads logit *values* does not survive it — a softmax
    // over logits 11x too small is far flatter, so temperature, top-p and
    // reported log-probs are all distorted, and at temperature 1 sampling
    // approaches uniform.
    //
    // Leaving the pair unimplemented makes a server fall back to
    // re-prefilling the whole context, which is quadratic but correctly
    // scaled. Forward these once the scale matches; the check is
    // `examples/decode_path_parity.rs`, which reports the fit directly.
    //
    // Two warnings for whoever re-measures this, both learned the hard way
    // here. Use the model's OWN tokenizer: feeding another Qwen's ids makes
    // every margin a near-tie, and the residual noise then flips tokens and
    // looks like a far worse bug than this one. And do not judge by
    // |delta| at all — a large difference that preserves order changes
    // nothing, and only the fit and the ordering tell them apart.

    fn generate(
        &mut self,
        prompt_ids: &[u32],
        n_new: usize,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> anyhow::Result<Vec<u32>> {
        // Qwen35Runner::generate takes a bool-returning callback
        // (false = stop). The trait callback now has the same shape,
        // so just forward.
        Qwen35Runner::generate(self, prompt_ids, n_new, on_token)
    }

    fn supports_multimodal(&self) -> bool {
        // True when an mmproj path or inline mmproj weights were
        // attached at builder time. The encoder is lazy-loaded inside
        // `generate_multimodal_with_opts`.
        self.has_mmproj()
    }

    fn generate_multimodal(
        &mut self,
        prompt: &str,
        rgb: &[u8],
        img_w: usize,
        img_h: usize,
        tokenizer: Option<&std::path::Path>,
        n_new: usize,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> anyhow::Result<Vec<u32>> {
        Qwen35Runner::generate_multimodal(
            self, prompt, rgb, img_w, img_h, tokenizer, n_new, on_token,
        )
    }

    fn set_multimodal_phase_callback(
        &mut self,
        cb: Option<std::sync::Arc<dyn Fn(&str) + Send + Sync>>,
    ) {
        self.multimodal_phase_cb = cb;
    }
}

/// Row `b`'s sampler for its next token: its own Philox stream
/// (`seed + b·2³²`), advanced by `steps[b]`, the tokens it has generated so
/// far. Row 0 is `sample_token_at(seed, step)`, as a single-sequence decode.
/// (Every row and step used to draw the stream's first number, so each token
/// was taken at the same quantile of its distribution.)
fn row_sampler(opts: SampleOpts, b: usize, steps: &[usize]) -> (SampleOpts, u64) {
    let row = SampleOpts {
        seed: opts.seed.wrapping_add((b as u64) << 32),
        ..opts
    };
    (row, steps.get(b).copied().unwrap_or(0) as u64)
}

fn sample_logits_batch(
    logits: &[f32],
    vocab: usize,
    batch: usize,
    opts: SampleOpts,
    steps: &[usize],
) -> Vec<u32> {
    let mut out = Vec::with_capacity(batch);
    for b in 0..batch {
        let row = &logits[b * vocab..(b + 1) * vocab];
        let (row_opts, step) = row_sampler(opts, b, steps);
        out.push(sample_token_at(row, row_opts, step) as u32);
    }
    out
}

/// Tokens past each row's prompt for dense (non-varlen-pad) KV caches.
///
/// Bucketed decode masks with `prompt_lens[b] + generated[b]`; for Gepard-style
/// sequential prefill/`decode_hidden_state` the host cache is dense up to
/// `past_seq`, so generated must be `past_seq - prompt_lens[b]` (not a frozen 0).
fn dense_generated_per_row(cache: &Qwen35DecodeCache) -> Vec<usize> {
    (0..cache.batch)
        .map(|b| {
            let pl = cache.prompt_lens.get(b).copied().unwrap_or(cache.past_seq);
            cache.past_seq.saturating_sub(pl)
        })
        .collect()
}

/// [`GgufLoader`] behind the builder's `Debug` derive.
struct InMemoryGguf(GgufLoader);

impl std::fmt::Debug for InMemoryGguf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "InMemoryGguf({} tensors)", self.0.file().tensors.len())
    }
}

/// What a pipeline stage takes in ([`Qwen35Runner::stage_prefill`],
/// [`Qwen35Runner::stage_decode`]).
#[derive(Clone, Copy, Debug)]
pub enum StageInput<'a> {
    /// Token ids — the first stage. A decode step takes exactly one.
    Tokens(&'a [u32]),
    /// The previous stage's [`StageOutput::Hidden`]: `[n, hidden]` row-major
    /// (`n` = prompt length for prefill, 1 for a decode step).
    Hidden(&'a [f32]),
}

/// What a pipeline stage hands on.
#[derive(Clone, Debug, PartialEq)]
pub enum StageOutput {
    /// The last stage's greedy next token.
    Token(u32),
    /// The last stage's next token after each row of a multi-row step
    /// ([`Qwen35Runner::stage_rows`]), one per real row.
    Tokens(Vec<u32>),
    /// Every other stage's residual stream, `[n, hidden]` row-major — the
    /// next stage's [`StageInput::Hidden`].
    Hidden(Vec<f32>),
}

/// An owned [`StageInput`], kept for a re-run.
enum OwnedStageInput {
    Tokens(Vec<u32>),
    Hidden(Vec<f32>),
}

impl OwnedStageInput {
    fn as_input(&self) -> StageInput<'_> {
        match self {
            Self::Tokens(t) => StageInput::Tokens(t),
            Self::Hidden(h) => StageInput::Hidden(h),
        }
    }
}

/// A prepared prefill run (see `Qwen35Runner::prefill_prepare`).
struct PrefillJob {
    seq: usize,
    prompt_lens: Vec<usize>,
    feeds: Vec<(String, Vec<f32>)>,
}

impl PrefillJob {
    fn feed_refs(&self) -> Vec<(&str, &[f32])> {
        self.feeds
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_slice()))
            .collect()
    }
}

/// A prepared host-fed bucketed decode step.
struct DecodeJob {
    bucket_key: u64,
    upper: usize,
    feeds: Vec<(String, Vec<f32>)>,
    /// Outputs to read back, when not all (the rest stayed on the device).
    read: Option<Vec<usize>>,
    /// Outputs the decode graph has.
    n_outputs: usize,
    /// After the run, move each resident KV handle's new row: `(from the row
    /// the graph wrote, to the cache's next row, row width)`.
    kv_feed: Option<(usize, usize, usize)>,
    /// Rows the KV feed moves (the step's real rows), from `kv_feed`'s first.
    kv_rows: usize,
    /// Index of the greedy-token output (`greedy_token_output`), the last.
    token_out: Option<usize>,
}

impl DecodeJob {
    /// Split the greedy-token output (the last) off a run's outputs, leaving
    /// the layout the cache update expects; the token, if it was read.
    fn take_token(&self, outs: &mut Vec<Vec<f32>>) -> Option<u32> {
        let t = self.token_out?;
        if outs.len() <= t {
            return None;
        }
        outs.pop()
            .and_then(|v| v.first().copied())
            .map(|id| id as u32)
    }

    /// The run's outputs at their graph positions, an empty `Vec` for each
    /// one that was not read back.
    fn expand(&self, outs: Vec<Vec<f32>>) -> Vec<Vec<f32>> {
        let Some(read) = &self.read else {
            return outs;
        };
        let mut full = vec![Vec::new(); self.n_outputs];
        for (&i, o) in read.iter().zip(outs) {
            full[i] = o;
        }
        full
    }

    fn feed_refs(&self) -> Vec<(&str, &[f32])> {
        self.feeds
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_slice()))
            .collect()
    }
}

#[cfg(test)]
mod judge_tests {
    use super::StageSampler;

    fn sampler(top_k: Option<u32>, seed: u64) -> StageSampler {
        let mut o = rlx_runtime::SampleOpts::nucleus(0.8, 0.95);
        o.top_k = top_k;
        StageSampler {
            chain: o.into_chain(),
            state: rlx_runtime::samplers::SamplerState::new(),
            rng: rlx_ir::Philox4x32::new(seed),
            history: Vec::new(),
            greedy: false,
        }
    }

    /// Judging a guess draws from the same distribution as an ordinary draw:
    /// token frequencies over many trials agree, for a likely guess, an
    /// unlikely one and one the chain filters out entirely (top-k).
    #[test]
    fn judged_guess_has_the_sampling_distribution() {
        let logits = [2.0f32, 1.5, 0.3, -0.5, -1.0, 0.9, -3.0, 0.0];
        let n = 200_000;
        for (guess, top_k) in [(0u32, None), (4, None), (6, Some(4))] {
            let mut plain = vec![0usize; logits.len()];
            let mut judged = vec![0usize; logits.len()];
            let (mut a, mut b) = (sampler(top_k, 1), sampler(top_k, 2));
            for _ in 0..n {
                let mut l = logits.to_vec();
                let t = a.chain.sample(&mut l, &[], &mut a.state, &mut a.rng);
                plain[t as usize] += 1;
                b.history.clear();
                let mut l = logits.to_vec();
                judged[b.judge(&mut l, guess) as usize] += 1;
            }
            for i in 0..logits.len() {
                let (p, q) = (plain[i] as f64 / n as f64, judged[i] as f64 / n as f64);
                assert!(
                    (p - q).abs() < 0.006,
                    "guess {guess}, token {i}: {p:.4} vs {q:.4}"
                );
            }
        }
    }
}

#[cfg(test)]
mod sampling_tests {
    use super::{SampleOpts, sample_logits_batch};

    /// Sampling advances per token and differs per row: a flat distribution
    /// sampled 64 times gives many tokens, and rows at one step disagree.
    #[test]
    fn batch_sampling_draws_a_fresh_number_per_row_and_step() {
        let vocab = 1000;
        let opts = SampleOpts::temperature(1.0, 42);
        let flat = vec![0.0f32; vocab];
        let mut seen = std::collections::HashSet::new();
        for step in 0..64 {
            seen.insert(sample_logits_batch(&flat, vocab, 1, opts, &[step])[0]);
        }
        assert!(
            seen.len() > 40,
            "only {} distinct tokens in 64 steps",
            seen.len()
        );
        let rows = flat.repeat(4);
        let toks = sample_logits_batch(&rows, vocab, 4, opts, &[3, 3, 3, 3]);
        let distinct: std::collections::HashSet<_> = toks.iter().collect();
        assert!(distinct.len() > 1, "rows drew the same number: {toks:?}");
        // Row 0 is the single-sequence stream.
        assert_eq!(
            toks[0],
            rlx_qwen3::sampling::sample_token_at(&flat, opts, 3) as u32
        );
    }
}

/// The snapshot, unless keeping it would hold more than
/// `RLX_QWEN35_PREFIX_REUSE_MAX_MB` (default 512) between requests. Its host
/// cache is ~24 KB a token on Qwen3.5-0.8B; larger models hold more.
fn snapshot_within_cap(snap: PrefixSnapshot) -> Option<PrefixSnapshot> {
    let cap_mb: usize = std::env::var("RLX_QWEN35_PREFIX_REUSE_MAX_MB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512);
    let floats: usize = snap
        .cache
        .layers
        .iter()
        .map(|l| match l {
            Qwen35LayerState::Linear {
                conv_state,
                ssm_state,
            } => conv_state.len() + ssm_state.len(),
            Qwen35LayerState::FullAttn { past_k, past_v, .. } => past_k.len() + past_v.len(),
        })
        .sum();
    (floats * 4 <= cap_mb << 20).then_some(snap)
}

/// How [`Qwen35Runner::prefill_or_reuse`] splits `n` new tokens: chunks of
/// 256 then powers of two, never 1 (a lone token takes the decode kernel, which
/// reads the GPU-resident state rather than the cache being extended), so at
/// most nine chunk graphs compile per padding width. `n` must be at least 2.
fn reuse_chunks(n: usize) -> Vec<usize> {
    let mut out = Vec::new();
    let mut rem = n;
    while rem > 0 {
        let size = [256, 128, 64, 32, 16, 8, 4, 2]
            .into_iter()
            .find(|&s| s <= rem && rem - s != 1)
            .unwrap_or(rem); // rem == 3
        out.push(size);
        rem -= size;
    }
    out
}

#[cfg(test)]
mod reuse_chunk_tests {
    use super::reuse_chunks;

    #[test]
    fn chunks_cover_the_tokens_with_no_lone_token() {
        for n in 2..2000 {
            let c = reuse_chunks(n);
            assert_eq!(c.iter().sum::<usize>(), n, "{n}: {c:?}");
            assert!(c.iter().all(|&s| s >= 2 && s <= 256), "{n}: {c:?}");
            assert!(
                c.iter()
                    .all(|s| [256, 128, 64, 32, 16, 8, 4, 3, 2].contains(s)),
                "{n}: {c:?}"
            );
        }
    }
}
