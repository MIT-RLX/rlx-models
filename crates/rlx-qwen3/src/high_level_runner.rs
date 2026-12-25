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

use crate::capabilities::validate_device;
use crate::{Qwen3Config, Qwen3Generator, SampleOpts, build_qwen3_graph_sized_packed};
use anyhow::{Context, Result, anyhow, bail};
use rlx_cli::{LmRunner, WeightFormat, list_mtp_keys};
use rlx_core::gguf_support::{
    GgufModelFamily, ResolveWeightsOptions, assert_gguf_family, gguf_f32_bytes_estimate,
    resolve_weights_file_with_options,
};
use rlx_core::lm_builder::LmBuilderCommon;
use rlx_core::weight_loader::GgufLoader;
use rlx_flow::CompileProfile;
use rlx_gguf::{GgufFile, MetaValue};
use rlx_runtime::{Device, Session};
use std::path::Path;

/// Precision policy for the Qwen3 inference graph. Today only `F32`
/// is exact; the others toggle the corresponding env-vars on the
/// Metal MPSGraph fast path (see `qwen3_metal_perf` notes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Precision {
    /// Everything in F32. Default — most reproducible, slowest on
    /// large LM heads.
    #[default]
    F32,
    /// F32 throughout except the LM-head matmul, which casts to F16
    /// for the dominant prefill workload. Wins ~1.3-1.45× on
    /// (B≥2, L≥64) cells; loses on small cells.
    F16LmHead,
}

/// Source for the qwen3 config. Alias of the shared
/// `rlx_runtime::ConfigSource<T>`:
///
/// - `Embedded` — read from GGUF metadata.
/// - `JsonFile(PathBuf)` — read from a HuggingFace `config.json`.
/// - `Explicit(Qwen3Config)` — caller provides the config directly.
///
/// The builder picks one automatically when not set; the caller can
/// override.
pub type Qwen3ConfigSource = rlx_runtime::ConfigSource<Qwen3Config>;

/// Keys the builder auto-enabled for a Metal runner, so a later build in the
/// same process can drop **exactly those** overrides again.
fn auto_metal_keys() -> &'static std::sync::Mutex<std::collections::HashSet<&'static str>> {
    static KEYS: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<&'static str>>> =
        std::sync::OnceLock::new();
    KEYS.get_or_init(Default::default)
}

/// Turn a Metal-only tuning knob on for Metal and back off everywhere else.
///
/// `rlx_ir::env` overrides are **process-global**, so an unconditional
/// `set(..)` on the Metal path leaks into every runner built afterwards. That
/// is not merely a lost optimization: `RLX_QWEN3_INPLACE_KV` emits
/// `Op::KvAppend`, which MLX has no kernel for, so building a Metal runner and
/// then an MLX one in the same process failed to compile with "Backend
/// ::supported_ops() must include each kind". Undoing only the keys we set
/// leaves an override the caller installed itself — or a real `RLX_*` process
/// env var — untouched, since `unset` just drops our map entry.
fn auto_metal_env(device: Device, key: &'static str, applies: bool) {
    auto_env(key, matches!(device, Device::Metal) && applies)
}

fn auto_env(key: &'static str, want: bool) {
    let mut ours = auto_metal_keys().lock().unwrap_or_else(|e| e.into_inner());
    if want {
        if rlx_ir::env::var(key).is_none() {
            rlx_ir::env::set(key, "1");
            ours.insert(key);
        }
    } else if ours.remove(key) {
        rlx_ir::env::unset(key);
    }
}

/// Builder for [`Qwen3Runner`]. See the module docs for usage.
#[derive(Debug, Clone, Default)]
pub struct Qwen3RunnerBuilder {
    common: LmBuilderCommon<Qwen3Config>,
    precision: Option<Precision>,
    use_mtp: bool,
    /// Family-local: `rlx_qwen3::SampleOpts` (this crate's), not the
    /// `rlx_runtime` one of the same name.
    sample: Option<SampleOpts>,
    /// Family-local: `rlx_cli::WeightFormat`, not the `rlx_runtime` one.
    /// Defaults to autodetection from the weights extension.
    format: Option<WeightFormat>,
    /// Keep K-quant weights packed in the arena and emit
    /// `Op::DequantMatMul` per matmul instead of F32-dequanting at
    /// load. Cuts host memory by ~6× on Q4_K_M models — the path to
    /// running 14 B+ GGUFs on commodity hardware. Forces single-forward mode (no
    /// streaming decode); use `runner.predict_logits(...)` instead
    /// of `runner.generate(...)`.
    /// `None` = auto-detect (packed when GGUF ≥ 256 MB to avoid the
    /// F32-dequant memory explosion). `Some(_)` is an explicit override.
    packed_weights: Option<bool>,
    /// Substring for picking one `.gguf` in a directory (default `Q4_K_M`).
    prefer_gguf: Option<String>,
    /// Round prompt lengths up to this multiple before compiling the prefill
    /// graph (see [`Qwen3RunnerBuilder::prefill_bucket`]). `None` = exact.
    prefill_bucket: Option<usize>,
}

impl Qwen3RunnerBuilder {
    rlx_core::lm_builder_setters!(Qwen3Config);

    /// Override the format inferred from the weights path.
    pub fn format(mut self, fmt: WeightFormat) -> Self {
        self.format = Some(fmt);
        self
    }

    /// Precision policy (see [`Precision`]). Default `Precision::F32`.
    pub fn precision(mut self, p: Precision) -> Self {
        self.precision = Some(p);
        self
    }

    /// Reserve the MTP head bytes (don't error on them, surface via
    /// `mtp_keys()` on the loader). Default false. Actual MTP
    /// speculative inference is a TODO.
    pub fn use_mtp(mut self, on: bool) -> Self {
        self.use_mtp = on;
        self
    }

    /// Keep K-quant weights packed in the arena (see field doc on
    /// [`Qwen3RunnerBuilder::packed_weights`]). Default false.
    /// Requires a `.gguf` weights file; ignored for safetensors.
    /// The resulting runner supports `predict_logits(...)` but
    /// errors out on `generate(...)` — the streaming decode-cache
    /// machinery still goes through the F32 builder today.
    pub fn packed_weights(mut self, on: bool) -> Self {
        self.packed_weights = Some(on);
        self
    }

    /// When `weights` is a directory of `.gguf` files, prefer names containing this substring.
    pub fn prefer_gguf_quant(mut self, sub: impl Into<String>) -> Self {
        self.prefer_gguf = Some(sub.into());
        self
    }

    /// Sampling options for `generate`. Default `SampleOpts::greedy()`.
    pub fn sample(mut self, opts: SampleOpts) -> Self {
        self.sample = Some(opts);
        self
    }

    /// Round prompt lengths up to a multiple of `step` before compiling the
    /// prefill graph, so one compiled shape serves `step` consecutive lengths.
    /// Default off (exact lengths).
    ///
    /// Worth turning on whenever prompt length varies call to call and the
    /// runner is long-lived: the prefill compile cache keys on the exact
    /// `(batch, seq)`, so such a workload otherwise recompiles the prefill graph
    /// nearly every call — seconds on Metal, which dwarfs the forward pass for
    /// short prompts. Token-identical either way; the cost is up to `step - 1`
    /// padded positions of prefill compute. See
    /// [`Qwen3Generator::with_prefill_bucket`] for the mechanism.
    pub fn prefill_bucket(mut self, step: usize) -> Self {
        self.prefill_bucket = (step > 1).then_some(step);
        self
    }

    /// Resolve all defaults, load weights + config, compile the
    /// graph. Expensive — call once and reuse the resulting
    /// [`Qwen3Runner`] across many `generate` calls.
    pub fn build(self) -> Result<Qwen3Runner> {
        let weights_in = self.common.weights_path()?;
        let resolve = ResolveWeightsOptions {
            prefer_gguf_substring: self
                .prefer_gguf
                .as_deref()
                .or(Some(rlx_core::DEFAULT_GGUF_PREFER_SUBSTR)),
            ..Default::default()
        };
        let weights_path = resolve_weights_file_with_options(weights_in, &resolve)?;
        let format = WeightFormat::resolve(&weights_path, self.format)?;
        // `device_or`, not `device_or_auto`: this family has always fallen
        // back to the CPU rather than picking a device. Only gemma
        // auto-picks; see `LmBuilderCommon::device_or`.
        let device = self.common.device_or(Device::Cpu);
        let max_seq = self.common.max_seq_or(128);
        let precision = self.precision.unwrap_or_default();
        let sample = self.sample.unwrap_or_else(SampleOpts::greedy);

        // Load config + estimate memory before touching the weights.
        let (cfg, total_bytes_estimate) = match format {
            WeightFormat::Gguf => load_gguf_config(&weights_path, self.common.config.as_ref())?,
            WeightFormat::Safetensors => {
                load_safetensors_config(&weights_path, self.common.config.as_ref())?
            }
        };

        // Auto-default packed when no explicit choice was made AND the
        // GGUF on disk is ≥ 256 MB (avoids the F32-dequant OOM on
        // multi-GB fixtures). Explicit `.packed_weights(_)` overrides.
        //
        // Exception (Metal, small models < 700 MB GGUF ≈ ≤1B params): the
        // packed Q4 decode is dequant-bound (~13 tok/s), while the F32
        // generator with F16-resident weights (enabled just below) hits
        // ~22 tok/s — measured ~1.6× on qwen3-0.6B. Their F32 footprint
        // (< ~3 GB) fits comfortably, so trade the memory for the decode
        // speed. Larger models stay packed (memory); non-Metal is unchanged.
        let packed = self.packed_weights.unwrap_or_else(|| {
            if !matches!(format, WeightFormat::Gguf) {
                return false;
            }
            let sz = std::fs::metadata(&weights_path)
                .ok()
                .map(|m| m.len())
                .unwrap_or(0);
            let small_metal = matches!(device, Device::Metal) && sz < 700 * 1024 * 1024;
            sz >= 256 * 1024 * 1024 && !small_metal
        });
        // F16-resident weights on Metal: half the projection/LM-head weight bytes
        // → ~1.55× decode. Lossless-ish for a Q4-native GGUF (F16's 10-bit
        // mantissa easily holds dequantized 4-bit values). Metal-only (other
        // backends misread F16 params). Applies to the PACKED path too: there the
        // Q4 projections ignore this (they lower to DequantMatMul over the U8 blob
        // via `take_packed`), so the only weight it converts is the big tied
        // LM-head — moving it off the dense F32 sgemm onto the fast F16
        // `gemv_f16w_splitk` (the lm_head is ~16% of packed decode). Respects an
        // explicit override.
        //
        // Not under a number format (`RLX_NUMBER_FORMAT`, `--number-format`):
        // the caller asked for those numerics, and F16 storage overrode them —
        // an f32 checkpoint served at ~1e-2 from its float64 reference in both
        // f32 and f64 (prefill 8e-2), against 3.9e-4 / 1.7e-6 without it.
        let number_format = rlx_ir::env::var("RLX_NUMBER_FORMAT").is_some();
        auto_metal_env(device, "RLX_QWEN3_F16_WEIGHTS", !number_format);
        // Flash-decoding (split-KV) attention on Metal: the base m=1 SDPA kernel
        // launches only batch*heads (~16) threadgroups → occupancy-starved
        // (attention is ~46% of packed decode). Split KV into ~64-key partitions
        // (P≈4 at ~256 ctx via the tuned heuristic) so `heads*P` threadgroups fill
        // the GPU; a tiny combine merges the online-softmax partials. Numerically
        // equal (token-identical). Measured attention 6.4→3.75ms (−41%) at ~256
        // ctx; long ctx unaffected (bandwidth-bound). Metal, respects an override.
        auto_metal_env(device, "RLX_METAL_SDPA_FLASH_DECODE", true);
        // GQA-native attention on Metal: pass the un-expanded (num_kv_heads) K/V
        // to `Op::Attention` and skip the `repeat_kv` Expand — the Metal SDPA
        // maps query→shared-kv head internally, so the Expand only wrote 2× the
        // KV that attention re-reads. Measured +~10% F16 / +9% Q4 decode,
        // token-identical (M4 Pro). The CPU kernels index shared heads too, to
        // the same bits; other backends still need the materialized KV.
        auto_env(
            "RLX_QWEN3_GQA_NATIVE",
            matches!(device, Device::Metal | Device::Cpu),
        );
        // The prompt graph too, on the CPU; not tried on Metal.
        auto_env("RLX_QWEN3_GQA_NATIVE_PREFILL", device == Device::Cpu);
        // Bake weight-only concats on Metal: the QKV / gate-up projections lower
        // to a fused matmul fed by a Concat of their (static) weight matrices.
        // Without baking, that weight Concat re-copies every decode step (~56
        // dispatches/token here); Option A computes it once and skips it
        // thereafter. Measured +16% decode (24.5→28.5 tok/s), token-identical
        // (M4 Pro, 0.6B). Metal + unpacked, respects an explicit override.
        auto_metal_env(device, "RLX_QWEN3_BAKE_WEIGHTS", !packed);
        // In-place KV append is NOT set here any more. It is driven by the
        // decode cache contract in `flow::kv_spare_rows` / `bind_decode_inputs_for`
        // — the declared cache shape and the emitted op have to agree, and an
        // env var set next to the unrelated Metal knobs could not guarantee
        // that (it previously named `RLX_QWEN3_INPLACE_KV` while the layer had
        // moved to the opt-OUT `RLX_QWEN3_NO_INPLACE_KV`, so this line enabled
        // nothing at all). `Op::KvAppend` is portable, so it is on for every
        // device; opt out with `RLX_QWEN3_NO_INPLACE_KV=1`.
        // A packed model on the CPU reads its token rows and its LM head from the
        // packed bytes. The f32 table and head were most of the memory (peak
        // 2.7 GB for a 4-layer Q4_K model with Qwen3-0.6B's vocabulary, now
        // 0.5 GB) and the head most of a decode step. A tied
        // head needs both: it reads the packed table only where no graph embeds
        // from an f32 copy.
        let packed_cpu =
            packed && rlx_core::flow_bridge::packed_gguf_execution_device(device) == Device::Cpu;
        auto_env("RLX_QWEN3_HOST_EMBED", packed_cpu);
        auto_env("RLX_PACKED_LM_HEAD", packed_cpu);
        validate_device(&cfg, device, packed)?;

        self.common.check_memory_cap(total_bytes_estimate)?;

        // Set the F16 LM-head env-var before instantiating the
        // generator so the graph builder picks it up.
        if matches!(precision, Precision::F16LmHead) {
            rlx_ir::env::set("RLX_QWEN3_F16_LM_HEAD", "1");
        }

        // In packed mode, do not construct the F32 generator (it dequants the
        // full model and defeats the low-memory GGUF loader). For GGUF weights,
        // build a **native packed** generator instead: no F32 weights, and the
        // prefill-seed + decode graphs lower projections to `Op::DequantMatMul`
        // straight from the GGUF — so the low-memory path gets a real m=1 decode
        // loop rather than re-running the prefill graph every token.
        let mut generator = if packed {
            // An HF FP8 safetensors checkpoint rides the same generator: its
            // loader packs the FP8 linears as block-FP8 `DequantMatMul` weights.
            if matches!(format, WeightFormat::Gguf | WeightFormat::Safetensors) {
                // Packed K-quant executes on the packed execution device (CPU
                // where GPU packed is not yet verified).
                let exec = rlx_core::flow_bridge::packed_gguf_execution_device(device);
                let path_str = weights_path
                    .to_str()
                    .ok_or_else(|| anyhow!("non-utf8 weights path"))?;
                eprintln!(
                    "[qwen3-runner] packed_weights=true — native packed generate \
                     (Op::DequantMatMul prefill+decode) on {exec:?}"
                );
                Some(Qwen3Generator::new_native_packed_decode(
                    cfg.clone(),
                    path_str,
                    exec,
                )?)
            } else {
                // Non-GGUF packed (e.g. MLX): no native generator yet — the
                // PackedForward prefill path below handles it (and bails if the
                // format is unsupported).
                None
            }
        } else {
            // `from_path_with_mtp` auto-detects safetensors vs GGUF and
            // — for GGUF only — flips MTP-head visibility based on the
            // builder's `use_mtp` flag. The base graph builder doesn't
            // reference MTP weights, but pulling them into the cache up
            // front means a future MTP-aware decoder can read them
            // without re-opening the file.
            let path_str = weights_path
                .to_str()
                .ok_or_else(|| anyhow!("non-utf8 weights path"))?;
            Some(Qwen3Generator::from_path_with_mtp(
                cfg.clone(),
                path_str,
                device,
                self.use_mtp,
            )?)
        };
        if self.use_mtp && matches!(format, WeightFormat::Gguf) {
            // Diagnostic — surfaces how many MTP heads the runner
            // actually has access to. Helpful when verifying that a
            // user's Qwen3-MTP GGUF was loaded the way they
            // expected.
            if let Ok(mtp_keys) = list_mtp_keys(&weights_path) {
                eprintln!(
                    "[qwen3-runner] MTP enabled: {} MTP tensors visible in loader cache. \
                     Note: base generation path doesn't use them yet (speculative \
                     decoding is a follow-up); see GgufLoader::take_mtp for direct \
                     access.",
                    mtp_keys.len()
                );
                for k in mtp_keys.iter().take(3) {
                    eprintln!("  [qwen3-runner]   {k}");
                }
                if mtp_keys.len() > 3 {
                    eprintln!("  [qwen3-runner]   … and {} more", mtp_keys.len() - 3);
                }
            }
        }
        if let Some(inner) = generator.take() {
            let mut inner = inner.with_prefill_cache(8).with_decode_cache(max_seq + 64);
            if let Some(step) = self.prefill_bucket {
                inner = inner.with_prefill_bucket(step);
            }
            generator = Some(inner);
        }

        // Packed-weights opt-in fallback for formats WITHOUT a native packed
        // generator (i.e. not GGUF — `generator` is still `None` here): compile a
        // one-shape prefill graph with `Op::DequantMatMul` and generate via
        // repeated prefill. GGUF packed built a native generator above, so it
        // skips this (and `self.packed` stays `None` → `generate`/`predict_logits`
        // route through the generator).
        let packed = if packed && generator.is_none() {
            if !matches!(format, WeightFormat::Gguf) {
                bail!(
                    "packed_weights(true) requires a .gguf file; got {:?} for {:?}",
                    format,
                    weights_path
                );
            }
            eprintln!(
                "[qwen3-runner] packed_weights=true — compiling prefill graph with \
                 Op::DequantMatMul on {device:?}"
            );
            Some(PackedForward::build(&cfg, &weights_path, max_seq, device)?)
        } else {
            None
        };
        let _ = format;

        Ok(Qwen3Runner {
            generator,
            cfg,
            sample,
            stream: self.common.stream,
            device,
            packed,
        })
    }
}

/// Compiled prefill graph for the packed-weights path. Holds the
/// `CompiledGraph` plus the bucket size it was built at so
/// `predict_logits` can preflight-check the prompt length.
struct PackedForward {
    compiled: rlx_runtime::CompiledGraph,
    seq: usize,
    padded_ids: Vec<u32>,
    // f32 host buffers — graph declares input_ids/last_token_idx as I32
    // (per gather_last_token bugfix). The backends' write_from_f32 /
    // mlx::astype convert these to I32 at the input boundary so the
    // existing `run()` API works without typed-input plumbing.
    ids_f32: Vec<f32>,
    last_idx: [f32; 1],
}

impl PackedForward {
    fn build(cfg: &Qwen3Config, weights_path: &Path, seq: usize, device: Device) -> Result<Self> {
        let mut loader = GgufLoader::from_file(
            weights_path
                .to_str()
                .ok_or_else(|| anyhow!("non-utf8 weights path"))?,
        )?;
        Self::build_from_loader(cfg, &mut loader, seq, device, "GGUF")
    }

    /// Build the packed prefill graph from an mlx-community weight
    /// directory (`config.json` + packed safetensors). Weights stay
    /// packed in the arena; affine linears lower to 4-input
    /// `Op::DequantMatMul { MlxAffine }`.
    fn build_mlx(cfg: &Qwen3Config, dir: &Path, seq: usize, device: Device) -> Result<Self> {
        // CoreML/ANE has no native MLX `DequantMatMul` kernel and its host path
        // is f32-only (can't read the packed U8 weight), so the packed graph
        // executes on the CPU host — CoreML-requested MLX runs still produce
        // correct output. (Set RLX_PACKED_GGUF_COREML_HOST or wait for a
        // rlx-coreml MLX host-delegate for native ANE segments.)
        let device = if matches!(device, Device::Ane) {
            eprintln!(
                "[qwen3-runner] MLX packed on CoreML/ANE: no native MLX dequant kernel; \
                 executing the packed graph on CPU"
            );
            Device::Cpu
        } else {
            device
        };
        let mut loader = rlx_core::weight_loader::MlxLoader::open(
            dir.to_str()
                .ok_or_else(|| anyhow!("non-utf8 weights path"))?,
        )?;
        Self::build_from_loader(cfg, &mut loader, seq, device, "MLX")
    }

    fn build_from_loader(
        cfg: &Qwen3Config,
        loader: &mut dyn rlx_core::weight_loader::WeightLoader,
        seq: usize,
        device: Device,
        tag: &str,
    ) -> Result<Self> {
        let exec_device = rlx_core::flow_bridge::packed_gguf_execution_device(device);
        if exec_device != device {
            eprintln!(
                "[qwen3-runner] packed {tag} on {device:?}: prefill executes on {exec_device:?} \
                 until {device:?} packed parity is fixed upstream"
            );
        }
        let mut packed = std::collections::HashMap::new();
        let (graph, params) = build_qwen3_graph_sized_packed(
            cfg,
            loader,
            /*batch*/ 1,
            seq,
            /*with_lm_head*/ true,
            /*last_token_from_input*/ true,
            &mut packed,
        )?;
        let opts = rlx_core::flow_bridge::compile_options_for_packed_gguf_prefill_with_profile(
            &CompileProfile::qwen3_prefill(),
            exec_device,
        );
        let mut compiled = rlx_core::flow_bridge::packed_gguf_compile_guard(exec_device, || {
            Session::new(exec_device).compile_with(graph, &opts)
        });
        for (name, data) in &params {
            compiled.set_param(name, data);
        }
        // Empty bytes = GGUF zero-copy marker; owned MLX arrays are non-empty
        // and used as-is.
        //
        // For the GGUF case, `pread` into one reused scratch rather than
        // borrowing the mmap. `set_param_typed` copies through whatever slice
        // it is given, so a borrow faults in every page of the checkpoint and
        // leaves a second full-size copy resident — unreclaimable on macOS
        // short of `munmap`, since `release_mapped_pages` is a Linux-only win.
        // Streaming caps the resident cost at the largest single tensor.
        // Measured on rlx-qwen35, the same change was worth 4.7 GB on a 5.5 GB
        // checkpoint and 19.6 GB on a 13 GB one. Revert:
        // RLX_QWEN3_MMAP_UPLOAD=1.
        let stream = !rlx_ir::env::flag("RLX_QWEN3_MMAP_UPLOAD");
        let mut scratch: Vec<u8> = Vec::new();
        for (name, (bytes, _scheme, _shape)) in &packed {
            if bytes.is_empty() {
                if stream && loader.read_tensor_bytes_into(name, &mut scratch)? {
                    compiled.set_param_typed(name, &scratch, rlx_ir::DType::U8);
                    continue;
                }
                let slice = loader
                    .tensor_bytes_borrowed(name)
                    .expect("packed weight bytes unavailable at attach");
                compiled.set_param_typed(name, slice, rlx_ir::DType::U8);
            } else {
                compiled.set_param_typed(name, bytes.as_slice(), rlx_ir::DType::U8);
            }
        }
        Ok(Self {
            compiled,
            seq,
            padded_ids: vec![0u32; seq],
            ids_f32: vec![0f32; seq],
            last_idx: [0f32; 1],
        })
    }
}

/// Resolved Qwen3 runner — call [`Qwen3Runner::generate`] for
/// streaming decode (F32 path), or [`Qwen3Runner::predict_logits`]
/// for a single forward pass (works in both F32 and packed modes).
pub struct Qwen3Runner {
    generator: Option<Qwen3Generator>,
    cfg: Qwen3Config,
    sample: SampleOpts,
    /// Retained for builder API compatibility. `generate_stoppable` now always
    /// invokes the caller's per-token callback (it is the only token sink and
    /// carries the EOS stop signal), so this no longer gates streaming.
    #[allow(dead_code)]
    stream: bool,
    device: Device,
    /// Only `Some` when the builder ran `.packed_weights(true)`.
    packed: Option<PackedForward>,
}

impl Qwen3Runner {
    pub fn builder() -> Qwen3RunnerBuilder {
        Qwen3RunnerBuilder::default()
    }

    pub fn config(&self) -> &Qwen3Config {
        &self.cfg
    }
    pub fn device(&self) -> Device {
        self.device
    }

    /// Build a packed-weights runner directly from an mlx-community model
    /// directory (`config.json` + packed `*.safetensors`, e.g.
    /// `mlx-community/Qwen3-0.6B-4bit`). Weights stay 4-bit-packed in the
    /// arena; affine linears lower to `Op::DequantMatMul { MlxAffine }`.
    /// Use [`generate_packed`](Self::generate_packed) /
    /// [`predict_logits`](Self::predict_logits). Greedy sampling by default.
    pub fn from_mlx_packed(
        cfg: Qwen3Config,
        dir: &Path,
        max_seq: usize,
        device: Device,
    ) -> Result<Self> {
        let packed = PackedForward::build_mlx(&cfg, dir, max_seq, device)?;
        Ok(Self {
            generator: None,
            cfg,
            sample: SampleOpts::greedy(),
            stream: false,
            device,
            packed: Some(packed),
        })
    }

    /// Consume the runner and return its underlying F32 [`Qwen3Generator`] for
    /// use with the fused continuous-batching path. Returns `None` for
    /// packed/quantized weights, which don't build the F32 generator.
    pub fn into_generator(self) -> Option<Qwen3Generator> {
        self.generator
    }

    /// Whether generation re-runs the packed prefill graph for every token
    /// (formats without a native packed generator, e.g. MLX) rather than
    /// decoding one token at a time against a KV cache.
    pub fn reruns_prefill_per_token(&self) -> bool {
        self.packed.is_some()
    }

    /// Bypass the cached decode path; every generated token re-runs the full
    /// prefill graph from scratch. Slow (O(N²)) but a reference for numerical
    /// parity checks against the cached path.
    pub fn disable_decode_compile_cache(&mut self) {
        if let Some(g) = self.generator.as_mut() {
            g.set_decode_compile_cache(None);
        }
    }

    /// Generate `n_new` tokens after the given prompt. `on_token` is
    /// called once per generated id when `stream(true)` is set;
    /// otherwise the callback fires once at the end with the full
    /// vector. Returns the full generated id sequence.
    ///
    /// The prompt is expected as raw token ids — tokenizer integration
    /// lives outside this module today (use the example binary for an
    /// end-to-end pipeline that wires `tokenizers`).
    /// Run a single prefill pass and return the **last-position
    /// logits**. Works in both F32 mode and packed-weights mode —
    /// in packed mode this is the only forward path supported
    /// today (streaming decode still goes through the F32
    /// generator).
    ///
    /// The prompt length must match the bucket the runner was
    /// built for (`max_seq`); shorter prompts are padded with the
    /// first token, longer prompts are truncated.
    pub fn predict_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
        if let Some(p) = self.packed.as_mut() {
            let n = prompt_ids.len().min(p.seq);
            p.padded_ids.fill(0);
            for (i, &t) in prompt_ids.iter().take(n).enumerate() {
                p.padded_ids[i] = t;
            }
            for (dst, &id) in p.ids_f32.iter_mut().zip(p.padded_ids.iter()) {
                *dst = id as f32;
            }
            p.last_idx[0] = n.saturating_sub(1) as f32;
            let exec_device = p.compiled.device();
            let out = rlx_core::run_packed_prefill(
                &mut p.compiled,
                exec_device,
                n,
                p.seq,
                &[
                    ("input_ids", p.ids_f32.as_slice()),
                    ("last_token_idx", p.last_idx.as_slice()),
                ],
            );
            let logits = out
                .into_iter()
                .next()
                .ok_or_else(|| anyhow!("packed forward returned no output"))?;
            let vocab = self.cfg.vocab_size;
            if logits.len() < vocab {
                bail!("logits short: {} < {vocab}", logits.len());
            }
            return Ok(logits[..vocab].to_vec());
        }
        // F32 path: the prompt's last logits row, the generator's cache
        // seeded with the prompt.
        let generator = self
            .generator
            .as_mut()
            .ok_or_else(|| anyhow!("F32 generator is not available in packed_weights mode"))?;
        generator.prefill_get_last_logits(prompt_ids)
    }

    /// Generate `n_new` tokens via repeated packed-mode prefills.
    /// Each step runs the full prefill graph against the growing
    /// token history (padded/truncated to `max_seq`), samples the
    /// next id, and appends it. Calls `on_token` per id.
    ///
    /// Trade-off vs `generate()` on the F32 path: every token pays
    /// a full prefill instead of one decode step, so wall-clock
    /// throughput is ~`max_seq` × slower. Memory stays packed
    /// though — the only path that actually loads 14 B+ Q4_K_M
    /// GGUFs on a 32 GB Mac today. Tighter throughput needs the
    /// real bucketed decode-graph machinery (separate TODO; see
    /// CHANGELOG known-limitations).
    pub fn generate_packed(
        &mut self,
        prompt_ids: &[u32],
        n_new: usize,
        mut on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        self.generate_packed_stoppable(prompt_ids, n_new, |tok| {
            on_token(tok);
            true
        })
    }

    /// [`Self::generate_packed`], but the callback can end the turn.
    ///
    /// Returning `false` halts generation *after* that token, which is
    /// included in the result — the same contract as
    /// [`Self::generate_stoppable`] and llama32's `generate_until`. This path
    /// used to drop the bool, so an MLX-packed runner ran the full `n_new`
    /// whatever its caller said; the GGUF `packed_weights(true)` route builds
    /// a native packed *generator* instead and so never came through here,
    /// which is why the stop test did not catch it.
    pub fn generate_packed_stoppable(
        &mut self,
        prompt_ids: &[u32],
        n_new: usize,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        if self.packed.is_none() {
            bail!("generate_packed() only works in packed_weights(true) mode");
        }
        let mut history: Vec<u32> = prompt_ids.to_vec();
        let mut out = Vec::with_capacity(n_new);
        for _ in 0..n_new {
            let logits = self.predict_logits(&history)?;
            let next = crate::sample_token(&logits, self.sample) as u32;
            history.push(next);
            out.push(next);
            if !on_token(next) {
                break;
            }
        }
        Ok(out)
    }

    pub fn generate(
        &mut self,
        prompt_ids: &[u32],
        n_new: usize,
        mut on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        self.generate_stoppable(prompt_ids, n_new, |tok| {
            on_token(tok);
            true
        })
    }

    /// Like `generate` but the callback can return `false` to stop
    /// sampling early (e.g. on EOS).
    pub fn generate_stoppable(
        &mut self,
        prompt_ids: &[u32],
        n_new: usize,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        if self.packed.is_some() {
            // Packed mode: route to the autoregressive prefill loop, which
            // calls `on_token` per id and honours its stop signal.
            return self.generate_packed_stoppable(prompt_ids, n_new, on_token);
        }
        let generator = self
            .generator
            .as_mut()
            .ok_or_else(|| anyhow!("F32 generator is not available in packed_weights mode"))?;
        generator.prefill(prompt_ids);
        // Single `generate_cached_until` call covers the whole decode
        // loop — the bucketed compile cache fires after the first
        // step, so the per-token graph compile that the older
        // `generate_cached(1, …)` × N loop incurred is gone.
        //
        // The caller's `on_token` returns `false` to stop early (e.g. on
        // EOS). It is the only sink for the streamed ids, so it must be
        // called for every token regardless of `self.stream`, and its
        // stop signal must be honored — otherwise `generate_stoppable`
        // always runs the full `n_new` and ignores EOS (callers then have
        // to bound latency with a tiny `max_tokens`, paying for unwanted
        // tokens every turn).
        generator.generate_cached_until(n_new, self.sample, on_token, |_| {})
    }

    /// Multi-turn continuation. Feeds only the **new** prompt tokens (the delta
    /// since the last turn) into the resident KV cache instead of re-prefilling
    /// the whole history, then generates. The first turn (no cache yet) falls
    /// back to a normal prefill; every later turn skips the O(seq) prefill-graph
    /// recompile and only pays for its new tokens through the already-compiled
    /// decode buckets. `on_token` returns false to stop early (e.g. on EOS).
    /// F32 path only — packed_weights re-prefills every step by design.
    pub fn generate_continuation_stoppable(
        &mut self,
        new_prompt_ids: &[u32],
        n_new: usize,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        if self.packed.is_some() {
            bail!(
                "generate_continuation_stoppable is F32-only; packed_weights has no persistent \
                 KV cache. Use generate_stoppable (re-prefills each turn)."
            );
        }
        let generator = self
            .generator
            .as_mut()
            .ok_or_else(|| anyhow!("F32 generator is not available in packed_weights mode"))?;
        if generator.has_cache() {
            generator.feed_continuation(new_prompt_ids)?;
        } else {
            // First turn: a fresh batched prefill (fast, one forward over the
            // whole prompt); the cache seeds on the first decode step below.
            generator.prefill(new_prompt_ids);
        }
        generator.generate_cached_until(n_new, self.sample, on_token, |_| {})
    }

    /// Drop the multi-turn KV cache so the next `generate_continuation_stoppable`
    /// starts a fresh conversation (a clean prefill). No-op in packed mode.
    pub fn reset_cache(&mut self) {
        if let Some(g) = self.generator.as_mut() {
            g.prefill(&[]);
        }
    }

    /// PREFIX CACHING (exact). Prefill a shared prompt prefix once and export a
    /// reusable snapshot (KV cache + tokens). Cheap host clone; safe to keep and
    /// reuse across many later generations that share this prefix. `None` if the
    /// generator is unavailable (packed non-GGUF). F32 / GGUF-native-packed only.
    pub fn cache_prefix(&mut self, prefix_ids: &[u32]) -> Result<rlx_runtime::lm::SessionSnapshot> {
        let g = self
            .generator
            .as_mut()
            .ok_or_else(|| anyhow!("cache_prefix requires the generator (not available here)"))?;
        g.prefill_get_last_logits(prefix_ids)?; // seed cache to exactly the prefix
        let (kv, tokens) = g
            .export_cache()
            .ok_or_else(|| anyhow!("cache_prefix: no exportable cache after prefill"))?;
        Ok(rlx_runtime::lm::SessionSnapshot { kv, tokens })
    }

    /// Generate reusing a cached prefix: restore `snap`, replay only the suffix
    /// of `full_prompt` (`full_prompt[snap.len()..]`) through the fast GPU path,
    /// then decode. `full_prompt` must start with the cached prefix. Token-
    /// identical to `generate(full_prompt, …)` but skips re-prefilling the prefix.
    pub fn generate_with_prefix_stoppable(
        &mut self,
        snap: &rlx_runtime::lm::SessionSnapshot,
        full_prompt: &[u32],
        n_new: usize,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        let sample = self.sample;
        let g = self.generator.as_mut().ok_or_else(|| {
            anyhow!("generate_with_prefix requires the generator (F32/GGUF-native-packed only)")
        })?;
        let reuse = snap.tokens.len().min(full_prompt.len().saturating_sub(1));
        if full_prompt.len() < snap.tokens.len() || full_prompt[..reuse] != snap.tokens[..reuse] {
            bail!("generate_with_prefix: full_prompt does not start with the cached prefix");
        }
        g.prefill_with_reuse_fast(full_prompt, snap.kv.clone(), reuse)?;
        g.generate_cached_until(n_new, sample, on_token, |_| {})
    }

    /// Live context length (tokens in the KV cache + pending), or 0 in packed
    /// mode. Used by callers to decide when to evict old turns before the
    /// window fills.
    pub fn context_len(&self) -> usize {
        self.generator
            .as_ref()
            .map(|g| g.context_len())
            .unwrap_or(0)
    }

    /// Pre-compile the decode-bucket graphs up to context length `up_to` so long
    /// conversations don't stall on a first-use bucket compile mid-reply.
    /// Returns the number of buckets newly compiled (0 in packed mode).
    pub fn warm_buckets(&mut self, up_to: usize) -> usize {
        self.generator
            .as_mut()
            .map(|g| g.warm_decode_buckets(up_to))
            .unwrap_or(0)
    }

    /// Start recording per-step KV cache/context telemetry on the retention
    /// manager (no-op unless a retention policy is active). Read back with
    /// [`take_retention_recorder`](Self::take_retention_recorder).
    pub fn enable_retention_recording(&mut self) {
        if let Some(g) = self.generator.as_mut() {
            g.enable_retention_recording();
        }
    }
    /// Take the recorded cache/context telemetry.
    pub fn take_retention_recorder(
        &mut self,
    ) -> Option<rlx_runtime::kv_metrics::RetentionRecorder> {
        self.generator
            .as_mut()
            .and_then(|g| g.take_retention_recorder())
    }
    /// Start recording per-step KV/selection **data** inspection (shape / stats /
    /// histograms / dataflow). Read back with [`take_inspect_log`](Self::take_inspect_log).
    pub fn enable_inspect(&mut self) {
        if let Some(g) = self.generator.as_mut() {
            g.enable_inspect();
        }
    }
    /// Take the recorded KV/selection inspection log.
    pub fn take_inspect_log(&mut self) -> Option<rlx_ir::tensor_inspect::InspectLog> {
        self.generator.as_mut().and_then(|g| g.take_inspect_log())
    }

    /// Enable the disk-tiered million-token context store as the retention
    /// backend (see [`Qwen3Generator::enable_kv_store`]).
    #[cfg(feature = "mmap-kv")]
    #[allow(clippy::too_many_arguments)]
    pub fn enable_kv_store(&mut self, cfg: crate::KvStoreConfig) -> anyhow::Result<()> {
        if let Some(g) = self.generator.as_mut() {
            g.enable_kv_store(cfg)?;
        }
        Ok(())
    }
    /// Context-store stats `(blocks, tokens, disk_bytes)`, or `None` if disabled.
    #[cfg(feature = "mmap-kv")]
    pub fn kv_store_stats(&self) -> Option<(usize, usize, usize)> {
        self.generator.as_ref().and_then(|g| g.kv_store_stats())
    }
    /// Inject a prebuilt block embedder into the active KV store (dual-encoder).
    #[cfg(feature = "mmap-kv")]
    pub fn set_kv_store_embedder(&mut self, embedder: Box<dyn crate::embedder::BlockEmbedder>) {
        if let Some(g) = self.generator.as_mut() {
            g.set_kv_store_embedder(embedder);
        }
    }
    /// Set/clear the clean retrieval-query text (the actual question) for the
    /// KV-store's semantic retrieval — set it right before generating the answer.
    pub fn set_retrieval_query(&mut self, text: Option<String>) {
        if let Some(g) = self.generator.as_mut() {
            g.set_retrieval_query(text);
        }
    }
    /// Token ids retrieved in the last decode step (retrieval-vs-generation split).
    pub fn last_retrieved_tokens(&self) -> Vec<u32> {
        self.generator
            .as_ref()
            .map(|g| g.last_retrieved_tokens().to_vec())
            .unwrap_or_default()
    }
    /// Suspend/resume the store's decode-time offload+splice while keeping it
    /// queryable (see [`Qwen3Generator::set_kv_store_suspended`]). For the
    /// text-reinjection path (D).
    #[cfg(feature = "mmap-kv")]
    pub fn set_kv_store_suspended(&mut self, on: bool) {
        if let Some(g) = self.generator.as_mut() {
            g.set_kv_store_suspended(on);
        }
    }
    /// Freeze the current token history as the retrieval-span source (for the
    /// interleave loop's per-hop re-prefills). See
    /// [`Qwen3Generator::snapshot_retrieval_stream`].
    #[cfg(feature = "mmap-kv")]
    pub fn snapshot_retrieval_stream(&mut self) {
        if let Some(g) = self.generator.as_mut() {
            g.snapshot_retrieval_stream();
        }
    }
    /// Revert to the live token history for retrieval-span recovery.
    #[cfg(feature = "mmap-kv")]
    pub fn clear_retrieval_stream(&mut self) {
        if let Some(g) = self.generator.as_mut() {
            g.clear_retrieval_stream();
        }
    }
    /// Read-only top-k retrieval that returns each block's ordered token-id span +
    /// score (most-relevant first) for re-injection as labeled TEXT
    /// (see [`Qwen3Generator::retrieve_context_spans`]). Call before any fresh
    /// prefill/generate.
    #[cfg(feature = "mmap-kv")]
    pub fn retrieve_context_spans(
        &self,
        topk_override: Option<usize>,
        context_margin: usize,
    ) -> Vec<(Vec<u32>, f32)> {
        self.generator
            .as_ref()
            .map(|g| g.retrieve_context_spans(topk_override, context_margin))
            .unwrap_or_default()
    }

    /// Turn this Qwen3 runner into a **long-context** runner in one call:
    /// enable the disk-tiered HNSW KV context store *and* attach a dual-encoder
    /// (e.g. `BAAI/bge-small-en-v1.5`) for semantic block retrieval. The encoder
    /// is built from this model's own tokenizer (`qwen_tokenizer_json`, needed to
    /// detokenize KV block spans back to text). Backend-agnostic — works the same
    /// on CPU / Metal / CUDA / wgpu because it operates on the arena KV, not the
    /// device. `encoder_repo` is fetched + cached via hf-hub on first use.
    #[cfg(feature = "dual-encoder")]
    pub fn enable_kv_store_with_encoder(
        &mut self,
        cfg: crate::KvStoreConfig,
        qwen_tokenizer_json: &std::path::Path,
        encoder_repo: &str,
        device: Device,
    ) -> anyhow::Result<()> {
        use anyhow::Context;
        let qwen_tok = tokenizers::Tokenizer::from_file(qwen_tokenizer_json).map_err(|e| {
            anyhow::anyhow!("load qwen tokenizer {}: {e}", qwen_tokenizer_json.display())
        })?;
        self.enable_kv_store(cfg.embedder(crate::embedder::EmbedderKind::Encoder))?;
        let enc =
            crate::embedder::RlxEmbedEmbedder::from_pretrained(qwen_tok, encoder_repo, device)
                .context("build dual-encoder for KV context store")?;
        self.set_kv_store_embedder(Box::new(enc));
        Ok(())
    }
}

impl LmRunner for Qwen3Runner {
    fn family(&self) -> &'static str {
        "qwen3"
    }
    fn vocab_size(&self) -> usize {
        self.config().vocab_size
    }
    fn predict_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
        Qwen3Runner::predict_logits(self, prompt_ids)
    }
    fn generate(
        &mut self,
        prompt_ids: &[u32],
        n_new: usize,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        // Forward the stop signal. Dropping it (as this did) threw away every
        // reason a caller has to end a turn early — chat EOS, user stop
        // strings, a stray `</think>`, and the degenerate-repetition guard —
        // so generation always ran the full `n_new`.
        //
        // On a small model that is the difference between an answer and
        // nonsense: Qwen3-0.6B asked for the capital of France emitted 303
        // tokens of "The capital of France's capital of France's …" because its
        // caller's repetition guard returned `false` on about the tenth token
        // and nothing was listening. It also made `finish_reason` permanently
        // "length", and every turn paid for tokens the caller had already
        // rejected. `generate_stoppable` honours the bool; qwen35's
        // `LmRunner::generate` already forwards it — this path was the one left
        // behind.
        Qwen3Runner::generate_stoppable(self, prompt_ids, n_new, on_token)
    }
    /// Host-driven decode: delegate to the F32 generator's raw-logits path
    /// (`prefill_get_last_logits` seeds the KV cache and returns the last
    /// row). Unavailable in packed (GGUF-quantized) mode.
    fn prefill_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
        let g = self
            .generator
            .as_mut()
            .ok_or_else(|| anyhow!("F32 generator unavailable (packed_weights mode)"))?;
        g.prefill_get_last_logits(prompt_ids)
    }
    fn decode_logits(&mut self, token: u32) -> Result<Vec<f32>> {
        let g = self
            .generator
            .as_mut()
            .ok_or_else(|| anyhow!("F32 generator unavailable (packed_weights mode)"))?;
        g.decode_get_logits(token)
    }
    fn prefill_logits_reusing(
        &mut self,
        prompt: &[u32],
        snap: &rlx_runtime::lm::SessionSnapshot,
        reuse_len: usize,
    ) -> Result<Vec<f32>> {
        let g = self
            .generator
            .as_mut()
            .ok_or_else(|| anyhow!("F32 generator unavailable (packed_weights mode)"))?;
        g.prefill_with_reuse(prompt, snap.kv.clone(), reuse_len)
    }
    fn export_session(&self) -> Option<rlx_runtime::lm::SessionSnapshot> {
        let g = self.generator.as_ref()?;
        let (kv, tokens) = g.export_cache()?;
        Some(rlx_runtime::lm::SessionSnapshot { kv, tokens })
    }
    fn restore_session(&mut self, snap: &rlx_runtime::lm::SessionSnapshot) -> bool {
        match self.generator.as_mut() {
            Some(g) => {
                g.restore_cache(snap.kv.clone(), snap.tokens.clone());
                true
            }
            None => false,
        }
    }

    fn kv_store_stats(&self) -> Option<(usize, usize, usize)> {
        #[cfg(feature = "mmap-kv")]
        {
            Qwen3Runner::kv_store_stats(self)
        }
        #[cfg(not(feature = "mmap-kv"))]
        {
            None
        }
    }
}

/// Read a Qwen3 config out of a GGUF file's metadata, without loading any
/// weights.
///
/// For callers that need to know the model's shape before deciding what to
/// load — a pipeline rank works out which layers are its own from
/// `num_hidden_layers`, and reading the whole checkpoint first is exactly
/// what sharding exists to avoid.
pub fn qwen3_config_from_gguf_path(path: &Path) -> Result<Qwen3Config> {
    let raw = assert_gguf_family(path, GgufModelFamily::Qwen3)?;
    qwen3_cfg_from_gguf(&raw)
}

fn load_gguf_config(
    path: &Path,
    override_src: Option<&Qwen3ConfigSource>,
) -> Result<(Qwen3Config, u64)> {
    let raw = assert_gguf_family(path, GgufModelFamily::Qwen3)?;
    let cfg = match override_src {
        Some(Qwen3ConfigSource::Explicit(c)) => c.clone(),
        Some(Qwen3ConfigSource::JsonFile(p)) => {
            Qwen3Config::from_file(p).with_context(|| format!("reading override config {p:?}"))?
        }
        Some(Qwen3ConfigSource::Embedded) | None => qwen3_cfg_from_gguf(&raw)?,
    };
    Ok((cfg, gguf_f32_bytes_estimate(&raw)))
}

fn load_safetensors_config(
    path: &Path,
    override_src: Option<&Qwen3ConfigSource>,
) -> Result<(Qwen3Config, u64)> {
    let cfg_path = match override_src {
        Some(Qwen3ConfigSource::Explicit(c)) => {
            return Ok((c.clone(), default_st_size_estimate(path)));
        }
        Some(Qwen3ConfigSource::JsonFile(p)) => p.clone(),
        Some(Qwen3ConfigSource::Embedded) => {
            bail!("Qwen3ConfigSource::Embedded only valid for GGUF; pass JsonFile for safetensors")
        }
        // A sharded checkpoint resolves to its directory, which holds the config.
        None if path.is_dir() => path.join("config.json"),
        None => path
            .parent()
            .ok_or_else(|| anyhow!("weights path has no parent dir"))?
            .join("config.json"),
    };
    let cfg = Qwen3Config::from_file(&cfg_path)
        .with_context(|| format!("reading config {cfg_path:?}"))?;
    Ok((cfg, default_st_size_estimate(path)))
}

fn default_st_size_estimate(path: &Path) -> u64 {
    if path.is_dir() {
        // A sharded checkpoint: its shards together.
        return std::fs::read_dir(path)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.path().extension().is_some_and(|x| x == "safetensors"))
            .filter_map(|e| e.metadata().ok())
            .map(|m| m.len())
            .sum();
    }
    std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

fn qwen3_cfg_from_gguf(raw: &GgufFile) -> Result<Qwen3Config> {
    let arch_prefix = raw
        .metadata
        .get("general.architecture")
        .and_then(MetaValue::as_str)
        .unwrap_or("qwen3");
    let get_meta = |k: &str| -> Option<&MetaValue> {
        raw.metadata.get(k).or_else(|| {
            let suffix = k.strip_prefix("qwen3.")?;
            if arch_prefix == "qwen3" {
                None
            } else {
                let arch_key = format!("{arch_prefix}.{suffix}");
                raw.metadata.get(&arch_key)
            }
        })
    };
    let get_u32 = |k: &str| -> Result<u32> {
        get_meta(k)
            .and_then(MetaValue::as_u32)
            .ok_or_else(|| anyhow!("missing GGUF metadata key: {k}"))
    };
    let get_f32 = |k: &str| -> Option<f32> {
        get_meta(k).and_then(|v| match v {
            MetaValue::F32(x) => Some(*x),
            _ => None,
        })
    };
    let get_bool = |k: &str| -> Option<bool> {
        get_meta(k).and_then(|v| match v {
            MetaValue::Bool(b) => Some(*b),
            _ => None,
        })
    };
    // Per-arch tensor-shape conventions:
    //   * Qwen 3 has QK-norm (RMS on Q/K per head before RoPE) and NO
    //     biases on Q/K/V projections.
    //   * Qwen 2 / 2.5 have NO QK-norm and DO ship biases on Q/K/V.
    // Both share `general.architecture = qwen2 | qwen3 | qwen3_moe`
    // when converted by llama.cpp's gguf-py, so we dispatch on the
    // arch tag rather than asking the loader to probe tensor keys.
    let is_qwen2 = arch_prefix == "qwen2";
    let qk_norm_default = !is_qwen2;
    let attention_bias_default = is_qwen2;
    let is_moe = matches!(arch_prefix, "qwen3moe" | "qwen3_moe");

    let hidden_size = get_u32("qwen3.embedding_length")? as usize;
    let num_attention_heads = get_u32("qwen3.attention.head_count")? as usize;
    // GGUFs that omit `<arch>.attention.key_length` must use
    // `hidden_size / num_attention_heads` rather than a hard-coded 128 —
    // Qwen 2.5 0.5B has hidden=896, heads=14, head_dim=64 with no
    // explicit key_length field.
    let head_dim_default = if num_attention_heads > 0 {
        hidden_size.checked_div(num_attention_heads).unwrap_or(128)
    } else {
        128
    };

    // HY-MT / some converters omit `<arch>.vocab_size` — infer from
    // `token_embd.weight` (GGML dims: innermost-first; vocab is the non-hidden
    // axis). Default 151_936 only when neither metadata nor the tensor exists.
    let vocab_size = get_u32("qwen3.vocab_size")
        .ok()
        .map(|v| v as usize)
        .or_else(|| {
            let t = raw.tensors.get("token_embd.weight")?;
            if t.shape.len() != 2 {
                return None;
            }
            let (a, b) = (t.shape[0], t.shape[1]);
            Some(if a == hidden_size {
                b
            } else if b == hidden_size {
                a
            } else {
                a.max(b)
            })
        })
        .unwrap_or(151_936);

    // Dense Hunyuan (HY-MT) matches Qwen3 QK-norm / no attn bias even though
    // the arch tag is not `qwen3`.
    let is_hunyuan_dense = matches!(
        arch_prefix,
        "hunyuan-dense" | "hunyuan_dense" | "hunyuan-v1-dense"
    );
    let qk_norm_default = if is_hunyuan_dense {
        true
    } else {
        qk_norm_default
    };
    let attention_bias_default = if is_hunyuan_dense {
        false
    } else {
        attention_bias_default
    };

    Ok(Qwen3Config {
        vocab_size,
        hidden_size,
        intermediate_size: get_u32("qwen3.feed_forward_length")? as usize,
        num_hidden_layers: get_u32("qwen3.block_count")? as usize,
        num_attention_heads,
        num_key_value_heads: get_u32("qwen3.attention.head_count_kv")? as usize,
        head_dim: get_u32("qwen3.attention.key_length")
            .map(|v| v as usize)
            .unwrap_or(head_dim_default),
        attention_bias: attention_bias_default,
        qk_norm: qk_norm_default,
        max_position_embeddings: get_u32("qwen3.context_length").unwrap_or(40_960) as usize,
        sliding_window: None,
        max_window_layers: 0,
        // Honor an explicit `tie_word_embeddings` key; otherwise infer from the
        // presence of a separate `output.weight` tensor — llama.cpp's own rule.
        // Converters (e.g. Fermion's fermion-fv5 fork for Neutrino-8B) often omit
        // the key, and defaulting to tied would wrongly reuse `token_embd` as the
        // LM head on untied models like Qwen3-8B / Neutrino-8B.
        tie_word_embeddings: get_bool("qwen3.tie_word_embeddings")
            .unwrap_or_else(|| !raw.tensors.contains_key("output.weight")),
        rope_theta: get_f32("qwen3.rope.freq_base").unwrap_or(1_000_000.0) as f64,
        rms_norm_eps: get_f32("qwen3.attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f64,
        use_sliding_window: false,
        hidden_act: "silu".into(),
        // PLAN.md M1 — MoE field parsing for `qwen3-30b-a3b-instruct`
        // and friends. Routing impl + per-layer MoE dispatch still
        // need the shared `rlx-flow::blocks::moe` router (upstream).
        num_experts: if is_moe {
            get_u32("qwen3.expert_count").unwrap_or(0) as usize
        } else {
            0
        },
        num_experts_used: if is_moe {
            get_u32("qwen3.expert_used_count").unwrap_or(0) as usize
        } else {
            0
        },
        expert_ffn_size: get_u32("qwen3.expert_feed_forward_length")
            .map(|v| v as usize)
            .unwrap_or(0),
        shared_expert_ffn_size: get_u32("qwen3.expert_shared_feed_forward_length")
            .map(|v| v as usize)
            .unwrap_or(0),
        expert_weights_scale: get_f32("qwen3.expert_weights_scale").unwrap_or(1.0),
    })
}

#[cfg(test)]
mod builder_api_tests {
    use super::*;

    /// The chainable setter surface is public API, and it is now generated
    /// by `rlx_core::lm_builder_setters!` rather than written out here.
    ///
    /// Two things this pins that a compile does not: that every setter still
    /// exists under its old name and signature, and that the macro writes
    /// each value into the field the builder actually reads. A setter wired
    /// to the wrong field of the right type — `max_seq` into
    /// `max_memory_gb` — compiles, and then the model is built with someone
    /// else's number.
    #[test]
    fn every_setter_still_exists_and_lands_where_build_reads_it() {
        let b = Qwen3Runner::builder()
            .weights("/tmp/does-not-need-to-exist.gguf")
            .config(Qwen3ConfigSource::Embedded)
            .device(Device::Cpu)
            .max_seq(77)
            .max_memory_gb(1.5)
            .stream(false)
            .sample(SampleOpts::greedy())
            .format(WeightFormat::Gguf)
            .precision(Precision::F32)
            .prefer_gguf_quant("Q4_K_M");

        assert_eq!(
            b.common.weights.as_deref(),
            Some(std::path::Path::new("/tmp/does-not-need-to-exist.gguf"))
        );
        assert!(matches!(b.common.config, Some(Qwen3ConfigSource::Embedded)));
        assert_eq!(b.common.device, Some(Device::Cpu));
        assert_eq!(b.common.max_seq, Some(77));
        assert_eq!(b.common.max_memory_gb, Some(1.5));
        assert!(!b.common.stream);
        assert!(b.sample.is_some());
        assert!(matches!(b.format, Some(WeightFormat::Gguf)));
        // Family-specific setters must survive the shared ones.
        assert_eq!(b.prefer_gguf.as_deref(), Some("Q4_K_M"));

        let d = Qwen3Runner::builder();
        assert!(d.common.device.is_none());
        assert!(d.common.max_seq.is_none());
    }
}

#[cfg(test)]
mod auto_metal_env_tests {
    use super::*;

    /// The Metal tuning knobs are process-global `rlx_ir::env` overrides.
    /// Building a Metal runner and then a non-Metal one in the same process used
    /// to leave them on — and `RLX_QWEN3_INPLACE_KV` emits `Op::KvAppend`, which
    /// MLX has no kernel for, so the second runner failed to compile. Scoping
    /// them to Metal is what makes a mixed-device process work.
    #[test]
    fn metal_knobs_do_not_leak_into_other_devices() {
        const KEY: &str = "RLX_QWEN3_TEST_ONLY_KNOB";
        rlx_ir::env::unset(KEY);
        assert!(rlx_ir::env::var(KEY).is_none());

        auto_metal_env(Device::Metal, KEY, true);
        assert_eq!(rlx_ir::env::var(KEY).as_deref(), Some("1"));

        // A CPU/MLX/CUDA runner built afterwards clears it again.
        auto_metal_env(Device::Cpu, KEY, true);
        assert!(rlx_ir::env::var(KEY).is_none(), "knob leaked off Metal");
    }

    /// `applies=false` (e.g. `BAKE_WEIGHTS` under packed weights) is treated the
    /// same as a non-Metal device: turn it back off rather than leaving a stale
    /// override from an earlier unpacked Metal build.
    #[test]
    fn not_applicable_clears_like_another_device() {
        const KEY: &str = "RLX_QWEN3_TEST_ONLY_KNOB2";
        rlx_ir::env::unset(KEY);
        auto_metal_env(Device::Metal, KEY, true);
        assert_eq!(rlx_ir::env::var(KEY).as_deref(), Some("1"));
        auto_metal_env(Device::Metal, KEY, false);
        assert!(rlx_ir::env::var(KEY).is_none());
    }

    /// An override the caller installed is theirs — we never set it, so we never
    /// unset it either.
    #[test]
    fn caller_installed_override_survives() {
        const KEY: &str = "RLX_QWEN3_TEST_ONLY_KNOB3";
        rlx_ir::env::set(KEY, "0");
        auto_metal_env(Device::Metal, KEY, true);
        assert_eq!(
            rlx_ir::env::var(KEY).as_deref(),
            Some("0"),
            "we overwrote it"
        );
        auto_metal_env(Device::Cpu, KEY, true);
        assert_eq!(
            rlx_ir::env::var(KEY).as_deref(),
            Some("0"),
            "we cleared a knob we didn't set"
        );
        rlx_ir::env::unset(KEY);
    }
}
