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

//! Shared GGUF helpers for LM runners (architecture checks, path resolution).

use anyhow::{Context, Result, bail};
use rlx_gguf::{GgufFile, MetaValue};
use std::path::{Path, PathBuf};

/// LM families in this workspace that load `.gguf` weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufModelFamily {
    Qwen3,
    Qwen35,
    /// Qwen3-VL / Qwen3-VL-MoE (`qwen3vl` / `qwen3vlmoe`) — LM + mmproj.
    Qwen3Vl,
    Llama32,
    /// Mistral 3+ / Ministral (`mistral3` / `mistral4`) — Llama-shaped via `rlx-mistral`.
    Mistral,
    Gemma,
    /// LiquidAI LFM2.5 text variants (`lfm2` / `lfm` / `lfm25` / `lfm2_5`).
    Lfm,
    /// Thinking Machines Inkling (`inkling` — Unsloth / llama.cpp converters).
    Inkling,
    /// Poolside Laguna MoE (`laguna` — Unsloth / llama.cpp converters).
    Laguna,
}

impl GgufModelFamily {
    pub fn cli_name(self) -> &'static str {
        match self {
            Self::Qwen3 => "rlx-qwen3",
            Self::Qwen35 => "rlx-qwen35",
            Self::Qwen3Vl => "rlx-qwen3-vl",
            Self::Llama32 => "rlx-llama32",
            Self::Mistral => "rlx-mistral",
            Self::Gemma => "rlx-gemma",
            Self::Lfm => "rlx-lfm",
            Self::Inkling => "rlx-inkling",
            Self::Laguna => "rlx-laguna",
        }
    }

    /// Short name this family registers as with `register_cli` in
    /// `rlx_run` (e.g. `"qwen3"`, `"qwen35"`). Used by `auto_runner` to
    /// look up a `ModelRunner` in the registry.
    pub fn runner_name(self) -> &'static str {
        match self {
            Self::Qwen3 => "qwen3",
            Self::Qwen35 => "qwen35",
            Self::Qwen3Vl => "qwen3-vl",
            Self::Llama32 => "llama32",
            Self::Mistral => "mistral",
            Self::Gemma => "gemma",
            Self::Lfm => "lfm",
            Self::Inkling => "inkling",
            Self::Laguna => "laguna",
        }
    }

    pub fn runner_hint(self) -> &'static str {
        match self {
            Self::Qwen3 => "`rlx_models::Qwen3Runner::builder()...build()`",
            Self::Qwen35 => "`rlx_models::Qwen35Runner::builder()...build()`",
            Self::Qwen3Vl => "`rlx_qwen3_vl::Qwen3VlRunner::builder()...build()`",
            Self::Llama32 => "`rlx_models::Llama32Runner::builder()...build()`",
            Self::Mistral => "`rlx_mistral::MistralRunner::builder()...build()`",
            Self::Gemma => "`rlx_models::GemmaRunner::builder()...build()`",
            Self::Lfm => "`rlx_lfm::LfmRunner::builder()...build()`",
            Self::Inkling => "`rlx_inkling::InklingRunner::builder()...build()`",
            Self::Laguna => "`rlx_laguna::LagunaRunner::builder()...build()`",
        }
    }

    fn accepts_arch(self, arch: &str) -> bool {
        match self {
            // Qwen3 family accepts qwen2 (handled via attention_bias +
            // qk_norm flags in qwen3_cfg_from_gguf), plus the qwen3
            // tags. qwen25 / qwen2_5 (Qwen 2.5 / 2.5.1) ship as the
            // `qwen2` arch tag in llama.cpp; we also accept the
            // explicit short tags for safetensors sidecars that name
            // them differently. Used by rlx-omnicoder which delegates
            // here. PLAN.md M4.
            // Also accept qwen3vl* so `Qwen3Runner` can load the LM half of a
            // Qwen3-VL GGUF when composed by `Qwen3VlRunner` (auto_sniff still
            // routes those arches to `Qwen3Vl` via `gguf_family_for_arch`).
            // `hunyuan-dense` (HY-MT1.5) is Qwen3-shaped: GQA + QK-norm +
            // SwiGLU, llama.cpp tensor names. Loaded via `rlx-hy-mt` /
            // `Qwen3Runner` after config mapping.
            Self::Qwen3 => matches!(
                arch,
                "qwen3"
                    | "qwen2"
                    | "qwen25"
                    | "qwen2_5"
                    | "qwen2vl"
                    | "qwen3vl"
                    | "qwen3vlmoe"
                    | "qwen3_vl"
                    | "qwen3-vl"
                    | "hunyuan-dense"
                    | "hunyuan_dense"
                    | "hunyuan-v1-dense"
            ),
            // Qwen3.6 reuses the Qwen3.5 trunk; `Qwen35Config::from_gguf`
            // reads its metadata keys under the `qwen36.*` prefix. Routes
            // through the same runner. PLAN.md M1.
            Self::Qwen35 => matches!(arch, "qwen35" | "qwen35moe" | "qwen36" | "qwen36moe"),
            Self::Qwen3Vl => matches!(arch, "qwen3vl" | "qwen3vlmoe" | "qwen3_vl" | "qwen3-vl"),
            // Llama32 family accepts the Llama-shaped M4 stub archs
            // (`mistral3`/`mistral4`, `phi3`, `granite`, `command-r`/`cohere2`)
            // so the per-family stub wrappers in
            // `crates/rlx-{mistral,phi,granite,cohere}` can delegate
            // through it. The per-arch *quality* deltas (sliding window,
            // attention.scale, parallel_residual, etc.) are PLAN.md M4
            // follow-up — runner will produce SOME output but it may
            // not match the upstream reference yet.
            // Only `llama` is parity-tested today. The other arch
            // stubs need per-arch tensor-name remap + quality deltas;
            // tracked as M4 follow-up. accepts_arch is checked late by
            // the per-family runner — keeping it lenient lets the
            // per-family stub crates delegate here for compile-only
            // quick-check tests, but `auto_runner` only routes plain `llama`.
            Self::Llama32 => matches!(
                arch,
                "llama"
                    | "phi3"
                    | "phi4"
                    | "granite"
                    | "granitemoe"
                    | "granitehybrid"
                    | "command-r"
                    | "cohere2"
                    // Muse Glimmer runs the full arch deltas on the packed
                    // path (`DenseArch::MuseGlimmer`), not a lenient stub.
                    | "muse-glimmer"
            ),
            Self::Mistral => matches!(arch, "mistral3" | "mistral4"),
            // Gemma 3 / 3n / 4 route through the same family — share
            // the V3+ layer style, RoPE base, and 4-norm sandwich
            // wired in `rlx-gemma`. Gemma 4 unified additionally
            // ships `attention_k_eq_v`, split RoPE per layer kind,
            // and per-layer KV shape; all dispatched off the
            // per-layer accessors on `GemmaConfig`.
            Self::Gemma => matches!(
                arch,
                "gemma"
                    | "gemma2"
                    | "gemma3"
                    | "gemma3n"
                    | "gemma4"
                    | "gemma4moe"
                    | "gemma4_unified"
            ),
            Self::Lfm => matches!(arch, "lfm2" | "lfm" | "lfm25" | "lfm2_5"),
            // Unsloth / llama.cpp: `general.architecture = inkling`
            Self::Inkling => matches!(arch, "inkling" | "inkling_mm_model"),
            // Unsloth / llama.cpp: `general.architecture = laguna` (PR #25165)
            Self::Laguna => matches!(arch, "laguna"),
        }
    }
}

/// `general.architecture` string from GGUF metadata, if present.
pub fn gguf_architecture_str(file: &GgufFile) -> Option<&str> {
    file.metadata
        .get("general.architecture")
        .and_then(MetaValue::as_str)
}

/// Rough F32 dequant footprint (every tensor × 4 bytes).
pub fn gguf_f32_bytes_estimate(file: &GgufFile) -> u64 {
    file.tensors
        .values()
        .map(|t| (t.n_elements() as u64) * 4)
        .sum()
}

/// Ensure a GGUF file's `general.architecture` is in `allowed` (call from model runners, not the loader).
pub fn gguf_validate_arch(path: &Path, allowed: &[&str]) -> Result<()> {
    let arch = gguf_architecture_from_path(path)?;
    if allowed.contains(&arch.as_str()) {
        return Ok(());
    }
    bail!(
        "{path:?}: GGUF architecture `{arch}` not in [{}]",
        allowed.join(", ")
    );
}

/// `general.architecture` for a GGUF file on disk.
///
/// Header-only — never slurps the tensor-data segment (safe for 20GB+ Laguna
/// / large K-quant files when callers only need the arch tag).
pub fn gguf_architecture_from_path(path: &Path) -> Result<String> {
    let raw = GgufFile::header_from_path(path)
        .with_context(|| format!("opening GGUF header {path:?}"))?;
    Ok(gguf_architecture_str(&raw).unwrap_or("unknown").to_string())
}

/// User-facing hint when a runner only accepts safetensors but a GGUF path was given.
pub fn gguf_safetensors_only_hint(runner: &str, path: &Path, arch: &str) -> String {
    let mut msg = format!(
        "{runner}: {path:?} is GGUF (architecture `{arch}`); this runner expects safetensors"
    );
    if crate::gguf_config::is_embed_gguf_arch(arch) {
        msg.push_str(". Load embedding GGUF with `rlx-embed` or `RlxEmbed::from_weights`");
    } else if crate::gguf_config::is_flux_gguf_arch(arch) {
        msg.push_str(
            ". Load FLUX denoiser GGUF with `rlx-flux2` (`Flux2Runner::builder().weights(path)`) \
             — e.g. unsloth/FLUX.2-klein-9B-GGUF; VAE/text encoder stay separate safetensors",
        );
    } else if crate::gguf_config::is_dinov2_gguf_arch(arch) {
        msg.push_str(
            ". Load DINOv2 GGUF with `rlx-dinov2` (`DinoV2Runner::builder().weights(path)`)",
        );
    } else if crate::gguf_config::is_sam3_gguf_arch(arch) {
        msg.push_str(". Load SAM3 GGUF with `rlx-sam3` (`Sam3::from_checkpoint_on`)");
    } else if crate::gguf_config::is_sam2_gguf_arch(arch) {
        msg.push_str(". Load SAM2 GGUF with `rlx-sam2`");
    } else if crate::gguf_config::is_sam_gguf_arch(arch) {
        msg.push_str(". Load SAM / MobileSAM GGUF with `rlx-sam`");
    } else if crate::gguf_config::is_vjepa2_gguf_arch(arch) {
        msg.push_str(". Load V-JEPA2 GGUF with `rlx-vjepa2`");
    } else if crate::gguf_config::is_w2v_bert_gguf_arch(arch) {
        msg.push_str(". Load with `rlx-wav2vec2-bert` (sidecar `config.json` still required)");
    } else if let Some(fam) = gguf_family_for_arch(arch) {
        msg.push_str(&format!(
            ". Use `{}` ({}) instead",
            fam.cli_name(),
            fam.runner_hint()
        ));
    } else {
        msg.push_str(". See README Status → Weights for GGUF coverage per family");
    }
    msg
}

/// Map a GGUF architecture tag to the runner family that should load it.
///
/// Delegates to [`crate::model_registry`] (built-ins + any third-party
/// [`crate::model_registry::register_gguf_model`] calls).
pub fn gguf_family_for_arch(arch: &str) -> Option<GgufModelFamily> {
    crate::model_registry::family_for_gguf_arch(arch)
}

/// Open the file and ensure `general.architecture` matches `expected`.
///
/// For [`GgufModelFamily::Laguna`], opens **header-only** (F32 expand and
/// full payload slurp are forbidden for that family). Other families keep
/// the historical full open.
pub fn assert_gguf_family(path: &Path, expected: GgufModelFamily) -> Result<GgufFile> {
    let raw = if expected == GgufModelFamily::Laguna {
        GgufFile::header_from_path(path)
            .with_context(|| format!("opening Laguna GGUF header {path:?}"))?
    } else {
        GgufFile::from_path(path).with_context(|| format!("opening GGUF {path:?}"))?
    };
    assert_gguf_family_of(&raw, path, expected)?;
    Ok(raw)
}

/// [`assert_gguf_family`] against a GGUF that is ALREADY parsed.
///
/// The check itself only reads `general.architecture`, so a caller holding a
/// `GgufFile` (e.g. via `GgufLoader::file()`) should not pay a second parse to
/// run it. `assert_gguf_family` parsing its own copy meant a runner that also
/// built a loader parsed the same file twice — ~0.5s of a 1.45s "loaded GGUF
/// metadata" phase on a 0.5 GB checkpoint, for a string comparison.
pub fn assert_gguf_family_of(raw: &GgufFile, path: &Path, expected: GgufModelFamily) -> Result<()> {
    let arch = gguf_architecture_str(raw).unwrap_or("unknown");
    if expected.accepts_arch(arch) {
        return Ok(());
    }
    if let Some(actual) = gguf_family_for_arch(arch) {
        bail!(
            "{path:?} is a {arch} GGUF (family {actual:?}). Use `{}` or {} instead.",
            actual.cli_name(),
            actual.runner_hint()
        );
    }
    bail!(
        "{path:?} has general.architecture={arch:?}; this runner expects a {} GGUF",
        expected.cli_name()
    );
}

/// Default quant substring when resolving a directory of `.gguf` files (e.g. unsloth layouts).
pub const DEFAULT_GGUF_PREFER_SUBSTR: &str = "Q4_K_M";

/// Options for [`resolve_weights_file_with_options`].
#[derive(Debug, Clone, Default)]
pub struct ResolveWeightsOptions<'a> {
    /// Prefer a `.gguf` whose file name contains this substring (e.g. `Q4_K_M`).
    pub prefer_gguf_substring: Option<&'a str>,
    /// Pick the N-th `.gguf` after sorting paths (0-based).
    pub gguf_index: Option<usize>,
}

impl<'a> ResolveWeightsOptions<'a> {
    pub fn prefer_substring(mut self, sub: &'a str) -> Self {
        self.prefer_gguf_substring = Some(sub);
        self
    }

    pub fn index(mut self, idx: usize) -> Self {
        self.gguf_index = Some(idx);
        self
    }
}

/// Resolve `--weights` to a single file: pass-through for files, or pick one
/// `.gguf` / `model.safetensors` inside a directory.
pub fn resolve_weights_file(path: &Path) -> Result<PathBuf> {
    resolve_weights_file_with_options(path, &ResolveWeightsOptions::default())
}

/// Resolve with optional GGUF file selection inside a directory.
///
/// When `prefer_gguf_substring` is set and no shallow `.gguf` matches (Unsloth /
/// Laguna-style layouts with `UD-Q4_K_M/*.gguf` under the repo root), scans
/// **one level** of child directories. Among matches, prefers `*-00001-of-*.gguf`
/// (first multi-part shard).
pub fn resolve_weights_file_with_options(
    path: &Path,
    opts: &ResolveWeightsOptions<'_>,
) -> Result<PathBuf> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    if !path.is_dir() {
        bail!("weights path not found: {path:?}");
    }
    let mut ggufs = list_gguf_files_in_dir(path)?;
    if let Some(sub) = opts.prefer_gguf_substring {
        let preferred = filter_gguf_by_substring(&ggufs, sub);
        if !preferred.is_empty() {
            ggufs = prefer_first_split_shard(preferred);
        } else {
            let nested = list_gguf_files_in_child_dirs(path, Some(sub))?;
            if !nested.is_empty() {
                ggufs = prefer_first_split_shard(nested);
            }
        }
    }
    match ggufs.len() {
        1 => return Ok(ggufs[0].clone()),
        n if n > 1 => {
            if let Some(idx) = opts.gguf_index {
                return ggufs.get(idx).cloned().ok_or_else(|| {
                    anyhow::anyhow!(
                        "gguf_index={idx} out of range; directory {path:?} has {n} .gguf files"
                    )
                });
            }
            let listing: Vec<String> = ggufs
                .iter()
                .map(|p| format!("  - {}", p.display()))
                .collect();
            bail!(
                "directory {path:?} contains {n} .gguf files; pass the exact file path, \
                 use LoadOpts::map().prefer_q4_k_m() / prefer_substring(\"Q4_K_M\"), \
                 gguf_index(0), or run `rlx-inspect {path:?} --prefer Q4_K_M`:\n{}",
                listing.join("\n")
            );
        }
        _ => {}
    }
    let st = path.join("model.safetensors");
    if st.is_file() {
        return Ok(st);
    }
    let index = path.join("model.safetensors.index.json");
    if index.is_file() {
        return Ok(path.to_path_buf());
    }
    bail!(
        "directory {path:?} has no .gguf file and no model.safetensors \
         (or model.safetensors.index.json); pass a .gguf or .safetensors path"
    );
}

/// Sorted `.gguf` paths in a directory (non-recursive).
pub fn list_gguf_files_in_dir(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut ggufs = Vec::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("reading dir {dir:?}"))? {
        let entry = entry?;
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) == Some("gguf") && p.is_file() {
            ggufs.push(p);
        }
    }
    ggufs.sort();
    Ok(ggufs)
}

fn filter_gguf_by_substring(ggufs: &[PathBuf], sub: &str) -> Vec<PathBuf> {
    ggufs
        .iter()
        .filter(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.contains(sub))
                || p.to_string_lossy().contains(sub)
        })
        .cloned()
        .collect()
}

/// `.gguf` files in immediate child directories of `dir`, optionally filtered by
/// substring in the file name or relative path (Unsloth quant folders).
fn list_gguf_files_in_child_dirs(dir: &Path, prefer: Option<&str>) -> Result<Vec<PathBuf>> {
    let mut ggufs = Vec::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("reading dir {dir:?}"))? {
        let entry = entry?;
        let child = entry.path();
        if !child.is_dir() {
            continue;
        }
        for p in list_gguf_files_in_dir(&child)? {
            if let Some(sub) = prefer {
                let name_ok = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.contains(sub));
                let path_ok = p.to_string_lossy().contains(sub);
                if !(name_ok || path_ok) {
                    continue;
                }
            }
            ggufs.push(p);
        }
    }
    ggufs.sort();
    Ok(ggufs)
}

fn is_first_split_shard_name(name: &str) -> bool {
    name.contains("-00001-of-") || name.contains("-0001-of-")
}

/// If any path looks like a multi-part first shard, keep only those; a single
/// `00001` wins immediately (typical Unsloth 3-way split under one quant dir).
fn prefer_first_split_shard(ggufs: Vec<PathBuf>) -> Vec<PathBuf> {
    let firsts: Vec<PathBuf> = ggufs
        .iter()
        .filter(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(is_first_split_shard_name)
        })
        .cloned()
        .collect();
    if firsts.is_empty() { ggufs } else { firsts }
}

/// `split.count` / `split.no`: llama.cpp's `gguf-split` writes them as `u16`,
/// which [`MetaValue::as_u32`] does not accept.
fn split_u32(v: &MetaValue) -> Option<u32> {
    match v {
        MetaValue::U8(v) => Some(u32::from(*v)),
        MetaValue::U16(v) => Some(u32::from(*v)),
        MetaValue::I16(v) => u32::try_from(*v).ok(),
        other => other.as_u32(),
    }
}

/// Other parts of the same multi-file GGUF split in `path`'s directory (sorted by `split.no`).
///
/// Reads headers only: a shard of a large split is tens of GB.
/// `Model-Q4-00001-of-00003.gguf` → `Model-Q4`; `None` when the name does not
/// follow llama.cpp's `-NNNNN-of-NNNNN.gguf` split naming.
fn split_stem(path: &Path) -> Option<&str> {
    let name = path.file_name()?.to_str()?.strip_suffix(".gguf")?;
    let (head, count) = name.rsplit_once("-of-")?;
    let (stem, no) = head.rsplit_once('-')?;
    let digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    (digits(no) && digits(count)).then_some(stem)
}

pub fn gguf_split_siblings(path: &Path) -> Result<Option<Vec<PathBuf>>> {
    let raw = GgufFile::header_from_path(path).with_context(|| format!("opening GGUF {path:?}"))?;
    let count = raw
        .metadata
        .get("split.count")
        .and_then(split_u32)
        .unwrap_or(1);
    if count <= 1 {
        return Ok(None);
    }
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    // Two split sets in one directory (two quants of one model, say) share
    // `split.count`; only the file stem tells them apart. And `path` goes
    // first, so it keeps its own `split.no` through the dedup below.
    let stem = split_stem(path);
    let mut candidates = vec![path.to_path_buf()];
    candidates.extend(
        list_gguf_files_in_dir(dir)?
            .into_iter()
            .filter(|c| c.file_name() != path.file_name())
            .filter(|c| stem.is_none() || split_stem(c) == stem),
    );
    let mut parts: Vec<(u32, PathBuf)> = Vec::new();
    for candidate in candidates {
        let other = GgufFile::header_from_path(&candidate)
            .with_context(|| format!("opening split candidate {candidate:?}"))?;
        let other_count = other
            .metadata
            .get("split.count")
            .and_then(split_u32)
            .unwrap_or(1);
        if other_count != count {
            continue;
        }
        let no = other
            .metadata
            .get("split.no")
            .and_then(split_u32)
            .unwrap_or(0);
        parts.push((no, candidate));
    }
    parts.sort_by_key(|(no, _)| *no);
    parts.dedup_by_key(|(no, _)| *no);
    Ok(Some(parts.into_iter().map(|(_, p)| p).collect()))
}

/// Open a GGUF file, merging multi-part splits when all siblings are present in the directory.
/// True when the low-footprint compile/load mode is requested via
/// `RLX_LOW_MEM_COMPILE`. In this mode large GGUFs are `mmap`-ed instead
/// of slurped, weights are stream-uploaded and dropped, and redundant
/// F32 param copies are elided — trading a little speed for a much lower
/// peak RSS (targets constrained machines / iOS-class RAM).
pub fn low_mem_compile() -> bool {
    matches!(
        rlx_ir::env::var_result("RLX_LOW_MEM_COMPILE")
            .ok()
            .as_deref(),
        Some("1") | Some("true") | Some("on") | Some("yes")
    )
}

/// Opt-in Laguna quant→F32 expand. **Off by default.**
///
/// Set `RLX_LAGUNA_ALLOW_F32_EXPAND` to `1` / `true` / `on` / `yes`, or pass
/// `rlx-laguna --allow-f32-expand`. Prefer packed mmap; use `--weights` sniff
/// for the per-file `F32-expand≈` estimate before draining.
pub fn laguna_allow_f32_expand() -> bool {
    matches!(
        rlx_ir::env::var_result("RLX_LAGUNA_ALLOW_F32_EXPAND")
            .ok()
            .as_deref(),
        Some("1") | Some("true") | Some("on") | Some("yes")
    )
}

pub fn load_gguf_file(path: &Path) -> Result<GgufFile> {
    // Laguna: never Owned-slurp Q4/IQ payloads into RSS. Always mmap (or
    // header-only for split discovery). F32 expand is separately forbidden
    // in `GgufLoader::take`.
    let header = GgufFile::header_from_path(path)
        .with_context(|| format!("opening GGUF header {path:?}"))?;
    let arch = gguf_architecture_str(&header).unwrap_or("unknown");

    // Always mmap the data segment (paged on demand, reclaimable) instead of
    // slurping the whole multi-GB payload into RSS — the file bytes then back
    // `tensor_bytes_borrowed` zero-copy and never count as resident anon memory.
    // Laguna *requires* mmap (F32 expand / full slurp forbidden); every other
    // arch prefers it and falls back to an owned read only when the platform
    // can't mmap. Multi-part splits fall through to the owned merge path below
    // (mmap is single-file); `low_mem_compile()` no longer gates this — mmap is
    // now the default everywhere.
    let raw = match GgufFile::from_path_mmap(path) {
        Ok(f) => f,
        Err(e) if arch == "laguna" => {
            bail!(
                "Laguna GGUF must be mmap'd (F32 expand / full RSS slurp forbidden): \
                 {path:?}: {e:#}"
            );
        }
        Err(_e) => GgufFile::from_path(path).with_context(|| format!("opening GGUF {path:?}"))?,
    };
    let count = raw
        .metadata
        .get("split.count")
        .and_then(split_u32)
        .unwrap_or(1);
    if count <= 1 {
        return Ok(raw);
    }
    if arch == "laguna" {
        bail!(
            "Laguna multi-part GGUF merge into an owned buffer is FORBIDDEN \
             ({path:?} is split.count={count}): that would RSS-slurp Q4 payloads. \
             Use a single-file quant (e.g. XS Q4_K_M) or a future per-shard mmap packed path."
        );
    }
    let siblings = gguf_split_siblings(path)?;
    match siblings {
        Some(parts) if parts.len() as u32 == count => {
            eprintln!(
                "[rlx-core] merging {count} GGUF split parts from {:?}",
                path.parent().unwrap_or(path)
            );
            GgufFile::from_split_paths(&parts)
        }
        _ => {
            let hint = gguf_split_hint(path)?.unwrap_or_else(|| {
                format!("{path:?} is a split GGUF but sibling parts are missing")
            });
            bail!("{hint}");
        }
    }
}

/// List the fused delta-net projections of newer llama.cpp Qwen3.5
/// conversions under the names of the older ones.
///
/// Such files store `attn_qkv_gate` (the q/k/v rows, then the gate's) and
/// `ssm_beta_alpha` (beta, then alpha) as one tensor each. GGUF rows are
/// contiguous and quantized on their own, so each part is a slice of the
/// stored bytes: the index gets two entries in place of one and no data
/// moves. Files with the separate tensors are left alone.
pub fn split_fused_delta_net(file: &mut GgufFile) {
    let Some(arch) = gguf_architecture_str(file) else {
        return;
    };
    let dim = |key: &str| {
        file.metadata
            .get(&format!("{arch}.{key}"))
            .and_then(MetaValue::as_u32)
            .map(|v| v as usize)
    };
    // Width of the values, and so of the gate.
    let value = dim("ssm.state_size")
        .zip(dim("ssm.time_step_rank"))
        .map(|(n, heads)| n * heads);
    let fused: Vec<(String, [String; 2])> = file
        .tensors
        .keys()
        .filter_map(|name| {
            let parts =
                |stem: &str, a: &str, b: &str| [format!("{stem}.{a}"), format!("{stem}.{b}")];
            if let Some(stem) = name.strip_suffix(".attn_qkv_gate.weight") {
                Some((
                    name.clone(),
                    parts(stem, "attn_qkv.weight", "attn_gate.weight"),
                ))
            } else {
                let stem = name.strip_suffix(".ssm_beta_alpha.weight")?;
                Some((
                    name.clone(),
                    parts(stem, "ssm_beta.weight", "ssm_alpha.weight"),
                ))
            }
        })
        .collect();
    for (name, [first, second]) in fused {
        let t = &file.tensors[&name];
        let (Some(&cols), Some(&rows)) = (t.shape.first(), t.shape.get(1)) else {
            continue;
        };
        let head = if name.ends_with(".ssm_beta_alpha.weight") {
            rows / 2
        } else {
            match value {
                Some(v) if v < rows => rows - v,
                _ => continue,
            }
        };
        let Some(bytes) = rlx_gguf::bytes_for_public(t.dtype, head * cols) else {
            continue;
        };
        let part = |name: &str, rows: usize, skip: usize| {
            let mut p = t.clone();
            p.name = name.to_string();
            p.shape[1] = rows;
            p.offset += skip as u64;
            p
        };
        let parts = [part(&first, head, 0), part(&second, rows - head, bytes)];
        file.tensors.remove(&name);
        for p in parts {
            file.tensors.insert(p.name.clone(), p);
        }
    }
}

/// If the file is a multi-part GGUF split, return an error hint when merge is not possible.
pub fn gguf_split_hint(path: &Path) -> Result<Option<String>> {
    let raw = GgufFile::header_from_path(path).with_context(|| format!("opening GGUF {path:?}"))?;
    let count = raw
        .metadata
        .get("split.count")
        .and_then(split_u32)
        .unwrap_or(1);
    if count <= 1 {
        return Ok(None);
    }
    let no = raw
        .metadata
        .get("split.no")
        .and_then(split_u32)
        .unwrap_or(0);
    let mut msg = format!(
        "{path:?} is part {no} of a {count}-file GGUF split; \
         place all parts in the same directory (auto-merge) or use a single-file quant"
    );
    if let Some(siblings) = gguf_split_siblings(path)? {
        msg.push_str("\nSplit parts in this directory:");
        for (i, p) in siblings.iter().enumerate() {
            msg.push_str(&format!("\n  [{i}] {}", p.display()));
        }
    }
    Ok(Some(msg))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The parts of a fused tensor read exactly like separate tensors, dense
    /// and packed.
    #[test]
    fn fused_delta_net_tensors_read_as_their_parts() {
        use crate::weight_loader::{GgufLoader, WeightLoader};
        use rlx_gguf::GgmlType;
        let (cols, value, qkv) = (32usize, 8usize, 16usize);
        let mut w = rlx_gguf::GgufWriter::new();
        w.set_arch("qwen35");
        w.set_meta("qwen35.ssm.state_size", MetaValue::U32(4));
        w.set_meta("qwen35.ssm.time_step_rank", MetaValue::U32(2));
        let ramp: Vec<f32> = (0..(qkv + value) * cols).map(|i| i as f32).collect();
        let raw = ramp.iter().flat_map(|v| v.to_le_bytes()).collect();
        w.add_tensor_bytes(
            "blk.0.attn_qkv_gate.weight",
            vec![cols, qkv + value],
            GgmlType::F32,
            raw,
        )
        .unwrap();
        // Q8_0: one 34-byte block per 32-wide row.
        let packed: Vec<u8> = (0..4 * 34).map(|i| i as u8).collect();
        w.add_tensor_bytes(
            "blk.0.ssm_beta_alpha.weight",
            vec![cols, 4],
            GgmlType::Q8_0,
            packed.clone(),
        )
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fused.gguf");
        w.write_to_path(&path).unwrap();
        let mut l = GgufLoader::from_file(path.to_str().unwrap()).unwrap();
        let mut keys = l.remaining_keys();
        keys.sort();
        assert_eq!(
            keys,
            [
                "blk.0.attn_gate.weight",
                "blk.0.attn_qkv.weight",
                "blk.0.ssm_alpha.weight",
                "blk.0.ssm_beta.weight"
            ]
        );
        assert_eq!(
            l.take("blk.0.attn_qkv.weight").unwrap().0,
            ramp[..qkv * cols]
        );
        assert_eq!(
            l.take("blk.0.attn_gate.weight").unwrap().0,
            ramp[qkv * cols..]
        );
        let bytes = |k: &str| l.tensor_bytes_borrowed(k).unwrap().to_vec();
        assert_eq!(bytes("blk.0.ssm_beta.weight"), packed[..2 * 34]);
        assert_eq!(bytes("blk.0.ssm_alpha.weight"), packed[2 * 34..]);
    }

    #[test]
    fn split_stem_follows_llama_cpp_naming() {
        let s = |n: &str| split_stem(Path::new(n)).map(str::to_string);
        assert_eq!(
            s("/w/M-2.6bpw-00001-of-00002.gguf").as_deref(),
            Some("M-2.6bpw")
        );
        assert_eq!(s("M-00002-of-00012.gguf").as_deref(), Some("M"));
        assert_eq!(s("M-Q4_K_M.gguf"), None);
        assert_eq!(s("M-1-of-2.gguf"), None);
    }

    /// Two quants of one model split into one directory share `split.count`.
    /// Each shard must resolve to its own set — the lookup used to keep the
    /// first file of each `split.no` in directory order, so opening one quant
    /// silently loaded the other.
    #[test]
    fn split_siblings_keep_two_quants_in_one_directory_apart() {
        let dir = tempfile::tempdir().unwrap();
        for quant in ["A-2.6bpw", "A-3.5bpw"] {
            for no in 0..2u16 {
                let mut w = rlx_gguf::GgufWriter::new();
                w.set_arch("qwen4exp");
                w.set_meta("split.no", MetaValue::U16(no));
                w.set_meta("split.count", MetaValue::U16(2));
                w.write_to_path(
                    dir.path()
                        .join(format!("{quant}-0000{}-of-00002.gguf", no + 1)),
                )
                .unwrap();
            }
        }
        for quant in ["A-2.6bpw", "A-3.5bpw"] {
            let first = dir.path().join(format!("{quant}-00001-of-00002.gguf"));
            let parts = gguf_split_siblings(&first).unwrap().unwrap();
            let names: Vec<_> = parts
                .iter()
                .map(|p| p.file_name().unwrap().to_str().unwrap().to_string())
                .collect();
            assert_eq!(
                names,
                [
                    format!("{quant}-00001-of-00002.gguf"),
                    format!("{quant}-00002-of-00002.gguf")
                ]
            );
        }
    }

    #[test]
    fn embed_arch_list_includes_bert_and_nomic() {
        assert!(crate::gguf_config::is_embed_gguf_arch("bert"));
        assert!(crate::gguf_config::is_embed_gguf_arch("nomic-bert"));
        assert!(!crate::gguf_config::is_embed_gguf_arch("sam3"));
    }

    #[test]
    fn vision_arch_tags() {
        assert!(crate::gguf_config::is_sam3_gguf_arch("sam3"));
        assert!(crate::gguf_config::is_dinov2_gguf_arch("dinov2"));
        assert!(crate::gguf_config::is_sam_gguf_arch("mobile-sam"));
        assert!(crate::gguf_config::is_w2v_bert_gguf_arch("wav2vec2"));
        assert!(!crate::gguf_config::is_sam3_gguf_arch("dinov2"));
    }

    #[test]
    fn gguf_validate_arch_accepts_and_rejects() {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(&rlx_gguf::GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        let write_string = |buf: &mut Vec<u8>, k: &str, v: &str| {
            buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
            buf.extend_from_slice(k.as_bytes());
            buf.extend_from_slice(&8u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            buf.extend_from_slice(v.as_bytes());
        };
        write_string(&mut buf, "general.architecture", "dinov2");
        let write_tensor = |buf: &mut Vec<u8>, name: &str, shape: &[usize], off: u64| {
            buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
            buf.extend_from_slice(name.as_bytes());
            buf.extend_from_slice(&(shape.len() as u32).to_le_bytes());
            for &d in shape {
                buf.extend_from_slice(&(d as u64).to_le_bytes());
            }
            buf.extend_from_slice(&(rlx_gguf::GgmlType::F32 as u32).to_le_bytes());
            buf.extend_from_slice(&off.to_le_bytes());
        };
        write_tensor(&mut buf, "w", &[4], 0);
        while !buf
            .len()
            .is_multiple_of(rlx_gguf::DEFAULT_ALIGNMENT as usize)
        {
            buf.push(0);
        }
        for _ in 0..4 {
            buf.extend_from_slice(&1.0f32.to_le_bytes());
        }
        let path = std::env::temp_dir().join("rlx_gguf_validate_arch_test.gguf");
        std::fs::write(&path, &buf).unwrap();
        gguf_validate_arch(&path, crate::gguf_config::DINOV2_GGUF_ARCHES).expect("dinov2 ok");
        let err = gguf_validate_arch(&path, crate::gguf_config::SAM3_GGUF_ARCHES)
            .expect_err("wrong family");
        assert!(format!("{err:#}").contains("dinov2"));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn family_for_arch_maps_known_tags() {
        assert_eq!(
            gguf_family_for_arch("qwen35"),
            Some(GgufModelFamily::Qwen35)
        );
        assert_eq!(
            gguf_family_for_arch("qwen35moe"),
            Some(GgufModelFamily::Qwen35)
        );
        assert_eq!(
            gguf_family_for_arch("qwen36"),
            Some(GgufModelFamily::Qwen35)
        );
        assert_eq!(
            gguf_family_for_arch("qwen36moe"),
            Some(GgufModelFamily::Qwen35)
        );
        assert_eq!(
            gguf_family_for_arch("llama"),
            Some(GgufModelFamily::Llama32)
        );
        assert_eq!(gguf_family_for_arch("gemma"), Some(GgufModelFamily::Gemma));
        assert_eq!(gguf_family_for_arch("gemma2"), Some(GgufModelFamily::Gemma));
        assert_eq!(gguf_family_for_arch("gemma3"), Some(GgufModelFamily::Gemma));
        assert_eq!(
            gguf_family_for_arch("gemma3n"),
            Some(GgufModelFamily::Gemma)
        );
        assert_eq!(gguf_family_for_arch("gemma4"), Some(GgufModelFamily::Gemma));
        assert_eq!(
            gguf_family_for_arch("gemma4moe"),
            Some(GgufModelFamily::Gemma)
        );
        assert_eq!(
            gguf_family_for_arch("gemma4_unified"),
            Some(GgufModelFamily::Gemma)
        );
        assert_eq!(
            gguf_family_for_arch("inkling"),
            Some(GgufModelFamily::Inkling)
        );
        assert_eq!(
            gguf_family_for_arch("laguna"),
            Some(GgufModelFamily::Laguna)
        );
        assert!(gguf_family_for_arch("clip").is_none());
    }

    #[test]
    fn gemma_family_accepts_gemma4_variants() {
        let fam = GgufModelFamily::Gemma;
        assert!(fam.accepts_arch("gemma"));
        assert!(fam.accepts_arch("gemma2"));
        assert!(fam.accepts_arch("gemma3"));
        assert!(fam.accepts_arch("gemma3n"));
        assert!(fam.accepts_arch("gemma4"));
        assert!(fam.accepts_arch("gemma4moe"));
        assert!(fam.accepts_arch("gemma4_unified"));
        assert!(!fam.accepts_arch("llama"));
        assert!(!fam.accepts_arch("qwen3"));
    }

    #[test]
    fn resolve_nested_unsloth_prefer_first_shard() {
        let root = std::env::temp_dir().join(format!(
            "rlx-gguf-nested-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let quant = root.join("UD-Q4_K_M");
        std::fs::create_dir_all(&quant).unwrap();
        // Top-level IQ (should be ignored when preferring Q4_K_M).
        std::fs::write(root.join("Laguna-S-2.1-UD-IQ1_M.gguf"), b"GGUF").unwrap();
        let shard1 = quant.join("Laguna-S-2.1-UD-Q4_K_M-00001-of-00003.gguf");
        let shard2 = quant.join("Laguna-S-2.1-UD-Q4_K_M-00002-of-00003.gguf");
        let shard3 = quant.join("Laguna-S-2.1-UD-Q4_K_M-00003-of-00003.gguf");
        for p in [&shard1, &shard2, &shard3] {
            std::fs::write(p, b"GGUF").unwrap();
        }
        let got = resolve_weights_file_with_options(
            &root,
            &ResolveWeightsOptions::default().prefer_substring("Q4_K_M"),
        )
        .expect("resolve nested");
        assert_eq!(got, shard1);
        let _ = std::fs::remove_dir_all(&root);
    }
}
