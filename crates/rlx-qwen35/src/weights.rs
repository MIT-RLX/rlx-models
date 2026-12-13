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

//! Qwen3.5 / Qwen3.6 weight loader.
//!
//! Resolves every per-layer tensor named by `llama.cpp`'s
//! `src/models/qwen35.cpp` (commit referenced in
//! [`super::SOURCE_REF`]) from a `WeightLoader` (today only
//! `GgufLoader` — the unsloth/froggeric files don't ship
//! safetensors). Each tensor is dequantized to `Vec<f32>` and
//! shape-checked against the config.
//!
//! The resulting [`Qwen35Weights`] holds three groups:
//!
//!   - **Embed/output**: `token_embd`, `output_norm`, optional `output`
//!     (tied to embed if missing).
//!   - **Trunk layers** `0..num_main_layers`: each is one of
//!     - [`Qwen35TrunkLayer::Linear`] (gated DeltaNet block) — for
//!       layers where `(i + 1) % full_attention_interval != 0`.
//!     - [`Qwen35TrunkLayer::FullAttn`] (standard attention) — for
//!       layers where `(i + 1) % full_attention_interval == 0`.
//!   - **MTP layers** `num_main_layers..num_hidden_layers`: full
//!     attention plus the NextN-specific `eh_proj` / `enorm` / `hnorm`
//!     / optional `embed_tokens` / `shared_head_*` tensors.
//!
//! This struct is the input the future forward-graph builder consumes;
//! it intentionally doesn't depend on `Graph` / `Session` so it can be
//! unit-tested against a tiny synthesized GGUF.

use crate::config::Qwen35Config;
use crate::prism_hadamard::{FoldCtx, HadamardFold};
use anyhow::{Context, Result, anyhow};
use rlx_core::weight_loader::{GgufLoader, WeightLoader};
use rlx_ir::quant::QuantScheme;

/// Storage variant for matmul weight tensors. The big projections
/// (qkv / gate / ffn / lm_head) dominate the load footprint; the
/// `Packed` variant keeps GGUF K-quant bytes in-place so the graph
/// can emit `Op::DequantMatMul` instead of a full F32 dequant.
///
/// Norm weights, conv kernels, scalar params etc. stay as
/// [`Vec<f32>`] in the layer structs (their footprint is negligible
/// and the `RmsNorm` / `Conv` ops don't have a packed variant).
#[derive(Debug, Clone)]
pub enum MatWeight {
    /// Already dequantized to f32, row-major `[out, in]`. The
    /// builder transposes to `[in, out]` before issuing `MatMul`.
    F32(Vec<f32>),
    /// GGUF-packed K-quant metadata only. The actual bytes are
    /// looked up in the loader at upload time via
    /// [`rlx_core::weight_loader::GgufLoader::tensor_bytes_borrowed`]
    /// — eliminates the per-tensor `Vec<u8>` allocation that
    /// otherwise costs ~16 GB of memcpy on Qwen3.6-27B Q4_K_M.
    ///
    /// `key` is the loader-resolvable name (post-HF↔GGUF mapping);
    /// `shape` is `[out, in]` after the safetensors-style dim
    /// reversal.
    Packed {
        key: String,
        scheme: QuantScheme,
        shape: Vec<usize>,
    },
}

impl MatWeight {
    pub fn len(&self) -> usize {
        match self {
            MatWeight::F32(v) => v.len(),
            MatWeight::Packed { shape, .. } => shape.iter().product(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// `[out, in]` on-disk shape. For the F32 variant the caller is
    /// expected to track this externally (we return an empty Vec).
    pub fn shape(&self) -> &[usize] {
        match self {
            MatWeight::F32(_) => &[],
            MatWeight::Packed { shape, .. } => shape,
        }
    }
    pub fn is_packed(&self) -> bool {
        matches!(self, MatWeight::Packed { .. })
    }
    /// Quantization scheme for the packed variant. `None` for F32.
    pub fn scheme(&self) -> Option<QuantScheme> {
        match self {
            MatWeight::F32(_) => None,
            MatWeight::Packed { scheme, .. } => Some(*scheme),
        }
    }
    /// Loader-resolvable key for the packed variant. `None` for F32.
    pub fn packed_key(&self) -> Option<&str> {
        match self {
            MatWeight::F32(_) => None,
            MatWeight::Packed { key, .. } => Some(key.as_str()),
        }
    }
}

/// One Pestle-factorized projection (`Doses-AI/Pestle-27B-Ternary-GGUF`).
///
/// Pestle replaces a `[in, out]` linear with a *pair* of ternary
/// matrices around a rank-`r` waist plus three per-channel f32 scales:
///
/// ```text
///   y = scale_post ⊙ ( Uᵀ ( scale_mid ⊙ ( Vᵀ ( scale_pre ⊙ x ) ) ) )
/// ```
///
/// Mirrors `build_pestle_mm` in the `mortar.cpp` fork's
/// `src/models/qwen35.cpp`. Note the factorization does **not** reduce
/// parameter count — `in·r + r·out ≈ in·out` at Pestle's ranks. It buys
/// expressivity: a product of two ternary matrices spans far more of the
/// original weight space than one ternary matrix at the same width, which
/// is what lets the 27B hold up at 1.79 nominal bits/weight.
///
/// `u` / `v` are [`MatWeight`] (Q2_0-packed in the shipped file, so they
/// stay packed through `Op::DequantMatMul`); the scales are tiny and
/// stay host-side f32 like the norms.
#[derive(Debug, Clone)]
pub struct PestleFactor {
    /// `[rank, in]` on-disk — the down-projection to the waist.
    pub v: MatWeight,
    /// `[out, rank]` on-disk — the up-projection out of the waist.
    pub u: MatWeight,
    /// `[in]` — applied to the projection input.
    pub scale_pre: Vec<f32>,
    /// `[rank]` — applied at the waist, between `v` and `u`.
    pub scale_mid: Vec<f32>,
    /// `[out]` — applied to the projection output.
    pub scale_post: Vec<f32>,
    /// Waist width. Varies per slot (128 … 3968 in the 27B).
    pub rank: usize,
}

/// A linear projection: either one plain matrix or a Pestle factor pair.
///
/// Pestle checkpoints are *mixed* — the shipped 27B factorizes blocks
/// 0..=62 and keeps block 63 dense BF16 ("matching-parent final decoder
/// block"), so this is decided per layer, not per model.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum Proj {
    Dense(MatWeight),
    Pestle(Box<PestleFactor>),
    /// A dense weight stored in a Hadamard-rotated basis (PrismML
    /// Ternary Bonsai 2). The matrix is used exactly like
    /// [`Self::Dense`], but the *activation* must first get the
    /// matching `prism.hadamard` transform — see [`crate::prism_hadamard`].
    ///
    /// This is a distinct variant rather than a flag on `Dense`
    /// specifically so that [`Self::dense`] can refuse it: the fusion
    /// fast-paths take the raw `[out, in]` buffer and would otherwise
    /// multiply against rotated weights with unrotated activations,
    /// which produces fluent nonsense instead of an error.
    Folded(Box<FoldedProj>),
}

/// A dense weight plus the activation transform it requires.
#[derive(Debug, Clone)]
pub struct FoldedProj {
    pub weight: MatWeight,
    pub fold: HadamardFold,
}

impl Proj {
    /// The matmul weights this projection owns: one for dense, two
    /// (`v`, `u`) for Pestle. Used by the pack/clear/upload predicates —
    /// the per-channel scales are excluded on purpose, since like the
    /// norms they stay resident for HIR rebuilds.
    pub fn mats(&self) -> impl Iterator<Item = &MatWeight> {
        let (a, b) = match self {
            Proj::Dense(m) => (m, None),
            Proj::Folded(f) => (&f.weight, None),
            Proj::Pestle(f) => (&f.v, Some(&f.u)),
        };
        std::iter::once(a).chain(b)
    }

    /// Mutable counterpart of [`Self::mats`].
    pub fn mats_mut(&mut self) -> impl Iterator<Item = &mut MatWeight> {
        let (a, b) = match self {
            Proj::Dense(m) => (m, None),
            Proj::Folded(f) => (&mut f.weight, None),
            Proj::Pestle(f) => (&mut f.v, Some(&mut f.u)),
        };
        std::iter::once(a).chain(b)
    }

    /// The dense matrix, or `None` when this is a Pestle pair. Lets the
    /// fusion fast-paths (which need one contiguous `[out, in]` host
    /// buffer) opt out cleanly.
    pub fn dense(&self) -> Option<&MatWeight> {
        match self {
            Proj::Dense(m) => Some(m),
            // Deliberately None: see `Proj::Folded`.
            Proj::Folded(_) | Proj::Pestle(_) => None,
        }
    }

    pub fn is_pestle(&self) -> bool {
        matches!(self, Proj::Pestle(_))
    }
}

/// Per-layer feed-forward: dense SwiGLU or MoE (routed + gated shared expert).
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum Qwen35LayerFfn {
    Dense { gate: Proj, up: Proj, down: Proj },
    Moe(Qwen35MoeFfn),
}

/// MoE FFN tensors for one decoder layer (trunk or MTP).
#[derive(Debug, Clone)]
pub struct Qwen35MoeFfn {
    /// Router logits: `[n_embd, n_expert]`.
    pub router: MatWeight,
    /// Expert gate projections: GroupedMatMul layout `[n_expert, n_embd, n_ff_exp]`.
    pub gate_exps: MatWeight,
    pub up_exps: MatWeight,
    /// Expert down projections: `[n_expert, n_ff_exp, n_embd]`.
    pub down_exps: MatWeight,
    /// Shared-expert router weight `[n_embd]` (`ffn_gate_inp_shexp`).
    pub shared_router: Vec<f32>,
    pub shared_gate: MatWeight,
    pub shared_up: MatWeight,
    pub shared_down: MatWeight,
}

/// One trunk-layer tensor bundle. Either a gated-DeltaNet "linear
/// attention" block or a standard full-attention block.
#[derive(Debug, Clone)]
pub enum Qwen35TrunkLayer {
    Linear(Qwen35LinearLayer),
    FullAttn(Qwen35FullAttnLayer),
}

/// Gated DeltaNet ("linear attention") trunk layer. Mirrors
/// `qwen35.cpp::load_block_trunk` for the `is_recurrent(il)` branch.
#[derive(Debug, Clone)]
pub struct Qwen35LinearLayer {
    /// `[n_embd]`
    pub attn_norm: Vec<f32>,
    /// `[n_embd]`
    pub attn_post_norm: Vec<f32>,
    /// Fused `[gate, x, k, B, C]`-style projection:
    /// `[n_embd, 2*key_dim + value_dim]` with `key_dim =
    /// ssm_state*group_count`, `value_dim = ssm_state*dt_rank`.
    pub attn_qkv: Proj,
    /// `[n_embd, value_dim]` — z gating projection.
    pub attn_gate: Proj,
    /// Depthwise 1-D conv weights over the fused channels:
    /// `[ssm_conv_kernel, key_dim*2 + value_dim]`. Kept dense —
    /// `Op::Conv` has no packed variant and the conv kernel is
    /// tiny vs the projections.
    pub ssm_conv1d: Vec<f32>,
    /// `[dt_rank]` — delta-t bias.
    pub ssm_dt_bias: Vec<f32>,
    /// `[dt_rank]` — A (no-scan; used directly as scalar gate
    /// multiplier per head).
    pub ssm_a: Vec<f32>,
    /// `[n_embd, dt_rank]` — β projection.
    pub ssm_beta: Proj,
    /// `[n_embd, dt_rank]` — α projection.
    pub ssm_alpha: Proj,
    /// `[ssm_state]` — per-state-row RMS norm gate.
    pub ssm_norm: Vec<f32>,
    /// `[value_dim, n_embd]` — output projection.
    pub ssm_out: Proj,
    pub ffn: Qwen35LayerFfn,
}

/// Standard full-attention trunk layer (interspersed every
/// `full_attention_interval` blocks). Per `qwen35.cpp::load_block_trunk`
/// non-recurrent branch.
#[derive(Debug, Clone)]
pub struct Qwen35FullAttnLayer {
    pub attn_norm: Vec<f32>,
    pub attn_post_norm: Vec<f32>,
    /// `[n_embd, n_embd_head_k * n_head * 2]` — joint Q + gate
    /// projection (Qwen3-Next style).
    pub attn_q_gate: Proj,
    pub attn_k: Proj,
    pub attn_v: Proj,
    pub attn_output: Proj,
    pub attn_q_norm: Vec<f32>,
    pub attn_k_norm: Vec<f32>,
    pub ffn: Qwen35LayerFfn,
}

/// One MTP (NextN) layer. Per `qwen35.cpp::load_block_mtp`.
#[derive(Debug, Clone)]
pub struct Qwen35MtpLayer {
    /// Base full-attention sub-block (shares the same shapes as
    /// [`Qwen35FullAttnLayer`]).
    pub base: Qwen35FullAttnLayer,
    /// `[2*n_embd, n_embd]` — concatenated [e, h] → hidden projection.
    pub eh_proj: MatWeight,
    /// `[n_embd]`
    pub enorm: Vec<f32>,
    /// `[n_embd]`
    pub hnorm: Vec<f32>,
    /// `[n_embd, n_vocab]` — optional; if absent the MTP head reuses
    /// the trunk's `token_embd`.
    pub embed_tokens: Option<MatWeight>,
    /// `[n_embd, n_vocab]` — optional; if absent the MTP head reuses
    /// the trunk's `output` (or tied `token_embd`).
    pub shared_head_head: Option<MatWeight>,
    /// `[n_embd]` — optional; if absent the MTP head reuses
    /// `output_norm`.
    pub shared_head_norm: Option<Vec<f32>>,
}

/// Top-level Qwen3.5 / Qwen3.6 weight bundle.
#[derive(Debug, Clone)]
pub struct Qwen35Weights {
    /// `[n_vocab, n_embd]`. Shared via `Arc` so graph-build clones are
    /// cheap — Bonsai-27B's table is ~4.7 GiB; deep-copying it on every
    /// `weights.clone()` dominated packed CUDA compile wall time.
    ///
    /// `pub(crate)` on purpose. When the table is left packed
    /// ([`Self::token_embd_lazy`]) this is empty, and an empty slice read as
    /// an embedding table is silent zeros — a model that runs and emits
    /// plausible tokens from nothing. Going through [`Self::token_embd`]
    /// turns that into a compile error for new call sites and a panic with a
    /// name for old ones.
    pub(crate) token_embd: std::sync::Arc<[f32]>,
    /// Set when the F32 table was NOT materialized: gather rows on demand
    /// from the packed bytes instead. See [`Self::embed_row_into`].
    pub token_embd_lazy: Option<LazyEmbed>,
    /// `[n_embd]`
    pub output_norm: Vec<f32>,
    /// `[n_vocab, n_embd]` — optional; tied to `token_embd` if absent.
    /// May be packed when loaded via `from_loader_packed`.
    pub output: Option<MatWeight>,
    /// Activation transform the LM head needs, when `output.weight` is
    /// stored in a `prism.hadamard` rotated basis. `None` for every
    /// other checkpoint.
    pub output_fold: Option<HadamardFold>,
    /// Packed K-quant bytes for tied LM head (`token_embd.weight`) when
    /// the GGUF table is quantized. Gather still uses [`Self::token_embd`]
    /// (eager F32); this is only for `DequantMatMul` on the logits path.
    pub token_embd_lm: Option<MatWeight>,
    pub trunk_layers: Vec<Qwen35TrunkLayer>,
    pub mtp_layers: Vec<Qwen35MtpLayer>,
}

/// Source for an embedding table left packed in the GGUF.
///
/// The 27B's table is `[248320, 5120]` — 278 MB packed, 4.74 GiB as F32 — and
/// decode reads exactly one row per token, so materializing it is 4.7 GiB to
/// serve ~20 KB of actual reads.
#[derive(Debug, Clone)]
pub struct LazyEmbed {
    /// GGUF tensor key, resolved against the loader at gather time.
    pub key: String,
    pub dtype: rlx_gguf::GgmlType,
    pub n_vocab: usize,
    pub n_embd: usize,
    /// Applied to each gathered row, for a table stored in a rotated basis.
    pub fold: Option<HadamardFold>,
}

impl Qwen35Weights {
    /// The materialized F32 embedding table.
    ///
    /// Panics under [`Self::token_embd_lazy`] rather than handing back an
    /// empty slice: every caller here indexes it directly, and an empty table
    /// reads as zeros, which is a silently wrong model rather than a failure.
    pub fn token_embd(&self) -> &[f32] {
        assert!(
            self.token_embd_lazy.is_none(),
            "qwen35: token_embd is held packed (lazy embed); gather rows with \
             `embed_row_into` instead of reading the F32 table"
        );
        &self.token_embd
    }

    /// The table as an `Arc`, for callers that need to keep it alive.
    pub fn token_embd_arc(&self) -> std::sync::Arc<[f32]> {
        let _ = self.token_embd();
        self.token_embd.clone()
    }

    /// Replace the materialized table (weight-sharing across runners).
    ///
    /// Clears any lazy source: the two are alternatives, and leaving a stale
    /// one set would make [`Self::token_embd`] panic on a table that is now
    /// perfectly real.
    pub fn set_token_embd(&mut self, t: std::sync::Arc<[f32]>) {
        self.token_embd = t;
        self.token_embd_lazy = None;
    }

    /// Construct from fully materialized parts.
    ///
    /// For adapters that build a Qwen3.5 bundle outside the GGUF loader
    /// (Gepard, FireRedAudio): those always have a dense `token_embd`, so the
    /// lazy source is `None` and [`Self::token_embd`] is always safe on the
    /// result. Exists because the field is `pub(crate)` — an external struct
    /// literal would otherwise be the one way to set up a bundle that reads
    /// as silent zeros.
    pub fn from_dense_parts(
        token_embd: std::sync::Arc<[f32]>,
        output_norm: Vec<f32>,
        output: Option<MatWeight>,
        token_embd_lm: Option<MatWeight>,
        trunk_layers: Vec<Qwen35TrunkLayer>,
        mtp_layers: Vec<Qwen35MtpLayer>,
    ) -> Self {
        Self {
            token_embd,
            token_embd_lazy: None,
            output_norm,
            output,
            output_fold: None,
            token_embd_lm,
            trunk_layers,
            mtp_layers,
        }
    }

    /// Element count of the embedding table, whether or not it is
    /// materialized. For sizing and vocab queries — the callers that only
    /// want `len()` must not trip the dense-only accessor.
    pub fn embd_elems(&self) -> usize {
        match self.token_embd_lazy.as_ref() {
            Some(l) => l.n_vocab * l.n_embd,
            None => self.token_embd.len(),
        }
    }

    /// True when embeddings must be gathered via [`Self::embed_row_into`].
    pub fn embed_is_lazy(&self) -> bool {
        self.token_embd_lazy.is_some()
    }

    /// Gather one embedding row into `out` (`[n_embd]`), dequantizing from the
    /// packed table and restoring the primal basis when the rows are rotated.
    pub fn embed_row_into(
        &self,
        loader: Option<&dyn WeightLoader>,
        id: u32,
        out: &mut [f32],
    ) -> Result<()> {
        let lazy = self
            .token_embd_lazy
            .as_ref()
            .ok_or_else(|| anyhow!("embed_row_into: table is not lazy"))?;
        if out.len() != lazy.n_embd {
            anyhow::bail!(
                "embed_row_into: out len {} != n_embd {}",
                out.len(),
                lazy.n_embd
            );
        }
        if (id as usize) >= lazy.n_vocab {
            out.fill(0.0);
            return Ok(());
        }
        let bytes = loader
            .and_then(|l| l.tensor_bytes_borrowed(&lazy.key))
            .ok_or_else(|| anyhow!("lazy embed: bytes unavailable for {}", lazy.key))?;
        let row_bytes = rlx_gguf::bytes_for_public(lazy.dtype, lazy.n_embd)
            .ok_or_else(|| anyhow!("lazy embed: no block size for {:?}", lazy.dtype))?;
        let off = id as usize * row_bytes;
        let end = off + row_bytes;
        if end > bytes.len() {
            anyhow::bail!(
                "lazy embed: row {id} out of range ({end} > {})",
                bytes.len()
            );
        }
        let row = rlx_gguf::dequant_typed(lazy.dtype, &bytes[off..end], lazy.n_embd, &lazy.key)?;
        out.copy_from_slice(&row);
        if let Some(f) = lazy.fold.as_ref() {
            let w = out.len();
            crate::prism_hadamard::apply_inverse_transform(out, w, f);
        }
        Ok(())
    }
}

impl Qwen35Weights {
    /// LM head width: tied embeddings use the full embedding table
    /// (often wider than `cfg.vocab_size` on Qwen3.5 checkpoints).
    pub fn lm_vocab_size(&self, cfg: &Qwen35Config) -> usize {
        if let Some(l) = self.token_embd_lazy.as_ref() {
            return if l.n_vocab == 0 {
                cfg.vocab_size
            } else {
                l.n_vocab
            };
        }
        if self.token_embd.is_empty() || cfg.hidden_size == 0 {
            return cfg.vocab_size;
        }
        self.token_embd.len() / cfg.hidden_size
    }

    /// True when trunk/MTP projections still hold host F32 mats (vs packed-only).
    pub fn has_dense_f32_projections(&self) -> bool {
        fn mat_dense(m: &MatWeight) -> bool {
            matches!(m, MatWeight::F32(v) if !v.is_empty())
        }
        fn proj_dense(p: &Proj) -> bool {
            p.mats().any(mat_dense)
        }
        fn ffn_dense(ffn: &Qwen35LayerFfn) -> bool {
            match ffn {
                Qwen35LayerFfn::Dense { gate, up, down } => {
                    proj_dense(gate) || proj_dense(up) || proj_dense(down)
                }
                Qwen35LayerFfn::Moe(m) => {
                    mat_dense(&m.router)
                        || mat_dense(&m.gate_exps)
                        || mat_dense(&m.up_exps)
                        || mat_dense(&m.down_exps)
                        || mat_dense(&m.shared_gate)
                        || mat_dense(&m.shared_up)
                        || mat_dense(&m.shared_down)
                }
            }
        }
        fn full_dense(t: &Qwen35FullAttnLayer) -> bool {
            proj_dense(&t.attn_q_gate)
                || proj_dense(&t.attn_k)
                || proj_dense(&t.attn_v)
                || proj_dense(&t.attn_output)
                || ffn_dense(&t.ffn)
        }
        self.trunk_layers.iter().any(|l| match l {
            Qwen35TrunkLayer::Linear(t) => {
                proj_dense(&t.attn_qkv)
                    || proj_dense(&t.attn_gate)
                    || proj_dense(&t.ssm_beta)
                    || proj_dense(&t.ssm_alpha)
                    || proj_dense(&t.ssm_out)
                    || ffn_dense(&t.ffn)
            }
            Qwen35TrunkLayer::FullAttn(t) => full_dense(t),
        }) || self.mtp_layers.iter().any(|m| {
            full_dense(&m.base)
                || mat_dense(&m.eh_proj)
                || m.embed_tokens.as_ref().is_some_and(mat_dense)
                || m.shared_head_head.as_ref().is_some_and(mat_dense)
        }) || self.output.as_ref().is_some_and(mat_dense)
    }

    /// True when any matmul weight is still K-quant packed (`MatWeight::Packed`).
    ///
    /// Packed GGUF loads often keep a few small projections as host F32
    /// (e.g. `ssm_alpha`); those must stay resident for later HIR rebuilds
    /// because GGUF host-release cannot remmap the way safetensors dirs can.
    pub fn has_packed_projections(&self) -> bool {
        fn mat_packed(m: &MatWeight) -> bool {
            m.is_packed()
        }
        fn proj_packed(p: &Proj) -> bool {
            p.mats().any(mat_packed)
        }
        fn ffn_packed(ffn: &Qwen35LayerFfn) -> bool {
            match ffn {
                Qwen35LayerFfn::Dense { gate, up, down } => {
                    proj_packed(gate) || proj_packed(up) || proj_packed(down)
                }
                Qwen35LayerFfn::Moe(m) => {
                    mat_packed(&m.router)
                        || mat_packed(&m.gate_exps)
                        || mat_packed(&m.up_exps)
                        || mat_packed(&m.down_exps)
                        || mat_packed(&m.shared_gate)
                        || mat_packed(&m.shared_up)
                        || mat_packed(&m.shared_down)
                }
            }
        }
        fn full_packed(t: &Qwen35FullAttnLayer) -> bool {
            proj_packed(&t.attn_q_gate)
                || proj_packed(&t.attn_k)
                || proj_packed(&t.attn_v)
                || proj_packed(&t.attn_output)
                || ffn_packed(&t.ffn)
        }
        self.trunk_layers.iter().any(|l| match l {
            Qwen35TrunkLayer::Linear(t) => {
                proj_packed(&t.attn_qkv)
                    || proj_packed(&t.attn_gate)
                    || proj_packed(&t.ssm_beta)
                    || proj_packed(&t.ssm_alpha)
                    || proj_packed(&t.ssm_out)
                    || ffn_packed(&t.ffn)
            }
            Qwen35TrunkLayer::FullAttn(t) => full_packed(t),
        }) || self.mtp_layers.iter().any(|m| {
            full_packed(&m.base)
                || mat_packed(&m.eh_proj)
                || m.embed_tokens.as_ref().is_some_and(mat_packed)
                || m.shared_head_head.as_ref().is_some_and(mat_packed)
        }) || self.output.as_ref().is_some_and(mat_packed)
            || self.token_embd_lm.as_ref().is_some_and(mat_packed)
    }

    /// Empty `MatWeight::F32` shells left after [`Self::clear_dense_f32_projections`].
    pub fn has_cleared_f32_projection_shells(&self) -> bool {
        fn empty_f32(m: &MatWeight) -> bool {
            matches!(m, MatWeight::F32(v) if v.is_empty())
        }
        fn proj_empty(p: &Proj) -> bool {
            p.mats().any(empty_f32)
        }
        fn ffn_empty(ffn: &Qwen35LayerFfn) -> bool {
            match ffn {
                Qwen35LayerFfn::Dense { gate, up, down } => {
                    proj_empty(gate) || proj_empty(up) || proj_empty(down)
                }
                Qwen35LayerFfn::Moe(m) => {
                    empty_f32(&m.router)
                        || empty_f32(&m.gate_exps)
                        || empty_f32(&m.up_exps)
                        || empty_f32(&m.down_exps)
                        || empty_f32(&m.shared_gate)
                        || empty_f32(&m.shared_up)
                        || empty_f32(&m.shared_down)
                }
            }
        }
        fn full_empty(t: &Qwen35FullAttnLayer) -> bool {
            proj_empty(&t.attn_q_gate)
                || proj_empty(&t.attn_k)
                || proj_empty(&t.attn_v)
                || proj_empty(&t.attn_output)
                || ffn_empty(&t.ffn)
        }
        self.trunk_layers.iter().any(|l| match l {
            Qwen35TrunkLayer::Linear(t) => {
                proj_empty(&t.attn_qkv)
                    || proj_empty(&t.attn_gate)
                    || proj_empty(&t.ssm_beta)
                    || proj_empty(&t.ssm_alpha)
                    || proj_empty(&t.ssm_out)
                    || ffn_empty(&t.ffn)
            }
            Qwen35TrunkLayer::FullAttn(t) => full_empty(t),
        }) || self.mtp_layers.iter().any(|m| {
            full_empty(&m.base)
                || empty_f32(&m.eh_proj)
                || m.embed_tokens.as_ref().is_some_and(empty_f32)
                || m.shared_head_head.as_ref().is_some_and(empty_f32)
        }) || self.output.as_ref().is_some_and(empty_f32)
    }

    /// Drop host F32 projection storage after device upload (keeps norms / embd).
    ///
    /// An untied `output` (LM head) stays resident: the host LM head scores
    /// the hidden prefill's last row and samples decode steps, with nothing
    /// reloading the projections in between. A tied head reads `token_embd`,
    /// which is never released either, so both layouts keep one vocab-sized
    /// table on the host.
    pub fn clear_dense_f32_projections(&mut self) {
        self.clear_dense_f32_projections_at_least(0);
    }

    /// [`Self::clear_dense_f32_projections`] for the projections of at least
    /// `min_elems` elements only, so the small ones stay on the host.
    ///
    /// The builder takes a cleared projection for a param with no data (its
    /// shape comes from the config): one already resident on the device, such
    /// as a weight a sharing scope maps from another live executable, can then
    /// be built against again without reloading the checkpoint.
    pub fn clear_dense_f32_projections_at_least(&mut self, min_elems: usize) {
        fn clear_mat(m: &mut MatWeight, min: usize) {
            if let MatWeight::F32(v) = m
                && v.len() >= min
            {
                v.clear();
                v.shrink_to_fit();
            }
        }
        fn clear_proj(p: &mut Proj, min: usize) {
            p.mats_mut().for_each(|m| clear_mat(m, min));
        }
        fn clear_ffn(ffn: &mut Qwen35LayerFfn, min: usize) {
            match ffn {
                Qwen35LayerFfn::Dense { gate, up, down } => {
                    clear_proj(gate, min);
                    clear_proj(up, min);
                    clear_proj(down, min);
                }
                Qwen35LayerFfn::Moe(m) => {
                    clear_mat(&mut m.router, min);
                    clear_mat(&mut m.gate_exps, min);
                    clear_mat(&mut m.up_exps, min);
                    clear_mat(&mut m.down_exps, min);
                    clear_mat(&mut m.shared_gate, min);
                    clear_mat(&mut m.shared_up, min);
                    clear_mat(&mut m.shared_down, min);
                }
            }
        }
        fn clear_full(t: &mut Qwen35FullAttnLayer, min: usize) {
            clear_proj(&mut t.attn_q_gate, min);
            clear_proj(&mut t.attn_k, min);
            clear_proj(&mut t.attn_v, min);
            clear_proj(&mut t.attn_output, min);
            clear_ffn(&mut t.ffn, min);
        }
        for layer in &mut self.trunk_layers {
            match layer {
                Qwen35TrunkLayer::Linear(t) => {
                    clear_proj(&mut t.attn_qkv, min_elems);
                    clear_proj(&mut t.attn_gate, min_elems);
                    clear_proj(&mut t.ssm_beta, min_elems);
                    clear_proj(&mut t.ssm_alpha, min_elems);
                    clear_proj(&mut t.ssm_out, min_elems);
                    clear_ffn(&mut t.ffn, min_elems);
                }
                Qwen35TrunkLayer::FullAttn(t) => clear_full(t, min_elems),
            }
        }
        for m in &mut self.mtp_layers {
            clear_full(&mut m.base, min_elems);
            clear_mat(&mut m.eh_proj, min_elems);
            if let Some(e) = m.embed_tokens.as_mut() {
                clear_mat(e, min_elems);
            }
            if let Some(h) = m.shared_head_head.as_mut() {
                clear_mat(h, min_elems);
            }
        }
    }
}

impl Qwen35Weights {
    /// Resolve every named tensor for a Qwen3.5 file. Drains the
    /// loader's `take()` cache as it goes — the caller should not
    /// expect to read these tensors back out afterwards. Errors on
    /// the first missing required tensor with a precise key + reason.
    ///
    /// All matmul weights are loaded as `MatWeight::F32` (eager
    /// dequant). For ≥14 B GGUFs use [`Self::from_loader_packed`]
    /// to keep K-quant bytes packed in the arena.
    pub fn from_loader(loader: &mut dyn WeightLoader, cfg: &Qwen35Config) -> Result<Self> {
        Self::from_loader_inner(loader, cfg, /*pack*/ None)
    }

    /// Variant of [`Self::from_loader`] that keeps every K-quant
    /// matmul weight packed (Q4_K / Q5_K / Q6_K / Q8_K) so the
    /// builder can emit `Op::DequantMatMul`. Non-K-quant tensors
    /// (F32, F16, BF16, legacy Q4_0/Q5_0/Q8_0) still fall through
    /// to the dequant-to-F32 path.
    ///
    /// Memory savings on Qwen3.6-27B-Q4_K_M: ~65 GB → ~16 GB.
    pub fn from_loader_packed(loader: &mut GgufLoader, cfg: &Qwen35Config) -> Result<Self> {
        loader.keep_bf16(keep_bf16_enabled());
        // Capture the raw pointer first so the &mut borrow that
        // follows doesn't alias it (Rust's borrow checker rejects
        // `&mut loader` and `loader as *mut` in the same call).
        let pack_via = loader as *mut GgufLoader;
        Self::from_loader_inner(loader, cfg, Some(pack_via))
    }

    fn from_loader_inner(
        loader: &mut dyn WeightLoader,
        cfg: &Qwen35Config,
        pack_via: Option<*mut GgufLoader>,
    ) -> Result<Self> {
        let n_layer = cfg.num_hidden_layers;
        let nextn = cfg.nextn_predict_layers;
        if nextn >= n_layer {
            return Err(anyhow!(
                "qwen35: nextn_predict_layers={nextn} must be < num_hidden_layers={n_layer}",
            ));
        }
        let n_main = n_layer - nextn;
        let interval = cfg.full_attention_interval.max(1);

        // PrismML Ternary Bonsai 2 stores its weights in a rotated
        // basis. Read straight off the loader so both the packed and
        // the eager-F32 path see it — a missed rotation does not fail,
        // it just makes the model wrong.
        let hadamard = match loader.gguf_file() {
            Some(raw) => crate::prism_hadamard::PrismHadamard::from_gguf(raw)?,
            None => None,
        };
        if let (Some(h), Some(raw)) = (hadamard.as_ref(), loader.gguf_file()) {
            // `ne[0]` is the input width; GGUF shapes are reversed
            // relative to the `[out, in]` convention used here.
            h.validate_widths(|name| raw.get(name).map(|t| t.shape[0]))?;
        }
        let fold = hadamard
            .clone()
            .map(|h| FoldCtx::new(h, cfg.ssm_time_step_rank, cfg.ssm_group_count));
        let fold = fold.as_ref();

        let token_embd_lm = pack_via.and_then(|p| peek_gguf_packed_mat(p, "token_embd.weight"));

        // Leave the embedding table packed when nothing needs it whole.
        //
        // The 27B's is [248320, 5120]: 278 MB packed, 4.74 GiB as F32, and
        // decode reads ONE row per token.
        //
        // Requires the packed table to be readable (`token_embd_lm`) and the
        // host-gather path to be on, so neither the embedding lookup nor the
        // LM head needs the F32 copy. That covers TIED heads too: both the
        // host head (`lm_head.rs`) and the graph head (`builder.rs`) reach for
        // `token_embd_lm` first and only fall back to the F32 table when it is
        // absent — which this gate rules out. If some path does still want it,
        // `token_embd()` panics rather than handing back zeros.
        let embd_f32_bytes = raw_embd_elems(loader).saturating_mul(4);
        let lazy_embed = match (
            loader.gguf_file().and_then(|f| f.get("token_embd.weight")),
            token_embd_lm.as_ref(),
        ) {
            (Some(t), Some(MatWeight::Packed { key, .. }))
                if crate::flow::host_embed_enabled_for_bytes(embd_f32_bytes)
                    && !rlx_ir::env::flag("RLX_QWEN35_NO_LAZY_EMBED") =>
            {
                Some(LazyEmbed {
                    key: key.clone(),
                    dtype: t.dtype,
                    n_vocab: *t.shape.get(1).unwrap_or(&0),
                    n_embd: cfg.hidden_size,
                    fold: None,
                })
            }
            _ => None,
        };

        // A pipeline stage past the first (`Qwen35RunnerBuilder::pipeline_stage`)
        // takes hidden states, so its GGUF has no embedding table to read.
        let no_embd = loader
            .gguf_file()
            .is_some_and(|f| f.get("token_embd.weight").is_none());
        let mut token_embd_raw = if lazy_embed.is_some() || no_embd {
            Vec::new()
        } else {
            take_f32(loader, "token_embd.weight")?
        };
        // Lazy rows carry the inverse on the gather instead (same transform,
        // applied per row rather than to all 248320 of them at load).
        let mut lazy_embed = lazy_embed;
        if let (Some(l), Some(f)) = (lazy_embed.as_mut(), fold)
            && hadamard
                .as_ref()
                .is_some_and(|h| h.is_inverse("token_embd.weight"))
        {
            l.fold = Some(f.inverse_fold(cfg.hidden_size)?);
        }
        if lazy_embed.is_none()
            && let Some(h) = hadamard.as_ref()
            && h.is_inverse("token_embd.weight")
        {
            // The table's rows are stored rotated. Restore the primal
            // basis once here rather than per lookup in the graph: the
            // butterfly over 248320 rows at load is far cheaper than a
            // [1024, 1024] matmul on every embedded token.
            let f = fold
                .expect("fold context exists whenever the rotation parsed")
                .inverse_fold(cfg.hidden_size)?;
            crate::prism_hadamard::apply_inverse_transform(
                &mut token_embd_raw,
                cfg.hidden_size,
                &f,
            );
        }
        let token_embd = std::sync::Arc::<[f32]>::from(token_embd_raw);
        let output_norm = take_f32(loader, "output_norm.weight")?;
        let output = take_mat(loader, "output.weight", pack_via).ok();
        // The LM head is folded too (it consumes the final hidden state),
        // but it is loaded outside `take_proj`, so resolve its fold here.
        let output_fold = match (fold, output.as_ref()) {
            (Some(f), Some(_)) => f.for_weight("output.weight", cfg.hidden_size)?,
            _ => None,
        };

        let mut trunk_layers = Vec::with_capacity(n_main);
        for il in 0..n_main {
            let is_full_attn = ((il + 1) % interval) == 0;
            if is_full_attn {
                trunk_layers.push(Qwen35TrunkLayer::FullAttn(load_full_attn_layer(
                    loader, il, cfg, pack_via, fold,
                )?));
            } else {
                trunk_layers.push(Qwen35TrunkLayer::Linear(load_linear_layer(
                    loader, il, cfg, pack_via, fold,
                )?));
            }
        }

        let mut mtp_layers = Vec::with_capacity(nextn);
        for il in n_main..n_layer {
            mtp_layers.push(load_mtp_layer(loader, il, cfg, pack_via, fold)?);
        }

        Ok(Self {
            token_embd,
            token_embd_lazy: lazy_embed,
            output_norm,
            output,
            output_fold,
            token_embd_lm,
            trunk_layers,
            mtp_layers,
        })
    }
}

/// `RLX_QWEN35_KEEP_BF16`: keep a GGUF's `BF16` matmul weights packed as
/// bf16 (`QuantScheme::GgufBF16`, through `DequantMatMul` like the block
/// quants) instead of widening them to f32 on the host. Halves the host and
/// device footprint of a BF16 checkpoint — what lets Qwen3.5-0.8B BF16 load
/// in a wasm32 page. Needs a backend with a bf16 `DequantMatMul` (CPU, wgpu).
pub(crate) fn keep_bf16_enabled() -> bool {
    rlx_ir::env::flag("RLX_QWEN35_KEEP_BF16")
}

fn peek_gguf_packed_mat(loader: *mut GgufLoader, key: &str) -> Option<MatWeight> {
    use rlx_gguf::GgmlType;
    use rlx_ir::quant::QuantScheme;
    let g = unsafe { &*loader };
    let t = g.file().get(key)?;
    let scheme = match t.dtype {
        GgmlType::Q4K => QuantScheme::GgufQ4K,
        GgmlType::Q5K => QuantScheme::GgufQ5K,
        GgmlType::Q6K => QuantScheme::GgufQ6K,
        GgmlType::Q8K => QuantScheme::GgufQ8K,
        GgmlType::Q1_0 => QuantScheme::GgufQ1_0,
        GgmlType::Q2_0 => QuantScheme::GgufQ2_0G64,
        // ggml Q2_0 (type 42) is group 64. PrismML Ternary Bonsai 2's PQ2_0 is
        // the same codes at group 128 (as are old type-42 Ternary Bonsai files,
        // which rlx-gguf reads as PQ2_0); PTQ1_0 is base-3 ternary at group 128.
        GgmlType::PQ2_0 => QuantScheme::GgufQ2_0,
        GgmlType::PTQ1_0 => QuantScheme::GgufPtq1_0,
        GgmlType::BF16 if keep_bf16_enabled() => QuantScheme::GgufBF16,
        // The 32-weight block formats: a Q8_0 checkpoint stores the tied
        // head as Q8_0, and widening that to f32 is ~1 GB for a 248k vocab.
        GgmlType::Q8_0 => QuantScheme::GgufQ8_0,
        GgmlType::Q4_0 => QuantScheme::GgufQ4_0,
        GgmlType::Q5_0 => QuantScheme::GgufQ5_0,
        GgmlType::IQ4NL => QuantScheme::GgufIQ4NL,
        GgmlType::IQ4XS => QuantScheme::GgufIQ4XS,
        GgmlType::Q4_1
            if rlx_core::weight_loader::dequant_matmul_supported(QuantScheme::GgufQ4_1) =>
        {
            QuantScheme::GgufQ4_1
        }
        // Deliberately narrower than `rlx_core::weight_loader::
        // ggml_type_to_quant_scheme`: only the schemes this crate's packed
        // LM-head path is tested on.
        _ => return None,
    };
    let mut shape = t.shape.clone();
    shape.reverse();
    Some(MatWeight::Packed {
        key: key.to_string(),
        scheme,
        shape,
    })
}

/// Element count of `token_embd.weight`, without reading it.
fn raw_embd_elems(loader: &dyn WeightLoader) -> usize {
    loader
        .gguf_file()
        .and_then(|f| f.get("token_embd.weight"))
        .map(|t| t.n_elements())
        .unwrap_or(0)
}

fn take_f32(loader: &mut dyn WeightLoader, key: &str) -> Result<Vec<f32>> {
    let (data, _shape) = loader
        .take(key)
        .with_context(|| format!("missing tensor: {key}"))?;
    Ok(data)
}

/// Take a matmul tensor: if `pack_via` is provided, try the packed
/// loader first and only fall back to F32 dequant when the source
/// tensor isn't a K-quant. SAFETY: `pack_via` must point at the
/// same `GgufLoader` instance backing `loader`; the wrapper exists
/// purely to thread the concrete-type method through the dyn-trait
/// API. Constructed by [`Qwen35Weights::from_loader_packed`].
fn take_mat(
    loader: &mut dyn WeightLoader,
    key: &str,
    pack_via: Option<*mut GgufLoader>,
) -> Result<MatWeight> {
    if let Some(p) = pack_via {
        // SAFETY: `p` was derived from the same `&mut GgufLoader`
        // the caller already has exclusive access to via `loader`;
        // we use it only to call `take_packed_metadata`, which
        // doesn't alias with anything else inside this function.
        let g: &mut GgufLoader = unsafe { &mut *p };
        match g.take_packed_metadata(key) {
            Ok(Some((scheme, shape))) => {
                return Ok(MatWeight::Packed {
                    key: key.to_string(),
                    scheme,
                    shape,
                });
            }
            Ok(None) => { /* not a K-quant; fall through to F32 */ }
            Err(_e) => { /* missing or already-taken; F32 will error */ }
        }
    }
    let (data, _shape) = loader
        .take(key)
        .with_context(|| format!("missing tensor: {key}"))?;
    Ok(MatWeight::F32(data))
}

/// Expert 3-D tensors: try packed K-quant first (native GGML layout,
/// expert dimension outermost). F32 fallback permutes to `[E, K, N]`.
/// An expert bank's f32 values in stored order, checked against its GGML
/// shape `[ne0, ne1, n_expert]`.
///
/// A GGUF reports that shape innermost-first; a safetensors checkpoint reports
/// the same bytes row-major, `[n_expert, ne1, ne0]`. Both are accepted — the
/// values are laid out identically, only the shape vector is reversed.
fn take_expert_raw(loader: &mut dyn WeightLoader, key: &str, ggml: [usize; 3]) -> Result<Vec<f32>> {
    let (data, shape) = loader
        .take(key)
        .with_context(|| format!("missing MoE tensor: {key}"))?;
    let row_major = [ggml[2], ggml[1], ggml[0]];
    if shape != ggml && shape != row_major {
        return Err(anyhow!(
            "MoE tensor {key}: shape {shape:?}, expected {ggml:?} (GGML) or {row_major:?} (row-major)"
        ));
    }
    Ok(data)
}

fn take_expert_mat(
    loader: &mut dyn WeightLoader,
    key: &str,
    ggml: [usize; 3],
    pack_via: Option<*mut GgufLoader>,
) -> Result<MatWeight> {
    if let Some(p) = pack_via {
        let g: &mut GgufLoader = unsafe { &mut *p };
        if let Ok(Some((scheme, shape))) = g.take_packed_metadata(key)
            && shape.len() == 3
        {
            let n_expert = shape[2];
            return Ok(MatWeight::Packed {
                key: key.to_string(),
                scheme,
                shape: vec![n_expert, shape[0], shape[1]],
            });
        }
    }
    let data = take_expert_raw(loader, key, ggml)?;
    let permuted = permute_ggml_expert_to_grouped(&data, ggml[0], ggml[1], ggml[2]);
    Ok(MatWeight::F32(permuted))
}

// ── Pestle factorized projections ────────────────────────────────
//
// Slot numbering is fixed by the `mortar.cpp` fork's `load_block_trunk`
// (`src/models/qwen35.cpp`) and is *not* derivable from the tensor
// names, so it is spelled out here:
//
//   linear-attn (gated DeltaNet) blocks   full-attn blocks
//   ───────────────────────────────────   ────────────────────────
//   0  attn_qkv    n_embd → conv_ch       0  attn_q  (q + gate)
//   1  attn_gate   n_embd → value_dim     1  attn_k
//   2  ssm_beta    n_embd → n_v_heads     2  attn_v
//   3  ssm_alpha   n_embd → n_v_heads     3  attn_output
//   4  ssm_out     value_dim → n_embd     (slot 4 unused)
//
//   both: 5 ffn_gate, 6 ffn_up, 7 ffn_down
//
// Slots 2/3 are beta-then-alpha — the reverse of the order the two are
// consumed in `build_layer_linear`. Swapping them silently trains the
// gate on the decay term and yields fluent-but-wrong text, so keep the
// mapping pinned to the fork.

/// Tensor key for one part of a Pestle slot.
fn pestle_key(il: usize, slot: usize, part: &str) -> String {
    format!("blk.{il}.pestle.{slot}.{part}.weight")
}

/// True when layer `il` ships Pestle-factorized projections.
///
/// Probes the same tensor `mortar.cpp` does. Pestle checkpoints are
/// *mixed* — `Pestle-27B-Ternary` factorizes blocks 0..=62 and leaves
/// block 63 dense BF16 — so this is a per-layer question, and the probe
/// is non-destructive (`tensor_bytes_borrowed` doesn't mark taken).
fn layer_is_pestle(loader: &dyn WeightLoader, il: usize) -> bool {
    loader
        .tensor_bytes_borrowed(&pestle_key(il, 0, "v"))
        .is_some()
}

/// Validate a Pestle factor's `[out, in]` dims. Packed mats carry their
/// shape; F32 mats only carry a length, so check what each can offer.
fn check_factor_shape(m: &MatWeight, out: usize, r#in: usize, what: &str) -> Result<()> {
    match m {
        MatWeight::Packed { shape, .. } => {
            if shape.as_slice() != [out, r#in] {
                return Err(anyhow!("{what}: shape {shape:?} != [{out}, {}]", r#in));
            }
        }
        MatWeight::F32(v) => {
            if v.len() != out * r#in {
                return Err(anyhow!(
                    "{what}: len {} != {out} * {} = {}",
                    v.len(),
                    r#in,
                    out * r#in
                ));
            }
        }
    }
    Ok(())
}

/// Load one Pestle slot for layer `il`.
///
/// `in_features` / `out_features` are the dims of the linear this slot
/// replaces. The rank is read off `scale_mid`'s length rather than
/// hardcoded from the fork's table: it varies per slot (128 for the
/// tiny α/β heads up to 3968 for the FFN) and per model, and deriving
/// it means a future Pestle checkpoint with different ranks loads
/// without a code change.
fn take_pestle(
    loader: &mut dyn WeightLoader,
    il: usize,
    slot: usize,
    in_features: usize,
    out_features: usize,
    pack_via: Option<*mut GgufLoader>,
) -> Result<PestleFactor> {
    let scale_pre = take_f32(loader, &pestle_key(il, slot, "scale_pre"))?;
    let scale_mid = take_f32(loader, &pestle_key(il, slot, "scale_mid"))?;
    let scale_post = take_f32(loader, &pestle_key(il, slot, "scale_post"))?;
    let rank = scale_mid.len();
    if scale_pre.len() != in_features || scale_post.len() != out_features {
        return Err(anyhow!(
            "blk.{il}.pestle.{slot}: scales are [pre {}, mid {rank}, post {}], \
             expected [pre {in_features}, mid _, post {out_features}]",
            scale_pre.len(),
            scale_post.len(),
        ));
    }
    let v = take_mat(loader, &pestle_key(il, slot, "v"), pack_via)?;
    let u = take_mat(loader, &pestle_key(il, slot, "u"), pack_via)?;
    check_factor_shape(&v, rank, in_features, &pestle_key(il, slot, "v"))?;
    check_factor_shape(&u, out_features, rank, &pestle_key(il, slot, "u"))?;
    Ok(PestleFactor {
        v,
        u,
        scale_pre,
        scale_mid,
        scale_post,
        rank,
    })
}

/// Load a projection as either a Pestle factor pair (when `pestle`) or
/// the plain `blk.{il}.{dense_suffix}` matrix.
#[allow(clippy::too_many_arguments)]
fn take_proj(
    loader: &mut dyn WeightLoader,
    il: usize,
    pestle: bool,
    slot: usize,
    dense_suffix: &str,
    in_features: usize,
    out_features: usize,
    pack_via: Option<*mut GgufLoader>,
    fold: Option<&FoldCtx>,
) -> Result<Proj> {
    if pestle {
        return Ok(Proj::Pestle(Box::new(take_pestle(
            loader,
            il,
            slot,
            in_features,
            out_features,
            pack_via,
        )?)));
    }
    let key = format!("blk.{il}.{dense_suffix}");
    let weight = take_mat(loader, &key, pack_via)?;
    // The GGUF name built here is the same string `prism.hadamard.
    // weight_names` lists, so the fold lookup cannot drift from the
    // tensor it belongs to.
    match fold.map(|f| f.for_weight(&key, in_features)).transpose()? {
        Some(Some(fold)) => Ok(Proj::Folded(Box::new(FoldedProj { weight, fold }))),
        _ => Ok(Proj::Dense(weight)),
    }
}

fn permute_ggml_expert_to_grouped(data: &[f32], d0: usize, d1: usize, n_expert: usize) -> Vec<f32> {
    let mut out = vec![0f32; data.len()];
    for e in 0..n_expert {
        for i0 in 0..d0 {
            for i1 in 0..d1 {
                let src = i0 + d0 * i1 + d0 * d1 * e;
                let dst = e * (d0 * d1) + i0 * d1 + i1;
                out[dst] = data[src];
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn load_layer_ffn(
    loader: &mut dyn WeightLoader,
    il: usize,
    cfg: &Qwen35Config,
    pestle: bool,
    pack_via: Option<*mut GgufLoader>,
    fold: Option<&FoldCtx>,
) -> Result<Qwen35LayerFfn> {
    if cfg.is_moe() {
        // No Pestle MoE checkpoint exists yet; MoE files are dense-slot.
        return Ok(Qwen35LayerFfn::Moe(load_moe_ffn(
            loader, il, cfg, pack_via,
        )?));
    }
    let n_embd = cfg.hidden_size;
    let n_ff = cfg.intermediate_size;
    Ok(Qwen35LayerFfn::Dense {
        gate: take_proj(
            loader,
            il,
            pestle,
            5,
            "ffn_gate.weight",
            n_embd,
            n_ff,
            pack_via,
            fold,
        )?,
        up: take_proj(
            loader,
            il,
            pestle,
            6,
            "ffn_up.weight",
            n_embd,
            n_ff,
            pack_via,
            fold,
        )?,
        down: take_proj(
            loader,
            il,
            pestle,
            7,
            "ffn_down.weight",
            n_ff,
            n_embd,
            pack_via,
            fold,
        )?,
    })
}

fn load_moe_ffn(
    loader: &mut dyn WeightLoader,
    il: usize,
    cfg: &Qwen35Config,
    pack_via: Option<*mut GgufLoader>,
) -> Result<Qwen35MoeFfn> {
    let p = |suffix: &str| format!("blk.{il}.{suffix}");
    let (n_embd, n_ff, n_expert) = (cfg.hidden_size, cfg.expert_ffn_dim(), cfg.num_experts);
    let router = take_mat(loader, &p("ffn_gate_inp.weight"), pack_via)?;
    let down_exps = take_expert_mat(
        loader,
        &p("ffn_down_exps.weight"),
        [n_ff, n_embd, n_expert],
        pack_via,
    )?;
    let in_out = [n_embd, n_ff, n_expert];
    let (gate_exps, up_exps) = match (
        take_expert_mat(loader, &p("ffn_gate_exps.weight"), in_out, pack_via),
        take_expert_mat(loader, &p("ffn_up_exps.weight"), in_out, pack_via),
    ) {
        (Ok(g), Ok(u)) => (g, u),
        _ => take_fused_gate_up_exps(loader, &p("ffn_gate_up_exps.weight"), cfg)?,
    };
    Ok(Qwen35MoeFfn {
        router,
        gate_exps,
        up_exps,
        down_exps,
        shared_router: take_f32(loader, &p("ffn_gate_inp_shexp.weight"))?,
        shared_gate: take_mat(loader, &p("ffn_gate_shexp.weight"), pack_via)?,
        shared_up: take_mat(loader, &p("ffn_up_shexp.weight"), pack_via)?,
        shared_down: take_mat(loader, &p("ffn_down_shexp.weight"), pack_via)?,
    })
}

/// The fused `ffn_gate_up_exps` bank (HF `mlp.experts.gate_up_proj`), split
/// into the gate and up banks [`take_expert_mat`] would have returned.
///
/// The split has to happen *before* the per-expert permute. In stored order an
/// expert is `[2·n_ff rows][n_embd]` with the gate rows first, so each half is
/// contiguous; after the permute it is `[n_embd][2·n_ff]` and a contiguous
/// half would cut the input dimension instead.
fn take_fused_gate_up_exps(
    loader: &mut dyn WeightLoader,
    key: &str,
    cfg: &Qwen35Config,
) -> Result<(MatWeight, MatWeight)> {
    let (n_embd, n_ff, n_expert) = (cfg.hidden_size, cfg.expert_ffn_dim(), cfg.num_experts);
    let data = take_expert_raw(loader, key, [n_embd, 2 * n_ff, n_expert])?;
    let half = n_ff * n_embd;
    let mut gate = Vec::with_capacity(n_expert * half);
    let mut up = Vec::with_capacity(n_expert * half);
    for slab in data.chunks_exact(2 * half) {
        gate.extend_from_slice(&slab[..half]);
        up.extend_from_slice(&slab[half..]);
    }
    let grouped =
        |d: &[f32]| MatWeight::F32(permute_ggml_expert_to_grouped(d, n_embd, n_ff, n_expert));
    Ok((grouped(&gate), grouped(&up)))
}

fn load_linear_layer(
    loader: &mut dyn WeightLoader,
    il: usize,
    cfg: &Qwen35Config,
    pack_via: Option<*mut GgufLoader>,
    fold: Option<&FoldCtx>,
) -> Result<Qwen35LinearLayer> {
    let p = |suffix: &str| format!("blk.{il}.{suffix}");
    let pestle = layer_is_pestle(loader, il);
    let n_embd = cfg.hidden_size;
    let n_v_heads = cfg.ssm_time_step_rank;
    let key_dim = cfg.ssm_state_size * cfg.ssm_group_count;
    let value_dim = cfg.ssm_state_size * n_v_heads;
    let conv_channels = key_dim * 2 + value_dim;
    Ok(Qwen35LinearLayer {
        attn_norm: take_f32(loader, &p("attn_norm.weight"))?,
        attn_post_norm: take_f32(loader, &p("post_attention_norm.weight"))?,
        attn_qkv: take_proj(
            loader,
            il,
            pestle,
            0,
            "attn_qkv.weight",
            n_embd,
            conv_channels,
            pack_via,
            fold,
        )?,
        attn_gate: take_proj(
            loader,
            il,
            pestle,
            1,
            "attn_gate.weight",
            n_embd,
            value_dim,
            pack_via,
            fold,
        )?,
        ssm_conv1d: take_f32(loader, &p("ssm_conv1d.weight"))?,
        ssm_dt_bias: take_f32(loader, &p("ssm_dt.bias"))?,
        ssm_a: take_f32(loader, &p("ssm_a"))?,
        ssm_beta: take_proj(
            loader,
            il,
            pestle,
            2,
            "ssm_beta.weight",
            n_embd,
            n_v_heads,
            pack_via,
            fold,
        )?,
        ssm_alpha: take_proj(
            loader,
            il,
            pestle,
            3,
            "ssm_alpha.weight",
            n_embd,
            n_v_heads,
            pack_via,
            fold,
        )?,
        ssm_norm: take_f32(loader, &p("ssm_norm.weight"))?,
        ssm_out: take_proj(
            loader,
            il,
            pestle,
            4,
            "ssm_out.weight",
            value_dim,
            n_embd,
            pack_via,
            fold,
        )?,
        ffn: load_layer_ffn(loader, il, cfg, pestle, pack_via, fold)?,
    })
}

fn load_full_attn_layer(
    loader: &mut dyn WeightLoader,
    il: usize,
    cfg: &Qwen35Config,
    pack_via: Option<*mut GgufLoader>,
    fold: Option<&FoldCtx>,
) -> Result<Qwen35FullAttnLayer> {
    let p = |suffix: &str| format!("blk.{il}.{suffix}");
    let pestle = layer_is_pestle(loader, il);
    let n_embd = cfg.hidden_size;
    let head_k = cfg.key_length;
    let q_dim = head_k * cfg.num_attention_heads;
    let kv_dim = head_k * cfg.num_key_value_heads;
    Ok(Qwen35FullAttnLayer {
        attn_norm: take_f32(loader, &p("attn_norm.weight"))?,
        attn_post_norm: take_f32(loader, &p("post_attention_norm.weight"))?,
        // Joint Q + gate: 2× the query width (Qwen3-Next style).
        attn_q_gate: take_proj(
            loader,
            il,
            pestle,
            0,
            "attn_q.weight",
            n_embd,
            q_dim * 2,
            pack_via,
            fold,
        )?,
        attn_k: take_proj(
            loader,
            il,
            pestle,
            1,
            "attn_k.weight",
            n_embd,
            kv_dim,
            pack_via,
            fold,
        )?,
        attn_v: take_proj(
            loader,
            il,
            pestle,
            2,
            "attn_v.weight",
            n_embd,
            cfg.value_length * cfg.num_key_value_heads,
            pack_via,
            fold,
        )?,
        attn_output: take_proj(
            loader,
            il,
            pestle,
            3,
            "attn_output.weight",
            q_dim,
            n_embd,
            pack_via,
            fold,
        )?,
        attn_q_norm: take_f32(loader, &p("attn_q_norm.weight"))?,
        attn_k_norm: take_f32(loader, &p("attn_k_norm.weight"))?,
        ffn: load_layer_ffn(loader, il, cfg, pestle, pack_via, fold)?,
    })
}

fn load_mtp_layer(
    loader: &mut dyn WeightLoader,
    il: usize,
    cfg: &Qwen35Config,
    pack_via: Option<*mut GgufLoader>,
    fold: Option<&FoldCtx>,
) -> Result<Qwen35MtpLayer> {
    // Keep the MTP layer PACKED like every other layer (dequant-at-load to F32
    // here loads ~1.2 GB of vocab-sized embed/head tensors on EVERY run even when
    // MTP is unused — a big memory regression). The MTP head's custom-op lowering
    // can't consume packed weights (`g.mm` on rank-1), so `--mtp --spec-decode
    // --packed` will bail with "matmul requires rank >= 2" — but that path isn't
    // wired for real use, and the normal / verify / prefix-cache paths never build
    // the MTP head, so packed is the right default. (To use MTP, dequant just its
    // matmul weights on demand rather than at load.)
    let base = load_full_attn_layer(loader, il, cfg, pack_via, fold)?;
    let p = |suffix: &str| format!("blk.{il}.nextn.{suffix}");
    let eh_proj = take_mat(loader, &p("eh_proj.weight"), pack_via)?;
    let enorm = take_f32(loader, &p("enorm.weight"))?;
    let hnorm = take_f32(loader, &p("hnorm.weight"))?;
    let embed_tokens = take_mat(loader, &p("embed_tokens.weight"), pack_via).ok();
    let shared_head_head = take_mat(loader, &p("shared_head_head.weight"), pack_via).ok();
    let shared_head_norm = take_f32(loader, &p("shared_head_norm.weight")).ok();
    Ok(Qwen35MtpLayer {
        base,
        eh_proj,
        enorm,
        hnorm,
        embed_tokens,
        shared_head_head,
        shared_head_norm,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// Tiny in-memory `WeightLoader` that hands back a unique
    /// constant-valued vector for each requested key. The shape we
    /// return doesn't matter for this basic test — we only verify
    /// that the right key set was requested and that the resulting
    /// `Qwen35Weights` slots them into the right struct fields.
    struct MockLoader {
        store: HashMap<String, (Vec<f32>, Vec<usize>)>,
    }

    impl WeightLoader for MockLoader {
        fn len(&self) -> usize {
            self.store.len()
        }
        fn take(&mut self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
            self.store
                .remove(key)
                .ok_or_else(|| anyhow!("mock: missing key {key}"))
        }
        fn take_transposed(&mut self, _key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
            unimplemented!("mock loader: not used by qwen35 loader")
        }
        fn remaining_keys(&self) -> Vec<String> {
            self.store.keys().cloned().collect()
        }
    }

    fn populate(store: &mut HashMap<String, (Vec<f32>, Vec<usize>)>, key: &str, marker: f32) {
        store.insert(key.to_string(), (vec![marker], vec![1]));
    }

    fn build_synth_store(cfg: &Qwen35Config) -> HashMap<String, (Vec<f32>, Vec<usize>)> {
        let mut store = HashMap::new();
        populate(&mut store, "token_embd.weight", 1.0);
        populate(&mut store, "output_norm.weight", 2.0);
        // `output.weight` intentionally omitted to exercise the
        // tied-embeddings path.

        let n_main = cfg.num_hidden_layers - cfg.nextn_predict_layers;
        let interval = cfg.full_attention_interval.max(1);

        for il in 0..n_main {
            let is_full_attn = ((il + 1) % interval) == 0;
            let p = |suf: &str| format!("blk.{il}.{suf}");
            if is_full_attn {
                for k in [
                    "attn_norm.weight",
                    "post_attention_norm.weight",
                    "attn_q.weight",
                    "attn_k.weight",
                    "attn_v.weight",
                    "attn_output.weight",
                    "attn_q_norm.weight",
                    "attn_k_norm.weight",
                    "ffn_gate.weight",
                    "ffn_down.weight",
                    "ffn_up.weight",
                ] {
                    populate(&mut store, &p(k), 10.0 + il as f32);
                }
            } else {
                for k in [
                    "attn_norm.weight",
                    "post_attention_norm.weight",
                    "attn_qkv.weight",
                    "attn_gate.weight",
                    "ssm_conv1d.weight",
                    "ssm_dt.bias",
                    "ssm_a",
                    "ssm_beta.weight",
                    "ssm_alpha.weight",
                    "ssm_norm.weight",
                    "ssm_out.weight",
                    "ffn_gate.weight",
                    "ffn_down.weight",
                    "ffn_up.weight",
                ] {
                    populate(&mut store, &p(k), 100.0 + il as f32);
                }
            }
        }

        for il in n_main..cfg.num_hidden_layers {
            let p = |suf: &str| format!("blk.{il}.{suf}");
            for k in [
                "attn_norm.weight",
                "post_attention_norm.weight",
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "attn_q_norm.weight",
                "attn_k_norm.weight",
                "ffn_gate.weight",
                "ffn_down.weight",
                "ffn_up.weight",
                "nextn.eh_proj.weight",
                "nextn.enorm.weight",
                "nextn.hnorm.weight",
            ] {
                populate(&mut store, &p(k), 1000.0 + il as f32);
            }
        }
        store
    }

    fn dummy_cfg() -> Qwen35Config {
        // Mirrors Qwen3.5-0.8B: 25 layers, 1 MTP, full_attn every 4.
        // The synthetic store ignores hidden_size etc., so the
        // loader's shape checks fall back to whatever the GGUF
        // reports (here single-element [1]).
        Qwen35Config {
            vocab_size: 0,
            hidden_size: 1024,
            intermediate_size: 3584,
            num_hidden_layers: 6,
            nextn_predict_layers: 1,
            num_attention_heads: 16,
            num_key_value_heads: 4,
            key_length: 128,
            value_length: 128,
            max_position_embeddings: 40_960,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000_000.0,
            rope_dim_count: 64,
            rope_dim_sections: vec![],
            mrope_interleaved: false,
            rms_norm_offset: false,
            full_attention_interval: 4,
            ssm_conv_kernel: 4,
            ssm_group_count: 16,
            ssm_inner_size: 2048,
            ssm_state_size: 128,
            ssm_time_step_rank: 16,
            tie_word_embeddings: true,
            num_experts: 0,
            num_experts_used: 0,
            expert_ffn_size: 0,
            shared_expert_ffn_size: 0,
            expert_weights_scale: 1.0,
        }
    }

    /// 6-layer trunk (interval=4 → layer 3 is full-attn, others linear) +
    /// 1 MTP layer. Verify each layer is classified correctly and the
    /// MTP block exists with the NextN tensors loaded.
    #[test]
    fn qwen35_weights_loader_classifies_layers_and_loads_mtp() {
        let cfg = dummy_cfg();
        let mut loader = MockLoader {
            store: build_synth_store(&cfg),
        };
        let w = Qwen35Weights::from_loader(&mut loader, &cfg).expect("load qwen35 weights");

        // 5 linear + 1 full-attn trunk (6 main layers, interval=4)
        // = layer 3 (zero-indexed: il=3 → (3+1)%4==0) full-attn,
        // others linear.
        assert_eq!(w.trunk_layers.len(), 5); // num_hidden_layers - nextn = 6 - 1 = 5
        for (i, layer) in w.trunk_layers.iter().enumerate() {
            let want_full = ((i + 1) % 4) == 0;
            match (want_full, layer) {
                (true, Qwen35TrunkLayer::FullAttn(_)) => {}
                (false, Qwen35TrunkLayer::Linear(_)) => {}
                _ => panic!(
                    "layer {i}: want_full={want_full}, got {:?}",
                    std::mem::discriminant(layer)
                ),
            }
        }

        // 1 MTP layer with required tensors loaded; optional
        // shared-head tensors omitted in the synth store → None.
        assert_eq!(w.mtp_layers.len(), 1);
        let mtp = &w.mtp_layers[0];
        // Mock loader returns F32 only (no packed bytes); verify
        // the synth eh_proj came through as MatWeight::F32.
        assert_eq!(mtp.eh_proj.len(), 1);
        assert!(matches!(mtp.eh_proj, MatWeight::F32(_)));
        assert_eq!(mtp.enorm.len(), 1);
        assert_eq!(mtp.hnorm.len(), 1);
        assert!(mtp.embed_tokens.is_none());
        assert!(mtp.shared_head_head.is_none());
        assert!(mtp.shared_head_norm.is_none());

        // Tied LM head: `output.weight` was intentionally omitted
        // from the synth store, so `output` should be None and the
        // caller is expected to fall back to `token_embd`.
        assert!(w.output.is_none());
        assert_eq!(w.token_embd.len(), 1);
        assert_eq!(w.output_norm.len(), 1);
    }

    /// Missing required tensor: error mentions the exact key.
    #[test]
    fn qwen35_weights_loader_reports_missing_tensor_key() {
        let cfg = dummy_cfg();
        let mut store = build_synth_store(&cfg);
        store.remove("blk.2.ssm_conv1d.weight");
        let mut loader = MockLoader { store };
        let err = Qwen35Weights::from_loader(&mut loader, &cfg).expect_err("must error");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("blk.2.ssm_conv1d.weight"),
            "error message must point at the missing key: {msg}"
        );
    }

    fn f32s(m: &MatWeight) -> &[f32] {
        match m {
            MatWeight::F32(d) => d,
            other => panic!("expected f32, got {other:?}"),
        }
    }

    /// An HF Qwen3.5-MoE layer — fused `gate_up_proj`, row-major 3-D shapes,
    /// `model.language_model.*` names — loads to exactly the banks the
    /// llama.cpp layout (separate gate/up, GGML shapes) gives.
    #[test]
    fn hf_fused_expert_banks_load_like_the_gguf_layout() {
        // Expert width != hidden, so a transposed expert matrix cannot pass
        // for the right one.
        let cfg = Qwen35Config {
            expert_ffn_size: 12,
            ..crate::synth::moe_cfg()
        };
        let (d, f, e) = (cfg.hidden_size, cfg.expert_ffn_dim(), cfg.num_experts);
        assert_ne!(d, f);
        // Distinct values everywhere, so any mis-slice changes the result.
        let vals = |n: usize, base: f32| (0..n).map(|i| base + i as f32).collect::<Vec<f32>>();
        let gate = vals(e * f * d, 0.0);
        let up = vals(e * f * d, 1e5);
        let down = vals(e * d * f, 2e5);
        // One expert of the fused bank is its gate rows, then its up rows.
        let fused: Vec<f32> = gate
            .chunks_exact(f * d)
            .zip(up.chunks_exact(f * d))
            .flat_map(|(g, u)| g.iter().chain(u).copied())
            .collect();

        let shared =
            |store: &mut HashMap<String, (Vec<f32>, Vec<usize>)>, prefix: &str, hf: bool| {
                let names: [(&str, &str); 5] = [
                    ("ffn_gate_inp.weight", "mlp.gate.weight"),
                    ("ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight"),
                    (
                        "ffn_gate_shexp.weight",
                        "mlp.shared_expert.gate_proj.weight",
                    ),
                    ("ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight"),
                    (
                        "ffn_down_shexp.weight",
                        "mlp.shared_expert.down_proj.weight",
                    ),
                ];
                for (i, (g, h)) in names.into_iter().enumerate() {
                    let k = if hf { h } else { g };
                    store.insert(format!("{prefix}{k}"), (vec![i as f32], vec![1]));
                }
            };

        let mut gguf = HashMap::new();
        shared(&mut gguf, "blk.0.", false);
        gguf.insert(
            "blk.0.ffn_gate_exps.weight".into(),
            (gate.clone(), vec![d, f, e]),
        );
        gguf.insert(
            "blk.0.ffn_up_exps.weight".into(),
            (up.clone(), vec![d, f, e]),
        );
        gguf.insert(
            "blk.0.ffn_down_exps.weight".into(),
            (down.clone(), vec![f, d, e]),
        );
        let want = load_moe_ffn(&mut MockLoader { store: gguf }, 0, &cfg, None).unwrap();

        let p = "model.language_model.layers.0.";
        let mut hf = HashMap::new();
        shared(&mut hf, p, true);
        hf.insert(
            format!("{p}mlp.experts.gate_up_proj"),
            (fused, vec![e, 2 * f, d]),
        );
        hf.insert(format!("{p}mlp.experts.down_proj"), (down, vec![e, d, f]));
        let mut loader = rlx_core::HfTranslatingLoader::new(MockLoader { store: hf });
        let got = load_moe_ffn(&mut loader, 0, &cfg, None).unwrap();

        assert_eq!(f32s(&got.gate_exps), f32s(&want.gate_exps), "gate bank");
        assert_eq!(f32s(&got.up_exps), f32s(&want.up_exps), "up bank");
        assert_eq!(f32s(&got.down_exps), f32s(&want.down_exps), "down bank");
        assert_eq!(f32s(&got.router), f32s(&want.router));
        assert_eq!(got.shared_router, want.shared_router);
        assert!(
            loader.remaining_keys().is_empty(),
            "every HF tensor is read"
        );
    }

    /// A bank whose shape is neither the GGML nor the row-major form of what
    /// the config says is refused rather than reinterpreted.
    #[test]
    fn a_mis_shaped_expert_bank_is_refused() {
        // Expert width != hidden, so a transposed expert matrix cannot pass
        // for the right one.
        let cfg = Qwen35Config {
            expert_ffn_size: 12,
            ..crate::synth::moe_cfg()
        };
        let (d, f, e) = (cfg.hidden_size, cfg.expert_ffn_dim(), cfg.num_experts);
        assert_ne!(d, f);
        let mut store = HashMap::new();
        store.insert(
            "blk.0.ffn_down_exps.weight".to_string(),
            (vec![0.0; e * d * f], vec![d, f, e]),
        );
        let err = take_expert_raw(
            &mut MockLoader { store },
            "blk.0.ffn_down_exps.weight",
            [f, d, e],
        )
        .expect_err("transposed per-expert matrices must not load");
        assert!(format!("{err:#}").contains("expected"), "{err:#}");
    }
}
