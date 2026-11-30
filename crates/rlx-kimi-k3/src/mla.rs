// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: GPL-3.0-only
//
//! Kimi-K3 Multi-head Latent Attention (MLA), **NoPE** variant.
//!
//! DeepSeek-style low-rank Q/KV compression, but with `mla_use_nope = true`:
//! there is **no rotary embedding** — the `qk_rope_head_dim` slice is carried
//! through unrotated. A sigmoid **output gate** (`mla_use_output_gate`) scales the
//! attention output before `o_proj`. Value is zero-padded to `qk_head_dim` for the
//! fused attention op, then sliced back to `v_head_dim` (matching HF's flash path).

use crate::common::{linear, reg, scalar_const, sigmoid, tap};
use anyhow::{Context, Result};
use rlx_ir::hir::{HirMut, HirNodeId};
use rlx_ir::op::{MaskKind, Op, PadMode, ScatterNdReduction};
use rlx_ir::{DType, HirGraphExt, Shape};
use std::collections::HashMap;

type Params = HashMap<String, Vec<f32>>;

#[derive(Debug, Clone, Copy)]
pub struct MlaDims {
    pub hidden: usize,
    pub num_heads: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub eps: f32,
    pub batch: usize,
    pub seq: usize,
}

impl MlaDims {
    pub fn qk(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }
}

/// Use the asymmetric-V attention op (`attention_kind_vdim`) instead of
/// zero-padding V up to `qk_head_dim`. Default ON; `RLX_MLA_VDIM=0` falls back
/// to the pad path (for backends whose attention kernel doesn't yet implement
/// `v_head_dim != head_dim`). The vdim path also shrinks the V KV-cache
/// (`v_head_dim` vs `qk_head_dim`).
/// Whether the V cache is stored at `v_head_dim` rather than `qk` width.
///
/// Public because it changes an externally visible shape: a caller threading
/// its own KV cache has to allocate `num_heads * v_head_dim` for V when this is
/// on and `num_heads * qk()` when it is off. `decode_full`'s harness sized both
/// caches at `qk` width and so could not build its decode graph at all.
pub fn mla_vdim() -> bool {
    // Graphs built for training / activation dumps take the zero-padded V path:
    // same value, and rlx-autodiff has no backward for asymmetric-V attention.
    // Decode graphs (the KV-cache shape this switch governs) are never canonical.
    if crate::common::canonical_params() {
        return false;
    }
    rlx_ir::env::var_result("RLX_MLA_VDIM")
        .map(|v| v != "0")
        .unwrap_or(true)
}

/// Dense MLA weights (`[in, out]` projections; loader transposes HF `[out, in]`).
#[derive(Debug, Clone, Default)]
pub struct MlaWeights {
    pub q_a_proj: Vec<f32>,           // [hidden, q_lora]
    pub q_a_layernorm: Vec<f32>,      // [q_lora]
    pub q_b_proj: Vec<f32>,           // [q_lora, heads*qk]
    pub kv_a_proj_with_mqa: Vec<f32>, // [hidden, kv_lora + rope]
    pub kv_a_layernorm: Vec<f32>,     // [kv_lora]
    pub kv_b_proj: Vec<f32>,          // [kv_lora, heads*(nope+v)]
    pub g_proj: Vec<f32>,             // [hidden, heads*v]  (output gate)
    pub o_proj: Vec<f32>,             // [heads*v, hidden]
    /// Kimi-K3.1's lightning indexer (DSA); `None` on Kimi-K3.
    pub indexer: Option<Box<IndexerWeights>>,
}

/// The DSA lightning indexer of one Kimi-K3.1 MLA layer (`self_attn.indexer.*`)
/// with its shape. Projections are `[in, out]`.
#[derive(Debug, Clone, Default)]
pub struct IndexerWeights {
    pub wq_b: Vec<f32>,         // [q_lora, n_heads*head_dim] (reads the MLA q latent)
    pub wk: Vec<f32>,           // [hidden, head_dim]
    pub k_norm: Vec<f32>,       // [head_dim] (LayerNorm weight)
    pub k_norm_bias: Vec<f32>,  // [head_dim]
    pub weights_proj: Vec<f32>, // [hidden, n_heads]
    pub n_heads: usize,
    pub head_dim: usize,
    pub topk: usize,
    pub eps: f32,
}

/// Width of a layer's V cache: `v_head_dim` per head on the asymmetric-V path,
/// `qk` (zero-padded) otherwise. DSA layers always pad, since their selection
/// runs through the additive-bias attention.
pub fn v_cache_width(d: MlaDims, has_indexer: bool) -> usize {
    d.num_heads
        * if mla_vdim() && !has_indexer {
            d.v_head_dim
        } else {
            d.qk()
        }
}

/// Additive mask `[b, 1, s, kv]` (0 kept / -1e30 dropped) of the DSA selection:
/// each query keeps its `topk` highest-scoring visible keys, where
///
/// ```text
///   q     = wq_b(q_latent)                       [s, n_h, d]
///   k     = LayerNorm(wk(x))                     [kv, d]
///   w     = weights_proj(x) / √(d · n_h)         [s, n_h]
///   score = Σ_h w_h · relu(q_h · k)              [s, kv]
/// ```
///
/// (llama.cpp `kimi-k31.cpp`, vLLM `KimiK3DSAAttention`; no RoPE — K3.1 is NoPE).
/// `keys` are all `kv = s_past + s` indexer keys, the new ones last. Returns
/// `None` when every query sees at most `topk` keys: then the selection keeps
/// all of them and plain causal attention is exact.
#[allow(clippy::too_many_arguments)]
fn dsa_bias(
    g: &mut HirMut,
    params: &mut Params,
    prefix: &str,
    x2d: HirNodeId,
    q_latent: HirNodeId,
    keys: HirNodeId,
    iw: &IndexerWeights,
    d: MlaDims,
    s_past: usize,
) -> Option<HirNodeId> {
    let (b, s) = (d.batch, d.seq);
    let kv = s_past + s;
    if kv <= iw.topk {
        return None;
    }
    let f = DType::F32;
    let (nh, hd, k_sel) = (iw.n_heads, iw.head_dim, iw.topk);
    let p = format!("{prefix}.indexer");
    let rows = b * s;
    let q = linear(
        g,
        params,
        &p,
        "wq_b",
        q_latent,
        &iw.wq_b,
        d.q_lora_rank,
        nh * hd,
    );
    let q = g.reshape_(q, vec![b as i64, s as i64, nh as i64, hd as i64]);
    let q = g.transpose_(q, vec![0, 2, 1, 3]); // [b, nh, s, hd]
    let k_t = g.transpose_(keys, vec![0, 2, 1]); // [b, hd, kv]
    let k_t = g.reshape_(k_t, vec![b as i64, 1, hd as i64, kv as i64]);
    let scores = g.mm(q, k_t); // [b, nh, s, kv]
    let scores = g.relu(scores);
    let w = linear(
        g,
        params,
        &p,
        "weights_proj",
        x2d,
        &iw.weights_proj,
        d.hidden,
        nh,
    );
    let scale = scalar_const(g, 1.0 / ((hd * nh) as f32).sqrt());
    let w = g.mul(w, scale);
    let w = g.reshape_(w, vec![b as i64, s as i64, nh as i64]);
    let w = g.transpose_(w, vec![0, 2, 1]);
    let w = g.reshape_(w, vec![b as i64, nh as i64, s as i64, 1]);
    let weighted = g.mul(scores, w);
    let index = g.sum(weighted, vec![1], false); // [b, s, kv]
    let index = g.reshape_(index, vec![rows as i64, kv as i64]);

    // query i sits at absolute position s_past + i and sees keys 0..=s_past+i
    let visible: Vec<f32> = (0..rows)
        .flat_map(|r| (0..kv).map(move |j| f32::from(j <= s_past + r % s)))
        .collect();
    let visible = reg(g, params, &format!("{p}.visible"), visible, &[rows, kv]);
    let one = scalar_const(g, 1.0);
    let penalty = scalar_const(g, -1.0e30);
    let hidden_keys = g.sub(one, visible);
    let pen = g.mul(hidden_keys, penalty);
    let masked = g.add(index, pen);
    let chosen = g.add_node(
        Op::TopK { k: k_sel },
        vec![masked],
        Shape::new(&[rows, k_sel], f),
    );
    // top-k always returns k picks; a query with fewer visible keys gets some
    // future ones, which the causal intersection below drops again
    let zeros = reg(
        g,
        params,
        &format!("{p}.zeros"),
        vec![0.0; rows * kv],
        &[rows, kv],
    );
    let ones = reg(
        g,
        params,
        &format!("{p}.ones"),
        vec![1.0; rows * k_sel],
        &[rows, k_sel],
    );
    let picked = g.add_node(
        Op::ScatterElements {
            axis: 1,
            reduction: ScatterNdReduction::Max,
        },
        vec![zeros, chosen, ones],
        Shape::new(&[rows, kv], f),
    );
    let kept = g.mul(picked, visible);
    let dropped = g.sub(one, kept);
    let bias = g.mul(dropped, penalty);
    tap(g, format!("{prefix}.dsa_keep"), kept);
    Some(g.reshape_(bias, vec![b as i64, 1, s as i64, kv as i64]))
}

/// This step's indexer keys `LayerNorm(wk(x))` → `[b, s, head_dim]`.
fn indexer_keys(
    g: &mut HirMut,
    params: &mut Params,
    prefix: &str,
    x2d: HirNodeId,
    iw: &IndexerWeights,
    d: MlaDims,
) -> HirNodeId {
    let p = format!("{prefix}.indexer");
    let k = linear(g, params, &p, "wk", x2d, &iw.wk, d.hidden, iw.head_dim);
    let wn = reg(
        g,
        params,
        &format!("{p}.k_norm.weight"),
        iw.k_norm.clone(),
        &[iw.head_dim],
    );
    let bn = reg(
        g,
        params,
        &format!("{p}.k_norm.bias"),
        iw.k_norm_bias.clone(),
        &[iw.head_dim],
    );
    let k = g.ln(k, wn, bn, iw.eps);
    g.reshape_(k, vec![d.batch as i64, d.seq as i64, iw.head_dim as i64])
}

/// Build one NoPE MLA layer on the (already input-normed) `h_in`
/// `[batch, seq, hidden]`; returns the **raw** attention output (no residual).
/// Shared MLA q/k/v assembly (NoPE) — `x2d [rows,hidden]` → `(qf, kf, vf)` each
/// `[b, s, h·qk]` (value zero-padded to `qk`). Used by prefill AND the KV-cache
/// decode step so both compute keys/values identically.
/// Fuse the two MLA down-projections that read the normed input `x2d`
/// (`q_a_proj`, `kv_a_proj_with_mqa`) into one `[hidden, ql+ckvl]` matmul + narrows
/// — 2 GEMVs → 1. **Bit-exact** (each output column is the same independent
/// dot-product over `hidden`); the per-row weight repack bakes into the (cached)
/// graph, done once. Returns `(q_a [rows,ql], ckv [rows,ckvl])`.
fn fused_down_proj(
    g: &mut HirMut,
    params: &mut Params,
    prefix: &str,
    x2d: HirNodeId,
    w: &MlaWeights,
    hidden: usize,
    ql: usize,
    ckvl: usize,
) -> (HirNodeId, HirNodeId) {
    if crate::common::canonical_params() {
        // One matmul per checkpoint tensor (see `common::CanonicalParams`).
        let q = linear(g, params, prefix, "q_a_proj", x2d, &w.q_a_proj, hidden, ql);
        let ckv = linear(
            g,
            params,
            prefix,
            "kv_a_proj_with_mqa",
            x2d,
            &w.kv_a_proj_with_mqa,
            hidden,
            ckvl,
        );
        return (q, ckv);
    }
    let parts: [(&[f32], usize); 2] = [(&w.q_a_proj, ql), (&w.kv_a_proj_with_mqa, ckvl)];
    let total = ql + ckvl;
    // Prequant-load: q_a came in empty; the fused int8 codes are mmapped by name in
    // `emit_int8_resident` → skip the f32 assembly, pass an empty placeholder.
    let load = crate::common::prequant_load_active();
    let mut fused_w = if load {
        Vec::new()
    } else {
        vec![0f32; hidden * total]
    };
    let mut offs = [0usize; 2];
    let mut off = 0usize;
    for (i, (wi, out)) in parts.iter().enumerate() {
        offs[i] = off;
        if !load && !wi.is_empty() {
            for r in 0..hidden {
                fused_w[r * total + off..r * total + off + out]
                    .copy_from_slice(&wi[r * out..r * out + out]);
            }
        }
        off += out;
    }
    let fused = linear(
        g,
        params,
        prefix,
        "qkv_a_fused",
        x2d,
        &fused_w,
        hidden,
        total,
    );
    (
        g.narrow_(fused, 1, offs[0], ql),
        g.narrow_(fused, 1, offs[1], ckvl),
    )
}

/// Returns `(q, k, v, q_latent)`; `v` is `v_head_dim` wide per head unless
/// `pad_v` (or `RLX_MLA_VDIM=0`), then zero-padded to `qk`. `q_latent` is the
/// normed `q_a` (`[rows, q_lora]`) the DSA indexer reads.
fn mla_qkv(
    g: &mut HirMut,
    params: &mut Params,
    prefix: &str,
    x2d: HirNodeId,
    w: &MlaWeights,
    d: MlaDims,
    pad_v: bool,
) -> (HirNodeId, HirNodeId, HirNodeId, HirNodeId) {
    let (b, s, hidden, h) = (d.batch, d.seq, d.hidden, d.num_heads);
    let (ql, kvl, nope, rope, vd) = (
        d.q_lora_rank,
        d.kv_lora_rank,
        d.qk_nope_head_dim,
        d.qk_rope_head_dim,
        d.v_head_dim,
    );
    let qk = d.qk();
    let rows = b * s;
    let zero = |g: &mut HirMut, params: &mut Params, name: &str, n: usize| {
        reg(
            g,
            params,
            &format!("{prefix}.{name}.zero_beta"),
            vec![0f32; n],
            &[n],
        )
    };

    // fuse the two down-projections (q_a, kv_a) that both read x2d into one matmul
    let (q, ckv) = fused_down_proj(g, params, prefix, x2d, w, hidden, ql, kvl + rope);

    // ── Q: q_a → RMSNorm(q_a_layernorm) → q_b_proj → [b,s,h,qk] ──
    let qln = reg(
        g,
        params,
        &format!("{prefix}.q_a_layernorm"),
        w.q_a_layernorm.clone(),
        &[ql],
    );
    let qzb = zero(g, params, "q_a_layernorm", ql);
    let q_latent = g.rms_norm(q, qln, qzb, d.eps);
    // head-sharded projections read replicated values through `enter`
    let q_latent_in = crate::tp::enter(g, q_latent);
    let q = linear(
        g,
        params,
        prefix,
        "q_b_proj",
        q_latent_in,
        &w.q_b_proj,
        ql,
        h * qk,
    );
    let q4 = g.reshape_(q, vec![b as i64, s as i64, h as i64, qk as i64]);
    let q_pass = g.narrow_(q4, 3, 0, nope);
    let q_rot = g.narrow_(q4, 3, nope, rope); // NoPE: carried unrotated

    // ── KV: ckv (from the fused proj) → split(k_pass, k_rot) ──
    let ckv3 = g.reshape_(ckv, vec![b as i64, s as i64, (kvl + rope) as i64]);
    let k_pass = g.narrow_(ckv3, 2, 0, kvl); // [b,s,kvl]
    let k_rot = g.narrow_(ckv3, 2, kvl, rope); // [b,s,rope]

    // k_pass → RMSNorm(kv_a_layernorm) → kv_b_proj → [b,s,h,nope+v] → split
    let kpass2d = g.reshape_(k_pass, vec![rows as i64, kvl as i64]);
    let kvln = reg(
        g,
        params,
        &format!("{prefix}.kv_a_layernorm"),
        w.kv_a_layernorm.clone(),
        &[kvl],
    );
    let kvzb = zero(g, params, "kv_a_layernorm", kvl);
    let kpass2d = g.rms_norm(kpass2d, kvln, kvzb, d.eps);
    let kpass2d = crate::tp::enter(g, kpass2d);
    let kb = linear(
        g,
        params,
        prefix,
        "kv_b_proj",
        kpass2d,
        &w.kv_b_proj,
        kvl,
        h * (nope + vd),
    );
    let kv4 = g.reshape_(kb, vec![b as i64, s as i64, h as i64, (nope + vd) as i64]);
    let k_nope = g.narrow_(kv4, 3, 0, nope);
    let value = g.narrow_(kv4, 3, nope, vd);

    // k_rot shared across heads: [b,s,rope] → [b,s,1,rope] → * ones[1,1,h,1]
    let k_rot = crate::tp::enter(g, k_rot);
    let k_rot4 = g.reshape_(k_rot, vec![b as i64, s as i64, 1, rope as i64]);
    let ones = reg(
        g,
        params,
        &format!("{prefix}.k_rot_ones"),
        vec![1f32; h],
        &[1, 1, h, 1],
    );
    let k_rot_h = g.mul(k_rot4, ones); // [b,s,h,rope]

    // ── assemble query/key [.,h,qk]; value stays v-wide (vdim) or padded ──
    let query = g.concat_(vec![q_pass, q_rot], 3);
    let key = g.concat_(vec![k_nope, k_rot_h], 3);
    let qf = g.reshape_(query, vec![b as i64, s as i64, (h * qk) as i64]);
    let kf = g.reshape_(key, vec![b as i64, s as i64, (h * qk) as i64]);
    let vf = if mla_vdim() && !pad_v {
        // asymmetric V: keep the native v_head_dim width (no pad).
        g.reshape_(value, vec![b as i64, s as i64, (h * vd) as i64])
    } else {
        // zero-pad V up to the score width (`qk - v`; equals `rope` only when
        // `nope == v`, as on the released model)
        assert!(vd <= qk, "{prefix}: v_head_dim {vd} > qk {qk} cannot pad");
        let v_pad = g.pad_(
            value,
            vec![[0, 0], [0, 0], [0, 0], [0, qk - vd]],
            PadMode::Constant(0.0),
        );
        g.reshape_(v_pad, vec![b as i64, s as i64, (h * qk) as i64])
    };
    (qf, kf, vf, q_latent)
}

/// Shared MLA post-attention: value slice (`qk`→`v`), sigmoid output gate, o_proj
/// → `[b, s, hidden]`. `attn_raw` is the fused-attention output `[b, s, h·qk]`;
/// `s` is the QUERY length (prefill `seq`, or `s_new` in decode).
fn mla_out(
    g: &mut HirMut,
    params: &mut Params,
    prefix: &str,
    x2d: HirNodeId,
    attn_raw: HirNodeId,
    w: &MlaWeights,
    d: MlaDims,
    padded: bool,
) -> HirNodeId {
    let (b, s, hidden, h) = (d.batch, d.seq, d.hidden, d.num_heads);
    let (qk, vd) = (d.qk(), d.v_head_dim);
    let rows = b * s;
    let f = DType::F32;
    // vdim: attn_raw is already [b,s,h·v]. pad path: [b,s,h·qk] → slice qk→v.
    let attn = if !padded {
        g.reshape_(attn_raw, vec![rows as i64, (h * vd) as i64])
    } else {
        let out4 = g.reshape_(attn_raw, vec![b as i64, s as i64, h as i64, qk as i64]);
        let out_v = g.narrow_(out4, 3, 0, vd); // [b,s,h,v]
        g.reshape_(out_v, vec![rows as i64, (h * vd) as i64])
    };
    // ── sigmoid output gate + o_proj ──
    let x_in = crate::tp::enter(g, x2d);
    let gate = linear(g, params, prefix, "g_proj", x_in, &w.g_proj, hidden, h * vd);
    let gate = sigmoid(g, gate, Shape::new(&[rows, h * vd], f));
    tap(g, format!("{prefix}.out_gate"), gate);
    let attn = g.mul(attn, gate);
    let out = linear(g, params, prefix, "o_proj", attn, &w.o_proj, h * vd, hidden);
    g.reshape_(out, vec![b as i64, s as i64, hidden as i64])
}

/// SDPA for one MLA layer: causal, or under the DSA selection `bias` (which
/// already includes causality). `padded` = V is `qk` wide.
#[allow(clippy::too_many_arguments)]
fn mla_attend(
    g: &mut HirMut,
    q: HirNodeId,
    k: HirNodeId,
    v: HirNodeId,
    bias: Option<HirNodeId>,
    padded: bool,
    d: MlaDims,
) -> HirNodeId {
    let (b, s, h, qk, vd) = (d.batch, d.seq, d.num_heads, d.qk(), d.v_head_dim);
    let f = DType::F32;
    match (bias, padded) {
        (Some(bias), _) => g.attention_bias(q, k, v, bias, h, qk, Shape::new(&[b, s, h * qk], f)),
        (None, true) => g.attention_kind(
            q,
            k,
            v,
            h,
            qk,
            MaskKind::Causal,
            Shape::new(&[b, s, h * qk], f),
        ),
        (None, false) => g.attention_kind_vdim(
            q,
            k,
            v,
            h,
            qk,
            vd,
            MaskKind::Causal,
            Shape::new(&[b, s, h * vd], f),
        ),
    }
}

pub fn build_mla_layer(
    g: &mut HirMut,
    params: &mut Params,
    prefix: &str,
    h_in: HirNodeId,
    w: &MlaWeights,
    d: MlaDims,
) -> Result<HirNodeId> {
    let (b, s, hidden) = (d.batch, d.seq, d.hidden);
    let rows = b * s;
    let padded = v_cache_width(d, w.indexer.is_some()) != d.num_heads * d.v_head_dim;
    let x2d = g.reshape_(h_in, vec![rows as i64, hidden as i64]);
    let (qf, kf, vf, q_latent) = mla_qkv(g, params, prefix, x2d, w, d, padded);
    tap(g, format!("{prefix}.q"), qf);
    tap(g, format!("{prefix}.k"), kf);
    tap(g, format!("{prefix}.v"), vf);
    let bias = w.indexer.as_deref().and_then(|iw| {
        let keys = indexer_keys(g, params, prefix, x2d, iw, d);
        dsa_bias(g, params, prefix, x2d, q_latent, keys, iw, d, 0)
    });
    let attn_raw = mla_attend(g, qf, kf, vf, bias, padded, d);
    tap(g, format!("{prefix}.attn"), attn_raw);
    // Raw attention output — the residual is added by the AttnRes accumulation.
    Ok(mla_out(g, params, prefix, x2d, attn_raw, w, d, padded))
}

/// MLA **decode step** with a KV cache: compute q/k/v for `d.seq` new tokens,
/// CONCAT the cached key/value `[b, s_past, h·qk]`, attend (`q_len < kv_len`,
/// absolute-position causal), and return `(attn_out [b,s_new,hidden], new_k,
/// new_v)` — the grown cache to carry to the next step. Same math as
/// [`build_mla_layer`] when `s_past == 0`; the O(1) decode path for the 24 MLA
/// layers (`d.seq` is the NEW-token count, typically 1).
#[allow(clippy::too_many_arguments)]
pub fn build_mla_decode_step(
    g: &mut HirMut,
    params: &mut Params,
    prefix: &str,
    h_in: HirNodeId,
    cached_k: HirNodeId,
    cached_v: HirNodeId,
    cached_ik: Option<HirNodeId>,
    s_past: usize,
    w: &MlaWeights,
    d: MlaDims,
) -> Result<(HirNodeId, HirNodeId, HirNodeId, Option<HirNodeId>)> {
    let (b, s, hidden) = (d.batch, d.seq, d.hidden);
    let rows = b * s;
    let padded = v_cache_width(d, w.indexer.is_some()) != d.num_heads * d.v_head_dim;
    let x2d = g.reshape_(h_in, vec![rows as i64, hidden as i64]);
    let (qf, kf, vf, q_latent) = mla_qkv(g, params, prefix, x2d, w, d, padded);
    // grow the cache: [b, s_past, h·w] ⊕ [b, s_new, h·w] → [b, s_total, h·w]
    // (w = v_head_dim in the vdim path — a smaller V cache — else qk).
    let full_k = g.concat_(vec![cached_k, kf], 1);
    let full_v = g.concat_(vec![cached_v, vf], 1);
    // DSA: the indexer keys are cached like K/V; the selection runs over all of them.
    let (bias, full_ik) = match w.indexer.as_deref() {
        None => (None, None),
        Some(iw) => {
            let new = indexer_keys(g, params, prefix, x2d, iw, d);
            let all = match cached_ik {
                Some(c) => g.concat_(vec![c, new], 1),
                None => new,
            };
            (
                dsa_bias(g, params, prefix, x2d, q_latent, all, iw, d, s_past),
                Some(all),
            )
        }
    };
    // new queries attend over the whole cache (absolute-position causal decode).
    let attn_raw = mla_attend(g, qf, full_k, full_v, bias, padded, d);
    let out = mla_out(g, params, prefix, x2d, attn_raw, w, d, padded);
    Ok((out, full_k, full_v, full_ik))
}

/// Width of one token's **latent** MLA cache row: the normed KV latent and the
/// (unrotated, NoPE) shared key part, `kv_lora_rank + qk_rope_head_dim`.
pub fn latent_width(d: MlaDims) -> usize {
    d.kv_lora_rank + d.qk_rope_head_dim
}

/// `kv_b_proj` split per head into the absorbed key map `[h, nope, kvl]`
/// (applied to the query) and the value map `[h, kvl, v]` (applied after
/// attention). `kv_b_proj` is `[kvl, h·(nope+v)]`, head-major.
fn absorbed_kv_b(w: &MlaWeights, d: MlaDims) -> (Vec<f32>, Vec<f32>) {
    let (h, kvl, nope, vd) = (
        d.num_heads,
        d.kv_lora_rank,
        d.qk_nope_head_dim,
        d.v_head_dim,
    );
    let per = nope + vd;
    let mut wk = vec![0f32; h * nope * kvl];
    let mut wv = vec![0f32; h * kvl * vd];
    for r in 0..kvl {
        let row = &w.kv_b_proj[r * h * per..(r + 1) * h * per];
        for hh in 0..h {
            for j in 0..nope {
                wk[(hh * nope + j) * kvl + r] = row[hh * per + j];
            }
            for j in 0..vd {
                wv[(hh * kvl + r) * vd + j] = row[hh * per + nope + j];
            }
        }
    }
    (wk, wv)
}

/// MLA decode step over a **latent** KV cache — `cached [b, s_past, kvl+rope]`
/// holds, per token, the normed KV latent `c` and the shared key part `k_rot`,
/// ~50× less than per-head K/V (`h·(qk+v)`). `kv_b_proj` is absorbed: the
/// query becomes `[q_nope·W_kᵀ | q_rot]` against keys `[c | k_rot]`, attention
/// averages the latents, and `W_v` maps the result to each head's value.
/// Same math as [`build_mla_decode_step`] (llama.cpp and vLLM serve MLA this
/// way); the score scale stays `qk^-0.5`. Returns `(attn_out [b,s,hidden],
/// new latent cache, new indexer-key cache)`.
#[allow(clippy::too_many_arguments)]
pub fn build_mla_decode_step_latent(
    g: &mut HirMut,
    params: &mut Params,
    prefix: &str,
    h_in: HirNodeId,
    cached: HirNodeId,
    cached_ik: Option<HirNodeId>,
    s_past: usize,
    w: &MlaWeights,
    d: MlaDims,
) -> Result<(HirNodeId, HirNodeId, Option<HirNodeId>)> {
    let f = DType::F32;
    let (b, s, hidden, h) = (d.batch, d.seq, d.hidden, d.num_heads);
    let (ql, kvl, nope, rope, vd) = (
        d.q_lora_rank,
        d.kv_lora_rank,
        d.qk_nope_head_dim,
        d.qk_rope_head_dim,
        d.v_head_dim,
    );
    let (qk, dl) = (d.qk(), latent_width(d));
    let kv = s_past + s;
    let rows = b * s;
    let (bi, si, hi) = (b as i64, s as i64, h as i64);
    let x2d = g.reshape_(h_in, vec![rows as i64, hidden as i64]);
    let zero = |g: &mut HirMut, params: &mut Params, name: &str, n: usize| {
        reg(
            g,
            params,
            &format!("{prefix}.{name}.zero_beta"),
            vec![0f32; n],
            &[n],
        )
    };

    // ── query: q_a → norm → q_b, then absorb W_k into its NoPE part ──
    let (q, ckv) = fused_down_proj(g, params, prefix, x2d, w, hidden, ql, kvl + rope);
    let qln = reg(
        g,
        params,
        &format!("{prefix}.q_a_layernorm"),
        w.q_a_layernorm.clone(),
        &[ql],
    );
    let qzb = zero(g, params, "q_a_layernorm", ql);
    let q_latent = g.rms_norm(q, qln, qzb, d.eps);
    let q = linear(
        g,
        params,
        prefix,
        "q_b_proj",
        q_latent,
        &w.q_b_proj,
        ql,
        h * qk,
    );
    let q4 = g.reshape_(q, vec![bi, si, hi, qk as i64]);
    let q_nope = g.narrow_(q4, 3, 0, nope);
    let q_rot = g.narrow_(q4, 3, nope, rope);
    let (wk, wv) = absorbed_kv_b(w, d);
    let wk = reg(
        g,
        params,
        &format!("{prefix}.kv_b_absorb_k"),
        wk,
        &[h, nope, kvl],
    );
    let q_nope_h = g.transpose_(q_nope, vec![0, 2, 1, 3]); // [b,h,s,nope]
    let q_abs = g.mm(q_nope_h, wk); // [b,h,s,kvl]
    let q_abs = g.transpose_(q_abs, vec![0, 2, 1, 3]); // [b,s,h,kvl]
    let query = g.concat_(vec![q_abs, q_rot], 3); // [b,s,h,dl]
    let query = g.reshape_(query, vec![bi, si, (h * dl) as i64]);

    // ── this step's latent rows, appended to the cache ──
    let c = g.narrow_(ckv, 1, 0, kvl);
    let k_rot = g.narrow_(ckv, 1, kvl, rope);
    let kvln = reg(
        g,
        params,
        &format!("{prefix}.kv_a_layernorm"),
        w.kv_a_layernorm.clone(),
        &[kvl],
    );
    let kvzb = zero(g, params, "kv_a_layernorm", kvl);
    let c = g.rms_norm(c, kvln, kvzb, d.eps);
    let lat = g.concat_(vec![c, k_rot], 1); // [rows, dl]
    let lat = g.reshape_(lat, vec![bi, si, dl as i64]);
    let full = g.concat_(vec![cached, lat], 1); // [b, kv, dl]

    if let Some(tp) = crate::tp::dcp() {
        // DSA: this rank's indexer keys, scored here, selected across the group
        let (extra, local_ik) = match w.indexer.as_deref() {
            None => (None, None),
            Some(iw) => {
                let new = indexer_keys(g, params, prefix, x2d, iw, d);
                let cached = cached_ik.context("a DSA layer needs its indexer-key cache")?;
                let (keys, positions) = dcp_local(
                    g,
                    params,
                    &format!("{prefix}.indexer.dcp_row0"),
                    cached,
                    new,
                    s_past,
                    d,
                    &tp,
                );
                let scores = dcp_dsa_scores(
                    g, params, prefix, x2d, q_latent, keys, &positions, iw, d, s_past, &tp,
                );
                (scores, Some(keys))
            }
        };
        let (local, vals) =
            dcp_attend(g, params, prefix, query, lat, cached, s_past, extra, &tp, d)?;
        let wv = reg(
            g,
            params,
            &format!("{prefix}.kv_b_absorb_v"),
            absorbed_kv_b(w, d).1,
            &[h, kvl, vd],
        );
        let vals = g.mm(vals, wv); // [b,h,s,vd]
        let vals = g.transpose_(vals, vec![0, 2, 1, 3]);
        let attn_raw = g.reshape_(vals, vec![bi, si, (h * vd) as i64]);
        let out = mla_out(g, params, prefix, x2d, attn_raw, w, d, false);
        return Ok((out, local, local_ik));
    }

    // ── one shared key/value head: every query head scores the same latents ──
    // Written out (scores, softmax, values) rather than as the attention op:
    // the shared head needs no per-head copy, and the latent width
    // (`kv_lora + rope`, 576 on Kimi-K3) is past some backends' kernels.
    let (bias, full_ik) = match w.indexer.as_deref() {
        None => (None, None),
        Some(iw) => {
            let new = indexer_keys(g, params, prefix, x2d, iw, d);
            let all = match cached_ik {
                Some(c) => g.concat_(vec![c, new], 1),
                None => new,
            };
            (
                dsa_bias(g, params, prefix, x2d, q_latent, all, iw, d, s_past),
                Some(all),
            )
        }
    };
    let q4 = g.reshape_(query, vec![bi, si, hi, dl as i64]);
    let q4 = g.transpose_(q4, vec![0, 2, 1, 3]); // [b,h,s,dl]
    let k4 = g.reshape_(full, vec![bi, 1, kv as i64, dl as i64]);
    let k_t = g.transpose_(k4, vec![0, 1, 3, 2]); // [b,1,dl,kv]
    let scores = g.mm(q4, k_t); // [b,h,s,kv]
    let scale = scalar_const(g, (qk as f32).powf(-0.5));
    let scores = g.mul(scores, scale);
    // query i sits at absolute position s_past + i
    let causal: Vec<f32> = (0..s)
        .flat_map(|i| (0..kv).map(move |j| if j <= s_past + i { 0.0 } else { -1.0e30 }))
        .collect();
    let causal = reg(
        g,
        params,
        &format!("{prefix}.causal"),
        causal,
        &[1, 1, s, kv],
    );
    let scores = g.add(scores, causal);
    let scores = match bias {
        Some(bias) => g.add(scores, bias), // [b,1,s,kv]
        None => scores,
    };
    let m = g.0.mir(
        Op::Reduce {
            op: rlx_ir::op::ReduceOp::Max,
            axes: vec![3],
            keep_dim: true,
        },
        vec![scores],
        Shape::new(&[b, h, s, 1], f),
    );
    let e = g.sub(scores, m);
    let e = g.exp(e);
    let den = g.sum(e, vec![3], true); // [b,h,s,1]
    let v4 = g.narrow_(k4, 3, 0, kvl); // [b,1,kv,kvl]: drop the k_rot part
    let num = g.mm(e, v4); // [b,h,s,kvl]
    let attn_c = g.div(num, den);
    let wv = reg(
        g,
        params,
        &format!("{prefix}.kv_b_absorb_v"),
        wv,
        &[h, kvl, vd],
    );
    let vals = g.mm(attn_c, wv); // [b,h,s,vd]
    let vals = g.transpose_(vals, vec![0, 2, 1, 3]);
    let attn_raw = g.reshape_(vals, vec![bi, si, (h * vd) as i64]);
    let out = mla_out(g, params, prefix, x2d, attn_raw, w, d, false);
    Ok((out, full, full_ik))
}

/// Attention of a decode step under decode context parallelism: `query`
/// `[b,s,h·dl]` holds this rank's heads, `cached` `[b, own, dl]` its share of
/// the past tokens (token `t` lives on rank `t % world`), `new` `[b,s,dl]` this
/// step's latent rows. Every rank scores all heads (queries all-gathered)
/// against its own keys; one max all-reduce gives the common softmax shift,
/// two sum all-reduces the numerators and denominators, so the result is the
/// softmax over every key. Returns `(this rank's new cache, averaged latents
/// of its own heads [b, h, s, kvl])`.
#[allow(clippy::too_many_arguments)]
fn dcp_attend(
    g: &mut HirMut,
    params: &mut Params,
    prefix: &str,
    query: HirNodeId,
    new: HirNodeId,
    cached: HirNodeId,
    s_past: usize,
    dsa: Option<DsaScores>,
    tp: &crate::tp::TpGroup,
    d: MlaDims,
) -> Result<(HirNodeId, HirNodeId)> {
    use crate::tp::HirTpExt;
    use rlx_ir::op::ReduceOp;
    let f = DType::F32;
    let (b, s, h) = (d.batch, d.seq, d.num_heads);
    let (kvl, dl) = (d.kv_lora_rank, latent_width(d));
    let world = tp.world() as usize;
    // ranks may hold different head counts (shares): each pads to the largest
    let (head_off, hp) = crate::tp::mla_head_layout(h, tp);
    let hg = hp * world; // all heads of the group, padded
    let (bi, si) = (b as i64, s as i64);

    let (local, positions) = dcp_local(
        g,
        params,
        &format!("{prefix}.dcp_row0"),
        cached,
        new,
        s_past,
        d,
        tp,
    );
    let n_keys = positions.len();
    let keys = local; // [b, n_keys, dl]
    let bias: Vec<f32> = (0..s)
        .flat_map(|i| {
            positions.iter().map(move |p| match p {
                Some(p) if *p <= s_past + i => 0.0,
                _ => -1.0e30,
            })
        })
        .collect();
    let bias = reg(
        g,
        params,
        &format!("{prefix}.dcp_mask"),
        bias,
        &[1, 1, s, n_keys],
    );

    // all heads' queries on every rank
    let q4 = g.reshape_(query, vec![bi, si, h as i64, dl as i64]);
    let q4 = if hp > h {
        let pad = reg(
            g,
            params,
            &format!("{prefix}.dcp_head_pad"),
            vec![0.0; b * s * (hp - h) * dl],
            &[b, s, hp - h, dl],
        );
        g.concat_(vec![q4, pad], 2)
    } else {
        q4
    };
    // One all-gather for everything this step needs from the other ranks:
    // collectives pair up across ranks in the order they run, so two
    // independent ones could run in different orders on different ranks.
    let (q_all, extra) = match dsa {
        None => (g.tp_all_gather_axis(q4, 2, tp), None), // [b,s,hg,dl]
        Some(ds) => {
            let lq = hp * b * s * dl;
            let ls = ds.width * ds.rows;
            let qh = g.transpose_(q4, vec![2, 0, 1, 3]); // [h,b,s,dl]
            let qf = g.reshape_(qh, vec![lq as i64]);
            let sc = g.transpose_(ds.masked, vec![1, 0]); // [width, rows]
            let sf = g.reshape_(sc, vec![ls as i64]);
            let packed = g.concat_(vec![qf, sf], 0);
            let all = g.tp_all_gather(packed, tp); // [world·(lq+ls)]
            let all = g.reshape_(all, vec![world as i64, (lq + ls) as i64]);
            let qa = g.narrow_(all, 1, 0, lq);
            let qa = g.reshape_(qa, vec![hg as i64, bi, si, dl as i64]);
            let qa = g.transpose_(qa, vec![1, 2, 0, 3]); // [b,s,hg,dl]
            let sa = g.narrow_(all, 1, lq, ls);
            let sa = g.reshape_(sa, vec![world as i64, ds.width as i64, ds.rows as i64]);
            let sa = g.transpose_(sa, vec![2, 0, 1]); // [rows, world, width]
            let sa = g.reshape_(sa, vec![ds.rows as i64, (world * ds.width) as i64]);
            (qa, Some(dcp_dsa_select(g, params, prefix, sa, ds, d, tp)))
        }
    };
    let q_all = g.transpose_(q_all, vec![0, 2, 1, 3]); // [b,hg,s,dl]
    let k4 = g.reshape_(keys, vec![bi, 1, n_keys as i64, dl as i64]);
    let k_t = g.transpose_(k4, vec![0, 1, 3, 2]); // [b,1,dl,n]
    let scores = g.mm(q_all, k_t); // [b,hg,s,n]
    let scale = scalar_const(g, (d.qk() as f32).powf(-0.5));
    let scores = g.mul(scores, scale);
    let scores = g.add(scores, bias);
    let scores = match extra {
        // the DSA selection over this rank's keys; the dummy key stays masked
        Some(x) => g.add(scores, x), // [b, 1, s, n_keys]
        None => scores,
    };
    let m = g.0.mir(
        Op::Reduce {
            op: ReduceOp::Max,
            axes: vec![3],
            keep_dim: true,
        },
        vec![scores],
        Shape::new(&[b, hg, s, 1], f),
    );
    let m = g.tp_all_reduce_max(m, tp);
    let shifted = g.sub(scores, m);
    let e = g.exp(shifted);
    let den = g.sum(e, vec![3], true); // [b,hg,s,1]
    let v4 = g.narrow_(k4, 3, 0, kvl); // [b,1,n,kvl]
    let num = g.mm(e, v4); // [b,hg,s,kvl]
    // numerators and denominators in one all-reduce (see the gather above)
    let both = g.concat_(vec![num, den], 3);
    let both = g.tp_all_reduce(both, tp);
    let num = g.narrow_(both, 3, 0, kvl);
    let den = g.narrow_(both, 3, kvl, 1);
    let avg = g.div(num, den);
    // back to this rank's own heads
    let mine = g.narrow_(avg, 1, head_off, h); // [b,h,s,kvl]
    Ok((local, mine))
}

/// This rank's share of a context-parallel cache after a step: `cached`
/// `[b, rows, w]` plus the rows of `new` `[b, s, w]` it owns. Row 0 is a
/// zero key every query masks — added on the first step (`s_past == 0`, empty
/// cache) and kept — so a rank that owns no token yet still has a non-empty
/// cache and a well-defined (empty) attention partial. Returns the new cache
/// and each row's absolute position (`None` for row 0).
#[allow(clippy::too_many_arguments)]
fn dcp_local(
    g: &mut HirMut,
    params: &mut Params,
    name: &str,
    cached: HirNodeId,
    new: HirNodeId,
    s_past: usize,
    d: MlaDims,
    tp: &crate::tp::TpGroup,
) -> (HirNodeId, Vec<Option<usize>>) {
    use crate::tp::dcp_owns;
    let s = d.seq;
    let width = g.shape(new).dims()[2].unwrap_static();
    let owned: Vec<usize> = (0..s).filter(|&i| dcp_owns(s_past + i, tp)).collect();
    let head = if s_past == 0 {
        reg(
            g,
            params,
            name,
            vec![0.0; d.batch * width],
            &[d.batch, 1, width],
        )
    } else {
        cached
    };
    let mut parts = vec![head];
    parts.extend(owned.iter().map(|&i| g.narrow_(new, 1, i, 1)));
    let local = if parts.len() == 1 {
        head
    } else {
        g.concat_(parts, 1)
    };
    let positions = std::iter::once(None)
        .chain((0..s_past).filter(|&t| dcp_owns(t, tp)).map(Some))
        .chain(owned.iter().map(|&i| Some(s_past + i)))
        .collect();
    (local, positions)
}

/// This rank's half of a context-parallel DSA selection: its indexer scores,
/// padded to the widest share, ready to be all-gathered.
pub(crate) struct DsaScores {
    /// `[rows, width]`, hidden keys and padding at -1e30.
    masked: HirNodeId,
    /// `[rows, width]` 1 where a key is visible to a query.
    visible: HirNodeId,
    rows: usize,
    width: usize,
    /// keys this rank owns (`≤ width`)
    n: usize,
    topk: usize,
}

/// [`dsa_bias`] under decode context parallelism, first half: `keys`
/// `[b, n, d]` are this rank's indexer keys at `positions`. Each rank scores
/// its keys and pads the row to the widest share (`⌈kv / world⌉`, padding
/// never visible); [`dcp_attend`] all-gathers the rows and [`dcp_dsa_select`]
/// runs the same top-k over all keys on every rank. `None` when the selection
/// keeps every visible key.
#[allow(clippy::too_many_arguments)]
fn dcp_dsa_scores(
    g: &mut HirMut,
    params: &mut Params,
    prefix: &str,
    x2d: HirNodeId,
    q_latent: HirNodeId,
    keys: HirNodeId,
    positions: &[Option<usize>],
    iw: &IndexerWeights,
    d: MlaDims,
    s_past: usize,
    tp: &crate::tp::TpGroup,
) -> Option<DsaScores> {
    let (b, s) = (d.batch, d.seq);
    let kv = s_past + s;
    if kv <= iw.topk {
        return None;
    }
    let world = tp.world() as usize;
    let (nh, hd) = (iw.n_heads, iw.head_dim);
    let n = positions.len(); // row 0 included
    let width = kv.div_ceil(world) + 1;
    let p = format!("{prefix}.indexer");
    let rows = b * s;
    let keys = if n < width {
        let z = reg(
            g,
            params,
            &format!("{p}.dcp_pad"),
            vec![0.0; b * (width - n) * hd],
            &[b, width - n, hd],
        );
        if n == 0 {
            z
        } else {
            g.concat_(vec![keys, z], 1)
        }
    } else {
        keys
    };
    let q = linear(
        g,
        params,
        &p,
        "wq_b",
        q_latent,
        &iw.wq_b,
        d.q_lora_rank,
        nh * hd,
    );
    let q = g.reshape_(q, vec![b as i64, s as i64, nh as i64, hd as i64]);
    let q = g.transpose_(q, vec![0, 2, 1, 3]); // [b, nh, s, hd]
    let k_t = g.transpose_(keys, vec![0, 2, 1]);
    let k_t = g.reshape_(k_t, vec![b as i64, 1, hd as i64, width as i64]);
    let scores = g.mm(q, k_t); // [b, nh, s, width]
    let scores = g.relu(scores);
    let w = linear(
        g,
        params,
        &p,
        "weights_proj",
        x2d,
        &iw.weights_proj,
        d.hidden,
        nh,
    );
    let scale = scalar_const(g, 1.0 / ((hd * nh) as f32).sqrt());
    let w = g.mul(w, scale);
    let w = g.reshape_(w, vec![b as i64, s as i64, nh as i64]);
    let w = g.transpose_(w, vec![0, 2, 1]);
    let w = g.reshape_(w, vec![b as i64, nh as i64, s as i64, 1]);
    let weighted = g.mul(scores, w);
    let index = g.sum(weighted, vec![1], false); // [b, s, width]
    let index = g.reshape_(index, vec![rows as i64, width as i64]);
    let visible: Vec<f32> = (0..rows)
        .flat_map(|r| {
            (0..width)
                .map(move |j| f32::from(j < n && positions[j].is_some_and(|p| p <= s_past + r % s)))
        })
        .collect();
    let visible = reg(
        g,
        params,
        &format!("{p}.dcp_visible"),
        visible,
        &[rows, width],
    );
    let one = scalar_const(g, 1.0);
    let penalty = scalar_const(g, -1.0e30);
    let hidden_keys = g.sub(one, visible);
    let pen = g.mul(hidden_keys, penalty);
    Some(DsaScores {
        masked: g.add(index, pen),
        visible,
        rows,
        width,
        n,
        topk: iw.topk,
    })
}

/// Second half: the top-k over every rank's scores `all` `[rows, world·width]`
/// (rank-major), this rank's picks as the additive mask `[b, 1, s, n]` over
/// its cache rows (causality included; row 0 is never picked).
fn dcp_dsa_select(
    g: &mut HirMut,
    params: &mut Params,
    prefix: &str,
    all: HirNodeId,
    ds: DsaScores,
    d: MlaDims,
    tp: &crate::tp::TpGroup,
) -> HirNodeId {
    let f = DType::F32;
    let (rows, width, n, k_sel) = (ds.rows, ds.width, ds.n, ds.topk);
    let total = tp.world() as usize * width;
    let p = format!("{prefix}.indexer");
    let chosen = g.add_node(
        Op::TopK { k: k_sel },
        vec![all],
        Shape::new(&[rows, k_sel], f),
    );
    let zeros = reg(
        g,
        params,
        &format!("{p}.dcp_zeros"),
        vec![0.0; rows * total],
        &[rows, total],
    );
    let ones = reg(
        g,
        params,
        &format!("{p}.dcp_ones"),
        vec![1.0; rows * k_sel],
        &[rows, k_sel],
    );
    let picked = g.add_node(
        Op::ScatterElements {
            axis: 1,
            reduction: ScatterNdReduction::Max,
        },
        vec![zeros, chosen, ones],
        Shape::new(&[rows, total], f),
    );
    let mine = g.narrow_(picked, 1, tp.rank() as usize * width, width);
    let kept = g.mul(mine, ds.visible);
    let one = scalar_const(g, 1.0);
    let penalty = scalar_const(g, -1.0e30);
    let dropped = g.sub(one, kept);
    let bias = g.mul(dropped, penalty);
    let own = g.narrow_(bias, 1, 0, n); // this rank's cache rows (row 0 masked)
    g.reshape_(own, vec![d.batch as i64, 1, d.seq as i64, n as i64])
}
