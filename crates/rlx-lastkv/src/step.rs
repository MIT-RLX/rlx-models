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

//! The step graph: advance the model by `step` tokens of one chunk.
//!
//! Layer `l` of a step attends over four key segments, laid out in one
//! fixed-capacity key axis so a single compiled graph serves every position:
//!
//! ```text
//!   segment      rows      keys                         values
//!   ───────────  ────────  ───────────────────────────  ─────────────────────────────────────
//!   deep (old)   deep_cap  deep_k                       deep_v · s_l
//!   blend        chunk     α_l·last_k + (1−α_l)·prev_l  α_l·(last_v · s_l) + (1−α_l)·prev_v_l
//!   current      chunk     cur_k_l                      cur_v_l
//!   new          step      this step's k                this step's v
//! ```
//!
//! * `deep` is the **final layer's** K/V of every completed chunk except the
//!   most recent one — one copy, shared by all layers.
//! * `last` is the final layer's K/V of the most recent completed chunk, and
//!   `prev_l` is layer `l`'s own K/V of that same chunk. `α_l =
//!   σ(prev_chunk_alphas)` and `s_l = deep_v_scale` are per KV head.
//! * `cur_l` is layer `l`'s own K/V of the chunk being filled, before this step.
//!
//! `KEY_MASK` (`1` live, `0` empty) says which rows of each segment are real;
//! the `new` segment is always live and causal among itself. Attention is
//! invariant to the order of its keys once masked, and each key carries its
//! position from the rotation applied before it was stored, so the segments do
//! not need to be position-ordered — only the reference's *set* of keys and
//! values has to be reproduced.
//!
//! The step's own K/V rows come back in the packed output for the host
//! ([`crate::cache::LastKvState`]) to store; a step never crosses a chunk
//! boundary, because the next chunk sees a different deep history.

use anyhow::{Result, anyhow, bail};
use rlx_flow::{BuiltModel, CompileProfile, Emit, ModelFlow, WeightSource, WeightStorage};
use rlx_ir::hir::HirMut;
use rlx_ir::op::{Activation, Op};
use rlx_ir::{DType, HirGraphExt, HirNodeId, Shape};

use crate::config::{EMBED_KEY, LastKvConfig};

/// `[1, step]` token ids (as f32).
pub const INPUT_IDS: &str = "input_ids";
/// `[step, head_dim/2]` cosines at this step's positions.
pub const ROPE_COS: &str = "rope_cos";
/// `[step, head_dim/2]` sines at this step's positions.
pub const ROPE_SIN: &str = "rope_sin";
/// `[1, deep_cap + 2·chunk + step]` key validity.
pub const KEY_MASK: &str = "key_mask";

/// Additive penalty standing in for `-inf`: finite so a fully masked row
/// cannot produce NaN, large enough to vanish under softmax.
const MASK_PENALTY: f32 = -1.0e30;

/// Input name of the shared deep history (`which` = `k` | `v`).
pub fn deep_input(which: &str) -> String {
    format!("deep.{which}")
}
/// Input name of the final layer's K/V of the most recent completed chunk.
pub fn last_input(which: &str) -> String {
    format!("last.{which}")
}
/// Input name of layer `l`'s own K/V of the most recent completed chunk.
pub fn prev_input(layer: usize, which: &str) -> String {
    format!("prev{layer}.{which}")
}
/// Input name of layer `l`'s own K/V of the chunk being filled.
pub fn cur_input(layer: usize, which: &str) -> String {
    format!("cur{layer}.{which}")
}

/// Shape options of a step graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepDims {
    /// Tokens per `run()`. `1` is decode; larger values are a chunked prefill,
    /// right-padded when fewer real tokens remain in the chunk.
    pub step: usize,
    /// Rows of deep history the graph can hold: the context capacity minus the
    /// two chunks that are not yet (or no longer only) deep.
    pub deep_cap: usize,
}

impl StepDims {
    /// The dims for a context of `max_ctx` positions.
    pub fn for_context(cfg: &LastKvConfig, step: usize, max_ctx: usize) -> Self {
        let deep_cap = max_ctx.saturating_sub(cfg.chunk_size).saturating_sub(1) / cfg.chunk_size
            * cfg.chunk_size;
        Self { step, deep_cap }
    }

    /// Total key rows a layer attends over.
    pub fn key_len(&self, chunk: usize) -> usize {
        self.deep_cap + 2 * chunk + self.step
    }
}

/// Offsets into the packed `[1, total]` step output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepLayout {
    pub step: usize,
    pub vocab: usize,
    pub kv_width: usize,
    pub layers: usize,
    /// `step · vocab` logits, row-major `[step, vocab]`.
    pub logits: usize,
    pub total: usize,
}

impl StepLayout {
    fn new(cfg: &LastKvConfig, step: usize) -> Self {
        let logits = step * cfg.vocab();
        let total = logits + cfg.layers() * 2 * step * cfg.kv_width();
        Self {
            step,
            vocab: cfg.vocab(),
            kv_width: cfg.kv_width(),
            layers: cfg.layers(),
            logits,
            total,
        }
    }

    /// Offset of layer `l`'s `[step, kv_width]` new-key block; the value block
    /// follows it.
    pub fn kv_offset(&self, layer: usize) -> usize {
        self.logits + layer * 2 * self.step * self.kv_width
    }
}

/// Build the step graph. Returns the model and the layout of its single
/// packed output `[ logits | per layer: k rows, v rows ]`.
pub fn build_lastkv_step_flow(
    cfg: &LastKvConfig,
    weights: &mut dyn WeightSource,
    dims: StepDims,
    storage: WeightStorage,
) -> Result<(BuiltModel, StepLayout)> {
    let (t, chunk) = (dims.step, cfg.chunk_size);
    if t == 0 || t > chunk {
        bail!("lastkv: step must be in 1..={chunk} (the chunk size), got {t}");
    }
    if !dims.deep_cap.is_multiple_of(chunk) {
        bail!(
            "lastkv: deep_cap {} must be a multiple of chunk_size {chunk}",
            dims.deep_cap
        );
    }
    let f = DType::F32;
    let kvw = cfg.kv_width();
    let half = cfg.head_dim() / 2;
    let layout = StepLayout::new(cfg, t);

    let mut flow = ModelFlow::new("lastkv_step")
        .with_profile(CompileProfile::llama32_prefill())
        .with_weight_storage(storage)
        .input(INPUT_IDS, Shape::new(&[1, t], f))
        .input(ROPE_COS, Shape::new(&[t, half], f))
        .input(ROPE_SIN, Shape::new(&[t, half], f));
    let seg = |rows: usize| Shape::new(&[1, rows, kvw], f);
    if dims.deep_cap > 0 {
        for w in ["k", "v"] {
            flow = flow.input(deep_input(w), seg(dims.deep_cap));
        }
    }
    for w in ["k", "v"] {
        flow = flow.input(last_input(w), seg(chunk));
    }
    for l in 0..cfg.layers() {
        for w in ["k", "v"] {
            flow = flow
                .input(prev_input(l, w), seg(chunk))
                .input(cur_input(l, w), seg(chunk));
        }
    }
    flow = flow.input(KEY_MASK, Shape::new(&[1, dims.key_len(chunk)], f));
    flow = flow.embed(EMBED_KEY);

    let c = cfg.clone();
    let total = layout.total;
    flow = flow.plugin_named("lastkv", move |emit, prev| {
        let x = prev
            .ok_or_else(|| anyhow!("lastkv step needs the embedding"))?
            .hir_id();
        let out = emit_step(emit, &c, dims, x)?;
        Ok(Some(emit.wrap(out, Shape::new(&[1, total], DType::F32))))
    });
    let built = flow.output("packed").build_with(weights, None)?;
    Ok((built, layout))
}

/// Graph-wide handles every layer reads.
struct Shared {
    cos: HirNodeId,
    sin: HirNodeId,
    deep: Option<(HirNodeId, HirNodeId)>,
    last: (HirNodeId, HirNodeId),
    mask: HirNodeId,
    /// `[1, heads, step, key_len]` additive bias, when `step > 1`.
    bias: Option<HirNodeId>,
    one: HirNodeId,
}

fn emit_step(
    emit: &mut Emit<'_>,
    cfg: &LastKvConfig,
    dims: StepDims,
    mut x: HirNodeId,
) -> Result<HirNodeId> {
    let (t, chunk) = (dims.step, cfg.chunk_size);
    let (hidden, vocab, eps) = (cfg.hidden(), cfg.vocab(), cfg.eps());
    let key_len = dims.key_len(chunk);
    let input = |emit: &Emit<'_>, n: &str| emit.flow_input(n).map(|v| v.hir_id());

    let one = emit.synth_param("lastkv.one", vec![1.0], Shape::new(&[1], DType::F32));
    let mask = input(emit, KEY_MASK)?;
    // Several queries must be causal among themselves as well as masked over
    // the cache, which a per-key `[1, key_len]` row cannot express.
    let bias = if t > 1 {
        let cached = key_len - t;
        let tri: Vec<f32> = (0..t)
            .flat_map(|q| {
                (0..key_len).map(move |k| {
                    if k < cached || k - cached <= q {
                        0.0
                    } else {
                        MASK_PENALTY
                    }
                })
            })
            .collect();
        let tri = emit.synth_param("lastkv.causal", tri, Shape::new(&[t, key_len], DType::F32));
        let pen = emit.synth_param(
            "lastkv.penalty",
            vec![MASK_PENALTY],
            Shape::new(&[1], DType::F32),
        );
        let nh = cfg.heads() as i64;
        let mut gb = HirMut::new(emit.hir());
        let dead = gb.sub(one, mask);
        let key_pen = gb.mul(dead, pen); // [1, key_len]
        let b = gb.add(tri, key_pen); // [t, key_len]
        let b = gb.reshape_(b, vec![1, 1, t as i64, key_len as i64]);
        Some(gb.expand_(b, vec![1, nh, t as i64, key_len as i64]))
    } else {
        None
    };
    let shared = Shared {
        cos: input(emit, ROPE_COS)?,
        sin: input(emit, ROPE_SIN)?,
        deep: if dims.deep_cap > 0 {
            Some((
                input(emit, &deep_input("k"))?,
                input(emit, &deep_input("v"))?,
            ))
        } else {
            None
        },
        last: (
            input(emit, &last_input("k"))?,
            input(emit, &last_input("v"))?,
        ),
        mask,
        bias,
        one,
    };

    let mut packed = Vec::with_capacity(2 * cfg.layers() + 1);
    for l in 0..cfg.layers() {
        let p = format!("model.layers.{l}");
        let h = rms_norm(emit, &format!("{p}.input_layernorm"), x, hidden, eps)?;
        let (a, k_new, v_new) = emit_attention(emit, cfg, &shared, l, &p, h, dims)?;
        let mut gb = HirMut::new(emit.hir());
        x = gb.add(x, a);
        let h = rms_norm(
            emit,
            &format!("{p}.post_attention_layernorm"),
            x,
            hidden,
            eps,
        )?;
        let m = emit_mlp(emit, &p, h, t, hidden)?;
        let mut gb = HirMut::new(emit.hir());
        x = gb.add(x, m);
        let w = (t * cfg.kv_width()) as i64;
        packed.push(gb.reshape_(k_new, vec![1, w]));
        packed.push(gb.reshape_(v_new, vec![1, w]));
    }

    let x = rms_norm(emit, "model.norm", x, hidden, eps)?;
    let x2d = {
        let mut gb = HirMut::new(emit.hir());
        gb.reshape_(x, vec![t as i64, hidden as i64])
    };
    let logits = linear(emit, cfg.lm_head_key(), x2d)?;
    let mut gb = HirMut::new(emit.hir());
    let logits = gb.reshape_(logits, vec![1, (t * vocab) as i64]);
    let mut all = vec![logits];
    all.extend(packed);
    Ok(gb.concat_(all, 1))
}

/// `x @ Wᵀ` for a torch `[out, in]` weight, stored per the flow's
/// [`WeightStorage`].
fn linear(emit: &mut Emit<'_>, key: &str, x: HirNodeId) -> Result<HirNodeId> {
    let w = emit.load_matrix(key, true)?;
    let mut gb = HirMut::new(emit.hir());
    Ok(gb.mm(x, w))
}

fn rms_norm(
    emit: &mut Emit<'_>,
    key: &str,
    x: HirNodeId,
    width: usize,
    eps: f32,
) -> Result<HirNodeId> {
    let g = emit.load_param(&format!("{key}.weight"), false)?;
    let zb = emit.synth_zeros(&format!("{key}.zb"), width);
    let mut gb = HirMut::new(emit.hir());
    Ok(gb.rms_norm(x, g, zb, eps))
}

fn emit_mlp(
    emit: &mut Emit<'_>,
    p: &str,
    x: HirNodeId,
    t: usize,
    hidden: usize,
) -> Result<HirNodeId> {
    let x2d = {
        let mut gb = HirMut::new(emit.hir());
        gb.reshape_(x, vec![t as i64, hidden as i64])
    };
    let gate = linear(emit, &format!("{p}.mlp.gate_proj.weight"), x2d)?;
    let up = linear(emit, &format!("{p}.mlp.up_proj.weight"), x2d)?;
    let act = {
        let mut gb = HirMut::new(emit.hir());
        let s = gb.silu(gate);
        gb.mul(s, up)
    };
    let down = linear(emit, &format!("{p}.mlp.down_proj.weight"), act)?;
    let mut gb = HirMut::new(emit.hir());
    Ok(gb.reshape_(down, vec![1, t as i64, hidden as i64]))
}

/// A `[nkv]` per-head vector as a `[nkv, head_dim]` broadcast operand.
fn per_head(gb: &mut HirMut<'_>, v: HirNodeId, nkv: usize, hd: usize) -> HirNodeId {
    let r = gb.reshape_(v, vec![nkv as i64, 1]);
    gb.expand_(r, vec![nkv as i64, hd as i64])
}

/// `x [1, rows, nkv·hd]` times a `[nkv, hd]` per-head operand.
fn scale_heads(
    gb: &mut HirMut<'_>,
    x: HirNodeId,
    s: HirNodeId,
    nkv: usize,
    hd: usize,
) -> HirNodeId {
    let rows = gb.shape(x).dim(1).unwrap_static() as i64;
    let r = gb.reshape_(x, vec![1, rows, nkv as i64, hd as i64]);
    let m = gb.mul(r, s);
    gb.reshape_(m, vec![1, rows, (nkv * hd) as i64])
}

/// Widen `[1, rows, nkv·hd]` to `nkv·groups` heads, each KV head serving
/// `groups` consecutive query heads (`repeat_kv` order).
fn repeat_kv(gb: &mut HirMut<'_>, x: HirNodeId, nkv: usize, hd: usize, groups: usize) -> HirNodeId {
    if groups == 1 {
        return x;
    }
    let rows = gb.shape(x).dim(1).unwrap_static() as i64;
    let (nkv, hd, g) = (nkv as i64, hd as i64, groups as i64);
    let r = gb.reshape_(x, vec![1, rows, nkv, 1, hd]);
    let e = gb.expand_(r, vec![1, rows, nkv, g, hd]);
    gb.reshape_(e, vec![1, rows, nkv * g * hd])
}

/// Per-head RMSNorm of a packed `[1, t, heads·hd]` tensor.
fn head_norm(
    emit: &mut Emit<'_>,
    key: &str,
    x: HirNodeId,
    t: usize,
    heads: usize,
    hd: usize,
    eps: f32,
) -> Result<HirNodeId> {
    let g = emit.load_param(key, false)?;
    let zb = emit.synth_zeros(&format!("{key}.zb"), hd);
    let mut gb = HirMut::new(emit.hir());
    let r = gb.reshape_(x, vec![1, t as i64, heads as i64, hd as i64]);
    let n = gb.rms_norm(r, g, zb, eps);
    Ok(gb.reshape_(n, vec![1, t as i64, (heads * hd) as i64]))
}

/// One layer's attention. Returns `(out [1, t, hidden], k_new, v_new)`, where
/// the new rows are post-RoPE, post-norm `[1, t, kv_width]` — exactly what the
/// reference stores in its cache.
fn emit_attention(
    emit: &mut Emit<'_>,
    cfg: &LastKvConfig,
    sh: &Shared,
    layer: usize,
    p: &str,
    x: HirNodeId,
    dims: StepDims,
) -> Result<(HirNodeId, HirNodeId, HirNodeId)> {
    let t = dims.step;
    let (nh, nkv, hd) = (cfg.heads(), cfg.kv_heads(), cfg.head_dim());
    let (hidden, eps) = (cfg.hidden(), cfg.eps());
    let input = |emit: &Emit<'_>, n: &str| emit.flow_input(n).map(|v| v.hir_id());

    let x2d = {
        let mut gb = HirMut::new(emit.hir());
        gb.reshape_(x, vec![t as i64, hidden as i64])
    };
    let q = linear(emit, &format!("{p}.self_attn.q_proj.weight"), x2d)?;
    let k = linear(emit, &format!("{p}.self_attn.k_proj.weight"), x2d)?;
    let v = linear(emit, &format!("{p}.self_attn.v_proj.weight"), x2d)?;
    let (mut q, mut k, v) = {
        let mut gb = HirMut::new(emit.hir());
        let q = gb.reshape_(q, vec![1, t as i64, (nh * hd) as i64]);
        let k = gb.reshape_(k, vec![1, t as i64, (nkv * hd) as i64]);
        let v = gb.reshape_(v, vec![1, t as i64, (nkv * hd) as i64]);
        if cfg.use_rope {
            (
                gb.rope(q, sh.cos, sh.sin, hd),
                gb.rope(k, sh.cos, sh.sin, hd),
                v,
            )
        } else {
            (q, k, v)
        }
    };
    // The reference normalizes q/k AFTER the rotation.
    if cfg.use_qk_norm {
        q = head_norm(
            emit,
            &format!("{p}.self_attn.q_norm.weight"),
            q,
            t,
            nh,
            hd,
            eps,
        )?;
        k = head_norm(
            emit,
            &format!("{p}.self_attn.k_norm.weight"),
            k,
            t,
            nkv,
            hd,
            eps,
        )?;
    }

    let alpha = emit.load_param(&format!("{p}.self_attn.prev_chunk_alphas"), false)?;
    let scale = if cfg.deep_kv_rescale {
        Some(emit.load_param(&format!("{p}.self_attn.deep_v_scale"), false)?)
    } else {
        None
    };
    let (prev_k, prev_v) = (
        input(emit, &prev_input(layer, "k"))?,
        input(emit, &prev_input(layer, "v"))?,
    );
    let (cur_k, cur_v) = (
        input(emit, &cur_input(layer, "k"))?,
        input(emit, &cur_input(layer, "v"))?,
    );

    let mut gb = HirMut::new(emit.hir());
    let s = scale.map(|s| per_head(&mut gb, s, nkv, hd));
    let a = {
        let shape = gb.shape(alpha).clone();
        let sig = gb.add_node(Op::Activation(Activation::Sigmoid), vec![alpha], shape);
        per_head(&mut gb, sig, nkv, hd)
    };
    let one_minus_a = gb.sub(sh.one, a);
    let scaled = |gb: &mut HirMut<'_>, v: HirNodeId| match s {
        Some(s) => scale_heads(gb, v, s, nkv, hd),
        None => v,
    };

    let (last_k, last_v) = sh.last;
    let last_v = scaled(&mut gb, last_v);
    let ak = scale_heads(&mut gb, last_k, a, nkv, hd);
    let bk = scale_heads(&mut gb, prev_k, one_minus_a, nkv, hd);
    let blend_k = gb.add(ak, bk);
    let av = scale_heads(&mut gb, last_v, a, nkv, hd);
    let bv = scale_heads(&mut gb, prev_v, one_minus_a, nkv, hd);
    let blend_v = gb.add(av, bv);

    let mut keys = Vec::with_capacity(4);
    let mut vals = Vec::with_capacity(4);
    if let Some((dk, dv)) = sh.deep {
        keys.push(dk);
        vals.push(scaled(&mut gb, dv));
    }
    keys.extend([blend_k, cur_k, k]);
    vals.extend([blend_v, cur_v, v]);
    let k_all = gb.concat_(keys, 1);
    let v_all = gb.concat_(vals, 1);
    let groups = nh / nkv;
    let k_full = repeat_kv(&mut gb, k_all, nkv, hd, groups);
    let v_full = repeat_kv(&mut gb, v_all, nkv, hd, groups);

    let shape = Shape::new(&[1, t, nh * hd], DType::F32);
    let y = match sh.bias {
        Some(b) => gb.attention_bias(q, k_full, v_full, b, nh, hd, shape),
        None => gb.attention(q, k_full, v_full, sh.mask, nh, hd, shape),
    };
    let y2d = gb.reshape_(y, vec![t as i64, (nh * hd) as i64]);
    let o = linear(emit, &format!("{p}.self_attn.o_proj.weight"), y2d)?;
    let mut gb = HirMut::new(emit.hir());
    let o = gb.reshape_(o, vec![1, t as i64, hidden as i64]);
    Ok((o, k, v))
}
