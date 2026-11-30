// RLX — versatile ML compiler + runtime.
// SPDX-License-Identifier: GPL-3.0-only
//
//! KimiLinear text-decoder flow: the hybrid KDA/MLA layer stack stitched with
//! **Attention Residuals** (a block-residual, refreshed every
//! `attn_res_block_size` layers), a final RMSNorm, and the untied `lm_head`.
//!
//! Attention Residuals (`_forward_attn_residual` / `_apply_attn_res`): within a
//! block the running `prefix_sum` is a normal additive residual stream, but every
//! sublayer's norm input is first re-mixed with all stored block snapshots via a
//! learned-query softmax attention over `{snapshots…, prefix_sum}`. At each block
//! boundary the incoming stream is snapshotted and the direct residual is reset.

use crate::common::{act, linear, reg, scalar_const, tap};
use crate::kda::{KdaDims, KdaWeights, build_kda_decode_step, build_kda_layer};
use crate::mla::{MlaDims, MlaWeights, build_mla_decode_step, build_mla_layer};
use crate::moe::{
    DenseMlpWeights, FixedRouting, MoeDims, MoeWeights, build_dense_mlp, build_latent_moe,
    build_latent_moe_fixed,
};
use crate::tp::HirTpExt;
use anyhow::Result;
use rlx_ir::hir::{HirMut, HirNodeId};
use rlx_ir::op::Activation;
use rlx_ir::{DType, HirGraphExt, Shape};
use std::collections::HashMap;

type Params = HashMap<String, Vec<f32>>;

#[derive(Clone)]
pub enum AttnWeights {
    Kda(Box<KdaWeights>),
    Mla(Box<MlaWeights>),
}

#[derive(Clone)]
pub enum FfnWeights {
    Dense(Box<DenseMlpWeights>),
    Moe(Box<MoeWeights>),
}

#[derive(Clone)]
pub struct LayerWeights {
    pub input_ln: Vec<f32>,     // [hidden]
    pub post_ln: Vec<f32>,      // [hidden]
    pub sa_res_norm: Vec<f32>,  // [hidden]
    pub sa_res_proj: Vec<f32>,  // [hidden] (nn.Linear(H,1).weight squeezed)
    pub mlp_res_norm: Vec<f32>, // [hidden]
    pub mlp_res_proj: Vec<f32>, // [hidden]
    pub attn: AttnWeights,
    pub ffn: FfnWeights,
}

pub struct FlowWeights {
    pub layers: Vec<LayerWeights>,
    pub final_norm: Vec<f32>,   // [hidden]
    pub out_res_norm: Vec<f32>, // [hidden]
    pub out_res_proj: Vec<f32>, // [hidden]
    pub lm_head: Vec<f32>,      // [hidden, vocab]
}

impl FlowWeights {
    /// Visit every weight tensor, in a fixed order (layer by layer, then the
    /// head). For transforms that apply to all of them alike — e.g. tracing
    /// where each element lands after sharding.
    pub fn for_each_tensor_mut(&mut self, f: &mut dyn FnMut(&mut Vec<f32>)) {
        for l in &mut self.layers {
            l.for_each_tensor_mut(f);
        }
        for t in [
            &mut self.final_norm,
            &mut self.out_res_norm,
            &mut self.out_res_proj,
            &mut self.lm_head,
        ] {
            f(t);
        }
    }
}

impl LayerWeights {
    /// [`FlowWeights::for_each_tensor_mut`] for one layer.
    pub fn for_each_tensor_mut(&mut self, f: &mut dyn FnMut(&mut Vec<f32>)) {
        let l = self;
        {
            for t in [
                &mut l.input_ln,
                &mut l.post_ln,
                &mut l.sa_res_norm,
                &mut l.sa_res_proj,
                &mut l.mlp_res_norm,
                &mut l.mlp_res_proj,
            ] {
                f(t);
            }
            match &mut l.attn {
                AttnWeights::Kda(k) => {
                    let k = &mut **k;
                    for t in [
                        &mut k.q_proj,
                        &mut k.k_proj,
                        &mut k.v_proj,
                        &mut k.q_conv,
                        &mut k.k_conv,
                        &mut k.v_conv,
                        &mut k.f_a,
                        &mut k.f_b,
                        &mut k.dt_bias,
                        &mut k.a_log,
                        &mut k.b_proj,
                        &mut k.g_proj,
                        &mut k.o_norm,
                        &mut k.o_proj,
                    ] {
                        f(t);
                    }
                }
                AttnWeights::Mla(m) => {
                    let m = &mut **m;
                    for t in [
                        &mut m.q_a_proj,
                        &mut m.q_a_layernorm,
                        &mut m.q_b_proj,
                        &mut m.kv_a_proj_with_mqa,
                        &mut m.kv_a_layernorm,
                        &mut m.kv_b_proj,
                        &mut m.g_proj,
                        &mut m.o_proj,
                    ] {
                        f(t);
                    }
                    if let Some(ix) = m.indexer.as_deref_mut() {
                        for t in [
                            &mut ix.wq_b,
                            &mut ix.wk,
                            &mut ix.k_norm,
                            &mut ix.k_norm_bias,
                            &mut ix.weights_proj,
                        ] {
                            f(t);
                        }
                    }
                }
            }
            match &mut l.ffn {
                FfnWeights::Dense(d) => {
                    for t in [&mut d.gate, &mut d.up, &mut d.down] {
                        f(t);
                    }
                }
                FfnWeights::Moe(m) => {
                    let m = &mut **m;
                    for t in [
                        &mut m.router,
                        &mut m.e_score_bias,
                        &mut m.down_latent,
                        &mut m.up_latent,
                        &mut m.routed_norm,
                        &mut m.experts_gate_up,
                        &mut m.experts_down,
                        &mut m.shared_gate,
                        &mut m.shared_up,
                        &mut m.shared_down,
                    ] {
                        f(t);
                    }
                }
            }
        }
    }
}

/// Shared shape config for the flow (one Dims per attention/FFN kind).
#[derive(Clone)]
pub struct FlowConfig {
    pub hidden: usize,
    pub vocab: usize,
    pub attn_res_block_size: usize,
    pub eps: f32,
    pub kda: KdaDims,
    pub mla: MlaDims,
    pub moe: MoeDims,
    pub dense_inter: usize,
    pub situ_beta: f32,
    pub situ_linear_beta: Option<f32>,
    pub batch: usize,
    pub seq: usize,
}

fn rms_norm(
    g: &mut HirMut,
    params: &mut Params,
    name: &str,
    x: HirNodeId,
    w: &[f32],
    hidden: usize,
    eps: f32,
) -> HirNodeId {
    let gamma = reg(g, params, name, w.to_vec(), &[hidden]);
    let zb = reg(
        g,
        params,
        &format!("{name}.zero_beta"),
        vec![0f32; hidden],
        &[hidden],
    );
    g.rms_norm(x, gamma, zb, eps)
}

/// `_apply_attn_res`: softmax-attention over `{snapshots…, prefix_sum}` with a
/// learned query (`norm.weight ⊙ proj.weight`), RMSNorm'd keys, raw values.
/// All tensors are `[batch, seq, hidden]`; returns `[batch, seq, hidden]`.
#[allow(clippy::too_many_arguments)]
fn apply_attn_res(
    g: &mut HirMut,
    params: &mut Params,
    name: &str,
    prefix_sum: HirNodeId,
    snapshots: &[HirNodeId],
    proj_w: &[f32],
    norm_w: &[f32],
    rows: usize,
    hidden: usize,
    eps: f32,
) -> HirNodeId {
    let f = DType::F32;
    // v = stack([snapshots…, prefix_sum]) → [rows, m, hidden]
    let mut elems: Vec<HirNodeId> = snapshots
        .iter()
        .map(|&sn| g.reshape_(sn, vec![rows as i64, 1, hidden as i64]))
        .collect();
    let ps3 = g.reshape_(prefix_sum, vec![rows as i64, 1, hidden as i64]);
    elems.push(ps3);
    let m = elems.len();
    let v = g.concat_(elems, 1); // [rows, m, hidden]

    // kf = v / sqrt(mean(v^2, -1) + eps)  (RMSNorm keys, no weight)
    let sq = g.mul(v, v);
    let msq = g.mean(sq, vec![2], true); // [rows, m, 1]
    let eps_c = scalar_const(g, eps);
    let denom_pre = g.add(msq, eps_c);
    let denom = act(g, Activation::Sqrt, denom_pre, Shape::new(&[rows, m, 1], f));
    let kf = g.div(v, denom); // [rows, m, hidden]

    // query = norm_w ⊙ proj_w → [1, 1, hidden]: host-precomputed for inference,
    // in-graph from the two checkpoint vectors under canonical params.
    let q = if crate::common::canonical_params() {
        let n = reg(
            g,
            params,
            &format!("{name}.norm"),
            norm_w.to_vec(),
            &[1, 1, hidden],
        );
        let p = reg(
            g,
            params,
            &format!("{name}.proj"),
            proj_w.to_vec(),
            &[1, 1, hidden],
        );
        g.mul(n, p)
    } else {
        let q_data: Vec<f32> = norm_w.iter().zip(proj_w).map(|(a, b)| a * b).collect();
        reg(g, params, &format!("{name}.query"), q_data, &[1, 1, hidden])
    };
    let kq = g.mul(kf, q); // [rows, m, hidden]
    let scores = g.sum(kq, vec![2], false); // [rows, m]
    let probs = g.sm(scores, 1); // softmax over m
    let probs3 = g.reshape_(probs, vec![rows as i64, m as i64, 1]);
    let weighted = g.mul(probs3, v); // [rows, m, hidden]
    g.sum(weighted, vec![1], false) // [rows, hidden]  (weighted avg of raw v)
}

/// The part of a layer before its attention: the self-attention residual mix of
/// the incoming stream over the snapshots, the block-boundary snapshot (which
/// also resets the residual), and the input norm. Returns `(attn_in, stream,
/// snapshots)` — `stream` is the running residual the attention output adds to
/// (`None` right after a boundary).
fn attn_prelude(
    g: &mut HirMut,
    params: &mut Params,
    i: usize,
    incoming: HirNodeId,
    mut snapshots: Vec<HirNodeId>,
    lw: &LayerWeights,
    cfg: &FlowConfig,
) -> (HirNodeId, Option<HirNodeId>, Vec<HirNodeId>) {
    let (b, s, hidden) = (cfg.batch, cfg.seq, cfg.hidden);
    tap(g, format!("l{i}.in"), incoming);
    let mut stream = Some(incoming);
    let mut hs = incoming;
    if !snapshots.is_empty() {
        let mixed = apply_attn_res(
            g,
            params,
            &format!("l{i}.sa_res"),
            incoming,
            &snapshots,
            &lw.sa_res_proj,
            &lw.sa_res_norm,
            b * s,
            hidden,
            cfg.eps,
        );
        hs = g.reshape_(mixed, vec![b as i64, s as i64, hidden as i64]);
        tap(g, format!("l{i}.sa_res"), hs);
    }
    if i.is_multiple_of(cfg.attn_res_block_size) {
        snapshots.push(incoming);
        stream = None;
    }
    let hn = rms_norm(
        g,
        params,
        &format!("l{i}.input_ln"),
        hs,
        &lw.input_ln,
        hidden,
        cfg.eps,
    );
    tap(g, format!("l{i}.attn_in"), hn);
    (hn, stream, snapshots)
}

/// The part between attention and FFN: add the attention output to the
/// residual, mix it over the snapshots, post norm. Returns `(ffn_in, stream)`.
#[allow(clippy::too_many_arguments)]
fn ffn_prelude(
    g: &mut HirMut,
    params: &mut Params,
    i: usize,
    stream: Option<HirNodeId>,
    attn: HirNodeId,
    snapshots: &[HirNodeId],
    lw: &LayerWeights,
    cfg: &FlowConfig,
) -> (HirNodeId, HirNodeId) {
    let (b, s, hidden) = (cfg.batch, cfg.seq, cfg.hidden);
    tap(g, format!("l{i}.attn_out"), attn);
    let ps = match stream {
        Some(p) => g.add(p, attn),
        None => attn,
    };
    let mixed = apply_attn_res(
        g,
        params,
        &format!("l{i}.mlp_res"),
        ps,
        snapshots,
        &lw.mlp_res_proj,
        &lw.mlp_res_norm,
        b * s,
        hidden,
        cfg.eps,
    );
    let mixed = g.reshape_(mixed, vec![b as i64, s as i64, hidden as i64]);
    tap(g, format!("l{i}.mlp_res"), mixed);
    let mn = rms_norm(
        g,
        params,
        &format!("l{i}.post_ln"),
        mixed,
        &lw.post_ln,
        hidden,
        cfg.eps,
    );
    tap(g, format!("l{i}.ffn_in"), mn);
    (mn, ps)
}

fn prefill_attention(
    g: &mut HirMut,
    params: &mut Params,
    i: usize,
    hn: HirNodeId,
    lw: &LayerWeights,
    cfg: &FlowConfig,
) -> Result<HirNodeId> {
    let partial = match &lw.attn {
        AttnWeights::Kda(kw) => {
            build_kda_layer(g, params, &format!("l{i}.self_attn"), hn, kw, cfg.kda)?
        }
        AttnWeights::Mla(mw) => {
            build_mla_layer(g, params, &format!("l{i}.self_attn"), hn, mw, cfg.mla)?
        }
    };
    // Row-parallel o_proj under tensor parallelism: sum the ranks' partials.
    Ok(g.tp_all_reduce(partial, &crate::tp::current()))
}

/// Build the KimiLinear text decoder on `h_in` `[batch, seq, hidden]` (embeddings);
/// returns logits `[batch, seq, vocab]`.
pub fn build_kimi_text_flow(
    g: &mut HirMut,
    params: &mut Params,
    h_in: HirNodeId,
    w: &FlowWeights,
    cfg: &FlowConfig,
) -> Result<HirNodeId> {
    let (logits, _) =
        build_kimi_text_stage(g, params, h_in, Vec::new(), &w.layers, 0, true, w, cfg)?;
    Ok(logits)
}

/// Build ONE pipeline stage of the KimiLinear decoder: transformer `layers`
/// (global indices starting at `layer_offset`), consuming the boundary
/// `hidden_in` `[b,s,hidden]` and the Attention-Residual `snapshots_in`
/// accumulated by earlier stages (each `[b,s,hidden]`). Returns
/// `(out, snapshots_out)`:
/// - non-last stage → `out = hidden_out [b,s,hidden]`, `snapshots_out` = the
///   snapshot list to relay to the next stage;
/// - last stage → `out = logits [b,s,vocab]` (out-residual + final norm + untied
///   lm_head from `w`), `snapshots_out` empty.
///
/// Cut stages on AttnRes block boundaries (`layer_offset % attn_res_block_size ==
/// 0`) so a boundary never lands mid-block. This is the in-graph analogue of the
/// distributed `build_kimi_k3_stage` seam — the snapshots are the extra boundary
/// tensors a Kimi pipeline must carry beyond the hidden state.
#[allow(clippy::too_many_arguments)]
pub fn build_kimi_text_stage(
    g: &mut HirMut,
    params: &mut Params,
    hidden_in: HirNodeId,
    snapshots_in: Vec<HirNodeId>,
    layers: &[LayerWeights],
    layer_offset: usize,
    last: bool,
    w: &FlowWeights,
    cfg: &FlowConfig,
) -> Result<(HirNodeId, Vec<HirNodeId>)> {
    let (b, s, hidden) = (cfg.batch, cfg.seq, cfg.hidden);
    let rows = b * s;
    let bsh = |g: &mut HirMut, x: HirNodeId| g.reshape_(x, vec![b as i64, s as i64, hidden as i64]);

    let mut snapshots: Vec<HirNodeId> = snapshots_in;
    let mut hidden_t = hidden_in; // [b, s, hidden]

    for (li, lw) in layers.iter().enumerate() {
        let (h, snaps) = build_layer(
            g,
            params,
            layer_offset + li,
            hidden_t,
            snapshots,
            lw,
            cfg,
            None,
        )?;
        hidden_t = h;
        snapshots = snaps;
    }

    // Non-last stage: the boundary is the hidden state + the accumulated
    // snapshots (every layer's AttnRes attends over all of them, so they must
    // cross to the next stage).
    if !last {
        return Ok((hidden_t, snapshots));
    }

    // output attention residual, final norm, untied lm_head
    let final_mixed = apply_attn_res(
        g,
        params,
        "out_res",
        hidden_t,
        &snapshots,
        &w.out_res_proj,
        &w.out_res_norm,
        rows,
        hidden,
        cfg.eps,
    );
    let final_mixed = bsh(g, final_mixed);
    tap(g, "out_res", final_mixed);
    let normed = rms_norm(
        g,
        params,
        "final_norm",
        final_mixed,
        &w.final_norm,
        hidden,
        cfg.eps,
    );
    tap(g, "final_norm", normed);
    let n2d = g.reshape_(normed, vec![rows as i64, hidden as i64]);
    let logits = linear(
        g, params, "lm_head", "weight", n2d, &w.lm_head, hidden, cfg.vocab,
    );
    let logits3 = g.reshape_(logits, vec![b as i64, s as i64, cfg.vocab as i64]);
    Ok((logits3, Vec::new()))
}

/// Build ONE decoder layer `i` on `hidden_in` `[b,s,hidden]` with the incoming
/// Attention-Residual `snapshots`; returns `(hidden_out, snapshots_out)`. The
/// body of [`build_kimi_text_stage`], exposed so a caller can build, run or
/// differentiate one layer at a time (streamed training, activation dumps).
///
/// `routing` replaces the in-graph MoE routing with a host-chosen expert set over
/// a compact bank ([`crate::moe::build_latent_moe_fixed`]); `None` routes in-graph
/// over the layer's full expert bank. Ignored for dense-FFN layers.
#[allow(clippy::too_many_arguments)]
pub fn build_layer(
    g: &mut HirMut,
    params: &mut Params,
    i: usize,
    hidden_in: HirNodeId,
    snapshots: Vec<HirNodeId>,
    lw: &LayerWeights,
    cfg: &FlowConfig,
    routing: Option<&FixedRouting>,
) -> Result<(HirNodeId, Vec<HirNodeId>)> {
    let (b, s, hidden) = (cfg.batch, cfg.seq, cfg.hidden);
    let (hn, stream, snapshots) = attn_prelude(g, params, i, hidden_in, snapshots, lw, cfg);
    let attn = prefill_attention(g, params, i, hn, lw, cfg)?;
    let (mn, ps) = ffn_prelude(g, params, i, stream, attn, &snapshots, lw, cfg);
    let ffn = match &lw.ffn {
        FfnWeights::Dense(dw) => build_dense_mlp(
            g,
            params,
            &format!("l{i}.mlp"),
            mn,
            dw,
            hidden,
            cfg.dense_inter,
            b,
            s,
            cfg.situ_beta,
            cfg.situ_linear_beta,
        )?,
        FfnWeights::Moe(mw) => match routing {
            Some(r) => build_latent_moe_fixed(
                g,
                params,
                &format!("l{i}.block_sparse_moe"),
                mn,
                mw,
                r,
                cfg.moe,
            )?,
            None => build_latent_moe(
                g,
                params,
                &format!("l{i}.block_sparse_moe"),
                mn,
                mw,
                cfg.moe,
            )?,
        },
    };
    let ffn = g.tp_all_reduce(ffn, &crate::tp::current());
    tap(g, format!("l{i}.ffn_out"), ffn);
    let out = g.add(ps, ffn);
    tap(g, format!("l{i}.out"), out);
    Ok((out, snapshots))
}

/// Build a layer's body **up to (but excluding) the FFN**: self-attention
/// residual mix, block-boundary snapshot, input-norm → attention, accumulate,
/// then mlp residual mix → post-norm. Returns `(ffn_input, stream, snapshots)` —
/// the caller applies the FFN (`build_dense_mlp` / `build_latent_moe` / paged MoE
/// via the runner) and adds it to `stream`. This is the per-layer seam the
/// single-node streaming runner uses so it can page MoE experts host-side.
/// Graph-node handles for one layer's per-token decode state (INPUTS): the KDA
/// short-conv contexts + scan state, or the MLA key/value cache.
pub enum AttnDecodeIn {
    Kda {
        csq: HirNodeId,
        csk: HirNodeId,
        csv: HirNodeId,
        scan: HirNodeId,
    },
    Mla {
        /// Per-head key cache `[b, s_past, h·qk]`, or — with `cv: None` — the
        /// latent cache `[b, s_past, kv_lora + rope]` ([`crate::mla::build_mla_decode_step_latent`]).
        ck: HirNodeId,
        /// Per-head value cache; `None` selects the latent cache.
        cv: Option<HirNodeId>,
        /// Cached DSA indexer keys `[b, s_past, index_head_dim]` (Kimi-K3.1
        /// layers with an indexer; `None` otherwise).
        ik: Option<HirNodeId>,
        /// Tokens already in the caches.
        s_past: usize,
    },
}

/// Graph-node handles for the UPDATED decode state (OUTPUTS) — carried to the next
/// token by [`build_layer_decode_step`].
pub enum AttnDecodeOut {
    Kda {
        csq: HirNodeId,
        csk: HirNodeId,
        csv: HirNodeId,
        scan: HirNodeId,
    },
    Mla {
        k: HirNodeId,
        /// `None` on the latent cache.
        v: Option<HirNodeId>,
        ik: Option<HirNodeId>,
    },
}

/// The **decode-step** counterpart of [`build_layer_pre_ffn`]: identical AttnRes +
/// norms + residual, but the attention is the O(1) KDA/MLA decode step, threading
/// `attn_in` → `attn_out`. Returns `(mn, stream, snapshots_out, attn_out)`.
/// `cfg.{kda,mla}.seq` is the NEW-token count (typically 1).
#[allow(clippy::too_many_arguments)]
pub fn build_layer_decode_step(
    g: &mut HirMut,
    params: &mut Params,
    layer_index: usize,
    hidden_in: HirNodeId,
    snapshots: Vec<HirNodeId>,
    attn_in: AttnDecodeIn,
    lw: &LayerWeights,
    cfg: &FlowConfig,
) -> Result<(HirNodeId, HirNodeId, Vec<HirNodeId>, AttnDecodeOut)> {
    let i = layer_index;
    let (hn, stream, snapshots) = attn_prelude(g, params, i, hidden_in, snapshots, lw, cfg);
    // ── attention: O(1) decode step (state threaded), else identical to prefill ──
    let name = format!("l{i}.self_attn");
    let (attn, attn_out) = match (&lw.attn, attn_in) {
        (
            AttnWeights::Kda(kw),
            AttnDecodeIn::Kda {
                csq,
                csk,
                csv,
                scan,
            },
        ) => {
            let (a, ncq, nck, ncv) =
                build_kda_decode_step(g, params, &name, hn, csq, csk, csv, scan, kw, cfg.kda)?;
            (
                a,
                AttnDecodeOut::Kda {
                    csq: ncq,
                    csk: nck,
                    csv: ncv,
                    scan, // written back in place by the carry op
                },
            )
        }
        (AttnWeights::Mla(mw), AttnDecodeIn::Mla { ck, cv, ik, s_past }) => match cv {
            Some(cv) => {
                let (a, nk, nv, nik) =
                    build_mla_decode_step(g, params, &name, hn, ck, cv, ik, s_past, mw, cfg.mla)?;
                (
                    a,
                    AttnDecodeOut::Mla {
                        k: nk,
                        v: Some(nv),
                        ik: nik,
                    },
                )
            }
            None => {
                let (a, nc, nik) = crate::mla::build_mla_decode_step_latent(
                    g, params, &name, hn, ck, ik, s_past, mw, cfg.mla,
                )?;
                (
                    a,
                    AttnDecodeOut::Mla {
                        k: nc,
                        v: None,
                        ik: nik,
                    },
                )
            }
        },
        _ => anyhow::bail!("layer {i}: attention weights / decode-state kind mismatch"),
    };
    let attn = g.tp_all_reduce(attn, &crate::tp::current());
    let (mn, ps) = ffn_prelude(g, params, i, stream, attn, &snapshots, lw, cfg);
    Ok((mn, ps, snapshots, attn_out))
}

pub fn build_layer_pre_ffn(
    g: &mut HirMut,
    params: &mut Params,
    layer_index: usize,
    hidden_in: HirNodeId,
    snapshots: Vec<HirNodeId>,
    lw: &LayerWeights,
    cfg: &FlowConfig,
) -> Result<(HirNodeId, HirNodeId, Vec<HirNodeId>)> {
    let i = layer_index;
    let (hn, stream, snapshots) = attn_prelude(g, params, i, hidden_in, snapshots, lw, cfg);
    let attn = prefill_attention(g, params, i, hn, lw, cfg)?;
    let (mn, ps) = ffn_prelude(g, params, i, stream, attn, &snapshots, lw, cfg);
    Ok((mn, ps, snapshots))
}

/// Build the decoder **head** on the final hidden `[b,s,hidden]` + the accumulated
/// AttnRes `snapshots`: output attention-residual mix → final RMSNorm → untied
/// `lm_head` → logits `[b,s,vocab]`. The tail of [`build_kimi_text_flow`], exposed
/// so the streaming runner can apply it after the last layer.
#[allow(clippy::too_many_arguments)]
pub fn build_head(
    g: &mut HirMut,
    params: &mut Params,
    hidden_in: HirNodeId,
    snapshots: &[HirNodeId],
    final_norm: &[f32],
    out_res_norm: &[f32],
    out_res_proj: &[f32],
    lm_head: &[f32],
    lm_head_bf16: bool,
    cfg: &FlowConfig,
) -> HirNodeId {
    let (b, s, hidden) = (cfg.batch, cfg.seq, cfg.hidden);
    let rows = b * s;
    let final_mixed = apply_attn_res(
        g,
        params,
        "out_res",
        hidden_in,
        snapshots,
        out_res_proj,
        out_res_norm,
        rows,
        hidden,
        cfg.eps,
    );
    let final_mixed = g.reshape_(final_mixed, vec![b as i64, s as i64, hidden as i64]);
    tap(g, "out_res", final_mixed);
    let normed = rms_norm(
        g,
        params,
        "final_norm",
        final_mixed,
        final_norm,
        hidden,
        cfg.eps,
    );
    tap(g, "final_norm", normed);
    let n2d = g.reshape_(normed, vec![rows as i64, hidden as i64]);
    // bf16-resident head: an `[hidden, vocab]` BF16 param (bytes fed post-compile
    // via `set_param_typed`) drives the CPU dequant-on-the-fly `SgemmBf16` — half
    // the weight memory traffic. Else the plain f32 `linear`.
    let logits = if lm_head_bf16 && !crate::common::canonical_params() {
        let w = g.param(
            "lm_head.weight",
            Shape::new(&[hidden, cfg.vocab], DType::BF16),
        );
        g.mm(n2d, w)
    } else {
        linear(
            g, params, "lm_head", "weight", n2d, lm_head, hidden, cfg.vocab,
        )
    };
    g.reshape_(logits, vec![b as i64, s as i64, cfg.vocab as i64])
}
