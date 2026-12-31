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

//! The Muse decoder: `t` new tokens on top of cached K / V rows.
//!
//! ```text
//! x      token embeddings and encoder rows, already RMS-normalized
//! h      = rms(x)·attn_norm
//! q, k   = rms(W_q h)·qk_scale, rms(W_k h)      per head; rotated on sliding layers only
//! a      = softmax(q kᵀ / √d + mask) W_v h
//! a      = rms(a)                               Spark only, per head
//! a      = W_o (a · σ(W_gate h))
//! Glimmer:  x = x + rms(a)·g₁          x = x + rms(ffn(rms(x)·ffn_norm))·g₂
//! Spark:    x = α₁·x + β₁·rms(a)       x = α₂·x + β₂·rms(moe(rms(x)·ffn_norm)·g₂)
//! logits = c·tanh(scale · W_out(rms(x)·output_norm) / c)
//! ```
//!
//! Spark's mixture works in a latent space: `z = rms(W_down h)·g`, the top-k
//! experts by `σ(W_r h) + bias` each give `rms(E(z) · g_e)`, weighted by their
//! renormalized `σ` and projected back up.
//!
//! The graph for a range of layers is the same whether it is the whole model
//! or, with experts paged from disk, one layer up to its router
//! ([`build_routed_layer`]).

use crate::builder::{Bank, Built, Gb, Packing, dims, rotate};
use crate::config::{MoeConfig, MuseConfig};
use crate::source::MuseSource;
use anyhow::{Result, bail};
use rlx_tensor::{Tensor, cat, rlx_expr};

pub const X: &str = "x";
pub const COS: &str = "cos";
pub const SIN: &str = "sin";
pub const LAST: &str = "last";
/// Additive masks `[t, cap + t]` of the two attention kinds.
pub const MASKS: [&str; 2] = ["mask.window", "mask.global"];
/// Cached rows of every layer in the graph, stacked head-major:
/// `[Σ kv_heads · cap, head_dim]`.
pub const K_STATE: &str = "k";
pub const V_STATE: &str = "v";

/// Graph outputs: the packed row (logits, taps), then the new K and V rows,
/// one per (layer, token, head).
pub const OUT: usize = 0;
pub const OUT_K: usize = 1;
pub const OUT_V: usize = 2;

/// Static sizes of one compiled graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Sizes {
    /// New tokens per run.
    pub t: usize,
    /// Cached rows of a sliding-window / global layer.
    pub cap_window: usize,
    pub cap_global: usize,
    pub logits: Logits,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Logits {
    /// Prefill chunk whose logits nobody reads.
    None,
    /// The row at [`LAST`].
    Last,
    All,
}

impl Sizes {
    pub fn cap(&self, window: bool) -> usize {
        if window {
            self.cap_window
        } else {
            self.cap_global
        }
    }
}

/// Where a layer's rows sit in the state and in outputs [`OUT_K`] / [`OUT_V`].
#[derive(Debug, Clone, Copy)]
pub struct Slot {
    pub window: bool,
    pub cap: usize,
    /// First cached row: head `h`, position `p` is `row + h·cap + p`.
    pub row: usize,
    /// First new row: token `j`, head `h` is `new_row + j·kv_heads + h`.
    pub new_row: usize,
}

/// State layout of a graph over `layers`.
pub fn slots(cfg: &MuseConfig, layers: std::ops::Range<usize>, sizes: Sizes) -> (Vec<Slot>, usize) {
    let (mut row, mut new_row) = (0, 0);
    let v = layers
        .map(|l| {
            let window = cfg.swa[l];
            let s = Slot {
                window,
                cap: sizes.cap(window),
                row,
                new_row,
            };
            row += cfg.kv_heads * s.cap;
            new_row += cfg.kv_heads * sizes.t;
            s
        })
        .collect();
    (v, row)
}

struct Trunk<'a> {
    b: Gb<'a>,
    cfg: &'a MuseConfig,
    t: usize,
    slots: Vec<Slot>,
    first: usize,
    new_k: Vec<Tensor>,
    new_v: Vec<Tensor>,
}

impl<'a> Trunk<'a> {
    fn new(
        name: &str,
        cfg: &'a MuseConfig,
        src: &'a MuseSource,
        packing: Packing,
        layers: std::ops::Range<usize>,
        sizes: Sizes,
    ) -> Result<Self> {
        if sizes.t == 0 || sizes.cap_window == 0 || sizes.cap_global == 0 {
            bail!("muse: graph sizes must be positive, got {sizes:?}");
        }
        let mut b = Gb::new(name, src, packing);
        let t = sizes.t;
        b.declare(X, &[t, cfg.hidden]);
        if layers.clone().any(|l| cfg.rope[l]) {
            b.declare(COS, &[t, 1, cfg.head_dim]);
            b.declare(SIN, &[t, 1, cfg.head_dim]);
        }
        for (window, m) in [true, false].into_iter().zip(MASKS) {
            if layers.clone().any(|l| cfg.swa[l] == window) {
                b.declare(m, &[t, sizes.cap(window) + t]);
            }
        }
        let (slots, rows) = slots(cfg, layers.clone(), sizes);
        b.declare(K_STATE, &[rows, cfg.head_dim]);
        b.declare(V_STATE, &[rows, cfg.head_dim]);
        Ok(Self {
            b,
            cfg,
            t,
            slots,
            first: layers.start,
            new_k: Vec::new(),
            new_v: Vec::new(),
        })
    }

    /// Attention of layer `l` over its normalized input: the output of
    /// `attn_output`, before any norm.
    fn attention(&mut self, l: usize, h: &Tensor) -> Result<Tensor> {
        let cfg = self.cfg;
        let b = &mut self.b;
        let slot = self.slots[l - self.first];
        let (ti, hi, kv, hd) = (
            self.t as i64,
            cfg.heads as i64,
            cfg.kv_heads as i64,
            cfg.head_dim as i64,
        );
        let w = |s: &str| format!("blk.{l}.{s}.weight");
        let keys = ["attn_q", "attn_k", "attn_v", "attn_gate"].map(w);
        let mut p = b.lin_many(&keys, h)?.into_iter();
        let mut next = || p.next().unwrap();
        let (q, k, v, gate) = (next(), next(), next(), next());
        let mut q = b.rms_w(&w("attn_q_norm"), &q.reshape([ti, hi, hd]), cfg.eps)?;
        let mut k = b.rms_w(&w("attn_k_norm"), &k.reshape([ti, kv, hd]), cfg.eps)?;
        if cfg.rope[l] {
            let (c, s) = (b.input(COS)?, b.input(SIN)?);
            q = rotate(&q, &c, &s);
            k = rotate(&k, &c, &s);
        }
        let v = v.reshape([ti, kv, hd]);
        let cap = slot.cap as i64;
        let cached = |t: Tensor| {
            t.narrow(0, slot.row, cfg.kv_heads * slot.cap)
                .reshape([kv, cap, hd])
        };
        let (ck, cv) = (cached(b.input(K_STATE)?), cached(b.input(V_STATE)?));
        // Queries grouped by the KV head they read, so K and V are neither
        // repeated per query head nor copied together with the new rows.
        let g = hi / kv;
        let (p_group, p_kt, p_v, p_21) = (
            [1usize, 2, 0, 3],
            [1usize, 2, 0],
            [1usize, 0, 2],
            [0usize, 2, 1],
        );
        let qg = q.reshape([ti, kv, g, hd]).transpose(p_group);
        let n = cap + ti;
        let mask = b.input(MASKS[usize::from(!slot.window)])?;
        let vt = v.transpose(p_v);
        let a = if b.packing().shared_kv_attention {
            let (kt, one) = (k.transpose(p_v), [kv, 1, n, hd]);
            let ks = cat(&[&ck, &kt], 1).reshape(one);
            let vs = cat(&[&cv, &vt], 1).reshape(one);
            let mask = mask.reshape([1, 1, ti, n]);
            qg.attention_bias(&ks, &vs, &mask, g as usize, cfg.head_dim)
        } else {
            // Scaled here, not after the product: the scores are the largest
            // buffers of a graph with a long context.
            let inv = b.c(1.0 / (cfg.head_dim as f32).sqrt());
            let qg = rlx_expr!(qg * inv).reshape([kv, g * ti, hd]);
            let old = rlx_expr!((ck @ qg.transpose(~p_21)).transpose(~p_21));
            let new = rlx_expr!(qg @ k.transpose(~p_kt));
            let scores = cat(&[&old, &new], 2).reshape([hi, ti, n]);
            let probs = rlx_expr!(scores + mask)
                .softmax(-1)
                .reshape([kv, g * ti, n]);
            let (po, pn) = (
                probs.narrow(2, 0, slot.cap),
                probs.narrow(2, slot.cap, self.t),
            );
            rlx_expr!(po @ cv + pn @ vt)
        };
        let p_back = [2usize, 0, 1, 3];
        let mut a = a
            .reshape([kv, g, ti, hd])
            .transpose(p_back)
            .reshape([ti, hi, hd]);
        if cfg.is_spark() {
            a = b.rms(&a, None, cfg.eps);
        }
        let a = a.reshape([ti, hi * hd]);
        let a = rlx_expr!(a * sigmoid(gate));
        let rows = [ti * kv, hd];
        self.new_k.push(k.reshape(rows));
        self.new_v.push(v.reshape(rows));
        self.b.lin(&w("attn_output"), &a)
    }

    /// `x` after the attention half of layer `l`.
    fn attention_block(&mut self, l: usize, x: &Tensor) -> Result<Tensor> {
        let cfg = self.cfg;
        let w = |s: &str| format!("blk.{l}.{s}.weight");
        let h = self.b.rms_w(&w("attn_norm"), x, cfg.eps)?;
        let a = self.attention(l, &h)?;
        if cfg.is_spark() {
            let a = self.b.rms(&a, None, cfg.post_eps);
            return self.gated(l, "attn", x, &a);
        }
        let a = self.b.rms_w(&w("post_attention_norm"), &a, cfg.post_eps)?;
        Ok(rlx_expr!(x + a))
    }

    fn gated(&mut self, l: usize, site: &str, x: &Tensor, y: &Tensor) -> Result<Tensor> {
        let (al, be) = (
            self.b.w(&format!("blk.{l}.{site}_resid_alpha.weight"))?,
            self.b.w(&format!("blk.{l}.{site}_resid_beta.weight"))?,
        );
        Ok(rlx_expr!(x * al + y * be))
    }

    /// Router and latent input of layer `l`: `(z, expert ids, weights)`,
    /// `[t, latent]` and two `[t, k]`.
    fn route(&mut self, l: usize, m: &MoeConfig, h: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let eps = self.cfg.eps;
        let b = &mut self.b;
        let w = |s: &str| format!("blk.{l}.{s}");
        let logits = b.lin(&w("ffn_gate_inp.weight"), h)?;
        let bias = b.w(&w("exp_probs_b.bias"))?;
        let scores = rlx_expr!(sigmoid(logits));
        let idx = rlx_expr!(scores + bias).top_k(m.top_k);
        let picked = scores.gather_elements(&idx, 1);
        let (tiny, scale, ax) = (b.c(1e-15), b.c(m.route_scale), [1usize]);
        let weights = rlx_expr!(picked / (picked.sum(~ax, true) + tiny) * scale);
        let z = b.lin(&w("ffn_latent_down.weight"), h)?;
        let z = b.rms_w(&w("ffn_pre_exp_norm.weight"), &z, eps)?;
        Ok((z, idx, weights))
    }

    /// `x` after the feed-forward half, from the experts' latent sum.
    fn moe_block(&mut self, l: usize, x: &Tensor, sum: &Tensor) -> Result<Tensor> {
        let w = |s: &str| format!("blk.{l}.{s}.weight");
        let y = self.b.lin(&w("ffn_latent_up"), sum)?;
        let g = self.b.w(&w("post_ffw_norm"))?;
        let y = rlx_expr!(y * g);
        let y = self.b.rms(&y, None, self.cfg.post_eps);
        self.gated(l, "ffn", x, &y)
    }

    fn layer(&mut self, l: usize, x: &Tensor) -> Result<Tensor> {
        let cfg = self.cfg;
        let w = |s: &str| format!("blk.{l}.{s}.weight");
        let x = self.attention_block(l, x)?;
        let h = self.b.rms_w(&w("ffn_norm"), &x, cfg.eps)?;
        if let Some(m) = &cfg.moe {
            let (z, idx, weights) = self.route(l, m, &h)?;
            let banks = [
                self.b.bank(&w("ffn_gate_exps"))?,
                self.b.bank(&w("ffn_up_exps"))?,
                self.b.bank(&w("ffn_down_exps"))?,
            ];
            let g = self.b.w(&w("ffn_post_exp_norm"))?;
            let flat = [(self.t * m.top_k) as i64];
            let sum = experts(
                &mut self.b,
                &banks,
                &z,
                &idx.reshape(flat),
                &weights,
                &g,
                cfg.post_eps,
            );
            return self.moe_block(l, &x, &sum);
        }
        let mut p = self
            .b
            .lin_many(&[w("ffn_gate"), w("ffn_up")], &h)?
            .into_iter();
        let (gate, up) = (p.next().unwrap(), p.next().unwrap());
        let y = rlx_expr!(silu(gate) * up);
        let y = self.b.lin(&w("ffn_down"), &y)?;
        let y = self.b.rms_w(&w("post_ffw_norm"), &y, cfg.post_eps)?;
        Ok(rlx_expr!(x + y))
    }

    fn state_outputs(&self) -> (Tensor, Tensor) {
        let k = cat(&self.new_k.iter().collect::<Vec<_>>(), 0);
        let v = cat(&self.new_v.iter().collect::<Vec<_>>(), 0);
        (k, v)
    }
}

/// `Σ_j w_j · rms(E_{e_j}(z) · g)` per token: `z` `[t, latent]`, `eidx`
/// `[t · k]` into the banks, `weights` `[t, k]`.
fn experts(
    b: &mut Gb<'_>,
    banks: &[Bank; 3],
    z: &Tensor,
    eidx: &Tensor,
    weights: &Tensor,
    gain: &Tensor,
    eps: f32,
) -> Tensor {
    let (t, d) = (dims(z)[0] as i64, dims(z)[1] as i64);
    let k = dims(weights)[1] as i64;
    let zk = z
        .reshape([t, 1, d])
        .broadcast_to([t, k, d])
        .reshape([t * k, d]);
    let (g, u) = (banks[0].issue(&zk, eidx), banks[1].issue(&zk, eidx));
    let y = banks[2].issue(&rlx_expr!(silu(g) * u), eidx);
    let y = rlx_expr!(y * gain);
    let y = b.rms(&y, None, eps);
    let (col, ax) = ([t * k, 1], [1usize]);
    rlx_expr!(y * weights.reshape(~col))
        .reshape([t, k, d])
        .sum(ax, false)
}

fn head(b: &mut Gb<'_>, cfg: &MuseConfig, x: &Tensor) -> Result<Tensor> {
    let x = b.rms_w("output_norm.weight", x, cfg.eps)?;
    let logits = b.lin("output.weight", &x)?;
    let cap = cfg.logit_softcap;
    if cap <= 0.0 {
        let s = b.c(cfg.logit_scale);
        return Ok(rlx_expr!(logits * s));
    }
    let (s, c) = (b.c(cfg.logit_scale / cap), b.c(cap));
    Ok(rlx_expr!(tanh(logits * s) * c))
}

/// Every layer and the head in one graph. Output [`OUT`] is `[logit rows ·
/// vocab]` followed by the residual stream after each layer of `taps`
/// (`t · hidden` values each), or one zero when both are empty.
pub fn build_model(
    cfg: &MuseConfig,
    src: &MuseSource,
    packing: Packing,
    sizes: Sizes,
    taps: &[usize],
) -> Result<Built> {
    cfg.validate()?;
    let mut tr = Trunk::new("muse", cfg, src, packing, 0..cfg.layers, sizes)?;
    let last = (sizes.logits == Logits::Last).then(|| tr.b.declare(LAST, &[1]));
    let mut x = tr.b.input(X)?;
    let mut tapped = Vec::new();
    for l in 0..cfg.layers {
        x = tr.layer(l, &x)?;
        if taps.contains(&l) {
            tapped.push(x.clone());
        }
    }
    if tapped.len() != taps.len() {
        bail!(
            "muse: tap layers {taps:?} are not distinct layers of {}",
            cfg.layers
        );
    }
    let flat = |x: &Tensor| x.reshape([1, dims(x).iter().product::<usize>() as i64]);
    let mut parts = Vec::new();
    if sizes.logits != Logits::None {
        if let Some(last) = &last {
            x = rlx_expr!(x.gather(last, 0));
        }
        parts.push(flat(&head(&mut tr.b, cfg, &x)?));
    }
    parts.extend(tapped.iter().map(flat));
    if parts.is_empty() {
        parts.push(tr.b.synth("#nothing", vec![0.0], &[1, 1]));
    }
    let out = cat(&parts.iter().collect::<Vec<_>>(), 1);
    let (k, v) = tr.state_outputs();
    Ok(tr.b.finish(&[&out, &k, &v]))
}

/// Layer `l` of a mixture model up to its router. Output [`OUT`] is, per
/// token, `[x | z | expert ids | weights]`: `hidden + latent + 2k` values.
pub fn build_routed_layer(
    cfg: &MuseConfig,
    src: &MuseSource,
    packing: Packing,
    sizes: Sizes,
    l: usize,
) -> Result<Built> {
    let Some(m) = &cfg.moe else {
        bail!("muse: only mixture layers have a router");
    };
    let mut tr = Trunk::new("muse_routed_layer", cfg, src, packing, l..l + 1, sizes)?;
    let x = tr.b.input(X)?;
    let x = tr.attention_block(l, &x)?;
    let h =
        tr.b.rms_w(&format!("blk.{l}.ffn_norm.weight"), &x, cfg.eps)?;
    let (z, idx, weights) = tr.route(l, m, &h)?;
    let out = cat(&[&x, &z, &idx, &weights], 1);
    let (k, v) = tr.state_outputs();
    Ok(tr.b.finish(&[&out, &k, &v]))
}

pub const LATENT_SUM: &str = "sum";

/// The rest of layer `l`: `x` (after attention) and the experts' latent sum in,
/// the residual stream out.
pub fn build_layer_tail(
    cfg: &MuseConfig,
    src: &MuseSource,
    packing: Packing,
    t: usize,
    l: usize,
) -> Result<Built> {
    let latent = cfg.moe.as_ref().map_or(0, |m| m.latent);
    let mut b = Gb::new("muse_layer_tail", src, packing);
    let x = b.declare(X, &[t, cfg.hidden]);
    let sum = b.declare(LATENT_SUM, &[t, latent]);
    let mut tr = Trunk {
        b,
        cfg,
        t,
        slots: Vec::new(),
        first: l,
        new_k: Vec::new(),
        new_v: Vec::new(),
    };
    let y = tr.moe_block(l, &x, &sum)?;
    Ok(tr.b.finish(&[&y]))
}

pub fn build_head(cfg: &MuseConfig, src: &MuseSource, packing: Packing, t: usize) -> Result<Built> {
    let mut b = Gb::new("muse_head", src, packing);
    let x = b.declare(X, &[t, cfg.hidden]);
    let y = head(&mut b, cfg, &x)?;
    Ok(b.finish(&[&y]))
}

pub const EXPERT_IDX: &str = "eidx";
pub const EXPERT_W: &str = "weights";
pub const EXPERT_GAIN: &str = "gain";
/// Slot banks of [`build_experts`], gate / up / down.
pub const SLOT_BANKS: [&str; 3] = ["slots.gate#q", "slots.up#q", "slots.down#q"];

/// Per-slot factors of the banks, `[slots]`.
pub const SLOT_FACTORS: [&str; 3] = ["slots.gate.f", "slots.up.f", "slots.down.f"];

/// Type and bytes per expert of one slot bank (`F32`: transposed, dense).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SlotBank {
    pub dtype: rlx_gguf::GgmlType,
    pub bytes: usize,
}

/// The experts alone, over banks of `slots` experts the host fills before each
/// run: one graph serves every layer whose banks share types.
pub fn build_experts(
    cfg: &MuseConfig,
    src: &MuseSource,
    packing: Packing,
    t: usize,
    slots: usize,
    banks: [SlotBank; 3],
) -> Result<Built> {
    let Some(m) = &cfg.moe else {
        bail!("muse: no experts");
    };
    let mut b = Gb::new("muse_experts", src, packing);
    let z = b.declare(X, &[t, m.latent]);
    let eidx = b.declare(EXPERT_IDX, &[t * m.top_k]);
    let weights = b.declare(EXPERT_W, &[t, m.top_k]);
    let gain = b.declare(EXPERT_GAIN, &[m.latent]);
    let dims = [
        (m.inter, m.latent),
        (m.inter, m.latent),
        (m.latent, m.inter),
    ];
    let mut v = Vec::new();
    for (i, (sb, dim)) in banks.into_iter().zip(dims).enumerate() {
        let f = b.declare(SLOT_FACTORS[i], &[slots]);
        v.push(b.slot_bank(SLOT_BANKS[i], sb.dtype, slots, sb.bytes, dim, f)?);
    }
    let banks = [v[0].clone(), v[1].clone(), v[2].clone()];
    let y = experts(&mut b, &banks, &z, &eidx, &weights, &gain, cfg.post_eps);
    Ok(b.finish(&[&y]))
}
