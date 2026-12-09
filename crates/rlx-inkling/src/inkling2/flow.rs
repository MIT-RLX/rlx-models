// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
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

//! One graph for Inkling 2: `t` new tokens on top of cached state, written
//! with the `rlx!` expression DSL ([`rlx_tensor::rlx_expr`]).
//!
//! Prefill and decode are the same graph at different `t`. Every layer
//! application (48 for Mini: 6 prelude + 3 × 12 core + 6 coda) owns a cache
//! slot — K / V rows and the last `K − 1` inputs of its four short
//! convolutions — passed in as inputs; the graph returns the slot's new rows
//! and convolution tails beside the logits, and the host keeps them
//! ([`crate::inkling2::session`]).
//!
//! Per application (layer `l`, names as in llama.cpp `inkling2.cpp`):
//!
//! ```text
//! inputs  = mix(blocks, x; attn_res_query)       1 query (SWA) or 3 (Q, K, V)
//!           [control(input_j, message_j)]       looped passes ≥ 1
//!           rms · attn_norm  |  rms · attn_{q,k,v}_inp_norm
//! q = clip(scale·W_q x_q)·τ       k = clip(conv(W_k x_k))    v = rms(conv(W_v x_v))
//! r = clip(scale·W_r x_q)·τ       bias[q,k] = (r_q · P)[dist]  (0 past the extent)
//! attn = softmax([qkᵀ/√d + bias + mask, sink(x_q)])[:-1] · v · σ(W_g x_q)
//! o = conv(W_o attn)                  layer starts a block: blocks += x; x = o
//!                                     otherwise:            x = x + o
//! h = rms · ffn_norm(mix(blocks, x; ffn_res_query) [→ control])
//! x = x + conv(moe(h))
//! ```
//!
//! `τ = 1 + α·ln(max(1, (pos+1)/floor))` on full-attention layers only; convs
//! are causal depthwise with a residual, scaled `1/√(K+1)` (`1/√(2K+1)` for
//! the full layers' K/V convs, which add per-token taps projected from the
//! input). The MoE is a sigmoid router (bias for selection only, weights
//! renormalized × `route_scale`) over `softcap(g)·σ(g)·softcap(u)` experts.

use crate::inkling2::config::{Application, Inkling2Config};
use crate::inkling2::source::{CTRL, Inkling2Source, PackedBytes};
use anyhow::{Result, anyhow, bail};
use rlx_ir::quant::QuantScheme;
use rlx_tensor::{DType, Graph, GraphScope, Shape, Tensor, cat, rlx_expr};
use std::collections::HashMap;

pub const X_INPUT: &str = "x";
/// `[t, 1]`: 1 where a row of `x` is an image feature (taken as is, no
/// embedding norm), 0 for token embeddings.
pub const RAW_INPUT: &str = "raw";
pub const TAU_INPUT: &str = "tau";
pub const TAIL_INPUT: &str = "conv_tail_idx";
pub const LAST_INPUT: &str = "last_idx";
/// Additive mask, relative-bias distance index and in-extent flag, per kind.
pub const TABLES: [&str; 3] = ["mask", "rel", "keep"];

/// Which attention a cache slot runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    Swa,
    Full,
}

impl Kind {
    pub fn of(cfg: &Inkling2Config, layer: usize) -> Self {
        if cfg.swa[layer] {
            Kind::Swa
        } else {
            Kind::Full
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Kind::Swa => "swa",
            Kind::Full => "full",
        }
    }
}

pub fn table_input(kind: Kind, table: &str) -> String {
    format!("{}.{table}", kind.name())
}

pub fn slot_input(slot: usize, what: &str) -> String {
    format!("s{slot}.{what}")
}

/// Every slot's cached K rows, stacked head-major: `[ChunkLayout::cache_rows,
/// kv_row]`, slot `s` at rows `SlotOut::row ..` as `[kv_heads, cap, head_dim]`
/// (row `row + h·cap + p` = head `h` at cache position `p`, a ring for
/// sliding-window slots). Attention then reads it with no transpose: V as is,
/// K through `Sᵀ = K·qᵀ`. Bound once as a resident handle where the backend
/// keeps one.
pub const K_STATE: &str = "k_all";
/// The V rows, laid out as [`K_STATE`].
pub const V_STATE: &str = "v_all";

/// Static sizes of one compiled chunk graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChunkShape {
    /// New tokens per run.
    pub t: usize,
    /// Cached rows of the sliding-window slots.
    pub cap_swa: usize,
    /// Cached rows of the full-attention slots.
    pub cap_full: usize,
    /// Logits for every row (tests) instead of the row at `last_idx`.
    pub all_logits: bool,
    /// Omit the final residual mix / norm / unembedding head (for intermediate
    /// prefill chunks whose logits are discarded).
    pub skip_logits: bool,
}

impl ChunkShape {
    pub fn cap(&self, kind: Kind) -> usize {
        match kind {
            Kind::Swa => self.cap_swa,
            Kind::Full => self.cap_full,
        }
    }
}

/// Where one slot's state sits.
///
/// Outputs: 0 = `[logits; conv tails]` packed in one row, 1 / 2 = the new K /
/// V rows of every slot, one per (token, head): slot rows from
/// [`SlotOut::new_row`], `new_row + j·kv_heads + h`, clipped / normalized,
/// zero past `head_dim`.
#[derive(Debug, Clone)]
pub struct SlotOut {
    pub slot: usize,
    pub kind: Kind,
    pub kv_width: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub channels: usize,
    /// First row of the slot's cache in [`K_STATE`] / [`V_STATE`].
    pub row: usize,
    /// First row of the slot's new rows in outputs 1 / 2.
    pub new_row: usize,
    /// `[K-1, channels]` new convolution tails, in output 0.
    pub conv: usize,
}

pub const OUT_PACKED: usize = 0;
pub const OUT_K: usize = 1;
pub const OUT_V: usize = 2;

#[derive(Debug, Clone)]
pub struct ChunkLayout {
    pub shape: ChunkShape,
    pub logit_rows: usize,
    pub vocab: usize,
    pub slots: Vec<SlotOut>,
    /// Length of output 0.
    pub total: usize,
    /// Row width of the K / V state: the widest head.
    pub kv_row: usize,
    /// Rows of the K / V state: every slot's cache, stacked.
    pub cache_rows: usize,
}

impl ChunkLayout {
    pub fn new(cfg: &Inkling2Config, shape: ChunkShape) -> Self {
        let logit_rows = if shape.skip_logits {
            0
        } else if shape.all_logits {
            shape.t
        } else {
            1
        };
        let mut off = logit_rows * cfg.unpadded_vocab;
        let (mut row, mut new_row) = (0, 0);
        let mut slots = Vec::new();
        let mut apps = cfg.applications();
        apps.sort_by_key(|a| a.slot);
        for a in apps {
            let kind = Kind::of(cfg, a.layer);
            let ch = cfg.conv_channels(a.layer);
            let (kv, hd) = (cfg.kv_heads[a.layer], cfg.head_dim[a.layer]);
            let s = SlotOut {
                slot: a.slot,
                kind,
                kv_width: kv * hd,
                kv_heads: kv,
                head_dim: hd,
                channels: ch,
                row,
                new_row,
                conv: off,
            };
            off += (cfg.conv_k - 1) * ch;
            row += kv * shape.cap(kind);
            new_row += shape.t * kv;
            slots.push(s);
        }
        Self {
            shape,
            logit_rows,
            vocab: cfg.unpadded_vocab,
            kv_row: slots.iter().map(|s| s.head_dim).max().unwrap_or(0),
            cache_rows: row,
            slots,
            total: off,
        }
    }
}

/// A built chunk graph with the weights it binds.
pub struct ChunkGraph {
    pub graph: Graph,
    /// f32 params by name.
    pub params: HashMap<String, Vec<f32>>,
    /// Packed quant blobs (`U8`) by name, read at upload.
    pub packed: Vec<(String, PackedBytes)>,
    pub layout: ChunkLayout,
}

fn f32s(dims: &[usize]) -> Shape {
    Shape::new(dims, DType::F32)
}

fn dims(t: &Tensor) -> Vec<usize> {
    t.shape().dims().iter().map(|d| d.unwrap_static()).collect()
}

#[derive(Clone)]
enum Bank {
    /// `[E, in, out]` f32.
    Dense(Tensor),
    Packed(Tensor, QuantScheme, usize),
    /// MLX-format codes with decoded group scales and zero biases.
    Mlx {
        codes: Tensor,
        scales: Tensor,
        biases: Tensor,
        scheme: QuantScheme,
        out: usize,
    },
}

impl Bank {
    fn issue(&self, x: &Tensor, eidx: &Tensor) -> Tensor {
        match self {
            Bank::Dense(w) => x.grouped_matmul(w, eidx),
            Bank::Packed(wq, scheme, out) => x.dequant_grouped_matmul(wq, eidx, *scheme, *out),
            Bank::Mlx {
                codes,
                scales,
                biases,
                scheme,
                out,
            } => x.dequant_grouped_matmul_mlx(codes, scales, biases, eidx, *scheme, *out),
        }
    }
}

/// Graph-building state for one chunk.
struct Builder<'a> {
    s: GraphScope,
    src: &'a Inkling2Source,
    cfg: &'a Inkling2Config,
    shape: ChunkShape,
    params: HashMap<String, Vec<f32>>,
    packed: Vec<(String, PackedBytes)>,
    loaded: HashMap<String, Tensor>,
    scalars: HashMap<u32, Tensor>,
    banks: HashMap<String, Bank>,
    /// Fused sibling projections (`lin_many`): weight and column widths.
    fused: HashMap<String, (Tensor, Vec<usize>)>,
    /// Slot → first row in the K / V state.
    cache_row: HashMap<usize, usize>,
    kv_row: usize,
}

impl Builder<'_> {
    /// Slot `slot`'s cache, `[kv, cap, hd]` (a contiguous row range), out of
    /// the stacked head-major `state`.
    fn cache(
        &mut self,
        state: &str,
        slot: usize,
        cap: usize,
        kv: usize,
        hd: usize,
    ) -> Result<Tensor> {
        let all = self.input(state)?;
        let rows = all.narrow(0, self.cache_row[&slot], kv * cap);
        let rows = if hd == self.kv_row {
            rows
        } else {
            rows.narrow(1, 0, hd)
        };
        Ok(rows.reshape([kv as i64, cap as i64, hd as i64]))
    }

    /// `x` (`[rows, w]`) zero-padded to the state row width.
    fn pad_row(&mut self, x: &Tensor, rows: usize, w: usize) -> Tensor {
        if w == self.kv_row {
            return x.clone();
        }
        let pad = self.kv_row - w;
        let z = self.synth(
            &format!("\0zero.{rows}x{pad}"),
            vec![0.0; rows * pad],
            &[rows, pad],
        );
        cat(&[x, &z], 1)
    }

    fn t(&self) -> usize {
        self.shape.t
    }

    /// Rank-0 constant (broadcasts in elementwise ops).
    fn c(&mut self, v: f32) -> Tensor {
        if let Some(t) = self.scalars.get(&v.to_bits()) {
            return t.clone();
        }
        let t = self.s.scalar(v as f64);
        self.scalars.insert(v.to_bits(), t.clone());
        t
    }

    /// An f32 param of `data`, registered once under `name`.
    fn synth(&mut self, name: &str, data: Vec<f32>, shape: &[usize]) -> Tensor {
        if let Some(t) = self.loaded.get(name) {
            return t.clone();
        }
        let t = self.s.param(name, f32s(shape));
        self.params.insert(name.to_string(), data);
        self.loaded.insert(name.to_string(), t.clone());
        t
    }

    /// Canonical weight `key` (transposed when 2-D and asked).
    fn w(&mut self, key: &str, transpose: bool) -> Result<Tensor> {
        let name = if transpose {
            format!("{key}\0t")
        } else {
            key.to_string()
        };
        if let Some(t) = self.loaded.get(&name) {
            return Ok(t.clone());
        }
        let (mut data, mut shape) = self.src.tensor(key)?;
        if transpose && shape.len() == 2 {
            let (r, c) = (shape[0], shape[1]);
            let mut o = vec![0f32; r * c];
            for i in 0..r {
                for j in 0..c {
                    o[j * r + i] = data[i * c + j];
                }
            }
            data = o;
            shape = vec![c, r];
        }
        Ok(self.synth(&name, data, &shape))
    }

    /// `x · Wᵀ` for the `[out, in]` weight `key`, packed when stored packed.
    fn lin(&mut self, key: &str, x: &Tensor) -> Result<Tensor> {
        let blob = format!("{key}\0q");
        if let Some(Bank::Packed(wq, scheme, out)) = self.banks.get(&blob) {
            return Ok(x.dequant_matmul(wq, *scheme, *out));
        }
        if let Some((bytes, scheme, out_dim)) = self.src.packed_linear_ref(key)? {
            let wq = self.s.param(&blob, Shape::new(&[bytes.len()], DType::U8));
            self.packed.push((blob.clone(), bytes));
            self.banks
                .insert(blob, Bank::Packed(wq.clone(), scheme, out_dim));
            return Ok(x.dequant_matmul(&wq, scheme, out_dim));
        }
        let w = self.w(key, true)?;
        Ok(rlx_expr!(x @ w))
    }

    /// `x · Wᵀ` for each `(key, x)`. Dense weights reading the same input
    /// are concatenated here into one `[in, Σ out]` weight: left to the
    /// compiler, that sibling fusion concatenates them inside every
    /// executable, a copy per executable that the weight-sharing scope cannot
    /// share (≈ 0.6 GB per executable per 6 layers of Inkling-2-Mini).
    fn lin_many(&mut self, req: &[(String, &Tensor)]) -> Result<Vec<Tensor>> {
        let mut out: Vec<Option<Tensor>> = vec![None; req.len()];
        let mut groups: Vec<(rlx_ir::NodeId, Vec<usize>)> = Vec::new();
        for (i, (key, x)) in req.iter().enumerate() {
            if self.src.is_packed_linear(key) {
                out[i] = Some(self.lin(key, x)?);
                continue;
            }
            match groups.iter_mut().find(|(id, _)| *id == x.id()) {
                Some((_, g)) => g.push(i),
                None => groups.push((x.id(), vec![i])),
            }
        }
        for (_, g) in groups {
            if g.len() == 1 {
                out[g[0]] = Some(self.lin(&req[g[0]].0, req[g[0]].1)?);
                continue;
            }
            let name = format!(
                "{}\0cat",
                g.iter()
                    .map(|&i| req[i].0.as_str())
                    .collect::<Vec<_>>()
                    .join("+")
            );
            let (w, widths) = match self.fused.get(&name) {
                Some(f) => f.clone(),
                None => {
                    let mut widths = Vec::with_capacity(g.len());
                    let parts: Vec<(Vec<f32>, Vec<usize>)> = g
                        .iter()
                        .map(|&i| self.src.tensor(&req[i].0))
                        .collect::<Result<_>>()?;
                    let k = parts[0].1[1];
                    if parts.iter().any(|(_, sh)| sh.len() != 2 || sh[1] != k) {
                        bail!("inkling2: projections fused on one input disagree on its width");
                    }
                    let total: usize = parts.iter().map(|(_, sh)| sh[0]).sum();
                    // [out_j, in] row-major each → [in, Σ out] row-major.
                    let mut cat_w = vec![0f32; k * total];
                    let mut col = 0;
                    for (data, sh) in &parts {
                        let o = sh[0];
                        for r in 0..o {
                            for c in 0..k {
                                cat_w[c * total + col + r] = data[r * k + c];
                            }
                        }
                        col += o;
                        widths.push(o);
                    }
                    let t = self.synth(&name, cat_w, &[k, total]);
                    self.fused.insert(name, (t.clone(), widths.clone()));
                    (t, widths)
                }
            };
            let x = req[g[0]].1;
            let y = rlx_expr!(x @ w);
            let mut col = 0;
            for (&i, &o) in g.iter().zip(&widths) {
                out[i] = Some(y.narrow(1, col, o));
                col += o;
            }
        }
        Ok(out.into_iter().map(Option::unwrap).collect())
    }

    /// An expert bank and, for packed ones, its per-expert factor.
    fn bank(&mut self, key: &str) -> Result<(Bank, Option<Tensor>)> {
        if let Some(b) = self.banks.get(key).cloned() {
            let scale = self.loaded.get(&format!("{key}\0s")).cloned();
            return Ok((b, scale));
        }
        let (bank, scale) = match self.src.packed_bank_ref(key)? {
            Some((p, bytes)) => {
                let name = format!("{key}\0q");
                let wq = self.s.param(&name, Shape::new(&[bytes.len()], DType::U8));
                let b = p.bank;
                self.packed.push((name, bytes));
                let scale = p.scale.map(|s| {
                    let n = s.len();
                    self.synth(&format!("{key}\0s"), s, &[n])
                });
                let bank = match p.mlx_scales {
                    Some(gs) => {
                        let shape = [
                            b.num_experts,
                            b.out_dim,
                            gs.len() / (b.num_experts * b.out_dim),
                        ];
                        let zeros = vec![0f32; gs.len()];
                        Bank::Mlx {
                            codes: wq,
                            scales: self.synth(&format!("{key}\0gs"), gs, &shape),
                            biases: self.synth(&format!("{key}\0gb"), zeros, &shape),
                            scheme: b.scheme,
                            out: b.out_dim,
                        }
                    }
                    None => Bank::Packed(wq, b.scheme, b.out_dim),
                };
                (bank, scale)
            }
            None => {
                // Dense banks carry their per-expert factor already.
                let (data, shape) = self.src.tensor(key)?;
                let (e, out, inp) = (shape[0], shape[1], shape[2]);
                let mut t = vec![0f32; data.len()];
                for x in 0..e {
                    for o in 0..out {
                        for i in 0..inp {
                            t[(x * inp + i) * out + o] = data[(x * out + o) * inp + i];
                        }
                    }
                }
                (Bank::Dense(self.synth(key, t, &[e, inp, out])), None)
            }
        };
        self.banks.insert(key.to_string(), bank.clone());
        Ok((bank, scale))
    }

    fn input(&mut self, name: &str) -> Result<Tensor> {
        self.loaded
            .get(&format!("\0in.{name}"))
            .cloned()
            .ok_or_else(|| anyhow!("inkling2: input `{name}` not declared"))
    }

    fn declare(&mut self, name: &str, shape: &[usize]) {
        let t = self.s.input(name, f32s(shape));
        self.loaded.insert(format!("\0in.{name}"), t);
    }

    /// Unweighted RMS norm over the last axis.
    fn rms(&mut self, x: &Tensor, eps: f32) -> Tensor {
        let w = *dims(x).last().unwrap();
        let one = self.synth(&format!("inkling2.ones.{w}"), vec![1.0; w], &[w]);
        let zero = self.synth(&format!("inkling2.zeros.{w}"), vec![0.0; w], &[w]);
        rlx_expr!(x.rms_norm(one, zero, ~eps))
    }

    fn rms_w(&mut self, key: &str, x: &Tensor) -> Result<Tensor> {
        let g = self.w(key, false)?;
        let w = self.cfg.hidden;
        let zero = self.synth(&format!("inkling2.zeros.{w}"), vec![0.0; w], &[w]);
        let eps = self.cfg.eps;
        Ok(rlx_expr!(x.rms_norm(g, zero, ~eps)))
    }

    fn softcap(&mut self, x: &Tensor, cap: f32) -> Tensor {
        let (c, inv) = (self.c(cap), self.c(1.0 / cap));
        rlx_expr!(tanh(x * inv) * c)
    }

    /// Scale each row of the last axis down to an L2 norm of at most `thr`,
    /// after the optional per-head scale.
    fn clip(&mut self, x: &Tensor, scale: Option<&str>, thr: f32) -> Result<Tensor> {
        let x = match scale {
            Some(k) => {
                let s = self.w(k, false)?;
                rlx_expr!(x * s)
            }
            None => x.clone(),
        };
        let (thr, tiny, one) = (self.c(thr), self.c(1e-6), self.c(1.0));
        let last = [dims(&x).len() - 1];
        Ok(rlx_expr!(x * minimum(thr / (sqrt((x * x).sum(~last, true)) + tiny), one)))
    }

    /// Depth attention over `[blocks…, cur]` (each `[t, D]`) with queries
    /// `q` (`[n_q, D]` or `[D]`): `[t, n_q, D]` mixes of the normalized states.
    fn mix(&mut self, blocks: &[Tensor], cur: &Tensor, q: &Tensor) -> Tensor {
        let (t, d) = (self.t() as i64, self.cfg.hidden as i64);
        let n = blocks.len() as i64 + 1;
        let parts: Vec<Tensor> = blocks
            .iter()
            .chain(std::iter::once(cur))
            .map(|b| b.reshape(vec![t, 1, d]))
            .collect();
        let st = cat(&parts.iter().collect::<Vec<_>>(), 1);
        let st = self.rms(&st, 1e-6);
        let nq = dims(q).iter().product::<usize>() as i64 / d;
        let (qt, flat) = (q.reshape([nq, d]).transpose([1, 0]), st.reshape([t * n, d]));
        let inv = self.c(1.0 / (d as f32).sqrt());
        let (sh, pt) = ([t, n, nq], [0usize, 2, 1]);
        rlx_expr!((((flat @ qt) * inv).reshape(~sh).softmax(1)).transpose(~pt) @ st)
    }

    fn mix_key(&mut self, blocks: &[Tensor], cur: &Tensor, key: &str) -> Result<Tensor> {
        let q = self.w(key, false)?;
        Ok(self.mix(blocks, cur, &q))
    }

    /// Row `j` of a `[t, n, D]` mix as `[t, D]`.
    fn pick(&self, m: &Tensor, j: usize) -> Tensor {
        let sh = [self.t() as i64, self.cfg.hidden as i64];
        rlx_expr!(m.narrow(1, ~j, 1).reshape(~sh))
    }

    /// Causal depthwise conv with residual over `x` `[t, C]`, history `state`
    /// `[K-1, C]`, taps `[C, K]` at `wkey` (column `K-1` = current token),
    /// optional per-head dynamic taps `[t, heads·K]`. Returns
    /// `(out, [history; x])` — the tail the host keeps is gathered from the
    /// second.
    fn conv(
        &mut self,
        x: &Tensor,
        state: &Tensor,
        wkey: &str,
        dynamic: Option<(&Tensor, usize)>,
    ) -> Result<(Tensor, Tensor)> {
        let (k, t) = (self.cfg.conv_k, self.t());
        let w = self.w(wkey, true)?; // [K, C]
        let c = dims(x)[1];
        let xx = cat(&[state, x], 0);
        let mut out = x.clone();
        for j in 0..k {
            out = rlx_expr!(out + xx.narrow(0, ~j, ~t) * w.narrow(0, ~j, 1));
        }
        if let Some((dynw, heads)) = dynamic {
            let hd = c / heads;
            let (taps, win, flat) = (
                [t as i64, heads as i64, k as i64],
                [t as i64, heads as i64, hd as i64],
                [t as i64, c as i64],
            );
            for lag in 0..k {
                let back = k - 1 - lag;
                out = rlx_expr!(
                    out + (xx.narrow(0, ~back, ~t).reshape(~win)
                        * dynw.reshape(~taps).narrow(2, ~lag, 1))
                    .reshape(~flat)
                );
            }
        }
        let taps = if dynamic.is_some() { 2 * k + 1 } else { k + 1 };
        let s = self.c(1.0 / (taps as f32).sqrt());
        Ok((rlx_expr!(out * s), xx))
    }

    /// `(1 − tanh(F h))·cur + tanh(G h)·msg`, `h = D [rms(cur); rms(msg)]`.
    fn control(&mut self, layer: usize, ctrl: &str, cur: &Tensor, msg: &Tensor) -> Result<Tensor> {
        let (a, b) = (self.rms(cur, 1e-6), self.rms(msg, 1e-6));
        let p = |s: &str| format!("blk.{layer}.loop_{ctrl}_ctrl_{s}.weight");
        let h = self.lin(&p("down"), &cat(&[&a, &b], 1))?;
        let gain = self.lin(&p("gain"), &h)?;
        let forget = self.lin(&p("forget"), &h)?;
        Ok(rlx_expr!(cur - tanh(forget) * cur + tanh(gain) * msg))
    }
}

/// Graph outputs of one application, besides the new residual stream.
struct SlotRows {
    k: Tensor,
    v: Tensor,
    /// `[history; inputs]` of the K, V, attention-out and FFN-out convs.
    conv: Vec<Tensor>,
}

fn attention(
    b: &mut Builder<'_>,
    app: Application,
    ins: &[Tensor; 3],
) -> Result<(Tensor, SlotRows)> {
    let cfg = b.cfg;
    let (l, t) = (app.layer, b.t());
    let (h, kv, hd, dr) = (cfg.heads[l], cfg.kv_heads[l], cfg.head_dim[l], cfg.d_rel);
    let kvw = kv * hd;
    let kind = Kind::of(cfg, l);
    let full = kind == Kind::Full;
    let n = b.shape.cap(kind) + t;
    let w = |s: &str| format!("blk.{l}.{s}");
    let cap = b.shape.cap(kind);
    let cache_k = b.cache(K_STATE, app.slot, cap, kv, hd)?; // [kv, cap, hd]
    let cache_v = b.cache(V_STATE, app.slot, cap, kv, hd)?;
    let state = b.input(&slot_input(app.slot, "conv"))?;
    let mask = b.input(&table_input(kind, "mask"))?;
    let rel_idx = b.input(&table_input(kind, "rel"))?;
    let keep = b.input(&table_input(kind, "keep"))?;
    let (st_k, st_v, st_o) = (
        state.narrow(1, 0, kvw),
        state.narrow(1, kvw, kvw),
        state.narrow(1, 2 * kvw, cfg.hidden),
    );

    let [xq, xk, xv] = ins;
    // Every projection of the three inputs at once (one fused weight per
    // distinct input, see `lin_many`): q, k, v, rel, sink, gate (+ the full
    // layers' K/V conv-tap projections).
    let mut req = vec![
        (w("attn_q.weight"), xq),
        (w("attn_k.weight"), xk),
        (w("attn_v.weight"), xv),
        (w("attn_rel.weight"), xq),
        (w("attn_sink_proj.weight"), xq),
        (w("attn_gate.weight"), xq),
    ];
    if full {
        req.push((w("attn_k_conv_proj.weight"), xk));
        req.push((w("attn_v_conv_proj.weight"), xv));
    }
    let mut proj_out = b.lin_many(&req)?.into_iter();
    let mut next = || proj_out.next().unwrap();
    let (q, k, v, r, sinks, gate) = (next(), next(), next(), next(), next(), next());
    let (dk, dv) = if full {
        (Some(next()), Some(next()))
    } else {
        (None, None)
    };
    let (k, tail_k) = b.conv(
        &k,
        &st_k,
        &w("attn_k_conv.weight"),
        dk.as_ref().map(|d| (d, kv)),
    )?;
    let (v, tail_v) = b.conv(
        &v,
        &st_v,
        &w("attn_v_conv.weight"),
        dv.as_ref().map(|d| (d, kv)),
    )?;

    let (ti, hi, kvi, hdi, dri) = (t as i64, h as i64, kv as i64, hd as i64, dr as i64);
    let mut q3 = b.clip(
        &q.reshape(vec![ti, hi, hdi]),
        Some(&w("attn_q_clip.weight")),
        cfg.qk_clip,
    )?;
    let k3 = b.clip(&k.reshape(vec![ti, kvi, hdi]), None, cfg.qk_clip)?;
    let v3 = b.rms(&v.reshape(vec![ti, kvi, hdi]), cfg.eps);
    let mut r3 = b.clip(
        &r.reshape(vec![ti, hi, dri]),
        Some(&w("attn_rel_clip.weight")),
        cfg.rel_clip,
    )?;
    if full {
        let tau = b.input(TAU_INPUT)?.reshape(vec![ti, 1, 1]);
        q3 = rlx_expr!(q3 * tau);
        r3 = rlx_expr!(r3 * tau);
    }
    let proj = b.w(&w("attn_rel_bias.weight"), true)?; // [d_rel, extent]
    let ext = dims(&proj)[1] as i64;
    let inv = b.c(1.0 / (hd as f32).sqrt());

    let flat = [ti, kvw as i64];
    let (k_new, v_new) = (k3.reshape(flat), v3.reshape(flat));
    let (ni, capi) = (n as i64, cap as i64);
    let gi = (h / kv) as i64;
    // Grouped attention without repeating K/V per query head: queries grouped
    // by their KV head (head = kv·g + j), `[t, h, hd]` → `[kv, g·t, hd]`; the
    // cache and the new rows are scored apart so neither is copied whole.
    let (q4, p_q, qg_s) = ([ti, kvi, gi, hdi], [1usize, 2, 0, 3], [kvi, gi * ti, hdi]);
    let qg = rlx_expr!(q3.reshape(~q4).transpose(~p_q).reshape(~qg_s));
    let (n3, p_kt, p_v, p_21) = (
        [ti, kvi, hdi],
        [1usize, 2, 0],
        [1usize, 0, 2],
        [0usize, 2, 1],
    );
    let (sc, sn) = ([hi, ti, capi], [hi, ti, ti]);
    // Sᵀ = K·qᵀ: the cache is read as stored; only the small `[kv, cap, g·t]`
    // product is transposed.
    let s_cache = rlx_expr!((cache_k @ qg.transpose(~p_21)).transpose(~p_21).reshape(~sc));
    let s_new = rlx_expr!((qg @ k_new.reshape(~n3).transpose(~p_kt)).reshape(~sn));
    let raw = cat(&[&s_cache, &s_new], 2); // [h, t, n]
    let p_hnd = [1usize, 0, 2];
    // Relative bias: project r on the profile table, then gather by distance.
    let (pr, pb) = ([1, dri, ext], [hi, dri, ext]);
    let (ir, ib) = ([1, ti, ni], [hi, ti, ni]);
    let table = rlx_expr!(r3.transpose(~p_hnd) @ proj.reshape(~pr).broadcast_to(~pb));
    let idx = rlx_expr!(rel_idx.reshape(~ir).broadcast_to(~ib));
    let bias = rlx_expr!(table.gather_elements(idx, 2) * keep);
    let scores = rlx_expr!(raw * inv + bias + mask);
    // The sink is one more logit per query with a zero value.
    let (sink_col, p_10) = ([hi, ti, 1], [1usize, 0]);
    let sinks = rlx_expr!(sinks.transpose(~p_10).reshape(~sink_col));
    let probs = cat(&[&scores, &sinks], 2).softmax(-1).narrow(2, 0, n);
    let pg_s = [kvi, gi * ti, ni];
    let pg = probs.reshape(pg_s);
    let (p_c, p_n) = (pg.narrow(2, 0, cap), pg.narrow(2, cap, t));
    let og = rlx_expr!(
        p_c @ cache_v + p_n @ v_new.reshape(~n3).transpose(~p_v)
    ); // [kv, g·t, hd]
    let (o4, p_o) = ([kvi, gi, ti, hdi], [2usize, 0, 1, 3]);
    let out_flat = [ti, (h * hd) as i64];
    let o = rlx_expr!(og.reshape(~o4).transpose(~p_o).reshape(~out_flat));
    let o = rlx_expr!(o * sigmoid(gate));
    let o = b.lin(&w("attn_output.weight"), &o)?;
    let (o, tail_o) = b.conv(&o, &st_o, &w("attn_post_conv.weight"), None)?;
    Ok((
        o,
        SlotRows {
            k: k_new,
            v: v_new,
            conv: vec![tail_k, tail_v, tail_o],
        },
    ))
}

fn moe(b: &mut Builder<'_>, l: usize, x: &Tensor) -> Result<Tensor> {
    let cfg = b.cfg;
    let (k, inter) = (cfg.top_k, cfg.moe_inter);
    let w = |s: &str| format!("blk.{l}.{s}");
    let logits = b.lin(&w("ffn_gate_inp.weight"), x)?; // [t, E]
    let bias = b.w(&w("exp_probs_b.bias"), false)?;
    let (gu, s_gu) = b.bank(&w("ffn_gate_up_exps.weight"))?;
    let (dn, s_dn) = b.bank(&w("ffn_down_exps.weight"))?;
    let (tiny, route) = (b.c(1e-20), b.c(cfg.route_scale));
    let (t, d) = (b.t() as i64, cfg.hidden as i64);
    let tk = t * k as i64;

    let scores = rlx_expr!(sigmoid(logits));
    let idx = rlx_expr!((scores + bias).top_k(~k));
    let picked = rlx_expr!(scores.gather_elements(idx, 1));
    let ax1 = [1usize];
    let wts = rlx_expr!(picked / (picked.sum(~ax1, true) + tiny) * route);
    // All k routed slots at once: row r = token r / k, slot r % k — one
    // gate/up and one down expert matmul per layer instead of k of each.
    let (rows, col, xb, xs) = ([tk], [tk, 1], [t, 1, d], [t, k as i64, d]);
    let flat_x = [tk, d];
    let eidx = rlx_expr!(idx.reshape(~rows));
    let xk = rlx_expr!(x.reshape(~xb).broadcast_to(~xs).reshape(~flat_x));
    let mut y = gu.issue(&xk, &eidx);
    if let Some(s) = &s_gu {
        y = rlx_expr!(y * s.gather(eidx, 0).reshape(~col));
    }
    let (gate, up) = (y.narrow(1, 0, inter), y.narrow(1, inter, inter));
    let a = b.softcap(&gate, cfg.gate_softcap);
    let u = b.softcap(&up, cfg.up_softcap);
    let hidden = rlx_expr!(a * sigmoid(gate) * u);
    let mut y = dn.issue(&hidden, &eidx);
    if let Some(s) = &s_dn {
        y = rlx_expr!(y * s.gather(eidx, 0).reshape(~col));
    }
    let y = rlx_expr!(y * wts.reshape(~col));
    Ok(rlx_expr!(y.reshape(~xs).sum(~ax1, false)))
}

/// One layer application. `msgs` (`[t, 4, D]`) on looped passes ≥ 1.
fn layer(
    b: &mut Builder<'_>,
    app: Application,
    cur: Tensor,
    blocks: &mut Vec<Tensor>,
    msgs: Option<&Tensor>,
    rows: &mut HashMap<usize, SlotRows>,
) -> Result<Tensor> {
    let cfg = b.cfg;
    let l = app.layer;
    let swa = cfg.swa[l];
    let w = |s: &str| format!("blk.{l}.{s}");
    let inp = cur.clone();
    let mut ins = [cur.clone(), cur.clone(), cur.clone()];
    if l > 0 {
        let m = b.mix_key(blocks, &cur, &w("attn_res_query.weight"))?;
        for (j, x) in ins.iter_mut().enumerate() {
            *x = b.pick(&m, if swa { 0 } else { j });
        }
    }
    if let Some(m) = msgs {
        for (j, x) in ins.iter_mut().enumerate() {
            let msg = b.pick(m, j);
            *x = b.control(l, CTRL[j], x, &msg)?;
        }
    }
    if swa {
        let key = w("attn_norm.weight");
        for x in ins.iter_mut() {
            *x = b.rms_w(&key, x)?;
        }
    } else {
        for (x, n) in ins.iter_mut().zip(["q", "k", "v"]) {
            *x = b.rms_w(&w(&format!("attn_{n}_inp_norm.weight")), x)?;
        }
    }
    let (o, mut slot) = attention(b, app, &ins)?;
    let cur = if l.is_multiple_of(cfg.block) {
        blocks.push(inp);
        o
    } else {
        rlx_expr!(inp + o)
    };
    let m = b.mix_key(blocks, &cur, &w("ffn_res_query.weight"))?;
    let mut h = b.pick(&m, 0);
    if let Some(m) = msgs {
        let msg = b.pick(m, 3);
        h = b.control(l, CTRL[3], &h, &msg)?;
    }
    let h = b.rms_w(&w("ffn_norm.weight"), &h)?;
    let h = moe(b, l, &h)?;
    let kvw = cfg.kv_width(l);
    let st_f = b
        .input(&slot_input(app.slot, "conv"))?
        .narrow(1, 2 * kvw + cfg.hidden, cfg.hidden);
    let (h, tail_f) = b.conv(&h, &st_f, &w("ffn_post_conv.weight"), None)?;
    slot.conv.push(tail_f);
    rows.insert(app.slot, slot);
    Ok(rlx_expr!(cur + h))
}

/// Build the chunk graph and gather the weights it binds.
pub fn build_chunk_graph(
    cfg: &Inkling2Config,
    src: &Inkling2Source,
    shape: ChunkShape,
) -> Result<ChunkGraph> {
    cfg.validate()?;
    if shape.t == 0 || shape.cap_swa == 0 || shape.cap_full == 0 {
        bail!("inkling2: chunk sizes must be positive, got {shape:?}");
    }
    if shape.skip_logits && shape.all_logits {
        bail!("inkling2: skip_logits is incompatible with all_logits");
    }
    let (t, d) = (shape.t, cfg.hidden);
    let layout = ChunkLayout::new(cfg, shape);
    let mut b = Builder {
        s: GraphScope::new("inkling2_chunk"),
        src,
        cfg,
        shape,
        params: HashMap::new(),
        packed: Vec::new(),
        loaded: HashMap::new(),
        scalars: HashMap::new(),
        banks: HashMap::new(),
        fused: HashMap::new(),
        cache_row: layout.slots.iter().map(|s| (s.slot, s.row)).collect(),
        kv_row: layout.kv_row,
    };
    b.declare(X_INPUT, &[t, d]);
    b.declare(RAW_INPUT, &[t, 1]);
    b.declare(TAU_INPUT, &[t, 1]);
    b.declare(TAIL_INPUT, &[cfg.conv_k - 1]);
    if !shape.all_logits && !shape.skip_logits {
        b.declare(LAST_INPUT, &[1]);
    }
    for kind in [Kind::Swa, Kind::Full] {
        if (0..cfg.layers).any(|l| Kind::of(cfg, l) == kind) {
            for tb in TABLES {
                b.declare(&table_input(kind, tb), &[t, shape.cap(kind) + t]);
            }
        }
    }
    b.declare(K_STATE, &[layout.cache_rows, layout.kv_row]);
    b.declare(V_STATE, &[layout.cache_rows, layout.kv_row]);
    for s in &layout.slots {
        b.declare(&slot_input(s.slot, "conv"), &[cfg.conv_k - 1, s.channels]);
    }

    let x = b.input(X_INPUT)?;
    let raw = b.input(RAW_INPUT)?;
    let normed = b.rms_w("token_embd_norm.weight", &x)?;
    let mut cur = rlx_expr!(normed + raw * (x - normed));
    let mut blocks: Vec<Tensor> = Vec::new();
    let mut rows: HashMap<usize, SlotRows> = HashMap::new();
    let apps = cfg.applications();
    // Prelude, then the looped core (extra passes restart from the prelude
    // output and read the previous pass through messages), then the coda.
    let mut prelude: Option<(Tensor, Vec<Tensor>)> = None;
    let mut i = 0;
    while i < apps.len() {
        let a = apps[i];
        let Some(lp) = cfg
            .looped
            .filter(|lp| (lp.start..lp.end).contains(&a.layer))
        else {
            cur = layer(&mut b, a, cur, &mut blocks, None, &mut rows)?;
            i += 1;
            continue;
        };
        if a.pass == 0 {
            prelude = Some((cur.clone(), blocks.clone()));
        }
        let bank = if a.pass > 0 {
            let (p, pb) = prelude
                .clone()
                .ok_or_else(|| anyhow!("loop without prelude"))?;
            let bank = (blocks[pb.len() + 1..].to_vec(), cur.clone());
            cur = p;
            blocks = pb;
            Some(bank)
        } else {
            None
        };
        for a in &apps[i..i + lp.core()] {
            let msgs = match &bank {
                Some((bb, out)) => {
                    let key = format!("blk.{}.loop_msg_query.weight", a.layer);
                    Some(b.mix_key(bb, out, &key)?)
                }
                None => None,
            };
            cur = layer(&mut b, *a, cur, &mut blocks, msgs.as_ref(), &mut rows)?;
        }
        i += lp.core();
    }

    let tail = b.input(TAIL_INPUT)?;
    let flat = |x: &Tensor| x.reshape([1, dims(x).iter().product::<usize>() as i64]);
    let mut parts: Vec<Tensor> = Vec::new();
    if !shape.skip_logits {
        let q = b.w("output_res_query.weight", false)?;
        let m = b.mix(&blocks, &cur, &q);
        let mut hfin = b.pick(&m, 0);
        if !shape.all_logits {
            let last = b.input(LAST_INPUT)?;
            hfin = rlx_expr!(hfin.gather(last, 0));
        }
        let hfin = b.rms_w("output_norm.weight", &hfin)?;
        let mut logits = b.lin("output.weight", &hfin)?;
        if cfg.logit_softcap > 0.0 {
            logits = b.softcap(&logits, cfg.logit_softcap);
        }
        let logits = logits.narrow(1, 0, cfg.unpadded_vocab);
        parts.push(flat(&logits));
    }
    let (mut new_k, mut new_v) = (Vec::new(), Vec::new());
    for s in &layout.slots {
        let r = rows
            .get(&s.slot)
            .ok_or_else(|| anyhow!("inkling2: slot {} never ran", s.slot))?;
        // `[t, kv·hd]` → one row per (token, head): `[t·kv, hd]`.
        let (nr, hd) = (shape.t * s.kv_heads, s.head_dim);
        let hm = [nr as i64, hd as i64];
        let (kh, vh) = (r.k.reshape(hm), r.v.reshape(hm));
        new_k.push(b.pad_row(&kh, nr, hd));
        new_v.push(b.pad_row(&vh, nr, hd));
        let tails: Vec<Tensor> = r
            .conv
            .iter()
            .map(|xx| rlx_expr!(xx.gather(tail, 0)))
            .collect();
        parts.push(flat(&cat(&tails.iter().collect::<Vec<_>>(), 1)));
    }
    let out = cat(&parts.iter().collect::<Vec<_>>(), 1);
    let out_k = cat(&new_k.iter().collect::<Vec<_>>(), 0);
    let out_v = cat(&new_v.iter().collect::<Vec<_>>(), 0);
    let Builder {
        mut s,
        params,
        packed,
        ..
    } = b;
    s.set_outputs([out.id(), out_k.id(), out_v.id()]);
    Ok(ChunkGraph {
        graph: s.finish(),
        params,
        packed,
        layout,
    })
}
