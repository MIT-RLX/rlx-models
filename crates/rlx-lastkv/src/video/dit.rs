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

//! The causal Wan DiT: one compiled graph runs any block.
//!
//! The key axis has a fixed layout, masked per call:
//!
//! ```text
//!   [ own prefix (keepcap) | shared final-layer history (cap) | previous block | this block ]
//! ```
//!
//! * own prefix — layer `l`'s committed rows `j < min(keep, prev_start)`;
//! * shared history — final-layer rows `keep ≤ j < prev_start`;
//! * previous block — `own[l]` for rows below `keep`, else `α·final + (1−α)·own[l]`;
//! * this block — the queries' own keys.
//!
//! Each call also returns every layer's roped K and V for the block, which
//! [`History::commit`] files after the zero-timestep pass.

use anyhow::{Result, bail};
use rlx_flow::{BuiltModel, CompileProfile, Emit, ModelFlow, WeightSource, WeightStorage};
use rlx_ir::hir::HirMut;
use rlx_ir::op::{Activation, Op, RopeStyle};
use rlx_ir::{DType, HirGraphExt, HirNodeId, Shape};
use rlx_runtime::CompiledGraph;

use super::{Grid, WanConfig, patchify, rope_tables, timestep_embedding, unpatchify};

pub const PATCHES: &str = "patches";
pub const T_FREQ: &str = "t_freq";
pub const CONTEXT: &str = "context";
pub const ROPE_COS: &str = "rope_cos";
pub const ROPE_SIN: &str = "rope_sin";
pub const KEY_MASK: &str = "key_mask";
pub const BLEND_SEL: &str = "blend_sel";

/// Sizes fixed at build time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DitDims {
    /// One block's latent grid.
    pub block: Grid,
    /// Committed history capacity in rows: `(frames − block frames) · frame_tokens`.
    pub cap: usize,
    /// Own-prefix rows: `min(keep, cap)`.
    pub keepcap: usize,
}

impl DitDims {
    /// For a video of `frames` latent frames of `height × width` latents.
    pub fn new(cfg: &WanConfig, frames: usize, height: usize, width: usize) -> Result<Self> {
        if frames == 0 || !frames.is_multiple_of(cfg.frames_per_block) {
            bail!(
                "wan: latent frames ({frames}) must be a positive multiple of {}",
                cfg.frames_per_block
            );
        }
        if !height.is_multiple_of(2) || !width.is_multiple_of(2) {
            bail!("wan: latent height/width must be even");
        }
        let block = Grid {
            frames: cfg.frames_per_block,
            height,
            width,
        };
        let cap = (frames - cfg.frames_per_block) * block.frame_tokens();
        Ok(Self {
            block,
            cap,
            keepcap: cfg.keep_tokens.min(cap),
        })
    }
    pub fn n(&self) -> usize {
        self.block.tokens()
    }
    pub fn key_len(&self) -> usize {
        if self.cap == 0 {
            self.n()
        } else {
            self.keepcap + self.cap + 2 * self.n()
        }
    }
}

fn hist(which: &str, l: Option<usize>, kv: &str) -> String {
    match l {
        Some(l) => format!("{which}{l}.{kv}"),
        None => format!("{which}.{kv}"),
    }
}

/// Graph outputs: output 0 is the flow patches (`flow` values); outputs
/// `1 + 2l` and `2 + 2l` are layer `l`'s new K and V rows (`kv_rows` values
/// each), separate so a denoising call reads back only the flow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DitLayout {
    pub flow: usize,
    pub kv_rows: usize,
}

pub fn build_dit_flow(
    cfg: &WanConfig,
    weights: &mut dyn WeightSource,
    dims: DitDims,
    storage: WeightStorage,
) -> Result<(BuiltModel, DitLayout)> {
    cfg.validate()?;
    let (n, d, f) = (dims.n(), cfg.dim, DType::F32);
    let layout = DitLayout {
        flow: n * cfg.patch_out(),
        kv_rows: n * d,
    };
    let mut flow = ModelFlow::new("lastkv_wan_block")
        .with_profile(CompileProfile::llama32_prefill())
        .with_weight_storage(storage)
        .input(PATCHES, Shape::new(&[n, cfg.patch_in()], f))
        .input(T_FREQ, Shape::new(&[dims.block.frames, cfg.freq_dim], f))
        .input(CONTEXT, Shape::new(&[cfg.text_len, cfg.text_dim], f))
        .input(ROPE_COS, Shape::new(&[n, cfg.head_dim() / 2], f))
        .input(ROPE_SIN, Shape::new(&[n, cfg.head_dim() / 2], f));
    if dims.cap > 0 {
        flow = flow
            .input(KEY_MASK, Shape::new(&[1, dims.key_len()], f))
            .input(BLEND_SEL, Shape::new(&[n, 1], f));
        for kv in ["k", "v"] {
            flow = flow
                .input(hist("deep", None, kv), Shape::new(&[1, dims.cap, d], f))
                .input(hist("deep_prev", None, kv), Shape::new(&[1, n, d], f));
            for l in 0..cfg.num_layers {
                flow = flow
                    .input(
                        hist("pre", Some(l), kv),
                        Shape::new(&[1, dims.keepcap, d], f),
                    )
                    .input(hist("prev", Some(l), kv), Shape::new(&[1, n, d], f));
            }
        }
    }
    let c = *cfg;
    let flow_len = layout.flow;
    flow = flow.plugin_named("wan_block", move |emit, _prev| {
        let out = emit_block(emit, &c, dims)?;
        Ok(Some(emit.wrap(out, Shape::new(&[1, flow_len], DType::F32))))
    });
    let built = flow.output("flow").build_with(weights, None)?;
    Ok((built, layout))
}

/// `x @ W^T + b`, `x` 2-D.
fn linear(emit: &mut Emit<'_>, key: &str, x: HirNodeId) -> Result<HirNodeId> {
    let w = emit.load_matrix(&format!("{key}.weight"), true)?;
    let b = emit.load_param(&format!("{key}.bias"), false)?;
    let mut gb = HirMut::new(emit.hir());
    let y = gb.mm(x, w);
    Ok(gb.add(y, b))
}

struct Shared {
    ones: HirNodeId,
    zeros: HirNodeId,
    one: HirNodeId,
    cos: HirNodeId,
    sin: HirNodeId,
    ctx: HirNodeId,
    ctx_mask: HirNodeId,
    self_mask: HirNodeId,
    sel: Option<HirNodeId>,
    deep: Option<[HirNodeId; 2]>,
    deep_prev: Option<[HirNodeId; 2]>,
}

/// Per-frame modulation `[F, dim]` broadcast to the block's `[N, dim]` rows.
fn per_frame(gb: &mut HirMut<'_>, m: HirNodeId, frames: usize, s: usize, d: usize) -> HirNodeId {
    let m = gb.reshape_(m, vec![frames as i64, 1, d as i64]);
    let m = gb.expand_(m, vec![frames as i64, s as i64, d as i64]);
    gb.reshape_(m, vec![(frames * s) as i64, d as i64])
}

fn emit_block(emit: &mut Emit<'_>, cfg: &WanConfig, dims: DitDims) -> Result<HirNodeId> {
    let (n, d, nf) = (dims.n(), cfg.dim, dims.block.frames);
    let s = dims.block.frame_tokens();
    let (nh, hd) = (cfg.num_heads, cfg.head_dim());
    let input = |emit: &Emit<'_>, name: &str| emit.flow_input(name).map(|v| v.hir_id());

    let ones = emit.synth_param("wan.ones", vec![1.0; d], Shape::new(&[d], DType::F32));
    let zeros = emit.synth_zeros("wan.zeros", d);
    let one = emit.synth_param("wan.one", vec![1.0], Shape::new(&[1], DType::F32));
    let ctx_mask = emit.synth_param(
        "wan.ctx_mask",
        vec![1.0; cfg.text_len],
        Shape::new(&[1, cfg.text_len], DType::F32),
    );
    let self_mask = if dims.cap == 0 {
        emit.synth_param(
            "wan.self_mask",
            vec![1.0; n],
            Shape::new(&[1, n], DType::F32),
        )
    } else {
        input(emit, KEY_MASK)?
    };
    let pair = |emit: &Emit<'_>, which: &str| -> Result<[HirNodeId; 2]> {
        Ok([
            input(emit, &hist(which, None, "k"))?,
            input(emit, &hist(which, None, "v"))?,
        ])
    };
    let (sel, deep, deep_prev) = if dims.cap > 0 {
        (
            Some(input(emit, BLEND_SEL)?),
            Some(pair(emit, "deep")?),
            Some(pair(emit, "deep_prev")?),
        )
    } else {
        (None, None, None)
    };

    // Text embedding: Linear → tanh-GELU → Linear over the zero-padded context.
    let ctx_in = input(emit, CONTEXT)?;
    let c1 = linear(emit, "text_embedding.0", ctx_in)?;
    let c1 = HirMut::new(emit.hir()).gelu_approx(c1);
    let ctx = linear(emit, "text_embedding.2", c1)?;

    // Time embedding (per frame) and its 6-way projection.
    let tf = input(emit, T_FREQ)?;
    let e = linear(emit, "time_embedding.0", tf)?;
    let e = HirMut::new(emit.hir()).silu(e);
    let e = linear(emit, "time_embedding.2", e)?;
    let e_act = HirMut::new(emit.hir()).silu(e);
    let e0 = linear(emit, "time_projection.1", e_act)?; // [F, 6·dim]

    // Patch embedding: Conv3d (1,2,2)/(1,2,2) as a matmul over patch rows.
    let pw = emit.load_param("patch_embedding.weight", false)?;
    let pb = emit.load_param("patch_embedding.bias", false)?;
    let patches = input(emit, PATCHES)?;
    let mut x = {
        let mut gb = HirMut::new(emit.hir());
        let w = gb.reshape_(pw, vec![d as i64, cfg.patch_in() as i64]);
        let w = gb.transpose_(w, vec![1, 0]);
        let y = gb.mm(patches, w);
        gb.add(y, pb)
    };

    let cos = input(emit, ROPE_COS)?;
    let sin = input(emit, ROPE_SIN)?;
    let sh = Shared {
        ones,
        zeros,
        one,
        cos,
        sin,
        ctx,
        ctx_mask,
        self_mask,
        sel,
        deep,
        deep_prev,
    };

    let alphas = emit.load_param("prev_block_alphas", false)?; // [L, heads]
    let mut kv_out = Vec::with_capacity(2 * cfg.num_layers);
    for l in 0..cfg.num_layers {
        let p = format!("blocks.{l}");
        let m = emit.load_param(&format!("{p}.modulation"), false)?; // [1, 6, dim]
        let mods: Vec<HirNodeId> = {
            let mut gb = HirMut::new(emit.hir());
            let m = gb.reshape_(m, vec![1, (6 * d) as i64]);
            let all = gb.add(m, e0);
            (0..6).map(|i| gb.narrow_(all, 1, i * d, d)).collect()
        };
        // Self-attention on the modulated LayerNorm.
        let h = {
            let mut gb = HirMut::new(emit.hir());
            let nx = gb.ln(x, sh.ones, sh.zeros, cfg.eps);
            let sc = gb.add(mods[1], sh.one);
            let sc = per_frame(&mut gb, sc, nf, s, d);
            let sf = per_frame(&mut gb, mods[0], nf, s, d);
            let y = gb.mul(nx, sc);
            gb.add(y, sf)
        };
        let alpha = {
            let mut gb = HirMut::new(emit.hir());
            let a = gb.narrow_(alphas, 0, l, 1);
            let shape = gb.shape(a).clone();
            let a = gb.add_node(Op::Activation(Activation::Sigmoid), vec![a], shape);
            let a = gb.reshape_(a, vec![nh as i64, 1]);
            let a = gb.expand_(a, vec![nh as i64, hd as i64]);
            gb.reshape_(a, vec![1, 1, d as i64])
        };
        let (y, k_new, v_new) = self_attention(emit, cfg, &sh, dims, l, h, alpha)?;
        kv_out.push(k_new);
        kv_out.push(v_new);
        {
            let mut gb = HirMut::new(emit.hir());
            let g = per_frame(&mut gb, mods[2], nf, s, d);
            let y = gb.mul(y, g);
            x = gb.add(x, y);
        }
        // Cross-attention (norm3 is an affine LayerNorm).
        let g3 = emit.load_param(&format!("{p}.norm3.weight"), false)?;
        let b3 = emit.load_param(&format!("{p}.norm3.bias"), false)?;
        let h = HirMut::new(emit.hir()).ln(x, g3, b3, cfg.eps);
        let y = cross_attention(emit, cfg, &sh, &p, h, n)?;
        x = HirMut::new(emit.hir()).add(x, y);
        // FFN on the second modulated LayerNorm.
        let h = {
            let mut gb = HirMut::new(emit.hir());
            let nx = gb.ln(x, sh.ones, sh.zeros, cfg.eps);
            let sc = gb.add(mods[4], sh.one);
            let sc = per_frame(&mut gb, sc, nf, s, d);
            let sf = per_frame(&mut gb, mods[3], nf, s, d);
            let y = gb.mul(nx, sc);
            gb.add(y, sf)
        };
        let f1 = linear(emit, &format!("{p}.ffn.0"), h)?;
        let f1 = HirMut::new(emit.hir()).gelu_approx(f1);
        let y = linear(emit, &format!("{p}.ffn.2"), f1)?;
        let mut gb = HirMut::new(emit.hir());
        let g = per_frame(&mut gb, mods[5], nf, s, d);
        let y = gb.mul(y, g);
        x = gb.add(x, y);
    }

    // Head: modulated LayerNorm (shift, scale from `modulation + e`) → Linear.
    let hm = emit.load_param("head.modulation", false)?; // [1, 2, dim]
    let h = {
        let mut gb = HirMut::new(emit.hir());
        let hm = gb.reshape_(hm, vec![1, (2 * d) as i64]);
        let e2 = gb.concat_(vec![e, e], 1);
        let all = gb.add(hm, e2);
        let shift = gb.narrow_(all, 1, 0, d);
        let scale = gb.narrow_(all, 1, d, d);
        let nx = gb.ln(x, sh.ones, sh.zeros, cfg.eps);
        let sc = gb.add(scale, sh.one);
        let sc = per_frame(&mut gb, sc, nf, s, d);
        let sf = per_frame(&mut gb, shift, nf, s, d);
        let y = gb.mul(nx, sc);
        gb.add(y, sf)
    };
    let out = linear(emit, "head.head", h)?;
    for (i, t) in kv_out.into_iter().enumerate() {
        let t = HirMut::new(emit.hir()).reshape_(t, vec![1, (n * d) as i64]);
        let kv = ["k", "v"][i % 2];
        emit.state
            .side_outputs
            .push((format!("blocks.{}.{kv}", i / 2), t));
    }
    Ok(HirMut::new(emit.hir()).reshape_(out, vec![1, (n * cfg.patch_out()) as i64]))
}

/// Returns `(attention output [N, dim], roped k [N, dim], v [N, dim])`.
fn self_attention(
    emit: &mut Emit<'_>,
    cfg: &WanConfig,
    sh: &Shared,
    dims: DitDims,
    l: usize,
    h: HirNodeId,
    alpha: HirNodeId,
) -> Result<(HirNodeId, HirNodeId, HirNodeId)> {
    let (n, d) = (dims.n(), cfg.dim);
    let (nh, hd) = (cfg.num_heads, cfg.head_dim());
    let p = format!("blocks.{l}.self_attn");
    let q = linear(emit, &format!("{p}.q"), h)?;
    let k = linear(emit, &format!("{p}.k"), h)?;
    let v = linear(emit, &format!("{p}.v"), h)?;
    let gq = emit.load_param(&format!("{p}.norm_q.weight"), false)?;
    let gk = emit.load_param(&format!("{p}.norm_k.weight"), false)?;
    let input = |emit: &Emit<'_>, name: &str| emit.flow_input(name).map(|v| v.hir_id());
    let hist_l = if dims.cap > 0 {
        Some([
            input(emit, &hist("pre", Some(l), "k"))?,
            input(emit, &hist("pre", Some(l), "v"))?,
            input(emit, &hist("prev", Some(l), "k"))?,
            input(emit, &hist("prev", Some(l), "v"))?,
        ])
    } else {
        None
    };
    let mut gb = HirMut::new(emit.hir());
    let q = gb.rms_norm(q, gq, sh.zeros, cfg.eps);
    let k = gb.rms_norm(k, gk, sh.zeros, cfg.eps);
    let q = gb.reshape_(q, vec![1, n as i64, d as i64]);
    let k = gb.reshape_(k, vec![1, n as i64, d as i64]);
    let v = gb.reshape_(v, vec![1, n as i64, d as i64]);
    let q = gb.rope_styled(q, sh.cos, sh.sin, hd, RopeStyle::GptJ);
    let k = gb.rope_styled(k, sh.cos, sh.sin, hd, RopeStyle::GptJ);

    let (keys, vals) = match hist_l {
        None => (k, v),
        Some([pk, pv, ok, ov]) => {
            let sel = gb.expand_(sh.sel.unwrap(), vec![n as i64, d as i64]);
            let sel = gb.reshape_(sel, vec![1, n as i64, d as i64]);
            let not_sel = gb.sub(sh.one, sel);
            let one_minus_a = gb.sub(sh.one, alpha);
            let [dk, dv] = sh.deep.unwrap();
            let [dpk, dpv] = sh.deep_prev.unwrap();
            let mut blend = |src: HirNodeId, own: HirNodeId| {
                let a = gb.mul(alpha, src);
                let b = gb.mul(one_minus_a, own);
                let mix = gb.add(a, b);
                let mix = gb.mul(sel, mix);
                let keep = gb.mul(not_sel, own);
                gb.add(mix, keep)
            };
            let bk = blend(dpk, ok);
            let bv = blend(dpv, ov);
            (
                gb.concat_(vec![pk, dk, bk, k], 1),
                gb.concat_(vec![pv, dv, bv, v], 1),
            )
        }
    };
    let shape = Shape::new(&[1, n, d], DType::F32);
    let y = gb.attention(q, keys, vals, sh.self_mask, nh, hd, shape);
    let y = gb.reshape_(y, vec![n as i64, d as i64]);
    let k_out = gb.reshape_(k, vec![n as i64, d as i64]);
    let v_out = gb.reshape_(v, vec![n as i64, d as i64]);
    let o = linear(emit, &format!("{p}.o"), y)?;
    Ok((o, k_out, v_out))
}

fn cross_attention(
    emit: &mut Emit<'_>,
    cfg: &WanConfig,
    sh: &Shared,
    p: &str,
    h: HirNodeId,
    n: usize,
) -> Result<HirNodeId> {
    let (d, tl) = (cfg.dim, cfg.text_len);
    let p = format!("{p}.cross_attn");
    let q = linear(emit, &format!("{p}.q"), h)?;
    let k = linear(emit, &format!("{p}.k"), sh.ctx)?;
    let v = linear(emit, &format!("{p}.v"), sh.ctx)?;
    let gq = emit.load_param(&format!("{p}.norm_q.weight"), false)?;
    let gk = emit.load_param(&format!("{p}.norm_k.weight"), false)?;
    let y = {
        let mut gb = HirMut::new(emit.hir());
        let q = gb.rms_norm(q, gq, sh.zeros, cfg.eps);
        let k = gb.rms_norm(k, gk, sh.zeros, cfg.eps);
        let q = gb.reshape_(q, vec![1, n as i64, d as i64]);
        let k = gb.reshape_(k, vec![1, tl as i64, d as i64]);
        let v = gb.reshape_(v, vec![1, tl as i64, d as i64]);
        let shape = Shape::new(&[1, n, d], DType::F32);
        let y = gb.attention(q, k, v, sh.ctx_mask, cfg.num_heads, cfg.head_dim(), shape);
        gb.reshape_(y, vec![n as i64, d as i64])
    };
    linear(emit, &format!("{p}.o"), y)
}

/// One prompt's committed history, in the fixed layout the graph reads.
#[derive(Debug, Clone)]
pub struct History {
    /// Names this history's contents: new on creation and on every commit
    /// (a clone keeps it, since it holds the same rows), so a graph that
    /// holds the history on the device knows when to upload it again.
    stamp: u64,
    dims: DitDims,
    layers: usize,
    dim: usize,
    keep: usize,
    /// Committed rows.
    pub rows: usize,
    deep: [Vec<f32>; 2],
    pre: Vec<[Vec<f32>; 2]>,
    prev: Vec<[Vec<f32>; 2]>,
}

impl History {
    pub fn new(cfg: &WanConfig, dims: DitDims) -> Self {
        let (n, d) = (dims.n(), cfg.dim);
        let z = |r: usize| vec![0f32; r * d];
        Self {
            stamp: next_stamp(),
            dims,
            layers: cfg.num_layers,
            dim: d,
            keep: cfg.keep_tokens,
            rows: 0,
            deep: [z(dims.cap), z(dims.cap)],
            pre: (0..cfg.num_layers)
                .map(|_| [z(dims.keepcap), z(dims.keepcap)])
                .collect(),
            prev: (0..cfg.num_layers).map(|_| [z(n), z(n)]).collect(),
        }
    }

    /// The key mask and blend selector for a block starting at `self.rows`.
    fn mask_and_sel(&self) -> (Vec<f32>, Vec<f32>) {
        let (n, cap, keepcap) = (self.dims.n(), self.dims.cap, self.dims.keepcap);
        let mut mask = vec![0f32; self.dims.key_len()];
        let mut sel = vec![0f32; n];
        if self.rows > 0 {
            let prev_start = self.rows - n;
            for (j, m) in mask[..keepcap].iter_mut().enumerate() {
                *m = (j < self.keep.min(prev_start)) as u8 as f32;
            }
            for (j, m) in mask[keepcap..keepcap + cap].iter_mut().enumerate() {
                *m = (j >= self.keep && j < prev_start) as u8 as f32;
            }
            for m in &mut mask[keepcap + cap..keepcap + cap + n] {
                *m = 1.0;
            }
            for (r, s) in sel.iter_mut().enumerate() {
                *s = (prev_start + r >= self.keep) as u8 as f32;
            }
        }
        for m in &mut mask[keepcap + cap + n..] {
            *m = 1.0;
        }
        (mask, sel)
    }

    /// File a commit pass's per-layer K/V (`kv` = the packed tail after the
    /// flow) as the next block.
    pub fn commit(&mut self, kv: &[f32]) -> Result<()> {
        let (n, d) = (self.dims.n(), self.dim);
        if self.rows + n > self.dims.cap {
            bail!("wan: history is full ({} rows)", self.dims.cap);
        }
        if kv.len() != 2 * self.layers * n * d {
            bail!("wan: commit expects {} K/V values", 2 * self.layers * n * d);
        }
        let s = self.rows;
        let rows = |l: usize, i: usize| &kv[(2 * l + i) * n * d..][..n * d];
        let last = self.layers - 1;
        for i in 0..2 {
            self.deep[i][s * d..(s + n) * d].copy_from_slice(rows(last, i));
        }
        for l in 0..self.layers {
            for i in 0..2 {
                let src = rows(l, i);
                let end = (s + n).min(self.dims.keepcap);
                if s < end {
                    self.pre[l][i][s * d..end * d].copy_from_slice(&src[..(end - s) * d]);
                }
                self.prev[l][i].copy_from_slice(src);
            }
        }
        self.rows += n;
        self.stamp = next_stamp();
        Ok(())
    }
}

fn next_stamp() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// One compiled block graph and the history it holds on the device.
struct Slot {
    graph: CompiledGraph,
    /// [`History::stamp`] of the history bound as device-resident inputs.
    stamp: Option<u64>,
    last_used: u64,
}

/// A compiled block graph.
pub struct WanDit {
    pub cfg: WanConfig,
    pub dims: DitDims,
    /// One compiled graph per history kept on the device (the conditional
    /// and unconditional prompts alternate every step); the graphs share
    /// one copy of the weights.
    slots: Vec<Slot>,
    layout: DitLayout,
    calls: u64,
}

impl WanDit {
    /// `graphs`: copies of the block graph, one per history to keep on the
    /// device (at least one).
    pub fn new(
        cfg: WanConfig,
        dims: DitDims,
        graphs: Vec<CompiledGraph>,
        layout: DitLayout,
    ) -> Self {
        assert!(!graphs.is_empty(), "wan: WanDit needs a block graph");
        Self {
            cfg,
            dims,
            slots: graphs
                .into_iter()
                .map(|graph| Slot {
                    graph,
                    stamp: None,
                    last_used: 0,
                })
                .collect(),
            layout,
            calls: 0,
        }
    }

    /// Copies of the block graph, one per history kept on the device.
    pub fn graph_copies(&self) -> usize {
        self.slots.len()
    }

    /// The slot already holding history `stamp`, else the least recently
    /// used one.
    fn slot_for(&mut self, stamp: u64) -> usize {
        self.calls += 1;
        let i = self
            .slots
            .iter()
            .position(|s| s.stamp == Some(stamp))
            .unwrap_or_else(|| {
                (0..self.slots.len())
                    .min_by_key(|&i| self.slots[i].last_used)
                    .unwrap_or(0)
            });
        self.slots[i].last_used = self.calls;
        i
    }

    /// Run one block: `latents` `[C, F, H, W]`, the same `timestep` for every
    /// frame, `context` the zero-padded `[text_len, text_dim]` prompt.
    /// Returns `(flow [C, F, H, W], per-layer K/V for [`History::commit`])`.
    pub fn run(
        &mut self,
        history: &History,
        latents: &[f32],
        timestep: f32,
        context: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let (flow, kv) = self.run_reading(history, latents, timestep, context, true)?;
        Ok((flow, kv.unwrap_or_default()))
    }

    /// [`Self::run`] for a denoising call: reads back only the flow, not the
    /// per-layer K/V.
    pub fn run_flow(
        &mut self,
        history: &History,
        latents: &[f32],
        timestep: f32,
        context: &[f32],
    ) -> Result<Vec<f32>> {
        Ok(self
            .run_reading(history, latents, timestep, context, false)?
            .0)
    }

    fn run_reading(
        &mut self,
        history: &History,
        latents: &[f32],
        timestep: f32,
        context: &[f32],
        with_kv: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let (cfg, dims) = (self.cfg, self.dims);
        let g = dims.block;
        if latents.len() != cfg.in_dim * g.frames * g.height * g.width {
            bail!(
                "wan: block latents must be [{}, {}, {}, {}]",
                cfg.in_dim,
                g.frames,
                g.height,
                g.width
            );
        }
        if context.len() != cfg.text_len * cfg.text_dim {
            bail!("wan: context must be [{}, {}]", cfg.text_len, cfg.text_dim);
        }
        let start_frame = history.rows / g.frame_tokens();
        let patches = patchify(&g, cfg.in_dim, latents);
        let tf = timestep_embedding(cfg.freq_dim, &vec![timestep; g.frames]);
        let (cos, sin) = rope_tables(cfg.head_dim(), &g, start_frame);
        let mut inputs: Vec<(String, Vec<f32>)> = Vec::new();
        let mut refs: Vec<(&str, &[f32])> = vec![
            (PATCHES, &patches),
            (T_FREQ, &tf),
            (CONTEXT, context),
            (ROPE_COS, &cos),
            (ROPE_SIN, &sin),
        ];
        if dims.cap > 0 {
            let (n, d) = (dims.n(), cfg.dim);
            let (mask, sel) = history.mask_and_sel();
            inputs.push((KEY_MASK.into(), mask));
            inputs.push((BLEND_SEL.into(), sel));
            for (name, data) in &inputs {
                refs.push((name.as_str(), data.as_slice()));
            }
            let si = self.slot_for(history.stamp);
            // The history inputs change only on a commit: bind them as
            // device-resident inputs once per history state, not every call.
            let resident = self.slots[si].stamp == Some(history.stamp);
            let mut hist_inputs: Vec<(String, Vec<f32>)> = Vec::new();
            let mut names: Vec<(String, &[f32])> = Vec::new();
            if !resident {
                let ps = history.rows.saturating_sub(n);
                for (i, kv) in ["k", "v"].into_iter().enumerate() {
                    let dp = if history.rows > 0 {
                        history.deep[i][ps * d..history.rows * d].to_vec()
                    } else {
                        vec![0f32; n * d]
                    };
                    hist_inputs.push((hist("deep_prev", None, kv), dp));
                }
                for (i, kv) in ["k", "v"].into_iter().enumerate() {
                    names.push((hist("deep", None, kv), history.deep[i].as_slice()));
                    for l in 0..cfg.num_layers {
                        names.push((hist("pre", Some(l), kv), history.pre[l][i].as_slice()));
                        names.push((hist("prev", Some(l), kv), history.prev[l][i].as_slice()));
                    }
                }
                let slot = &mut self.slots[si];
                let bound = hist_inputs
                    .iter()
                    .map(|(n, v)| (n.as_str(), v.as_slice()))
                    .chain(names.iter().map(|(n, v)| (n.as_str(), *v)))
                    .all(|(n, v)| slot.graph.bind_gpu_handle(n, v));
                slot.stamp = bound.then_some(history.stamp);
                if bound {
                    names.clear();
                    hist_inputs.clear();
                }
            }
            for (name, data) in &hist_inputs {
                refs.push((name.as_str(), data.as_slice()));
            }
            let out = run_graph(&mut self.slots[si].graph, refs, &names, with_kv)?;
            return self.split(out);
        }
        let out = run_graph(&mut self.slots[0].graph, refs, &[], with_kv)?;
        self.split(out)
    }

    /// Unpatchify the flow and, when read, pack the K/V outputs as
    /// [`History::commit`] takes them: per layer, K rows then V rows.
    fn split(&self, out: Vec<Vec<f32>>) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let (l, layout) = (self.cfg.num_layers, self.layout);
        if out.first().is_none_or(|f| f.len() != layout.flow) {
            bail!("wan: block graph flow output has the wrong length");
        }
        let flow = unpatchify(&self.dims.block, self.cfg.out_dim, &out[0]);
        if out.len() == 1 {
            return Ok((flow, None));
        }
        if out.len() != 1 + 2 * l || out[1..].iter().any(|t| t.len() != layout.kv_rows) {
            bail!("wan: block graph K/V outputs have the wrong shape");
        }
        Ok((flow, Some(out[1..].concat())))
    }
}

fn run_graph<'a>(
    graph: &mut CompiledGraph,
    mut refs: Vec<(&'a str, &'a [f32])>,
    owned: &'a [(String, &'a [f32])],
    with_kv: bool,
) -> Result<Vec<Vec<f32>>> {
    for (n, d) in owned {
        refs.push((n.as_str(), d));
    }
    let out = graph.run_read_outputs(&refs, (!with_kv).then_some(&[0usize][..]));
    if out.is_empty() {
        bail!("wan: block graph produced no output");
    }
    Ok(out)
}
