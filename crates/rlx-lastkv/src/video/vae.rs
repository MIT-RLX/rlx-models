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

//! The Wan 2.1 VAE decoder (`Wan2.1_VAE.pth`), streamed like the reference:
//! one latent frame per run, each causal 3-D convolution carrying the last two
//! frames of its input to the next run.
//!
//! A `kt × kh × kw` causal convolution is one 2-D convolution over the
//! `kt` frames stacked on the channel axis. The first latent frame decodes to
//! one video frame (the temporal upsamplers pass it through); every later one
//! to four. Two graphs: [`Chunk::First`] and [`Chunk::Next`].

use anyhow::{Context, Result, bail};
use rlx_core::flow_util::compile_built;
use rlx_flow::{BuiltModel, CompileProfile, Emit, ModelFlow, WeightSource, WeightStorage};
use rlx_ir::hir::HirMut;
use rlx_ir::op::{BinaryOp, Op};
use rlx_ir::{DType, HirGraphExt, HirNodeId, Shape};
use rlx_runtime::{CompiledGraph, Device};

/// `_video_vae` hyper-parameters (the decoder half).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VaeConfig {
    pub dim: usize,
    pub z_dim: usize,
    pub dim_mult: Vec<usize>,
    pub num_res_blocks: usize,
    /// Per upsampling stage, whether it also doubles time.
    pub temporal_upsample: Vec<bool>,
}

impl VaeConfig {
    /// Wan 2.1: `dim=96, z_dim=16, dim_mult=[1,2,4,4]`, temporal ×4.
    pub fn wan21() -> Self {
        Self {
            dim: 96,
            z_dim: 16,
            dim_mult: vec![1, 2, 4, 4],
            num_res_blocks: 2,
            temporal_upsample: vec![true, true, false],
        }
    }
    fn dims(&self) -> Vec<usize> {
        let mut v = vec![self.dim * self.dim_mult[self.dim_mult.len() - 1]];
        v.extend(self.dim_mult.iter().rev().map(|m| self.dim * m));
        v
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Chunk {
    /// The first latent frame (no temporal upsampling).
    First,
    /// Every later latent frame.
    Next,
}

pub const Z: &str = "z";

/// One cached causal conv: its input name, channels and spatial size.
#[derive(Debug, Clone, PartialEq, Eq)]
struct CacheSlot {
    name: String,
    channels: usize,
    height: usize,
    width: usize,
}

struct Ctx {
    frames: usize,
    height: usize,
    width: usize,
    chunk: Chunk,
    slots: Vec<CacheSlot>,
    cache_out: Vec<HirNodeId>,
}

/// Every cache slot the decoder has (in order), for a `h × w` latent.
fn cache_slots(cfg: &VaeConfig, h: usize, w: usize) -> Vec<CacheSlot> {
    let dims = cfg.dims();
    let mut v = Vec::new();
    let mut push = |name: String, c: usize, s: usize| {
        v.push(CacheSlot {
            name,
            channels: c,
            height: h * s,
            width: w * s,
        })
    };
    push("decoder.conv1".into(), cfg.z_dim, 1);
    for m in [0, 2] {
        push(format!("decoder.middle.{m}.residual.2"), dims[0], 1);
        push(format!("decoder.middle.{m}.residual.6"), dims[0], 1);
    }
    let (mut k, mut scale) = (0, 1);
    for i in 0..dims.len() - 1 {
        let mut in_dim = if i == 0 { dims[i] } else { dims[i] / 2 };
        let out = dims[i + 1];
        for _ in 0..=cfg.num_res_blocks {
            push(format!("decoder.upsamples.{k}.residual.2"), in_dim, scale);
            push(format!("decoder.upsamples.{k}.residual.6"), out, scale);
            in_dim = out;
            k += 1;
        }
        if i != cfg.dim_mult.len() - 1 {
            if cfg.temporal_upsample[i] {
                push(format!("decoder.upsamples.{k}.time_conv"), out, scale);
            }
            k += 1;
            scale *= 2;
        }
    }
    push("decoder.head.2".into(), dims[dims.len() - 1], scale);
    v
}

pub fn build_vae_flow(
    cfg: &VaeConfig,
    weights: &mut dyn WeightSource,
    height: usize,
    width: usize,
    chunk: Chunk,
) -> Result<(BuiltModel, Vec<(String, usize)>, usize)> {
    let f = DType::F32;
    let slots: Vec<CacheSlot> = cache_slots(cfg, height, width)
        .into_iter()
        .filter(|s| chunk == Chunk::Next || !s.name.ends_with("time_conv"))
        .collect();
    let mut flow = ModelFlow::new("wan_vae_decoder")
        .with_profile(CompileProfile::llama32_prefill())
        .with_weight_storage(WeightStorage::Auto)
        .input(Z, Shape::new(&[1, cfg.z_dim, height, width], f));
    for s in &slots {
        flow = flow.input(
            format!("cache.{}", s.name),
            Shape::new(&[2, s.channels, s.height, s.width], f),
        );
    }
    let frames_out = match chunk {
        Chunk::First => 1,
        Chunk::Next => 1 << cfg.temporal_upsample.iter().filter(|t| **t).count(),
    };
    let up = 1 << (cfg.dim_mult.len() - 1);
    let video = frames_out * 3 * height * up * width * up;
    let sizes: Vec<(String, usize)> = slots
        .iter()
        .map(|s| (s.name.clone(), 2 * s.channels * s.height * s.width))
        .collect();
    let total = video + sizes.iter().map(|s| s.1).sum::<usize>();
    let c = cfg.clone();
    flow = flow.plugin_named("wan_vae", move |emit, _prev| {
        let mut ctx = Ctx {
            frames: 1,
            height,
            width,
            chunk,
            slots: slots.clone(),
            cache_out: Vec::new(),
        };
        let out = emit_decoder(emit, &c, &mut ctx)?;
        let mut gb = HirMut::new(emit.hir());
        let mut parts = vec![gb.reshape_(out, vec![1, video as i64])];
        for (s, id) in ctx.slots.iter().zip(&ctx.cache_out) {
            let n = 2 * s.channels * s.height * s.width;
            parts.push(gb.reshape_(*id, vec![1, n as i64]));
        }
        let all = gb.concat_(parts, 1);
        Ok(Some(emit.wrap(all, Shape::new(&[1, total], DType::F32))))
    });
    let built = flow.output("packed").build_with(weights, None)?;
    Ok((built, sizes, video))
}

fn cur_shape(ctx: &Ctx, c: usize) -> Vec<i64> {
    vec![
        ctx.frames as i64,
        c as i64,
        ctx.height as i64,
        ctx.width as i64,
    ]
}

/// `x [T, C, H, W]` through the causal conv `key` (kernel `kt × k × k`,
/// spatial padding `k/2`), reading/writing the conv's cache.
fn causal_conv(
    emit: &mut Emit<'_>,
    ctx: &mut Ctx,
    key: &str,
    x: HirNodeId,
    cin: usize,
    cout: usize,
    kt: usize,
    k: usize,
) -> Result<HirNodeId> {
    let w = emit.load_param(&format!("{key}.weight"), false)?; // [cout, cin, kt, k, k]
    let b = emit.load_param(&format!("{key}.bias"), false)?;
    let t = ctx.frames;
    let (h, wd) = (ctx.height, ctx.width);
    let cache = if kt > 1 {
        let slot = ctx
            .slots
            .iter()
            .position(|s| s.name == key)
            .with_context(|| format!("vae: no cache slot for {key}"))?;
        Some((slot, emit.flow_input(&format!("cache.{key}"))?.hir_id()))
    } else {
        None
    };
    let mut gb = HirMut::new(emit.hir());
    let stacked = match cache {
        Some((slot, c)) => {
            let s = gb.concat_(vec![c, x], 0); // [T + 2, cin, h, w]
            let new_cache = gb.narrow_(s, 0, t, 2);
            if ctx.cache_out.len() <= slot {
                ctx.cache_out.resize(slot + 1, new_cache);
            }
            ctx.cache_out[slot] = new_cache;
            let taps: Vec<HirNodeId> = (0..kt).map(|dt| gb.narrow_(s, 0, dt, t)).collect();
            gb.concat_(taps, 1) // [T, kt·cin, h, w]
        }
        None => x,
    };
    let w = gb.transpose_(w, vec![0, 2, 1, 3, 4]);
    let w = gb.reshape_(w, vec![cout as i64, (kt * cin) as i64, k as i64, k as i64]);
    let out = Shape::new(&[t, cout, h, wd], DType::F32);
    let y = gb.conv2d(stacked, w, [k, k], [1, 1], [k / 2, k / 2], 1, out);
    let b = gb.reshape_(b, vec![1, cout as i64, 1, 1]);
    Ok(gb.add(y, b))
}

/// `RMS_norm`: `F.normalize(x, dim=1) · √C · γ`.
fn rms_norm_ch(
    emit: &mut Emit<'_>,
    ctx: &Ctx,
    key: &str,
    x: HirNodeId,
    c: usize,
) -> Result<HirNodeId> {
    let g = emit.load_param(&format!("{key}.gamma"), false)?;
    let eps = emit.synth_param("vae.eps", vec![1e-12], Shape::new(&[1], DType::F32));
    let scale = emit.synth_param(
        &format!("vae.sqrt{c}"),
        vec![(c as f64).sqrt() as f32],
        Shape::new(&[1], DType::F32),
    );
    let mut gb = HirMut::new(emit.hir());
    let sq = gb.mul(x, x);
    let ss = gb.sum(sq, vec![1], true);
    let n = gb.sqrt(ss);
    let shape = gb.shape(n).clone();
    let n = gb.add_node(Op::Binary(BinaryOp::Max), vec![n, eps], shape);
    let n = gb.expand_(n, cur_shape(ctx, c));
    let y = gb.div(x, n);
    let y = gb.mul(y, scale);
    let g = gb.reshape_(g, vec![1, c as i64, 1, 1]);
    Ok(gb.mul(y, g))
}

fn residual(
    emit: &mut Emit<'_>,
    ctx: &mut Ctx,
    key: &str,
    x: HirNodeId,
    cin: usize,
    cout: usize,
) -> Result<HirNodeId> {
    let h = if cin != cout {
        causal_conv(emit, ctx, &format!("{key}.shortcut"), x, cin, cout, 1, 1)?
    } else {
        x
    };
    let y = rms_norm_ch(emit, ctx, &format!("{key}.residual.0"), x, cin)?;
    let y = HirMut::new(emit.hir()).silu(y);
    let y = causal_conv(emit, ctx, &format!("{key}.residual.2"), y, cin, cout, 3, 3)?;
    let y = rms_norm_ch(emit, ctx, &format!("{key}.residual.3"), y, cout)?;
    let y = HirMut::new(emit.hir()).silu(y);
    let y = causal_conv(emit, ctx, &format!("{key}.residual.6"), y, cout, cout, 3, 3)?;
    Ok(HirMut::new(emit.hir()).add(y, h))
}

/// Single-head spatial self-attention per frame.
fn attention_block(
    emit: &mut Emit<'_>,
    ctx: &Ctx,
    key: &str,
    x: HirNodeId,
    c: usize,
) -> Result<HirNodeId> {
    if ctx.frames != 1 {
        bail!("vae: the middle attention runs on one latent frame");
    }
    let hw = ctx.height * ctx.width;
    let y = rms_norm_ch(emit, ctx, &format!("{key}.norm"), x, c)?;
    let wq = emit.load_param(&format!("{key}.to_qkv.weight"), false)?;
    let bq = emit.load_param(&format!("{key}.to_qkv.bias"), false)?;
    let wp = emit.load_param(&format!("{key}.proj.weight"), false)?;
    let bp = emit.load_param(&format!("{key}.proj.bias"), false)?;
    let ones = emit.synth_param(
        &format!("vae.attn_mask{hw}"),
        vec![1.0; hw],
        Shape::new(&[1, hw], DType::F32),
    );
    let mut gb = HirMut::new(emit.hir());
    let t = gb.reshape_(y, vec![c as i64, hw as i64]);
    let t = gb.transpose_(t, vec![1, 0]); // [HW, C]
    let wq = gb.reshape_(wq, vec![(3 * c) as i64, c as i64]);
    let wq = gb.transpose_(wq, vec![1, 0]);
    let qkv = gb.mm(t, wq);
    let qkv = gb.add(qkv, bq);
    let q = gb.narrow_(qkv, 1, 0, c);
    let k = gb.narrow_(qkv, 1, c, c);
    let v = gb.narrow_(qkv, 1, 2 * c, c);
    let r = |gb: &mut HirMut<'_>, z: HirNodeId| gb.reshape_(z, vec![1, hw as i64, c as i64]);
    let (q, k, v) = (r(&mut gb, q), r(&mut gb, k), r(&mut gb, v));
    let a = gb.attention(q, k, v, ones, 1, c, Shape::new(&[1, hw, c], DType::F32));
    let a = gb.reshape_(a, vec![hw as i64, c as i64]);
    let wp = gb.reshape_(wp, vec![c as i64, c as i64]);
    let wp = gb.transpose_(wp, vec![1, 0]);
    let p = gb.mm(a, wp);
    let p = gb.add(p, bp);
    let p = gb.transpose_(p, vec![1, 0]);
    let p = gb.reshape_(p, cur_shape(ctx, c));
    Ok(gb.add(p, x))
}

fn resample(
    emit: &mut Emit<'_>,
    ctx: &mut Ctx,
    key: &str,
    x: HirNodeId,
    c: usize,
    temporal: bool,
) -> Result<HirNodeId> {
    let mut x = x;
    if temporal && ctx.chunk == Chunk::Next {
        let y = causal_conv(emit, ctx, &format!("{key}.time_conv"), x, c, 2 * c, 3, 1)?;
        let mut gb = HirMut::new(emit.hir());
        let t = ctx.frames as i64;
        x = gb.reshape_(
            y,
            vec![2 * t, c as i64, ctx.height as i64, ctx.width as i64],
        );
        ctx.frames *= 2;
    }
    let w = emit.load_param(&format!("{key}.resample.1.weight"), false)?;
    let b = emit.load_param(&format!("{key}.resample.1.bias"), false)?;
    ctx.height *= 2;
    ctx.width *= 2;
    let mut gb = HirMut::new(emit.hir());
    let up = gb.resize_nearest_2x(x);
    let out = Shape::new(&[ctx.frames, c / 2, ctx.height, ctx.width], DType::F32);
    let y = gb.conv2d(up, w, [3, 3], [1, 1], [1, 1], 1, out);
    let b = gb.reshape_(b, vec![1, (c / 2) as i64, 1, 1]);
    Ok(gb.add(y, b))
}

fn emit_decoder(emit: &mut Emit<'_>, cfg: &VaeConfig, ctx: &mut Ctx) -> Result<HirNodeId> {
    let dims = cfg.dims();
    let z = emit.flow_input(Z)?.hir_id();
    // `conv2` (1×1×1) on the latent frame, then the decoder.
    let x = causal_conv(emit, ctx, "conv2", z, cfg.z_dim, cfg.z_dim, 1, 1)?;
    let mut x = causal_conv(emit, ctx, "decoder.conv1", x, cfg.z_dim, dims[0], 3, 3)?;
    x = residual(emit, ctx, "decoder.middle.0", x, dims[0], dims[0])?;
    x = attention_block(emit, ctx, "decoder.middle.1", x, dims[0])?;
    x = residual(emit, ctx, "decoder.middle.2", x, dims[0], dims[0])?;
    let mut k = 0;
    let mut out = dims[0];
    for i in 0..dims.len() - 1 {
        let mut in_dim = if i == 0 { dims[i] } else { dims[i] / 2 };
        out = dims[i + 1];
        for _ in 0..=cfg.num_res_blocks {
            x = residual(emit, ctx, &format!("decoder.upsamples.{k}"), x, in_dim, out)?;
            in_dim = out;
            k += 1;
        }
        if i != cfg.dim_mult.len() - 1 {
            let key = format!("decoder.upsamples.{k}");
            x = resample(emit, ctx, &key, x, out, cfg.temporal_upsample[i])?;
            k += 1;
        }
    }
    let y = rms_norm_ch(emit, ctx, "decoder.head.0", x, out)?;
    let y = HirMut::new(emit.hir()).silu(y);
    causal_conv(emit, ctx, "decoder.head.2", y, out, 3, 3, 3)
}

/// A compiled streaming decoder.
pub struct VaeDecoder {
    pub cfg: VaeConfig,
    first: CompiledGraph,
    next: CompiledGraph,
    first_slots: Vec<(String, usize)>,
    next_slots: Vec<(String, usize)>,
    video: [usize; 2],
    height: usize,
    width: usize,
}

impl VaeDecoder {
    /// Build both chunk graphs, each from its own weight source (a source may
    /// hand each tensor out once).
    pub fn new(
        cfg: VaeConfig,
        weights_first: &mut dyn WeightSource,
        weights_next: &mut dyn WeightSource,
        height: usize,
        width: usize,
        device: Device,
    ) -> Result<Self> {
        let (b1, first_slots, v1) =
            build_vae_flow(&cfg, weights_first, height, width, Chunk::First)?;
        let first = compile_built(b1, device)?;
        let (b2, next_slots, v2) = build_vae_flow(&cfg, weights_next, height, width, Chunk::Next)?;
        let next = compile_built(b2, device)?;
        Ok(Self {
            cfg,
            first,
            next,
            first_slots,
            next_slots,
            video: [v1, v2],
            height,
            width,
        })
    }

    /// `WanVAE_.decode(z, [mean, 1/std])` for `z` `[z_dim, F, h, w]`:
    /// `[3, 1 + 4(F−1), 8h, 8w]` in the decoder's `[-1, 1]` range.
    pub fn decode(&mut self, z: &[f32], mean: &[f32], std: &[f32]) -> Result<Vec<f32>> {
        let (zc, h, w) = (self.cfg.z_dim, self.height, self.width);
        let hw = h * w;
        if !z.len().is_multiple_of(zc * hw) || mean.len() != zc || std.len() != zc {
            bail!("vae: z must be [{zc}, F, {h}, {w}] with {zc} means/stds");
        }
        let frames = z.len() / (zc * hw);
        let mut caches: std::collections::HashMap<String, Vec<f32>> = self
            .next_slots
            .iter()
            .map(|(n, len)| (n.clone(), vec![0f32; *len]))
            .collect();
        let mut chunks: Vec<Vec<f32>> = Vec::with_capacity(frames);
        for fi in 0..frames {
            // z / (1/std) + mean, in the reference's order.
            let mut zf = vec![0f32; zc * hw];
            for c in 0..zc {
                let inv = 1.0f32 / std[c];
                for p in 0..hw {
                    zf[c * hw + p] = z[(c * frames + fi) * hw + p] / inv + mean[c];
                }
            }
            let (graph, slots, video) = if fi == 0 {
                (&mut self.first, &self.first_slots, self.video[0])
            } else {
                (&mut self.next, &self.next_slots, self.video[1])
            };
            let names: Vec<String> = slots.iter().map(|(n, _)| format!("cache.{n}")).collect();
            let mut inputs: Vec<(&str, &[f32])> = vec![(Z, zf.as_slice())];
            for ((n, _), name) in slots.iter().zip(&names) {
                inputs.push((name.as_str(), caches[n].as_slice()));
            }
            let out = graph
                .run(&inputs)
                .into_iter()
                .next()
                .context("vae: no output")?;
            let mut at = video;
            for (n, len) in slots {
                caches
                    .get_mut(n)
                    .unwrap()
                    .copy_from_slice(&out[at..at + len]);
                at += len;
            }
            chunks.push(out[..video].to_vec());
        }
        // Chunks are [T, 3, H, W]; the result is [3, ΣT, H, W].
        let up = 1 << (self.cfg.dim_mult.len() - 1);
        let (hh, ww) = (h * up, w * up);
        let total: usize = chunks.iter().map(|c| c.len() / (3 * hh * ww)).sum();
        let mut video = vec![0f32; 3 * total * hh * ww];
        let mut t0 = 0;
        for ch in &chunks {
            let t = ch.len() / (3 * hh * ww);
            for ti in 0..t {
                for c in 0..3 {
                    video[(c * total + t0 + ti) * hh * ww..][..hh * ww]
                        .copy_from_slice(&ch[(ti * 3 + c) * hh * ww..][..hh * ww]);
                }
            }
            t0 += t;
        }
        Ok(video)
    }
}
