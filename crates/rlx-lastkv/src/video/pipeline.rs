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

//! The block-causal rollout (`LastKVWanPipeline.generate_latents`) and the
//! text → latents → video stages around it.

use anyhow::{Result, bail};
use rlx_core::flow_bridge::compile_options_for_profile;
use rlx_core::flow_util::attach_built_params;
use rlx_flow::{WeightSource, WeightStorage};
use rlx_runtime::{Device, Session};

use super::dit::{DitDims, History, WanDit, build_dit_flow};
use super::unipc::UniPc;
use super::{Grid, WanConfig};

/// `pipeline.DEFAULT_NEGATIVE_PROMPT`.
pub const DEFAULT_NEGATIVE_PROMPT: &str = "deformed, low quality, bad aesthetics, poor aesthetics";
/// Per-channel latent statistics the VAE decoder un-normalizes with.
pub const VAE_MEAN: [f32; 16] = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517,
    -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
];
pub const VAE_STD: [f32; 16] = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579,
    1.6382, 1.1253, 2.8251, 1.9160,
];

/// Latent frames for `num_frames` video frames, rounded up to whole blocks.
pub fn latent_frame_count(num_frames: usize, block_frames: usize) -> Result<usize> {
    if num_frames < 1 {
        bail!("wan: num_frames must be positive");
    }
    let latent = (num_frames - 1).div_ceil(4) + 1;
    Ok(latent.div_ceil(block_frames) * block_frames)
}

/// Sampling settings (the reference defaults).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    pub steps: usize,
    pub guidance_scale: f32,
    pub shift: f64,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            steps: 50,
            guidance_scale: 5.0,
            shift: 5.0,
        }
    }
}

/// Compile the block graph for a `frames × height × width` latent video,
/// with a graph per prompt ([`generate_latents`] alternates two) so each keeps
/// its history on the device.
pub fn compile_dit(
    cfg: &WanConfig,
    weights: &mut dyn WeightSource,
    frames: usize,
    height: usize,
    width: usize,
    device: Device,
) -> Result<WanDit> {
    compile_dit_for(cfg, weights, frames, height, width, device, 2)
}

/// [`compile_dit`] with `histories` copies of the block graph (one per
/// history kept on the device; the copies share the weights and each adds
/// its own activation memory). Where the backend cannot share the weights, a
/// copy takes its own only when they are under 1 GiB; otherwise every history
/// goes through one graph.
pub fn compile_dit_for(
    cfg: &WanConfig,
    weights: &mut dyn WeightSource,
    frames: usize,
    height: usize,
    width: usize,
    device: Device,
    histories: usize,
) -> Result<WanDit> {
    let dims = DitDims::new(cfg, frames, height, width)?;
    let (mut built, layout) = build_dit_flow(cfg, weights, dims, WeightStorage::Auto)?;
    let profile = built.profile().clone();
    let typed = std::mem::take(&mut built.typed_params);
    let (graph, params) = built.into_graph_parts()?;
    let options = compile_options_for_profile(&profile, device);
    // Only a graph with history inputs gains from a copy; the copies take
    // plain f32 weights (`typed` holds packed ones).
    let copies = if dims.cap > 0 && typed.is_empty() {
        histories.max(1)
    } else {
        1
    };
    let mut graphs = vec![Session::new(device).compile_with(graph.clone(), &options)];
    for _ in 1..copies {
        graphs.push(Session::new(device).compile_with(graph.clone(), &options));
    }
    let (first, more) = graphs.split_first_mut().expect("one graph");
    for (name, data) in &params {
        first.set_param(name, data);
    }
    attach_built_params(first, Default::default(), &typed);
    // A copy shares the first graph's weight buffer; where the backend keeps
    // weights inline (small models), a copy takes its own when they are small.
    let weight_bytes: usize = params.values().map(|v| 4 * v.len()).sum();
    let mut kept = 1;
    for g in more.iter_mut() {
        if !g.share_params_from(first) {
            if weight_bytes > 1 << 30 {
                break;
            }
            for (name, data) in &params {
                g.set_param(name, data);
            }
        }
        kept += 1;
    }
    graphs.truncate(kept);
    Ok(WanDit::new(*cfg, dims, graphs, layout))
}

/// Zero-pad a `[len, text_dim]` prompt encoding to `[text_len, text_dim]`.
pub fn pad_context(cfg: &WanConfig, ctx: &[f32]) -> Result<Vec<f32>> {
    if !ctx.len().is_multiple_of(cfg.text_dim) || ctx.len() / cfg.text_dim > cfg.text_len {
        bail!(
            "wan: prompt encoding must be [≤{}, {}]",
            cfg.text_len,
            cfg.text_dim
        );
    }
    let mut out = ctx.to_vec();
    out.resize(cfg.text_len * cfg.text_dim, 0.0);
    Ok(out)
}

/// `generate_latents`: noise `[F, C, H, W]` (the reference's `[B, F, C, H, W]`
/// with `B = 1`) → latents in the same layout. `positive` / `negative` are the
/// padded prompt encodings ([`pad_context`]). `progress` is called after each
/// denoising step with `(block, step)`.
pub fn generate_latents(
    dit: &mut WanDit,
    noise: &[f32],
    positive: &[f32],
    negative: &[f32],
    sampling: Sampling,
    mut progress: impl FnMut(usize, usize),
) -> Result<Vec<f32>> {
    let cfg = dit.cfg;
    let g = dit.dims.block;
    let (c, blk) = (cfg.in_dim, g.frames);
    let frame = c * g.height * g.width;
    if !noise.len().is_multiple_of(frame) {
        bail!("wan: noise must be [F, {c}, {}, {}]", g.height, g.width);
    }
    let frames = noise.len() / frame;
    if frames != dit.dims.cap / g.frame_tokens() + blk {
        bail!("wan: the block graph was compiled for a different frame count");
    }
    let mut pos = History::new(&cfg, dit.dims);
    let mut neg = History::new(&cfg, dit.dims);
    let mut out = vec![0f32; noise.len()];
    for (bi, start) in (0..frames).step_by(blk).enumerate() {
        // [blk, C, H, W] → [C, blk, H, W]
        let mut lat = to_cfhw(&noise[start * frame..(start + blk) * frame], &g, c);
        let mut sched = UniPc::new(sampling.steps, sampling.shift);
        for (si, &t) in sched.timesteps.clone().iter().enumerate() {
            let cond = dit.run_flow(&pos, &lat, t, positive)?;
            let uncond = dit.run_flow(&neg, &lat, t, negative)?;
            let flow: Vec<f32> = uncond
                .iter()
                .zip(&cond)
                .map(|(u, c)| u + sampling.guidance_scale * (c - u))
                .collect();
            lat = sched.step(&flow, &lat);
            progress(bi, si);
        }
        out[start * frame..(start + blk) * frame].copy_from_slice(&to_fchw(&lat, &g, c));
        if start + blk < frames {
            let (_, kv) = dit.run(&pos, &lat, 0.0, positive)?;
            pos.commit(&kv)?;
            let (_, kv) = dit.run(&neg, &lat, 0.0, negative)?;
            neg.commit(&kv)?;
        }
    }
    if out.iter().any(|v| !v.is_finite()) {
        bail!("wan: generation produced non-finite latents");
    }
    Ok(out)
}

/// `[F, C, H, W]` → `[C, F, H, W]`.
pub fn to_cfhw(x: &[f32], g: &Grid, c: usize) -> Vec<f32> {
    let hw = g.height * g.width;
    let mut out = vec![0f32; x.len()];
    for f in 0..g.frames {
        for ch in 0..c {
            out[(ch * g.frames + f) * hw..][..hw].copy_from_slice(&x[(f * c + ch) * hw..][..hw]);
        }
    }
    out
}

/// `[C, F, H, W]` → `[F, C, H, W]`.
pub fn to_fchw(x: &[f32], g: &Grid, c: usize) -> Vec<f32> {
    let hw = g.height * g.width;
    let mut out = vec![0f32; x.len()];
    for f in 0..g.frames {
        for ch in 0..c {
            out[(f * c + ch) * hw..][..hw].copy_from_slice(&x[(ch * g.frames + f) * hw..][..hw]);
        }
    }
    out
}

/// A text-to-video request (reference defaults: 81 frames, 480×832).
#[derive(Debug, Clone)]
pub struct VideoRequest {
    pub prompt: String,
    pub negative_prompt: String,
    pub num_frames: usize,
    pub height: usize,
    pub width: usize,
    pub sampling: Sampling,
    pub seed: u64,
}

impl VideoRequest {
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            negative_prompt: DEFAULT_NEGATIVE_PROMPT.into(),
            num_frames: 81,
            height: 480,
            width: 832,
            sampling: Sampling::default(),
            seed: 42,
        }
    }
}

/// RGB frames `[T, 3, H, W]` in `[0, 1]`.
#[derive(Debug, Clone)]
pub struct Video {
    pub frames: usize,
    pub height: usize,
    pub width: usize,
    pub data: Vec<f32>,
}

/// Standard-normal noise from `seed` (SplitMix64 + Box–Muller). The reference
/// draws from a CUDA generator, so seeds do not carry over; pass the
/// reference's noise to [`generate_latents`] to reproduce a run exactly.
pub fn seeded_noise(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    let mut next = || {
        s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut out = Vec::with_capacity(len + 1);
    while out.len() < len {
        let (u1, u2) = (next().max(f64::MIN_POSITIVE), next());
        let r = (-2.0 * u1.ln()).sqrt();
        out.push((r * (std::f64::consts::TAU * u2).cos()) as f32);
        out.push((r * (std::f64::consts::TAU * u2).sin()) as f32);
    }
    out.truncate(len);
    out
}

/// Text → video with the stages resident one at a time, like the reference:
/// UMT5 (`base` = an official Wan 2.1 directory with
/// `models_t5_umt5-xxl-enc-bf16.pth`, `google/umt5-xxl/` and
/// `Wan2.1_VAE.pth`), then the generator from `dit_weights`, then the VAE.
pub fn generate(
    base: &std::path::Path,
    cfg: &WanConfig,
    dit_weights: &mut dyn WeightSource,
    req: &VideoRequest,
    device: Device,
    progress: impl FnMut(usize, usize),
) -> Result<Video> {
    use super::umt5::{Umt5Encoder, Umt5Tokenizer};
    use super::vae::{VaeConfig, VaeDecoder};
    if req.height < 16
        || req.width < 16
        || !req.height.is_multiple_of(16)
        || !req.width.is_multiple_of(16)
    {
        bail!("wan: height and width must be positive multiples of 16");
    }
    let frames = latent_frame_count(req.num_frames, cfg.frames_per_block)?;
    let (h, w) = (req.height / 8, req.width / 8);
    let contexts = {
        let tok = Umt5Tokenizer::open(base.join("google/umt5-xxl"), cfg.text_len)?;
        let mut enc = Umt5Encoder::open(base.join("models_t5_umt5-xxl-enc-bf16.pth"), device)?;
        [
            enc.encode(&tok.encode(&req.prompt)?)?,
            enc.encode(&tok.encode(&req.negative_prompt)?)?,
        ]
    };
    let latents = {
        let mut dit = compile_dit(cfg, dit_weights, frames, h, w, device)?;
        let noise = seeded_noise(frames * cfg.in_dim * h * w, req.seed);
        let pos = pad_context(cfg, &contexts[0])?;
        let neg = pad_context(cfg, &contexts[1])?;
        generate_latents(&mut dit, &noise, &pos, &neg, req.sampling, progress)?
    };
    let pt = rlx_torch_ckpt::PtModel::open(&base.join("Wan2.1_VAE.pth"))?;
    let (mut a, mut b) = (
        crate::source::PtSource::new(&pt, ""),
        crate::source::PtSource::new(&pt, ""),
    );
    let mut vae = VaeDecoder::new(VaeConfig::wan21(), &mut a, &mut b, h, w, device)?;
    let g = Grid {
        frames,
        height: h,
        width: w,
    };
    let decoded = vae.decode(&to_cfhw(&latents, &g, cfg.in_dim), &VAE_MEAN, &VAE_STD)?;
    let (hh, ww) = (req.height, req.width);
    let total = decoded.len() / (3 * hh * ww);
    let mut data = Vec::with_capacity(req.num_frames * 3 * hh * ww);
    for t in 0..req.num_frames.min(total) {
        for c in 0..3 {
            data.extend(
                decoded[(c * total + t) * hh * ww..][..hh * ww]
                    .iter()
                    .map(|v| (v * 0.5 + 0.5).clamp(0.0, 1.0)),
            );
        }
    }
    if data.iter().any(|v| !v.is_finite()) {
        bail!("wan: the decoded video is not finite");
    }
    Ok(Video {
        frames: req.num_frames.min(total),
        height: hh,
        width: ww,
        data,
    })
}
