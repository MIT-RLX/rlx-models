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

//! Real-weight video check against `scripts/wan_reference.py real`.
//!
//! ```text
//! cargo run --release -p rlx-lastkv --features metal --example wan_check -- \
//!     Wan2.1-T2V-1.3B CHECK_DIR metal [t5|dit|vae|chain]...
//! ```
//!
//! Each stage runs on the reference's own inputs, so its error is its own:
//! `t5` tokenizes the prompts and encodes them; `dit` rolls out the
//! reference's noise with the reference's encodings; `vae` decodes the
//! reference's latents. `chain` runs all three on rlx outputs end to end.
//! The DiT uses the public Wan 2.1 weights in the LastKV architecture with
//! the script's fixed `prev_block_alphas` (the trained LastKV-Wan weights are
//! not published). One stage is resident at a time.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use rlx_core::safetensors_checkpoint::SafetensorsCheckpoint;
use rlx_flow::WeightSource;
use rlx_lastkv::source::{CheckpointSource, PtSource};
use rlx_lastkv::video::pipeline::{
    DEFAULT_NEGATIVE_PROMPT, Sampling, VAE_MEAN, VAE_STD, compile_dit, generate_latents,
    pad_context,
};
use rlx_lastkv::video::umt5::{Umt5Encoder, Umt5Tokenizer};
use rlx_lastkv::video::vae::{VaeConfig, VaeDecoder};
use rlx_lastkv::video::{WanConfig, pipeline::to_cfhw};
use rlx_runtime::Device;
use serde_json::Value;

fn read_f32(p: PathBuf) -> Result<Vec<f32>> {
    Ok(std::fs::read(&p)
        .with_context(|| format!("reading {p:?}"))?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

fn write_f32(p: PathBuf, v: &[f32]) -> Result<()> {
    Ok(std::fs::write(
        p,
        v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
    )?)
}

fn report(stage: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{stage}: length");
    let (mut mx, mut sum, mut scale) = (0f32, 0f64, 0f32);
    for (a, b) in got.iter().zip(want) {
        mx = mx.max((a - b).abs());
        sum += (a - b).abs() as f64;
        scale = scale.max(b.abs());
    }
    println!(
        "[{stage}] max |Δ| = {mx:.3e}, mean |Δ| = {:.3e}, max |ref| = {scale:.3e} over {} values",
        sum / got.len() as f64,
        got.len()
    );
}

/// The base Wan 2.1 weights plus the script's stand-in `prev_block_alphas`.
struct WithAlphas<'a> {
    inner: CheckpointSource<'a>,
    layers: usize,
    heads: usize,
}

impl WeightSource for WithAlphas<'_> {
    fn take(&mut self, key: &str, transpose: bool) -> Result<(Vec<f32>, Vec<usize>)> {
        if key == "prev_block_alphas" {
            let v = (0..self.layers * self.heads)
                .map(|i| ((i as f64 * 0.7).sin() * 1.5) as f32)
                .collect();
            return Ok((v, vec![self.layers, self.heads]));
        }
        self.inner.take(key, transpose)
    }
    fn has(&self, key: &str) -> bool {
        key == "prev_block_alphas" || self.inner.has(key)
    }
}

fn t5_stage(base: &Path, dir: &Path, device: Device) -> Result<Vec<Vec<f32>>> {
    let meta: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("real_ids.json"))?)?;
    let tok = Umt5Tokenizer::open(base.join("google/umt5-xxl"), 512)?;
    let prompts = [meta["prompt"].as_str().unwrap(), DEFAULT_NEGATIVE_PROMPT];
    let lens: Vec<usize> = serde_json::from_value(meta["lens"].clone())?;
    let ref_ids: Vec<Vec<u32>> = serde_json::from_value(meta["ids"].clone())?;
    let ids: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| tok.encode(p))
        .collect::<Result<_>>()?;
    for (i, ids) in ids.iter().enumerate() {
        let same = ids[..] == ref_ids[i][..lens[i]];
        println!(
            "[t5] prompt {i}: {} tokens, ids equal to the reference: {same}",
            ids.len()
        );
    }
    let t0 = Instant::now();
    let mut enc = Umt5Encoder::open(base.join("models_t5_umt5-xxl-enc-bf16.pth"), device)?;
    println!("[t5] open+compile {:.1}s", t0.elapsed().as_secs_f64());
    let mut out = Vec::new();
    for (i, ids) in ids.iter().enumerate() {
        let t1 = Instant::now();
        let ctx = enc.encode(ids)?;
        println!("[t5] encode {:.2}s", t1.elapsed().as_secs_f64());
        report(
            &format!("t5 prompt {i}"),
            &ctx,
            &read_f32(dir.join(format!("real_context{i}.f32")))?,
        );
        write_f32(dir.join(format!("rlx_context{i}.f32")), &ctx)?;
        out.push(ctx);
    }
    Ok(out)
}

fn dit_stage(
    base: &Path,
    dir: &Path,
    device: Device,
    contexts: &[Vec<f32>],
    tag: &str,
) -> Result<Vec<f32>> {
    let meta: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("real_meta.json"))?)?;
    let n = |k: &str| meta[k].as_u64().unwrap() as usize;
    let (h, w, frames, steps) = (
        n("height") / 8,
        n("width") / 8,
        n("latent_frames"),
        n("steps"),
    );
    let cfg = WanConfig::from_file(base.join("config.json"))?;
    let ckpt = SafetensorsCheckpoint::open_file(&base.join("diffusion_pytorch_model.safetensors"))?;
    let mut src = WithAlphas {
        inner: CheckpointSource::new(&ckpt),
        layers: cfg.num_layers,
        heads: cfg.num_heads,
    };
    let t0 = Instant::now();
    let mut dit = compile_dit(&cfg, &mut src, frames, h, w, device)?;
    let left = src.inner.untaken();
    anyhow::ensure!(left.is_empty(), "dit: unread tensors {left:?}");
    println!(
        "[{tag}] open+compile {:.1}s ({frames} latent frames, {h}×{w} latents)",
        t0.elapsed().as_secs_f64()
    );
    let pos = pad_context(&cfg, &contexts[0])?;
    let neg = pad_context(&cfg, &contexts[1])?;
    let noise = read_f32(dir.join("real_noise.f32"))?;
    let t1 = Instant::now();
    let sampling = Sampling {
        steps,
        ..Sampling::default()
    };
    let lat = generate_latents(&mut dit, &noise, &pos, &neg, sampling, |b, s| {
        eprintln!("  block {b} step {s} at {:.1}s", t1.elapsed().as_secs_f64())
    })?;
    println!("[{tag}] rollout {:.1}s", t1.elapsed().as_secs_f64());
    report(tag, &lat, &read_f32(dir.join("real_latents.f32"))?);
    write_f32(dir.join(format!("rlx_latents_{tag}.f32")), &lat)?;
    Ok(lat)
}

fn vae_stage(base: &Path, dir: &Path, device: Device, latents: &[f32], tag: &str) -> Result<()> {
    let meta: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("real_meta.json"))?)?;
    let n = |k: &str| meta[k].as_u64().unwrap() as usize;
    let (h, w, frames, lf) = (
        n("height") / 8,
        n("width") / 8,
        n("frames"),
        n("latent_frames"),
    );
    let pt = rlx_torch_ckpt::PtModel::open(&base.join("Wan2.1_VAE.pth"))?;
    let (mut a, mut b) = (PtSource::new(&pt, ""), PtSource::new(&pt, ""));
    let t0 = Instant::now();
    let mut vae = VaeDecoder::new(VaeConfig::wan21(), &mut a, &mut b, h, w, device)?;
    println!("[{tag}] open+compile {:.1}s", t0.elapsed().as_secs_f64());
    // [F, C, h, w] → [C, F, h, w]
    let g = rlx_lastkv::video::Grid {
        frames: lf,
        height: h,
        width: w,
    };
    let z = to_cfhw(latents, &g, 16);
    let t1 = Instant::now();
    let decoded = vae.decode(&z, &VAE_MEAN, &VAE_STD)?;
    println!("[{tag}] decode {:.1}s", t1.elapsed().as_secs_f64());
    // (x · 0.5 + 0.5).clamp(0, 1), [3, T, H, W] → [T, 3, H, W], first `frames`.
    let (hh, ww) = (h * 8, w * 8);
    let total = decoded.len() / (3 * hh * ww);
    let mut video = Vec::with_capacity(frames * 3 * hh * ww);
    for t in 0..frames {
        for c in 0..3 {
            video.extend(
                decoded[(c * total + t) * hh * ww..][..hh * ww]
                    .iter()
                    .map(|v| (v * 0.5 + 0.5).clamp(0.0, 1.0)),
            );
        }
    }
    let want = read_f32(dir.join("real_video.f32"))?;
    report(tag, &video, &want);
    let to8 = |v: f32| (v * 255.0).round() as u8;
    let same = video
        .iter()
        .zip(&want)
        .filter(|(a, b)| to8(**a) == to8(**b))
        .count();
    println!(
        "[{tag}] 8-bit pixels equal to the reference: {same}/{} ({:.4}%)",
        video.len(),
        100.0 * same as f64 / video.len() as f64
    );
    write_f32(dir.join(format!("rlx_video_{tag}.f32")), &video)?;
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    anyhow::ensure!(
        a.len() >= 5,
        "usage: wan_check BASE_DIR CHECK_DIR DEVICE STAGE..."
    );
    let (base, dir) = (PathBuf::from(&a[1]), PathBuf::from(&a[2]));
    let device: Device = a[3].parse().map_err(|e| anyhow::anyhow!("device: {e:?}"))?;
    let ref_ctx = || -> Result<Vec<Vec<f32>>> {
        (0..2)
            .map(|i| read_f32(dir.join(format!("real_context{i}.f32"))))
            .collect()
    };
    for stage in &a[4..] {
        match stage.as_str() {
            "t5" => {
                t5_stage(&base, &dir, device)?;
            }
            "dit" => {
                dit_stage(&base, &dir, device, &ref_ctx()?, "dit")?;
            }
            "vae" => vae_stage(
                &base,
                &dir,
                device,
                &read_f32(dir.join("real_latents.f32"))?,
                "vae",
            )?,
            "chain" => {
                let ctx = t5_stage(&base, &dir, device)?;
                let lat = dit_stage(&base, &dir, device, &ctx, "chain dit")?;
                vae_stage(&base, &dir, device, &lat, "chain vae")?;
            }
            s => anyhow::bail!("unknown stage {s:?}"),
        }
    }
    Ok(())
}
