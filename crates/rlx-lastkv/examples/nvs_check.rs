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

//! Real-checkpoint NVS check against `scripts/nvs_reference.py real`.
//!
//! ```text
//! cargo run --release -p rlx-lastkv --features metal --example nvs_check -- \
//!     LastKV-NVS-DL3DV/model.pt CHECK_DIR metal [dl3dv|objaverse]
//! ```
//!
//! Renders the reference's exact inputs, reports max/mean |Δ| against its
//! render, and writes `rlx_render.f32` plus PNGs of both.

use anyhow::Result;
use std::path::PathBuf;
use std::time::Instant;

use rlx_lastkv::nvs::render::{ContextView, NvsRenderer};
use rlx_lastkv::nvs::{Camera, NvsConfig};
use rlx_runtime::Device;

fn read_f32(p: PathBuf) -> Result<Vec<f32>> {
    Ok(std::fs::read(p)?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

fn save_png(path: PathBuf, chw: &[f32], size: usize) -> Result<()> {
    let mut img = image::RgbImage::new(size as u32, size as u32);
    for (x, y, p) in img.enumerate_pixels_mut() {
        for c in 0..3 {
            let v = chw[c * size * size + y as usize * size + x as usize];
            p[c] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    img.save(path)?;
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    anyhow::ensure!(
        a.len() == 4 || a.len() == 5,
        "usage: nvs_check MODEL_PT CHECK_DIR DEVICE [DOMAIN]"
    );
    let dir = PathBuf::from(&a[2]);
    let device: Device = a[3].parse().map_err(|e| anyhow::anyhow!("device: {e:?}"))?;
    let cfg = NvsConfig::for_domain(a.get(4).map_or("dl3dv", String::as_str))?;
    let s = cfg.image_size;

    let cams: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("real_cameras.json"))?)?;
    let parse = |k: &str, m: &str| -> Result<Vec<Camera>> {
        let ks: Vec<[f32; 4]> = serde_json::from_value(cams[k].clone())?;
        let ms: Vec<[[f32; 4]; 4]> = serde_json::from_value(cams[m].clone())?;
        Ok(ks
            .into_iter()
            .zip(ms)
            .map(|(intrinsics, c2w)| Camera { intrinsics, c2w })
            .collect())
    };
    let ctx_cams = parse("context_intrinsics", "context_c2w")?;
    let targets = parse("target_intrinsics", "target_c2w")?;
    let imgs = read_f32(dir.join("real_context.f32"))?;
    let per = 3 * s * s;
    let context: Vec<ContextView> = ctx_cams
        .into_iter()
        .enumerate()
        .map(|(i, camera)| ContextView {
            rgb: imgs[i * per..(i + 1) * per].to_vec(),
            camera,
        })
        .collect();

    let t0 = Instant::now();
    let mut r = NvsRenderer::open(&a[1], cfg, device, context.len())?;
    eprintln!("open+compile {:.1}s", t0.elapsed().as_secs_f64());
    let t1 = Instant::now();
    let got = r.render(&context, &targets)?;
    eprintln!(
        "render {} context + {} targets in {:.2}s",
        context.len(),
        targets.len(),
        t1.elapsed().as_secs_f64()
    );
    let want = read_f32(dir.join("real_render.f32"))?;
    let flat: Vec<f32> = got.concat();
    let (mut mx, mut sum) = (0f32, 0f64);
    for (x, y) in flat.iter().zip(&want) {
        let d = (x - y).abs();
        mx = mx.max(d);
        sum += d as f64;
    }
    println!(
        "max |Δ| = {mx:.3e}, mean |Δ| = {:.3e} over {} values",
        sum / flat.len() as f64,
        flat.len()
    );
    for (i, img) in got.iter().enumerate() {
        save_png(dir.join(format!("rlx_target{i}.png")), img, s)?;
        save_png(
            dir.join(format!("ref_target{i}.png")),
            &want[i * per..(i + 1) * per],
            s,
        )?;
    }
    let bytes: Vec<u8> = flat.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(dir.join("rlx_render.f32"), bytes)?;
    Ok(())
}
