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

//! Dream one image at several layers and lay the results side by side.
//!
//! Shows the library API (`load` → `Dreamer` → `dream`) and what each
//! depth of the network amplifies: strokes and textures low down, eyes,
//! scales and animal parts in `inception4*`, one motif for a single channel.
//! Without `--image` it starts from smooth coloured noise, which turns the
//! run into a feature visualization of each layer.
//!
//! ```text
//! just fetch-googlenet
//! cargo run -p rlx-deepdream --release --example layers -- \
//!     --weights weights/vision/googlenet/googlenet-1378be20.pth \
//!     [--image photo.jpg] [--out-dir /tmp/deepdream-layers] [--size 384] [--device cpu] \
//!     [--layers conv3,inception3b,inception4c,inception4d:97,inception5a]
//! ```
//!
//! Writes `<out-dir>/<layer>.png` for each layer and `<out-dir>/sheet.png`
//! (input first, then every layer in order).

use anyhow::{Context, Result, bail};
use rlx_deepdream::{DreamConfig, Dreamer, Objective, Planar};
use std::path::PathBuf;
use std::time::Instant;

const DEFAULT_LAYERS: &str = "conv3,inception3b,inception4c,inception4d:97,inception5a";

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut weights = None;
    let mut image = None;
    let mut out_dir = PathBuf::from("/tmp/deepdream-layers");
    let mut size = 384usize;
    let mut layers: Option<String> = None;
    let mut device = rlx_runtime::Device::Cpu;
    while let Some(flag) = args.next() {
        let mut value = || args.next().with_context(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--weights" => weights = Some(value()?),
            "--image" => image = Some(value()?),
            "--out-dir" => out_dir = value()?.into(),
            "--size" => size = value()?.parse()?,
            "--layers" => layers = Some(value()?),
            "--device" => device = value()?.parse().map_err(|e| anyhow::anyhow!("{e}"))?,
            other => bail!("unknown flag {other}"),
        }
    }
    let weights = weights.context("--weights is required (just fetch-googlenet)")?;
    std::fs::create_dir_all(&out_dir)?;

    // The input: a photo with its long side scaled to `size`, or noise.
    let input = match &image {
        Some(path) => Planar::open(path)?.fit_within(size),
        None => Planar::smooth_noise(size, size, 7),
    };
    // Noise needs more push than a photo to grow structure from nothing.
    let cfg = DreamConfig {
        steps: if image.is_some() { 20 } else { 30 },
        step_size: 3.0 / 255.0,
        ..DreamConfig::default()
    };

    // Load once; each layer gets its own Dreamer (its own compiled graphs).
    let net = rlx_deepdream::load(&weights)?;
    // GoogLeNet's classic five; for a ViT, five blocks spread over its depth.
    let layers = layers.unwrap_or_else(|| {
        if net.family() == "googlenet" {
            DEFAULT_LAYERS.to_string()
        } else {
            let all = net.layers();
            let n = all.len();
            [n / 4, n / 2, 2 * n / 3, 5 * n / 6, n - 1]
                .map(|i| all[i.min(n - 1)].clone())
                .join(",")
        }
    });
    let mut panels = vec![input.clone()];
    for spec in layers.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let objectives = Objective::parse_list(spec)?;
        let mut dreamer = Dreamer::shared(net.clone(), objectives, device)?;
        let t0 = Instant::now();
        let mut last = 0.0;
        let out = dreamer.dream(&input, &cfg, |s| last = s.objective)?;
        let path = out_dir.join(format!("{}.png", spec.replace([':', '*'], "_")));
        out.save(&path)?;
        eprintln!(
            "{spec:<16} objective {last:>8.3}  {:>5.1}s  → {}",
            t0.elapsed().as_secs_f64(),
            path.display()
        );
        panels.push(out);
    }

    let sheet = out_dir.join("sheet.png");
    Planar::contact_sheet(&panels, 3, 8).save(&sheet)?;
    eprintln!("sheet → {}", sheet.display());
    Ok(())
}
