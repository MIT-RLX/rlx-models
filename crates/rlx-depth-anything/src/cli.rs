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

//! `rlx-depth-anything`: a photo to a depth map.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use rlx_cli::{parse_standard_device, req};

use crate::preprocess::Resampler;
use crate::runner::DepthAnything;

const HELP: &str =
    "rlx-depth-anything --model-dir <dir> --image <path> [--out depth.png] [--raw depth.f32]
         [--png-scale <units per metre>] [--normalize] [--resize torchvision|pillow]
         [--device cpu|metal|mlx|cuda|rocm|gpu|vulkan]

Writes the depth of a photo at the photo's size. --out is a 16-bit grey PNG: a relative
model's values stretched from their minimum to their maximum (white is near), a metric
model's metres times --png-scale (default 1000, or 256 when max_depth would not fit).
--normalize stretches a metric map too (white is far). --raw holds the values themselves,
little-endian f32, row by row, no header. --resize picks whose resize arithmetic to
reproduce: torchvision's (default, as transformers with torchvision) or Pillow's.";

pub fn run(args: &[String]) -> Result<()> {
    let (mut dir, mut image) = (None::<PathBuf>, None::<PathBuf>);
    let (mut png, mut raw) = (None::<PathBuf>, None::<PathBuf>);
    let mut png_scale = None::<f32>;
    let mut normalize = false;
    let mut resampler = Resampler::Torchvision;
    let mut device = "cpu".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => dir = Some(req(args, &mut i)?.into()),
            "--image" => image = Some(req(args, &mut i)?.into()),
            "--out" => png = Some(req(args, &mut i)?.into()),
            "--raw" => raw = Some(req(args, &mut i)?.into()),
            "--png-scale" => {
                png_scale = Some(req(args, &mut i)?.parse().context("--png-scale")?);
            }
            "--normalize" => {
                normalize = true;
                i += 1;
            }
            "--device" => device = req(args, &mut i)?,
            "--resize" => {
                resampler = match req(args, &mut i)?.as_str() {
                    "torchvision" => Resampler::Torchvision,
                    "pillow" => Resampler::Pillow,
                    other => bail!("--resize {other:?}"),
                }
            }
            "--help" | "-h" => {
                eprintln!("{HELP}");
                return Ok(());
            }
            other => bail!("unknown flag: {other}\n{HELP}"),
        }
    }
    let dir = dir.with_context(|| format!("--model-dir is required\n{HELP}"))?;
    let path = image.with_context(|| format!("--image is required\n{HELP}"))?;
    ensure!(
        png_scale.is_none_or(|s| s.is_finite() && s > 0.0),
        "--png-scale must be positive"
    );
    let mut m = DepthAnything::builder()
        .model_dir(dir)
        .device(parse_standard_device("depth-anything", &device)?)
        .resampler(resampler)
        .build()?;
    let stretch = normalize || !m.is_metric();
    ensure!(
        png_scale.is_none() || !stretch,
        "--png-scale is for metric models without --normalize"
    );
    let im = image::open(&path).with_context(|| format!("opening {}", path.display()))?;
    let start = Instant::now();
    let depth = m.predict(&im)?;
    let ms = start.elapsed().as_secs_f64() * 1e3;

    let [h, w] = m
        .preprocess()
        .output_size(im.height() as usize, im.width() as usize)?;
    let (lo, hi) = depth.range();
    let unit = if m.is_metric() {
        " m"
    } else {
        " (relative, larger is nearer)"
    };
    println!(
        "{}: {}x{}, network input {w}x{h}, depth {lo:.4} to {hi:.4}{unit}",
        path.display(),
        depth.width,
        depth.height
    );
    if let Some(out) = png {
        let (offset, scale) = if stretch {
            (lo, 65535.0 / (hi - lo).max(f32::MIN_POSITIVE))
        } else {
            let fits = m.config().max_depth * 1000.0 <= 65535.0;
            (0.0, png_scale.unwrap_or(if fits { 1000.0 } else { 256.0 }))
        };
        depth
            .to_luma16(offset, scale)
            .save_with_format(&out, image::ImageFormat::Png)
            .with_context(|| format!("writing {}", out.display()))?;
        println!("{}: depth = value / {scale} + {offset}", out.display());
    }
    if let Some(out) = raw {
        let bytes: Vec<u8> = depth.data.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(&out, bytes).with_context(|| format!("writing {}", out.display()))?;
        println!("{}: f32 [{}, {}]", out.display(), depth.height, depth.width);
    }
    eprintln!("{ms:.0} ms, graph compilation included");
    Ok(())
}
