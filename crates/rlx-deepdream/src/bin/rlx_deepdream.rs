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

use anyhow::{Context, Result, bail};
use rlx_deepdream::{DreamConfig, Dreamer, Objective, Planar};
use std::time::Instant;

const USAGE: &str = "\
rlx-deepdream — DeepDream on GoogLeNet, DINOv2/v3, SigLIP 2, CLIP and ViT

  rlx-deepdream --weights model.safetensors|googlenet-1378be20.pth --image IN --out OUT [options]

  weights: a file (.safetensors, .pth, .bin) or a Hugging Face directory
  (model.safetensors + config.json + preprocessor_config.json) of
    torchvision GoogLeNet   layers conv1 … inception5b
    DINOv2 (± registers), DINOv3 ViT, SigLIP / SigLIP 2, CLIP vision, ViT
                            layers block0 … block{depth-1}
  `just fetch-deepdream-models` downloads one of each into weights/vision/

  --layers SPECS     comma list of layer[:channel][*weight] [model's default]
  --list-layers      print the model's layers and channel counts, then exit
  --octaves N        pyramid levels                                 [4]
  --octave-scale F   size ratio between octaves                     [1.4]
  --steps N          gradient steps per octave                      [10]
  --step F           step in 0-255 pixel units (after mean|g| norm) [1.5]
  --jitter N         random roll per step, pixels                   [32]
  --tile N           gradient tile side, 0 = whole image            [384]
  --max-size N       downscale the input so its long side is ≤ N    [off]
  --zoom N           feed the result back N more times, zoomed      [0]
  --zoom-scale F     zoom per feedback round                        [1.05]
  --cache N          compiled graphs to keep (one per shape)    [1]
  --seed N           jitter seed
  --timing           print compile / run / host time
  --device NAME      cpu | metal | mlx | cuda | rocm | gpu | vulkan [cpu]

  layers: ";

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut weights = None;
    let mut input = None;
    let mut out = None;
    let mut layers: Option<String> = None;
    let mut list_layers = false;
    let mut max_size = None;
    let mut zoom = 0usize;
    let mut zoom_scale = 1.05f32;
    let mut device = rlx_runtime::Device::Cpu;
    let mut cfg = DreamConfig::default();
    let mut timing = false;
    let mut cache = 1usize;

    while let Some(flag) = args.next() {
        let mut value = || args.next().with_context(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--weights" => weights = Some(value()?),
            "--image" => input = Some(value()?),
            "--out" | "-o" => out = Some(value()?),
            "--layers" => layers = Some(value()?),
            "--list-layers" => list_layers = true,
            "--octaves" => cfg.octaves = value()?.parse()?,
            "--octave-scale" => cfg.octave_scale = value()?.parse()?,
            "--steps" => cfg.steps = value()?.parse()?,
            "--step" => cfg.step_size = value()?.parse::<f32>()? / 255.0,
            "--jitter" => cfg.jitter = value()?.parse()?,
            "--tile" => cfg.tile = value()?.parse()?,
            "--seed" => cfg.seed = value()?.parse()?,
            "--timing" => timing = true,
            "--cache" => cache = value()?.parse()?,
            "--max-size" => max_size = Some(value()?.parse::<usize>()?),
            "--zoom" => zoom = value()?.parse()?,
            "--zoom-scale" => zoom_scale = value()?.parse()?,
            "--device" => device = value()?.parse().map_err(|e| anyhow::anyhow!("{e}"))?,
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            other => bail!("unknown flag {other}\n\n{USAGE}"),
        }
    }
    let weights = weights.context("--weights is required")?;
    let net = rlx_deepdream::load(&weights)?;
    if list_layers {
        println!(
            "{} — default objective {}",
            net.family(),
            net.default_objective()
        );
        for l in net.layers() {
            println!("  {l:<14} {} channels", net.channels(&l)?);
        }
        return Ok(());
    }
    let input = input.context("--image is required")?;
    let out = out.context("--out is required")?;

    let mut img = Planar::open(&input)?;
    if let Some(m) = max_size {
        let long = img.height.max(img.width);
        if long > m {
            let f = m as f32 / long as f32;
            img = img.resize(
                ((img.height as f32 * f).round() as usize).max(1),
                ((img.width as f32 * f).round() as usize).max(1),
            );
        }
    }

    let layers = layers.unwrap_or_else(|| net.default_objective());
    let objectives = Objective::parse_list(&layers)?;
    let family = net.family();
    let mut dreamer = Dreamer::shared(net, objectives, device)?.with_cache_limit(cache);
    eprintln!(
        "{family}, {}x{} on {device:?}: {} octaves × {} steps, objectives {layers}",
        img.width, img.height, cfg.octaves, cfg.steps
    );

    let t0 = Instant::now();
    for round in 0..=zoom {
        if round > 0 {
            // Zoom into the centre and dream again: the classic infinite zoom.
            let (h, w) = (img.height, img.width);
            let (ch, cw) = (
                ((h as f32 / zoom_scale).round() as usize).max(1),
                ((w as f32 / zoom_scale).round() as usize).max(1),
            );
            img = img.crop((h - ch) / 2, (w - cw) / 2, ch, cw).resize(h, w);
            cfg.seed = cfg.seed.wrapping_add(1);
        }
        img = dreamer.dream(&img, &cfg, |s| {
            eprintln!(
                "  octave {}/{} {}x{} step {:>2}: objective {:.4}",
                s.octave + 1,
                s.octaves,
                s.width,
                s.height,
                s.step + 1,
                s.objective
            );
        })?;
        if zoom > 0 {
            let path = frame_path(&out, round);
            img.save(&path)?;
            eprintln!("round {round}: wrote {path}");
        }
    }
    if zoom == 0 {
        img.save(&out)?;
    }
    let total = t0.elapsed().as_secs_f64();
    eprintln!("done in {total:.1}s → {out}");
    if timing {
        let t = dreamer.timings();
        eprintln!(
            "timing: {} graphs compiled in {:.2}s (+{:.2}s first runs), {} gradient runs in \
             {:.2}s ({:.0} ms each after the first), host/other {:.2}s",
            t.graphs,
            t.compile_s,
            t.first_run_s,
            t.runs,
            t.run_s,
            1e3 * (t.run_s - t.first_run_s) / (t.runs - t.graphs).max(1) as f64,
            total - t.compile_s - t.run_s
        );
    }
    Ok(())
}

/// `out.png` → `out_0003.png` for zoom frames.
fn frame_path(out: &str, round: usize) -> String {
    match out.rsplit_once('.') {
        Some((stem, ext)) => format!("{stem}_{round:04}.{ext}"),
        None => format!("{out}_{round:04}"),
    }
}
