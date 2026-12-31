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

//! `rlx-segformer`: images to class shares, a label PNG and a coloured overlay.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use rlx_cli::{parse_standard_device, req};

use crate::config::Head;
use crate::postprocess::color;
use crate::preprocess::{Resampler, open_image};
use crate::runner::Segformer;

const HELP: &str = "rlx-segformer --model-dir <dir> --image <path> [--image <path> ...]
         [--out-dir .] [--alpha 0.5] [--size 1024x1024] [--resize torchvision|pillow]
         [--batch 1] [--top-k 5] [--device cpu|metal|mlx|cuda|rocm|gpu|vulkan]

Prints the classes found in every image with their share of the pixels and their
overlay colour, and writes to --out-dir, for photo.jpg:
  photo.labels.png   the class id of every pixel, greyscale, at the image's size
  photo.overlay.png  the image under the class colours, --alpha 0 (image) to 1 (colours)
An image classifier prints its --top-k best classes and writes nothing.
--size (height x width) replaces the size in preprocessor_config.json. --resize picks whose
resize arithmetic to reproduce: torchvision (default, as transformers with torchvision
installed) or Pillow.";

fn size_of(s: &str) -> Result<[usize; 2]> {
    let (h, w) = s.split_once('x').unwrap_or((s, s));
    let n = |v: &str| v.parse().ok().filter(|n| *n > 0);
    n(h).zip(n(w))
        .map(|(h, w)| [h, w])
        .with_context(|| format!("--size {s:?}: expected HEIGHTxWIDTH"))
}

pub fn run(args: &[String]) -> Result<()> {
    let mut dir = None::<PathBuf>;
    let mut out = PathBuf::from(".");
    let mut paths: Vec<PathBuf> = vec![];
    let (mut top_k, mut alpha) = (5usize, 0.5f32);
    let mut device = "cpu".to_string();
    let mut builder = Segformer::builder();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => dir = Some(req(args, &mut i)?.into()),
            "--image" => paths.push(req(args, &mut i)?.into()),
            "--out-dir" => out = req(args, &mut i)?.into(),
            "--alpha" => alpha = req(args, &mut i)?.parse().context("--alpha")?,
            "--top-k" => top_k = req(args, &mut i)?.parse().context("--top-k")?,
            "--batch" => {
                builder = builder.batch(req(args, &mut i)?.parse().context("--batch")?);
            }
            "--size" => builder = builder.size(size_of(&req(args, &mut i)?)?),
            "--device" => device = req(args, &mut i)?,
            "--resize" => {
                builder = builder.resampler(match req(args, &mut i)?.as_str() {
                    "torchvision" => Resampler::Torchvision,
                    "pillow" => Resampler::Pillow,
                    other => bail!("--resize {other:?}"),
                });
            }
            "--help" | "-h" => {
                eprintln!("{HELP}");
                return Ok(());
            }
            other => bail!("unknown flag: {other}\n{HELP}"),
        }
    }
    let dir = dir.with_context(|| format!("--model-dir is required\n{HELP}"))?;
    ensure!(!paths.is_empty(), "--image is required\n{HELP}");
    ensure!((0.0..=1.0).contains(&alpha), "--alpha is from 0 to 1");
    let mut m = builder
        .model_dir(dir)
        .device(parse_standard_device("segformer", &device)?)
        .build()?;
    let segments = m.config().head != Head::Classification;
    let stems = paths
        .iter()
        .map(|p| Some(p.file_stem()?.to_str()?.to_string()))
        .collect::<Option<Vec<String>>>()
        .context("an image path without a UTF-8 file name")?;
    ensure!(
        !segments || stems.iter().collect::<BTreeSet<_>>().len() == stems.len(),
        "two images share a file name, so their outputs would overwrite each other"
    );
    let images = paths
        .iter()
        .map(|p| open_image(p))
        .collect::<Result<Vec<_>>>()?;
    let start = Instant::now();
    if !segments {
        let best = m.classify(&images, top_k)?;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        for (p, best) in paths.iter().zip(best) {
            println!("{}", p.display());
            for b in best {
                println!("  {:.4}  {}", b.score, b.label.trim());
            }
        }
        eprintln!("{ms:.0} ms, compilation included");
        return Ok(());
    }
    let maps = m.segment(&images)?;
    let ms = start.elapsed().as_secs_f64() * 1e3;
    std::fs::create_dir_all(&out).with_context(|| format!("creating {}", out.display()))?;
    for ((p, stem), (im, map)) in paths.iter().zip(&stems).zip(images.iter().zip(&maps)) {
        println!("{} ({}x{})", p.display(), map.width, map.height);
        for (c, share) in map.shares() {
            let [r, g, b] = color(c);
            let label = m.config().label(c);
            println!(
                "  {:6.2}%  {c:3}  #{r:02x}{g:02x}{b:02x}  {}",
                share * 100.0,
                label.trim()
            );
        }
        let labels = out.join(format!("{stem}.labels.png"));
        let over = out.join(format!("{stem}.overlay.png"));
        map.label_image()?
            .save(&labels)
            .with_context(|| format!("writing {}", labels.display()))?;
        map.overlay(&im.to_rgb8(), alpha)?
            .save(&over)
            .with_context(|| format!("writing {}", over.display()))?;
        println!("  wrote {} and {}", labels.display(), over.display());
    }
    eprintln!("{ms:.0} ms, compilation included");
    Ok(())
}
