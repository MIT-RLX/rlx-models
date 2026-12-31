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

//! `rlx-timm`: images → top-k labels, or features.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use rlx_cli::{parse_standard_device, req};
use safetensors::tensor::{Dtype, TensorView};

use crate::preprocess::Resampler;
use crate::runner::ImageClassifier;

const HELP: &str =
    "rlx-timm --model-dir <dir> --image <path> [--image <path> ...] [--top-k 5] [--batch 1]
         [--features out.safetensors] [--test-size] [--resize pillow|pillow12|torchvision]
         [--device cpu|metal|mlx|cuda|rocm|gpu|vulkan]

Prints the best classes of every image. --features saves the penultimate features
[n, d] (and pooler_output of a ViTModel); a checkpoint without a classifier needs it.
--test-size uses a timm checkpoint's test resolution. --resize picks whose resize arithmetic
to reproduce: Pillow 13 (default), older Pillow, or torchvision, which transformers
uses when it is installed.";

pub fn run(args: &[String]) -> Result<()> {
    let mut dir = None::<PathBuf>;
    let mut out = None::<PathBuf>;
    let mut paths: Vec<PathBuf> = vec![];
    let (mut top_k, mut batch) = (5usize, 1usize);
    let mut test_size = false;
    let mut resampler = Resampler::Pillow;
    let mut device = "cpu".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => dir = Some(req(args, &mut i)?.into()),
            "--image" => paths.push(req(args, &mut i)?.into()),
            "--features" => out = Some(req(args, &mut i)?.into()),
            "--top-k" => top_k = req(args, &mut i)?.parse().context("--top-k")?,
            "--batch" => batch = req(args, &mut i)?.parse().context("--batch")?,
            "--device" => device = req(args, &mut i)?,
            "--test-size" => {
                test_size = true;
                i += 1;
            }
            "--resize" => {
                resampler = match req(args, &mut i)?.as_str() {
                    "pillow" => Resampler::Pillow,
                    "pillow12" => Resampler::Pillow12,
                    "torchvision" => Resampler::Torchvision,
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
    ensure!(!paths.is_empty(), "--image is required\n{HELP}");
    let images = paths
        .iter()
        .map(|p| image::open(p).with_context(|| format!("opening {}", p.display())))
        .collect::<Result<Vec<_>>>()?;
    let mut m = ImageClassifier::builder()
        .model_dir(dir)
        .device(parse_standard_device("timm", &device)?)
        .batch(batch)
        .test_size(test_size)
        .resampler(resampler)
        .build()?;
    let c = m.config();
    let (classes, dim) = (c.num_classes, c.feature_dim());
    ensure!(
        classes > 0 || out.is_some(),
        "this checkpoint has no classifier: pass --features to save its features"
    );
    let start = Instant::now();
    let y = m.run(&images)?;
    let ms = start.elapsed().as_secs_f64() * 1e3 / images.len() as f64;
    if classes > 0 {
        for (p, best) in paths.iter().zip(m.top_k(&y, top_k)) {
            println!("{}", p.display());
            for b in best {
                println!("  {:.4}  {}", b.score, b.label);
            }
        }
    }
    if let Some(out) = out {
        let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let mut t = vec![("features", vec![y.n, dim], bytes(&y.features))];
        if !y.pooled.is_empty() {
            let shape = vec![y.n, y.pooled.len() / y.n];
            t.push(("pooler_output", shape, bytes(&y.pooled)));
        }
        let views = t
            .iter()
            .map(|(k, s, b)| Ok((*k, TensorView::new(Dtype::F32, s.clone(), b)?)))
            .collect::<Result<Vec<_>>>()?;
        std::fs::write(&out, safetensors::serialize(views, None)?)
            .with_context(|| format!("writing {}", out.display()))?;
        eprintln!("wrote {}", out.display());
    }
    eprintln!("{ms:.1} ms per image, preprocessing included");
    Ok(())
}
