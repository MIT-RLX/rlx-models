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

//! `rlx-clip`: zero-shot classification of images.

use std::path::PathBuf;

use anyhow::{Context, Result, bail, ensure};
use rlx_cli::{parse_standard_device, req};

use crate::runner::{Clip, Towers};

/// The default of `transformers`' zero-shot image classification pipeline.
pub const TEMPLATE: &str = "This is a photo of {}.";

const HELP: &str =
    "rlx-clip --model-dir <dir> --image <path> [--image <path> ...] --labels \"a cat,a dog\"
  [--template \"This is a photo of {}.\"] [--tokenizer <dir>] [--batch <n>]
  [--device cpu|metal|mlx|cuda|rocm|gpu|vulkan]

Prints the probability and the logit of every label for every image, best first.
--labels may be repeated; use --template \"{}\" when they are complete captions.
With --image only, or --labels only, prints cosine similarities among them.";

pub fn run(args: &[String]) -> Result<()> {
    let (mut dir, mut tokenizer) = (None::<PathBuf>, None::<PathBuf>);
    let (mut paths, mut labels) = (Vec::<PathBuf>::new(), Vec::<String>::new());
    let mut template = TEMPLATE.to_string();
    let mut device = "cpu".to_string();
    let mut batch = None::<usize>;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => dir = Some(req(args, &mut i)?.into()),
            "--tokenizer" => tokenizer = Some(req(args, &mut i)?.into()),
            "--image" => paths.push(req(args, &mut i)?.into()),
            "--labels" => labels.extend(
                req(args, &mut i)?
                    .split(',')
                    .map(|l| l.trim().to_string())
                    .filter(|l| !l.is_empty()),
            ),
            "--template" => template = req(args, &mut i)?,
            "--device" => device = req(args, &mut i)?,
            "--batch" => {
                let n = req(args, &mut i)?;
                batch = Some(n.parse().with_context(|| format!("--batch {n:?}"))?);
            }
            "--help" | "-h" => {
                eprintln!("{HELP}");
                return Ok(());
            }
            other => bail!("unknown flag: {other}\n{HELP}"),
        }
    }
    ensure!(
        !paths.is_empty() || !labels.is_empty(),
        "--image and --labels are required\n{HELP}"
    );
    ensure!(
        template.contains("{}"),
        "--template {template:?} has no {{}}"
    );
    let images = paths
        .iter()
        .map(|p| image::open(p).with_context(|| format!("opening {}", p.display())))
        .collect::<Result<Vec<_>>>()?;

    let mut b = Clip::builder()
        .model_dir(dir.context("--model-dir is required")?)
        .device(parse_standard_device("clip", &device)?)
        .towers(match (images.is_empty(), labels.is_empty()) {
            (true, _) => Towers::Text,
            (_, true) => Towers::Image,
            _ => Towers::All,
        })
        .image_batch(batch.unwrap_or(images.len().min(8)))
        .text_batch(batch.unwrap_or(labels.len().min(8)));
    if let Some(t) = tokenizer {
        b = b.tokenizer(t);
    }
    let mut m = b.build()?;

    if images.is_empty() || labels.is_empty() {
        let (e, names) = if images.is_empty() {
            let texts: Vec<String> = labels.iter().map(|l| template.replace("{}", l)).collect();
            (m.encode_texts(&texts)?, texts)
        } else {
            let names = paths.iter().map(|p| p.display().to_string()).collect();
            (m.encode_images(&images)?, names)
        };
        for (row, name) in e.cosine(&e)?.iter().zip(names) {
            let row: Vec<String> = row.iter().map(|v| format!("{v:.4}")).collect();
            println!("{}  {name}", row.join(" "));
        }
        return Ok(());
    }
    let z = m.zero_shot(&images, &labels, &template)?;
    for ((path, probs), logits) in paths.iter().zip(&z.probs).zip(&z.logits) {
        println!("{}", path.display());
        let mut order: Vec<usize> = (0..labels.len()).collect();
        order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
        for l in order {
            println!("  {:.4}  {:8.4}  {}", probs[l], logits[l], labels[l]);
        }
    }
    Ok(())
}
