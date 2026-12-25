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

//! `rlx-clap`: zero-shot classification of WAV files.

use std::path::PathBuf;

use anyhow::{Context, Result, bail, ensure};
use rlx_cli::{parse_standard_device, req};

use crate::features::{Crop, load_wav};
use crate::runner::{Clap, Towers, captions, longest};

/// The default of `transformers`' zero-shot audio classification pipeline.
pub const TEMPLATE: &str = "This is a sound of {}.";

const HELP: &str = "rlx-clap --model-dir <dir> --audio <file.wav> [--audio <file.wav> ...]
  --labels \"a dog,rain\" [--template \"This is a sound of {}.\"] [--crop 0.0] [--batch <n>]
  [--device cpu|metal|mlx|cuda|rocm|gpu|vulkan]

Prints the probability and the logit of every label for every file, best first.
--labels may be repeated; use --template \"{}\" when they are complete captions.
With --audio only, or --labels only, prints cosine similarities among them.
WAV: 16-bit PCM or 32-bit float, any rate and channel count. Of audio longer than 10 s
a 10 s window is read (a fusion model reads all of it shrunk, and three windows);
--crop places it, from 0 (start) to 1 (end).";

pub fn run(args: &[String]) -> Result<()> {
    let mut dir = None::<PathBuf>;
    let (mut paths, mut labels) = (Vec::<PathBuf>::new(), Vec::<String>::new());
    let mut template = TEMPLATE.to_string();
    let mut device = "cpu".to_string();
    let mut batch = None::<usize>;
    let mut crop = 0f64;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => dir = Some(req(args, &mut i)?.into()),
            "--audio" => paths.push(req(args, &mut i)?.into()),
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
            "--crop" => {
                let f = req(args, &mut i)?;
                crop = f.parse().with_context(|| format!("--crop {f:?}"))?;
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
        "--audio and --labels are required\n{HELP}"
    );
    ensure!(
        (0.0..=1.0).contains(&crop),
        "--crop {crop}: expected 0 to 1"
    );
    let dir = dir.context("--model-dir is required")?;
    let texts = captions(&labels, &template)?;
    let mut b = Clap::builder()
        .model_dir(&dir)
        .device(parse_standard_device("clap", &device)?)
        .towers(match (paths.is_empty(), labels.is_empty()) {
            (true, _) => Towers::Text,
            (_, true) => Towers::Audio,
            _ => Towers::All,
        })
        .audio_batch(batch.unwrap_or(1))
        .text_batch(batch.unwrap_or(texts.len().min(8)));
    if !texts.is_empty() {
        b = b.text_len(longest(&dir, &texts)?);
    }
    let mut m = b.build()?;

    let audio = if paths.is_empty() {
        None
    } else {
        let rate = m.sampling_rate()?;
        let clips = paths
            .iter()
            .map(|p| load_wav(p, rate))
            .collect::<Result<Vec<_>>>()?;
        Some(m.encode_audio_at(&clips, Crop::Fraction(crop))?)
    };
    let text = if texts.is_empty() {
        None
    } else {
        Some(m.encode_texts(&texts)?)
    };
    let names = || paths.iter().map(|p| p.display().to_string());
    match (audio, text) {
        (Some(a), Some(t)) => {
            let z = m.classify(&a, &t)?;
            for ((name, probs), logits) in names().zip(&z.probs).zip(&z.logits) {
                println!("{name}");
                let mut order: Vec<usize> = (0..labels.len()).collect();
                order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
                for l in order {
                    println!("  {:.4}  {:8.4}  {}", probs[l], logits[l], labels[l]);
                }
            }
        }
        (Some(e), None) => similarities(&e, names())?,
        (None, Some(e)) => similarities(&e, texts.into_iter())?,
        (None, None) => unreachable!("checked above"),
    }
    Ok(())
}

fn similarities(e: &crate::runner::Embeddings, names: impl Iterator<Item = String>) -> Result<()> {
    for (row, name) in e.cosine(e)?.iter().zip(names) {
        let row: Vec<String> = row.iter().map(|v| format!("{v:.4}")).collect();
        println!("{}  {name}", row.join(" "));
    }
    Ok(())
}
