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

//! `rlx-ast`: WAV files → top-k labels.

use std::path::PathBuf;

use anyhow::{Context, Result, bail, ensure};
use rlx_cli::{parse_standard_device, req};

use crate::config::Scores;
use crate::features::load_wav;
use crate::runner::AudioClassifier;

const HELP: &str = "rlx-ast --model-dir <dir> --audio <file.wav> [--audio <file.wav> ...]
  [--top-k 5] [--scores softmax|sigmoid|none] [--batch <n>]
  [--device cpu|metal|mlx|cuda|rocm|gpu|vulkan]

Prints the best labels of every file. WAV: 16-bit PCM or 32-bit float, any rate and
channel count. Audio longer than the model's window (10.24 s for the AudioSet models,
1.3 s for speech commands) is cut. The default score is the checkpoint's, normally
softmax; AudioSet labels are not exclusive, so --scores sigmoid suits them better.";

pub fn run(args: &[String]) -> Result<()> {
    let mut dir = None::<PathBuf>;
    let mut paths = Vec::<PathBuf>::new();
    let mut device = "cpu".to_string();
    let (mut k, mut batch) = (5usize, None::<usize>);
    let mut scores = None::<Scores>;
    let number = |flag: &str, s: String| -> Result<usize> {
        s.parse().with_context(|| format!("{flag} {s:?}"))
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => dir = Some(req(args, &mut i)?.into()),
            "--audio" => paths.push(req(args, &mut i)?.into()),
            "--top-k" => k = number("--top-k", req(args, &mut i)?)?,
            "--batch" => batch = Some(number("--batch", req(args, &mut i)?)?),
            "--scores" => scores = Some(Scores::parse(&req(args, &mut i)?)?),
            "--device" => device = req(args, &mut i)?,
            "--help" | "-h" => {
                eprintln!("{HELP}");
                return Ok(());
            }
            other => bail!("unknown flag: {other}\n{HELP}"),
        }
    }
    ensure!(!paths.is_empty(), "--audio is required\n{HELP}");
    let mut b = AudioClassifier::builder()
        .model_dir(dir.context("--model-dir is required")?)
        .device(parse_standard_device("ast", &device)?)
        .batch(batch.unwrap_or(1));
    if let Some(s) = scores {
        b = b.scores(s);
    }
    let mut m = b.build()?;
    let rate = m.sampling_rate();
    let clips = paths
        .iter()
        .map(|p| load_wav(p, rate))
        .collect::<Result<Vec<_>>>()?;
    for (path, best) in paths.iter().zip(m.classify(&clips, k)?) {
        println!("{}", path.display());
        for p in best {
            println!("  {:.4}  {}", p.score, p.label);
        }
    }
    Ok(())
}
