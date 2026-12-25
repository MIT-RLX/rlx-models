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

//! `rlx-gpt2`: continue a prompt.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use rlx_cli::parse_standard_device;

use crate::{GenerateOptions, Gpt2Model, Gpt2Tokenizer};

const HELP: &str = "\
rlx-gpt2 --weights DIR --prompt TEXT [options]
  --max-new-tokens N   default 64
  --temperature T      sample at this temperature (default 0: greedy)
  --top-k K            sample among the K likeliest tokens
  --top-p P            sample among the likeliest tokens reaching probability P
  --seed N             default 0
  --max-seq N          longest sequence (default: the model's positions)
  --device D           cpu|metal|mlx|cuda|rocm|gpu|vulkan (default cpu)
  --info               print the config and the unused tensors, then exit";

/// `args` without the program name.
pub fn run(args: &[String]) -> Result<()> {
    let (mut weights, mut prompt, mut device) = (None, None, "cpu".to_string());
    let (mut opts, mut max_seq, mut info) = (GenerateOptions::greedy(64), None, false);
    let mut args = args.iter().cloned();
    while let Some(a) = args.next() {
        let mut value = || args.next().with_context(|| format!("{a} needs a value"));
        match a.as_str() {
            "--weights" | "--model-dir" => weights = Some(PathBuf::from(value()?)),
            "--prompt" => prompt = Some(value()?),
            "--max-new-tokens" => opts.max_new_tokens = value()?.parse()?,
            "--temperature" => opts.temperature = value()?.parse()?,
            "--top-k" => opts.top_k = value()?.parse()?,
            "--top-p" => opts.top_p = value()?.parse()?,
            "--seed" => opts.seed = value()?.parse()?,
            "--max-seq" => max_seq = Some(value()?.parse()?),
            "--device" => device = value()?,
            "--info" => info = true,
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            _ => bail!("unknown argument {a}\n{HELP}"),
        }
    }
    let weights = weights.context("--weights DIR is required")?;
    if opts.temperature == 0.0 && (opts.top_k > 0 || opts.top_p < 1.0) {
        bail!("--top-k and --top-p need a --temperature above 0");
    }
    let mut b = Gpt2Model::builder()
        .weights(&weights)
        .device(parse_standard_device("gpt2", &device)?);
    if let Some(n) = max_seq {
        b = b.max_seq(n);
    }
    let mut model = b.build()?;
    if info {
        println!("{:#?}", model.config());
        for (name, reason) in model.unused_tensors() {
            println!("unused: {name}: {reason}");
        }
        return Ok(());
    }
    let prompt = prompt.context("--prompt TEXT is required")?;
    let dir = if weights.is_dir() {
        weights.as_path()
    } else {
        weights.parent().unwrap_or(Path::new("."))
    };
    let tokenizer = Gpt2Tokenizer::from_dir(dir, model.config().arch)?;
    let ids = tokenizer.encode(&prompt)?;
    if ids.is_empty() {
        bail!("the prompt has no tokens");
    }

    // compile and run the prompt first, so that the times below are of tokens
    let start = Instant::now();
    model.prefill(&ids)?;
    let prefill = start.elapsed();
    print!("{prompt}");
    let (mut seen, mut shown) = (vec![], 0);
    let mut times = vec![];
    let mut failed = None;
    let out = model.generate_with(&ids, &opts, &mut |t| {
        times.push(Instant::now());
        seen.push(t);
        match tokenizer.decode(&seen) {
            // an unfinished UTF-8 sequence waits for its next token
            Ok(text) if !text.ends_with('\u{fffd}') => {
                print!("{}", text.get(shown..).unwrap_or(""));
                shown = text.len();
                std::io::stdout().flush().is_ok()
            }
            Ok(_) => true,
            Err(e) => {
                failed = Some(e);
                false
            }
        }
    })?;
    println!();
    if let Some(e) = failed {
        return Err(e);
    }
    let ms = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1e3;
    let mut steps: Vec<f64> = times.windows(2).map(|w| ms(w[0], w[1])).collect();
    steps.sort_by(f64::total_cmp);
    eprintln!(
        "[{} prompt tokens in {:.0} ms with compilation; {} new, {:?}; median {:.1} ms/token]",
        ids.len(),
        prefill.as_secs_f64() * 1e3,
        out.tokens.len(),
        out.reason,
        steps.get(steps.len() / 2).copied().unwrap_or(0.0),
    );
    Ok(())
}
