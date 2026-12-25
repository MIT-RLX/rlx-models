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

//! `rlx-t5` command line.

use crate::{EarlyStopping, GenerateConfig, T5Config, T5Encoder, T5Model, T5Tokenizer, TokenBatch};
use anyhow::{Context, Result, bail, ensure};
use safetensors::Dtype;
use safetensors::tensor::TensorView;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Instant;

const HELP: &str = "\
rlx-t5 --model-dir DIR --text TEXT [--text TEXT ...]

  --model-dir DIR           config.json, weights and tokenizer
  --text TEXT               prompt; repeat for a batch
  --task NAME               take prefix and settings from task_specific_params
                            (T5: summarization, translation_en_to_de, ...)
  --max-new-tokens N        default: generation_config.json, else 128
  --beams N                 beam search; 1 is greedy
  --length-penalty X
  --no-repeat-ngram N
  --min-length N
  --early-stopping true|false|never
  --encode OUT.safetensors  write encoder hidden states instead of generating
  --device NAME             cpu (default), metal, mlx, cuda, rocm, gpu, vulkan
  --verbose                 token ids, timing and unread tensors on stderr";

fn parse<T: FromStr>(flag: &str, v: &str) -> Result<T>
where
    T::Err: std::error::Error + Send + Sync + 'static,
{
    v.parse().with_context(|| format!("{flag} {v}"))
}

/// Run the command line; `args` excludes the program name.
pub fn run(args: &[String]) -> Result<()> {
    let mut dir = None;
    let mut texts = Vec::new();
    let mut task = None;
    let mut encode = None;
    let mut device = "cpu".to_string();
    let mut verbose = false;
    let mut settings: Vec<(String, String)> = Vec::new();
    let mut args = args.iter().cloned();
    while let Some(a) = args.next() {
        match a.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            "--verbose" => {
                verbose = true;
                continue;
            }
            _ => {}
        }
        let v = args.next().with_context(|| format!("{a} needs a value"));
        match a.as_str() {
            "--model-dir" => dir = Some(PathBuf::from(v?)),
            "--text" => texts.push(v?),
            "--task" => task = Some(v?),
            "--encode" => encode = Some(PathBuf::from(v?)),
            "--device" => device = v?,
            "--max-new-tokens" | "--beams" | "--length-penalty" | "--no-repeat-ngram"
            | "--min-length" | "--early-stopping" => settings.push((a, v?)),
            other => bail!("unknown argument {other}\n\n{HELP}"),
        }
    }
    let dir = dir.context("--model-dir is required")?;
    ensure!(!texts.is_empty(), "--text is required");
    let device = rlx_cli::parse_standard_device("t5", &device)?;

    let cfg = T5Config::from_file(&dir)?;
    let mut opts = GenerateConfig::from_dir(&dir)?;
    if let Some(task) = task {
        let prefix = opts.apply_task(&cfg, &task)?;
        for t in &mut texts {
            t.insert_str(0, &prefix);
        }
    }
    for (flag, v) in &settings {
        match flag.as_str() {
            "--max-new-tokens" => opts.max_new_tokens = parse(flag, v)?,
            "--beams" => opts.num_beams = parse(flag, v)?,
            "--length-penalty" => opts.length_penalty = parse(flag, v)?,
            "--no-repeat-ngram" => opts.no_repeat_ngram_size = parse(flag, v)?,
            "--min-length" => opts.min_length = parse(flag, v)?,
            _ => {
                opts.early_stopping = match v.as_str() {
                    "true" => EarlyStopping::Full,
                    "false" => EarlyStopping::Heuristic,
                    "never" => EarlyStopping::Never,
                    _ => bail!("{flag} {v}"),
                }
            }
        }
    }

    let tk = T5Tokenizer::load(&dir)?;
    let ids = texts
        .iter()
        .map(|t| tk.encode(t))
        .collect::<Result<Vec<_>>>()?;
    let batch = TokenBatch::pad(&ids, cfg.pad_token_id)?;
    if verbose {
        eprintln!("source ids: {ids:?}");
    }

    if let Some(out) = encode {
        let mut enc = T5Encoder::load(&dir, device)?;
        let hidden = enc.encode(&batch)?;
        let bytes: Vec<u8> = hidden.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mask: Vec<u8> = batch.keep.iter().map(|&k| k as u8).collect();
        let shape = vec![batch.batch, batch.len];
        let hidden_shape = vec![batch.batch, batch.len, cfg.d_model];
        let tensors = [
            (
                "last_hidden_state",
                TensorView::new(Dtype::F32, hidden_shape.clone(), &bytes)?,
            ),
            ("attention_mask", TensorView::new(Dtype::U8, shape, &mask)?),
        ];
        safetensors::serialize_to_file(tensors, None, &out)?;
        println!("{}: last_hidden_state {hidden_shape:?}", out.display());
        return Ok(());
    }

    let mut model = T5Model::load(&dir, device)?;
    if verbose {
        for (name, why) in model.unused_tensors() {
            eprintln!("not read: {name} ({why})");
        }
    }
    let t = Instant::now();
    let out = model.generate(&batch, &opts)?;
    if verbose {
        let n: usize = out.iter().map(|s| s.len() - 1).sum();
        eprintln!("output ids: {out:?}");
        eprintln!("{n} tokens in {:.2?}, graph builds included", t.elapsed());
    }
    for seq in &out {
        println!("{}", tk.decode(seq)?);
    }
    Ok(())
}
