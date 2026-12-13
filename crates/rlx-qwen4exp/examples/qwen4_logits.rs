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

//! Dump the logits of a whole `qwen4exp` checkpoint for comparison with
//! `scripts/qwen4exp_reference.py`.
//!
//! ```text
//! qwen4_logits --gguf SHARD1 --out DIR [--device metal] [--prompt "…" | --ids 1,2,3]
//!              [--gen 8] [--chunk 1] [--host-embed]
//! ```
//!
//! Writes `DIR/ids.txt` (the prompt followed by the greedy continuation),
//! `DIR/positions.txt` (which positions have logits) and `DIR/logits.f32`
//! (`[positions, vocab]`, little-endian). With `--chunk 1` every prompt
//! position is a decode step and gets logits; with a larger chunk the prompt
//! goes through the chunked prefill graph and only its last position does.

use anyhow::{Context, Result, bail};
use rlx_qwen4exp::runner::{Qwen4ExpRunner, RunnerOptions};
use rlx_runtime::Device;
use std::io::Write;
use std::path::PathBuf;

fn parse_device(s: &str) -> Result<Device> {
    match s.to_ascii_lowercase().as_str() {
        "cpu" => Ok(Device::Cpu),
        "metal" => Ok(Device::Metal),
        "mlx" => Ok(Device::Mlx),
        "cuda" => Ok(Device::Cuda),
        other => bail!("unsupported device {other:?}"),
    }
}

fn main() -> Result<()> {
    let mut gguf = None;
    let mut out = None;
    let mut device = Device::Cpu;
    let mut prompt = String::from("The capital of France is");
    let mut ids: Option<Vec<u32>> = None;
    let mut n_gen = 8usize;
    let mut chunk = 1usize;
    let mut host_embed = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut val = || args.next().with_context(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--gguf" => gguf = Some(val()?),
            "--out" => out = Some(PathBuf::from(val()?)),
            "--device" => device = parse_device(&val()?)?,
            "--prompt" => prompt = val()?,
            "--ids" => {
                ids = Some(
                    val()?
                        .split(',')
                        .map(|s| s.trim().parse())
                        .collect::<Result<_, _>>()?,
                )
            }
            "--gen" => n_gen = val()?.parse()?,
            "--chunk" => chunk = val()?.parse()?,
            "--host-embed" => host_embed = true,
            other => bail!("unknown argument {other:?}"),
        }
    }
    let gguf = gguf.context("--gguf is required")?;
    let out = out.context("--out is required")?;
    std::fs::create_dir_all(&out)?;

    let prompt_ids = match ids {
        Some(ids) => ids,
        None => {
            #[cfg(feature = "tokenizer")]
            {
                rlx_qwen4exp::Qwen4Tokenizer::open(&gguf).encode_chat(
                    &[rlx_qwen4exp::ChatTurn::user(&prompt)],
                    rlx_qwen4exp::ReasoningEffort::Off,
                    true,
                )?
            }
            #[cfg(not(feature = "tokenizer"))]
            bail!("--prompt {prompt:?} needs the `tokenizer` feature; pass --ids")
        }
    };

    let opts = RunnerOptions::new(device)
        .prefill_chunk(chunk)
        .host_embed(host_embed);
    let mut runner = Qwen4ExpRunner::open(&gguf, opts)?;
    let vocab = runner.config().vocab_size;

    let mut rows: Vec<Vec<f32>> = Vec::new();
    let mut positions: Vec<usize> = Vec::new();
    let mut logits = if chunk == 1 {
        let mut last = runner.prefill_logits(&prompt_ids[..1])?;
        rows.push(last.clone());
        positions.push(0);
        for (p, &t) in prompt_ids.iter().enumerate().skip(1) {
            last = runner.decode_logits(t)?;
            rows.push(last.clone());
            positions.push(p);
        }
        last
    } else {
        let last = runner.prefill_logits(&prompt_ids)?;
        rows.push(last.clone());
        positions.push(prompt_ids.len() - 1);
        last
    };
    let mut all_ids = prompt_ids.clone();
    for _ in 0..n_gen {
        let next = rlx_runtime::search::argmax_u32(&logits);
        all_ids.push(next);
        logits = runner.decode_logits(next)?;
        rows.push(logits.clone());
        positions.push(all_ids.len() - 1);
    }

    let join = |v: &[usize]| {
        v.iter()
            .map(|x| x.to_string())
            .collect::<Vec<_>>()
            .join(",")
    };
    let ids_usize: Vec<usize> = all_ids.iter().map(|&x| x as usize).collect();
    std::fs::write(out.join("ids.txt"), join(&ids_usize))?;
    std::fs::write(out.join("positions.txt"), join(&positions))?;
    let mut f = std::io::BufWriter::new(std::fs::File::create(out.join("logits.f32"))?);
    for row in &rows {
        assert_eq!(row.len(), vocab);
        for v in row {
            f.write_all(&v.to_le_bytes())?;
        }
    }
    f.flush()?;
    #[cfg(feature = "tokenizer")]
    eprintln!(
        "[qwen4-logits] {} prompt + {n_gen} generated: {:?}",
        prompt_ids.len(),
        rlx_qwen4exp::Qwen4Tokenizer::open(&gguf).decode(&all_ids[prompt_ids.len()..], false)?
    );
    eprintln!(
        "[qwen4-logits] wrote {} rows of {vocab} to {}",
        rows.len(),
        out.display()
    );
    Ok(())
}
