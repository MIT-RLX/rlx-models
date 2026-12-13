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

//! One chat turn with FLUNG.
//!
//! ```text
//! cargo run -p rlx-flung --release --example chat -- --weights weights/lm/flung-8b \
//!     --prompt "…" [--steps 64] [--max-tokens 256] [--seed 1973] [--device metal]
//! ```
//!
//! The prompt is the release's Qwen3 chat template for one user turn (its empty
//! `<think>` block removed); decoding stops after the block holding `<|im_end|>`.

use anyhow::{Result, anyhow};
use rlx_flung::{Flung, SampleSettings, SeededNoise};
use rlx_runtime::Device;
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut weights = None;
    let mut prompt = None;
    let mut s = SampleSettings::default();
    let mut seed = 1973u64;
    let mut device = Device::Cpu;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().ok_or_else(|| anyhow!("{a} needs a value"));
        match a.as_str() {
            "--weights" => weights = Some(PathBuf::from(val()?)),
            "--prompt" => prompt = Some(val()?),
            "--steps" => s.steps = val()?.parse()?,
            "--max-tokens" => s.max_new_tokens = val()?.parse()?,
            "--temperature" => s.temperature = val()?.parse()?,
            "--seed" => seed = val()?.parse()?,
            "--device" => device = val()?.parse().map_err(|e| anyhow!("--device: {e}"))?,
            _ => return Err(anyhow!("unknown argument {a}")),
        }
    }
    let weights = weights.ok_or_else(|| anyhow!("--weights DIR is required"))?;
    let prompt = prompt.ok_or_else(|| anyhow!("--prompt TEXT is required"))?;
    let tok = tokenizers::Tokenizer::from_file(weights.join("tokenizer.json"))
        .map_err(|e| anyhow!("tokenizer.json: {e}"))?;
    let text = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
    let ids = tok
        .encode(text, false)
        .map_err(|e| anyhow!("{e}"))?
        .get_ids()
        .to_vec();
    let end = tok
        .token_to_id("<|im_end|>")
        .ok_or_else(|| anyhow!("tokenizer has no <|im_end|>"))?;
    let mut model = Flung::open(&weights, device)?;
    let t = std::time::Instant::now();
    let mut out = model.generate(&ids, end, &s, &mut SeededNoise::new(seed))?;
    eprintln!("{} tokens in {:.1?}", out.len(), t.elapsed());
    if let Some(i) = out.iter().position(|&t| t == end) {
        out.truncate(i);
    }
    println!(
        "{}",
        tok.decode(&out, true).map_err(|e| anyhow!("{e}"))?.trim()
    );
    Ok(())
}
