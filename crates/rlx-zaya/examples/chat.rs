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

//! One greedy chat turn with ZAYA.
//!
//! ```text
//! cargo run -p rlx-zaya --release --example chat -- --weights weights/lm/zaya1.5-8b-diffusion \
//!     --prompt "…" [--think] [--max-tokens 256] [--device metal]
//! ```
//!
//! The prompt is the release's chat template for one user turn (empty system
//! turn; `--think` opens a reasoning block, otherwise an empty one is closed).

use anyhow::{Result, anyhow};
use rlx_runtime::Device;
use rlx_zaya::Zaya;
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut weights = None;
    let mut prompt = None;
    let mut think = false;
    let mut max_tokens = 256usize;
    let mut device = Device::Cpu;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().ok_or_else(|| anyhow!("{a} needs a value"));
        match a.as_str() {
            "--weights" => weights = Some(PathBuf::from(val()?)),
            "--prompt" => prompt = Some(val()?),
            "--think" => think = true,
            "--max-tokens" => max_tokens = val()?.parse()?,
            "--device" => device = val()?.parse().map_err(|e| anyhow!("--device: {e}"))?,
            _ => return Err(anyhow!("unknown argument {a}")),
        }
    }
    let weights = weights.ok_or_else(|| anyhow!("--weights DIR is required"))?;
    let prompt = prompt.ok_or_else(|| anyhow!("--prompt TEXT is required"))?;
    let tok = tokenizers::Tokenizer::from_file(weights.join("tokenizer.json"))
        .map_err(|e| anyhow!("tokenizer.json: {e}"))?;
    let open = if think {
        "<think>\n"
    } else {
        "<think></think>\n\n"
    };
    let text = format!(
        "<bos><|im_start|>system\n<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{open}"
    );
    let ids = tok
        .encode(text, false)
        .map_err(|e| anyhow!("{e}"))?
        .get_ids()
        .to_vec();
    let mut model = Zaya::open(&weights, device)?;
    let t = std::time::Instant::now();
    let out = model.generate_greedy(&ids, max_tokens)?;
    eprintln!("{} tokens in {:.1?}", out.len(), t.elapsed());
    println!("{}", tok.decode(&out, true).map_err(|e| anyhow!("{e}"))?);
    Ok(())
}
