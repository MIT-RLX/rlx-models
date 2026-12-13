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

//! Greedy chat with Voltron Mini.
//!
//! ```sh
//! cargo run -p rlx-voltron --release --example generate -- \
//!     --weights weights/lm/voltron-1.2-mini --prompt "What is 17 * 23?" [--think] \
//!     [--max-new 256] [--backbone-only]
//! ```
//!
//! The prompt is one user turn in the release's chat template; `--think`
//! leaves the `<think>` block open (the template's default), otherwise it is
//! closed empty. `--backbone-only` runs the LFM3 model without the n-gram
//! memory, for comparison.

use anyhow::{Result, anyhow};
use rlx_runtime::Device;
use std::path::PathBuf;
use std::time::Instant;

fn main() -> Result<()> {
    let mut weights = None;
    let mut prompt = String::from("What is 17 * 23?");
    let (mut think, mut bare, mut max_new) = (false, false, 256usize);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--weights" => weights = args.next().map(PathBuf::from),
            "--prompt" => prompt = args.next().unwrap_or_default(),
            "--max-new" => max_new = args.next().and_then(|v| v.parse().ok()).unwrap_or(max_new),
            "--think" => think = true,
            "--backbone-only" => bare = true,
            other => return Err(anyhow!("unknown argument {other}")),
        }
    }
    let dir = weights.ok_or_else(|| anyhow!("--weights DIR is required"))?;
    let tok =
        tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| anyhow!("{e}"))?;
    let text = format!(
        "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{}",
        if think { "<think>" } else { "<think></think>" }
    );
    let mut ids = vec![
        tok.token_to_id("<|startoftext|>")
            .ok_or_else(|| anyhow!("tokenizer has no <|startoftext|>"))?,
    ];
    ids.extend(
        tok.encode(text, false)
            .map_err(|e| anyhow!("{e}"))?
            .get_ids(),
    );

    let t = Instant::now();
    let mut lm = if bare {
        rlx_voltron::Lfm3Lm::open_hf(&dir, Device::Cpu)?
    } else {
        rlx_voltron::Voltron::open(&dir, Device::Cpu)?.lm
    };
    eprintln!("[voltron] opened in {:.1?}", t.elapsed());
    let t = Instant::now();
    let out = lm.generate_greedy(&ids, max_new)?;
    let secs = t.elapsed().as_secs_f64();
    println!("{}", tok.decode(&out, false).map_err(|e| anyhow!("{e}"))?);
    eprintln!(
        "[voltron] {} prompt + {} new tokens in {secs:.1} s ({:.2} tok/s)",
        ids.len(),
        out.len(),
        out.len() as f64 / secs
    );
    Ok(())
}
