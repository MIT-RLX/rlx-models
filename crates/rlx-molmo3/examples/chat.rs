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

//! One text turn with a Molmo3 checkpoint.
//!
//! ```text
//! cargo run -p rlx-molmo3 --release --example chat -- \
//!     --weights weights/vlm/molmo3-4b --prompt "…" [--max-tokens 256] [--device metal]
//! ```

use anyhow::{Result, anyhow};
use rlx_molmo3::{Molmo3Text, chat_prompt};
use rlx_runtime::Device;
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut weights = None;
    let mut prompt = None;
    let mut max_tokens = 256usize;
    let mut device = Device::Cpu;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().ok_or_else(|| anyhow!("{a} needs a value"));
        match a.as_str() {
            "--weights" => weights = Some(PathBuf::from(val()?)),
            "--prompt" => prompt = Some(val()?),
            "--max-tokens" => max_tokens = val()?.parse()?,
            "--device" => device = val()?.parse().map_err(|e| anyhow!("--device: {e}"))?,
            _ => return Err(anyhow!("unknown argument {a}")),
        }
    }
    let weights = weights.ok_or_else(|| anyhow!("--weights DIR is required"))?;
    let prompt = prompt.ok_or_else(|| anyhow!("--prompt TEXT is required"))?;
    let tok = tokenizers::Tokenizer::from_file(weights.join("tokenizer.json"))
        .map_err(|e| anyhow!("tokenizer.json: {e}"))?;
    let ids = tok
        .encode(chat_prompt(&prompt), false)
        .map_err(|e| anyhow!("{e}"))?
        .get_ids()
        .to_vec();
    let mut model = Molmo3Text::open(&weights, device)?;
    let t = std::time::Instant::now();
    let out = model.generate(&ids, max_tokens)?;
    eprintln!("{} tokens in {:.1?}", out.len(), t.elapsed());
    println!("{}", tok.decode(&out, true).map_err(|e| anyhow!("{e}"))?);
    Ok(())
}
