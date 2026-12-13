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

//! Embed texts with a WeMM-Embedding-Omni dense checkpoint and print their
//! cosine similarities.
//!
//! ```text
//! cargo run -p rlx-wemm --release --example embed -- \
//!     --weights weights/embed/wemm-embedding-omni-0.9b \
//!     [--instruction "…"] [--dim 256] [--device metal] TEXT…
//! ```

use anyhow::{Result, anyhow};
use rlx_runtime::Device;
use rlx_wemm::{Wemm, text_prompt};
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut weights = None;
    let mut instruction = String::new();
    let mut dim = None;
    let mut device = Device::Cpu;
    let mut texts = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().ok_or_else(|| anyhow!("{a} needs a value"));
        match a.as_str() {
            "--weights" => weights = Some(PathBuf::from(val()?)),
            "--instruction" => instruction = val()?,
            "--dim" => dim = Some(val()?.parse()?),
            "--device" => device = val()?.parse().map_err(|e| anyhow!("--device: {e}"))?,
            _ if a.starts_with("--") => return Err(anyhow!("unknown option {a}")),
            _ => texts.push(a),
        }
    }
    let weights = weights.ok_or_else(|| anyhow!("--weights DIR is required"))?;
    if texts.is_empty() {
        return Err(anyhow!("give at least one text"));
    }
    let tok = tokenizers::Tokenizer::from_file(weights.join("tokenizer.json"))
        .map_err(|e| anyhow!("tokenizer.json: {e}"))?;
    let mut model = Wemm::open(&weights, device)?;
    let mut vecs = Vec::new();
    for text in &texts {
        let ids = tok
            .encode(text_prompt(&instruction, text), true)
            .map_err(|e| anyhow!("{e}"))?
            .get_ids()
            .to_vec();
        vecs.push(model.embed_ids(&ids, dim)?);
    }
    println!("{} × {}", vecs.len(), vecs[0].len());
    for (i, a) in vecs.iter().enumerate() {
        let row: Vec<String> = vecs
            .iter()
            .map(|b| format!("{:6.3}", a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>()))
            .collect();
        println!("{}  {}", row.join(" "), texts[i]);
    }
    Ok(())
}
