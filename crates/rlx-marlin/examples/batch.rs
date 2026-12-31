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

//! Many prompts through Marlin-4B-Dory's silent mode, one JSON line each.
//!
//! ```text
//! cargo run -p rlx-marlin --release --features metal --example batch -- \
//!     --weights weights/lm/marlin-4b-dory --input q.jsonl --device metal > out.jsonl
//! ```
//!
//! Input lines: `{"id": …, "user": "…", "system": "…", "budget": 512}` (the
//! last two optional). Output lines: slots used, whether the model closed the
//! block itself, the answer and the reasoning's top tokens. `--first` only
//! reads the prompt and reports how the first slot ranks `</think>`.

use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use rlx_marlin::{Dory2, Marlin, Precision, SilentOptions};
use rlx_runtime::Device;
use serde_json::{Value, json};

fn main() -> Result<()> {
    let (mut weights, mut input) = (None, None);
    let (mut budget, mut max_tokens, mut k, mut loops) = (512usize, 512usize, 8usize, 2usize);
    let mut first = false;
    let mut device = Device::Cpu;
    let mut precision = Precision::Stored;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().ok_or_else(|| anyhow!("{a} needs a value"));
        match a.as_str() {
            "--weights" => weights = Some(PathBuf::from(val()?)),
            "--input" => input = Some(PathBuf::from(val()?)),
            "--budget" => budget = val()?.parse()?,
            "--max-tokens" => max_tokens = val()?.parse()?,
            "--k" => k = val()?.parse()?,
            "--loops" => loops = val()?.parse()?,
            "--first" => first = true,
            "--precision" => precision = val()?.parse()?,
            "--device" => device = val()?.parse().map_err(|e| anyhow!("--device: {e}"))?,
            _ => bail!("unknown argument {a}"),
        }
    }
    let weights = weights.ok_or_else(|| anyhow!("--weights DIR is required"))?;
    let input = input.ok_or_else(|| anyhow!("--input FILE is required"))?;
    let tok = tokenizers::Tokenizer::from_file(weights.join("tokenizer.json"))
        .map_err(|e| anyhow!("tokenizer.json: {e}"))?;
    let decode = |ids: &[u32]| tok.decode(ids, true).map_err(|e| anyhow!("{e}"));
    let end = tok
        .token_to_id("</think>")
        .ok_or_else(|| anyhow!("the tokenizer has no </think>"))?;
    let mut m = Marlin::new(Dory2::open_with(&weights, device, precision)?);
    let file = std::fs::File::open(&input).with_context(|| format!("open {}", input.display()))?;
    for line in std::io::BufReader::new(file).lines() {
        let q: Value = serde_json::from_str(&line?)?;
        let user = q["user"]
            .as_str()
            .ok_or_else(|| anyhow!("a line has no \"user\" text"))?;
        let system = q["system"].as_str().unwrap_or("");
        let text = format!(
            "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n\
             <|im_start|>assistant\n<think>\n"
        );
        let enc = tok.encode(text, false).map_err(|e| anyhow!("{e}"))?;
        let ids = enc.get_ids();
        let start = Instant::now();
        m.model.reset();
        let out = if first {
            m.model.set_loops(loops)?;
            let logits = m.model.feed(ids)?;
            let close = logits[end as usize];
            let (top, best) = logits
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != end as usize)
                .fold(
                    (0, f32::NEG_INFINITY),
                    |a, (i, &v)| {
                        if v > a.1 { (i, v) } else { a }
                    },
                );
            json!({
                "id": q["id"], "closes": close > best, "margin": close - best,
                "other": decode(&[top as u32])?, "secs": start.elapsed().as_secs_f32(),
            })
        } else {
            let mut o = SilentOptions::new(end);
            o.budget = q["budget"].as_u64().map_or(budget, |b| b as usize);
            o.projection.k = k;
            o.loops = loops;
            let r = m.generate_silent(ids, &o, max_tokens, &mut |_| true)?;
            json!({
                "id": q["id"], "slots": r.reasoning.len(), "self_halted": r.self_halted,
                "answer_tokens": r.answer.len(), "answer": decode(&r.answer)?,
                "reasoning": decode(&r.reasoning)?, "secs": start.elapsed().as_secs_f32(),
            })
        };
        let mut w = std::io::stdout().lock();
        writeln!(w, "{out}")?;
        w.flush()?;
    }
    Ok(())
}
