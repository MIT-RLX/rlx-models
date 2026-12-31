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

//! One chat turn with Marlin-4B-Dory.
//!
//! ```text
//! cargo run -p rlx-marlin --release --features metal --example chat -- \
//!     --weights weights/lm/marlin-4b-dory --prompt "What is 17 * 23?" --device metal
//! ```
//!
//! `--precision q4` packs the weights to 4 bits while loading (see the
//! `quantize` example to do that once). `--mode silent` (default) reasons in at most `--budget` slots fed as soft
//! top-`--k` embeddings and prints only the answer; `--k 1` feeds tokens.
//! `plain` decodes token by token, reasoning included; `commit` writes
//! `--slots` slots after BOS and answers from them (the paper's two phases).

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Result, anyhow, bail};
use rlx_marlin::{CommitOptions, Dory2, Marlin, Precision, SilentOptions};
use rlx_runtime::Device;

fn main() -> Result<()> {
    let (mut weights, mut prompt) = (None, None);
    let (mut mode, mut system) = ("silent".to_string(), String::new());
    let (mut budget, mut slots, mut max_tokens) = (512usize, 4usize, 512usize);
    let (mut k, mut loops) = (None, None);
    let (mut think, mut show, mut timing) = (true, false, false);
    let mut device = Device::Cpu;
    let mut precision = Precision::Stored;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().ok_or_else(|| anyhow!("{a} needs a value"));
        match a.as_str() {
            "--weights" => weights = Some(PathBuf::from(val()?)),
            "--prompt" => prompt = Some(val()?),
            "--system" => system = val()?,
            "--mode" => mode = val()?,
            "--budget" => budget = val()?.parse()?,
            "--slots" => slots = val()?.parse()?,
            "--k" => k = Some(val()?.parse::<usize>()?),
            "--loops" => loops = Some(val()?.parse::<usize>()?),
            "--max-tokens" => max_tokens = val()?.parse()?,
            "--no-think" => think = false,
            "--show-reasoning" => show = true,
            "--timing" => timing = true,
            "--precision" => precision = val()?.parse()?,
            "--device" => device = val()?.parse().map_err(|e| anyhow!("--device: {e}"))?,
            _ => bail!("unknown argument {a}"),
        }
    }
    let weights = weights.ok_or_else(|| anyhow!("--weights DIR is required"))?;
    let prompt = prompt.ok_or_else(|| anyhow!("--prompt TEXT is required"))?;
    if mode == "silent" && !think {
        bail!("--no-think leaves nothing to do silently; use --mode plain");
    }
    let tok = tokenizers::Tokenizer::from_file(weights.join("tokenizer.json"))
        .map_err(|e| anyhow!("tokenizer.json: {e}"))?;
    let decode = |ids: &[u32]| tok.decode(ids, true).map_err(|e| anyhow!("{e}"));
    // The release's chat template for one user turn.
    let open = if think {
        "<think>\n"
    } else {
        "<think></think>"
    };
    let text = format!(
        "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n\
         <|im_start|>assistant\n{open}"
    );
    let mut ids = tok
        .encode(text, false)
        .map_err(|e| anyhow!("{e}"))?
        .get_ids()
        .to_vec();

    let mut m = Marlin::new(Dory2::open_with(&weights, device, precision)?);
    let start = Instant::now();
    let mut first = None;
    let mut seen: Vec<u32> = Vec::new();
    let mut shown = 0;
    let mut on_token = |t: u32| {
        first.get_or_insert_with(|| start.elapsed());
        seen.push(t);
        // Hold back a partial UTF-8 character.
        if let Ok(s) = tok.decode(&seen, true)
            && !s.ends_with('\u{fffd}')
            && s.len() > shown
        {
            print!("{}", &s[shown..]);
            let _ = std::io::stdout().flush();
            shown = s.len();
        }
        true
    };
    let steps = match mode.as_str() {
        "silent" => {
            let end = tok
                .token_to_id("</think>")
                .ok_or_else(|| anyhow!("the tokenizer has no </think>"))?;
            let mut o = SilentOptions::new(end);
            o.budget = budget;
            o.projection.k = k.unwrap_or(o.projection.k);
            o.loops = loops.unwrap_or(o.loops);
            let out = m.generate_silent(&ids, &o, max_tokens, &mut on_token)?;
            eprintln!(
                "\n[{} silent slots, {}]",
                out.reasoning.len(),
                if out.self_halted {
                    "closed by the model"
                } else {
                    "budget reached"
                }
            );
            if show {
                eprintln!("[top tokens: {}]", decode(&out.reasoning)?);
            }
            out.reasoning.len() + out.answer.len()
        }
        "plain" => m
            .generate_greedy(&ids, loops.unwrap_or(2), max_tokens, &mut on_token)?
            .len(),
        "commit" => {
            ids.insert(0, m.model.config().bos.ok_or_else(|| anyhow!("no BOS id"))?);
            let mut o = CommitOptions {
                slots,
                ..Default::default()
            };
            o.projection.k = k.unwrap_or(o.projection.k);
            if let Some(n) = loops {
                o.loops = (n, n);
            }
            let (s, out) = m.generate_committed(&ids, &o, max_tokens)?;
            println!("{}", decode(&out)?);
            eprintln!(
                "[top tokens of the {slots} slots: {:?}]",
                decode(&s.tokens)?
            );
            out.len()
        }
        _ => bail!("--mode is silent, plain or commit"),
    };
    println!();
    if timing {
        let t = start.elapsed();
        eprintln!(
            "[{} prompt ids, {steps} steps in {t:.1?} including compilation; first visible token \
             after {:.1?}]",
            ids.len(),
            first.unwrap_or(t)
        );
    }
    Ok(())
}
