// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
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

//! `rlx-inkling2`: greedy chat / completion with Inkling 2.
//!
//! ```text
//! rlx-inkling2 --weights Inkling-2-Mini-UD-Q4_K_M.gguf --prompt "…"
//!     [--tokenizer tokenizer.json] [--system TEXT] [--effort high|0.5|…] [--raw]
//!     [--image photo.png …] [--mmproj mmproj-F32.gguf]
//!     [--prompt-ids 1,2,3] [--max-tokens N] [--ctx N] [--passes N] [--device D] [--timing]
//! ```
//!
//! `--weights` takes a `.gguf` (either layout), a directory holding one, or the
//! HF checkpoint directory. `--prompt` is wrapped in the chat template unless
//! `--raw`; the tokenizer is `--tokenizer`, else a `tokenizer.json` beside the
//! weights, else the vocabulary in the GGUF.
//!
//! `--image` (repeatable) puts the images ahead of the text in the user turn,
//! one placeholder token per 40 × 40 tile. The vision tower comes from
//! `--mmproj`, else an `mmproj-*.gguf` beside the weights (F32 first), else the
//! HF checkpoint directory itself.
//!
//! `--passes` runs the looped core that many times; only checkpoints trained
//! with a variable pass count (`is_varloop` / `loop.varying`) accept another
//! count than the stored one. The released Mini is a fixed 3-pass loop.

use crate::chat::{ReasoningEffort, format_chat_with_images};
use crate::inkling2::session::{Inkling2Model, Inkling2Options};
use crate::inkling2::vision::{Image, VisionSource, VisionTower, expand_image_tokens};
use anyhow::{Context, Result, anyhow, bail};
use rlx_runtime::Device;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

const USAGE: &str = "usage: rlx-inkling2 --weights PATH (--prompt TEXT | --prompt-ids IDS) \
     [--tokenizer tokenizer.json] [--system TEXT] [--effort E] [--raw] [--image PNG]… \
     [--mmproj GGUF] [--max-tokens N] [--ctx N] [--prefill-chunk N] [--passes N] [--device D] [--timing]";

pub fn run(args: &[String]) -> Result<()> {
    let mut weights: Option<PathBuf> = None;
    let mut tokenizer: Option<PathBuf> = None;
    let (mut images, mut mmproj): (Vec<PathBuf>, Option<PathBuf>) = (Vec::new(), None);
    let (mut prompt, mut ids, mut system) = (None, None, None);
    let mut effort = ReasoningEffort::High;
    let (mut raw, mut timing) = (false, false);
    let mut max_tokens = 64usize;
    let mut chunk_override: Option<usize> = None;
    let mut opts = Inkling2Options::default();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || {
            it.next()
                .cloned()
                .ok_or_else(|| anyhow!("{a} needs a value\n{USAGE}"))
        };
        match a.as_str() {
            "--weights" => weights = Some(val()?.into()),
            "--tokenizer" => tokenizer = Some(val()?.into()),
            "--prompt" => prompt = Some(val()?),
            "--system" => system = Some(val()?),
            "--effort" => effort = ReasoningEffort::parse(&val()?)?,
            "--raw" => raw = true,
            "--image" => images.push(val()?.into()),
            "--mmproj" => mmproj = Some(val()?.into()),
            "--prompt-ids" => {
                ids = Some(
                    val()?
                        .split(',')
                        .map(|s| s.trim().parse::<u32>())
                        .collect::<Result<Vec<_>, _>>()
                        .context("--prompt-ids")?,
                )
            }
            "--max-tokens" => max_tokens = val()?.parse()?,
            "--ctx" => opts.context = val()?.parse()?,
            "--passes" => opts.passes = Some(val()?.parse()?),
            "--prefill-chunk" => chunk_override = Some(val()?.parse::<usize>()?.max(1)),
            "--device" => opts.device = rlx_cli::parse_device(&val()?)?,
            "--timing" => timing = true,
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            other => bail!("unknown argument `{other}`\n{USAGE}"),
        }
    }
    let weights = weights.ok_or_else(|| anyhow!("--weights is required\n{USAGE}"))?;
    opts.prefill_chunk =
        chunk_override.unwrap_or(if matches!(opts.device, Device::Cuda | Device::Metal) {
            512
        } else {
            32
        });
    let tok = tokenizer.as_deref();
    if !images.is_empty() && (raw || ids.is_some()) {
        bail!("--image needs a chat --prompt (not --raw / --prompt-ids)");
    }
    let ids = match (ids, prompt) {
        (Some(ids), _) => ids,
        (None, Some(p)) => {
            let text = if raw {
                p
            } else {
                format_chat_with_images(system.as_deref(), &p, effort, images.len())
            };
            rlx_core::tokenizer::encode_prompt_auto(&weights, tok, &text)?
        }
        (None, None) => bail!("--prompt or --prompt-ids is required\n{USAGE}"),
    };

    let t0 = Instant::now();
    let device = opts.device;
    let mut model = Inkling2Model::open(&weights, opts)?;
    let eos = model.cfg.eos;
    let t_open = t0.elapsed();
    let t_vision = Instant::now();
    let (ids, features) = if images.is_empty() {
        (ids, Vec::new())
    } else {
        let tower_path = mmproj
            .or_else(|| VisionSource::find_beside(&weights))
            .or_else(|| weights.is_dir().then(|| weights.clone()))
            .ok_or_else(|| {
                anyhow!("--image needs --mmproj (no mmproj-*.gguf beside the weights)")
            })?;
        let mut tower = VisionTower::open(&tower_path, device)?;
        let (mut tiles, mut features) = (Vec::new(), Vec::new());
        for path in &images {
            let (prep, rows) = tower.encode(&Image::open(path)?)?;
            tiles.push(prep.tokens());
            features.extend(rows);
        }
        (
            expand_image_tokens(&ids, model.cfg.image_token, &tiles)?,
            features,
        )
    };
    let t_vision = t_vision.elapsed();
    let t1 = Instant::now();
    let mut logits = if max_tokens <= 1 {
        model.feed_prompt_only(&ids, &features)?
    } else {
        model.feed_with_images(&ids, &features)?
    };
    let t_prefill = t1.elapsed();
    let t2 = Instant::now();
    let (mut out, mut shown) = (Vec::new(), String::new());
    for _ in 0..max_tokens {
        let next = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .ok_or_else(|| anyhow!("empty logits"))?;
        if Some(next) == eos {
            break;
        }
        out.push(next);
        // Print what the new token adds to the decoded text.
        if let Ok(text) = rlx_core::tokenizer::decode_ids_auto(&weights, tok, &out, false) {
            if let Some(tail) = text.strip_prefix(shown.as_str()) {
                print!("{tail}");
                std::io::stdout().flush().ok();
            }
            shown = text;
        } else {
            print!("{next} ");
        }
        logits = model.feed(&[next])?;
    }
    println!();
    if timing {
        let n = out.len().max(1) as f64;
        eprintln!(
            "open {:.2}s | vision {:.2}s | prefill {} tokens {:.2}s | decode {} tokens {:.2}s \
             ({:.2} tok/s)",
            t_open.as_secs_f64(),
            t_vision.as_secs_f64(),
            ids.len(),
            t_prefill.as_secs_f64(),
            out.len(),
            t2.elapsed().as_secs_f64(),
            n / t2.elapsed().as_secs_f64(),
        );
    }
    Ok(())
}
