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

//! `rlx-muse`: chat and completion with Muse Glimmer and Muse Spark.
//!
//! ```text
//! rlx-muse --weights Muse-Glimmer-1.5-30B-Q4_K.gguf --prompt "…" --device metal
//!     [--system TEXT] [--effort low|medium|high|xhigh] [--raw] [--prompt-ids 1,2]
//!     [--image a.png]… [--frames DIR --fps 24] [--audio clip.wav] [--mmproj GGUF]
//!     [--draft dflash.gguf] [--draft-device D] [--experts auto|resident|paged] [--cache-gb 16]
//!     [--temperature T --top-p P --top-k K --seed N] [--max-tokens N] [--ctx N] [--timing]
//! ```
//!
//! `--weights` takes a `.gguf` (any part of a split), a directory holding one,
//! or the HF checkpoint directory. Media go ahead of the text in the user turn:
//! images, then the clip, then the recording. Greedy unless `--temperature`.

use crate::chat::{Effort, Template, today};
use crate::media::{Image, Media};
use crate::runner::Encoders;
use crate::session::{Experts, MuseModel, MuseOptions, Prompt};
use anyhow::{Context, Result, anyhow, bail};
use rlx_ir::Philox4x32;
use rlx_runtime::samplers::{SamplerChain, SamplerState, Temperature, TopK, TopP, argmax_logits};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

const USAGE: &str = "usage: rlx-muse --weights PATH (--prompt TEXT | --prompt-ids IDS) \
     [--device D] [--tokenizer tokenizer.json] [--system TEXT] [--effort low|medium|high|xhigh] \
     [--raw] [--image FILE]… [--frames DIR --fps N] [--audio WAV] [--mmproj GGUF] \
     [--max-image-tokens N] [--draft GGUF] [--draft-device D] [--experts auto|resident|paged] [--cache-gb N] \
     [--temperature T] [--top-p P] [--top-k K] [--seed N] [--max-tokens N] [--ctx N] \
     [--prefill-chunk N] [--timing]";

/// The frame images of `dir` in name order.
fn frame_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("--frames {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| ["png", "jpg", "jpeg"].contains(&e.to_ascii_lowercase().as_str()))
        })
        .collect();
    v.sort();
    if v.is_empty() {
        bail!("no PNG or JPEG frames in {}", dir.display());
    }
    Ok(v)
}

/// Prints text as tokens arrive.
struct Printer<'a> {
    weights: &'a Path,
    tokenizer: Option<&'a Path>,
    ids: Vec<u32>,
    shown: String,
}

impl Printer<'_> {
    fn push(&mut self, id: u32) {
        self.ids.push(id);
        match rlx_core::tokenizer::decode_ids_auto(self.weights, self.tokenizer, &self.ids, false) {
            // An unfinished multi-byte character decodes to U+FFFD; wait for it.
            Ok(text) if !text.ends_with('\u{fffd}') => {
                if let Some(tail) = text.strip_prefix(self.shown.as_str()) {
                    print!("{tail}");
                }
                self.shown = text;
            }
            Ok(_) => {}
            Err(_) => print!("{id} "),
        }
        std::io::stdout().flush().ok();
    }
}

pub fn run(args: &[String]) -> Result<()> {
    let mut weights: Option<PathBuf> = None;
    let (mut tokenizer, mut mmproj, mut draft): (
        Option<PathBuf>,
        Option<PathBuf>,
        Option<PathBuf>,
    ) = (None, None, None);
    let mut draft_device = None;
    let mut images: Vec<PathBuf> = Vec::new();
    let (mut frames, mut audio): (Option<PathBuf>, Option<PathBuf>) = (None, None);
    let mut fps = 24.0f64;
    let mut max_image_tokens = None;
    let (mut prompt, mut ids, mut system) = (None, None, None);
    let mut effort = Effort::default();
    let (mut raw, mut timing) = (false, false);
    let mut max_tokens = 256usize;
    let (mut temperature, mut top_p, mut top_k, mut seed) = (0.0f32, 0.95f32, 64usize, 0u64);
    let mut device = rlx_runtime::Device::Cpu;
    let (mut ctx, mut chunk, mut cache_gb) = (None, None, None);
    let mut experts = Experts::Auto;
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
            "--mmproj" => mmproj = Some(val()?.into()),
            "--draft" => draft = Some(val()?.into()),
            "--draft-device" => draft_device = Some(rlx_cli::parse_device(&val()?)?),
            "--prompt" => prompt = Some(val()?),
            "--system" => system = Some(val()?),
            "--effort" => effort = Effort::parse(&val()?)?,
            "--raw" => raw = true,
            "--image" => images.push(val()?.into()),
            "--frames" => frames = Some(val()?.into()),
            "--fps" => fps = val()?.parse().context("--fps")?,
            "--audio" => audio = Some(val()?.into()),
            "--max-image-tokens" => max_image_tokens = Some(val()?.parse::<usize>()?.max(1)),
            "--prompt-ids" => {
                ids = Some(
                    val()?
                        .split(',')
                        .map(|s| s.trim().parse::<u32>())
                        .collect::<Result<Vec<_>, _>>()
                        .context("--prompt-ids")?,
                )
            }
            "--experts" => {
                experts = match val()?.as_str() {
                    "auto" => Experts::Auto,
                    "resident" => Experts::Resident,
                    "paged" => Experts::Paged,
                    other => bail!("--experts `{other}` (auto, resident or paged)"),
                }
            }
            "--cache-gb" => cache_gb = Some(val()?.parse::<f64>().context("--cache-gb")?),
            "--temperature" => temperature = val()?.parse()?,
            "--top-p" => top_p = val()?.parse()?,
            "--top-k" => top_k = val()?.parse()?,
            "--seed" => seed = val()?.parse()?,
            "--max-tokens" => max_tokens = val()?.parse()?,
            "--ctx" => ctx = Some(val()?.parse::<usize>()?),
            "--prefill-chunk" => chunk = Some(val()?.parse::<usize>()?.max(1)),
            "--device" => device = rlx_cli::parse_device(&val()?)?,
            "--timing" => timing = true,
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            other => bail!("unknown argument `{other}`\n{USAGE}"),
        }
    }
    let weights = weights.ok_or_else(|| anyhow!("--weights is required\n{USAGE}"))?;
    let weights = crate::source::resolve(&weights)?;
    let tok = tokenizer.as_deref();
    let has_media = !images.is_empty() || frames.is_some() || audio.is_some();
    if has_media && (raw || ids.is_some()) {
        bail!("media need a chat --prompt (not --raw / --prompt-ids)");
    }
    if draft.is_some() && temperature > 0.0 {
        bail!("--draft decodes greedily; drop --temperature");
    }
    if fps.is_nan() || fps <= 0.0 {
        bail!("--fps must be positive");
    }

    let t = Instant::now();
    let mut media: Vec<Media> = Vec::new();
    if has_media {
        let path = match mmproj {
            Some(p) => p,
            None => Encoders::find(&weights)?,
        };
        let mut enc = Encoders::open(path, device)?;
        enc.max_image_tokens = max_image_tokens;
        for p in &images {
            media.push(enc.image(&Image::open(p)?)?);
        }
        if let Some(dir) = &frames {
            let files = frame_files(dir)?;
            media.push(enc.video(files.len(), fps, |i| Image::open(&files[i]))?);
        }
        if let Some(p) = &audio {
            let (pcm, rate) = rlx_core::asr_bench::read_wav_mono(p)?;
            media.push(enc.audio(&pcm, rate as usize)?);
        }
    }
    let t_media = t.elapsed();

    let ids = match (ids, prompt) {
        (Some(ids), _) => ids,
        (None, Some(p)) => {
            let text = if raw {
                p
            } else {
                let tags: String = media.iter().map(Media::placeholder).collect();
                let src = crate::source::MuseSource::open(&weights)?;
                Template::detect(&src).render(system.as_deref(), &tags, &p, effort, &today())
            };
            rlx_core::tokenizer::encode_prompt_auto(&weights, tok, &text)?
        }
        (None, None) => bail!("--prompt or --prompt-ids is required\n{USAGE}"),
    };
    let prompt = Prompt {
        rows: media
            .iter()
            .flat_map(|m| m.rows().iter().copied())
            .collect(),
        ids,
    };

    let mut opts = MuseOptions::new(device);
    opts.context = ctx.unwrap_or_else(|| (prompt.ids.len() + max_tokens).max(1024));
    if let Some(c) = chunk {
        opts.prefill_chunk = Some(c);
    }
    if let Some(g) = cache_gb {
        opts.cache_bytes = (g * (1u64 << 30) as f64) as u64;
    }
    opts.experts = experts;
    let mut out = Printer {
        weights: &weights,
        tokenizer: tok,
        ids: Vec::new(),
        shown: String::new(),
    };

    if let Some(d) = draft {
        let mut spec = crate::draft::open(&weights, d, opts, draft_device.unwrap_or(device))?;
        let room = spec.target.model.options().context;
        // The last round may run a whole block past the final token.
        let need = prompt.ids.len() + max_tokens + spec.drafter.config().block_size;
        if need > room {
            bail!("--draft holds {room} tokens; this prompt and --max-tokens need {need}");
        }
        spec.target.media_rows = prompt.rows;
        let eos = spec.target.model.cfg.eos.clone();
        let t = Instant::now();
        let ids = spec.generate(&prompt.ids, max_tokens, |t| eos.contains(&t))?;
        for id in ids.iter().filter(|i| !eos.contains(i)) {
            out.push(*id);
        }
        println!();
        if timing {
            let s = t.elapsed().as_secs_f64();
            eprintln!(
                "{} tokens {s:.2}s ({:.2} tok/s) | {:.2} tokens per target run, {:.0}% of drafts kept",
                ids.len(),
                ids.len() as f64 / s,
                spec.stats.tokens_per_target_forward(),
                100.0 * spec.stats.acceptance_rate(),
            );
        }
        return Ok(());
    }

    let t = Instant::now();
    let mut model = MuseModel::open(&weights, opts)?;
    if model.host_weights() > 0 {
        eprintln!(
            "{:.1} GiB of the weights stay in host memory; a smaller --ctx keeps more on the device",
            model.host_weights() as f64 / (1u64 << 30) as f64
        );
    }
    let t_open = t.elapsed();
    let t = Instant::now();
    let mut logits = model.step(&prompt, false)?.logits;
    let t_prefill = t.elapsed();
    let chain = SamplerChain::builder()
        .push(Temperature {
            t: temperature.max(1e-4),
        })
        .push(TopK { k: top_k })
        .push(TopP {
            p: top_p,
            min_keep: 1,
        })
        .build();
    let (mut state, mut rng) = (SamplerState::new(), Philox4x32::new(seed));
    let mut times = Vec::new();
    for i in 0..max_tokens {
        let next = if temperature > 0.0 {
            chain.sample(&mut logits, &out.ids, &mut state, &mut rng)
        } else {
            argmax_logits(&logits)
        };
        if model.cfg.eos.contains(&next) {
            break;
        }
        out.push(next);
        if i + 1 == max_tokens {
            break;
        }
        let t = Instant::now();
        logits = model.feed(&[next])?;
        times.push(t.elapsed().as_secs_f64());
    }
    println!();
    if timing {
        // The first step compiles its graph.
        let rest = times.get(1..).unwrap_or(&[]);
        let mean = rest.iter().sum::<f64>() / rest.len().max(1) as f64;
        eprintln!(
            "media {:.2}s | open {:.2}s | prefill {} tokens {:.2}s | first step {:.2}s, then {:.3}s per token",
            t_media.as_secs_f64(),
            t_open.as_secs_f64(),
            prompt.ids.len(),
            t_prefill.as_secs_f64(),
            times.first().copied().unwrap_or(0.0),
            mean,
        );
        if let Some(p) = model.paged() {
            let (t, (hit, miss)) = (p.times(), p.reads());
            eprintln!(
                "experts: read {:.2}s, run {:.2}s, attention {:.2}s, rest {:.2}s | {hit} cached, {miss} from disk",
                t.reading.as_secs_f64(),
                t.experts.as_secs_f64(),
                t.attention.as_secs_f64(),
                t.rest.as_secs_f64(),
            );
        }
    }
    Ok(())
}
