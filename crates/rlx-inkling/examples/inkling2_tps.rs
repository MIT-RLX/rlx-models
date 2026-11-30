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

//! Prefill and decode tokens per second of one Inkling-2 checkpoint, with
//! compilation kept out of the timed runs.
//!
//! ```text
//! cargo run -p rlx-inkling --release --features metal --example inkling2_tps -- \
//!     Inkling-2-Mini-UD-Q4_K_M.gguf [--tokenizer tokenizer.json] [--device metal] \
//!     [--prompt 128] [--steps 64] [--runs 3]
//! ```
//!
//! The prompt is `--prompt` tokens of English text (the chat template is not
//! applied); decode runs `--steps` greedy tokens from it. Each run starts from
//! `reset`, so every run sees the same tokens; the median run is reported,
//! and the fastest single decode step of all runs.

use rlx_inkling::inkling2::{Inkling2Model, Inkling2Options};
use std::path::PathBuf;
use std::time::Instant;

const TEXT: &str = "The history of astronomy spans thousands of years, from the first \
    observers who tracked the motion of the Sun, the Moon and the planets across the sky to \
    the modern telescopes that measure the light of galaxies billions of light years away. \
    Early civilizations used the regular cycles of the heavens to keep calendars, to plan \
    harvests and to navigate across seas and deserts. Over time, careful measurements showed \
    that the planets did not move in simple circles, and new models were proposed to explain \
    their paths. ";

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i as u32)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let weights = PathBuf::from(args.first().expect("usage: inkling2_tps WEIGHTS [options]"));
    let opt = |flag: &str| {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let num = |flag: &str, default: usize| opt(flag).map_or(default, |v| v.parse().expect(flag));
    let device = rlx_cli::parse_device(&opt("--device").unwrap_or_else(|| "cpu".into()))?;
    let tokenizer = opt("--tokenizer").map(PathBuf::from);
    let (prompt, steps, runs) = (num("--prompt", 128), num("--steps", 64), num("--runs", 3));

    let mut ids = Vec::new();
    while ids.len() < prompt {
        ids.extend(rlx_core::tokenizer::encode_prompt_auto(
            &weights,
            tokenizer.as_deref(),
            TEXT,
        )?);
    }
    ids.truncate(prompt);

    let t = Instant::now();
    let mut m = Inkling2Model::open(
        &weights,
        Inkling2Options {
            device,
            context: (prompt + steps + 64).max(1024),
            ..Default::default()
        },
    )?;
    let open = t.elapsed().as_secs_f64();
    // Compile the prefill and decode executables.
    let t = Instant::now();
    let logits = m.feed(&ids)?;
    m.feed(&[argmax(&logits)])?;
    let warm = t.elapsed().as_secs_f64();

    let (mut pre, mut dec, mut first) = (Vec::new(), Vec::new(), None);
    // Fastest single decode step over every run: on a shared machine the
    // median moves with other load, the minimum much less.
    let mut fastest = f64::INFINITY;
    for _ in 0..runs {
        m.reset();
        let t = Instant::now();
        let mut logits = m.feed(&ids)?;
        pre.push(prompt as f64 / t.elapsed().as_secs_f64());
        let mut out = Vec::with_capacity(steps);
        let t = Instant::now();
        for _ in 0..steps {
            let next = argmax(&logits);
            out.push(next);
            let s = Instant::now();
            logits = m.feed(&[next])?;
            fastest = fastest.min(s.elapsed().as_secs_f64());
        }
        dec.push(steps as f64 / t.elapsed().as_secs_f64());
        match &first {
            None => first = Some(out),
            Some(f) => anyhow::ensure!(f == &out, "runs disagree after reset"),
        }
    }
    let text = rlx_core::tokenizer::decode_ids_auto(
        &weights,
        tokenizer.as_deref(),
        &first.unwrap(),
        false,
    )
    .unwrap_or_default();
    println!(
        "{} | {device:?} | open {open:.1}s | compile+first {warm:.1}s | prefill {prompt} tok \
         {:.1} tok/s | decode {steps} tok {:.2} tok/s | fastest step {:.1} ms",
        weights.file_name().unwrap_or_default().to_string_lossy(),
        median(pre),
        median(dec),
        fastest * 1e3,
    );
    println!("continuation: {}", text.replace('\n', " "));
    Ok(())
}
