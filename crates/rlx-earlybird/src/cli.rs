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

//! Command line.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use rlx_cli::{parse_standard_device, req};
use rlx_core::AssetSource;

use crate::{Earlybird, SAMPLE_RATE, STEP, Word};

const HELP: &str = "\
rlx-earlybird: predictive streaming English speech recognition

USAGE:
  rlx-earlybird --weights <DIR> --wav <FILE> [options]

OPTIONS:
  --weights <DIR>     folder with config.json, tokenizer.json, earlybird.safetensors
  --wav <FILE>        16 kHz WAV (PCM16 or float; channels are averaged)
  --stream            feed the file 80 ms at a time and print each change
  --live              the same at the speed of the recording
  --confidence        print each word with its probability
  --fix-after <S>     settle words unchanged for S seconds, \"never\" before the end (default 6)
  --guess <N>         next words to guess when streaming (default 2)
  --device <NAME>     cpu (default) | metal | mlx | cuda | rocm | gpu | vulkan
  -h, --help          show this help
";

pub fn run(args: &[String]) -> Result<()> {
    let (mut weights, mut wav): (Option<PathBuf>, Option<PathBuf>) = (None, None);
    let mut device = "cpu".to_string();
    let (mut stream, mut live, mut confidence) = (false, false, false);
    let (mut fix_after, mut guess) = (Some(crate::FIX_AFTER), crate::GUESS_WORDS);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => weights = Some(req(args, &mut i)?.into()),
            "--wav" => wav = Some(req(args, &mut i)?.into()),
            "--device" => device = req(args, &mut i)?,
            "--stream" => {
                stream = true;
                i += 1;
            }
            "--live" => {
                (stream, live) = (true, true);
                i += 1;
            }
            "--confidence" => {
                confidence = true;
                i += 1;
            }
            "--guess" => guess = req(args, &mut i)?.parse().context("--guess")?,
            "--fix-after" => {
                let v = req(args, &mut i)?;
                fix_after = match v.as_str() {
                    "never" => None,
                    s => Some(s.parse().context("--fix-after")?),
                };
            }
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            other => bail!("unknown argument: {other} (try --help)"),
        }
    }
    let weights = weights.ok_or_else(|| anyhow!("--weights is required"))?;
    let wav = wav.ok_or_else(|| anyhow!("--wav is required"))?;
    let device = parse_standard_device("earlybird", &device)?;
    let (pcm, rate) = rlx_core::asr_bench::read_wav_mono(&wav)?;
    if rate as usize != SAMPLE_RATE {
        bail!("{}: {rate} Hz, expected {SAMPLE_RATE}", wav.display());
    }

    let t = Instant::now();
    let mut model = Earlybird::from_source(&AssetSource::from_path(weights), device)?;
    model.set_fix_after(fix_after);
    model.set_guess_words(guess);
    let load = t.elapsed();
    let show = |words: &[Word]| -> String {
        let one = |w: &Word| match confidence {
            true => format!("{} ({:.2})", w.text, w.confidence),
            false => w.text.clone(),
        };
        words.iter().map(one).collect::<Vec<_>>().join(" ")
    };

    let start = Instant::now();
    let mut pushes = Vec::new();
    if stream {
        let mut last = String::new();
        for (i, chunk) in pcm.chunks(STEP).enumerate() {
            let t = Instant::now();
            model.push(chunk)?;
            pushes.push(t.elapsed());
            let mut line = show(model.words());
            if !model.guess().is_empty() {
                line = format!("{line}  [{}]", show(model.guess()));
            }
            let heard = (i * STEP + chunk.len()) as f64 / SAMPLE_RATE as f64;
            if line != last {
                println!("{heard:6.2}s  {line}");
                last = line;
            }
            if live {
                let due = Duration::from_secs_f64(heard);
                std::thread::sleep(due.saturating_sub(start.elapsed()));
            }
        }
        model.finish()?;
    } else {
        model.transcribe(&pcm)?;
    }
    println!("{}", show(model.words()));
    let audio = pcm.len() as f64 / SAMPLE_RATE as f64;
    let took = start.elapsed().as_secs_f64();
    eprintln!("{audio:.2} s of audio in {took:.2} s, loaded in {load:.2?}");
    pushes.sort();
    if let (Some(max), Some(median)) = (pushes.last(), pushes.get(pushes.len() / 2)) {
        eprintln!("per 80 ms: median {median:.1?}, slowest {max:.1?}");
    }
    Ok(())
}
