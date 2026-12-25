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

use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use rlx_core::AssetSource;

use crate::{Options, Phonon};

const USAGE: &str = "\
rlx-phonon --model DIR (--text TEXT | --list-voices) [options]

  --model DIR         folder with config.json, tokenizer.model, the weights and voices
  --text TEXT         what to say
  --voice NAME        a voice from --list-voices (default: the first)
  --out FILE          write a WAV file (default: phonon.wav)
  --weights FILE      a weights file in DIR (default: the first of model.q8.gguf,
                      model.q4k.gguf and model.safetensors)
  --device NAME       cpu (default), or a GPU backend this build has
  --temperature X     variance of the noise (default 0.3)
  --seed N            seed of the noise
  --chunk-tokens N    group sentences up to this many tokens (default 50)
  --raw               do not spell out numbers and symbols
  --list-voices       print the voices";

pub fn run(args: &[String]) -> Result<()> {
    let mut opts = Options::default();
    let (mut model, mut text, mut voice, mut weights) = (None, None, None, None);
    let (mut out, mut device, mut list) = ("phonon.wav".to_string(), "cpu".to_string(), false);
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut value = || {
            args.next()
                .cloned()
                .with_context(|| format!("{arg} needs a value"))
        };
        match arg.as_str() {
            "--model" => model = Some(value()?),
            "--text" => text = Some(value()?),
            "--voice" => voice = Some(value()?),
            "--out" => out = value()?,
            "--weights" => weights = Some(value()?),
            "--device" => device = value()?,
            "--temperature" => opts.temperature = value()?.parse().context("--temperature")?,
            "--seed" => opts.seed = value()?.parse().context("--seed")?,
            "--chunk-tokens" => {
                opts.max_tokens_per_chunk = value()?.parse().context("--chunk-tokens")?
            }
            "--raw" => opts.normalize = false,
            "--list-voices" => list = true,
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            other => bail!("unknown argument {other:?}\n\n{USAGE}"),
        }
    }
    let Some(model) = model else {
        bail!("--model is missing\n\n{USAGE}");
    };
    let files = AssetSource::from_path(&model);
    if list {
        for v in crate::voice::list(&files)? {
            println!("{}", v.name);
        }
        return Ok(());
    }
    let Some(text) = text else {
        bail!("--text is missing\n\n{USAGE}");
    };
    let device = rlx_cli::parse_standard_device("phonon", &device)?;
    let start = Instant::now();
    let mut tts = match weights {
        Some(w) => Phonon::from_source_with(&files, &w, device)?,
        None => Phonon::from_source(&files, device)?,
    };
    eprintln!("loaded in {:.2} s", start.elapsed().as_secs_f32());

    let start = Instant::now();
    let mut first = None;
    let mut audio = Vec::new();
    tts.speak_streaming_with(&text, voice.as_deref(), &opts, &mut |block| {
        first.get_or_insert_with(|| start.elapsed());
        audio.extend_from_slice(block);
        true
    })?;
    let (took, length) = (
        start.elapsed().as_secs_f32(),
        audio.len() as f32 / tts.sample_rate() as f32,
    );
    write_wav(Path::new(&out), &audio, tts.sample_rate())?;
    eprintln!(
        "{length:.2} s of audio in {took:.2} s ({:.1}x real time), first block after {:.0} ms",
        length / took,
        first.unwrap_or_default().as_secs_f32() * 1e3
    );
    println!("{out}");
    Ok(())
}

/// Write mono 16-bit PCM.
fn write_wav(path: &Path, audio: &[f32], rate: u32) -> Result<()> {
    let bytes = 2 * audio.len() as u32;
    let mut out = Vec::with_capacity(44 + bytes as usize);
    out.extend(b"RIFF");
    out.extend((36 + bytes).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    // PCM, one channel.
    out.extend([1, 0, 1, 0]);
    out.extend(rate.to_le_bytes());
    out.extend((2 * rate).to_le_bytes());
    out.extend([2, 0, 16, 0]);
    out.extend(b"data");
    out.extend(bytes.to_le_bytes());
    for x in audio {
        out.extend(((x.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
    }
    std::fs::File::create(path)
        .and_then(|mut f| f.write_all(&out))
        .with_context(|| format!("write {}", path.display()))
}
