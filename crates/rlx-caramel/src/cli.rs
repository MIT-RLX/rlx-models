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

use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use rlx_core::AssetSource;

use crate::{Caramel, Guidance, Options, Precision, Tone};

const USAGE: &str = "\
rlx-caramel --model DIR (--text TEXT | --quantize q8|q4k | --list-voices) [options]

  --model DIR         folder with config.json, tokenizer.json, the model, vocoder and voices
  --text TEXT         what to say; <p:200>, <p:500> and <p:900> are pauses
  --voice NAME        a voice from --list-voices (default: the first)
  --tone NAME         normal (default), thinking, happy, excited, serious or shout
  --out FILE          write a WAV file (default: caramel.wav)
  --stream            make one quick take, a block at a time, as it is: 7 steps, no mastering
  --best-of N         make N takes, 1 to 4, and keep the cleanest (default 4)
  --steps N           flow steps (default 16, or 7 with --stream)
  --schedule NAME     cosine125_180 (default), cosine130_185, linear120_185 or flat125
  --raw               do not master the audio
  --seed N            seed of the noise (default 697)
  --max-tokens N      cut longer texts at sentences (default 100)
  --weights FILE      a weights file in DIR (default: the first of model.q8.gguf,
                      model.q4k.gguf and model.safetensors that goes with --precision)
  --precision P       q8, q4k or float; model.safetensors is quantized to it (default q8)
  --device NAME       cpu (default), or a GPU backend this build has
  --quantize q8|q4k   write model.q8.gguf or model.q4k.gguf into DIR from model.safetensors
  --list-voices       print the voices";

pub fn run(args: &[String]) -> Result<()> {
    let mut opts = Options::default();
    let (mut model, mut text, mut voice, mut weights) = (None, None, None, None);
    let (mut out, mut device) = ("caramel.wav".to_string(), "cpu".to_string());
    let (mut precision, mut quantize, mut steps, mut takes) = (None, None, None, None);
    let (mut stream, mut list) = (false, false);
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
            "--tone" => opts.tone = value()?.parse::<Tone>()?,
            "--out" => out = value()?,
            "--stream" => stream = true,
            "--best-of" => takes = Some(value()?.parse().context("--best-of")?),
            "--steps" => steps = Some(value()?.parse().context("--steps")?),
            "--schedule" => opts.guidance = value()?.parse::<Guidance>()?,
            "--raw" => opts.master = false,
            "--seed" => opts.seed = value()?.parse().context("--seed")?,
            "--max-tokens" => opts.max_tokens = value()?.parse().context("--max-tokens")?,
            "--weights" => weights = Some(value()?),
            "--precision" => precision = Some(parse_precision(&value()?)?),
            "--device" => device = value()?,
            "--quantize" => quantize = Some(parse_precision(&value()?)?),
            "--list-voices" => list = true,
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            other => bail!("unknown argument {other:?}\n\n{USAGE}"),
        }
    }
    if stream {
        let plain = Options::streaming();
        opts.steps = plain.steps;
        opts.best_of = plain.best_of;
        opts.master = false;
    }
    opts.steps = steps.unwrap_or(opts.steps);
    opts.best_of = takes.unwrap_or(opts.best_of);
    let Some(model) = model else {
        bail!("--model is missing\n\n{USAGE}");
    };
    let files = AssetSource::from_path(&model);
    if let Some(to) = quantize {
        let name = match to {
            Precision::Q8 => "model.q8.gguf",
            Precision::Q4K => "model.q4k.gguf",
            Precision::Float => bail!("--quantize takes q8 or q4k"),
        };
        let path = Path::new(&model).join(name);
        crate::quantize(&files, &path, to)?;
        println!("{}", path.display());
        return Ok(());
    }
    let device = rlx_cli::parse_standard_device("caramel", &device)?;
    let start = Instant::now();
    if text.is_none() && !list {
        bail!("--text is missing\n\n{USAGE}");
    }
    let mut tts = Caramel::from_source_with(&files, weights.as_deref(), precision, device)?;
    if list {
        for v in tts.voices() {
            println!("{v}");
        }
        return Ok(());
    }
    eprintln!("loaded in {:.2} s", start.elapsed().as_secs_f32());

    // Speaking takes long: find out now if the file cannot be written. What it holds stays
    // until there is something new.
    let path = Path::new(&out);
    let new = !path.exists();
    let _open = OpenOptions::new()
        .append(true)
        .create(true)
        .open(path)
        .with_context(|| format!("write {out}"))?;

    let text = text.unwrap_or_default();
    let start = Instant::now();
    let mut first = None;
    let made = if stream {
        let mut audio = Vec::new();
        tts.speak_streaming_with(&text, voice.as_deref(), &opts, &mut |block| {
            first.get_or_insert_with(|| start.elapsed());
            audio.extend_from_slice(block);
            true
        })
        .map(|()| audio)
    } else {
        tts.speak(&text, voice.as_deref(), &opts)
    };
    if made.is_err() && new {
        // Leave no empty file; the error to report is the other one.
        let _ = std::fs::remove_file(path);
    }
    let audio = made?;
    let took = start.elapsed().as_secs_f32();
    let length = audio.len() as f32 / tts.sample_rate() as f32;
    write_wav(path, &audio, tts.sample_rate())?;
    eprintln!(
        "{length:.2} s of audio in {took:.2} s ({:.2}x real time)",
        length / took
    );
    if let Some(first) = first {
        eprintln!("first block after {:.0} ms", first.as_secs_f32() * 1e3);
    }
    println!("{out}");
    Ok(())
}

fn parse_precision(s: &str) -> Result<Precision> {
    Ok(match s {
        "q8" => Precision::Q8,
        "q4k" => Precision::Q4K,
        "float" => Precision::Float,
        _ => bail!("no precision {s:?}, there are q8, q4k and float"),
    })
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
