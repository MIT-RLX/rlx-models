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

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use rlx_core::AssetSource;

use crate::Paradee;

const HELP: &str = "\
rlx-paradee: text-to-speech in English, Hindi, French and Spanish with Paradee

usage: rlx-paradee --model PATH --text TEXT --out FILE.wav [options]
       rlx-paradee --model PATH --phonemes PHONEMES --out FILE.wav [options]
       rlx-paradee --model PATH --text TEXT --phones [--voice NAME]

  --model PATH         the checkpoint folder, or one of its .onnx weight files
  --text TEXT          what to say; [word](/phonemes/) gives a pronunciation
  --text-file FILE     read it from a file
  --phonemes PHONEMES  say these phonemes of Kokoro's alphabet instead
  --out FILE           16-bit WAV to write
  --phones             print the phonemes of the text instead of speaking
  --voice NAME         also sets the language: af_heart (default), am_puck: American;
                       bf_isabella, bm_fable: British; hf_alpha, hm_omega: Hindi;
                       ff_siwis: French; em_alex: Spanish
  --speed X            0.25 to 4, 2 is twice as fast (default 1)
  --seed N             seed of the noise in the sound (default 0)
  --device NAME        where the networks run (default cpu)";

/// A 16-bit mono WAV file.
fn wav(samples: &[f32], rate: u32) -> Vec<u8> {
    let size = 2 * samples.len() as u32;
    let mut out = Vec::with_capacity(44 + size as usize);
    out.extend(b"RIFF");
    out.extend((36 + size).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend([1, 0, 1, 0]); // PCM, one channel
    out.extend(rate.to_le_bytes());
    out.extend((2 * rate).to_le_bytes());
    out.extend([2, 0, 16, 0]);
    out.extend(b"data");
    out.extend(size.to_le_bytes());
    for v in samples {
        out.extend(((v.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
    }
    out
}

/// The checkpoint folder of `path` and, when it is a file, its name there.
fn source(path: &Path) -> Result<(AssetSource, Option<String>)> {
    if path.is_dir() {
        return Ok((AssetSource::dir(path), None));
    }
    ensure!(path.is_file(), "{} does not exist", path.display());
    let path = path.canonicalize()?;
    // the weights are in a folder of their own, next to config.json
    let folders = path.ancestors().skip(1).take(2);
    let folder = folders
        .into_iter()
        .find(|folder| folder.join("config.json").is_file());
    let folder = folder.with_context(|| format!("no config.json for {}", path.display()))?;
    let name = path.strip_prefix(folder)?.to_string_lossy().into_owned();
    Ok((AssetSource::dir(folder), Some(name)))
}

pub fn run(args: &[String]) -> Result<()> {
    let (mut model, mut text, mut out, mut voice) = (None, None, None, None);
    let mut phonemes = None;
    let mut device = "cpu".to_string();
    let mut phones = false;
    let mut options = crate::Options::default();
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
        let number = |v: &String| {
            v.parse::<f32>()
                .with_context(|| format!("{arg} {v}: not a number"))
        };
        match arg.as_str() {
            "--model" | "--weights" => model = Some(PathBuf::from(value()?)),
            "--text" => text = Some(value()?.clone()),
            "--phonemes" => phonemes = Some(value()?.clone()),
            "--text-file" => {
                let path = value()?;
                text = Some(std::fs::read_to_string(path).with_context(|| path.clone())?);
            }
            "--out" => out = Some(PathBuf::from(value()?)),
            "--voice" => voice = Some(value()?.clone()),
            "--speed" => options.speed = number(value()?)?,
            "--seed" => options.seed = value()?.parse().context("--seed needs a whole number")?,
            "--device" => device = value()?.clone(),
            "--phones" => phones = true,
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            other => bail!("unknown argument {other}\n\n{HELP}"),
        }
    }
    let model = model.context("--model is required (see --help)")?;
    ensure!(
        text.is_some() != phonemes.is_some(),
        "either --text, --text-file or --phonemes is required (see --help)"
    );
    let voice = voice.as_deref();
    let (files, name) = source(&model)?;
    let start = Instant::now();
    let device = rlx_cli::parse_device(&device)?;
    let mut tts = Paradee::with_weights(&files, name.as_deref(), device)?;
    if text.is_some() {
        tts.prepare(voice)?;
    }
    let loaded = start.elapsed().as_secs_f64();
    if phones {
        let text = text.context("--phones needs a text")?;
        for sentence in tts.phonemize(&text, voice)? {
            println!("{sentence}");
        }
        return Ok(());
    }
    let out = out.context("--out is required (see --help)")?;
    tts.options = options;
    let start = Instant::now();
    let (mut sound, mut first) = (vec![], None);
    match (&text, &phonemes) {
        (Some(text), _) => tts.speak_streaming(text, voice, &mut |block| {
            first.get_or_insert(start.elapsed().as_secs_f64());
            sound.extend_from_slice(block);
            true
        })?,
        (None, phonemes) => {
            sound = tts.speak_phonemes(phonemes.as_deref().unwrap_or_default(), voice)?;
        }
    }
    let took = start.elapsed().as_secs_f64();
    let rate = tts.sample_rate();
    std::fs::write(&out, wav(&sound, rate))
        .with_context(|| format!("writing {}", out.display()))?;
    let seconds = sound.len() as f64 / rate as f64;
    println!(
        "{}: {seconds:.2} s of speech in {took:.2} s ({:.1}x real time), first sound after {:.2} s, \
         {} loaded in {loaded:.2} s",
        out.display(),
        seconds / took,
        first.unwrap_or(took),
        tts.weights(),
    );
    Ok(())
}
