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
use std::time::Instant;

use anyhow::{Context, Result, bail};
use rlx_core::AssetSource;

use crate::{ChibiTts, Precision, Reading};

const HELP: &str = "\
rlx-chibi-tts: Japanese text-to-speech with chibi-tts and chibi-yomi

usage: rlx-chibi-tts --model PATH --text TEXT --out FILE.wav [options]
       rlx-chibi-tts --model PATH --text TEXT --reading

  --model PATH        the folder with the files of both models
  --text TEXT         what to say
  --text-file FILE    read it from a file
  --out FILE          16-bit WAV to write
  --reading           print the kana with accents and the phonemes instead of speaking
  --voice NAME        yamato (default) or mio
  --weights KIND      int4, int8 or float (default the first of these there is)
  --word WORD=KANA    read an English word or phrase so; may be repeated
  --speed X           0.25 to 4, 2 is twice as fast (default 1)
  --pitch-shift X     added to the logarithm of the pitch, 0.058 is a semitone (default 0)
  --pitch-range X     0 to 3, scales the movement of the pitch (default 1)
  --seed N            seed of the noise in the voice (default 0)
  --device NAME       where the networks run (default cpu)";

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

pub fn run(args: &[String]) -> Result<()> {
    let (mut model, mut text, mut out, mut voice) = (None, None, None, None);
    let mut device = "cpu".to_string();
    let mut reading = false;
    let mut precision = None;
    let mut words = vec![];
    let mut options = crate::Options::default();
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
        let number = |v: &String| {
            v.parse::<f32>()
                .with_context(|| format!("{arg} {v}: not a number"))
        };
        match arg.as_str() {
            "--model" => model = Some(PathBuf::from(value()?)),
            "--weights" => {
                let name = value()?;
                let known = Precision::ALL.into_iter().find(|p| p.name() == name);
                precision =
                    Some(known.with_context(|| format!("--weights {name}: int4, int8 or float"))?);
            }
            "--word" => {
                let pair = value()?.split_once('=');
                let (word, kana) = pair.context("--word needs WORD=KANA")?;
                words.push((word.to_string(), kana.to_string()));
            }
            "--text" => text = Some(value()?.clone()),
            "--text-file" => {
                let path = value()?;
                text = Some(std::fs::read_to_string(path).with_context(|| path.clone())?);
            }
            "--out" => out = Some(PathBuf::from(value()?)),
            "--voice" => voice = Some(value()?.clone()),
            "--speed" => options.speed = number(value()?)?,
            "--pitch-shift" => options.pitch_shift = number(value()?)?,
            "--pitch-range" => options.pitch_range = number(value()?)?,
            "--seed" => options.seed = value()?.parse().context("--seed needs a whole number")?,
            "--device" => device = value()?.clone(),
            "--reading" => reading = true,
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            other => bail!("unknown argument {other}\n\n{HELP}"),
        }
    }
    let model = model.context("--model is required (see --help)")?;
    let text = text.context("--text or --text-file is required (see --help)")?;
    let files = AssetSource::from_path(model);
    let start = Instant::now();
    let device = rlx_cli::parse_device(&device)?;
    let mut tts = ChibiTts::with_precision(&files, precision, device)?;
    for (word, kana) in &words {
        tts.reader().add_word(word, kana)?;
    }
    let loaded = start.elapsed().as_secs_f64();
    if reading {
        for sentence in tts.sentences(&text) {
            match tts.reader().read(&sentence)? {
                Reading::Read { kana, layer1, .. } => println!("{kana}\n  {}", layer1.tokens()?),
                Reading::Nothing => println!("nothing to read in {sentence:?}"),
                Reading::TooLong => println!("too long, spoken in pieces: {sentence:?}"),
            }
        }
        return Ok(());
    }
    let out = out.context("--out is required (see --help)")?;
    tts.options = options;
    let start = Instant::now();
    let (mut sound, mut first) = (vec![], None);
    tts.speak_streaming(&text, voice.as_deref(), &mut |block| {
        first.get_or_insert(start.elapsed().as_secs_f64());
        sound.extend_from_slice(block);
        true
    })?;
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
        tts.weights().join(" and "),
    );
    Ok(())
}
