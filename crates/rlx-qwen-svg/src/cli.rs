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

//! `rlx-qwen-svg decode | encode | info`.

use std::path::PathBuf;

use anyhow::{Context, Result, anyhow, bail};

use crate::codeaudio;
use crate::encode::{EncodeOptions, encode_svg};
use crate::wav;

const USAGE: &str = "\
usage:
  rlx-qwen-svg decode DOC.svg -o OUT.wav [--raw]
      synthesize the CodeAudio track (float WAV; --raw writes bare f32 LE)
  rlx-qwen-svg encode IN.wav -o OUT.svg [--hop 512] [--max-bins 24]
      [--max-gap 2] [--noise-gain 0.5] [--no-background] [--knot-db 4]
      [--no-peak-limit]
      write a CodeAudio document (16 or 24 kHz mono input)
  rlx-qwen-svg info DOC.svg
      profile, length, rows, coefficients, bands";

fn value<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| anyhow!("{flag} needs a value"))
}

pub fn run(args: &[String]) -> Result<()> {
    let Some(cmd) = args.first() else {
        println!("{USAGE}");
        return Ok(());
    };
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut raw = false;
    let mut opts = EncodeOptions::default();
    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-o" | "--out" => output = Some(value(args, &mut i, a)?.into()),
            "--raw" => raw = true,
            "--hop" => opts.hop = value(args, &mut i, a)?.parse()?,
            "--max-bins" => opts.max_bins = value(args, &mut i, a)?.parse()?,
            "--max-gap" => opts.max_gap = value(args, &mut i, a)?.parse()?,
            "--noise-gain" => opts.noise_gain = value(args, &mut i, a)?.parse()?,
            "--knot-db" => opts.knot_tolerance_db = value(args, &mut i, a)?.parse()?,
            "--no-background" => opts.background = false,
            "--no-peak-limit" => opts.peak = 0.0,
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            _ if a.starts_with('-') => bail!("unknown option {a}\n{USAGE}"),
            _ if input.is_none() => input = Some(a.into()),
            _ => bail!("unexpected argument {a}\n{USAGE}"),
        }
        i += 1;
    }
    let input = input.ok_or_else(|| anyhow!("missing input\n{USAGE}"))?;
    let read_doc =
        || std::fs::read_to_string(&input).with_context(|| format!("reading {}", input.display()));
    match cmd.as_str() {
        "decode" => {
            let out = output.ok_or_else(|| anyhow!("decode needs -o OUT"))?;
            let audio = codeaudio::synthesize_file(&read_doc()?)?;
            if raw {
                let bytes: Vec<u8> = audio.samples.iter().flat_map(|s| s.to_le_bytes()).collect();
                std::fs::write(&out, bytes)?;
            } else {
                wav::write_mono(&out, &audio.samples, audio.rate)?;
            }
            eprintln!(
                "{} samples at {} Hz ({:.3} s) -> {}",
                audio.samples.len(),
                audio.rate,
                audio.duration(),
                out.display()
            );
        }
        "encode" => {
            let out = output.ok_or_else(|| anyhow!("encode needs -o OUT"))?;
            let (samples, rate) = wav::read_mono(&input)?;
            if rate != 16000 && rate != 24000 {
                bail!(
                    "{} is {rate} Hz; CodeAudio takes 16000 or 24000 (resample first)",
                    input.display()
                );
            }
            let svg = encode_svg(&samples, rate, &opts)?;
            std::fs::write(&out, &svg)?;
            eprintln!(
                "{} samples at {rate} Hz -> {} ({} bytes)",
                samples.len(),
                out.display(),
                svg.len()
            );
        }
        "info" => {
            let p = codeaudio::read_audio_parameters(&codeaudio::track_document(&read_doc()?)?)?;
            let rows = p
                .bins
                .chunks(p.hop)
                .filter(|f| f.iter().any(|&q| q != 0))
                .count();
            let coeffs = p.bins.iter().filter(|&&q| q != 0).count();
            println!("rate        {} Hz", p.rate);
            println!(
                "samples     {} ({:.3} s)",
                p.length,
                p.length as f64 / p.rate as f64
            );
            println!("hop         {} ({} frames)", p.hop, p.frame_count);
            println!("rows        {rows} with coefficients, {coeffs} coefficients");
            println!("noiseGain   {}", p.noise_gain);
            println!("peak        {}", p.peak_limit);
            println!("band edges  {:?}", p.edges);
        }
        _ => bail!("unknown command {cmd}\n{USAGE}"),
    }
    Ok(())
}
