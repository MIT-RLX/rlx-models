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

use anyhow::{Context, Result, bail, ensure};
use rlx_cli::{parse_standard_device, req};
use rlx_core::AssetSource;
use rlx_runtime::Device;

use crate::{Kirinki, Options, SAMPLE_RATE, Style, Weights, join};

const USAGE: &str = "\
Usage: rlx-kirinki --model DIR [options] FILE.wav...
       rlx-kirinki --model DIR [options] --text TEXT

  --model DIR      the published files, in their folders or not
  --weights KIND   coreml, onnx or float (default: the first that is there)
  --f32            keep matrices in f32 instead of int8
  --raw            the words as they were said: no clean-up, no digits
  --numbers        numbers in digits, no clean-up
  --threshold P    how sure the tagger must be to delete a word (default 0.65)
  --live MS        feed each file as a live stream in pieces of MS milliseconds
  --words          each word as it was said with its times
  --ctc            the words of the CTC head (float weights only)
  --text TEXT      clean this text instead of recognizing speech
  --device NAME    cpu (default), metal, ...

The files are 16 kHz mono WAV, 16-bit or float. With several files each line begins with the
file's name and a tab.";

#[derive(PartialEq)]
enum Out {
    Text,
    Words,
    Ctc,
}

pub fn run(args: &[String]) -> Result<()> {
    let (mut model, mut live, mut text, mut threshold) = (None, None, None, None);
    let (mut style, mut device, mut out) = (None, Device::Cpu, Out::Text);
    let mut options = Options::default();
    let mut files: Vec<PathBuf> = vec![];
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--f32" => {
                options.int8 = false;
                i += 1;
            }
            "--raw" => {
                style = Some(Style::Raw);
                i += 1;
            }
            "--numbers" => {
                style = Some(Style::Numbers);
                i += 1;
            }
            "--words" => {
                out = Out::Words;
                i += 1;
            }
            "--ctc" => {
                out = Out::Ctc;
                i += 1;
            }
            "--model" => model = Some(req(args, &mut i)?),
            "--weights" => {
                options.weights = Some(match &req(args, &mut i)?[..] {
                    "coreml" => Weights::CoreMl,
                    "onnx" => Weights::Onnx,
                    "float" => Weights::Float,
                    w => bail!("--weights {w}: not coreml, onnx or float"),
                });
            }
            "--threshold" => threshold = Some(req(args, &mut i)?.parse().context("--threshold")?),
            "--live" => live = Some(req(args, &mut i)?.parse::<usize>().context("--live")?),
            "--text" => text = Some(req(args, &mut i)?),
            "--device" => device = parse_standard_device("kirinki", &req(args, &mut i)?)?,
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            a if a.starts_with('-') => bail!("unknown option {a}\n\n{USAGE}"),
            a => {
                files.push(a.into());
                i += 1;
            }
        }
    }
    let Some(model) = model else {
        bail!("--model is missing\n\n{USAGE}");
    };
    ensure!(
        text.is_some() || !files.is_empty(),
        "no WAV file\n\n{USAGE}"
    );
    ensure!(
        live.is_none() || out == Out::Text,
        "--live gives text, not --words or --ctc"
    );
    let t0 = Instant::now();
    let mut asr = Kirinki::with_options(&AssetSource::from_path(model), device, options)?;
    if let Some(s) = style {
        asr.set_style(s)?;
    }
    if let Some(p) = threshold {
        asr.set_threshold(p)?;
    }
    eprintln!(
        "loaded in {:.2} s: {:?} weights, text {:?}",
        t0.elapsed().as_secs_f32(),
        asr.weights(),
        asr.style()
    );
    if let Some(t) = text {
        println!("{}", asr.finish_text(&t)?);
    }
    let (mut audio, mut took) = (0.0, 0.0);
    for f in &files {
        let raw = std::fs::read(f).with_context(|| format!("read {}", f.display()))?;
        let pcm = wav(&raw).with_context(|| format!("read {}", f.display()))?;
        let name = if files.len() > 1 {
            format!("{}\t", f.file_stem().unwrap_or_default().to_string_lossy())
        } else {
            String::new()
        };
        let t0 = Instant::now();
        match (&out, live) {
            (Out::Text, None) => println!("{name}{}", asr.transcribe(&pcm)?),
            (Out::Text, Some(ms)) => {
                let text = stream(
                    &mut asr,
                    &pcm,
                    ms.max(1) * SAMPLE_RATE / 1000,
                    files.len() == 1,
                )?;
                println!("{name}{text}");
            }
            (Out::Words, _) => {
                for w in asr.transcribe_words(&pcm)? {
                    println!("{name}{:8.2} {:8.2}  {}", w.start, w.end, w.text);
                }
            }
            (Out::Ctc, _) => println!("{name}{}", join(&asr.transcribe_ctc(&pcm)?)),
        }
        took += t0.elapsed().as_secs_f32();
        audio += pcm.len() as f32 / SAMPLE_RATE as f32;
    }
    if audio > 0.0 {
        eprintln!(
            "{audio:.1} s of audio in {took:.2} s ({:.3} of real time)",
            took / audio
        );
    }
    Ok(())
}

fn stream(asr: &mut Kirinki, pcm: &[f32], piece: usize, show: bool) -> Result<String> {
    let (mut last, mut slowest) = (Default::default(), 0f32);
    for (i, x) in pcm.chunks(piece).enumerate() {
        let t0 = Instant::now();
        let now = asr.push(x)?;
        slowest = slowest.max(t0.elapsed().as_secs_f32());
        if show && now != last {
            let at = ((i + 1) * piece).min(pcm.len()) as f32 / SAMPLE_RATE as f32;
            eprintln!("{at:7.2} {} |{}", now.0, now.1);
            last = now;
        }
    }
    if show {
        eprintln!("slowest push {:.0} ms", slowest * 1000.0);
    }
    asr.finish()
}

/// The samples of a 16 kHz mono WAV file.
fn wav(b: &[u8]) -> Result<Vec<f32>> {
    ensure!(
        b.len() >= 12 && &b[..4] == b"RIFF" && &b[8..12] == b"WAVE",
        "not a WAV file"
    );
    let u16_at = |b: &[u8], i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
    let (mut p, mut format) = (12, None);
    while p + 8 <= b.len() {
        let len = u32::from_le_bytes([b[p + 4], b[p + 5], b[p + 6], b[p + 7]]) as usize;
        let body = &b[p + 8..(p + 8).saturating_add(len).min(b.len())];
        match &b[p..p + 4] {
            b"fmt " => {
                ensure!(body.len() >= 16, "a short format chunk");
                let rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
                let (channels, bits) = (u16_at(body, 2), u16_at(body, 14));
                ensure!(
                    (channels, rate) == (1, SAMPLE_RATE as u32),
                    "{channels} channels at {rate} Hz, expected 16 kHz mono"
                );
                let mut kind = u16_at(body, 0);
                if kind == 0xfffe && body.len() >= 26 {
                    kind = u16_at(body, 24);
                }
                format = Some((kind, bits));
            }
            b"data" => {
                return match format {
                    Some((1, 16)) => Ok(body
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0)
                        .collect()),
                    Some((3, 32)) => Ok(body
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect()),
                    f => bail!("sample format {f:?}, expected 16-bit or float"),
                };
            }
            _ => {}
        }
        p += 8 + len + len % 2;
    }
    bail!("no samples in the file")
}
