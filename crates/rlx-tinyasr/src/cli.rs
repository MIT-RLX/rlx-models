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
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use rlx_cli::{parse_standard_device, req};
use rlx_core::AssetSource;
use rlx_runtime::Device;

use crate::{Event, Pace, SAMPLE_RATE, TinyAsr, Word, join};

const USAGE: &str = "\
Usage: rlx-tinyasr --model DIR [options] FILE.wav...

  --model DIR     a pack (*.tzf.gz) and silero_vad.onnx.gz, or a float32 checkpoint
  --lang CODE     the language spoken (default: the pack's first)
  --beam N        beam width of the full-context pass (default 4; 1: greedy)
  --live MS       feed the file as a live stream in pieces of MS milliseconds
  --clock         space the re-decodes by the time they take, not by an estimate
  --rtf X         that estimate, as a part of the audio's length (default 0.5)
  --eager         twice as many re-decodes, all with the beam
  --words         print each word with its times
  --device NAME   cpu (default), metal, ...

The files are 16 kHz mono WAV, 16-bit or float.";

pub fn run(args: &[String]) -> Result<()> {
    let (mut model, mut lang, mut beam) = (None, None, None);
    let (mut live, mut words, mut device) = (None, false, Device::Cpu);
    let mut pace = Pace::default();
    let mut files: Vec<PathBuf> = vec![];
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => model = Some(req(args, &mut i)?),
            "--lang" => lang = Some(req(args, &mut i)?),
            "--beam" => beam = Some(req(args, &mut i)?.parse().context("--beam")?),
            "--live" => live = Some(req(args, &mut i)?.parse::<usize>().context("--live")?),
            "--device" => device = parse_standard_device("tinyasr", &req(args, &mut i)?)?,
            "--clock" => {
                let t0 = Instant::now();
                pace.clock = Some(Arc::new(move || t0.elapsed().as_secs_f64()));
                i += 1;
            }
            "--rtf" => pace.rtf = req(args, &mut i)?.parse().context("--rtf")?,
            "--eager" => {
                pace.low_cpu = false;
                i += 1;
            }
            "--words" => {
                words = true;
                i += 1;
            }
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
    ensure!(!files.is_empty(), "no WAV file\n\n{USAGE}");
    let t0 = Instant::now();
    let mut asr = TinyAsr::from_source(&AssetSource::from_path(model), device)?;
    if let Some(l) = &lang {
        asr.set_language(l)?;
    }
    asr.set_pace(pace);
    if let Some(b) = beam {
        asr.set_beam(b);
    }
    eprintln!(
        "loaded in {:.2} s; language {} of {}; VAD {}",
        t0.elapsed().as_secs_f32(),
        asr.language(),
        asr.languages().join(", "),
        if asr.has_vad() { "on" } else { "missing" }
    );
    for f in &files {
        let raw = std::fs::read(f).with_context(|| format!("read {}", f.display()))?;
        let pcm = wav(&raw).with_context(|| format!("read {}", f.display()))?;
        let t0 = Instant::now();
        let out = match live {
            Some(ms) => stream(&mut asr, &pcm, ms.max(1) * SAMPLE_RATE / 1000)?,
            None => asr.transcribe_words(&pcm)?,
        };
        let (took, secs) = (
            t0.elapsed().as_secs_f32(),
            pcm.len() as f32 / SAMPLE_RATE as f32,
        );
        if words {
            for w in &out {
                println!("{:8.2} {:8.2}  {}", w.start, w.end, w.text);
            }
        } else {
            println!("{}", join(&out));
        }
        eprintln!(
            "{}: {secs:.1} s of audio in {took:.2} s ({:.3} of real time)",
            f.display(),
            took / secs
        );
    }
    Ok(())
}

fn stream(asr: &mut TinyAsr, pcm: &[f32], piece: usize) -> Result<Vec<Word>> {
    for (i, x) in pcm.chunks(piece).enumerate() {
        for e in asr.push_events(x)? {
            let at = ((i + 1) * piece).min(pcm.len()) as f32 / SAMPLE_RATE as f32;
            match e {
                Event::Commit(w) => eprintln!("{at:7.2} = {}", join(&w)),
                Event::Partial { open, tail } => {
                    eprintln!("{at:7.2} ~ {} | {}", join(&open), join(&tail))
                }
                Event::Eou { p, .. } => eprintln!("{at:7.2}   finished: {p:.2}"),
            }
        }
    }
    asr.finish_words()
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
