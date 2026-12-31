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

use crate::{Decoding, Miskal, SAMPLE_RATE};

const USAGE: &str = "\
Usage: rlx-miskal --model DIR [options] FILE.wav...

  --model DIR     config.json, the weights, spm-*.model and optionally the *.tlm
  --greedy        no search: the fastest
  --thorough      search in three readings of the sound: slower, slightly better
  --beam N        beam width (default 8; 1: greedy)
  --no-lm         leave the language model out
  --live MS       feed the file as a live stream in pieces of MS milliseconds
  --device NAME   cpu (default), metal, ...

The files are 16 kHz mono WAV, 16-bit or float.";

pub fn run(args: &[String]) -> Result<()> {
    let (mut model, mut beam, mut live) = (None, None, None);
    let (mut thorough, mut greedy, mut lm, mut device) = (false, false, true, Device::Cpu);
    let mut files: Vec<PathBuf> = vec![];
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => model = Some(req(args, &mut i)?),
            "--beam" => {
                let n: usize = req(args, &mut i)?.parse().context("--beam")?;
                ensure!(n > 0, "--beam 0");
                beam = Some(n);
            }
            "--live" => live = Some(req(args, &mut i)?.parse::<usize>().context("--live")?),
            "--device" => device = parse_standard_device("miskal", &req(args, &mut i)?)?,
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            a => {
                match a {
                    "--thorough" => thorough = true,
                    "--greedy" => greedy = true,
                    "--no-lm" => lm = false,
                    a if a.starts_with('-') => bail!("unknown option {a}\n\n{USAGE}"),
                    a => files.push(a.into()),
                }
                i += 1;
            }
        }
    }
    let Some(model) = model else {
        bail!("--model is missing\n\n{USAGE}");
    };
    ensure!(!files.is_empty(), "no WAV file\n\n{USAGE}");
    let t0 = Instant::now();
    let mut asr = Miskal::from_source(&AssetSource::from_path(model), device)?;
    let mut d = asr.decoding().clone();
    if !lm && asr.has_language_model() {
        d.lm_weight = 0.0;
        d.bonus = 0.0;
    }
    if thorough {
        d = d.thorough();
    }
    let d = with_beam(d, if greedy { Some(1) } else { beam });
    asr.set_live_decoding(d.clone());
    asr.set_decoding(d);
    eprintln!("loaded in {:.2} s", t0.elapsed().as_secs_f32());
    for f in &files {
        let raw = std::fs::read(f).with_context(|| format!("read {}", f.display()))?;
        let pcm = wav(&raw).with_context(|| format!("read {}", f.display()))?;
        let t0 = Instant::now();
        let text = match live {
            Some(ms) => {
                let piece = ms.max(1) * SAMPLE_RATE / 1000;
                let mut before = Default::default();
                for (i, x) in pcm.chunks(piece).enumerate() {
                    let now = asr.push(x)?;
                    if now != before {
                        let at = ((i + 1) * piece).min(pcm.len()) as f32 / SAMPLE_RATE as f32;
                        eprintln!("{at:7.2} {} |{}", now.0, now.1);
                        before = now;
                    }
                }
                asr.finish()?
            }
            None => asr.transcribe(&pcm)?,
        };
        let took = t0.elapsed().as_secs_f32();
        let secs = pcm.len() as f32 / SAMPLE_RATE as f32;
        println!("{text}");
        eprintln!(
            "{}: {secs:.1} s of audio in {took:.2} s ({:.3} of real time)",
            f.display(),
            took / secs
        );
    }
    Ok(())
}

fn with_beam(mut d: Decoding, beam: Option<usize>) -> Decoding {
    match beam {
        Some(1) => d.greedy(),
        Some(n) => {
            d.beam = n;
            d
        }
        None => d,
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_beam_of_one_is_greedy() {
        let d = Decoding::preset(true, true);
        assert_eq!(with_beam(d.clone(), Some(1)), d.clone().greedy());
        assert_eq!(
            with_beam(d.clone(), Some(4)),
            Decoding {
                beam: 4,
                ..d.clone()
            }
        );
        assert_eq!(with_beam(d.clone(), None), d);
    }
}
