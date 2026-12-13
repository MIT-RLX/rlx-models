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

//! SpectroStream round trip: 48 kHz WAV → codes → WAV.
//!
//! ```text
//! cargo run -p rlx-magenta-rt --release --example spectrostream -- \
//!     --weights weights/audio/magenta-rt3/resources/spectrostream \
//!     --wav in48k.wav --out out.wav [--levels 12] [--device metal]
//! ```
//!
//! The input must be 48 kHz (16-bit or float, mono or stereo); it is cut to
//! whole 40 ms frames. The output is one frame shorter (decoder lookahead).

use anyhow::{Result, anyhow, bail};
use rlx_magenta_rt::spectrostream::{FRAME_SAMPLES, SAMPLE_RATE};
use rlx_magenta_rt::{SpectroStream, wav};
use rlx_runtime::Device;
use std::path::PathBuf;

fn main() -> Result<()> {
    let (mut weights, mut input, mut out) = (None, None, None);
    let mut levels = 12usize;
    let mut device = Device::Cpu;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().ok_or_else(|| anyhow!("{a} needs a value"));
        match a.as_str() {
            "--weights" => weights = Some(PathBuf::from(val()?)),
            "--wav" => input = Some(PathBuf::from(val()?)),
            "--out" => out = Some(PathBuf::from(val()?)),
            "--levels" => levels = val()?.parse()?,
            "--device" => device = val()?.parse().map_err(|e| anyhow!("--device: {e}"))?,
            _ => bail!("unknown argument {a}"),
        }
    }
    let weights = weights.ok_or_else(|| anyhow!("--weights DIR is required"))?;
    let input = input.ok_or_else(|| anyhow!("--wav FILE is required"))?;
    let out = out.ok_or_else(|| anyhow!("--out FILE is required"))?;
    let (rate, mut x) = wav::read_stereo(&input)?;
    if rate != SAMPLE_RATE {
        bail!(
            "{} is {rate} Hz; SpectroStream needs {SAMPLE_RATE} Hz",
            input.display()
        );
    }
    let frames = x.len() / 2 / FRAME_SAMPLES;
    x.truncate(frames * FRAME_SAMPLES * 2);
    let mut ss = SpectroStream::open(&weights, device)?;
    let t = std::time::Instant::now();
    let emb = ss.embed(&x)?;
    let codes = ss.quantize(&emb, levels);
    eprintln!("{frames} frames × {levels} codes in {:.1?}", t.elapsed());
    let t = std::time::Instant::now();
    let y = ss.decode(&codes, levels)?;
    eprintln!("decoded in {:.1?}", t.elapsed());
    wav::write_stereo(&out, SAMPLE_RATE, &y)
}
