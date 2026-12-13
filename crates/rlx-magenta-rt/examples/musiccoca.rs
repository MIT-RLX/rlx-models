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

//! MusicCoCa: style tokens of texts and audio files, and their cosine
//! similarities.
//!
//! ```text
//! cargo run -p rlx-magenta-rt --release --example musiccoca -- \
//!     --dir weights/audio/magenta-rt3/resources/musiccoca \
//!     --text "funk bass" --wav clip.wav [--mapper-seed 0] [--device metal]
//! ```

use anyhow::{Result, anyhow, bail};
use rlx_magenta_rt::{MusicCoCa, musiccoca, wav};
use rlx_runtime::Device;
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut dir = PathBuf::from("weights/audio/magenta-rt3/resources/musiccoca");
    let mut items: Vec<(bool, String)> = Vec::new();
    let mut seed = None;
    let mut device = Device::Cpu;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().ok_or_else(|| anyhow!("{a} needs a value"));
        match a.as_str() {
            "--dir" => dir = PathBuf::from(val()?),
            "--text" => items.push((true, val()?)),
            "--wav" => items.push((false, val()?)),
            "--mapper-seed" => seed = Some(val()?.parse()?),
            "--device" => device = val()?.parse().map_err(|e| anyhow!("--device: {e}"))?,
            _ => bail!("unknown argument {a}"),
        }
    }
    let mut m = MusicCoCa::open(&dir, device)?;
    let mut embs = Vec::new();
    for (is_text, s) in &items {
        let e = if *is_text {
            m.embed_text(s, seed)?
        } else {
            let (rate, st) = wav::read_stereo(&PathBuf::from(s))?;
            let mono: Vec<f32> = st.chunks(2).map(|c| 0.5 * (c[0] + c[1])).collect();
            m.embed_audio(&rlx_core::audio::resample_sinc(
                &mono,
                rate,
                musiccoca::SAMPLE_RATE,
            ))?
        };
        println!("{s}: tokens {:?}", m.tokenize(&e)?);
        embs.push(e);
    }
    println!("cosine:");
    for (i, a) in embs.iter().enumerate() {
        let row: Vec<String> = embs
            .iter()
            .map(|b| format!("{:6.3}", a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>()))
            .collect();
        println!("  [{i}] {}  {}", row.join(" "), items[i].1);
    }
    Ok(())
}
