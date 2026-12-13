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

//! Magenta RT3 accompaniment: an input track (or nothing) + a style → audio.
//!
//! ```text
//! cargo run -p rlx-magenta-rt --release --features metal --example accompany -- \
//!     --weights weights/audio/magenta-rt3 --text "funk bass" --role bass \
//!     [--input song48k.wav | --frames 250] --out bass.wav [--style-wav ref.wav]
//!     [--no-mapper] [--style-levels 6] [--cfg-style 3 --cfg-audio 1 --cfg-role 2]
//!     [--temperature 1.3 --top-k 40 --seed 0] [--device metal]
//! ```
//!
//! Output frame `t` answers input frame `t` (40 ms each, 48 kHz stereo).

use anyhow::{Result, anyhow, bail};
use rlx_magenta_rt::a2a::{self, Conditioning};
use rlx_magenta_rt::spectrostream::{FRAME_SAMPLES, SAMPLE_RATE};
use rlx_magenta_rt::{Depthformer, MusicCoCa, Sampling, SpectroStream, musiccoca, wav};
use rlx_runtime::Device;
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut weights = PathBuf::from("weights/audio/magenta-rt3");
    let (mut input, mut out, mut text, mut style_wav) = (None, None, None, None);
    let mut frames = 250usize;
    let mut mapper = true;
    let mut cond = Conditioning::default();
    let mut sampling = Sampling::default();
    let mut device = Device::Cpu;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().ok_or_else(|| anyhow!("{a} needs a value"));
        match a.as_str() {
            "--weights" => weights = PathBuf::from(val()?),
            "--input" => input = Some(PathBuf::from(val()?)),
            "--out" => out = Some(PathBuf::from(val()?)),
            "--text" => text = Some(val()?),
            "--style-wav" => style_wav = Some(PathBuf::from(val()?)),
            "--frames" => frames = val()?.parse()?,
            "--no-mapper" => mapper = false,
            "--role" => cond.role = Some(Conditioning::role_index(&val()?)?),
            "--style-levels" => cond.style_levels = val()?.parse()?,
            "--cfg-style" => cond.cfg_style = val()?.parse()?,
            "--cfg-audio" => cond.cfg_audio = val()?.parse()?,
            "--cfg-role" => cond.cfg_role = val()?.parse()?,
            "--temperature" => sampling.temperature = val()?.parse()?,
            "--top-k" => sampling.top_k = val()?.parse()?,
            "--seed" => sampling.seed = val()?.parse()?,
            "--device" => device = val()?.parse().map_err(|e| anyhow!("--device: {e}"))?,
            _ => bail!("unknown argument {a}"),
        }
    }
    let out = out.ok_or_else(|| anyhow!("--out FILE is required"))?;

    // Style → 12 MusicCoCa tokens.
    if text.is_some() || style_wav.is_some() {
        let mut mc = MusicCoCa::open(&weights.join("resources/musiccoca"), device)?;
        let e = match (&text, &style_wav) {
            (Some(t), _) => mc.embed_text(t, mapper.then_some(0))?,
            (None, Some(p)) => {
                let (rate, st) = wav::read_stereo(p)?;
                let mono: Vec<f32> = st.chunks(2).map(|c| 0.5 * (c[0] + c[1])).collect();
                let mono = rlx_core::audio::resample_sinc(&mono, rate, musiccoca::SAMPLE_RATE);
                mc.embed_audio(&mono)?
            }
            _ => unreachable!(),
        };
        let tokens = mc.tokenize(&e)?;
        eprintln!("style tokens {tokens:?}");
        cond.style = Some(tokens);
    }

    // Input track → SpectroStream codes.
    let mut ss = SpectroStream::open(&weights.join("resources/spectrostream"), device)?;
    let codes = match &input {
        Some(p) => {
            let (rate, mut x) = wav::read_stereo(p)?;
            if rate != SAMPLE_RATE {
                let l: Vec<f32> = x.iter().step_by(2).copied().collect();
                let r: Vec<f32> = x.iter().skip(1).step_by(2).copied().collect();
                let (l, r) = (
                    rlx_core::audio::resample_sinc(&l, rate, SAMPLE_RATE),
                    rlx_core::audio::resample_sinc(&r, rate, SAMPLE_RATE),
                );
                x = l.iter().zip(&r).flat_map(|(a, b)| [*a, *b]).collect();
            }
            let n = x.len() / 2 / FRAME_SAMPLES;
            x.truncate(n * FRAME_SAMPLES * 2);
            let emb = ss.embed(&x)?;
            Some(ss.quantize(&emb, a2a::INPUT_LEVELS))
        }
        None => None,
    };

    let mut df = Depthformer::open(&weights.join("checkpoints/mrt3_base.safetensors"), device)?;
    let mut stream = df.stream(sampling)?;
    let t0 = std::time::Instant::now();
    let n = codes
        .as_ref()
        .map_or(frames, |c| c.len() / a2a::INPUT_LEVELS);
    let generated = a2a::accompany(
        &mut df,
        &mut stream,
        &cond,
        codes.as_deref().map(|c| (c, a2a::INPUT_LEVELS)),
        frames,
        |f| {
            if (f + 1) % 25 == 0 || f + 1 == n {
                let s = t0.elapsed().as_secs_f32();
                eprintln!(
                    "{} / {n} frames, {:.0} ms/frame",
                    f + 1,
                    1e3 * s / (f + 1) as f32
                );
            }
        },
    )?;
    drop(stream);
    drop(df);

    // Codes → audio, with the release's output gain of 0.5.
    let y = ss.decode(&generated, rlx_magenta_rt::depthformer::LEVELS)?;
    let y: Vec<f32> = y.iter().map(|s| (0.5 * s).clamp(-1.0, 1.0)).collect();
    wav::write_stereo(&out, SAMPLE_RATE, &y)?;
    eprintln!(
        "wrote {} ({:.1} s)",
        out.display(),
        y.len() as f32 / 2.0 / SAMPLE_RATE as f32
    );
    Ok(())
}
