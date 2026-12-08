// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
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

//! Encode / decode time per clip, each clip run twice (first run includes
//! compiling its encoder bucket and the step graph).
//!
//! ```sh
//! cargo run -p rlx-cohere-asr --release --example bench -- \
//!     weights/asr/cohere-transcribe-2.0-nano [cpu|metal|…] [--encoder-device DEV] WAV…
//! ```

use std::time::Instant;

use anyhow::{Context, Result};
use rlx_cohere_asr::{CohereAsr, DEFAULT_MAX_LENGTH};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let dir = args.next().context("usage: bench DIR [DEVICE] WAV…")?;
    let mut rest: Vec<String> = args.collect();
    let device = match rest.first().map(|s| rlx_cli::parse_device(s)) {
        Some(Ok(d)) => {
            rest.remove(0);
            d
        }
        _ => rlx_runtime::Device::Cpu,
    };
    let mut model = CohereAsr::open(&dir, device)?;
    if let Some(i) = rest.iter().position(|a| a == "--encoder-device") {
        anyhow::ensure!(i + 1 < rest.len(), "--encoder-device needs a value");
        let d = rlx_cli::parse_device(&rest[i + 1])?;
        rest.drain(i..i + 2);
        model.set_encoder_device(d)?;
    }
    let prompt = model
        .prompt()
        .context("tokenizer.json needed")?
        .ids(None, "verbatim")?;
    for wav in &rest {
        let (pcm, rate) = rlx_core::asr_bench::read_wav_mono(std::path::Path::new(wav))?;
        anyhow::ensure!(rate == 16_000, "{wav}: want 16 kHz");
        let secs = pcm.len() as f64 / 16_000.0;
        for run in 0..2 {
            let t0 = Instant::now();
            let enc = model.encode(&pcm)?;
            let t1 = Instant::now();
            let ids = model.generate(&enc, &prompt, DEFAULT_MAX_LENGTH)?;
            let t2 = Instant::now();
            let new = ids.len() - prompt.len();
            println!(
                "{wav} run {run}: {secs:.1}s audio, encode {:.0} ms, decode {} tokens {:.0} ms ({:.1} ms/token), {:.1}× real time",
                (t1 - t0).as_secs_f64() * 1e3,
                new,
                (t2 - t1).as_secs_f64() * 1e3,
                (t2 - t1).as_secs_f64() * 1e3 / (new + prompt.len()) as f64,
                secs / (t2 - t0).as_secs_f64()
            );
        }
    }
    Ok(())
}
