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

use std::path::PathBuf;

use anyhow::{Result, anyhow, bail};
use rlx_cli::{parse_standard_device, req};
use rlx_cohere_asr::{CohereAsr, SAMPLE_RATE, TranscribeOptions};

const HELP: &str = "\
rlx-cohere-asr — Cohere Transcribe 2 (cohere_asr_v2) speech recognition

USAGE:
  rlx-cohere-asr --weights <DIR> --wav <FILE> [options]

OPTIONS:
  --weights <DIR>     CohereLabs/cohere-transcribe-2.0-nano directory
  --wav <FILE>        PCM16 / float WAV (any rate; resampled to 16 kHz, averaged to mono)
  --language <CODE>   ar de el en es fr it ja ko nl pl pt vi zh (default: detect)
  --mode <MODE>       verbatim (keeps fillers, repetitions) | clean (default verbatim)
  --max-length <N>    prompt + generated tokens per 35 s chunk (default 512)
  --device <NAME>     cpu | metal | mlx | cuda | rocm | gpu | vulkan (default cpu)
  --encoder-device <NAME>
                      run the encoder elsewhere (default: mlx when --device metal
                      and this build has MLX — faster there; else --device)
  -h, --help          show this help
";

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut weights: Option<PathBuf> = None;
    let mut wav: Option<PathBuf> = None;
    let mut device = "cpu".to_string();
    let mut encoder_device: Option<String> = None;
    let mut opts = TranscribeOptions::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => weights = Some(req(&args, &mut i)?.into()),
            "--wav" => wav = Some(req(&args, &mut i)?.into()),
            "--device" => device = req(&args, &mut i)?,
            "--encoder-device" => encoder_device = Some(req(&args, &mut i)?),
            "--language" => opts.language = Some(req(&args, &mut i)?),
            "--mode" => opts.mode = req(&args, &mut i)?,
            "--max-length" => opts.max_length = req(&args, &mut i)?.parse()?,
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            other => bail!("unknown flag: {other} (try --help)"),
        }
    }
    let weights = weights.ok_or_else(|| anyhow!("--weights is required"))?;
    let wav = wav.ok_or_else(|| anyhow!("--wav is required"))?;
    let device = parse_standard_device("cohere-asr", &device)?;

    let (pcm, rate) = rlx_core::asr_bench::read_wav_mono(&wav)?;
    let pcm = if rate as usize == SAMPLE_RATE {
        pcm
    } else {
        rlx_core::audio::resample_linear(&pcm, rate, SAMPLE_RATE as u32)
    };

    let t0 = std::time::Instant::now();
    let mut model = CohereAsr::open(&weights, device)?;
    if let Some(d) = encoder_device {
        model.set_encoder_device(parse_standard_device("cohere-asr", &d)?)?;
    }
    eprintln!("[rlx-cohere-asr] loaded in {:.2?}", t0.elapsed());
    let t1 = std::time::Instant::now();
    let text = model.transcribe(&pcm, &opts)?;
    let secs = pcm.len() as f64 / SAMPLE_RATE as f64;
    let dt = t1.elapsed().as_secs_f64();
    println!("{text}");
    eprintln!(
        "[rlx-cohere-asr] {secs:.2}s audio in {dt:.2}s ({:.1}× real time) on {device:?} (encoder {:?})",
        secs / dt.max(1e-9),
        model.encoder_device()
    );
    Ok(())
}
