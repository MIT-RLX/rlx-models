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

//! Transcribe a 16 kHz mono 16-bit WAV with odesa-1-pro.
//!
//! ```text
//! cargo run -p rlx-odesa --release --example transcribe -- \
//!     --weights weights/asr/odesa-1-pro --wav clip.wav \
//!     [--prompt "…"] [--device cpu|metal|…] [--max-tokens 448]
//! ```
//!
//! The prompt is the checkpoint's chat template for a transcription request:
//! `<bos><|turn>user\n{prompt}<|audio> <|audio|>… <audio|><turn|>\n<|turn>model\n`
//! followed by the empty thought channel the template adds.

use anyhow::{Result, anyhow};
use rlx_odesa::{Odesa, OdesaConfig};
use rlx_runtime::Device;
use std::path::PathBuf;

const DEFAULT_PROMPT: &str =
    "Transcribe the audio verbatim, outputting only spoken words in sequence.";

fn main() -> Result<()> {
    let mut weights = None;
    let mut wav = None;
    let mut prompt = DEFAULT_PROMPT.to_string();
    let mut device = Device::Cpu;
    let mut max_tokens = 448usize;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().ok_or_else(|| anyhow!("{a} needs a value"));
        match a.as_str() {
            "--weights" => weights = Some(PathBuf::from(val()?)),
            "--wav" => wav = Some(PathBuf::from(val()?)),
            "--prompt" => prompt = val()?,
            "--device" => device = val()?.parse().map_err(|e| anyhow!("--device: {e}"))?,
            "--max-tokens" => max_tokens = val()?.parse()?,
            _ => return Err(anyhow!("unknown argument {a}")),
        }
    }
    let weights = weights.ok_or_else(|| anyhow!("--weights DIR is required"))?;
    let wav = wav.ok_or_else(|| anyhow!("--wav FILE is required"))?;

    let tok = tokenizers::Tokenizer::from_file(weights.join("tokenizer.json"))
        .map_err(|e| anyhow!("tokenizer.json: {e}"))?;
    let encode = |text: &str| -> Result<Vec<u32>> {
        Ok(tok
            .encode(text, false)
            .map_err(|e| anyhow!("{e}"))?
            .get_ids()
            .to_vec())
    };
    let prefix = encode(&format!("<bos><|turn>user\n{prompt}<|audio>"))?;
    let suffix = encode("<audio|><turn|>\n<|turn>model\n<|channel>thought\n<channel|>")?;

    let pcm = rlx_whisper::audio::load_wav_mono_f32(&wav)?;
    let t = std::time::Instant::now();
    let mut model = Odesa::open(&weights, device)?;
    eprintln!("loaded in {:.1?}", t.elapsed());

    let t = std::time::Instant::now();
    let rows = model.audio_rows(&pcm)?;
    let n = model.config().rows_per_window() * OdesaConfig::windows(pcm.len());
    eprintln!("{n} audio rows in {:.1?}", t.elapsed());

    let ids = model.prompt(&prefix, n, &suffix);
    let t = std::time::Instant::now();
    let out = model.generate(&ids, &rows, max_tokens)?;
    eprintln!("{} tokens in {:.1?}", out.len(), t.elapsed());
    println!("{}", tok.decode(&out, true).map_err(|e| anyhow!("{e}"))?);
    Ok(())
}
