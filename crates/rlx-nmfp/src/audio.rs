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

//! Audio files as mono f32: WAV through `rlx_core`'s reader, and — with the
//! `decode` feature (default) — mp3, AAC / m4a, FLAC and Ogg Vorbis through
//! symphonia, the formats the reference's extraction accepts. Channels are
//! averaged, as essentia's `MonoLoader` does.

use std::path::Path;

use anyhow::{Result, bail};

/// File extensions [`load_mono`] reads.
pub fn supported(path: &Path) -> bool {
    let ext = extension(path);
    ext == "wav" || (cfg!(feature = "decode") && DECODED.contains(&ext.as_str()))
}

const DECODED: [&str; 6] = ["mp3", "m4a", "aac", "mp4", "flac", "ogg"];

fn extension(path: &Path) -> String {
    path.extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
}

/// `(samples, sample_rate)` of any [`supported`] file.
pub fn load_mono(path: &Path) -> Result<(Vec<f32>, usize)> {
    let ext = extension(path);
    if ext == "wav" {
        let (pcm, rate) = rlx_core::asr_bench::read_wav_mono(path)?;
        return Ok((pcm, rate as usize));
    }
    if !DECODED.contains(&ext.as_str()) {
        bail!("{}: unsupported audio format", path.display());
    }
    decode(path)
}

#[cfg(feature = "decode")]
fn decode(path: &Path) -> Result<(Vec<f32>, usize)> {
    use anyhow::Context;
    use symphonia::core::audio::SampleBuffer;
    use symphonia::core::codecs::DecoderOptions;
    use symphonia::core::errors::Error;
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::probe::Hint;

    let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    hint.with_extension(&extension(path));
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .with_context(|| format!("probe {}", path.display()))?;
    let mut format = probed.format;
    let track = format
        .default_track()
        .with_context(|| format!("{}: no audio track", path.display()))?
        .clone();
    let rate = track
        .codec_params
        .sample_rate
        .with_context(|| format!("{}: unknown sample rate", path.display()))?;
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .with_context(|| format!("{}: no decoder", path.display()))?;
    let mut out = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(Error::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e).with_context(|| format!("read {}", path.display())),
        };
        if packet.track_id() != track.id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            // A corrupt frame: skip it, as decoders conventionally do.
            Err(Error::DecodeError(_)) => continue,
            Err(e) => return Err(e).with_context(|| format!("decode {}", path.display())),
        };
        let spec = *decoded.spec();
        let ch = spec.channels.count().max(1);
        let mut buf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
        buf.copy_interleaved_ref(decoded);
        out.extend(
            buf.samples()
                .chunks_exact(ch)
                .map(|f| f.iter().sum::<f32>() / ch as f32),
        );
    }
    if out.is_empty() {
        bail!("{}: no audio decoded", path.display());
    }
    Ok((out, rate as usize))
}

#[cfg(not(feature = "decode"))]
fn decode(path: &Path) -> Result<(Vec<f32>, usize)> {
    bail!(
        "{}: compressed audio needs rlx-nmfp's `decode` feature",
        path.display()
    )
}
