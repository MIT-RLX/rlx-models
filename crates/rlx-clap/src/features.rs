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

//! Waveform → log-mel spectrograms, as `transformers`' `ClapFeatureExtractor`:
//! 1024-point STFT every 10 ms with a periodic Hann window and reflected edges, power,
//! 64 mel bins, `10 log10(max(x, 1e-10))`. The mel triangles are HTK's without
//! normalisation for a fusion model, and Slaney's with it otherwise.
//!
//! Clips shorter than the window (10 s) are repeated and zero-padded. Longer ones are
//! cropped; the reference picks the crops at random, here the caller does: [`Crop`].

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rlx_spectral::{FramePrep, MelBank, MelNorm, MelScale, Pad, SparseBank, Stft, Window};
use serde_json::Value;

use crate::config::{float, uint};

/// What fills a clip shorter than the window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Padding {
    /// As many whole repetitions as fit, then zeros.
    RepeatPad,
    /// Repetitions, the last one cut.
    Repeat,
    /// Zeros.
    Pad,
}

/// Which part of a longer clip is read. The reference draws the position uniformly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Crop {
    /// Position within the range that the reference draws from, 0 (the default) being its
    /// start and 1 its end. A fusion model draws once from each third of the range.
    Fraction(f64),
    /// First sample of the window. Not for a fusion model.
    Samples(usize),
    /// First frames of the three crops of a fusion model.
    Frames([usize; 3]),
}

impl Default for Crop {
    fn default() -> Self {
        Self::Fraction(0.0)
    }
}

/// One clip's input to the audio encoder.
#[derive(Debug, Clone, PartialEq)]
pub struct Features {
    /// `[channels, frames, mel bins]`: one spectrogram, or for a fusion model four, the
    /// whole clip shrunk to the window and three crops (four copies for a short clip).
    pub mel: Vec<f32>,
    /// Whether a fusion model mixes the crops in; other models ignore it. The extractor
    /// always sets it: the reference sets it for long clips, and for one random clip of a
    /// batch without any, hence always for a clip on its own.
    pub longer: bool,
}

#[derive(Debug, Clone)]
pub struct FeatureExtractor {
    pub sampling_rate: usize,
    pub num_mel_bins: usize,
    /// Samples of the window.
    pub max_samples: usize,
    pub padding: Padding,
    pub fusion: bool,
    stft: Stft<f64>,
    bank: SparseBank<f64>,
}

impl FeatureExtractor {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let s =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_json(&s).with_context(|| format!("in {}", path.display()))
    }

    /// `preprocessor_config.json`; absent keys take `transformers`' defaults.
    pub fn from_json(s: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(s)?;
        let kind = v["feature_extractor_type"].as_str();
        ensure!(
            matches!(kind, None | Some("ClapFeatureExtractor")),
            "feature_extractor_type {kind:?} is not ClapFeatureExtractor"
        );
        ensure!(v["top_db"].is_null(), "top_db is not supported");
        ensure!(
            float(&v, "padding_value", 0.0)? == 0.0,
            "padding_value other than 0 is not supported"
        );
        let text = |key: &str, default: &'static str| match v.get(key) {
            None => default.to_string(),
            Some(x) => x.as_str().unwrap_or("").to_string(),
        };
        let padding = match text("padding", "repeatpad").as_str() {
            "repeatpad" => Padding::RepeatPad,
            "repeat" => Padding::Repeat,
            "pad" => Padding::Pad,
            _ => bail!("padding {} is not supported", v["padding"]),
        };
        let fusion = match text("truncation", "fusion").as_str() {
            "fusion" => true,
            "rand_trunc" => false,
            _ => bail!("truncation {} is not supported", v["truncation"]),
        };
        let (rate, mels) = (
            uint(&v, "sampling_rate", 48_000)?,
            uint(&v, "feature_size", 64)?,
        );
        let (n_fft, hop) = (
            uint(&v, "fft_window_size", 1024)?,
            uint(&v, "hop_length", 480)?,
        );
        let max_samples = uint(&v, "max_length_s", 10)? * rate;
        let (lo, hi) = (
            float(&v, "frequency_min", 0.0)?,
            float(&v, "frequency_max", 14_000.0)?,
        );
        ensure!(
            rate > 0 && mels > 0 && hop > 0 && n_fft >= 2 && n_fft.is_multiple_of(2),
            "sampling_rate {rate}, feature_size {mels}, hop_length {hop}, fft_window_size {n_fft}"
        );
        ensure!(max_samples > n_fft, "a window of {max_samples} samples");
        ensure!(
            !fusion || mels == 64,
            "feature_size {mels} with fusion: only 64 is supported, as in the reference"
        );
        ensure!(0.0 <= lo && lo < hi, "frequencies {lo} to {hi}");
        let bank = MelBank {
            sample_rate: rate as f64,
            n_fft,
            n_mels: mels,
            f_min: lo,
            f_max: hi,
            scale: if fusion {
                MelScale::Htk
            } else {
                MelScale::Slaney
            },
            norm: if fusion {
                MelNorm::None
            } else {
                MelNorm::Slaney
            },
            in_mel_space: false,
        };
        Ok(Self {
            sampling_rate: rate,
            num_mel_bins: mels,
            max_samples,
            padding,
            fusion,
            stft: Stft::new(
                Window::HannPeriodic.build(n_fft),
                hop,
                n_fft,
                Pad::CenterReflect,
                FramePrep::default(),
            ),
            bank: SparseBank::new(&bank),
        })
    }

    /// Frames of a spectrogram: 1001.
    pub fn frames(&self) -> usize {
        self.stft.n_frames(self.max_samples)
    }

    /// Mono samples in [-1, 1] at [`Self::sampling_rate`]. `crop` matters only for clips
    /// longer than [`Self::max_samples`].
    pub fn extract(&self, pcm: &[f32], crop: Crop) -> Result<Features> {
        ensure!(!pcm.is_empty(), "the clip is empty");
        ensure!(
            pcm.iter().all(|v| v.is_finite()),
            "the audio has non-finite samples"
        );
        let max = self.max_samples;
        let one = if pcm.len() <= max {
            self.log_mel(&self.pad(pcm))
        } else if self.fusion {
            let mel = self.log_mel(pcm);
            if mel.len() > self.frames() * self.num_mel_bins {
                return self.fuse(&mel, crop);
            }
            mel // longer by less than a frame
        } else {
            let spare = pcm.len() - max;
            let at = match crop {
                Crop::Fraction(f) => fraction(f, spare)?,
                Crop::Samples(n) => n,
                Crop::Frames(_) => bail!("Crop::Frames is for a fusion model"),
            };
            ensure!(
                at <= spare,
                "a crop at sample {at}: the last one is {spare}"
            );
            self.log_mel(&pcm[at..at + max])
        };
        Ok(Features {
            mel: if self.fusion { one.repeat(4) } else { one },
            longer: true,
        })
    }

    fn pad(&self, pcm: &[f32]) -> Vec<f32> {
        let max = self.max_samples;
        let mut x = match self.padding {
            Padding::RepeatPad => pcm.repeat(max / pcm.len()),
            Padding::Repeat => pcm.iter().copied().cycle().take(max).collect(),
            Padding::Pad => pcm.to_vec(),
        };
        x.resize(max, 0.0);
        x
    }

    /// `[frames, mel bins]`.
    fn log_mel(&self, pcm: &[f32]) -> Vec<f32> {
        let x: Vec<f64> = pcm.iter().map(|&v| v as f64).collect();
        let mut row = vec![0f64; self.num_mel_bins];
        let mut out = Vec::with_capacity(self.stft.n_frames(x.len()) * row.len());
        self.stft.power_frames(&x, |_, power| {
            self.bank.apply(power, &mut row);
            out.extend(row.iter().map(|v| (10.0 * v.max(1e-10).log10()) as f32));
        });
        out
    }

    /// The clip shrunk to the window, and a crop from each third.
    fn fuse(&self, mel: &[f32], crop: Crop) -> Result<Features> {
        let (m, frames) = (self.num_mel_bins, self.frames());
        let total = mel.len() / m;
        let starts = total - frames + 1;
        let at = match crop {
            Crop::Frames(at) => at,
            Crop::Fraction(f) => {
                let thirds = thirds(starts);
                let mut at = [0; 3];
                for (at, (first, n)) in at.iter_mut().zip(thirds) {
                    // an empty third reads the start of the clip
                    *at = if n > 0 {
                        first + fraction(f, n - 1)?
                    } else {
                        0
                    };
                }
                at
            }
            Crop::Samples(_) => bail!("a fusion model takes Crop::Frames, not Crop::Samples"),
        };
        ensure!(
            at.iter().all(|a| *a < starts),
            "crops at frames {at:?}: the last one is {}",
            starts - 1
        );
        let mut out = shrink(mel, m, frames);
        for a in at {
            out.extend_from_slice(&mel[a * m..(a + frames) * m]);
        }
        Ok(Features {
            mel: out,
            longer: true,
        })
    }
}

fn fraction(f: f64, last: usize) -> Result<usize> {
    ensure!((0.0..=1.0).contains(&f), "a crop at {f}: expected 0 to 1");
    Ok((f * last as f64).round() as usize)
}

/// First element and size of the three parts of `0..n`, the first ones larger.
fn thirds(n: usize) -> [(usize, usize); 3] {
    let size = |i: usize| n / 3 + usize::from(i < n % 3);
    [
        (0, size(0)),
        (size(0), size(1)),
        (size(0) + size(1), size(2)),
    ]
}

/// PyTorch's bilinear resize along time (`align_corners=False`, no antialiasing), with
/// its f32 source positions.
fn shrink(mel: &[f32], m: usize, frames: usize) -> Vec<f32> {
    let total = mel.len() / m;
    let scale = total as f32 / frames as f32;
    let mut out = Vec::with_capacity(4 * frames * m);
    for j in 0..frames {
        let src = (scale * (j as f32 + 0.5) - 0.5).max(0.0);
        let i = (src as usize).min(total - 1);
        let t = src - i as f32;
        let (a, b) = (&mel[i * m..][..m], &mel[(i + 1).min(total - 1) * m..][..m]);
        out.extend(a.iter().zip(b).map(|(a, b)| a * (1.0 - t) + b * t));
    }
    out
}

/// A WAV file (16-bit PCM or 32-bit float) as mono samples at `rate`: channels averaged,
/// resampled as `torchaudio.functional.resample` does by default.
pub fn load_wav(path: impl AsRef<Path>, rate: usize) -> Result<Vec<f32>> {
    let path = path.as_ref();
    let (pcm, from) = rlx_core::asr_bench::read_wav_mono(path)
        .with_context(|| format!("reading {}", path.display()))?;
    ensure!(from > 0, "{}: the sample rate is 0", path.display());
    Ok(rlx_core::audio::resample_sinc(&pcm, from as usize, rate))
}
