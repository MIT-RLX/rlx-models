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

//! Waveform → normalised log-mel spectrogram, as `transformers`' `ASTFeatureExtractor`.
//!
//! The reference calls `torchaudio.compliance.kaldi.fbank` when torchaudio is installed
//! and an equivalent numpy routine otherwise: 25 ms frames every 10 ms without padding,
//! mean removed, pre-emphasis 0.97, symmetric Hann window (not Kaldi's Povey), 512-point
//! power spectrum, Kaldi mel triangles from 20 Hz to Nyquist, natural log floored at
//! float32's epsilon. Samples stay in [-1, 1]; Kaldi's int16 scale is not applied.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use rlx_spectral::{FramePrep, MelBank, Pad, SparseBank, Stft, Window};
use serde_json::Value;

use crate::config::{boolean, float, uint};

#[derive(Debug, Clone)]
pub struct FeatureExtractor {
    pub sampling_rate: usize,
    pub num_mel_bins: usize,
    /// Frames of the output.
    pub max_length: usize,
    /// `(x - mean) / (2 std)`; `None` leaves the log-mel values alone.
    pub normalize: Option<(f64, f64)>,
    stft: Stft<f64>,
    bank: SparseBank<f64>,
}

impl FeatureExtractor {
    pub fn new(
        sampling_rate: usize,
        num_mel_bins: usize,
        max_length: usize,
        normalize: Option<(f64, f64)>,
    ) -> Result<Self> {
        ensure!(sampling_rate >= 1000, "sampling_rate {sampling_rate}");
        ensure!(num_mel_bins > 3, "at least 4 mel bins are needed");
        ensure!(max_length > 0, "max_length is 0");
        if let Some((_, std)) = normalize {
            ensure!(std > 0.0, "std {std}");
        }
        let (frame, hop) = (sampling_rate * 25 / 1000, sampling_rate / 100);
        let n_fft = frame.next_power_of_two();
        let prep = FramePrep {
            remove_dc: true,
            preemphasis: Some(0.97),
            input_scale: None,
        };
        let bank = MelBank::kaldi(sampling_rate as f64, n_fft, num_mel_bins, 20.0);
        Ok(Self {
            sampling_rate,
            num_mel_bins,
            max_length,
            normalize,
            stft: Stft::new(
                Window::HannSymmetric.build(frame),
                hop,
                n_fft,
                Pad::None,
                prep,
            ),
            bank: SparseBank::new(&bank),
        })
    }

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
            matches!(kind, None | Some("ASTFeatureExtractor")),
            "feature_extractor_type {kind:?} is not ASTFeatureExtractor"
        );
        let normalize = match boolean(&v, "do_normalize", true)? {
            true => Some((float(&v, "mean", -4.2677393)?, float(&v, "std", 4.5689974)?)),
            false => None,
        };
        Self::new(
            uint(&v, "sampling_rate", 16_000)?,
            uint(&v, "num_mel_bins", 128)?,
            uint(&v, "max_length", 1024)?,
            normalize,
        )
    }

    /// Mono samples in [-1, 1] at [`Self::sampling_rate`] → `[max_length, num_mel_bins]`.
    /// Frames past the end are 0 before the normalisation; audio past `max_length` frames
    /// is dropped.
    pub fn extract(&self, pcm: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            pcm.len() >= self.stft.frame_len,
            "{} samples: one frame takes {}",
            pcm.len(),
            self.stft.frame_len
        );
        ensure!(
            pcm.iter().all(|v| v.is_finite()),
            "the audio has non-finite samples"
        );
        let used = self.stft.frame_len + (self.max_length - 1) * self.stft.hop;
        // f64: torchaudio's f32 rounding is not worth reproducing
        let pcm: Vec<f64> = pcm.iter().take(used).map(|&v| v as f64).collect();
        let m = self.num_mel_bins;
        let mut out = vec![0f64; self.max_length * m];
        self.stft.power_frames(&pcm, |f, power| {
            let row = &mut out[f * m..(f + 1) * m];
            self.bank.apply(power, row);
            for v in row {
                *v = v.max(f32::EPSILON as f64).ln();
            }
        });
        let (mean, scale) = self.normalize.map_or((0.0, 1.0), |(m, s)| (m, 2.0 * s));
        Ok(out.iter().map(|v| ((v - mean) / scale) as f32).collect())
    }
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
