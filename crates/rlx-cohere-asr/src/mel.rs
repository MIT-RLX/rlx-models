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

//! Log-mel features as transformers' `CohereAsrFeatureExtractor` computes
//! them, without its dither:
//!
//! 1. pre-emphasis `y[t] = x[t] − 0.97·x[t−1]`;
//! 2. `torch.stft(center=True, pad_mode="constant")`: `n_fft / 2` zeros on
//!    each side, a **symmetric** Hann window of `win_length` centered in the
//!    `n_fft` frame, `1 + len / hop` frames;
//! 3. power spectrum through a Slaney-scale, Slaney-normalized filterbank,
//!    then `ln(x + 2⁻²⁴)`;
//! 4. per mel bin, mean and unbiased std over the first `len / hop` frames
//!    (the feature extractor's `attention_mask`), `(x − mean) / (std + 1e-5)`,
//!    and every later frame zeroed.
//!
//! The extractor adds `1e-5 · N(0, 1)` dither seeded per clip; it is left out
//! here (NeMo, which the checkpoint comes from, does not dither at inference
//! either), so parity references are made with `dither=0`.

use rlx_spectral::{Complex, MelBank, RealFftPlan, Window};

use crate::config::FeatureConfig;

/// `ln` guard, `2⁻²⁴`.
const LOG_GUARD: f32 = 5.960_464_5e-8;
/// Added to the std before dividing.
const NORM_EPS: f32 = 1e-5;

/// Time-major features: `data[t · n_mels + m]`, as `input_features`.
#[derive(Debug, Clone)]
pub struct Features {
    pub n_mels: usize,
    /// STFT frames, `1 + samples / hop`.
    pub frames: usize,
    /// Frames of the audio (`samples / hop`); the rest are zero.
    pub valid: usize,
    pub data: Vec<f32>,
}

/// Precomputed window, filterbank and FFT plan.
pub struct MelFrontend {
    cfg: FeatureConfig,
    /// `[n_fft]`, the window centered and zero-padded.
    window: Vec<f32>,
    /// `[n_mels, n_fft / 2 + 1]`.
    filters: Vec<f32>,
    plan: RealFftPlan<f32>,
}

impl MelFrontend {
    pub fn new(cfg: FeatureConfig) -> Self {
        let win = Window::HannSymmetric.build::<f32>(cfg.win_length);
        let mut window = vec![0f32; cfg.n_fft];
        let left = (cfg.n_fft - cfg.win_length) / 2;
        window[left..left + cfg.win_length].copy_from_slice(&win);
        let filters = MelBank::whisper(cfg.sampling_rate as f64, cfg.n_fft, cfg.n_mels).weights();
        let plan = RealFftPlan::new(cfg.n_fft);
        Self {
            cfg,
            window,
            filters,
            plan,
        }
    }

    pub fn config(&self) -> &FeatureConfig {
        &self.cfg
    }

    /// Features of mono PCM at [`FeatureConfig::sampling_rate`].
    pub fn compute(&self, pcm: &[f32]) -> Features {
        let FeatureConfig {
            n_fft,
            hop_length: hop,
            n_mels,
            preemphasis,
            ..
        } = self.cfg;
        let bins = n_fft / 2 + 1;
        let half = n_fft / 2;

        let mut padded = vec![0f32; pcm.len() + 2 * half];
        for (t, out) in padded[half..half + pcm.len()].iter_mut().enumerate() {
            *out = if t == 0 {
                pcm[0]
            } else {
                pcm[t] - preemphasis * pcm[t - 1]
            };
        }
        let frames = 1 + pcm.len() / hop;
        let valid = pcm.len() / hop;

        let mut data = vec![0f32; frames * n_mels];
        let mut frame = vec![0f32; n_fft];
        let mut spec = vec![Complex::<f32>::default(); bins];
        let mut scratch = self.plan.make_scratch();
        let mut power = vec![0f32; bins];
        for f in 0..frames {
            let src = &padded[f * hop..f * hop + n_fft];
            for ((o, &x), &w) in frame.iter_mut().zip(src).zip(&self.window) {
                *o = x * w;
            }
            self.plan.forward_with(&frame, &mut spec, &mut scratch);
            for (p, c) in power.iter_mut().zip(&spec) {
                *p = c.norm_sqr();
            }
            let row = &mut data[f * n_mels..(f + 1) * n_mels];
            for (m, out) in row.iter_mut().enumerate() {
                let fb = &self.filters[m * bins..(m + 1) * bins];
                let acc: f32 = fb.iter().zip(&power).map(|(a, b)| a * b).sum();
                *out = (acc + LOG_GUARD).ln();
            }
        }

        normalize(&mut data, n_mels, frames, valid);
        Features {
            n_mels,
            frames,
            valid,
            data,
        }
    }
}

/// Per-bin standardization over the first `valid` frames; later frames zeroed.
fn normalize(data: &mut [f32], n_mels: usize, frames: usize, valid: usize) {
    for m in 0..n_mels {
        let col = |t: usize| t * n_mels + m;
        let n = valid as f32;
        let mean = (0..valid).map(|t| data[col(t)]).sum::<f32>() / n;
        let var = (0..valid)
            .map(|t| (data[col(t)] - mean).powi(2))
            .sum::<f32>()
            / (n - 1.0);
        let denom = var.sqrt() + NORM_EPS;
        for t in 0..frames {
            data[col(t)] = if t < valid {
                (data[col(t)] - mean) / denom
            } else {
                0.0
            };
        }
    }
}

/// Split audio longer than `max_audio_clip_s` into chunks, each ending at the
/// quietest `min_energy_window_samples` window of its last
/// `overlap_chunk_second` (the feature extractor's
/// `_split_audio_chunks_energy`). Audio up to `max_audio_clip_s −
/// overlap_chunk_second` is one chunk. Returns `[start, end)` sample ranges.
pub fn split_chunks(pcm: &[f32], cfg: &FeatureConfig) -> Vec<(usize, usize)> {
    let sr = cfg.sampling_rate as f64;
    let total = pcm.len();
    let fast_path = (cfg.max_audio_clip_s - cfg.overlap_chunk_second).max(0.0);
    let chunk = ((cfg.max_audio_clip_s * sr).round() as usize).max(1);
    if total as f64 / sr <= fast_path || total <= chunk {
        return vec![(0, total)];
    }
    let context = ((cfg.overlap_chunk_second * sr).round() as usize).max(1);
    let win = cfg.min_energy_window_samples;
    let quietest = |start: usize, end: usize| -> usize {
        let seg = &pcm[start..end];
        if seg.len() <= win {
            return (start + end) / 2;
        }
        let mut best = (f32::INFINITY, start);
        for i in (0..seg.len() - win).step_by(win) {
            let w = &seg[i..i + win];
            let energy = (w.iter().map(|x| x * x).sum::<f32>() / win as f32).sqrt();
            if energy < best.0 {
                best = (energy, start + i);
            }
        }
        best.1
    };
    let mut out = Vec::new();
    let mut idx = 0;
    while idx < total {
        if idx + chunk >= total {
            out.push((idx, total));
            break;
        }
        let search_start = idx.max(idx + chunk - context);
        let search_end = (idx + chunk).min(total);
        let split = if search_end <= search_start {
            idx + chunk
        } else {
            quietest(search_start, search_end)
        };
        let split = split.clamp(idx + 1, total);
        out.push((idx, split));
        idx = split;
    }
    out.retain(|(s, e)| e > s);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_and_mask_follow_the_extractor() {
        let fe = MelFrontend::new(FeatureConfig::default());
        let pcm: Vec<f32> = (0..16_000).map(|n| (n as f32 * 0.07).sin() * 0.3).collect();
        let f = fe.compute(&pcm);
        assert_eq!((f.frames, f.valid), (101, 100));
        assert!(f.data.iter().all(|x| x.is_finite()));
        // The frame past the audio is zeroed; the valid ones are standardized.
        assert!(f.data[100 * 128..].iter().all(|&x| x == 0.0));
        let mean: f32 = (0..100).map(|t| f.data[t * 128 + 40]).sum::<f32>() / 100.0;
        assert!(mean.abs() < 1e-4, "bin 40 mean {mean}");
    }

    #[test]
    fn chunks_cover_long_audio_and_stay_under_the_limit() {
        let cfg = FeatureConfig::default();
        assert_eq!(
            split_chunks(&vec![0.1; 16_000 * 30], &cfg),
            vec![(0, 480_000)]
        );
        let pcm: Vec<f32> = (0..16_000 * 80)
            .map(|n| if n % 200_000 < 4_000 { 0.0 } else { 0.5 })
            .collect();
        let chunks = split_chunks(&pcm, &cfg);
        assert!(chunks.len() >= 3);
        assert_eq!(chunks[0].0, 0);
        assert_eq!(chunks.last().unwrap().1, pcm.len());
        for w in chunks.windows(2) {
            assert_eq!(w[0].1, w[1].0);
        }
        assert!(chunks.iter().all(|(s, e)| e - s <= 16_000 * 35));
    }
}
