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

//! From the codec head's spectra to samples, piece by piece, and the output stage.

use std::sync::Arc;

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use crate::config::CodecConfig;

/// The largest log-magnitude the head may ask for: a hundred.
const MAX_LOG_MAGNITUDE: f32 = 4.605_170_2;

/// Samples waiting for later ones, by their place in the whole signal.
#[derive(Default)]
struct Queue {
    /// The place of the first sample kept.
    start: usize,
    samples: Vec<f32>,
}

impl Queue {
    fn end(&self) -> usize {
        self.start + self.samples.len()
    }

    /// Forget the samples before `at`.
    fn forget(&mut self, at: usize) {
        let n = at.saturating_sub(self.start).min(self.samples.len());
        self.samples.drain(..n);
        self.start += n;
    }
}

/// An inverse short-time Fourier transform, as `torch.istft` with `center`.
struct Istft {
    n: usize,
    hop: usize,
    window: Vec<f32>,
    fft: Arc<dyn Fft<f32>>,
    /// The overlap of the frames so far, and of their squared windows, from the start of the
    /// next frame on.
    sum: Vec<f32>,
    weight: Vec<f32>,
    /// Where the next frame starts. The signal starts at `n / 2`.
    at: usize,
    out: Queue,
}

impl Istft {
    fn new(n: usize, hop: usize) -> Self {
        let step = std::f64::consts::TAU / n as f64;
        Self {
            n,
            hop,
            window: (0..n)
                .map(|i| (0.5 - 0.5 * (step * i as f64).cos()) as f32)
                .collect(),
            fft: FftPlanner::new().plan_fft_inverse(n),
            sum: vec![0.0; n],
            weight: vec![0.0; n],
            at: 0,
            out: Queue::default(),
        }
    }

    fn reset(&mut self) {
        self.sum.fill(0.0);
        self.weight.fill(0.0);
        self.at = 0;
        self.out = Queue::default();
    }

    /// Add a frame of `n / 2 + 1` log-magnitudes and as many phases.
    fn push(&mut self, log_magnitude: &[f32], phase: &[f32]) {
        let mut frame = vec![Complex::default(); self.n];
        let half = self.n / 2;
        for (i, (m, p)) in log_magnitude.iter().zip(phase).enumerate() {
            let (sin, cos) = p.sin_cos();
            let m = m.min(MAX_LOG_MAGNITUDE).exp();
            // A real signal's spectrum is real at both ends.
            let im = if i == 0 || i == half { 0.0 } else { m * sin };
            frame[i] = Complex::new(m * cos, im);
            if i > 0 && i < half {
                frame[self.n - i] = frame[i].conj();
            }
        }
        self.fft.process(&mut frame);
        let norm = 1.0 / self.n as f32;
        for (i, (x, w)) in frame.iter().zip(&self.window).enumerate() {
            self.sum[i] += x.re * norm * w;
            self.weight[i] += w * w;
        }
        self.emit(self.hop);
        self.at += self.hop;
        self.sum.drain(..self.hop);
        self.weight.drain(..self.hop);
        self.sum.resize(self.n, 0.0);
        self.weight.resize(self.n, 0.0);
    }

    /// Hand out the next `len` samples, but those before the signal.
    fn emit(&mut self, len: usize) {
        let skip = (self.n / 2).saturating_sub(self.at).min(len);
        let done = self.sum[skip..len].iter().zip(&self.weight[skip..len]);
        self.out.samples.extend(done.map(|(s, w)| s / w));
    }

    /// Hand out the rest of a signal of `len` samples.
    fn finish(&mut self, len: usize) {
        self.emit(self.n / 2 + len - self.at);
    }
}

/// Turns the head's outputs into samples: an inverse transform for each window length, a filter
/// that joins them, and the resampler to the output rate.
pub struct Synth {
    branches: Vec<Istft>,
    /// The joining filter, a row a branch.
    filter: Vec<f32>,
    taps: usize,
    /// The resampler's filters, one an output sample of a block, without their zero ends.
    phases: Vec<(usize, Vec<f32>)>,
    orig: usize,
    width: usize,
    joined: Queue,
    /// Output samples made.
    made: usize,
    frames: usize,
}

impl Synth {
    /// `filter` is `[branches, fir_kernel]`, `kernel` `[resample_new, 2 · width + orig]`.
    pub fn new(cfg: &CodecConfig, filter: Vec<f32>, kernel: &[f32]) -> Self {
        let span = 2 * cfg.resample_width + cfg.resample_orig;
        let trim = |row: &[f32]| {
            let used = |x: &f32| x.abs() > 1e-12;
            let from = row.iter().position(used).unwrap_or(0);
            let to = row.iter().rposition(used).map_or(from, |i| i + 1);
            (from, row[from..to].to_vec())
        };
        Self {
            branches: (cfg.n_ffts.iter())
                .map(|&n| Istft::new(n, cfg.head_hop))
                .collect(),
            filter,
            taps: cfg.fir_kernel,
            phases: kernel.chunks_exact(span).map(trim).collect(),
            orig: cfg.resample_orig,
            width: cfg.resample_width,
            joined: Queue::default(),
            made: 0,
            frames: 0,
        }
    }

    pub fn reset(&mut self) {
        self.branches.iter_mut().for_each(Istft::reset);
        self.joined = Queue::default();
        (self.made, self.frames) = (0, 0);
    }

    /// Add frames of the head's output: for each branch its log-magnitudes, then its phases.
    pub fn push(&mut self, frames: &[f32]) -> Vec<f32> {
        let width: usize = self.branches.iter().map(|b| b.n + 2).sum();
        for frame in frames.chunks_exact(width) {
            let mut rest = frame;
            for b in &mut self.branches {
                let (this, after) = rest.split_at(b.n + 2);
                b.push(&this[..b.n / 2 + 1], &this[b.n / 2 + 1..]);
                rest = after;
            }
            self.frames += 1;
        }
        self.advance(None)
    }

    /// The samples that waited for more frames.
    pub fn finish(&mut self) -> Vec<f32> {
        if self.frames == 0 {
            return Vec::new();
        }
        let len = self.frames * self.branches[0].hop;
        self.branches.iter_mut().for_each(|b| b.finish(len));
        self.advance(Some(len))
    }

    /// Filter and resample what there is, up to the end of the signal if it is known.
    fn advance(&mut self, end: Option<usize>) -> Vec<f32> {
        let half = (self.taps - 1) / 2;
        let ready = self.branches.iter().map(|b| b.out.end()).min();
        let ready = ready.unwrap_or(0);
        // Beyond both ends of the signal there is silence.
        let until = end.unwrap_or(ready.saturating_sub(half));
        for t in self.joined.end()..until {
            let mut sum = 0.0;
            for (b, filter) in self
                .branches
                .iter()
                .zip(self.filter.chunks_exact(self.taps))
            {
                let from = half.saturating_sub(t);
                let x = &b.out.samples[t + from - half - b.out.start..];
                sum += dot(&filter[from..], x);
            }
            self.joined.samples.push(sum);
        }
        for b in &mut self.branches {
            b.out.forget(self.joined.end().saturating_sub(half));
        }

        let mut out = Vec::new();
        let per_block = self.phases.len();
        let total = end.map(|n| resampled_len(n, self.orig, per_block));
        while total.is_none_or(|n| self.made < n) {
            let (block, phase) = (self.made / per_block, self.made % per_block);
            let (first, filter) = &self.phases[phase];
            // The filter starts `width` samples before the block.
            let at = block * self.orig + first;
            if total.is_none() && at + filter.len() > self.joined.end() + self.width {
                break;
            }
            let skip = self.width.saturating_sub(at);
            let x = (at + skip - self.width).saturating_sub(self.joined.start);
            let x = self.joined.samples.get(x..).unwrap_or(&[]);
            out.push(dot(&filter[skip.min(filter.len())..], x));
            self.made += 1;
        }
        let next = self.made / per_block * self.orig;
        self.joined.forget(next.saturating_sub(self.width));
        out
    }
}

/// The sum of products, as far as both go.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (a[..n].as_chunks::<8>(), b[..n].as_chunks::<8>());
    let mut sums = [0f32; 8];
    for (a, b) in a.0.iter().zip(b.0) {
        for i in 0..8 {
            sums[i] += a[i] * b[i];
        }
    }
    let rest: f32 = a.1.iter().zip(b.1).map(|(a, b)| a * b).sum();
    sums.iter().sum::<f32>() + rest
}

/// Lower the level by `headroom_db` and bend what is still above `limit_dbfs` into full scale.
pub fn output_stage(audio: &mut [f32], headroom_db: f32, limit_dbfs: f32) {
    let gain = 10f64.powf(-f64::from(headroom_db) / 20.0) as f32;
    let knee = 10f64.powf(f64::from(limit_dbfs) / 20.0) as f32;
    let width = 1.0 - knee;
    for x in audio {
        *x *= gain;
        if x.abs() > knee {
            *x = x.signum() * (knee + width * ((x.abs() - knee) / width).tanh());
        }
    }
}

/// The length of `n` samples after `orig` became `new`. The product can be too large for the
/// `usize` of wasm32.
fn resampled_len(n: usize, orig: usize, new: usize) -> usize {
    (n as u64 * new as u64).div_ceil(orig as u64) as usize
}

/// torchaudio's windowed-sinc resampler with its default settings.
pub fn resample(x: &[f32], from: usize, to: usize) -> Vec<f32> {
    if from == to {
        return x.to_vec();
    }
    let gcd = {
        let (mut a, mut b) = (from, to);
        while b > 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let (orig, new) = (from / gcd, to / gcd);
    const ZEROS: f64 = 6.0;
    let base = orig.min(new) as f64 * 0.99;
    let width = (ZEROS * orig as f64 / base).ceil() as usize;
    let scale = base / orig as f64;
    // Only the taps under the window, which for an odd pair of rates are a small part.
    let kernels: Vec<(usize, Vec<f32>)> = (0..new)
        .map(|phase| {
            let middle = width as f64 + phase as f64 / new as f64 * orig as f64;
            let reach = ZEROS / base * orig as f64;
            let first = (middle - reach).ceil().max(0.0) as usize;
            let last = ((middle + reach).floor() as usize).min(2 * width + orig - 1);
            let taps = (first..=last).map(|i| {
                let t = (i as f64 - width as f64) / orig as f64 - phase as f64 / new as f64;
                let t = t * base;
                let window = (t * std::f64::consts::PI / ZEROS / 2.0).cos().powi(2);
                let t = t * std::f64::consts::PI;
                let sinc = if t == 0.0 { 1.0 } else { t.sin() / t };
                (sinc * window * scale) as f32
            });
            (first, taps.collect())
        })
        .collect();
    let mut padded = vec![0.0; width];
    padded.extend_from_slice(x);
    padded.resize(x.len() + 2 * width + orig, 0.0);
    let len = resampled_len(x.len(), orig, new);
    (0..len)
        .map(|i| {
            let (first, taps) = &kernels[i % new];
            dot(taps, &padded[i / new * orig + first..])
        })
        .collect()
}
