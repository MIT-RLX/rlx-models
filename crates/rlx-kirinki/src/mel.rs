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

//! Log-mel features as the published Core ML graph computes them (NeMo 1.23): pre-emphasis
//! 0.97, 400-sample Hann window every 160 samples centred in 512, power spectrum, 80 Slaney
//! mel bands, natural logarithm, each band scaled to mean 0 and deviation 1.
//!
//! A window of audio is 15 s, zeros after its end; only frames up to `samples / 160` count.

use std::f64::consts::PI;

pub(crate) const BANDS: usize = 80;
pub(crate) const HOP: usize = 160;
/// Samples of a window: 15 s.
pub(crate) const WINDOW: usize = 240_000;
const LEN: usize = 400;
const FFT: usize = 512;
const BINS: usize = FFT / 2 + 1;

pub(crate) struct Mel {
    hann: Vec<f64>,
    /// Per band its first frequency and the weights from there.
    bands: Vec<(usize, Vec<f64>)>,
    turn: Vec<(f64, f64)>,
}

/// Slaney's scale: linear to 1 kHz, then logarithmic.
fn mel_to_hz(m: f64) -> f64 {
    if m < 15.0 {
        m * 200.0 / 3.0
    } else {
        1000.0 * ((m - 15.0) * 6.4f64.ln() / 27.0).exp()
    }
}

impl Mel {
    pub fn new() -> Mel {
        let hann = (0..LEN)
            .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / (LEN - 1) as f64).cos())
            .collect();
        let top = 15.0 + 8f64.ln() * 27.0 / 6.4f64.ln(); // 8 kHz
        let edge: Vec<f64> = (0..BANDS + 2)
            .map(|i| mel_to_hz(top * i as f64 / (BANDS + 1) as f64))
            .collect();
        let bands = edge
            .windows(3)
            .map(|e| {
                let (l, c, r) = (e[0], e[1], e[2]);
                let all = (0..BINS).map(|k| {
                    let f = k as f64 * 16000.0 / FFT as f64;
                    let up = (f - l) / (c - l);
                    let down = (r - f) / (r - c);
                    up.min(down).max(0.0) * 2.0 / (r - l)
                });
                let all: Vec<f64> = all.collect();
                let first = all.iter().position(|&w| w > 0.0).unwrap_or(0);
                let last = all.iter().rposition(|&w| w > 0.0).unwrap_or(0);
                (first, all[first..=last].to_vec())
            })
            .collect();
        let turn = (0..FFT / 2)
            .map(|k| (-2.0 * PI * k as f64 / FFT as f64).sin_cos())
            .map(|(s, c)| (c, s))
            .collect();
        Mel { hann, bands, turn }
    }

    /// Frames that count for `n` samples.
    pub fn frames(n: usize) -> usize {
        n / HOP + 1
    }

    /// The features of at most [`WINDOW`] samples, frames × bands.
    pub fn features(&self, x: &[f32]) -> Vec<f32> {
        assert!(x.len() <= WINDOW);
        let frames = Mel::frames(x.len());
        // sample i after pre-emphasis; the window is mirrored at both ends
        let at = |i: usize| f64::from(x.get(i).copied().unwrap_or(0.0));
        let sample = |i: isize| -> f64 {
            let i = i.unsigned_abs();
            let i = if i >= WINDOW { 2 * (WINDOW - 1) - i } else { i };
            // the authors compute in single precision or less
            if i == 0 {
                at(0)
            } else {
                at(i) - 0.97 * at(i - 1)
            }
        };
        let mut out = vec![0f64; frames * BANDS];
        let mut buf = vec![(0f64, 0f64); FFT];
        let mut power = [vec![0f64; BINS], vec![0f64; BINS]];
        // two real frames are the parts of one complex transform
        for (pair, rows) in out.chunks_mut(2 * BANDS).enumerate() {
            buf.fill((0.0, 0.0));
            let first = (2 * pair * HOP) as isize - (LEN / 2) as isize;
            for (j, w) in self.hann.iter().enumerate() {
                let i = first + j as isize;
                buf[(FFT - LEN) / 2 + j] = (w * sample(i), w * sample(i + HOP as isize));
            }
            self.fft(&mut buf);
            for k in 0..BINS {
                let ((a, b), (c, d)) = (buf[k], buf[(FFT - k) % FFT]);
                power[0][k] = ((a + c) * (a + c) + (b - d) * (b - d)) / 4.0;
                power[1][k] = ((b + d) * (b + d) + (c - a) * (c - a)) / 4.0;
            }
            for (row, p) in rows.chunks_mut(BANDS).zip(&power) {
                for (o, (first, w)) in row.iter_mut().zip(&self.bands) {
                    let e: f64 = w.iter().zip(&p[*first..]).map(|(w, p)| w * p).sum();
                    *o = (e + 2f64.powi(-24)).ln();
                }
            }
        }
        for b in 0..BANDS {
            let band = || out.iter().skip(b).step_by(BANDS);
            let mean = band().sum::<f64>() / frames as f64;
            let var = band().map(|v| (v - mean) * (v - mean)).sum::<f64>();
            // one frame alone has no deviation; the reference divides by zero there
            let std = (var / (frames.max(2) - 1) as f64).sqrt() + 1e-5;
            for v in out.iter_mut().skip(b).step_by(BANDS) {
                *v = (*v - mean) / std;
            }
        }
        out.iter().map(|&v| v as f32).collect()
    }

    fn fft(&self, v: &mut [(f64, f64)]) {
        let bits = FFT.trailing_zeros();
        for i in 0..FFT {
            let j = i.reverse_bits() >> (usize::BITS - bits);
            if i < j {
                v.swap(i, j);
            }
        }
        let mut half = 1;
        while half < FFT {
            for block in v.chunks_exact_mut(2 * half) {
                let (a, b) = block.split_at_mut(half);
                for (k, (a, b)) in a.iter_mut().zip(b).enumerate() {
                    let (c, s) = self.turn[k * (FFT / 2 / half)];
                    let (re, im) = (b.0 * c - b.1 * s, b.0 * s + b.1 * c);
                    *b = (a.0 - re, a.1 - im);
                    *a = (a.0 + re, a.1 + im);
                }
            }
            half *= 2;
        }
    }
}
