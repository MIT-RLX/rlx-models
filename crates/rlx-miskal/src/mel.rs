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

//! Log-mel features: 25 ms Hann windows every 10 ms, 512-point power spectrum, Slaney mel
//! bands, natural logarithm without normalization.

use std::f64::consts::PI;

use crate::config::Config;

pub(crate) struct Mel {
    window: Vec<f64>,
    /// First bin and weights of each band.
    bands: Vec<(usize, Vec<f64>)>,
    /// Cosines and sines of the transform.
    turns: Vec<(f64, f64)>,
    fft: usize,
    hop: usize,
    preemph: f64,
    guard: f64,
    causal: bool,
}

/// Slaney's mel scale, linear up to 1 kHz.
fn to_mel(f: f64) -> f64 {
    let step = 6.4f64.ln() / 27.0;
    if f >= 1000.0 {
        15.0 + (f / 1000.0).ln() / step
    } else {
        f * 3.0 / 200.0
    }
}

fn to_hz(m: f64) -> f64 {
    let step = 6.4f64.ln() / 27.0;
    if m >= 15.0 {
        1000.0 * (step * (m - 15.0)).exp()
    } else {
        m * 200.0 / 3.0
    }
}

impl Mel {
    pub fn new(c: &Config) -> Mel {
        let top = to_mel(8000.0);
        let hz: Vec<f64> = (0..c.mels + 2)
            .map(|i| to_hz(top * i as f64 / (c.mels + 1) as f64))
            .collect();
        let bands = hz
            .windows(3)
            .map(|h| {
                let w = |k: usize| {
                    let f = k as f64 * 16000.0 / c.fft as f64;
                    let up = (f - h[0]) / (h[1] - h[0]);
                    up.min((h[2] - f) / (h[2] - h[1])).max(0.0) * 2.0 / (h[2] - h[0])
                };
                let on: Vec<usize> = (0..=c.fft / 2).filter(|&k| w(k) > 0.0).collect();
                let first = on.first().copied().unwrap_or(0);
                (first, on.into_iter().map(w).collect())
            })
            .collect();
        Mel {
            window: (0..c.window)
                .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / (c.window - 1) as f64).cos())
                .collect(),
            bands,
            turns: (0..c.fft / 2)
                .map(|k| (2.0 * PI * k as f64 / c.fft as f64).sin_cos())
                .map(|(s, c)| (c, -s))
                .collect(),
            fft: c.fft,
            hop: c.hop,
            preemph: c.preemph,
            guard: c.log_guard,
            causal: c.stft_causal,
        }
    }

    /// Rows for `n` samples.
    pub fn frames(&self, n: usize) -> usize {
        match self.causal {
            true => n.saturating_sub(self.hop) / self.hop + 1,
            false => n / self.hop + 1,
        }
    }

    /// All rows of `x`, one after the other; samples outside of it are zeros.
    pub fn run(&self, x: &[f32]) -> Vec<f32> {
        let first = match self.causal {
            true => self.fft - self.hop,
            false => self.fft / 2,
        };
        let lead = (self.fft - self.window.len()) / 2;
        let at = |i: isize| match i {
            0 => f64::from(x[0]),
            i if i > 0 && (i as usize) < x.len() => {
                f64::from(x[i as usize]) - self.preemph * f64::from(x[i as usize - 1])
            }
            _ => 0.0,
        };
        let mut out = Vec::with_capacity(self.frames(x.len()) * self.bands.len());
        let (mut re, mut im) = (vec![0.0; self.fft], vec![0.0; self.fft]);
        let n = self.frames(x.len());
        // two real rows make one complex transform
        for t in (0..n).step_by(2) {
            re.fill(0.0);
            im.fill(0.0);
            for (part, row) in [&mut re, &mut im].into_iter().zip(t..n) {
                let from = (row * self.hop + lead) as isize - first as isize;
                for (i, w) in self.window.iter().enumerate() {
                    part[lead + i] = w * at(from + i as isize);
                }
            }
            self.transform(&mut re, &mut im);
            for row in t..n.min(t + 2) {
                let power = |k: usize| {
                    let j = (self.fft - k) % self.fft;
                    let (a, b) = match row == t {
                        true => (re[k] + re[j], im[k] - im[j]),
                        false => (im[k] + im[j], re[j] - re[k]),
                    };
                    (a * a + b * b) / 4.0
                };
                out.extend(self.bands.iter().map(|(first, w)| {
                    let e = w.iter().enumerate().map(|(i, w)| w * power(first + i));
                    (e.sum::<f64>() + self.guard).ln() as f32
                }));
            }
        }
        out
    }

    /// The Fourier transform in place, a power of two long.
    fn transform(&self, re: &mut [f64], im: &mut [f64]) {
        let n = re.len();
        let shift = usize::BITS - n.ilog2();
        for i in 0..n {
            let j = i.reverse_bits() >> shift;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut half = 1;
        while half < n {
            for s in (0..n).step_by(2 * half) {
                for k in 0..half {
                    let (c, d) = self.turns[k * (n / 2 / half)];
                    let (a, b) = (s + k, s + k + half);
                    let (x, y) = (re[b] * c - im[b] * d, re[b] * d + im[b] * c);
                    (re[b], im[b]) = (re[a] - x, im[a] - y);
                    re[a] += x;
                    im[a] += y;
                }
            }
            half *= 2;
        }
    }
}
