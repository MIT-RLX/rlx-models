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

//! The waveform from the network's frames: harmonics of the pitch and noise, each shaped by
//! filters that change every 150 samples, plus noise for the bursts, shaped every 75. No network
//! runs here.

use std::f64::consts::TAU;

use crate::fft::{Complex, Fft, split};
use crate::network::{Frames, Sizes};

const RATE: f64 = 24_000.0;
/// Samples of a pitch value.
const FRAME: usize = 300;
const HARMONICS: usize = 64;
/// Harmonics from here on are left out, in hertz.
const TOP: f32 = 11_000.0;
/// Lowest pitch that counts as voiced.
const VOICED: f32 = 10.0;

/// A windowed transform of pieces that overlap, and the way back.
struct Pieces {
    fft: Fft,
    size: usize,
    hop: usize,
    window: Vec<f32>,
    /// The point below each bin and the weight of the one above it.
    points: Vec<(usize, f32)>,
}

impl Pieces {
    fn new(size: usize, hop: usize, points: usize) -> Self {
        let hann = |i: usize| (0.5 - 0.5 * (TAU * i as f64 / size as f64).cos()) as f32;
        // evenly spaced on a mel-like scale
        let mel = |hertz: f32| (hertz / 700.0).ln_1p();
        let half = (RATE / 2.0) as f32;
        let bins = size / 2;
        let point = |k: usize| {
            let hertz = half * k as f32 / bins as f32;
            let at = mel(hertz) / mel(half) * (points - 1) as f32;
            let below = (at as usize).min(points - 2);
            (below, at - below as f32)
        };
        Self {
            fft: Fft::new(size),
            size,
            hop,
            window: (0..size).map(hann).collect(),
            points: (0..=bins).map(point).collect(),
        }
    }

    /// A row of values at the points, spread over the bins.
    fn spread(&self, row: &[f32], out: &mut [f32]) {
        for (out, &(below, weight)) in out.iter_mut().zip(&self.points) {
            *out = row[below] * (1.0 - weight) + row[below + 1] * weight;
        }
    }

    /// The transform of piece `index` of two signals, mirrored past their ends.
    fn forward(&mut self, signals: [&[f32]; 2], index: usize, out: &mut Vec<Complex>) {
        let last = signals[0].len() as isize - 1;
        let start = (index * self.hop) as isize - (self.size / 2) as isize;
        for (i, (out, w)) in out.iter_mut().zip(&self.window).enumerate() {
            let at = (start + i as isize).abs();
            let at = (last - (last - at).abs()) as usize;
            *out = Complex {
                re: w * signals[0][at],
                im: w * signals[1][at],
            };
        }
        self.fft.run(out);
    }

    /// Add up the pieces whose spectra `shaped(index, bins)` writes. `bins` has the lower half
    /// of a spectrum.
    fn inverse(
        &mut self,
        out: &mut [f32],
        mut shaped: impl FnMut(&mut Self, usize, &mut [Complex]),
    ) {
        let (n, hop) = (self.size, self.hop);
        let count = out.len() / hop + 1;
        let mut sum = vec![0.0f32; n + hop * (count - 1)];
        let mut halves = [(); 2].map(|_| vec![Complex::default(); n / 2 + 1]);
        let mut z = vec![Complex::default(); n];
        // two real pieces share one transform
        for first in (0..count).step_by(2) {
            for (i, half) in halves.iter_mut().enumerate() {
                half.fill(Complex::default());
                if first + i < count {
                    shaped(self, first + i, half);
                }
                half[0].im = 0.0;
                half[n / 2].im = 0.0;
            }
            // conjugated, for a forward transform to undo it
            for (k, (a, b)) in halves[0].iter().zip(&halves[1]).enumerate() {
                z[k] = Complex {
                    re: a.re - b.im,
                    im: -(a.im + b.re),
                };
                if k > 0 && k < n / 2 {
                    z[n - k] = Complex {
                        re: a.re + b.im,
                        im: a.im - b.re,
                    };
                }
            }
            self.fft.run(&mut z);
            let at = first * hop;
            for (i, (z, w)) in z.iter().zip(&self.window).enumerate() {
                sum[at + i] += w * z.re;
                if first + 1 < count {
                    sum[at + hop + i] -= w * z.im;
                }
            }
        }
        for (t, value) in out.iter_mut().enumerate() {
            let at = t + n / 2;
            // squares of the windows that cover this sample
            let from = (at + 1).saturating_sub(n).div_ceil(hop);
            let cover = (from..=at / hop).take_while(|&j| j < count);
            let weight: f32 = cover.map(|j| self.window[at - j * hop].powi(2)).sum();
            *value += sum[at] / (weight * n as f32);
        }
    }
}

/// PyTorch's CPU generator with `manual_seed(seed)`: Mersenne Twister and its normal values.
struct Noise {
    state: [u32; 624],
    at: usize,
}

impl Noise {
    fn new(seed: u64) -> Self {
        let mut state = [0u32; 624];
        state[0] = seed as u32;
        for i in 1..624 {
            let last = state[i - 1];
            state[i] = 1_812_433_253u32
                .wrapping_mul(last ^ last >> 30)
                .wrapping_add(i as u32);
        }
        Self { state, at: 624 }
    }

    fn next(&mut self) -> u32 {
        if self.at == 624 {
            for i in 0..624 {
                let y = self.state[i] & 0x8000_0000 | self.state[(i + 1) % 624] & 0x7fff_ffff;
                let odd = if y & 1 == 1 { 0x9908_b0df } else { 0 };
                self.state[i] = self.state[(i + 397) % 624] ^ y >> 1 ^ odd;
            }
            self.at = 0;
        }
        let mut y = self.state[self.at];
        self.at += 1;
        y ^= y >> 11;
        y ^= y << 7 & 0x9d2c_5680;
        y ^= y << 15 & 0xefc6_0000;
        y ^ y >> 18
    }

    /// The first of the values `torch.randn` gives for a multiple of 16.
    fn normal(mut self, size: usize) -> Vec<f32> {
        let mut out: Vec<f32> = (0..size.next_multiple_of(16))
            .map(|_| (self.next() & 0xff_ffff) as f32 / (1 << 24) as f32)
            .collect();
        for block in out.chunks_exact_mut(16) {
            for i in 0..8 {
                let radius = (-2.0 * (1.0 - block[i]).ln()).sqrt();
                let (sin, cos) = (std::f32::consts::TAU * block[i + 8]).sin_cos();
                block[i] = radius * cos;
                block[i + 8] = radius * sin;
            }
        }
        out.truncate(size);
        out
    }
}

/// The noise of an utterance: `size` normal values, the same for the same seed.
pub fn noise(seed: u64, size: usize) -> Vec<f32> {
    Noise::new(seed).normal(size)
}

pub struct Synth {
    main: Pieces,
    burst: Pieces,
    points: usize,
    burst_points: usize,
}

impl Synth {
    pub fn new(sizes: &Sizes) -> Self {
        Self {
            main: Pieces::new(600, 150, sizes.points),
            burst: Pieces::new(150, 75, sizes.burst_points),
            points: sizes.points,
            burst_points: sizes.burst_points,
        }
    }

    /// Samples in the sound of `frames`.
    pub fn samples(frames: &Frames) -> usize {
        frames.pitch.len() * FRAME
    }

    /// The harmonics of the pitch, and `noise` times the cosine and sine of the first two.
    fn sources(pitch: &[f32], noise: &[f32]) -> [Vec<f32>; 5] {
        let mut out = [(); 5].map(|_| Vec::with_capacity(noise.len()));
        // turns of the phase up to the middle of a frame, and on to the next
        let mut phase = 0.0f64;
        let turns = |f: f32| f as f64 * FRAME as f64 / RATE;
        let mut middles = Vec::with_capacity(pitch.len());
        for &f in pitch {
            phase = (phase + turns(f)).rem_euclid(1.0);
            middles.push(phase);
        }
        for (t, &noise) in noise.iter().enumerate() {
            let hertz = pitch[t / FRAME];
            if hertz <= VOICED {
                out.iter_mut().for_each(|o| o.push(0.0));
                continue;
            }
            // rounded like the reference, whose highest harmonics can tell
            let at = ((t as f32 + 0.5) / FRAME as f32 - 0.5).max(0.0);
            let i = at as usize;
            let next = pitch.get(i + 1).map_or(0.0, |&f| turns(f) as f32);
            let phase = TAU * (middles[i] as f32 + (at - i as f32) * next) as f64;
            let count = (1..=HARMONICS).rev().find(|&k| k as f32 * hertz < TOP);
            let count = count.unwrap_or(0) as f64;
            // the sum of sin(k phase) over the harmonics
            let half = (phase / 2.0).sin();
            let wave = if half.abs() < 1e-9 {
                0.0
            } else {
                (count * phase / 2.0).sin() * ((count + 1.0) * phase / 2.0).sin() / half
            };
            out[0].push((0.1 * wave) as f32);
            let (sin, cos) = phase.sin_cos();
            let (sin, cos) = (sin as f32, cos as f32);
            out[1].push(noise * cos);
            out[2].push(noise * sin);
            out[3].push(noise * (cos * cos - sin * sin));
            out[4].push(noise * (2.0 * sin * cos));
        }
        out
    }

    /// The sound of `frames` with `noise` of as many samples.
    pub fn run(&mut self, frames: &Frames, noise: &[f32]) -> Vec<f32> {
        let samples = Self::samples(frames);
        assert_eq!(noise.len(), samples, "samples of noise");
        let mut out = vec![0.0; samples];
        let [wave, c1, s1, c2, s2] = Self::sources(&frames.pitch, noise);
        let pairs = [[&wave[..], noise], [&c1, &s1], [&c2, &s2]];
        let points = self.points;
        let outputs = 8 * points + 1;
        let rows = frames.filters.len() / outputs;
        let mut spectra = [(); 3].map(|_| vec![Complex::default(); self.main.size]);
        let mut gains = [(); 8].map(|_| vec![0.0f32; self.main.size / 2 + 1]);
        self.main.inverse(&mut out, |main, index, bins| {
            for (pair, spectrum) in pairs.iter().zip(&mut spectra) {
                main.forward(*pair, index, spectrum);
            }
            // past the end, the last filter goes on
            let row = index.min(rows - 1);
            let row = &frames.filters[row * outputs..(row + 1) * outputs];
            for (values, gain) in row.chunks(points).zip(&mut gains) {
                main.spread(values, gain);
            }
            // the shift of the pulses, a part of the pitch period
            let last = frames.pitch.len() - 1;
            let hertz = frames.pitch[(index / 2).min(last)].max(60.0) as f64;
            let shift = 0.5 * (row[outputs - 1] as f64).tanh();
            let step = TAU * shift * RATE / main.size as f64 / hertz;
            let (sin, cos) = step.sin_cos();
            let (mut re, mut im) = (1.0f64, 0.0f64);
            for (k, bin) in bins.iter_mut().enumerate() {
                let [wave, mut noise] = split(&spectra[0], k);
                for (pair, spectrum) in spectra[1..].iter().enumerate() {
                    for (i, part) in split(spectrum, k).into_iter().enumerate() {
                        noise = noise + part.scaled(gains[4 + 2 * pair + i][k]);
                    }
                }
                let (x, y) = (gains[1][k], gains[2][k]);
                let gain = gains[0][k].min(6.0).exp() / (x * x + y * y).sqrt().max(1e-4);
                let turn = Complex {
                    re: re as f32,
                    im: im as f32,
                };
                let filter = Complex { re: x, im: y }.scaled(gain).times(turn);
                *bin = wave.times(filter) + noise.scaled(gains[3][k].min(6.0).exp());
                (re, im) = (re * cos - im * sin, re * sin + im * cos);
            }
        });

        let points = self.burst_points;
        let rows = frames.bursts.len() / points;
        let backwards: Vec<f32> = noise.iter().rev().copied().collect();
        let silence = vec![0.0; samples];
        let mut spectrum = vec![Complex::default(); self.burst.size];
        let mut gain = vec![0.0f32; self.burst.size / 2 + 1];
        self.burst.inverse(&mut out, |burst, index, bins| {
            burst.forward([&backwards, &silence], index, &mut spectrum);
            let row = index.min(rows - 1);
            burst.spread(&frames.bursts[row * points..(row + 1) * points], &mut gain);
            for ((bin, value), gain) in bins.iter_mut().zip(&spectrum).zip(&gain) {
                *bin = value.scaled(gain.min(6.0).exp());
            }
        });
        out
    }
}
