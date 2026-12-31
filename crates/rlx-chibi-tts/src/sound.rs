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
//! The waveform from the network's frames: a pulse train at the pitch and noise, each shaped
//! by its own time-varying filter in the STFT domain, and silence at the edges. No network runs
//! here.

use std::f64::consts::TAU;

use crate::config::Config;
use crate::network::Frames;

#[derive(Clone, Copy, Default)]
struct Complex {
    re: f32,
    im: f32,
}

impl Complex {
    fn times(self, o: Self) -> Self {
        Self {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
}

/// A forward transform of a power-of-two size.
struct Fft {
    twiddles: Vec<Complex>,
    order: Vec<usize>,
}

impl Fft {
    fn new(size: usize) -> Self {
        let bits = size.trailing_zeros();
        let turn = |k: usize| -TAU * k as f64 / size as f64;
        Self {
            twiddles: (0..size / 2)
                .map(|k| Complex {
                    re: turn(k).cos() as f32,
                    im: turn(k).sin() as f32,
                })
                .collect(),
            order: (0..size)
                .map(|i| i.reverse_bits() >> (usize::BITS - bits))
                .collect(),
        }
    }

    fn run(&self, data: &mut [Complex]) {
        let size = data.len();
        for (i, &j) in self.order.iter().enumerate() {
            if i < j {
                data.swap(i, j);
            }
        }
        let mut half = 1;
        while half < size {
            let stride = size / (2 * half);
            for block in data.chunks_exact_mut(2 * half) {
                let (low, high) = block.split_at_mut(half);
                let turns = self.twiddles.iter().step_by(stride);
                for ((a, b), w) in low.iter_mut().zip(high).zip(turns) {
                    let t = b.times(*w);
                    *b = Complex {
                        re: a.re - t.re,
                        im: a.im - t.im,
                    };
                    a.re += t.re;
                    a.im += t.im;
                }
            }
            half *= 2;
        }
    }
}

/// Spectra of the two real signals in the real and imaginary parts of what `z` transforms.
fn split(z: &[Complex], k: usize) -> [Complex; 2] {
    let (a, b) = (z[k], z[(z.len() - k) % z.len()]);
    [
        Complex {
            re: 0.5 * (a.re + b.re),
            im: 0.5 * (a.im - b.im),
        },
        Complex {
            re: 0.5 * (a.im + b.im),
            im: 0.5 * (b.re - a.re),
        },
    ]
}

/// A filter that changes from sub-frame to sub-frame.
struct Filter {
    fft: Fft,
    size: usize,
    hop: usize,
    window: Vec<f32>,
}

impl Filter {
    fn new(size: usize, hop: usize) -> Self {
        let hann = |i: usize| 0.5 - 0.5 * (TAU * i as f64 / size as f64).cos();
        Self {
            fft: Fft::new(size),
            size,
            hop,
            window: (0..size).map(|i| hann(i) as f32).collect(),
        }
    }

    /// Add `source`, filtered, to `out`. `cepstrum(j, row)` writes the real cepstrum whose
    /// transform is the logarithm of the response of sub-frame `j`. The source is zero outside
    /// its length, and half a window longer than what is heard. `turns` has the angles added to
    /// the phase of the response, a row of `n / 2 + 1` bins a sub-frame, or nothing.
    fn apply(
        &self,
        source: &[f32],
        mut cepstrum: impl FnMut(usize, &mut [f32]),
        turns: &[f32],
        out: &mut [f32],
    ) {
        let (n, hop) = (self.size, self.hop);
        let length = source.len() + n / 2;
        let frames = 1 + length / hop;
        let mut sum = vec![0.0f32; n + hop * (frames - 1)];
        let mut rows = [vec![0.0f32; n], vec![0.0f32; n]];
        let mut sound = vec![Complex::default(); n];
        let mut log = vec![Complex::default(); n];
        // two real sub-frames share one complex transform
        for first in (0..frames).step_by(2) {
            for (i, row) in rows.iter_mut().enumerate() {
                row.fill(0.0);
                if first + i < frames {
                    cepstrum(first + i, row);
                }
            }
            let sample = |frame: usize, i: usize| {
                let at = (frame * hop + i).checked_sub(n / 2);
                at.and_then(|at| source.get(at)).copied().unwrap_or(0.0)
            };
            for i in 0..n {
                log[i] = Complex {
                    re: rows[0][i],
                    im: rows[1][i],
                };
                sound[i] = Complex {
                    re: self.window[i] * sample(first, i),
                    im: self.window[i] * sample(first + 1, i),
                };
            }
            self.fft.run(&mut log);
            self.fft.run(&mut sound);
            for k in 0..=n / 2 {
                let (parts, logs) = (split(&sound, k), split(&log, k));
                let [mut a, mut b] = [0, 1].map(|i| {
                    let gain = logs[i].re.clamp(-14.0, 6.0).exp();
                    let turn = turns.get((first + i) * (n / 2 + 1) + k).unwrap_or(&0.0);
                    let (sin, cos) = (logs[i].im + turn).sin_cos();
                    parts[i].times(Complex {
                        re: gain * cos,
                        im: gain * sin,
                    })
                });
                // the ends of a real signal's spectrum are real
                if k == 0 || k == n / 2 {
                    (a.im, b.im) = (0.0, 0.0);
                }
                // conjugated, for a forward transform to undo it; mirrored for real signals
                sound[k] = Complex {
                    re: a.re - b.im,
                    im: -(a.im + b.re),
                };
                if k > 0 && k < n / 2 {
                    sound[n - k] = Complex {
                        re: a.re + b.im,
                        im: a.im - b.re,
                    };
                }
            }
            self.fft.run(&mut sound);
            let at = first * hop;
            for i in 0..n {
                sum[at + i] += self.window[i] * sound[i].re;
                if first + 1 < frames {
                    sum[at + hop + i] -= self.window[i] * sound[i].im;
                }
            }
        }
        for (t, value) in out.iter_mut().enumerate() {
            let at = t + n / 2;
            // squares of the windows that cover this sample
            let from = (at + 1).saturating_sub(n).div_ceil(hop);
            let cover = (from..=at / hop).take_while(|&j| j < frames);
            let weight: f32 = cover.map(|j| self.window[at - j * hop].powi(2)).sum();
            *value += sum[at] / (weight * n as f32);
        }
    }
}

/// Coefficient 0 is the logarithm of the gain; the others count for less the later they come.
fn lifter(size: usize, first: usize) -> Vec<f32> {
    let scale = |i: usize| {
        if i == 0 {
            2.0
        } else {
            1.0 / (1.0 + i as f32 / 4.0)
        }
    };
    (first..first + size).map(scale).collect()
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

    fn uniform(&mut self) -> f32 {
        (self.next() & 0xff_ffff) as f32 / (1 << 24) as f32
    }

    /// `torch.randn(size)` for 16 values or more.
    fn normal(mut self, size: usize) -> Vec<f32> {
        let mut out: Vec<f32> = (0..size).map(|_| self.uniform()).collect();
        let (blocks, _) = out.as_chunks_mut::<16>();
        blocks.iter_mut().for_each(|b| box_muller(b));
        if !size.is_multiple_of(16) && size > 16 {
            // the last 16 are drawn again
            let last = &mut out[size - 16..];
            last.fill_with(|| self.uniform());
            box_muller(last);
        }
        out
    }
}

/// Sixteen uniform values to normal ones.
fn box_muller(block: &mut [f32]) {
    for i in 0..8 {
        let radius = (-2.0 * (1.0 - block[i]).ln()).sqrt();
        let (sin, cos) = (std::f32::consts::TAU * block[i + 8]).sin_cos();
        block[i] = radius * cos;
        block[i + 8] = radius * sin;
    }
}

pub struct Synth {
    config: Config,
    harmonic: Filter,
    noise: Filter,
    causal: Vec<f32>,
    anti: Vec<f32>,
    breath: Vec<f32>,
}

impl Synth {
    pub fn new(config: &Config) -> Self {
        Self {
            harmonic: Filter::new(config.synth_fft, config.synth_hop),
            noise: Filter::new(config.noise_fft, config.noise_hop),
            causal: lifter(config.cep_causal, 0),
            anti: lifter(config.cep_anti, 1),
            breath: lifter(config.noise_cep, 0),
            config: config.clone(),
        }
    }

    /// A pulse train of unit power with every harmonic below the limit. The pitch is given at
    /// the start of each frame and moves between them in the log domain. As in the reference,
    /// the phase is rounded to f32 inside a frame and carried on in 2^-24 parts of a cycle.
    fn pulses(&self, pitch: &[f32]) -> Vec<f32> {
        const STEPS: f32 = (1 << 24) as f32;
        let c = &self.config;
        let rate = c.sample_rate as f32;
        let top = (c.harmonic_limit * c.sample_rate as f64) as f32;
        let turn = std::f32::consts::TAU;
        let knots: Vec<f32> = pitch.iter().map(|f| f.max(1.0).ln()).collect();
        let mut out = Vec::with_capacity(pitch.len() * c.hop);
        let mut carried = 0u32;
        for (i, &low) in knots.iter().enumerate() {
            let high = knots.get(i + 1).copied().unwrap_or(low);
            let start = carried as f32 / STEPS;
            let (mut sum, mut within) = (0.0f64, 0.0f32);
            for k in 0..c.hop {
                let weight = k as f32 / c.hop as f32;
                let frequency = (low * (1.0 - weight) + high * weight).exp();
                sum += (frequency / rate) as f64;
                within = sum as f32;
                let cycles = within + start;
                let phase = turn * (cycles - cycles.floor());
                let harmonics = (top / frequency).max(1.0);
                let whole = harmonics.floor();
                let below = 2.0 * (phase / 2.0).sin();
                let core = if below.abs() < 1e-6 {
                    whole
                } else {
                    ((whole + 0.5) * phase).sin() / below - 0.5
                };
                // the top harmonic fades in and out while the pitch glides
                let wave = core + (harmonics - whole) * ((whole + 1.0) * phase).cos();
                out.push(wave * (2.0 / harmonics).sqrt());
            }
            let part = ((within - within.floor()) * STEPS).round_ties_even() as u32;
            carried = (carried + part) % (1 << 24);
        }
        out
    }

    /// Angles that make a voice change a little from one period to the next, as a recorded one
    /// does: noise smoothed over sub-frames, growing from `phase_noise_start` to
    /// `phase_noise_full` Hz. Empty for a voice without.
    fn turns(&self, steps: usize, voice: usize, seed: u64) -> Vec<f32> {
        let c = &self.config;
        let depth = c.phase_noise[voice];
        if depth == 0.0 {
            return vec![];
        }
        let (bins, width) = (c.synth_fft / 2 + 1, 2 * c.phase_noise_smooth + 1);
        let hann = |i: usize| 0.5 - 0.5 * (TAU * (i + 1) as f64 / (width + 2) as f64).cos();
        let norm = (0..width).map(|i| hann(i).powi(2)).sum::<f64>().sqrt();
        let hertz = c.sample_rate as f32 / c.synth_fft as f32;
        let span = c.phase_noise_full - c.phase_noise_start;
        let ramp = |k: usize| ((k as f32 * hertz - c.phase_noise_start) / span).clamp(0.0, 1.0);
        let ramp: Vec<f32> = (0..bins).map(ramp).collect();
        let white = Noise::new(seed.wrapping_add(104_729)).normal((steps + width - 1) * bins);
        let mut out = vec![0.0; steps * bins];
        for (step, row) in out.chunks_exact_mut(bins).enumerate() {
            for i in 0..width {
                let weight = (hann(i) / norm) as f32;
                let white = &white[(step + i) * bins..][..bins];
                row.iter_mut()
                    .zip(white)
                    .for_each(|(v, w)| *v += weight * w);
            }
            row.iter_mut().zip(&ramp).for_each(|(v, r)| *v *= depth * r);
        }
        out
    }

    /// Silence in the first quarter of the leading silence and a rise in its second, and the
    /// same mirrored at the end.
    fn fade(&self, [lead, trail]: [usize; 2], out: &mut [f32]) {
        let hop = self.config.hop;
        let rise = |x: f32| 0.5 - 0.5 * (std::f32::consts::PI * x.clamp(0.0, 1.0)).cos();
        let total = out.len();
        for (edge, back) in [(lead, false), (trail, true)] {
            let quarter = (edge * hop) as f32 / 4.0;
            for i in 0..(edge * hop).min(total) {
                // the reference counts the end from one sample past the last
                let away = (i + back as usize) as f32;
                let at = if back { total - 1 - i } else { i };
                out[at] *= rise((away - quarter) / quarter.max(1.0));
            }
        }
    }

    /// The sound of `frames`, `hop` samples each, in `voice`.
    pub fn run(&self, frames: &Frames, voice: usize, pitch_shift: f32, seed: u64) -> Vec<f32> {
        let c = &self.config;
        let count = frames.count;
        let mut out = vec![0.0; count * c.hop];
        let hertz = |row: &[f32]| {
            (c.pitch_reference_hz * (row[0] + pitch_shift).exp()).clamp(c.f0_min, c.f0_max)
        };
        let pitch: Vec<f32> = frames
            .prosody
            .as_chunks::<3>()
            .0
            .iter()
            .map(|r| hertz(r))
            .collect();
        // past the end, the last sub-frame goes on
        let steps = c.hop / c.synth_hop;
        let rows = c.harmonic_outputs();
        let value = |frame: usize, i: usize| frames.harmonic[frame * rows + i];
        let cepstrum = |j: usize, buffer: &mut [f32]| {
            let j = j.min(steps * count - 1);
            let (here, next) = (j / steps, ((j + 1) / steps).min(count - 1));
            let middle = |i: usize| 0.5 * (value(here, i) + value(next, i));
            for (i, scale) in self.causal.iter().enumerate() {
                buffer[i] = middle(i) * scale;
            }
            buffer[0] += value(here, c.cep_causal + c.cep_anti + j % steps);
            for (i, scale) in self.anti.iter().enumerate() {
                buffer[c.synth_fft - 1 - i] = middle(c.cep_causal + i) * scale;
            }
        };
        // three more sub-frames cover the half window after the end
        let turns = self.turns(steps * count + 3, voice, seed);
        self.harmonic
            .apply(&self.pulses(&pitch), cepstrum, &turns, &mut out);

        let steps = c.hop / c.noise_hop;
        let rows = c.noise_outputs();
        let cepstrum = |j: usize, buffer: &mut [f32]| {
            let j = j.min(steps * count - 1);
            let row = &frames.noise[j / steps * rows..][..rows];
            for (i, scale) in self.breath.iter().enumerate() {
                buffer[i] = row[i] * scale;
            }
            buffer[0] += row[c.noise_cep + j % steps];
        };
        let noise = Noise::new(seed).normal(count * c.hop);
        self.noise.apply(&noise, cepstrum, &[], &mut out);
        self.fade(frames.edges, &mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_is_pytorchs() {
        // torch.randn(n, generator=torch.Generator().manual_seed(3))
        let want = [-0.0766443f32, 0.3598815, -0.7820168, 0.0715277, 0.6648394];
        for (got, want) in Noise::new(3).normal(16).iter().zip(want) {
            assert!((got - want).abs() < 2e-6, "{got} {want}");
        }
        let got = Noise::new(3).normal(21);
        for (got, want) in got.iter().zip(NOISE_21) {
            assert!((got - want).abs() < 2e-6, "{got} {want}");
        }
    }

    #[rustfmt::skip]
    const NOISE_21: [f32; 21] = [
        -0.0766443, 0.3598815, -0.7820168, 0.0715277, 0.6648394, 0.522187, -0.1668092,
        0.0530334, 0.4046071, 0.6112996, 0.7603904, -0.0336433, -0.3448453, 0.4591804,
        2.436397, -0.1468082, 0.485114, 0.2052344, 0.3384282, 1.352754, 0.3736354,
    ];

    #[test]
    fn a_flat_filter_returns_the_source() {
        let filter = Filter::new(64, 16);
        let source: Vec<f32> = (0..160).map(|i| (i as f32 * 0.7).sin()).collect();
        let mut out = vec![0.0; 160];
        filter.apply(&source, |_, _| {}, &[], &mut out);
        for (a, b) in source.iter().zip(&out) {
            assert!((a - b).abs() < 1e-5);
        }
    }
}
