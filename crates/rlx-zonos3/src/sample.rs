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

//! Drawing a row of codes from the logits, as the release does.
//!
//! The draws are PyTorch's on the CPU, so that a seed gives the same speech here and there.

use anyhow::{Result, bail};

/// How a row is drawn.
#[derive(Debug, Clone, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    /// Keep this many of the likeliest codes; zero keeps all.
    pub topk: usize,
    /// Of those, the fewest that have this much of the probability.
    pub top_p: f32,
    /// And of those, the ones at least this likely relative to the likeliest.
    pub min_p: f32,
    /// Codes of the last `repetition_window` rows are made less likely by this factor, in the
    /// first `repetition_codebooks` codebooks.
    pub repetition_penalty: f32,
    pub repetition_window: usize,
    pub repetition_codebooks: usize,
}

impl Sampling {
    pub fn check(&self) -> Result<()> {
        let all = [
            ("temperature", self.temperature),
            ("top_p", self.top_p),
            ("min_p", self.min_p),
            ("repetition_penalty", self.repetition_penalty),
        ];
        for (name, x) in all {
            if !(x.is_finite() && x >= 0.0) {
                bail!("{name} is {x}");
            }
        }
        Ok(())
    }

    /// Draw a code for each codebook from `logits`, `[codebooks, codebook_size + 2]`: codes, the
    /// end of the audio and the padding, which is never drawn. `rows` are the rows drawn so far.
    pub fn draw(
        &self,
        logits: &[f32],
        rows: &[Vec<i32>],
        codebooks: usize,
        rng: &mut Rng,
    ) -> Vec<i32> {
        let vocab = logits.len() / codebooks;
        let recent = &rows[rows.len().saturating_sub(self.repetition_window)..];
        (logits.chunks_exact(vocab).enumerate())
            .map(|(book, logits)| {
                let mut x = logits.to_vec();
                x[vocab - 1] = f32::NEG_INFINITY;
                if self.repetition_penalty > 1.0 && book < self.repetition_codebooks {
                    let mut seen: Vec<usize> = (recent.iter())
                        .map(|row| row[book] as usize)
                        .filter(|&code| code < vocab - 2)
                        .collect();
                    seen.sort_unstable();
                    seen.dedup();
                    for code in seen {
                        x[code] = match x[code] {
                            l if l > 0.0 => l / self.repetition_penalty,
                            l => l * self.repetition_penalty,
                        };
                    }
                }
                self.pick(&mut x, rng) as i32
            })
            .collect()
    }

    fn pick(&self, x: &mut [f32], rng: &mut Rng) -> usize {
        let temperature = self.temperature.max(1e-6);
        x.iter_mut().for_each(|l| *l /= temperature);
        let mut order: Vec<usize> = (0..x.len()).collect();
        order.sort_by(|&a, &b| x[b].total_cmp(&x[a]));
        let best = order[0];
        if self.topk > 0 && self.topk < x.len() {
            let least = x[order[self.topk - 1]];
            x.iter_mut()
                .filter(|l| **l < least)
                .for_each(|l| *l = f32::NEG_INFINITY);
        }
        let max = x[best];
        let mut p: Vec<f32> = x.iter().map(|l| (l - max).exp()).collect();
        scale(&mut p);
        if 0.0 < self.top_p && self.top_p < 1.0 {
            let mut sum = 0f64;
            for &i in &order {
                sum += f64::from(p[i]);
                if sum as f32 - p[i] > self.top_p {
                    p[i] = 0.0;
                }
            }
            scale(&mut p);
        }
        if self.min_p > 0.0 {
            let least = self.min_p * p.iter().copied().fold(0.0, f32::max);
            p.iter_mut().filter(|p| **p < least).for_each(|p| *p = 0.0);
            scale(&mut p);
        }
        // One draw a value, whether it is possible or not: the generator moves on by as many.
        let mut drawn = (best, 0.0);
        for (i, p) in p.iter().enumerate() {
            let score = p / rng.exponential();
            if score > drawn.1 {
                drawn = (i, score);
            }
        }
        drawn.0
    }
}

fn scale(p: &mut [f32]) {
    let sum = p.iter().map(|&x| f64::from(x)).sum::<f64>() as f32;
    p.iter_mut().for_each(|x| *x /= sum.max(1e-8));
}

const N: usize = 624;

/// The Mersenne Twister, seeded and read as `torch.Generator` on the CPU.
pub struct Rng {
    state: [u32; N],
    at: usize,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut state = [0; N];
        // The generator has 32 bits of seed.
        state[0] = seed as u32;
        for i in 1..N {
            let last: u32 = state[i - 1];
            state[i] = (last ^ (last >> 30))
                .wrapping_mul(1_812_433_253)
                .wrapping_add(i as u32);
        }
        Self { state, at: N }
    }

    fn next(&mut self) -> u32 {
        if self.at == N {
            for i in 0..N {
                let y = (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % N] & 0x7fff_ffff);
                let odd = if y & 1 == 1 { 0x9908_b0df } else { 0 };
                self.state[i] = self.state[(i + 397) % N] ^ (y >> 1) ^ odd;
            }
            self.at = 0;
        }
        let mut y = self.state[self.at];
        self.at += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// A value of `Tensor.exponential_`.
    fn exponential(&mut self) -> f32 {
        let bits = (u64::from(self.next()) << 32) | u64::from(self.next());
        let uniform = (bits & ((1 << 53) - 1)) as f64 / (1u64 << 53) as f64;
        -(-uniform).ln_1p() as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `torch.empty(4).exponential_(generator=torch.Generator().manual_seed(5))` of torch 2.16.
    #[test]
    fn draws_are_those_of_torch() {
        let mut rng = Rng::new(5);
        for want in [1.027_264_2, 0.300_778, 0.447_581_08, 0.378_530_06] {
            let got = rng.exponential();
            assert!((got - want).abs() < 2e-7, "{got} {want}");
        }
        let mut rng = Rng::new((1 << 40) + 6);
        assert!((rng.exponential() - 0.861_757_34).abs() < 2e-7);
    }

    #[test]
    fn a_seed_beyond_32_bits_and_impossible_values_do_no_harm() {
        let sampling = Sampling {
            temperature: 0.0,
            topk: 0,
            top_p: 0.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            repetition_window: 0,
            repetition_codebooks: 0,
        };
        let logits = [0.0, 3.0, -1.0, 2.0, 9.0];
        let row = sampling.draw(&logits, &[], 1, &mut Rng::new(u64::MAX));
        assert_eq!(
            row,
            [1],
            "zero temperature takes the likeliest, but never the padding"
        );
    }
}
