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

//! Choosing a token, with the published filters and PyTorch's random numbers: the same seed
//! and logits give the choices of `torch.manual_seed` and `torch.multinomial` on the CPU.

use anyhow::{Result, ensure};
use rlx_rng::torch::RandomState;

/// How tokens are chosen and how many forecasts are averaged.
#[derive(Debug, Clone, PartialEq)]
pub struct ForecastOptions {
    /// Divides the logits.
    pub temperature: f32,
    /// Choose among the `top_k` likeliest tokens; 0 for no limit. As published, `top_p` is
    /// not looked at when this is set.
    pub top_k: usize,
    /// Choose among the likeliest tokens that together exceed this probability; 1 for all.
    pub top_p: f32,
    /// Forecasts drawn per series and averaged.
    pub samples: usize,
    pub seed: u64,
}

impl Default for ForecastOptions {
    /// Those of the published `predict`.
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.9,
            samples: 1,
            seed: 0,
        }
    }
}

impl ForecastOptions {
    /// Always the likeliest token.
    pub fn greedy() -> Self {
        Self {
            top_k: 1,
            top_p: 1.0,
            ..Self::default()
        }
    }

    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            self.temperature > 0.0 && self.temperature.is_finite(),
            "temperature {} is not above 0; top_k 1 takes the likeliest token",
            self.temperature
        );
        ensure!(
            (0.0..=1.0).contains(&self.top_p),
            "top_p {} is not in 0..=1",
            self.top_p
        );
        ensure!(self.samples > 0, "no samples to average");
        Ok(())
    }
}

fn softmax(x: &[f32]) -> impl Iterator<Item = f32> {
    let top = x.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let e = move |&v: &f32| f64::from(v - top).exp();
    let sum: f64 = x.iter().map(e).sum();
    x.iter().map(move |v| (e(v) / sum) as f32)
}

/// Temperature, then the top-k or the top-p filter.
fn filter(logits: &mut [f32], o: &ForecastOptions) {
    for v in logits.iter_mut() {
        *v /= o.temperature;
    }
    if o.top_k > 0 {
        let k = o.top_k.min(logits.len());
        let mut sorted = logits.to_vec();
        let (_, &mut least, _) = sorted.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
        for v in logits.iter_mut().filter(|v| **v < least) {
            *v = f32::NEG_INFINITY;
        }
    } else if o.top_p < 1.0 {
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        let sorted: Vec<f32> = order.iter().map(|&i| logits[i]).collect();
        let (mut sum, mut over) = (0f64, false);
        for (&i, p) in order.iter().zip(softmax(&sorted)) {
            // the token that crosses the threshold stays
            if over {
                logits[i] = f32::NEG_INFINITY;
            }
            sum += f64::from(p);
            over = sum as f32 > o.top_p;
        }
    }
}

/// Draws tokens for all rows of a batch, in `torch.multinomial`'s order.
pub(crate) struct Sampler {
    options: ForecastOptions,
    rng: RandomState,
}

impl Sampler {
    pub fn new(options: &ForecastOptions) -> Result<Self> {
        options.validate()?;
        Ok(Self {
            options: options.clone(),
            // torch, too, seeds with the low 32 bits
            rng: RandomState::new(options.seed as u32),
        })
    }

    /// One token per row of `logits [rows, vocab]`.
    pub fn draw(&mut self, logits: &mut [f32], vocab: usize) -> Result<Vec<u32>> {
        let rows = logits.chunks_exact_mut(vocab);
        rows.map(|row| {
            filter(row, &self.options);
            ensure!(
                !row.contains(&f32::INFINITY) && row.iter().any(|v| v.is_finite()),
                "temperature {} is too small for these logits; top_k 1 takes the likeliest token",
                self.options.temperature
            );
            // the largest p / q, q exponentially distributed, is a draw from p
            let mut best = (f32::NEG_INFINITY, 0);
            for (i, p) in softmax(row).enumerate() {
                let q = -(-self.rng.uniform_double()).ln_1p();
                let score = p / q as f32;
                if score > best.0 {
                    best = (score, i as u32);
                }
            }
            Ok(best.1)
        })
        .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOGITS: [f32; 5] = [1.0, 3.0, 2.0, 0.5, 2.5];

    fn seen(o: &ForecastOptions) -> Vec<u32> {
        let mut s = Sampler::new(o).expect("options");
        let mut v: Vec<u32> = (0..800)
            .flat_map(|_| s.draw(&mut LOGITS.clone(), 5).expect("tokens"))
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    #[test]
    fn filters() {
        let all = ForecastOptions {
            top_p: 1.0,
            ..Default::default()
        };
        assert_eq!(seen(&all), [0, 1, 2, 3, 4]);
        assert_eq!(seen(&ForecastOptions::greedy()), [1]);
        // probabilities .44 .27 .16 .06 .04
        let top_p = |top_p| ForecastOptions {
            top_p,
            ..Default::default()
        };
        assert_eq!(seen(&top_p(0.0)), [1]);
        assert_eq!(seen(&top_p(0.6)), [1, 4]);
        assert_eq!(seen(&top_p(0.8)), [1, 2, 4]);
        // top_k wins over top_p
        let both = ForecastOptions {
            top_k: 3,
            top_p: 0.1,
            ..Default::default()
        };
        assert_eq!(seen(&both), [1, 2, 4]);
        // ties with the last kept token stay, as in the published filter
        let mut x = [1.0, 2.0, 2.0, 0.0];
        filter(&mut x, &ForecastOptions::greedy());
        assert_eq!(x[1..3], [2.0, 2.0]);
        assert!(x[0].is_infinite() && x[3].is_infinite());
    }

    #[test]
    fn frequencies_follow_the_softmax() {
        let o = ForecastOptions {
            temperature: 0.8,
            top_p: 1.0,
            seed: 7,
            ..Default::default()
        };
        let mut s = Sampler::new(&o).expect("options");
        let n = 20_000;
        let mut count = [0f32; 5];
        for t in s.draw(&mut LOGITS.repeat(n), 5).expect("tokens") {
            count[t as usize] += 1.0 / n as f32;
        }
        let hot = LOGITS.map(|v| v / 0.8);
        for (c, p) in count.iter().zip(softmax(&hot)) {
            assert!((c - p).abs() < 0.015, "{c} {p}");
        }
    }

    #[test]
    fn bad_options() {
        let with = |f: fn(&mut ForecastOptions)| {
            let mut o = ForecastOptions::default();
            f(&mut o);
            o.validate().is_err()
        };
        assert!(with(|o| o.temperature = 0.0) && with(|o| o.temperature = f32::NAN));
        assert!(with(|o| o.top_p = 1.1) && with(|o| o.top_p = f32::NAN));
        assert!(with(|o| o.samples = 0) && !with(|_| ()));
    }
}
