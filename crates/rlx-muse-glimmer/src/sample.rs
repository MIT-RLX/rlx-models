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

//! Choice of the next token.

use anyhow::{Result, ensure};

/// How the next token is drawn. The default is what both releases recommend.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    /// 0 takes the most likely token.
    pub temperature: f32,
    /// Only the most likely tokens are drawn, up to this many; 0 is all.
    pub top_k: usize,
    /// Of those, the most likely ones that together have this probability.
    pub top_p: f32,
    pub seed: u64,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 64,
            top_p: 0.95,
            seed: 0,
        }
    }
}

pub(crate) struct Sampler {
    how: Sampling,
    state: u64,
}

impl Sampler {
    pub fn new(how: Sampling) -> Result<Self> {
        ensure!(
            how.temperature.is_finite() && how.temperature >= 0.0,
            "a temperature of {}",
            how.temperature
        );
        ensure!(
            how.top_p > 0.0 && how.top_p <= 1.0,
            "top_p is {}, expected more than 0 and at most 1",
            how.top_p
        );
        Ok(Self {
            how,
            state: how.seed,
        })
    }

    /// A number from 0 up to 1 (SplitMix64).
    fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// The index of one of `logits`, which are finite.
    pub fn next(&mut self, logits: &[f32]) -> u32 {
        let kept = self.kept(logits);
        let mut left = self.uniform() * kept.iter().map(|(_, p)| p).sum::<f64>();
        for &(id, p) in &kept {
            left -= p;
            if left < 0.0 {
                return id;
            }
        }
        kept.last().map_or(0, |(id, _)| *id)
    }

    /// The tokens that may be drawn with their weights, most likely first.
    fn kept(&self, logits: &[f32]) -> Vec<(u32, f64)> {
        let mut order: Vec<u32> = (0..logits.len() as u32).collect();
        let by = |a: &u32, b: &u32| {
            let (x, y) = (logits[*a as usize], logits[*b as usize]);
            y.total_cmp(&x).then(a.cmp(b))
        };
        let k = match (self.how.temperature, self.how.top_k) {
            (0.0, _) => 1,
            (_, 0) => logits.len(),
            (_, k) => k.min(logits.len()),
        };
        if k < order.len() {
            order.select_nth_unstable_by(k, by);
            order.truncate(k);
        }
        order.sort_unstable_by(by);
        let Some(&best) = order.first() else {
            return Vec::new();
        };
        if k == 1 {
            return vec![(best, 1.0)];
        }
        let best = f64::from(logits[best as usize]);
        let heat = f64::from(self.how.temperature);
        let mut kept: Vec<(u32, f64)> = order
            .into_iter()
            .map(|id| (id, ((f64::from(logits[id as usize]) - best) / heat).exp()))
            .collect();
        let limit = f64::from(self.how.top_p) * kept.iter().map(|(_, p)| p).sum::<f64>();
        let mut sum = 0.0;
        let enough = kept.iter().position(|(_, p)| {
            sum += p;
            sum >= limit
        });
        kept.truncate(enough.map_or(kept.len(), |i| i + 1));
        kept
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits() {
        // Probabilities 0.1, 0.4, 0.3, 0.2.
        let logits = [0.1f32, 0.4, 0.3, 0.2].map(f32::ln);
        let kept = |temperature, top_k, top_p| {
            let s = Sampler::new(Sampling {
                temperature,
                top_k,
                top_p,
                seed: 1,
            });
            let kept = s.unwrap().kept(&logits);
            kept.into_iter().map(|(id, _)| id).collect::<Vec<_>>()
        };
        assert_eq!(kept(1.0, 0, 1.0), [1, 2, 3, 0]);
        assert_eq!(kept(1.0, 0, 0.6), [1, 2]);
        assert_eq!(kept(1.0, 0, 0.75), [1, 2, 3]);
        // Of the best three, 0.75 is reached by two: 0.7 of 0.9.
        assert_eq!(kept(1.0, 3, 0.75), [1, 2]);
        assert_eq!(kept(0.0, 0, 1.0), [1]);
        let mut s = Sampler::new(Sampling::default()).unwrap();
        let mut counts = [0f64; 4];
        for _ in 0..20_000 {
            counts[s.next(&logits) as usize] += 1.0 / 20_000.0;
        }
        for (got, want) in counts.iter().zip([0.1, 0.4, 0.3, 0.2]) {
            assert!((got - want).abs() < 0.02, "{counts:?}");
        }
        for (temperature, top_p) in [(f32::NAN, 1.0), (-1.0, 1.0), (1.0, 0.0), (1.0, 1.5)] {
            let how = Sampling {
                temperature,
                top_p,
                ..Sampling::default()
            };
            assert!(Sampler::new(how).is_err());
        }
    }
}
