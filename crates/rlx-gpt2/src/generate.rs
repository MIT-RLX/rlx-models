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

//! Choosing the next token.

use anyhow::{Result, ensure};
use rlx_ir::Philox4x32;
use rlx_runtime::samplers::{SamplerChain, SamplerState, Temperature, TopK, TopP, argmax_logits};

#[derive(Debug, Clone, PartialEq)]
pub struct GenerateOptions {
    pub max_new_tokens: usize,
    /// 0 takes the likeliest token; the other sampling fields are then unused.
    pub temperature: f32,
    /// Sample among the `top_k` likeliest tokens; 0 for all.
    pub top_k: usize,
    /// Sample among the likeliest tokens that together reach this probability;
    /// 1 for all.
    pub top_p: f32,
    pub seed: u64,
    /// Ids to stop after; `None` for the checkpoint's end tokens.
    pub stop: Option<Vec<u32>>,
}

impl GenerateOptions {
    pub fn greedy(max_new_tokens: usize) -> Self {
        Self {
            max_new_tokens,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
            stop: None,
        }
    }

    pub fn sampled(max_new_tokens: usize, temperature: f32, seed: u64) -> Self {
        Self {
            temperature,
            seed,
            ..Self::greedy(max_new_tokens)
        }
    }

    pub fn top_k(mut self, k: usize) -> Self {
        self.top_k = k;
        self
    }

    pub fn top_p(mut self, p: f32) -> Self {
        self.top_p = p;
        self
    }

    pub fn stop(mut self, ids: &[u32]) -> Self {
        self.stop = Some(ids.to_vec());
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    MaxNewTokens,
    /// The last token is a stop token.
    StopToken,
    Callback,
    /// The model has no position left.
    ContextFull,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Generation {
    /// The new tokens, a stop token included.
    pub tokens: Vec<u32>,
    pub reason: StopReason,
}

/// Temperature, then top-k, then top-p, in `transformers`' order.
pub(crate) struct Sampling {
    chain: Option<SamplerChain>,
    state: SamplerState,
    rng: Philox4x32,
}

impl Sampling {
    pub fn new(o: &GenerateOptions) -> Result<Self> {
        ensure!(
            o.temperature >= 0.0 && o.temperature.is_finite(),
            "temperature {}",
            o.temperature
        );
        ensure!(o.top_p > 0.0 && o.top_p <= 1.0, "top_p {}", o.top_p);
        let chain = (o.temperature > 0.0).then(|| {
            SamplerChain::builder()
                .push(Temperature { t: o.temperature })
                .push(TopK { k: o.top_k })
                .push(TopP {
                    p: o.top_p,
                    min_keep: 1,
                })
                .build()
        });
        Ok(Self {
            chain,
            state: SamplerState::new(),
            rng: Philox4x32::new(o.seed),
        })
    }

    pub fn next(&mut self, logits: &mut [f32]) -> u32 {
        match &self.chain {
            None => argmax_logits(logits),
            Some(c) => c.sample(logits, &[], &mut self.state, &mut self.rng),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOGITS: [f32; 5] = [1.0, 3.0, 2.0, 0.5, 2.5];

    fn draws(o: &GenerateOptions, n: usize) -> Vec<u32> {
        let mut s = Sampling::new(o).expect("options");
        (0..n).map(|_| s.next(&mut LOGITS.clone())).collect()
    }

    #[test]
    fn frequencies_follow_the_softmax() {
        let n = 20_000;
        let t = 0.8f32;
        let z: f32 = LOGITS.iter().map(|x| (x / t).exp()).sum();
        let got = draws(&GenerateOptions::sampled(0, t, 7), n);
        for (i, x) in LOGITS.iter().enumerate() {
            let f = got.iter().filter(|&&g| g as usize == i).count() as f32 / n as f32;
            assert!((f - (x / t).exp() / z).abs() < 0.015, "token {i}: {f}");
        }
    }

    #[test]
    fn filters_and_seeds() {
        let o = GenerateOptions::sampled(0, 1.0, 3);
        assert_eq!(draws(&o, 50), draws(&o, 50));
        let other = GenerateOptions {
            seed: 4,
            ..o.clone()
        };
        assert_ne!(draws(&o, 50), draws(&other, 50));
        let set = |o: &GenerateOptions| {
            let mut v = draws(o, 500);
            v.sort_unstable();
            v.dedup();
            v
        };
        assert_eq!(set(&o.clone().top_k(2)), [1, 4]);
        // probabilities .44 .27 .16 .06 .04: two tokens reach 0.6, three 0.8
        assert_eq!(set(&o.clone().top_p(0.6)), [1, 4]);
        assert_eq!(set(&o.clone().top_p(0.8)), [1, 2, 4]);
        assert_eq!(set(&GenerateOptions::greedy(0)), [1]);
        assert!(Sampling::new(&o.clone().top_p(0.0)).is_err());
        assert!(Sampling::new(&GenerateOptions::sampled(0, -1.0, 0)).is_err());
    }
}
