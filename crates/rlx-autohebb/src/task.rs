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

//! Transitive-inference (TI) episodes.
//!
//! Each episode draws a fresh set of `n_items` random ±1 item vectors whose
//! hidden order is their index (item 0 ranks highest). Training trials show
//! only adjacent pairs; test trials probe pairs the network never saw
//! together. As in the paper (App. C.1), the training phase first presents
//! all `2(N−1)` adjacent trial types — each pair in both left/right orders —
//! in random order, then fills the remaining trials with random adjacent
//! pairs. Without that coverage some links are never shown, and even a
//! Bayes-optimal learner tops out at 0.934 on critical pairs (8 items, 20
//! random trials). A trial input is the two item vectors concatenated, and the
//! target is `1` when the left item ranks higher.
//!
//! Because the items are new every episode, the fixed weights cannot memorize
//! an order: the order has to be learned inside the episode, by plasticity.

/// SplitMix64 — small, seedable, and dependency-free.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform integer in `0..n`.
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    /// Uniform in `[0, 1)`.
    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Standard normal (Box–Muller).
    pub fn normal(&mut self) -> f32 {
        let u1 = self.unit().max(1e-7);
        let u2 = self.unit();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

/// Which pairs the test trials draw from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TestPairs {
    /// Any two distinct items.
    All,
    /// 75% non-adjacent, 25% adjacent — the paper's meta-training mix.
    Mixed,
    /// Non-adjacent pairs that exclude the first and last item — the pairs
    /// that cannot be answered from end-item statistics alone.
    Critical,
}

/// How the training trials are drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainSchedule {
    /// Every adjacent trial type once (random order), then random adjacent
    /// trials. Needs `n_train ≥ 2(n_items − 1)`.
    Covered,
    /// Independent random adjacent trials.
    Random,
}

/// Shape of a TI episode.
#[derive(Debug, Clone, Copy)]
pub struct TiTask {
    pub n_items: usize,
    /// Length of each item vector.
    pub item_dim: usize,
    pub n_train: usize,
    pub n_test: usize,
    pub schedule: TrainSchedule,
}

impl Default for TiTask {
    /// The paper's setting: 8 items, 100-dim vectors, 20 covered training
    /// trials on adjacent pairs, 10 test trials.
    fn default() -> Self {
        Self {
            n_items: 8,
            item_dim: 100,
            n_train: 20,
            n_test: 10,
            schedule: TrainSchedule::Covered,
        }
    }
}

/// A batch of episodes, laid out trial-major for the graph feeds.
#[derive(Debug, Clone)]
pub struct EpisodeBatch {
    /// `[n_trials, batch, 2 * item_dim]`.
    pub x: Vec<f32>,
    /// `[n_trials, batch, 1]`, values in `{0, 1}`.
    pub y: Vec<f32>,
    /// `[n_trials, batch]` — `(left, right)` item indices, for analysis.
    pub pairs: Vec<(usize, usize)>,
    pub batch: usize,
}

impl TiTask {
    pub fn n_trials(&self) -> usize {
        self.n_train + self.n_test
    }

    /// Width of one trial input.
    pub fn input_dim(&self) -> usize {
        2 * self.item_dim
    }

    /// Is `(a, b)` a critical test pair?
    pub fn is_critical(&self, a: usize, b: usize) -> bool {
        let last = self.n_items - 1;
        a.abs_diff(b) >= 2 && a != 0 && b != 0 && a != last && b != last
    }

    fn adjacent(&self, rng: &mut Rng) -> (usize, usize) {
        let i = rng.below(self.n_items - 1);
        if rng.next_u64() & 1 == 0 {
            (i, i + 1)
        } else {
            (i + 1, i)
        }
    }

    /// The training-phase pair sequence for one episode.
    fn train_pairs(&self, rng: &mut Rng) -> Vec<(usize, usize)> {
        let mut pairs = Vec::with_capacity(self.n_train);
        if self.schedule == TrainSchedule::Covered {
            let types = 2 * (self.n_items - 1);
            assert!(
                self.n_train >= types,
                "covered schedule needs n_train >= {types}"
            );
            pairs.extend((0..self.n_items - 1).flat_map(|i| [(i, i + 1), (i + 1, i)]));
            for i in (1..pairs.len()).rev() {
                pairs.swap(i, rng.below(i + 1));
            }
        }
        while pairs.len() < self.n_train {
            pairs.push(self.adjacent(rng));
        }
        pairs
    }

    fn test_pair(&self, rng: &mut Rng, which: TestPairs) -> (usize, usize) {
        if which == TestPairs::Mixed && rng.below(4) == 0 {
            return self.adjacent(rng);
        }
        loop {
            let a = rng.below(self.n_items);
            let b = rng.below(self.n_items);
            let ok = match which {
                TestPairs::All => a != b,
                TestPairs::Mixed => a.abs_diff(b) >= 2,
                TestPairs::Critical => self.is_critical(a, b),
            };
            if ok {
                return (a, b);
            }
        }
    }

    /// Sample `batch` independent episodes.
    pub fn sample(&self, rng: &mut Rng, batch: usize, test: TestPairs) -> EpisodeBatch {
        assert!(self.n_items >= 5, "critical pairs need at least 5 items");
        let t = self.n_trials();
        let k = self.input_dim();
        let d = self.item_dim;
        let mut x = vec![0.0f32; t * batch * k];
        let mut y = vec![0.0f32; t * batch];
        let mut pairs = vec![(0, 0); t * batch];
        for b in 0..batch {
            let items: Vec<f32> = (0..self.n_items * d)
                .map(|_| if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 })
                .collect();
            let train = self.train_pairs(rng);
            for trial in 0..t {
                let (a, c) = if trial < self.n_train {
                    train[trial]
                } else {
                    self.test_pair(rng, test)
                };
                let row = (trial * batch + b) * k;
                x[row..row + d].copy_from_slice(&items[a * d..(a + 1) * d]);
                x[row + d..row + k].copy_from_slice(&items[c * d..(c + 1) * d]);
                y[trial * batch + b] = if a < c { 1.0 } else { 0.0 };
                pairs[trial * batch + b] = (a, c);
            }
        }
        EpisodeBatch { x, y, pairs, batch }
    }
}
