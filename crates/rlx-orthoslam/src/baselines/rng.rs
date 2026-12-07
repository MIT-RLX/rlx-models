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

//! numpy's `default_rng(seed)` (`SeedSequence` + `PCG64`) for the draws the
//! baselines make, so their seeded RANSAC samples match the originals.

const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_MULT_L: u32 = 0xca01_f9dd;
const MIX_MULT_R: u32 = 0x4973_f715;
const PCG_MULT: u128 = 0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645;

fn hashmix(value: u32, h: &mut u32) -> u32 {
    let mut v = value ^ *h;
    *h = h.wrapping_mul(MULT_A);
    v = v.wrapping_mul(*h);
    v ^ (v >> 16)
}

fn mix(x: u32, y: u32) -> u32 {
    let r = MIX_MULT_L
        .wrapping_mul(x)
        .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    r ^ (r >> 16)
}

/// `SeedSequence(seed).generate_state(4, uint64)`.
fn seed_state(seed: u64) -> [u64; 4] {
    let mut entropy = Vec::new();
    let mut n = seed;
    if n == 0 {
        entropy.push(0u32);
    }
    while n > 0 {
        entropy.push(n as u32);
        n >>= 32;
    }
    let mut pool = [0u32; 4];
    let mut h = INIT_A;
    for (i, p) in pool.iter_mut().enumerate() {
        *p = hashmix(entropy.get(i).copied().unwrap_or(0), &mut h);
    }
    for src in 0..4 {
        for dst in 0..4 {
            if src != dst {
                pool[dst] = mix(pool[dst], hashmix(pool[src], &mut h));
            }
        }
    }
    for &e in entropy.iter().skip(4) {
        for p in pool.iter_mut() {
            *p = mix(*p, hashmix(e, &mut h));
        }
    }
    let mut words = [0u32; 8];
    let mut hb = INIT_B;
    for (i, w) in words.iter_mut().enumerate() {
        let mut v = pool[i % 4] ^ hb;
        hb = hb.wrapping_mul(MULT_B);
        v = v.wrapping_mul(hb);
        *w = v ^ (v >> 16);
    }
    std::array::from_fn(|i| words[2 * i] as u64 | ((words[2 * i + 1] as u64) << 32))
}

/// `np.random.default_rng(seed)`.
pub struct NpRng {
    state: u128,
    inc: u128,
    half: Option<u32>,
}

impl NpRng {
    pub fn new(seed: u64) -> Self {
        let s = seed_state(seed);
        let init = ((s[0] as u128) << 64) | s[1] as u128;
        let seq = ((s[2] as u128) << 64) | s[3] as u128;
        let mut r = Self {
            state: 0,
            inc: (seq << 1) | 1,
            half: None,
        };
        r.step();
        r.state = r.state.wrapping_add(init);
        r.step();
        r
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
    }

    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let s = self.state;
        (((s >> 64) as u64) ^ (s as u64)).rotate_right((s >> 122) as u32)
    }

    fn next_u32(&mut self) -> u32 {
        if let Some(h) = self.half.take() {
            return h;
        }
        let n = self.next_u64();
        self.half = Some((n >> 32) as u32);
        n as u32
    }

    /// `random()`: a double in `[0, 1)`.
    pub fn random(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    /// `random_bounded_uint64(0, rng)`: uniform in `[0, rng]` (Lemire).
    fn bounded(&mut self, rng: u64) -> u64 {
        if rng == 0 {
            return 0;
        }
        if rng <= u32::MAX as u64 {
            if rng == u32::MAX as u64 {
                return self.next_u32() as u64;
            }
            let excl = rng as u32 + 1;
            let mut m = self.next_u32() as u64 * excl as u64;
            let mut left = m as u32;
            if left < excl {
                let threshold = (u32::MAX - rng as u32) % excl;
                while left < threshold {
                    m = self.next_u32() as u64 * excl as u64;
                    left = m as u32;
                }
            }
            return m >> 32;
        }
        if rng == u64::MAX {
            return self.next_u64();
        }
        let excl = rng + 1;
        let mut m = self.next_u64() as u128 * excl as u128;
        let mut left = m as u64;
        if left < excl {
            let threshold = (u64::MAX - rng) % excl;
            while left < threshold {
                m = self.next_u64() as u128 * excl as u128;
                left = m as u64;
            }
        }
        (m >> 64) as u64
    }

    /// `integers(0, n)`.
    pub fn below(&mut self, n: usize) -> usize {
        self.bounded(n as u64 - 1) as usize
    }

    fn shuffle_tail(&mut self, data: &mut [usize], first: usize) {
        for i in (first.max(1)..data.len()).rev() {
            let j = self.bounded(i as u64) as usize;
            data.swap(i, j);
        }
    }

    /// `choice(n, k, replace=False)`.
    pub fn choice(&mut self, n: usize, k: usize) -> Vec<usize> {
        assert!(k <= n, "sample larger than population");
        if n > 10_000 && k > n / 50 {
            let mut idx: Vec<usize> = (0..n).collect();
            self.shuffle_tail(&mut idx, (n - k).max(1));
            return idx[n - k..].to_vec();
        }
        // Floyd's algorithm with numpy's open-addressing set, then a shuffle
        let mut mask = (1.2 * k as f64) as u64;
        for s in [1, 2, 4, 8, 16, 32] {
            mask |= mask >> s;
        }
        let mut set = vec![u64::MAX; mask as usize + 1];
        let mut out = vec![0usize; k];
        for j in (n - k)..n {
            let val = self.bounded(j as u64);
            let mut loc = val & mask;
            while set[loc as usize] != u64::MAX && set[loc as usize] != val {
                loc = (loc + 1) & mask;
            }
            if set[loc as usize] == u64::MAX {
                set[loc as usize] = val;
                out[j + k - n] = val as usize;
            } else {
                loc = j as u64 & mask;
                while set[loc as usize] != u64::MAX {
                    loc = (loc + 1) & mask;
                }
                set[loc as usize] = j as u64;
                out[j + k - n] = j;
            }
        }
        self.shuffle_tail(&mut out, 1);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_numpy_default_rng() {
        // np.random.default_rng(seed).choice(n, k, replace=False) and .random()
        assert_eq!(NpRng::new(0).choice(10, 4), vec![2, 4, 5, 7]);
        assert_eq!(NpRng::new(160).choice(100, 6), vec![35, 38, 16, 53, 57, 5]);
        assert_eq!(NpRng::new(3).choice(5000, 4), vec![1184, 428, 897, 4055]);
        assert_eq!(
            NpRng::new(0).choice(20000, 1000)[..5],
            [16018, 4005, 8133, 3418, 18734]
        );
        assert_eq!(NpRng::new(0).random(), 0.6369616873214543);
    }
}
