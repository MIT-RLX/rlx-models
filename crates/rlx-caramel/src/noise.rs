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

//! The noise mlx draws for a seed, so that a seed gives the take the published code gives:
//! threefry bits, made uniform in f32 and then normal in bf16, as `mx.random.normal` does it.

use half::bf16;

type Key = [u32; 2];

/// The state behind `mx.random.seed`.
pub struct Noise(Key);

impl Noise {
    pub fn new(seed: u64) -> Self {
        Self([(seed >> 32) as u32, seed as u32])
    }

    /// The next draw of `n` normal values.
    pub fn normal(&mut self, n: usize) -> Vec<f32> {
        let next = bits(self.0, 4);
        self.0 = [next[0], next[1]];
        let key = [next[2], next[3]];
        // Uniform between the neighbours of -1 and 1.
        let top = 1f32.next_down();
        let round = |v| bf16::from_f32(v).to_f32();
        let scale = round(std::f32::consts::SQRT_2);
        bits(key, n)
            .into_iter()
            .map(|b| {
                let u = (b as f32 / u32::MAX as f32).min(top);
                round(scale * round(erfinv((1.0 + top) * u - top)))
            })
            .collect()
    }
}

/// `n` random words. The two halves of a hash go to the two halves of the output.
fn bits(key: Key, n: usize) -> Vec<u32> {
    let half = n / 2;
    let odd = n % 2;
    let mut out = vec![0; n];
    for i in 0..half {
        let j = half + odd + i;
        [out[i], out[j]] = threefry(key, [i as u32, j as u32]);
    }
    if odd == 1 {
        out[half] = threefry(key, [half as u32, 0])[0];
    }
    out
}

/// Threefry-2x32 with 20 rounds.
fn threefry(key: Key, count: [u32; 2]) -> [u32; 2] {
    const ROTATIONS: [[u32; 4]; 2] = [[13, 15, 26, 6], [17, 29, 16, 24]];
    let ks = [key[0], key[1], 0x1BD1_1BDA ^ key[0] ^ key[1]];
    let mut v = [count[0].wrapping_add(ks[0]), count[1].wrapping_add(ks[1])];
    for i in 0..5 {
        for r in ROTATIONS[i % 2] {
            v[0] = v[0].wrapping_add(v[1]);
            v[1] = v[1].rotate_left(r) ^ v[0];
        }
        v[0] = v[0].wrapping_add(ks[(i + 1) % 3]);
        v[1] = v[1]
            .wrapping_add(ks[(i + 2) % 3])
            .wrapping_add(i as u32 + 1);
    }
    v
}

/// The polynomials of mlx (MIT), so that values near a tie round the same way.
fn erfinv(a: f32) -> f32 {
    const FAR: [f32; 9] = [
        3.036_975_7e-10,
        2.932_431e-8,
        1.221_503_3e-6,
        2.841_089_6e-5,
        3.935_529_7e-4,
        3.026_988_1e-3,
        4.831_858e-3,
        -2.646_461_4e-1,
        8.400_165e-1,
    ];
    const NEAR: [f32; 10] = [
        5.438_778_3e-9,
        1.432_854_5e-7,
        1.227_747_9e-6,
        1.129_636_26e-7,
        -5.615_307_6e-5,
        -1.476_976_3e-4,
        2.314_686_8e-3,
        1.153_925_8e-2,
        -2.320_154_8e-1,
        8.862_269e-1,
    ];
    let t = a.mul_add(-a, 1.0).ln();
    let p: &[f32] = if t.abs() > 6.125 { &FAR } else { &NEAR };
    a * p.iter().fold(0.0, |y, c| f32::mul_add(y, t, *c))
}
