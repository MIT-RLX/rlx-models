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

//! `torch.randn` of a CPU generator, so that a seed gives the picture it gives in diffusers.

const N: usize = 624;
const M: usize = 397;

/// MT19937 as `torch.Generator().manual_seed` seeds it.
pub struct Generator {
    state: [u32; N],
    next: usize,
}

impl Generator {
    /// torch uses the low 32 bits of the seed.
    pub fn new(seed: u64) -> Self {
        let mut state = [0u32; N];
        state[0] = seed as u32;
        for i in 1..N {
            let last = state[i - 1];
            state[i] = 1_812_433_253u32
                .wrapping_mul(last ^ (last >> 30))
                .wrapping_add(i as u32);
        }
        Self { state, next: N }
    }

    fn u32(&mut self) -> u32 {
        if self.next == N {
            for i in 0..N {
                let y = (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % N] & 0x7fff_ffff);
                let odd = if y & 1 == 1 { 0x9908_b0df } else { 0 };
                self.state[i] = self.state[(i + M) % N] ^ (y >> 1) ^ odd;
            }
            self.next = 0;
        }
        let mut y = self.state[self.next];
        self.next += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// Uniform in [0, 1) with 24 bits.
    fn uniform(&mut self) -> f32 {
        (self.u32() & 0xff_ffff) as f32 / (1u32 << 24) as f32
    }

    /// Normal numbers as `torch.randn(n)` draws them for `n` of at least 16. (For fewer, torch
    /// draws in another way; no latent image is that small.)
    pub fn randn(&mut self, n: usize) -> Vec<f32> {
        let mut out: Vec<f32> = (0..n.max(16)).map(|_| self.uniform()).collect();
        let size = out.len();
        for run in out.chunks_exact_mut(16) {
            box_muller(run);
        }
        if !size.is_multiple_of(16) {
            // torch draws the last 16 anew.
            let tail = &mut out[size - 16..];
            tail.fill_with(|| self.uniform());
            box_muller(tail);
        }
        out.truncate(n);
        out
    }
}

fn box_muller(run: &mut [f32]) {
    let (a, b) = run.split_at_mut(8);
    for (a, b) in a.iter_mut().zip(b) {
        let radius = (-2.0 * (1.0 - *a).ln()).sqrt();
        let (sin, cos) = (std::f32::consts::TAU * *b).sin_cos();
        (*a, *b) = (radius * cos, radius * sin);
    }
}
