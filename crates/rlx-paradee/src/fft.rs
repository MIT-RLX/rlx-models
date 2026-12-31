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

//! Fourier transforms of the window sizes in use, which are products of 2, 3 and 5.

use std::f64::consts::TAU;

#[derive(Clone, Copy, Debug, Default)]
pub struct Complex {
    pub re: f32,
    pub im: f32,
}

impl Complex {
    pub fn times(self, o: Self) -> Self {
        Self {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }

    pub fn scaled(self, by: f32) -> Self {
        Self {
            re: self.re * by,
            im: self.im * by,
        }
    }

    /// Times -i.
    fn turned(self) -> Self {
        Self {
            re: self.im,
            im: -self.re,
        }
    }

    pub fn conjugate(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }
}

impl std::ops::Add for Complex {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self {
            re: self.re + o.re,
            im: self.im + o.im,
        }
    }
}

impl std::ops::Sub for Complex {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self {
            re: self.re - o.re,
            im: self.im - o.im,
        }
    }
}

/// A transform of `N` values.
fn small<const N: usize>(x: [Complex; N]) -> [Complex; N] {
    let mut out = x;
    match N {
        2 => {
            out[0] = x[0] + x[1];
            out[1] = x[0] - x[1];
        }
        3 => {
            const SIN: f32 = 0.866_025_4;
            let sum = x[1] + x[2];
            let middle = x[0] - sum.scaled(0.5);
            let side = (x[1] - x[2]).scaled(SIN).turned();
            out[0] = x[0] + sum;
            out[1] = middle + side;
            out[2] = middle - side;
        }
        4 => {
            let (a, b) = (x[0] + x[2], x[0] - x[2]);
            let (c, d) = (x[1] + x[3], (x[1] - x[3]).turned());
            out[0] = a + c;
            out[1] = b + d;
            out[2] = a - c;
            out[3] = b - d;
        }
        5 => {
            const COS: [f32; 2] = [0.309_017, -0.809_017];
            const SIN: [f32; 2] = [0.951_056_5, 0.587_785_25];
            let (a, b) = (x[1] + x[4], x[2] + x[3]);
            let (c, d) = ((x[1] - x[4]).turned(), (x[2] - x[3]).turned());
            let near = x[0] + a.scaled(COS[0]) + b.scaled(COS[1]);
            let far = x[0] + a.scaled(COS[1]) + b.scaled(COS[0]);
            let near_side = c.scaled(SIN[0]) + d.scaled(SIN[1]);
            let far_side = c.scaled(SIN[1]) - d.scaled(SIN[0]);
            out[0] = x[0] + a + b;
            out[1] = near + near_side;
            out[4] = near - near_side;
            out[2] = far + far_side;
            out[3] = far - far_side;
        }
        _ => unreachable!("radix {N}"),
    }
    out
}

/// One pass over all values: transforms of `N` values that are `count * stride` apart.
fn pass<const N: usize>(from: &[Complex], to: &mut [Complex], stride: usize, turns: &[Complex]) {
    let count = from.len() / (N * stride);
    for (p, (block, turns)) in to
        .chunks_exact_mut(N * stride)
        .zip(turns.chunks_exact(N))
        .enumerate()
    {
        for q in 0..stride {
            let x = std::array::from_fn(|j| from[q + stride * (p + count * j)]);
            let y = small::<N>(x);
            block[q] = y[0];
            for j in 1..N {
                block[q + stride * j] = y[j].times(turns[j]);
            }
        }
    }
}

/// A forward transform.
pub struct Fft {
    /// Radix and twiddles of each pass.
    passes: Vec<(usize, Vec<Complex>)>,
    spare: Vec<Complex>,
}

impl Fft {
    pub fn new(size: usize) -> Self {
        let mut passes = vec![];
        let mut left = size;
        while left > 1 {
            let radix = [4, 2, 3, 5].into_iter().find(|r| left % r == 0);
            let radix = radix.expect("a size of factors 2, 3 and 5");
            let turn = |p: usize, j: usize| {
                let (sin, cos) = (-TAU * (p * j) as f64 / left as f64).sin_cos();
                Complex {
                    re: cos as f32,
                    im: sin as f32,
                }
            };
            let count = left / radix;
            let turns = (0..count).flat_map(|p| (0..radix).map(move |j| (p, j)));
            passes.push((radix, turns.map(|(p, j)| turn(p, j)).collect()));
            left = count;
        }
        Self {
            passes,
            spare: vec![Complex::default(); size],
        }
    }

    pub fn run(&mut self, data: &mut Vec<Complex>) {
        let mut stride = 1;
        for (radix, turns) in &self.passes {
            let (from, to) = (&data[..], &mut self.spare[..]);
            match radix {
                2 => pass::<2>(from, to, stride, turns),
                3 => pass::<3>(from, to, stride, turns),
                4 => pass::<4>(from, to, stride, turns),
                _ => pass::<5>(from, to, stride, turns),
            }
            std::mem::swap(data, &mut self.spare);
            stride *= radix;
        }
    }
}

/// Bin `k` of the two real signals in the real and imaginary parts of what `z` transforms.
pub fn split(z: &[Complex], k: usize) -> [Complex; 2] {
    let (a, b) = (z[k], z[(z.len() - k) % z.len()].conjugate());
    [(a + b).scaled(0.5), (a - b).scaled(0.5).turned()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transforms_match_the_sum() {
        for size in [2, 3, 4, 5, 30, 150, 600] {
            let signal: Vec<Complex> = (0..size)
                .map(|i| Complex {
                    re: (i as f32 * 0.7).sin(),
                    im: (i as f32 * 1.3 + 0.2).cos(),
                })
                .collect();
            let mut fast = signal.clone();
            Fft::new(size).run(&mut fast);
            for (k, got) in fast.iter().enumerate() {
                let (mut re, mut im) = (0.0f64, 0.0f64);
                for (i, x) in signal.iter().enumerate() {
                    let (sin, cos) = (-TAU * (i * k % size) as f64 / size as f64).sin_cos();
                    re += x.re as f64 * cos - x.im as f64 * sin;
                    im += x.re as f64 * sin + x.im as f64 * cos;
                }
                let far = (got.re as f64 - re).abs().max((got.im as f64 - im).abs());
                assert!(far < 1e-4, "bin {k} of {size}: {far}");
            }
        }
    }
}
