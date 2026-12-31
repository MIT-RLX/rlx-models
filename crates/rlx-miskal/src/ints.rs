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

//! Matrix products with the packed integer weights as they are: for browsers, and everywhere for
//! the networks that run a few rows at a time.
//!
//! rlx-cpu widens 2 and 4-bit weights to floats before it multiplies, which a few rows do not
//! pay back, and WebAssembly has four lanes of floats. This custom op
//! multiplies 16-bit integers instead, eight pairs added up in one instruction
//! (`i32x4.dot_i16x8_s`). Activations get all 16 bits, scaled by the largest of their row, so
//! that little is lost: weights of at most 4 bits leave room for it in 32-bit sums.

use std::sync::{Arc, Once};

use rlx_cpu::op_registry::{CpuKernel, CpuTensorMut, CpuTensorRef, register_cpu_kernel};
use rlx_ir::op_registry::{OpExtension, register_op};
use rlx_ir::{DType, Shape};

use crate::container::{Codes, half};

pub(crate) const NAME: &str = "miskal.packed_matmul";

/// Outputs of a panel, inputs its parts are a multiple of, and rows computed together.
const N: usize = 8;
const K: usize = 8;
const M: usize = 4;
/// Largest activation.
const TOP: f32 = 32767.0;

/// Weights for this op: `n` outputs of `k` inputs.
///
/// Codes are stored for eight outputs at a time. A vector of 16 bytes holds, for 2-bit codes,
/// four times 16 of them (bits 0-1 of every byte, then 2-3, ...), for 4-bit codes twice 16. Such
/// 16 are two inputs for each of the eight outputs.
pub(crate) struct Panels {
    pub bytes: Vec<u8>,
    /// For each panel and each part of the inputs with a scale of its own, eight scales.
    pub scales: Vec<f32>,
    pub attrs: Vec<u8>,
}

/// The fixed numbers of a product, as they travel with the op.
#[derive(Clone, Copy)]
struct Form {
    n: usize,
    k: usize,
    /// Inputs that share a scale.
    part: usize,
    bits: usize,
}

impl Form {
    fn read(b: &[u8]) -> Option<Form> {
        let [n, k, part, bits] = *b.as_chunks::<4>().0 else {
            return None;
        };
        let [n, k, part, bits] = [n, k, part, bits].map(|x| u32::from_le_bytes(x) as usize);
        Some(Form { n, k, part, bits })
    }

    fn write(self) -> Vec<u8> {
        let v = [self.n, self.k, self.part, self.bits];
        v.iter().flat_map(|&x| (x as u32).to_le_bytes()).collect()
    }

    /// Inputs with those added that make whole vectors.
    fn wide(self) -> usize {
        self.k.next_multiple_of(K)
    }

    fn panel_bytes(self) -> usize {
        self.wide() * N * self.bits / 8
    }

    fn parts(self) -> usize {
        self.wide().div_ceil(self.part)
    }
}

/// Packs weights; none where a scale's group does not start and end with a panel's part.
pub(crate) fn pack(c: &Codes, n: usize, k: usize) -> Option<Panels> {
    let f = Form {
        n,
        k,
        part: match c.group {
            0 => k.next_multiple_of(K),
            g => g,
        },
        bits: if c.max == 1 { 2 } else { 4 },
    };
    let split = c.group > 0 && !(k.is_multiple_of(c.group) && c.group.is_multiple_of(K));
    // a sum must stay within 32 bits
    if split || f.part as f32 * TOP * f32::from(c.max) >= 2f32.powi(31) {
        return None;
    }
    let per = 8 / f.bits;
    let mut bytes = vec![0; n.div_ceil(N) * f.panel_bytes()];
    for (at, b) in bytes.iter_mut().enumerate() {
        let (panel, at) = (at / f.panel_bytes(), at % f.panel_bytes());
        let (vector, lane) = (at / 16, at % 16);
        for plane in 0..per {
            let row = panel * N + lane / 2;
            let col = (vector * per + plane) * 2 + lane % 2;
            let inside = row < n && col < k;
            let q = if inside { c.q[row * k + col] } else { 0 };
            *b |= ((q + c.max) as u8) << (plane * f.bits);
        }
    }
    let mut scales = vec![];
    for panel in 0..n.div_ceil(N) {
        for part in 0..f.parts() {
            scales.extend((panel * N..).take(N).map(|row| {
                let i = row * f.parts() + part;
                c.scales.get(i).map_or(0.0, |&s| half(s))
            }));
        }
    }
    let attrs = [f.write(), vec![c.max as u8, 0, 0, 0]].concat();
    Some(Panels {
        bytes,
        scales,
        attrs,
    })
}

/// Makes the op known to rlx.
pub(crate) fn register() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        register_op(Arc::new(Matmul));
        register_cpu_kernel(Arc::new(Matmul));
    });
}

struct Matmul;

impl OpExtension for Matmul {
    fn name(&self) -> &str {
        NAME
    }
    fn num_inputs(&self) -> usize {
        3
    }
    fn infer_shape(&self, inputs: &[&Shape], attrs: &[u8]) -> Shape {
        let n = Form::read(&attrs[..16]).map_or(0, |f| f.n);
        Shape::new(&[inputs[0].dim(0).unwrap_static(), n], DType::F32)
    }
}

impl CpuKernel for Matmul {
    fn name(&self) -> &str {
        NAME
    }

    fn execute(
        &self,
        inputs: &[CpuTensorRef<'_>],
        output: CpuTensorMut<'_>,
        attrs: &[u8],
    ) -> Result<(), String> {
        let [x, bytes, scales] = inputs else {
            return Err(format!("{} inputs", inputs.len()));
        };
        let (Some(f), Some(&max)) = (attrs.get(..16).and_then(Form::read), attrs.get(16)) else {
            return Err("attributes".into());
        };
        let (x, bytes) = (x.expect_f32("x")?, bytes.expect_u8("weights")?);
        let (scales, out) = (
            scales.expect_f32("scales")?,
            output.expect_f32_mut("output")?,
        );
        let panels = f.n.div_ceil(N);
        if !x.len().is_multiple_of(f.k)
            || out.len() != x.len() / f.k * f.n
            || bytes.len() != panels * f.panel_bytes()
            || scales.len() != panels * f.parts() * N
        {
            return Err("sizes do not agree".into());
        }
        product(x, bytes, scales, out, f, i16::from(max));
        Ok(())
    }
}

fn product(x: &[f32], bytes: &[u8], scales: &[f32], out: &mut [f32], f: Form, max: i16) {
    let (wide, m) = (f.wide(), x.len() / f.k);
    let mut q = vec![0i16; m * wide];
    let mut steps = vec![0f32; m];
    for ((x, q), step) in x.chunks(f.k).zip(q.chunks_mut(wide)).zip(&mut steps) {
        let top = x.iter().fold(0f32, |t, x| t.max(x.abs()));
        if top > 0.0 {
            *step = top / TOP;
            let by = TOP / top;
            for (q, x) in q.iter_mut().zip(x) {
                *q = (x * by).round_ties_even() as i16;
            }
        }
    }
    let mut w = vec![0i16; wide * N];
    for (p, bytes) in bytes.chunks(f.panel_bytes()).enumerate() {
        simd::unpack(bytes, f.bits, max, &mut w);
        let scales = &scales[p * f.parts() * N..][..f.parts() * N];
        let cols = N.min(f.n - p * N);
        for from in (0..m).step_by(M) {
            let rows = M.min(m - from);
            // a last tile with fewer rows computes one of them again
            let q: [&[i16]; M] = std::array::from_fn(|i| {
                let r = from + i.min(rows - 1);
                &q[r * wide..][..wide]
            });
            let mut sum = [[0f32; N]; M];
            for ((part, w), s) in w.chunks(f.part * N).enumerate().zip(scales.chunks(N)) {
                let n = w.len() / N;
                let q = q.map(|q| &q[part * f.part..][..n]);
                let t = simd::tile(q, w);
                for (sum, t) in sum.iter_mut().zip(t) {
                    for i in 0..N {
                        sum[i] += t[i] as f32 * s[i];
                    }
                }
            }
            for (r, sum) in sum.iter().enumerate().take(rows) {
                let o = &mut out[(from + r) * f.n + p * N..][..cols];
                for (o, s) in o.iter_mut().zip(sum) {
                    *o = s * steps[from + r];
                }
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod simd {
    use std::arch::wasm32::*;

    use super::{M, N};

    /// One panel's codes as 16-bit integers.
    pub fn unpack(bytes: &[u8], bits: usize, max: i16, out: &mut [i16]) {
        assert_eq!(out.len(), bytes.len() * 8 / bits);
        let (mask, max) = (u8x16_splat((1 << bits) - 1), i16x8_splat(max));
        let mut out = out.as_chunks_mut::<8>().0.iter_mut();
        for b in bytes.as_chunks::<16>().0 {
            // SAFETY: 16 bytes to read, 8 values to write; neither needs alignment.
            unsafe {
                let b = v128_load(b.as_ptr().cast());
                for plane in 0..8 / bits {
                    let c = v128_and(u8x16_shr(b, (plane * bits) as u32), mask);
                    for c in [i16x8_extend_low_u8x16(c), i16x8_extend_high_u8x16(c)] {
                        if let Some(o) = out.next() {
                            v128_store(o.as_mut_ptr().cast(), i16x8_sub(c, max));
                        }
                    }
                }
            }
        }
    }

    /// Four rows times a panel, or times a part of its inputs.
    #[inline]
    pub fn tile(q: [&[i16]; M], w: &[i16]) -> [[i32; N]; M] {
        let pairs = w.len() / 16;
        assert!(q.iter().all(|q| q.len() == 2 * pairs));
        let mut s = [[i32x4_splat(0); 2]; M];
        let mut out = [[0; N]; M];
        // SAFETY: `pairs` times 16 values of `w` and 2 of every row; 8 values of each output.
        unsafe {
            let w = w.as_ptr();
            for i in 0..pairs {
                let a = v128_load(w.add(16 * i).cast());
                let b = v128_load(w.add(16 * i + 8).cast());
                for r in 0..M {
                    let x = v128_load32_splat(q[r].as_ptr().add(2 * i).cast());
                    s[r][0] = i32x4_add(s[r][0], i32x4_dot_i16x8(x, a));
                    s[r][1] = i32x4_add(s[r][1], i32x4_dot_i16x8(x, b));
                }
            }
            for (o, s) in out.iter_mut().zip(s) {
                v128_store(o.as_mut_ptr().cast(), s[0]);
                v128_store(o.as_mut_ptr().add(4).cast(), s[1]);
            }
        }
        out
    }
}

/// The same with SSE2, which every x86-64 has.
#[cfg(target_arch = "x86_64")]
mod simd {
    use std::arch::x86_64::*;

    pub use super::plain::unpack;
    use super::{M, N};

    #[inline]
    pub fn tile(q: [&[i16]; M], w: &[i16]) -> [[i32; N]; M] {
        let pairs = w.len() / 16;
        assert!(q.iter().all(|q| q.len() == 2 * pairs));
        let mut out = [[0; N]; M];
        // SAFETY: `pairs` times 16 values of `w` and 2 of every row; 8 values of each output.
        unsafe {
            let mut s = [[_mm_setzero_si128(); 2]; M];
            let w = w.as_ptr();
            for i in 0..pairs {
                let a = _mm_loadu_si128(w.add(16 * i).cast());
                let b = _mm_loadu_si128(w.add(16 * i + 8).cast());
                for r in 0..M {
                    let x = q[r].as_ptr().add(2 * i).cast::<i32>();
                    let x = _mm_set1_epi32(x.read_unaligned());
                    s[r][0] = _mm_add_epi32(s[r][0], _mm_madd_epi16(x, a));
                    s[r][1] = _mm_add_epi32(s[r][1], _mm_madd_epi16(x, b));
                }
            }
            for (o, s) in out.iter_mut().zip(s) {
                _mm_storeu_si128(o.as_mut_ptr().cast(), s[0]);
                _mm_storeu_si128(o.as_mut_ptr().add(4).cast(), s[1]);
            }
        }
        out
    }
}

#[cfg(not(any(target_arch = "wasm32", target_arch = "x86_64")))]
use plain as simd;

/// The same without vectors.
#[cfg(any(test, not(target_arch = "wasm32")))]
mod plain {
    use super::{M, N};

    pub fn unpack(bytes: &[u8], bits: usize, max: i16, out: &mut [i16]) {
        assert_eq!(out.len(), bytes.len() * 8 / bits);
        let planes = out.as_chunks_mut::<16>().0.iter_mut();
        for (i, out) in planes.enumerate() {
            let (vector, plane) = (i / (8 / bits), i % (8 / bits));
            for (o, b) in out.iter_mut().zip(&bytes[vector * 16..][..16]) {
                *o = i16::from(b >> (plane * bits) & ((1 << bits) - 1)) - max;
            }
        }
    }

    #[cfg_attr(all(not(test), target_arch = "x86_64"), allow(dead_code))]
    pub fn tile(q: [&[i16]; M], w: &[i16]) -> [[i32; N]; M] {
        q.map(|q| {
            let mut s = [0; N];
            for (x, w) in q.as_chunks::<2>().0.iter().zip(w.as_chunks::<16>().0) {
                for (s, w) in s.iter_mut().zip(w.as_chunks::<2>().0) {
                    *s += i32::from(x[0]) * i32::from(w[0]) + i32::from(x[1]) * i32::from(w[1]);
                }
            }
            s
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn products_match_floats() {
        let mut seed = 1u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 8
        };
        for (n, k, group, max) in [
            (8, 16, 0, 1),
            (21, 45, 0, 1),
            (9, 128, 64, 1),
            (13, 45, 0, 3),
            (17, 192, 64, 7),
        ] {
            let q: Vec<i8> = (0..n * k)
                .map(|_| (next() % (2 * max as u32 + 1)) as i8 - max)
                .collect();
            let count = if group == 0 { n } else { n * k / group };
            let c = Codes {
                shape: vec![n, k],
                q,
                // 0.5 to 1
                scales: (0..count).map(|_| 0x3800 + next() as u16 % 1024).collect(),
                group,
                max,
            };
            let w = c.floats();
            let p = pack(&c, n, k).unwrap();
            let f = Form::read(&p.attrs[..16]).unwrap();
            for m in [1, 4, 7] {
                let mut x: Vec<f32> = (0..m * k).map(|_| next() as f32 / 1e6 - 8.0).collect();
                if m == 7 {
                    x[..k].fill(0.0);
                }
                let tile: [Vec<i16>; M] =
                    std::array::from_fn(|_| (0..16).map(|_| next() as i16).collect());
                let tile: [&[i16]; M] = std::array::from_fn(|i| &tile[i][..]);
                let codes: Vec<i16> = (0..16 * N).map(|_| (next() % 15) as i16 - 7).collect();
                assert_eq!(simd::tile(tile, &codes), plain::tile(tile, &codes));
                let mut out = vec![f32::NAN; m * n];
                product(&x, &p.bytes, &p.scales, &mut out, f, i16::from(max));
                for (r, x) in x.chunks(k).enumerate() {
                    for (j, w) in w.chunks(k).enumerate() {
                        let want: f32 = x.iter().zip(w).map(|(a, b)| a * b).sum();
                        let got = out[r * n + j];
                        // half a step of the activations for every input
                        let slack = k as f32 * f32::from(max) * 9.0 / TOP;
                        assert!((got - want).abs() <= slack, "{n} {k} {m}: {got} {want}");
                    }
                }
            }
        }
        let c = Codes {
            shape: vec![2, 6],
            q: vec![0; 12],
            scales: vec![0; 3],
            group: 4,
            max: 1,
        };
        assert!(pack(&c, 2, 6).is_none());
    }
}
