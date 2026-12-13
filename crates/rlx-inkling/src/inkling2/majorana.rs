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

//! Majorana 1 (`SyzygyResearch/Majorana-1`): Inkling-2-Mini's text weights at
//! 1.716 bits per weight (`inkling_packed_v1`), decoded into the stock
//! checkpoint layout this crate already runs.
//!
//! The format is a trellis code (QTIP-style): each 16 × 16 tile of a matrix is
//! a bit stream read as overlapping 16-bit states, each state indexes a
//! codebook of 1 or 4 values, the tile's values are scaled by a per-"wave"
//! gain (tiles along an anti-diagonal share one), and incoherence processing is
//! undone — a randomized Hadamard transform with stored ±1 signs on both sides
//! (radix 2, 12 or 20 blocks) and a matrix scale. The token embedding adds an
//! orthonormal DCT over 9 blocks; the head is stored row-sorted with per-row
//! scales; small parts are MXFP8, FP4 or 8-bit. This module transcribes
//! `decode.py materialize` (read as a specification) and writes what it writes:
//! experts re-quantized to MXFP8, everything else BF16.

use anyhow::{Result, anyhow, bail};

/// Tile edge of the trellis code.
pub const TILE: usize = 16;

// ── rotations ───────────────────────────────────────────────────────────────

/// `kron(C, A) + kron(I, B)` with `A = [[1, 1], [1, −1]]`, `B = [[1, −1], [−1, −1]]`:
/// the Paley construction both Hadamard sizes share.
fn paley(c: &[Vec<f64>]) -> Vec<f32> {
    let n = c.len();
    let a = [[1.0, 1.0], [1.0, -1.0]];
    let b = [[1.0, -1.0], [-1.0, -1.0]];
    let size = 2 * n;
    let mut h = vec![0f32; size * size];
    for i in 0..n {
        for j in 0..n {
            for (p, (ar, br)) in a.iter().zip(&b).enumerate() {
                for q in 0..2 {
                    let mut v = c[i][j] * ar[q];
                    if i == j {
                        v += br[q];
                    }
                    h[(2 * i + p) * size + 2 * j + q] = v as f32;
                }
            }
        }
    }
    h
}

/// The 12 × 12 Hadamard matrix (Paley, from the quadratic residues mod 5).
pub fn hadamard_12() -> Vec<f32> {
    let chi = |d: i64| match d.rem_euclid(5) {
        0 => 0.0,
        1 | 4 => 1.0,
        _ => -1.0,
    };
    let mut c = vec![vec![0f64; 6]; 6];
    for k in 1..6 {
        c[0][k] = 1.0;
        c[k][0] = 1.0;
    }
    for i in 0..5 {
        for j in 0..5 {
            c[i + 1][j + 1] = chi(i as i64 - j as i64);
        }
    }
    paley(&c)
}

/// The 20 × 20 Hadamard matrix (Paley, from the squares of GF(9)).
pub fn hadamard_20() -> Vec<f32> {
    let els: Vec<(i64, i64)> = (0..3).flat_map(|a| (0..3).map(move |b| (a, b))).collect();
    let mul = |u: (i64, i64), v: (i64, i64)| {
        (
            (u.0 * v.0 - u.1 * v.1).rem_euclid(3),
            (u.0 * v.1 + u.1 * v.0).rem_euclid(3),
        )
    };
    let squares: std::collections::HashSet<(i64, i64)> = els
        .iter()
        .filter(|&&e| e != (0, 0))
        .map(|&e| mul(e, e))
        .collect();
    let mut c = vec![vec![0f64; 10]; 10];
    for k in 1..10 {
        c[0][k] = 1.0;
        c[k][0] = 1.0;
    }
    for i in 0..9 {
        for j in 0..9 {
            if i != j {
                let d = (
                    (els[i].0 - els[j].0).rem_euclid(3),
                    (els[i].1 - els[j].1).rem_euclid(3),
                );
                c[i + 1][j + 1] = if squares.contains(&d) { 1.0 } else { -1.0 };
            }
        }
    }
    paley(&c)
}

/// The orthonormal fast Walsh–Hadamard transform over the last axis of `x`
/// (rows of `n`), in place. `n` is a power of two, or 12 or 20 times one (a
/// dense 12 / 20 Hadamard across blocks of the power-of-two transform).
pub fn fwht(x: &mut [f32], n: usize) -> Result<()> {
    if n == 0 || !x.len().is_multiple_of(n) {
        bail!("fwht: {} values are not rows of {n}", x.len());
    }
    if n.is_power_of_two() {
        for row in x.chunks_exact_mut(n) {
            let mut h = 1;
            while h < n {
                for blk in row.chunks_exact_mut(2 * h) {
                    let (lo, hi) = blk.split_at_mut(h);
                    for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
                        let (u, v) = (*a, *b);
                        *a = u + v;
                        *b = u - v;
                    }
                }
                h *= 2;
            }
            let s = 1.0 / (n as f32).sqrt();
            row.iter_mut().for_each(|v| *v *= s);
        }
        return Ok(());
    }
    let radix = if n.is_multiple_of(12) && (n / 12).is_power_of_two() {
        12
    } else if n.is_multiple_of(20) && (n / 20).is_power_of_two() {
        20
    } else {
        bail!("fwht: {n} is not 2^k, 12·2^k or 20·2^k");
    };
    let m = n / radix;
    if m > 1 {
        fwht(x, m)?;
    }
    let h = if radix == 12 {
        hadamard_12()
    } else {
        hadamard_20()
    };
    let s = 1.0 / (radix as f32).sqrt();
    let mut tmp = vec![0f32; n];
    for row in x.chunks_exact_mut(n) {
        for a in 0..radix {
            for b in 0..m {
                let mut acc = 0f32;
                for c in 0..radix {
                    acc += h[a * radix + c] * row[c * m + b];
                }
                tmp[a * m + b] = acc * s;
            }
        }
        row.copy_from_slice(&tmp);
    }
    Ok(())
}

/// `decode.py`'s `_rot_inv`: [`fwht`] over the whole row (`block` 0 or `n`)
/// or over each `block`.
pub fn rot_inv(x: &mut [f32], n: usize, block: usize) -> Result<()> {
    if block == 0 || block == n {
        fwht(x, n)
    } else {
        fwht(x, block)
    }
}

/// The orthonormal DCT-II matrix of size 9 (`D[k][n]`).
pub fn dct9() -> Vec<f32> {
    let n = 9usize;
    let mut d = vec![0f32; n * n];
    for k in 0..n {
        let s = if k == 0 {
            (1.0 / n as f64).sqrt()
        } else {
            (2.0 / n as f64).sqrt()
        };
        for i in 0..n {
            d[k * n + i] =
                ((std::f64::consts::PI * k as f64 * (i as f64 + 0.5) / n as f64).cos() * s) as f32;
        }
    }
    d
}

/// ±1 from packed bits, most significant bit of each byte first
/// (`np.unpackbits`): 1 → +1, 0 → −1.
pub fn unpack_signs(bits: &[u8], dim: usize) -> Result<Vec<f32>> {
    if bits.len() * 8 < dim {
        bail!("{} sign bytes cannot hold {dim} signs", bits.len());
    }
    Ok((0..dim)
        .map(|i| {
            if (bits[i / 8] >> (7 - i % 8)) & 1 == 1 {
                1.0
            } else {
                -1.0
            }
        })
        .collect())
}

// ── codebooks ──────────────────────────────────────────────────────────────

/// `E2M5`: sign, 2 exponent bits, 5 mantissa bits (subnormal at exponent 0),
/// divided by 2.
pub fn decode_e2m5(code: u8) -> f32 {
    let mag = (code & 0x7f) as i32;
    let (e, m) = (mag >> 5, (mag & 31) as f64);
    let v = if e == 0 {
        m / 32.0
    } else {
        (1.0 + m / 32.0) * 2f64.powi(e - 1)
    };
    let v = if code & 0x80 != 0 { -v } else { v };
    (v / 2.0) as f32
}

/// Multiplier pairs of the computed scalar codebooks, per bit rate.
const S1_COEFFS: [(u64, u64); 4] = [
    (0x9097, 0x97AE),
    (0x7AE6, 0xC8B3),
    (0x7474, 0xAB1D),
    (0x6A78, 0x85CF),
];

/// The scalar codebook of rate `k` (1..=4 bits): state → `t[x0 + x1]`, two
/// 6-bit hashes of the state into a symmetric table built from the stored
/// half `t_lo` (64 E2M5 codes).
pub fn v1_lut(t_lo: &[u8], k: usize) -> Result<Vec<f32>> {
    if !(1..=4).contains(&k) {
        bail!("v1 codebook rate {k} is not 1..=4");
    }
    let lo: Vec<f32> = t_lo.iter().map(|&c| decode_e2m5(c)).collect();
    let mut full = lo.clone();
    full.extend(lo[..lo.len() - 1].iter().rev().map(|v| -v));
    let (a0, a1) = S1_COEFFS[k - 1];
    (0..1u64 << 16)
        .map(|q| {
            let i = ((((q * a0) & 0xffff) >> 10) + (((q * a1) & 0xffff) >> 10)) as usize;
            full.get(i)
                .copied()
                .ok_or_else(|| anyhow!("v1 codebook of {} entries has no {i}", full.len()))
        })
        .collect()
}

/// The 4-wide computed codebook (`v4cc.t256`): state `s` →
/// `t[(x1>>16)&255], t[x1>>24], t[(x2>>16)&255], t[x2>>24]` with
/// `x1 = s·0x9E3779B1`, `x2 = s·0x85EBCA6B` mod 2^32. `t256` is f16 values.
pub fn v4cc_lut(t256: &[f32]) -> Result<Vec<f32>> {
    if t256.len() != 256 {
        bail!("v4cc.t256 has {} entries, expected 256", t256.len());
    }
    let mut out = Vec::with_capacity(4 << 16);
    for s in 0..1u32 << 16 {
        let x1 = s.wrapping_mul(0x9E37_79B1);
        let x2 = s.wrapping_mul(0x85EB_CA6B);
        for i in [(x1 >> 16) & 255, x1 >> 24, (x2 >> 16) & 255, x2 >> 24] {
            out.push(t256[i as usize]);
        }
    }
    Ok(out)
}

// ── the trellis ────────────────────────────────────────────────────────────

/// `steps` overlapping 16-bit states from one stream of 16-bit words (most
/// significant bit first): state `i` is bits `i·t .. i·t + 16` of the stream
/// (`t` = bits per step), the stream wrapping around at its end.
pub fn unpack_states(words: &[u16], steps: usize, bits_per_step: usize) -> Result<Vec<u16>> {
    let stream = steps * bits_per_step;
    if words.len() * 16 < stream || bits_per_step == 0 || bits_per_step > 16 {
        bail!(
            "{} words cannot hold {steps} steps of {bits_per_step} bits",
            words.len()
        );
    }
    if !stream.is_multiple_of(16) {
        // Not whole words: the wrap is mid-word, take it bit by bit.
        let bit = |i: usize| -> u16 {
            let i = i % stream;
            (words[i / 16] >> (15 - i % 16)) & 1
        };
        return Ok((0..steps)
            .map(|s| (0..16).fold(0u16, |acc, b| (acc << 1) | bit(s * bits_per_step + b)))
            .collect());
    }
    // Whole words: a 16-bit window is two adjacent words (wrapping) shifted.
    let n = stream / 16;
    Ok((0..steps)
        .map(|s| {
            let o = s * bits_per_step;
            let (w, b) = (o / 16, o % 16);
            let pair = ((words[w % n] as u32) << 16) | words[(w + 1) % n] as u32;
            (pair >> (16 - b)) as u16
        })
        .collect())
}

/// Bits per trellis step for `bits_per_weight` at `vector_size` weights per
/// state.
pub fn step_bits(bits_per_weight: f64, vector_size: usize) -> usize {
    (bits_per_weight * vector_size as f64).round() as usize
}

/// The wave of each `(row block, column block)`: anti-diagonals, numbered from
/// the top right, with the wave that starts at the last row block's top-right
/// tile counted twice (`decode.py`'s `_wave_map` inserts a duplicate there).
pub fn wave_map(row_blocks: usize, col_blocks: usize) -> Vec<usize> {
    let mut starts: Vec<(usize, usize)> =
        (0..row_blocks).rev().map(|r| (r, col_blocks - 1)).collect();
    starts.extend((0..col_blocks.saturating_sub(1)).rev().map(|c| (0, c)));
    let mut waves: Vec<Vec<(usize, usize)>> = starts
        .into_iter()
        .map(|(sr, sc)| {
            let mut pos = Vec::new();
            let (mut r, mut c) = (sr as isize, sc as isize);
            while (r as usize) < row_blocks && c >= 0 {
                pos.push((r as usize, c as usize));
                r += 1;
                c -= 1;
            }
            pos
        })
        .collect();
    let dup = waves[row_blocks - 1].clone();
    waves.insert(row_blocks, dup);
    let mut idx = vec![0usize; row_blocks * col_blocks];
    for (w, wave) in waves.iter().enumerate() {
        for &(r, c) in wave {
            idx[r * col_blocks + c] = w;
        }
    }
    idx
}

/// `f32` → `f16` → `f32` (round to nearest even).
pub fn round_f16(v: f32) -> f32 {
    half::f16::from_f32(v).to_f32()
}

/// One matrix of the trellis code, as `decode.py`'s `_decode_batch` reads it.
pub struct Trellis<'a> {
    /// `[tiles][words]` 16-bit words, tiles row-major over the block grid.
    pub words: &'a [u16],
    /// One gain per wave (rounded through f16).
    pub wave_gamma: &'a [f32],
    pub wscale: f32,
    pub su_bits: &'a [u8],
    pub sv_bits: &'a [u8],
}

/// Geometry and codebook of a trellis-coded matrix.
pub struct TrellisShape<'a> {
    pub rows: usize,
    pub cols: usize,
    pub bits_per_weight: f64,
    pub vector_size: usize,
    pub rot_in: usize,
    pub rot_out: usize,
    /// `[1 << 16][vector_size]`.
    pub lut: &'a [f32],
    /// The scales are applied after the rotations, rounded through f16
    /// (`output_scale_fp16`).
    pub fp16_scales: bool,
}

/// Decode one matrix to row-major f32 `[rows, cols]`.
pub fn decode_trellis(t: &Trellis, s: &TrellisShape) -> Result<Vec<f32>> {
    let (m, n, v) = (s.rows, s.cols, s.vector_size);
    if !m.is_multiple_of(TILE) || !n.is_multiple_of(TILE) || !TILE.is_multiple_of(v) {
        bail!("trellis: {m} × {n} is not whole {TILE}-tiles of {v}-vectors");
    }
    let (rb, cb) = (m / TILE, n / TILE);
    let steps = TILE * TILE / v;
    let tbits = step_bits(s.bits_per_weight, v);
    let per_tile = t.words.len() / (rb * cb);
    if per_tile * rb * cb != t.words.len() {
        bail!("trellis: {} words are not {} tiles", t.words.len(), rb * cb);
    }
    let gmap = wave_map(rb, cb);
    let mut w = vec![0f32; m * n];
    for bi in 0..rb {
        for bj in 0..cb {
            let tile = bi * cb + bj;
            let states = unpack_states(
                &t.words[tile * per_tile..(tile + 1) * per_tile],
                steps,
                tbits,
            )?;
            let g = round_f16(
                *t.wave_gamma
                    .get(gmap[tile])
                    .ok_or_else(|| anyhow!("trellis: no gain for wave {}", gmap[tile]))?,
            );
            for tr in 0..TILE {
                for tc in 0..TILE / v {
                    let st = states[tr * (TILE / v) + tc] as usize;
                    for k in 0..v {
                        w[(bi * TILE + tr) * n + bj * TILE + tc * v + k] = s.lut[st * v + k] * g;
                    }
                }
            }
        }
    }
    let su = unpack_signs(t.su_bits, n)?;
    let sv = unpack_signs(t.sv_bits, m)?;
    if s.fp16_scales {
        rot_inv(&mut w, n, s.rot_in)?;
        for row in w.chunks_exact_mut(n) {
            row.iter_mut()
                .zip(&su)
                .for_each(|(x, s)| *x *= round_f16(*s));
        }
    } else {
        w.iter_mut().for_each(|x| *x *= t.wscale);
        rot_inv(&mut w, n, s.rot_in)?;
        for row in w.chunks_exact_mut(n) {
            row.iter_mut().zip(&su).for_each(|(x, s)| *x *= s);
        }
    }
    // The output side runs along columns: transpose, rotate, scale, back.
    let mut t2 = transpose(&w, m, n);
    rot_inv(&mut t2, m, s.rot_out)?;
    for col in t2.chunks_exact_mut(m) {
        for (x, sv) in col.iter_mut().zip(&sv) {
            *x *= if s.fp16_scales {
                round_f16(sv * t.wscale)
            } else {
                *sv
            };
        }
    }
    Ok(transpose(&t2, n, m))
}

pub fn transpose(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut t = vec![0f32; x.len()];
    for r in 0..rows {
        for c in 0..cols {
            t[c * rows + r] = x[r * cols + c];
        }
    }
    t
}

// ── small formats ──────────────────────────────────────────────────────────

const FP4_LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// E2M1 FP4 codes (low nibble first), one E4M3 scale per 16 values and a
/// per-matrix `amax / 2688`.
pub fn dequant_fp4(
    codes: &[u8],
    scales: &[u8],
    amax: f32,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    if codes.len() * 2 != rows * cols || scales.len() * 16 != rows * cols {
        bail!(
            "fp4: {} codes / {} scales do not fill {rows} × {cols}",
            codes.len(),
            scales.len()
        );
    }
    let g = amax / 2688.0;
    Ok((0..rows * cols)
        .map(|i| {
            let nib = if i.is_multiple_of(2) {
                codes[i / 2] & 0x0f
            } else {
                codes[i / 2] >> 4
            };
            let mag = FP4_LUT[(nib & 7) as usize];
            let v = if nib & 8 != 0 { -mag } else { mag };
            v * rlx_ir::nvfp4::fp8_e4m3_scale_to_f32(scales[i / 16]) * g
        })
        .collect())
}

/// `f32` → E4M3FN byte, round to nearest even, saturating at ±448 (what
/// `torch.Tensor.to(torch.float8_e4m3fn)` gives after `decode.py`'s clamp).
/// Exponent and mantissa are read from the f32 bits: this runs once per
/// expert weight, 25 billion times for the whole model.
pub fn f32_to_e4m3(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80 } else { 0 };
    if x.is_nan() {
        return sign | 0x7f;
    }
    let a = x.abs().min(448.0);
    if a < 1.0 / 64.0 {
        // Subnormals: multiples of 2^-9 (a round to 8 is the smallest normal).
        return sign | (a * 512.0).round_ties_even() as u8;
    }
    let bits = a.to_bits();
    let mut e = ((bits >> 23) & 0xff) as i32 - 127;
    let frac = bits & 0x7f_ffff;
    let (mut m, rem, half) = (frac >> 20, frac & 0xf_ffff, 0x8_0000);
    if rem > half || (rem == half && m & 1 == 1) {
        m += 1;
    }
    if m == 8 {
        m = 0;
        e += 1;
    }
    sign | (((e + 7) << 3) as u32 | m).min(0x7e) as u8
}

/// E4M3FN byte → f32.
pub fn e4m3_to_f32(b: u8) -> f32 {
    let mag = b & 0x7f;
    let (e, m) = ((mag >> 3) as i32, (mag & 7) as f32);
    let v = if e == 0 {
        m / 8.0 * 2f32.powi(-6)
    } else {
        (1.0 + m / 8.0) * 2f32.powi(e - 7)
    };
    if b & 0x80 != 0 { -v } else { v }
}

/// MXFP8 (E4M3 values, one UE8M0 exponent per 32): `decode.py`'s
/// `_mxfp8_quant` — exponent `ceil(log2(amax / 448))`, clamped to ±127.
pub fn mxfp8_quant(w: &[f32]) -> Result<(Vec<u8>, Vec<u8>)> {
    if !w.len().is_multiple_of(32) {
        bail!("mxfp8: {} values are not blocks of 32", w.len());
    }
    let mut v = Vec::with_capacity(w.len());
    let mut s = Vec::with_capacity(w.len() / 32);
    for blk in w.as_chunks::<32>().0 {
        let amax = blk
            .iter()
            .fold(0f32, |a, x| a.max(x.abs()))
            .max(2f32.powi(-120));
        let e = (amax / 448.0).log2().ceil().clamp(-127.0, 127.0);
        let scale = 2f32.powf(e);
        v.extend(
            blk.iter()
                .map(|x| f32_to_e4m3((x / scale).clamp(-448.0, 448.0))),
        );
        s.push((e as i32 + 127) as u8);
    }
    Ok((v, s))
}

/// MXFP8 → f32 (`v · 2^(s − 127)`, blocks of 32).
pub fn mxfp8_dequant(v: &[u8], s: &[u8]) -> Result<Vec<f32>> {
    if v.len() != s.len() * 32 {
        bail!("mxfp8: {} values for {} scales", v.len(), s.len());
    }
    Ok(v.iter()
        .enumerate()
        .map(|(i, &b)| e4m3_to_f32(b) * 2f32.powi(s[i / 32] as i32 - 127))
        .collect())
}

/// `lo + q/255 · (hi − lo)`, or `lo` where the span is below 1e-12.
pub fn dequant_u8(q: u8, lo: f32, hi: f32) -> f32 {
    let span = hi - lo;
    if span < 1e-12 {
        lo
    } else {
        lo + (q as f32 / 255.0) * span
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn orthogonal(h: &[f32], n: usize) {
        for i in 0..n {
            for j in 0..n {
                let d: f32 = (0..n).map(|k| h[i * n + k] * h[j * n + k]).sum();
                assert_eq!(d, if i == j { n as f32 } else { 0.0 }, "({i}, {j})");
            }
        }
    }

    #[test]
    fn both_hadamards_are_hadamard() {
        orthogonal(&hadamard_12(), 12);
        orthogonal(&hadamard_20(), 20);
        assert!(
            hadamard_12()
                .iter()
                .chain(&hadamard_20())
                .all(|v| v.abs() == 1.0)
        );
    }

    /// The transform is orthonormal, so applying it keeps the norm, for every
    /// radix it supports (2304 = 9 · 256 is not one; 1152 = 72·16 neither,
    /// but 768 = 12 · 64 and 1280 = 20 · 64 are).
    #[test]
    fn fwht_is_orthonormal() {
        for n in [16, 256, 768, 1280] {
            let x: Vec<f32> = (0..n).map(|i| ((i * 37 % 11) as f32) - 5.0).collect();
            let mut y = x.clone();
            fwht(&mut y, n).unwrap();
            let nx: f32 = x.iter().map(|v| v * v).sum();
            let ny: f32 = y.iter().map(|v| v * v).sum();
            assert!((nx - ny).abs() < 1e-3 * nx, "n = {n}");
        }
        assert!(fwht(&mut [0.0; 9], 9).is_err());
    }

    #[test]
    fn dct9_is_orthonormal() {
        let d = dct9();
        for i in 0..9 {
            for j in 0..9 {
                let v: f32 = (0..9).map(|k| d[i * 9 + k] * d[j * 9 + k]).sum();
                assert!((v - if i == j { 1.0 } else { 0.0 }).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn signs_are_msb_first() {
        assert_eq!(
            unpack_signs(&[0b1000_0001], 8).unwrap(),
            vec![1., -1., -1., -1., -1., -1., -1., 1.]
        );
    }

    #[test]
    fn e2m5_values() {
        assert_eq!(decode_e2m5(0), 0.0);
        assert_eq!(decode_e2m5(0b0010_0000), 0.5); // e=1, m=0: 1 / 2
        assert_eq!(decode_e2m5(0b0110_0000), 2.0); // e=3, m=0: 4 / 2
        assert_eq!(decode_e2m5(0b1000_0001), -1.0 / 64.0); // subnormal 1/32, negated, halved
    }

    /// The two-word window equals reading the stream bit by bit.
    #[test]
    fn window_reads_match_bit_reads() {
        let mut x = 0x1234_5678u32;
        let words: Vec<u16> = (0..64)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                x as u16
            })
            .collect();
        for (steps, bits) in [(256, 4), (256, 2), (64, 16), (256, 1), (128, 8)] {
            let n = steps * bits / 16;
            let fast = unpack_states(&words[..n], steps, bits).unwrap();
            let slow: Vec<u16> = (0..steps)
                .map(|s| {
                    (0..16).fold(0u16, |acc, b| {
                        let i = (s * bits + b) % (steps * bits);
                        (acc << 1) | ((words[i / 16] >> (15 - i % 16)) & 1)
                    })
                })
                .collect();
            assert_eq!(fast, slow, "{steps} steps of {bits} bits");
        }
    }

    #[test]
    fn states_overlap_and_wrap() {
        // 2 steps of 8 bits over one 16-bit word: state 0 = the word, state 1
        // = its low byte then its high byte (the stream wraps).
        let s = unpack_states(&[0xABCD], 2, 8).unwrap();
        assert_eq!(s, vec![0xABCD, 0xCDAB]);
    }

    /// Tiles on one anti-diagonal share a wave. The duplicate inserted after
    /// the last row block's wave takes over its tiles, so that wave's gain is
    /// never read: starts (1,2) → 0, (0,2) → 1, its copy → 2, (0,1) → 3,
    /// (0,0) → 4.
    #[test]
    fn waves_follow_anti_diagonals() {
        assert_eq!(wave_map(2, 3), vec![4, 3, 2, 3, 2, 0]);
    }

    #[test]
    fn e4m3_round_trips_every_code() {
        for b in 0u8..=0xfe {
            if b & 0x7f == 0x7f {
                continue;
            }
            let v = e4m3_to_f32(b);
            let back = f32_to_e4m3(v);
            assert_eq!(e4m3_to_f32(back), v, "{b:#x}");
        }
        assert_eq!(f32_to_e4m3(1000.0), 0x7e);
        assert_eq!(e4m3_to_f32(0x7e), 448.0);
        // Ties go to the even mantissa: 1.0625 is halfway between 1.0 and 1.125.
        assert_eq!(e4m3_to_f32(f32_to_e4m3(1.0625)), 1.0);
        assert_eq!(e4m3_to_f32(f32_to_e4m3(1.1875)), 1.25);
    }

    /// The arithmetic definition the bit-level encoder replaces.
    fn e4m3_reference(x: f32) -> u8 {
        let sign = if x.is_sign_negative() { 0x80 } else { 0 };
        let a = x.abs().min(448.0);
        let code = if a < 2f32.powi(-6) {
            (a * 512.0).round_ties_even() as u8
        } else {
            let e = a.log2().floor() as i32;
            let e = if 2f32.powi(e) > a { e - 1 } else { e };
            let mut m = ((a / 2f32.powi(e) - 1.0) * 8.0).round_ties_even() as i32;
            let mut e = e;
            if m == 8 {
                m = 0;
                e += 1;
            }
            (((e + 7) << 3) | m).min(0x7e) as u8
        };
        sign | code
    }

    #[test]
    fn bit_encoder_matches_the_definition() {
        let mut x = 0x9e37_79b9u32;
        for _ in 0..2_000_000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            // Magnitudes from 2^-12 to 2^10, both signs, plus every tie.
            let v = f32::from_bits((x & 0x807f_ffff) | ((115 + (x >> 24) % 23) << 23));
            assert_eq!(f32_to_e4m3(v), e4m3_reference(v), "{v:e}");
        }
        for b in 0u8..0x7e {
            let mid = (e4m3_to_f32(b) + e4m3_to_f32(b + 1)) / 2.0;
            assert_eq!(f32_to_e4m3(mid), e4m3_reference(mid), "tie above {b:#x}");
        }
    }

    #[test]
    fn mxfp8_round_trips_within_a_step() {
        let w: Vec<f32> = (0..64).map(|i| ((i as f32) - 31.5) * 0.37).collect();
        let (v, s) = mxfp8_quant(&w).unwrap();
        let back = mxfp8_dequant(&v, &s).unwrap();
        for (a, b) in w.iter().zip(&back) {
            assert!((a - b).abs() <= a.abs() / 16.0 + 1e-6, "{a} vs {b}");
        }
    }
}

// ── the checkpoint ─────────────────────────────────────────────────────────

use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use std::collections::BTreeMap;
use std::path::Path;

const NLAYERS: usize = 24;
const NEXP: usize = 128;
const HIDDEN: usize = 2304;
const INTER: usize = 1152;
const VOCAB: usize = 201_024;
const VOCAB_ACTIVE: usize = 200_058;
const CHAT_START: usize = 200_000;

/// One packed `.safetensors` file held in memory.
struct Packed {
    bytes: Vec<u8>,
}

impl Packed {
    fn open(path: &Path) -> Result<Self> {
        Ok(Self {
            bytes: std::fs::read(path).map_err(|e| anyhow!("reading {}: {e}", path.display()))?,
        })
    }

    fn st(&self) -> Result<SafeTensors<'_>> {
        SafeTensors::deserialize(&self.bytes).map_err(|e| anyhow!("{e}"))
    }

    fn meta(&self, key: &str) -> Result<String> {
        let (_, m) = SafeTensors::read_metadata(&self.bytes).map_err(|e| anyhow!("{e}"))?;
        m.metadata()
            .as_ref()
            .and_then(|m| m.get(key).cloned())
            .ok_or_else(|| anyhow!("no `{key}` in the file's metadata"))
    }

    fn raw(&self, name: &str) -> Result<(Dtype, Vec<usize>, Vec<u8>)> {
        let st = self.st()?;
        let t = st.tensor(name).map_err(|e| anyhow!("{name}: {e}"))?;
        Ok((t.dtype(), t.shape().to_vec(), t.data().to_vec()))
    }

    fn u16s(&self, name: &str) -> Result<(Vec<usize>, Vec<u16>)> {
        let (d, s, b) = self.raw(name)?;
        if !matches!(d, Dtype::I16 | Dtype::U16) {
            bail!("{name}: {d:?}, expected 16-bit words");
        }
        Ok((
            s,
            b.as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect(),
        ))
    }

    fn u8s(&self, name: &str) -> Result<(Vec<usize>, Vec<u8>)> {
        let (d, s, b) = self.raw(name)?;
        if !matches!(d, Dtype::U8 | Dtype::F8_E4M3) {
            bail!("{name}: {d:?}, expected bytes");
        }
        Ok((s, b))
    }

    /// Any float or integer tensor as f32.
    fn f32s(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let (d, s, b) = self.raw(name)?;
        let v = match d {
            Dtype::F32 => b
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            Dtype::F16 => b
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::f16::from_le_bytes(*c).to_f32())
                .collect(),
            Dtype::BF16 => b
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::bf16::from_le_bytes(*c).to_f32())
                .collect(),
            Dtype::U8 => b.iter().map(|&x| x as f32).collect(),
            Dtype::I32 => b
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c) as f32)
                .collect(),
            Dtype::I64 => b
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c) as f32)
                .collect(),
            other => bail!("{name}: {other:?} is not read as f32"),
        };
        Ok((s, v))
    }

    fn ints(&self, name: &str) -> Result<Vec<usize>> {
        let (d, _, b) = self.raw(name)?;
        Ok(match d {
            Dtype::U8 => b.iter().map(|&x| x as usize).collect(),
            Dtype::I32 => b
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c) as usize)
                .collect(),
            Dtype::I64 => b
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c) as usize)
                .collect(),
            other => bail!("{name}: {other:?} is not an index"),
        })
    }
}

/// The codebooks of `packed/experts/codebook.safetensors`.
struct Codebooks {
    /// The 4-wide table every `v4_*` rate shares.
    v4: Vec<f32>,
    /// Expert scalar tables, rates 1..=4 bits.
    v1e: [Vec<f32>; 4],
    /// Non-expert scalar tables, rates 1..=4 bits.
    v1s: [Vec<f32>; 4],
}

impl Codebooks {
    fn open(path: &Path) -> Result<Self> {
        let p = Packed::open(path)?;
        let kind = p.meta("v4_kind").unwrap_or_default();
        if !kind.starts_with("cc") {
            bail!("majorana: codebook kind {kind:?} is not the computed 4-wide one");
        }
        let (_, t256) = p.f32s("v4cc.t256")?;
        let v1 = |tag: &str, k: usize| -> Result<Vec<f32>> {
            v1_lut(&p.u8s(&format!("v1.{tag}.k{k}"))?.1, k)
        };
        Ok(Self {
            v4: v4cc_lut(&t256)?,
            v1e: [v1("e", 1)?, v1("e", 2)?, v1("e", 3)?, v1("e", 4)?],
            v1s: [v1("s", 1)?, v1("s", 2)?, v1("s", 3)?, v1("s", 4)?],
        })
    }

    /// `(lut, bits per weight, vector size)` of an expert rate code.
    fn expert(&self, code: &str) -> Result<(&[f32], f64, usize)> {
        if let Some(r) = code.strip_prefix("v4_") {
            let bpw = r.parse::<f64>().map_err(|_| anyhow!("rate {code}"))? / 100.0;
            return Ok((&self.v4, bpw, 4));
        }
        if let Some(r) = code.strip_prefix("v1_") {
            let k = r.parse::<usize>().map_err(|_| anyhow!("rate {code}"))? / 100;
            if (1..=4).contains(&k) {
                return Ok((&self.v1e[k - 1], k as f64, 1));
            }
        }
        bail!("majorana: unknown rate code {code}")
    }
}

/// Rows `i` of a `[batch, …]` tensor, as a slice.
fn row<T>(v: &[T], batch: usize, i: usize) -> &[T] {
    let n = v.len() / batch;
    &v[i * n..(i + 1) * n]
}

/// The tensors of one group (or entry) of trellis matrices, loaded once.
struct Group {
    batch: usize,
    words: Vec<u16>,
    gamma: Vec<f32>,
    wscale: Vec<f32>,
    su: Vec<u8>,
    sv: Vec<u8>,
}

impl Group {
    fn load(p: &Packed, pfx: &str) -> Result<Self> {
        let (ts, words) = p.u16s(&format!("{pfx}.trellis"))?;
        Ok(Self {
            batch: ts[0],
            words,
            gamma: p.f32s(&format!("{pfx}.wave_gamma"))?.1,
            wscale: p.f32s(&format!("{pfx}.wscale"))?.1,
            su: p.u8s(&format!("{pfx}.su_bits"))?.1,
            sv: p.u8s(&format!("{pfx}.sv_bits"))?.1,
        })
    }

    /// Matrix `i`.
    fn decode(&self, i: usize, shape: &TrellisShape) -> Result<Vec<f32>> {
        let b = self.batch;
        decode_trellis(
            &Trellis {
                words: row(&self.words, b, i),
                wave_gamma: row(&self.gamma, b, i),
                wscale: self.wscale[i],
                su_bits: row(&self.su, b, i),
                sv_bits: row(&self.sv, b, i),
            },
            shape,
        )
    }

    /// Every matrix, decoded across the machine's cores.
    fn decode_all(&self, shape: &TrellisShape) -> Result<Vec<Vec<f32>>> {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let per = self.batch.div_ceil(threads).max(1);
        let mut out: Vec<Option<Result<Vec<f32>>>> = (0..self.batch).map(|_| None).collect();
        std::thread::scope(|sc| {
            for (t, chunk) in out.chunks_mut(per).enumerate() {
                sc.spawn(move || {
                    for (j, slot) in chunk.iter_mut().enumerate() {
                        *slot = Some(self.decode(t * per + j, shape));
                    }
                });
            }
        });
        out.into_iter()
            .map(|r| r.expect("every slot decoded"))
            .collect()
    }
}

/// A tensor of the output checkpoint.
struct Out {
    dtype: Dtype,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn bf16_out(v: &[f32], shape: Vec<usize>) -> Out {
    Out {
        dtype: Dtype::BF16,
        shape,
        bytes: v
            .iter()
            .flat_map(|&x| half::bf16::from_f32(x).to_le_bytes())
            .collect(),
    }
}

fn round_bf16(v: f32) -> f32 {
    half::bf16::from_f32(v).to_f32()
}

/// One decoder layer's experts: `w13` (gate and up rows interleaved) and
/// `w2`, re-quantized to MXFP8 as the stock checkpoint stores them.
fn experts_layer(path: &Path, cb: &Codebooks, layer: usize) -> Result<Vec<(String, Out)>> {
    let p = Packed::open(path)?;
    let rot: BTreeMap<String, (usize, usize)> = serde_json::from_str(&p.meta("rot_blocks")?)?;
    #[derive(serde::Deserialize)]
    struct GroupSpec {
        proj: String,
        code: String,
    }
    #[derive(serde::Deserialize)]
    struct Fp4 {
        proj: String,
        e: usize,
    }
    let groups: Vec<GroupSpec> = serde_json::from_str(&p.meta("groups")?)?;
    let fp4: Vec<Fp4> = serde_json::from_str(&p.meta("fp4").unwrap_or_else(|_| "[]".into()))?;
    let shape_of = |proj: &str| -> Result<(usize, usize)> {
        Ok(match proj {
            "gate" | "up" => (INTER, HIDDEN),
            "down" => (HIDDEN, INTER),
            other => bail!("majorana: unknown projection {other}"),
        })
    };
    // f16, as decode.py holds them before re-quantizing.
    let mut banks: BTreeMap<&str, Vec<half::f16>> = BTreeMap::new();
    for proj in ["gate", "up", "down"] {
        banks.insert(proj, vec![half::f16::ZERO; NEXP * INTER * HIDDEN]);
    }
    let mut filled: BTreeMap<&str, Vec<bool>> = ["gate", "up", "down"]
        .into_iter()
        .map(|p| (p, vec![false; NEXP]))
        .collect();
    for g in &groups {
        let proj: &str = match g.proj.as_str() {
            "gate" => "gate",
            "up" => "up",
            "down" => "down",
            other => bail!("majorana: unknown projection {other}"),
        };
        let (m, n) = shape_of(proj)?;
        let &(rin, rout) = rot
            .get(proj)
            .ok_or_else(|| anyhow!("no rot_blocks for {proj}"))?;
        let (lut, bpw, vsz) = cb.expert(&g.code)?;
        let pfx = format!("{proj}.{}", g.code);
        let eids = p.ints(&format!("{pfx}.e_ids"))?;
        let shape = TrellisShape {
            rows: m,
            cols: n,
            bits_per_weight: bpw,
            vector_size: vsz,
            rot_in: rin,
            rot_out: rout,
            lut,
            fp16_scales: false,
        };
        let group = Group::load(&p, &pfx)?;
        if group.batch != eids.len() {
            bail!(
                "majorana: {pfx} holds {} matrices for {} experts",
                group.batch,
                eids.len()
            );
        }
        let decoded = group.decode_all(&shape)?;
        let bank = banks.get_mut(proj).expect("all three banks");
        for (i, w) in decoded.into_iter().enumerate() {
            let e = eids[i];
            for (d, &x) in bank[e * m * n..(e + 1) * m * n].iter_mut().zip(&w) {
                *d = half::f16::from_f32(x);
            }
            filled.get_mut(proj).unwrap()[e] = true;
        }
    }
    for f in &fp4 {
        let proj: &str = match f.proj.as_str() {
            "gate" => "gate",
            "up" => "up",
            _ => "down",
        };
        let (m, n) = shape_of(proj)?;
        let pfx = format!("fp4.{}.{}", f.proj, f.e);
        let (_, codes) = p.u8s(&format!("{pfx}.codes"))?;
        let (_, scales) = p.u8s(&format!("{pfx}.scales"))?;
        let (_, amax) = p.f32s(&format!("{pfx}.amax"))?;
        let mut w = dequant_fp4(&codes, &scales, amax[0], m, n)?;
        w.iter_mut().for_each(|x| *x = round_f16(*x));
        if let Ok((_, mult)) = p.f32s(&format!("{pfx}.mult")) {
            let k = mult.len();
            for (i, x) in w.iter_mut().enumerate() {
                *x *= mult[if k == 1 { 0 } else { i % k }];
            }
        }
        let bank = banks.get_mut(proj).expect("all three banks");
        for (d, &x) in bank[f.e * m * n..(f.e + 1) * m * n].iter_mut().zip(&w) {
            *d = half::f16::from_f32(x);
        }
        filled.get_mut(proj).unwrap()[f.e] = true;
    }
    for (proj, f) in &filled {
        if let Some(e) = f.iter().position(|&x| !x) {
            bail!("majorana: layer {layer} {proj} expert {e} is in no group");
        }
    }
    // w13: gate rows at even, up rows at odd indices; each expert quantized
    // on its own (MXFP8 blocks never cross rows), across the cores.
    let (g, u, d) = (&banks["gate"], &banks["up"], &banks["down"]);
    let quant = |e: usize| -> Result<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)> {
        let mut w13 = vec![0f32; 2 * INTER * HIDDEN];
        for r in 0..INTER {
            let src = e * INTER * HIDDEN + r * HIDDEN;
            for c in 0..HIDDEN {
                w13[(2 * r) * HIDDEN + c] = g[src + c].to_f32();
                w13[(2 * r + 1) * HIDDEN + c] = u[src + c].to_f32();
            }
        }
        let (v13, s13) = mxfp8_quant(&w13)?;
        let w2: Vec<f32> = d[e * HIDDEN * INTER..(e + 1) * HIDDEN * INTER]
            .iter()
            .map(|x| x.to_f32())
            .collect();
        let (v2, s2) = mxfp8_quant(&w2)?;
        Ok((v13, s13, v2, s2))
    };
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let per = NEXP.div_ceil(threads);
    let mut parts: Vec<Option<Result<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)>>> =
        (0..NEXP).map(|_| None).collect();
    std::thread::scope(|sc| {
        for (t, chunk) in parts.chunks_mut(per).enumerate() {
            let quant = &quant;
            sc.spawn(move || {
                for (j, slot) in chunk.iter_mut().enumerate() {
                    *slot = Some(quant(t * per + j));
                }
            });
        }
    });
    let (mut v13, mut s13, mut v2, mut s2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for part in parts {
        let (a, b, c, d) = part.expect("every expert quantized")?;
        v13.extend(a);
        s13.extend(b);
        v2.extend(c);
        s2.extend(d);
    }
    let pfx = format!("model.llm.layers.{layer}.mlp.experts.");
    Ok(vec![
        (
            format!("{pfx}w13_weight"),
            Out {
                dtype: Dtype::F8_E4M3,
                shape: vec![NEXP, 2 * INTER, HIDDEN],
                bytes: v13,
            },
        ),
        (
            format!("{pfx}w13_weight_scale"),
            Out {
                dtype: Dtype::U8,
                shape: vec![NEXP, 2 * INTER, HIDDEN / 32],
                bytes: s13,
            },
        ),
        (
            format!("{pfx}w2_weight"),
            Out {
                dtype: Dtype::F8_E4M3,
                shape: vec![NEXP, HIDDEN, INTER],
                bytes: v2,
            },
        ),
        (
            format!("{pfx}w2_weight_scale"),
            Out {
                dtype: Dtype::U8,
                shape: vec![NEXP, HIDDEN, INTER / 32],
                bytes: s2,
            },
        ),
    ])
}

#[derive(serde::Deserialize)]
struct Entry {
    key: String,
    pfx: String,
    #[serde(default)]
    m: usize,
    #[serde(default)]
    n: usize,
    #[serde(default)]
    rot_in: usize,
    #[serde(default)]
    rot_out: usize,
    #[serde(default)]
    has_rc: bool,
}

fn ne_trellis(p: &Packed, e: &Entry, cb: &Codebooks) -> Result<Vec<f32>> {
    let w = Group::load(p, &e.pfx)?.decode(
        0,
        &TrellisShape {
            rows: e.m,
            cols: e.n,
            bits_per_weight: 4.0,
            vector_size: 1,
            rot_in: e.rot_in,
            rot_out: e.rot_out,
            lut: &cb.v1s[3],
            fp16_scales: true,
        },
    )?;
    Ok(w.into_iter().map(round_bf16).collect())
}

/// Attention projections (`packed/ne/attn.safetensors`).
fn attention(path: &Path, cb: &Codebooks) -> Result<Vec<(String, Out)>> {
    let p = Packed::open(path)?;
    let entries: Vec<Entry> = serde_json::from_str(&p.meta("entries")?)?;
    let mut out = Vec::new();
    for e in &entries {
        let mut w = ne_trellis(&p, e, cb)?;
        if e.has_rc {
            let scal = |k: &str| -> Result<f32> { Ok(p.f32s(&format!("{}.{k}", e.pfx))?.1[0]) };
            let (_, r) = p.u8s(&format!("{}.r_u8", e.pfx))?;
            let (_, c) = p.u8s(&format!("{}.c_u8", e.pfx))?;
            let (rlo, rhi, clo, chi) = (scal("r_lo")?, scal("r_hi")?, scal("c_lo")?, scal("c_hi")?);
            for i in 0..e.m {
                let rq = dequant_u8(r[i], rlo, rhi);
                for j in 0..e.n {
                    let cq = dequant_u8(c[j / 16], clo, chi);
                    let x = &mut w[i * e.n + j];
                    *x = round_bf16(*x * rq * cq);
                }
            }
        }
        out.push((e.key.clone(), bf16_out(&w, vec![e.m, e.n])));
    }
    Ok(out)
}

/// The residual-stream controllers and short-convolution projections
/// (`packed/ne/spine.safetensors`): MXFP8 or trellis.
fn spine(path: &Path, cb: &Codebooks) -> Result<Vec<(String, Out)>> {
    let p = Packed::open(path)?;
    let mut out = Vec::new();
    let mx: Vec<Entry> = serde_json::from_str(&p.meta("mxfp8")?)?;
    for e in &mx {
        let (shape, v) = p.u8s(&format!("{}.v", e.pfx))?;
        let (_, s) = p.u8s(&format!("{}.s", e.pfx))?;
        let w: Vec<f32> = mxfp8_dequant(&v, &s)?.into_iter().map(round_bf16).collect();
        out.push((e.key.clone(), bf16_out(&w, shape)));
    }
    let tr: Vec<Entry> = serde_json::from_str(&p.meta("trellis")?)?;
    for e in &tr {
        let w = ne_trellis(&p, e, cb)?;
        out.push((e.key.clone(), bf16_out(&w, vec![e.m, e.n])));
    }
    Ok(out)
}

/// The token embedding (`packed/ne/embed.safetensors`): per row, 9 trellis
/// blocks of 256 at the row's rate, scaled, an inverse DCT across the 9
/// blocks, a Hadamard transform within each, and fixed signs.
fn embedding(path: &Path, cb: &Codebooks) -> Result<(String, Out)> {
    let p = Packed::open(path)?;
    let signs = unpack_signs(&p.u8s("signs_bits")?.1, HIDDEN)?;
    let fmt = p.ints("row_format")?;
    let (_, scale) = p.f32s("row_scale")?;
    let d = dct9();
    let mut w = vec![0f32; VOCAB * HIDDEN];
    let mut covered = 0;
    for k in 1..=4usize {
        let Ok((_, words)) = p.u16s(&format!("pk.k{k}")) else {
            continue;
        };
        let rows: Vec<usize> = (0..VOCAB).filter(|&r| fmt[r] == k).collect();
        let per_block = 256 * k / 16;
        if words.len() != rows.len() * 9 * per_block {
            bail!(
                "majorana: embed pk.k{k} has {} words for {} rows",
                words.len(),
                rows.len()
            );
        }
        let lut = &cb.v1s[k - 1];
        let mut hat = vec![0f32; HIDDEN];
        for (ri, &r) in rows.iter().enumerate() {
            for blk in 0..9 {
                let at = (ri * 9 + blk) * per_block;
                let st = unpack_states(&words[at..at + per_block], 256, k)?;
                for (t, &s) in st.iter().enumerate() {
                    hat[blk * 256 + t] = lut[s as usize] * round_f16(scale[r]);
                }
            }
            let out = &mut w[r * HIDDEN..(r + 1) * HIDDEN];
            for j in 0..9 {
                for t in 0..256 {
                    out[j * 256 + t] = (0..9).map(|i| d[i * 9 + j] * hat[i * 256 + t]).sum();
                }
            }
            fwht(out, 256)?;
            for (x, s) in out.iter_mut().zip(&signs) {
                *x = round_bf16(*x * s);
            }
            covered += 1;
        }
    }
    if covered != VOCAB {
        bail!("majorana: the embedding covers {covered} of {VOCAB} rows");
    }
    Ok((
        "model.llm.embed.weight".into(),
        bf16_out(&w, vec![VOCAB, HIDDEN]),
    ))
}

/// The output head (`packed/head/unembed.safetensors`).
fn head(path: &Path, cb: &Codebooks) -> Result<(String, Out)> {
    let p = Packed::open(path)?;
    let rot_blk: usize = p.meta("rot_blk")?.parse()?;
    let n_rows: usize = p.meta("n_rows")?.parse()?;
    let signs = unpack_signs(&p.u8s("signs_bits")?.1, HIDDEN)?;
    let order = p.ints("active_order")?;
    let kgrp = p.ints("k_grp")?;
    let (_, sv) = p.f32s("sv_f16")?;
    let nb = HIDDEN / TILE;
    let mut sorted = vec![0f32; kgrp.len() * TILE * HIDDEN];
    for k in 1..=4usize {
        let Ok((pshape, words)) = p.u16s(&format!("pk.k{k}")) else {
            continue;
        };
        let groups: Vec<usize> = (0..kgrp.len()).filter(|&g| kgrp[g] == k).collect();
        if pshape[0] != groups.len() {
            bail!(
                "majorana: head pk.k{k} has {} groups, k_grp says {}",
                pshape[0],
                groups.len()
            );
        }
        let (_, gam) = p.f32s(&format!("col_gammas.k{k}"))?;
        let lut = &cb.v1s[k - 1];
        let per_tile = pshape[2];
        let mut hat = vec![0f32; TILE * HIDDEN];
        for (gi, &g) in groups.iter().enumerate() {
            for b in 0..nb {
                let at = (gi * nb + b) * per_tile;
                let st = unpack_states(&words[at..at + per_tile], 256, k)?;
                let gb = round_f16(gam[b]).max(1e-7);
                for tr in 0..TILE {
                    for tc in 0..TILE {
                        hat[tr * HIDDEN + b * TILE + tc] = lut[st[tr * TILE + tc] as usize] * gb;
                    }
                }
            }
            rot_inv(&mut hat, HIDDEN, rot_blk)?;
            for tr in 0..TILE {
                let r = g * TILE + tr;
                let sc = round_f16(sv[r]);
                for c in 0..HIDDEN {
                    sorted[r * HIDDEN + c] = round_bf16(hat[tr * HIDDEN + c] * signs[c] * sc);
                }
            }
        }
    }
    let mut w = vec![0f32; VOCAB * HIDDEN];
    for (i, &dst) in order.iter().enumerate().take(n_rows) {
        w[dst * HIDDEN..(dst + 1) * HIDDEN].copy_from_slice(&sorted[i * HIDDEN..(i + 1) * HIDDEN]);
    }
    if let Ok(hgs) = p.u8s("hgs_u8") {
        let grp: usize = p.meta("hgs_group")?.parse()?;
        let nv: usize = p.meta("hgs_rows")?.parse()?;
        let (_, lo) = p.f32s("hgs_lo")?;
        let (_, hi) = p.f32s("hgs_hi")?;
        let per = HIDDEN / grp;
        for r in 0..nv {
            for c in 0..HIDDEN {
                let q = dequant_u8(hgs.1[r * per + c / grp], lo[r], hi[r]);
                let x = &mut w[r * HIDDEN + c];
                *x = round_bf16(*x * q);
            }
        }
    }
    let (_, chat) = p.f32s("chat_bf16")?;
    w[CHAT_START * HIDDEN..VOCAB_ACTIVE * HIDDEN].copy_from_slice(&chat);
    Ok((
        "model.llm.unembed.weight".into(),
        bf16_out(&w, vec![VOCAB, HIDDEN]),
    ))
}

fn write_shard(path: &Path, tensors: &[(String, Out)]) -> Result<()> {
    let views: Vec<(String, TensorView<'_>)> = tensors
        .iter()
        .map(|(k, o)| {
            Ok((
                k.clone(),
                TensorView::new(o.dtype, o.shape.clone(), &o.bytes)
                    .map_err(|e| anyhow!("{k}: {e}"))?,
            ))
        })
        .collect::<Result<_>>()?;
    safetensors::serialize_to_file(views, None, path)
        .map_err(|e| anyhow!("writing {}: {e}", path.display()))
}

/// Decode a Majorana 1 directory (`packed/`, `extras.safetensors`,
/// `config.json`, …) into `out`: one shard per layer's experts plus one for
/// everything else, an index, and the config and tokenizer files — the stock
/// Inkling-2-Mini text checkpoint (no vision tower, no MTP block).
pub fn materialize(packed: &Path, out: &Path, progress: &mut dyn FnMut(&str)) -> Result<()> {
    std::fs::create_dir_all(out)?;
    for f in [
        "config.json",
        "generation_config.json",
        "chat_template.jinja",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "processor_config.json",
    ] {
        if packed.join(f).is_file() {
            std::fs::copy(packed.join(f), out.join(f))?;
        }
    }
    let cb = Codebooks::open(&packed.join("packed/experts/codebook.safetensors"))?;
    let shards = NLAYERS + 1;
    let mut index = BTreeMap::new();
    for layer in 0..NLAYERS {
        let t = experts_layer(
            &packed.join(format!("packed/experts/L{layer:02}.safetensors")),
            &cb,
            layer,
        )?;
        let name = format!("model-{:05}-of-{shards:05}.safetensors", layer + 1);
        write_shard(&out.join(&name), &t)?;
        index.extend(t.into_iter().map(|(k, _)| (k, name.clone())));
        progress(&format!("experts of layer {layer}"));
    }
    let mut rest = attention(&packed.join("packed/ne/attn.safetensors"), &cb)?;
    progress("attention");
    rest.extend(spine(&packed.join("packed/ne/spine.safetensors"), &cb)?);
    progress("spine");
    rest.push(embedding(&packed.join("packed/ne/embed.safetensors"), &cb)?);
    progress("embedding");
    rest.push(head(&packed.join("packed/head/unembed.safetensors"), &cb)?);
    progress("head");
    let extras = Packed::open(&packed.join("extras.safetensors"))?;
    for (k, t) in extras.st()?.tensors() {
        rest.push((
            k,
            Out {
                dtype: t.dtype(),
                shape: t.shape().to_vec(),
                bytes: t.data().to_vec(),
            },
        ));
    }
    let name = format!("model-{shards:05}-of-{shards:05}.safetensors");
    write_shard(&out.join(&name), &rest)?;
    index.extend(rest.into_iter().map(|(k, _)| (k, name.clone())));
    let idx = serde_json::json!({ "metadata": {}, "weight_map": index });
    std::fs::write(
        out.join("model.safetensors.index.json"),
        serde_json::to_string_pretty(&idx)?,
    )?;
    progress("done");
    Ok(())
}
