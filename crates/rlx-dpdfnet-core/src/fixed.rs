// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.

//! The integer primitives every target implements identically.
//!
//! Rounding is always "add half, then arithmetic shift right" (ties toward +∞), and every
//! narrowing saturates. An FPGA that implements these functions as written matches the
//! host bit for bit.

/// Saturate to int16.
#[inline(always)]
pub fn sat16(v: i64) -> i16 {
    v.clamp(i16::MIN as i64, i16::MAX as i64) as i16
}

/// Saturate to int32.
#[inline(always)]
pub fn sat32(v: i64) -> i32 {
    v.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

/// `v · 2^-s`, rounded (`s > 0`), or `v · 2^-s` exactly (`s ≤ 0`).
#[inline(always)]
pub fn shr_round(v: i64, s: i32) -> i64 {
    if s > 0 {
        (v + (1i64 << (s - 1))) >> s
    } else {
        v << (-s)
    }
}

/// Requantize an accumulator: `round(acc · mul · 2^-shift)`, saturated to int16.
/// `mul` is in `[2^30, 2^31)` (or 0); `shift` in `1..=62`.
#[inline(always)]
pub fn requant(acc: i32, mul: i32, shift: u8) -> i16 {
    sat16(shr_round(acc as i64 * mul as i64, shift as i32))
}

/// [`requant`] for a 64-bit accumulator (int16 weights): `round(acc · mul · 2^-shift)`
/// as if formed in 128 bits, `shift` in `1..=94`, `|acc| < 2^46` (the exporter keeps every
/// row there).
///
/// Without a 128-bit multiply: `mul = hi · 2^16 + lo` makes both partial products fit 64
/// bits, and for `shift ≥ 17` folding `lo`'s product in at `>> 16` drops only bits below
/// the rounding point, so the result is exactly the 128-bit one.
#[inline(always)]
pub fn requant_wide(acc: i64, mul: i32, shift: u8) -> i16 {
    let s = shift as i32;
    let r = if s >= 80 {
        // |hi + lo/2^16| < 2^62 while the half-step is 2^79 and more: rounds to 0.
        0
    } else if s >= 17 {
        let hi = acc * (mul >> 16) as i64;
        let lo = acc * (mul & 0xFFFF) as i64;
        (hi + (lo >> 16) + (1i64 << (s - 17))) >> (s - 16)
    } else {
        let p = acc as i128 * mul as i128;
        ((p + (1i128 << (s - 1))) >> s).clamp(i64::MIN as i128, i64::MAX as i128) as i64
    };
    sat16(r)
}

/// An int16 value at scale `2^-from` moved to scale `2^-to`, rounded, saturated.
#[inline(always)]
pub fn rescale(v: i32, from: i8, to: i8) -> i16 {
    sat16(shr_round(v as i64, (from - to) as i32))
}

/// Entries of the tanh table: `tanh(i / 256)` for `i` in `0..TANH_LEN`, Q15 (the last
/// entry saturates the range at 8).
pub const TANH_LEN: usize = 2049;

/// `tanh(x)` for `x` at scale `2^-q`, in Q15. The table is read at Q8 with a 4-bit linear
/// interpolation between entries; beyond ±8 the result is ±32767.
#[inline]
pub fn tanh_q15(x: i32, q: i8, table: &[i16]) -> i16 {
    #[cfg(feature = "tally")]
    crate::tally::act();
    // To Q12: 8 bits of index and 4 of interpolation.
    let v = shr_round(x as i64, q as i32 - 12);
    let a = v.unsigned_abs();
    let idx = (a >> 4) as usize;
    let y = if idx >= TANH_LEN - 1 {
        i16::MAX as i64
    } else {
        let (t0, t1) = (table[idx] as i64, table[idx + 1] as i64);
        t0 + (((t1 - t0) * (a & 15) as i64 + 8) >> 4)
    };
    (if v < 0 { -y } else { y }) as i16
}

/// `sigmoid(x) = (1 + tanh(x / 2)) / 2` for `x` at scale `2^-q`, in Q15 (saturating at
/// 32767 for 1).
#[inline]
pub fn sigmoid_q15(x: i32, q: i8, table: &[i16]) -> i16 {
    let t = tanh_q15(x, q + 1, table) as i32;
    sat16(((32768 + t) as i64 + 1) >> 1)
}

/// `floor(sqrt(v))`.
pub fn isqrt(v: u64) -> u64 {
    if v < 2 {
        return v;
    }
    // Bit-by-bit: one result bit per iteration, no division.
    let mut rem = v;
    let mut root = 0u64;
    let mut bit = 1u64 << ((63 - v.leading_zeros()) & !1);
    while bit != 0 {
        if rem >= root + bit {
            rem -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    root
}

/// Entries of the `log2` mantissa table: `log2(1 + i/256)` in Q16 for `i` in `0..=256`.
pub const LOG2_LEN: usize = 257;

/// `log2(v · 2^-frac)` in Q16, for `v > 0`: the exponent from the leading zeros, the
/// mantissa from the table with an 8-bit linear interpolation.
pub fn log2_q16(v: u64, frac: i32, table: &[i32]) -> i32 {
    debug_assert!(v > 0);
    let e = 63 - v.leading_zeros() as i32;
    // The 16 bits after the leading one: index (8) and interpolation (8).
    let m = if e >= 16 {
        (v >> (e - 16)) & 0xFFFF
    } else {
        (v << (16 - e)) & 0xFFFF
    } as i64;
    let idx = (m >> 8) as usize;
    let (t0, t1) = (table[idx] as i64, table[idx + 1] as i64);
    let mant = t0 + (((t1 - t0) * (m & 0xFF) + 128) >> 8);
    ((e - frac) << 16) + mant as i32
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec::Vec;

    fn tanh_table() -> Vec<i16> {
        (0..TANH_LEN)
            .map(|i| ((i as f64 / 256.0).tanh() * 32767.0).round() as i16)
            .collect()
    }

    #[test]
    fn tanh_and_sigmoid_track_f64() {
        let t = tanh_table();
        let mut worst = (0f64, 0f64);
        for i in -6000..6000 {
            let x = i as f64 / 512.0;
            let q = 10; // x at Q10
            let xi = (x * 1024.0).round() as i32;
            let th = tanh_q15(xi, q, &t) as f64 / 32767.0;
            let sg = sigmoid_q15(xi, q, &t) as f64 / 32768.0;
            worst.0 = worst.0.max((th - x.tanh()).abs());
            worst.1 = worst.1.max((sg - 1.0 / (1.0 + (-x).exp())).abs());
        }
        assert!(worst.0 < 2e-4 && worst.1 < 2e-4, "{worst:?}");
    }

    #[test]
    fn isqrt_is_floor_sqrt() {
        for v in (0u64..100_000).chain([u64::MAX, (1 << 62) + 12345, 1 << 49]) {
            let r = isqrt(v);
            assert!(
                r * r <= v && (r + 1).checked_mul(r + 1).is_none_or(|s| s > v),
                "{v}"
            );
        }
    }

    #[test]
    fn log2_tracks_f64() {
        let t: Vec<i32> = (0..LOG2_LEN)
            .map(|i| ((1.0 + i as f64 / 256.0).log2() * 65536.0).round() as i32)
            .collect();
        for &(v, frac) in &[(1u64, 0), (3, 0), (1 << 40, 24), (123_456_789, 16), (7, 32)] {
            let got = log2_q16(v, frac, &t) as f64 / 65536.0;
            let want = (v as f64).log2() - frac as f64;
            assert!((got - want).abs() < 2e-5, "{v} {frac}: {got} vs {want}");
        }
    }

    #[test]
    fn requant_wide_is_the_128_bit_product() {
        let mut seed = 9u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };
        for _ in 0..200_000 {
            let acc = (rnd() as i64) >> 18; // |acc| < 2^45
            let mul = (1 << 30) | (rnd() as i32 & 0x3FFF_FFFF);
            let shift = 1 + (rnd() % 94) as u8;
            let p = acc as i128 * mul as i128;
            let want = ((p + (1i128 << (shift - 1))) >> shift)
                .clamp(i16::MIN as i128, i16::MAX as i128) as i16;
            assert_eq!(requant_wide(acc, mul, shift), want, "{acc} {mul} {shift}");
        }
    }

    #[test]
    fn requant_rounds_and_saturates() {
        // 1.5 · 2^30 / 2^31 = 0.75; 100 · 0.75 = 75.
        assert_eq!(requant(100, 3 << 29, 31), 75);
        assert_eq!(requant(i32::MAX, i32::MAX, 1), i16::MAX);
        assert_eq!(rescale(-3, 1, 0), -1);
        assert_eq!(rescale(3, 1, 0), 2);
    }
}
