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
//
// Translated from fdlibm as adapted in V8 (src/base/ieee754.cc):
//
// ====================================================
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
// Developed at SunSoft, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.
// ====================================================

//! `sin` and `cos` as V8 computes `Math.sin` / `Math.cos` when it is built
//! without `V8_USE_LIBM_TRIG_FUNCTIONS` (Node's build): fdlibm's kernels and
//! its argument reduction. The platform `sin` / `cos` round differently in
//! up to one case in twenty on the window and basis taps a decoder needs.
//!
//! The products are fused as clang fuses them under its default
//! `-ffp-contract=on` on arm64, where each `a·b ± c` in one source
//! expression becomes an FMA (left product first). A build without FMA
//! (x86-64 baseline) rounds those unfused, so V8's own results differ between
//! the two in the last bit; this follows the arm64 build.
//!
//! Only `|x| ≤ 2¹⁹·π/2` is reduced the fdlibm way. CodeAudio arguments stay
//! below `π·769`, and larger ones fall back to the platform functions.

// fdlibm's constants as it writes them: 20-digit decimals that parse to the
// intended bits (the hex is in its source), `invpio2` included.
#![allow(clippy::excessive_precision, clippy::approx_constant)]

fn high(x: f64) -> i32 {
    (x.to_bits() >> 32) as i32
}

fn kernel_cos(x: f64, y: f64) -> f64 {
    const C1: f64 = 4.16666666666666019037e-02;
    const C2: f64 = -1.38888888888741095749e-03;
    const C3: f64 = 2.48015872894767294178e-05;
    const C4: f64 = -2.75573143513906633035e-07;
    const C5: f64 = 2.08757232129817482790e-09;
    const C6: f64 = -1.13596475577881948265e-11;
    let ix = high(x) & 0x7FFF_FFFF;
    if ix < 0x3E40_0000 && x as i32 == 0 {
        return 1.0;
    }
    let z = x * x;
    let r = z * z.mul_add(
        z.mul_add(z.mul_add(z.mul_add(z.mul_add(C6, C5), C4), C3), C2),
        C1,
    );
    let tail = z.mul_add(r, -(x * y));
    if ix < 0x3FD3_3333 {
        return 1.0 - 0.5f64.mul_add(z, -tail);
    }
    let qx = if ix > 0x3FE9_0000 {
        0.28125
    } else {
        f64::from_bits(((ix - 0x0020_0000) as u32 as u64) << 32)
    };
    let iz = 0.5f64.mul_add(z, -qx);
    let a = 1.0 - qx;
    a - (iz - tail)
}

fn kernel_sin(x: f64, y: f64, iy: bool) -> f64 {
    const S1: f64 = -1.66666666666666324348e-01;
    const S2: f64 = 8.33333333332248946124e-03;
    const S3: f64 = -1.98412698298579493134e-04;
    const S4: f64 = 2.75573137070700676789e-06;
    const S5: f64 = -2.50507602534068634195e-08;
    const S6: f64 = 1.58969099521155010221e-10;
    let ix = high(x) & 0x7FFF_FFFF;
    if ix < 0x3E40_0000 && x as i32 == 0 {
        return x;
    }
    let z = x * x;
    let v = z * x;
    let r = z.mul_add(z.mul_add(z.mul_add(z.mul_add(S6, S5), S4), S3), S2);
    if !iy {
        v.mul_add(z.mul_add(r, S1), x)
    } else {
        let inner = z.mul_add(0.5f64.mul_add(y, -(v * r)), -y);
        x - (-v).mul_add(S1, inner)
    }
}

/// `x − n·π/2` as `y0 + y1`, and `n`; `None` past the medium range.
fn rem_pio2(x: f64) -> Option<(i32, f64, f64)> {
    const NPIO2_HW: [i32; 32] = [
        0x3FF921FB, 0x400921FB, 0x4012D97C, 0x401921FB, 0x401F6A7A, 0x4022D97C, 0x4025FDBB,
        0x402921FB, 0x402C463A, 0x402F6A7A, 0x4031475C, 0x4032D97C, 0x40346B9C, 0x4035FDBB,
        0x40378FDB, 0x403921FB, 0x403AB41B, 0x403C463A, 0x403DD85A, 0x403F6A7A, 0x40407E4C,
        0x4041475C, 0x4042106C, 0x4042D97C, 0x4043A28C, 0x40446B9C, 0x404534AC, 0x4045FDBB,
        0x4046C6CB, 0x40478FDB, 0x404858EB, 0x404921FB,
    ];
    const INVPIO2: f64 = 6.36619772367581382433e-01;
    const PIO2_1: f64 = 1.57079632673412561417e+00;
    const PIO2_1T: f64 = 6.07710050650619224932e-11;
    const PIO2_2: f64 = 6.07710050630396597660e-11;
    const PIO2_2T: f64 = 2.02226624879595063154e-21;
    const PIO2_3: f64 = 2.02226624871116645580e-21;
    const PIO2_3T: f64 = 8.47842766036889956997e-32;

    let hx = high(x);
    let ix = hx & 0x7FFF_FFFF;
    if ix <= 0x3FE9_21FB {
        return Some((0, x, 0.0));
    }
    if ix < 0x4002_D97C {
        let (sign, n) = if hx > 0 { (1.0, 1) } else { (-1.0, -1) };
        let mut z = x - sign * PIO2_1;
        let (y0, y1) = if ix != 0x3FF9_21FB {
            let y0 = z - sign * PIO2_1T;
            (y0, (z - y0) - sign * PIO2_1T)
        } else {
            z -= sign * PIO2_2;
            let y0 = z - sign * PIO2_2T;
            (y0, (z - y0) - sign * PIO2_2T)
        };
        return Some((n, y0, y1));
    }
    if ix > 0x4139_21FB {
        return None;
    }
    let t = x.abs();
    let n = t.mul_add(INVPIO2, 0.5) as i32;
    let fnn = n as f64;
    let mut r = (-fnn).mul_add(PIO2_1, t);
    let mut w = fnn * PIO2_1T;
    let mut y0;
    if n < 32 && ix != NPIO2_HW[n as usize - 1] {
        y0 = r - w;
    } else {
        let j = ix >> 20;
        y0 = r - w;
        let mut i = j - ((high(y0) >> 20) & 0x7FF);
        if i > 16 {
            let t = r;
            w = fnn * PIO2_2;
            r = t - w;
            w = fnn.mul_add(PIO2_2T, -((t - r) - w));
            y0 = r - w;
            i = j - ((high(y0) >> 20) & 0x7FF);
            if i > 49 {
                let t = r;
                w = fnn * PIO2_3;
                r = t - w;
                w = fnn.mul_add(PIO2_3T, -((t - r) - w));
                y0 = r - w;
            }
        }
    }
    let y1 = (r - y0) - w;
    Some(if hx < 0 { (-n, -y0, -y1) } else { (n, y0, y1) })
}

/// `Math.sin`.
pub fn sin(x: f64) -> f64 {
    if high(x) & 0x7FFF_FFFF <= 0x3FE9_21FB {
        return kernel_sin(x, 0.0, false);
    }
    if !x.is_finite() {
        return f64::NAN;
    }
    match rem_pio2(x) {
        Some((n, y0, y1)) => match n & 3 {
            0 => kernel_sin(y0, y1, true),
            1 => kernel_cos(y0, y1),
            2 => -kernel_sin(y0, y1, true),
            _ => -kernel_cos(y0, y1),
        },
        None => x.sin(),
    }
}

/// `Math.cos`.
pub fn cos(x: f64) -> f64 {
    if high(x) & 0x7FFF_FFFF <= 0x3FE9_21FB {
        return kernel_cos(x, 0.0);
    }
    if !x.is_finite() {
        return f64::NAN;
    }
    match rem_pio2(x) {
        Some((n, y0, y1)) => match n & 3 {
            0 => kernel_cos(y0, y1),
            1 => -kernel_sin(y0, y1, true),
            2 => -kernel_cos(y0, y1),
            _ => kernel_sin(y0, y1, true),
        },
        None => x.cos(),
    }
}

/// `Math.pow(10, x)`: V8 calls the platform `pow` (`--use-std-math-pow`).
/// The base is hidden from the optimizer, which would otherwise turn
/// `pow(10, x)` into `exp10(x)` and round differently.
pub fn pow10(x: f64) -> f64 {
    std::hint::black_box(10f64).powf(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Results of `Math.sin` / `Math.cos` / `Math.pow` in Node 26 (V8
    /// 14.6) on arm64, at decoder inputs where the platform `sin` / `cos`, and
    /// `pow(10, x)` folded to `exp10`, round the other way.
    #[test]
    fn matches_v8_where_the_platform_does_not() {
        assert_eq!(sin(0.521553467881118), 0.4982276669727818);
        assert_eq!(sin(2.3746022596469727), 0.693971460889654);
        assert_eq!(cos(30.869829375410642), 0.8545579883653995);
        assert_eq!(cos(184.42744216591487), -0.6006164793838648);
        assert_eq!(cos(151.18301053085725), 0.9262102421383156);
        assert_eq!(pow10(-0.4), 0.3981071705534972);
        assert_eq!(pow10(-12.2), 6.309573444801942e-13);
    }

    #[test]
    fn agrees_with_the_platform_to_an_ulp() {
        let ulps = |a: f64, b: f64| (a.to_bits() as i64 - b.to_bits() as i64).abs();
        for i in 0..200_000 {
            let x = (i as f64 - 100_000.0) * 0.0371;
            assert!(
                ulps(sin(x), x.sin()) <= 1 || (sin(x) - x.sin()).abs() < 1e-15,
                "sin {x}"
            );
            assert!(
                ulps(cos(x), x.cos()) <= 1 || (cos(x) - x.cos()).abs() < 1e-15,
                "cos {x}"
            );
        }
        assert_eq!(sin(0.0), 0.0);
        assert_eq!(cos(0.0), 1.0);
        assert!(sin(f64::INFINITY).is_nan());
    }
}
