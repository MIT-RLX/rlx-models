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

//! The OpenCV image operations of the startup path on RGB images: area
//! resampling (`INTER_AREA`), affine warps (`warpAffine`, `INTER_LINEAR`,
//! zero border) and 3x3 matrix helpers.

use rayon::prelude::*;

use crate::flexglue::Rgb;

/// Row-major 3x3 matrix.
pub type M3 = [[f64; 3]; 3];

pub fn mat_mul(a: &M3, b: &M3) -> M3 {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    c
}

pub fn mat_inv(m: &M3) -> Option<M3> {
    let n = nalgebra::Matrix3::from_fn(|i, j| m[i][j]);
    let inv = n.try_inverse()?;
    Some(std::array::from_fn(|i| {
        std::array::from_fn(|j| inv[(i, j)])
    }))
}

pub fn identity() -> M3 {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

pub fn translation(x: f64, y: f64) -> M3 {
    [[1.0, 0.0, x], [0.0, 1.0, y], [0.0, 0.0, 1.0]]
}

/// Pixel-centre scaling `u' + 0.5 = s (u + 0.5)`.
pub fn scale_matrix(sx: f64, sy: f64) -> M3 {
    [
        [sx, 0.0, 0.5 * sx - 0.5],
        [0.0, sy, 0.5 * sy - 0.5],
        [0.0, 0.0, 1.0],
    ]
}

/// `p -> H p` with the homogeneous division (`apply_h`).
pub fn apply_h(h: &M3, p: [f64; 2]) -> [f64; 2] {
    let x = h[0][0] * p[0] + h[0][1] * p[1] + h[0][2];
    let y = h[1][0] * p[0] + h[1][1] * p[1] + h[1][2];
    let z = h[2][0] * p[0] + h[2][1] * p[1] + h[2][2];
    [x / z, y / z]
}

/// `cv2.getRotationMatrix2D(center, angle_deg, scale)` as a 3x3 matrix.
pub fn rotation_matrix_2d(center: (f64, f64), angle_deg: f64, scale: f64) -> M3 {
    let a = angle_deg.to_radians();
    let (alpha, beta) = (scale * a.cos(), scale * a.sin());
    [
        [alpha, beta, (1.0 - alpha) * center.0 - beta * center.1],
        [-beta, alpha, beta * center.0 + (1.0 - alpha) * center.1],
        [0.0, 0.0, 1.0],
    ]
}

/// Per output index the source taps of `cv2.resize(..., INTER_AREA)` along
/// one axis: box averaging when shrinking, OpenCV's area-flavoured linear
/// weights when enlarging.
fn area_taps(input: usize, output: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = input as f64 / output as f64;
    if scale >= 1.0 {
        (0..output)
            .map(|d| {
                let (f0, f1) = (d as f64 * scale, (d as f64 + 1.0) * scale);
                let mut taps = Vec::new();
                let mut s = f0.floor() as usize;
                while (s as f64) < f1 && s < input {
                    let lo = (s as f64).max(f0);
                    let hi = (s as f64 + 1.0).min(f1);
                    if hi > lo {
                        taps.push((s, ((hi - lo) / scale) as f32));
                    }
                    s += 1;
                }
                taps
            })
            .collect()
    } else {
        let inv = 1.0 / scale;
        (0..output)
            .map(|d| {
                let sx = (d as f64 * scale).floor() as i64;
                let mut fx = (d + 1) as f64 - (sx + 1) as f64 * inv;
                fx = if fx <= 0.0 { 0.0 } else { fx - fx.floor() };
                let i0 = sx.clamp(0, input as i64 - 1) as usize;
                let i1 = (sx + 1).clamp(0, input as i64 - 1) as usize;
                vec![(i0, (1.0 - fx) as f32), (i1, fx as f32)]
            })
            .collect()
    }
}

/// `cv2.resize(img, (w, h), interpolation=INTER_AREA)`.
pub fn resize_area(img: &Rgb, w: usize, h: usize) -> Rgb {
    if (img.w, img.h) == (w, h) {
        return img.clone();
    }
    let tx = area_taps(img.w, w);
    let ty = area_taps(img.h, h);
    let mut tmp = vec![0f32; img.h * w * 3];
    tmp.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        for (x, taps) in tx.iter().enumerate() {
            for c in 0..3 {
                row[x * 3 + c] = taps
                    .iter()
                    .map(|&(i, wt)| wt * img.data[(y * img.w + i) * 3 + c] as f32)
                    .sum();
            }
        }
    });
    let mut data = vec![0u8; w * h * 3];
    data.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            for c in 0..3 {
                let v: f32 = ty[y]
                    .iter()
                    .map(|&(i, wt)| wt * tmp[(i * w + x) * 3 + c])
                    .sum();
                row[x * 3 + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    });
    Rgb { w, h, data }
}

/// `cv2.warpAffine(img, M, (w, h))` (bilinear, zero border) with `m` the
/// forward map source -> destination.
pub fn warp_affine(img: &Rgb, m: &M3, w: usize, h: usize) -> Rgb {
    let inv = mat_inv(m).unwrap_or_else(identity);
    let mut data = vec![0u8; w * h * 3];
    data.par_chunks_mut(w * 3).enumerate().for_each(|(v, row)| {
        for u in 0..w {
            let [x, y] = apply_h(&inv, [u as f64, v as f64]);
            let (x0, y0) = (x.floor(), y.floor());
            let (fx, fy) = (x - x0, y - y0);
            let (x0, y0) = (x0 as i64, y0 as i64);
            for c in 0..3 {
                let px = |xx: i64, yy: i64| -> f64 {
                    if xx < 0 || yy < 0 || xx >= img.w as i64 || yy >= img.h as i64 {
                        0.0
                    } else {
                        img.data[(yy as usize * img.w + xx as usize) * 3 + c] as f64
                    }
                };
                let val = (1.0 - fy) * ((1.0 - fx) * px(x0, y0) + fx * px(x0 + 1, y0))
                    + fy * ((1.0 - fx) * px(x0, y0 + 1) + fx * px(x0 + 1, y0 + 1));
                row[u * 3 + c] = val.round().clamp(0.0, 255.0) as u8;
            }
        }
    });
    Rgb { w, h, data }
}

/// Sub-image `[x0, x1) x [y0, y1)`.
pub fn crop(img: &Rgb, x0: usize, y0: usize, x1: usize, y1: usize) -> Rgb {
    let (w, h) = (x1 - x0, y1 - y0);
    let mut data = Vec::with_capacity(w * h * 3);
    for y in y0..y1 {
        data.extend_from_slice(&img.data[(y * img.w + x0) * 3..(y * img.w + x1) * 3]);
    }
    Rgb { w, h, data }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(w: usize, h: usize) -> Rgb {
        Rgb {
            w,
            h,
            data: (0..w * h)
                .flat_map(|i| {
                    let v = ((i % w) * 255 / (w - 1)) as u8;
                    [v, v, 255 - v]
                })
                .collect(),
        }
    }

    #[test]
    fn area_halving_is_a_box_average() {
        let img = ramp(8, 4);
        let r = resize_area(&img, 4, 2);
        for x in 0..4 {
            let a = img.data[(2 * x) * 3] as f32;
            let b = img.data[(2 * x + 1) * 3] as f32;
            assert_eq!(r.data[x * 3], ((a + b) / 2.0).round() as u8);
        }
        for taps in area_taps(1920, 448).iter().chain(&area_taps(360, 448)) {
            let s: f32 = taps.iter().map(|t| t.1).sum();
            assert!((s - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn rotation_matrix_matches_opencv_convention() {
        // 90 degrees counter-clockwise about the origin: x' = y, y' = -x
        let m = rotation_matrix_2d((0.0, 0.0), 90.0, 1.0);
        let p = apply_h(&m, [1.0, 0.0]);
        assert!((p[0]).abs() < 1e-12 && (p[1] + 1.0).abs() < 1e-12);
        let id = warp_affine(&ramp(6, 5), &identity(), 6, 5);
        assert_eq!(id.data, ramp(6, 5).data);
    }
}
