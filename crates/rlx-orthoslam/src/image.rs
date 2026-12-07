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

//! Grayscale images for the tracker: Basalt's 16-bit image pyramid and
//! interpolation (`image.h`, `image_pyr.h`; BSD-3-Clause, Usenko and Demmel),
//! FAST-9 corners and the structure-tensor minimum eigenvalue with OpenCV's
//! definitions (`cv::FAST`, `cv::cornerMinEigenVal`).

/// Row-major 8-bit grayscale image.
#[derive(Debug, Clone)]
pub struct Gray {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

impl Gray {
    pub fn new(w: usize, h: usize, data: Vec<u8>) -> Self {
        assert_eq!(data.len(), w * h);
        Self { w, h, data }
    }
    #[inline]
    pub fn at(&self, x: usize, y: usize) -> u8 {
        self.data[y * self.w + x]
    }
    /// Bilinear sample at a point inside `[0, w-1) x [0, h-1)`.
    #[inline]
    pub fn bilinear(&self, x: f32, y: f32) -> f32 {
        let x0 = x.floor() as usize;
        let y0 = y.floor() as usize;
        let ax = x - x0 as f32;
        let ay = y - y0 as f32;
        let r0 = &self.data[y0 * self.w..];
        let r1 = &self.data[(y0 + 1) * self.w..];
        (1.0 - ay) * ((1.0 - ax) * r0[x0] as f32 + ax * r0[x0 + 1] as f32)
            + ay * ((1.0 - ax) * r1[x0] as f32 + ax * r1[x0 + 1] as f32)
    }
}

/// Row-major 16-bit image (one pyramid level).
#[derive(Debug, Clone)]
pub struct Image16 {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u16>,
}

impl Image16 {
    #[inline]
    fn px(&self, x: i64, y: i64) -> f32 {
        self.data[y as usize * self.w + x as usize] as f32
    }

    /// Basalt `InBounds(p, border)` for floating point coordinates.
    #[inline]
    pub fn in_bounds(&self, x: f32, y: f32, border: f32) -> bool {
        border <= x
            && x < (self.w as f32 - border - 1.0)
            && border <= y
            && y < (self.h as f32 - border - 1.0)
    }

    #[inline]
    pub fn interp(&self, x: f32, y: f32) -> f32 {
        let ix = x as i64;
        let iy = y as i64;
        let dx = x - ix as f32;
        let dy = y - iy as f32;
        let ddx = 1.0 - dx;
        let ddy = 1.0 - dy;
        ddx * ddy * self.px(ix, iy)
            + ddx * dy * self.px(ix, iy + 1)
            + dx * ddy * self.px(ix + 1, iy)
            + dx * dy * self.px(ix + 1, iy + 1)
    }

    /// Value and central-difference gradient, bilinearly interpolated.
    #[inline]
    pub fn interp_grad(&self, x: f32, y: f32) -> [f32; 3] {
        let ix = x as i64;
        let iy = y as i64;
        let dx = x - ix as f32;
        let dy = y - iy as f32;
        let ddx = 1.0 - dx;
        let ddy = 1.0 - dy;
        let p = |a: i64, b: i64| self.px(a, b);
        let (p00, p10, p01, p11) = (p(ix, iy), p(ix + 1, iy), p(ix, iy + 1), p(ix + 1, iy + 1));
        let v = ddx * ddy * p00 + ddx * dy * p01 + dx * ddy * p10 + dx * dy * p11;
        let mx = ddx * ddy * p(ix - 1, iy)
            + ddx * dy * p(ix - 1, iy + 1)
            + dx * ddy * p00
            + dx * dy * p01;
        let pxx = ddx * ddy * p10
            + ddx * dy * p11
            + dx * ddy * p(ix + 2, iy)
            + dx * dy * p(ix + 2, iy + 1);
        let my = ddx * ddy * p(ix, iy - 1)
            + ddx * dy * p00
            + dx * ddy * p(ix + 1, iy - 1)
            + dx * dy * p10;
        let pyy = ddx * ddy * p01
            + ddx * dy * p(ix, iy + 2)
            + dx * ddy * p11
            + dx * dy * p(ix + 1, iy + 2);
        [v, 0.5 * (pxx - mx), 0.5 * (pyy - my)]
    }
}

fn border101(x: i64, h: i64) -> i64 {
    h - 1 - (h - 1 - x).abs()
}

/// Basalt `ManagedImagePyr<uint16_t>::subsample`: 5-tap binomial, stride 2.
fn subsample(img: &Image16) -> Image16 {
    const K: [i64; 5] = [1, 4, 6, 4, 1];
    let (w, h) = (img.w as i64, img.h as i64);
    let (sw, sh) = (img.w / 2, img.h / 2);
    // Vertical pass into tmp[sh x w].
    let mut tmp = vec![0i64; sh * img.w];
    for r in 0..sh as i64 {
        let rows = [
            (2 * r - 2).abs(),
            (2 * r - 1).abs(),
            2 * r,
            border101(2 * r + 1, h),
            border101(2 * r + 2, h),
        ];
        for c in 0..w {
            let mut acc = 0;
            for (k, &row) in rows.iter().enumerate() {
                acc += K[k] * img.data[(row * w + c) as usize] as i64;
            }
            tmp[r as usize * img.w + c as usize] = acc;
        }
    }
    let mut out = vec![0u16; sw * sh];
    for c in 0..sw as i64 {
        let cols = [
            (2 * c - 2).abs(),
            (2 * c - 1).abs(),
            2 * c,
            border101(2 * c + 1, w),
            border101(2 * c + 2, w),
        ];
        for r in 0..sh {
            let mut acc = 0;
            for (k, &col) in cols.iter().enumerate() {
                acc += K[k] * tmp[r * img.w + col as usize];
            }
            out[r * sw + c as usize] = ((acc + (1 << 7)) >> 8) as u16;
        }
    }
    Image16 {
        w: sw,
        h: sh,
        data: out,
    }
}

/// Pyramid of an 8-bit image scaled to 16 bit (`p << 8`), `levels + 1` images.
pub fn pyramid(gray: &Gray, levels: usize) -> Vec<Image16> {
    let mut out = vec![Image16 {
        w: gray.w,
        h: gray.h,
        data: gray.data.iter().map(|&p| (p as u16) << 8).collect(),
    }];
    for _ in 0..levels {
        let next = subsample(out.last().unwrap());
        out.push(next);
    }
    out
}

/// Circle of radius 3 (OpenCV `makeOffsets` for the 16-point pattern).
const CIRCLE: [(i64, i64); 16] = [
    (0, 3),
    (1, 3),
    (2, 2),
    (3, 1),
    (3, 0),
    (3, -1),
    (2, -2),
    (1, -3),
    (0, -3),
    (-1, -3),
    (-2, -2),
    (-3, -1),
    (-3, 0),
    (-3, 1),
    (-2, 2),
    (-1, 3),
];

/// OpenCV `cornerScore<16>`: the largest threshold at which the point is still
/// a FAST-9 corner.
fn corner_score(d: &[i32; 25], threshold: i32) -> i32 {
    let mut a0 = threshold;
    for k in (0..16).step_by(2) {
        let mut a = d[k + 1].min(d[k + 2]).min(d[k + 3]);
        if a <= a0 {
            continue;
        }
        a = a
            .min(d[k + 4])
            .min(d[k + 5])
            .min(d[k + 6])
            .min(d[k + 7])
            .min(d[k + 8]);
        a0 = a0.max(a.min(d[k]));
        a0 = a0.max(a.min(d[k + 9]));
    }
    let mut b0 = -a0;
    for k in (0..16).step_by(2) {
        let mut b = d[k + 1]
            .max(d[k + 2])
            .max(d[k + 3])
            .max(d[k + 4])
            .max(d[k + 5]);
        if b >= b0 {
            continue;
        }
        b = b.max(d[k + 6]).max(d[k + 7]).max(d[k + 8]);
        b0 = b0.min(b.max(d[k]));
        b0 = b0.min(b.max(d[k + 9]));
    }
    -b0 - 1
}

/// FAST-9 keypoints `(x, y, score)` of the `w x h` window at `(x0, y0)` with
/// non-maximum suppression, as `cv::FAST(gray(Rect(x0, y0, w, h)), kps, t)`.
pub fn fast_window(
    img: &Gray,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    threshold: i32,
) -> Vec<(usize, usize, i32)> {
    if w < 7 || h < 7 {
        return Vec::new();
    }
    let at = |x: usize, y: usize| img.data[(y0 + y) * img.w + x0 + x] as i32;
    let mut score = vec![0i32; w * h];
    for y in 3..h - 3 {
        for x in 3..w - 3 {
            let v = at(x, y);
            let mut d = [0i32; 25];
            let mut bright = [false; 16];
            let mut dark = [false; 16];
            for (k, (dx, dy)) in CIRCLE.iter().enumerate() {
                let p = at((x as i64 + dx) as usize, (y as i64 + dy) as usize);
                bright[k] = p > v + threshold;
                dark[k] = p < v - threshold;
                d[k] = v - p;
            }
            for k in 16..25 {
                d[k] = d[k - 16];
            }
            let run = |flags: &[bool; 16]| {
                let mut best = 0;
                let mut cur = 0;
                for i in 0..32 {
                    if flags[i % 16] {
                        cur += 1;
                        best = best.max(cur);
                    } else {
                        cur = 0;
                    }
                }
                best.min(16)
            };
            if run(&bright) >= 9 || run(&dark) >= 9 {
                score[y * w + x] = corner_score(&d, threshold);
            }
        }
    }
    let mut out = Vec::new();
    for y in 3..h - 3 {
        for x in 3..w - 3 {
            let s = score[y * w + x];
            if s == 0 {
                continue;
            }
            let mut is_max = true;
            'n: for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let n = score[((y as i64 + dy) as usize) * w + (x as i64 + dx) as usize];
                    if n >= s {
                        is_max = false;
                        break 'n;
                    }
                }
            }
            if is_max {
                out.push((x, y, s));
            }
        }
    }
    out
}

/// `cv::cornerMinEigenVal(gray, out, 7)` up to a constant scale (3x3 Sobel,
/// 7x7 box, reflect-101 borders).
pub fn min_eigen(img: &Gray) -> Vec<f32> {
    let (w, h) = (img.w as i64, img.h as i64);
    let refl = |v: i64, n: i64| {
        if n == 1 {
            return 0;
        }
        let mut v = v;
        while v < 0 || v >= n {
            v = if v < 0 { -v } else { 2 * n - 2 - v };
        }
        v
    };
    let p = |x: i64, y: i64| img.data[(refl(y, h) * w + refl(x, w)) as usize] as f32;
    let n = img.w * img.h;
    let mut xx = vec![0f32; n];
    let mut xy = vec![0f32; n];
    let mut yy = vec![0f32; n];
    for y in 0..h {
        for x in 0..w {
            let gx = (p(x + 1, y - 1) + 2.0 * p(x + 1, y) + p(x + 1, y + 1))
                - (p(x - 1, y - 1) + 2.0 * p(x - 1, y) + p(x - 1, y + 1));
            let gy = (p(x - 1, y + 1) + 2.0 * p(x, y + 1) + p(x + 1, y + 1))
                - (p(x - 1, y - 1) + 2.0 * p(x, y - 1) + p(x + 1, y - 1));
            let i = (y * w + x) as usize;
            xx[i] = gx * gx;
            xy[i] = gx * gy;
            yy[i] = gy * gy;
        }
    }
    let boxed = |src: &[f32]| {
        let r = 3i64;
        let mut tmp = vec![0f32; n];
        for y in 0..h {
            for x in 0..w {
                let mut s = 0.0;
                for k in -r..=r {
                    s += src[(y * w + refl(x + k, w)) as usize];
                }
                tmp[(y * w + x) as usize] = s;
            }
        }
        let mut out = vec![0f32; n];
        for y in 0..h {
            for x in 0..w {
                let mut s = 0.0;
                for k in -r..=r {
                    s += tmp[(refl(y + k, h) * w + x) as usize];
                }
                out[(y * w + x) as usize] = s;
            }
        }
        out
    };
    let (a, b, c) = (boxed(&xx), boxed(&xy), boxed(&yy));
    (0..n)
        .map(|i| {
            let (a, b, c) = (a[i] * 0.5, b[i], c[i] * 0.5);
            (a + c) - ((a - c) * (a - c) + b * b).sqrt()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pyramid_halves_and_keeps_constant_images() {
        let g = Gray::new(64, 48, vec![100; 64 * 48]);
        let p = pyramid(&g, 3);
        assert_eq!((p[3].w, p[3].h), (8, 6));
        assert!(p[3].data.iter().all(|&v| v == 100 << 8));
    }

    #[test]
    fn fast_finds_a_bright_square_corner() {
        let mut data = vec![20u8; 40 * 40];
        for y in 20..40 {
            for x in 20..40 {
                // A ramp breaks score ties (OpenCV's suppression is strict).
                data[y * 40 + x] = (200 - (x - 20) - (y - 20)) as u8;
            }
        }
        let g = Gray::new(40, 40, data);
        let kps = fast_window(&g, 0, 0, 40, 40, 20);
        assert!(
            kps.iter()
                .any(|&(x, y, _)| (19..=21).contains(&x) && (19..=21).contains(&y)),
            "{kps:?}"
        );
    }
}
