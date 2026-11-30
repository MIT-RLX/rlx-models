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

//! A planar CHW `f32` image and the few host operations the dream loop needs.

use anyhow::{Result, ensure};

/// A CHW image, row-major per channel. Values are `[0, 1]` in the dream loop;
/// differences (the octave detail) may be negative.
#[derive(Clone, Debug, PartialEq)]
pub struct Planar {
    pub channels: usize,
    pub height: usize,
    pub width: usize,
    pub data: Vec<f32>,
}

impl Planar {
    pub fn new(channels: usize, height: usize, width: usize, data: Vec<f32>) -> Result<Self> {
        ensure!(
            data.len() == channels * height * width,
            "{} values for a {channels}x{height}x{width} image",
            data.len()
        );
        Ok(Self {
            channels,
            height,
            width,
            data,
        })
    }

    fn plane(&self, c: usize) -> &[f32] {
        &self.data[c * self.height * self.width..][..self.height * self.width]
    }

    /// Bilinear resize with half-pixel centres (`align_corners=False`). Pure
    /// interpolation, no antialiasing — the octave ratio is small enough that
    /// the original recipe's order-1 zoom is what is wanted.
    pub fn resize(&self, height: usize, width: usize) -> Self {
        if height == self.height && width == self.width {
            return self.clone();
        }
        let axis = |src: usize, dst: usize| -> Vec<(usize, usize, f32)> {
            let ratio = src as f32 / dst as f32;
            (0..dst)
                .map(|i| {
                    let p = ((i as f32 + 0.5) * ratio - 0.5).clamp(0.0, (src - 1) as f32);
                    let lo = p.floor() as usize;
                    let hi = (lo + 1).min(src - 1);
                    (lo, hi, p - lo as f32)
                })
                .collect()
        };
        let ys = axis(self.height, height);
        let xs = axis(self.width, width);
        let mut data = Vec::with_capacity(self.channels * height * width);
        for c in 0..self.channels {
            let p = self.plane(c);
            for &(y0, y1, fy) in &ys {
                let (r0, r1) = (&p[y0 * self.width..], &p[y1 * self.width..]);
                for &(x0, x1, fx) in &xs {
                    let top = r0[x0] + (r0[x1] - r0[x0]) * fx;
                    let bottom = r1[x0] + (r1[x1] - r1[x0]) * fx;
                    data.push(top + (bottom - top) * fy);
                }
            }
        }
        Self {
            channels: self.channels,
            height,
            width,
            data,
        }
    }

    /// Circular shift by `(dy, dx)` (numpy `roll`).
    pub fn roll(&mut self, dy: i64, dx: i64) {
        if dy == 0 && dx == 0 {
            return;
        }
        let (h, w) = (self.height as i64, self.width as i64);
        let mut out = vec![0.0; self.data.len()];
        for c in 0..self.channels {
            let base = c * self.height * self.width;
            for y in 0..h {
                let sy = (y - dy).rem_euclid(h);
                for x in 0..w {
                    let sx = (x - dx).rem_euclid(w);
                    out[base + (y * w + x) as usize] = self.data[base + (sy * w + sx) as usize];
                }
            }
        }
        self.data = out;
    }

    /// The `h × w` window at `(y0, x0)`.
    pub fn crop(&self, y0: usize, x0: usize, h: usize, w: usize) -> Self {
        let mut data = Vec::with_capacity(self.channels * h * w);
        for c in 0..self.channels {
            let p = self.plane(c);
            for y in y0..y0 + h {
                data.extend_from_slice(&p[y * self.width + x0..][..w]);
            }
        }
        Self {
            channels: self.channels,
            height: h,
            width: w,
            data,
        }
    }

    /// Scaled down (never up) so the long side is at most `max`.
    pub fn fit_within(&self, max: usize) -> Self {
        let long = self.height.max(self.width);
        if max == 0 || long <= max {
            return self.clone();
        }
        let f = max as f32 / long as f32;
        self.resize(
            ((self.height as f32 * f).round() as usize).max(1),
            ((self.width as f32 * f).round() as usize).max(1),
        )
    }

    /// Grey-ish coloured noise, smoothed by upsampling a coarse grid — a
    /// starting point for dreaming without an image (feature visualization).
    /// Per-pixel noise makes the dream lock onto pixel-scale speckle.
    pub fn smooth_noise(height: usize, width: usize, seed: u64) -> Self {
        let (gh, gw) = (height / 24 + 2, width / 24 + 2);
        let mut s = seed.max(1);
        let data = (0..3 * gh * gw)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                0.5 + 0.12 * ((s >> 33) as f32 / (1u64 << 31) as f32 - 0.5)
            })
            .collect();
        Self {
            channels: 3,
            height: gh,
            width: gw,
            data,
        }
        .resize(height, width)
    }

    /// Images of one size in a grid, `cols` wide, with a `gap`-pixel white
    /// border.
    pub fn contact_sheet(panels: &[Planar], cols: usize, gap: usize) -> Self {
        let (ph, pw) = (panels[0].height, panels[0].width);
        let cols = cols.clamp(1, panels.len());
        let rows = panels.len().div_ceil(cols);
        let (h, w) = (rows * ph + (rows + 1) * gap, cols * pw + (cols + 1) * gap);
        let mut data = vec![1.0f32; 3 * h * w];
        for (i, p) in panels.iter().enumerate() {
            let p = p.resize(ph, pw);
            let (y0, x0) = (gap + (i / cols) * (ph + gap), gap + (i % cols) * (pw + gap));
            for c in 0..3 {
                for y in 0..ph {
                    let src = &p.data[(c * ph + y) * pw..][..pw];
                    let dst = (c * h + y0 + y) * w + x0;
                    data[dst..dst + pw].copy_from_slice(src);
                }
            }
        }
        Self {
            channels: 3,
            height: h,
            width: w,
            data,
        }
    }

    /// Grow to `h × w` (≥ the current size) by repeating the last row and
    /// column.
    pub fn pad_edge(&self, h: usize, w: usize) -> Self {
        assert!(
            h >= self.height && w >= self.width,
            "pad_edge cannot shrink"
        );
        let mut data = Vec::with_capacity(self.channels * h * w);
        for c in 0..self.channels {
            let p = self.plane(c);
            for y in 0..h {
                let row = &p[y.min(self.height - 1) * self.width..][..self.width];
                data.extend_from_slice(row);
                data.extend(std::iter::repeat_n(row[self.width - 1], w - self.width));
            }
        }
        Self {
            channels: self.channels,
            height: h,
            width: w,
            data,
        }
    }

    fn zip(&self, other: &Self, f: impl Fn(f32, f32) -> f32) -> Self {
        assert_eq!(
            (self.channels, self.height, self.width),
            (other.channels, other.height, other.width),
            "image shapes differ"
        );
        Self {
            data: self
                .data
                .iter()
                .zip(&other.data)
                .map(|(a, b)| f(*a, *b))
                .collect(),
            ..self.clone()
        }
    }

    pub fn add(&self, other: &Self) -> Self {
        self.zip(other, |a, b| a + b)
    }

    pub fn sub(&self, other: &Self) -> Self {
        self.zip(other, |a, b| a - b)
    }

    /// Load any format the `image` crate reads (JPEG/PNG) as RGB in `[0, 1]`.
    #[cfg(feature = "image-io")]
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self> {
        use anyhow::Context;
        let path = path.as_ref();
        let rgb = ::image::open(path)
            .with_context(|| format!("opening {}", path.display()))?
            .to_rgb8();
        Ok(Self::from_rgb8(&rgb))
    }

    #[cfg(feature = "image-io")]
    pub fn from_rgb8(rgb: &::image::RgbImage) -> Self {
        let (w, h) = (rgb.width() as usize, rgb.height() as usize);
        let mut data = vec![0.0; 3 * h * w];
        for (x, y, px) in rgb.enumerate_pixels() {
            for c in 0..3 {
                data[(c * h + y as usize) * w + x as usize] = px[c] as f32 / 255.0;
            }
        }
        Self {
            channels: 3,
            height: h,
            width: w,
            data,
        }
    }

    #[cfg(feature = "image-io")]
    pub fn to_rgb8(&self) -> ::image::RgbImage {
        let (h, w) = (self.height, self.width);
        ::image::RgbImage::from_fn(w as u32, h as u32, |x, y| {
            let px = |c: usize| {
                let v = self.data[(c * h + y as usize) * w + x as usize];
                (v.clamp(0.0, 1.0) * 255.0).round() as u8
            };
            ::image::Rgb([px(0), px(1), px(2)])
        })
    }

    /// Save as PNG/JPEG (by extension), clamping to `[0, 1]`.
    #[cfg(feature = "image-io")]
    pub fn save(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        use anyhow::Context;
        let path = path.as_ref();
        self.to_rgb8()
            .save(path)
            .with_context(|| format!("writing {}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(h: usize, w: usize) -> Planar {
        Planar::new(3, h, w, (0..3 * h * w).map(|i| i as f32).collect()).unwrap()
    }

    #[test]
    fn roll_round_trips() {
        let a = ramp(5, 7);
        let mut b = a.clone();
        b.roll(2, -3);
        assert_ne!(a, b);
        b.roll(-2, 3);
        assert_eq!(a, b);
    }

    #[test]
    fn resize_identity_and_constant() {
        let a = ramp(6, 9);
        assert_eq!(a.resize(6, 9), a);
        let c = Planar::new(3, 4, 4, vec![0.25; 48]).unwrap();
        assert!(c.resize(7, 3).data.iter().all(|v| (v - 0.25).abs() < 1e-7));
    }

    #[test]
    fn crop_reads_the_window() {
        let a = ramp(4, 5);
        let c = a.crop(1, 2, 2, 3);
        assert_eq!(c.data[..3], [7.0, 8.0, 9.0]);
        assert_eq!(c.data[6], 27.0);
    }
}
