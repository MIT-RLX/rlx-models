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

//! Command line.
//! Logits to label maps, class shares and pictures.

use anyhow::{Result, ensure};
use image::{DynamicImage, GrayImage, ImageBuffer, Luma, RgbImage};

/// The class of every pixel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segmentation {
    pub height: usize,
    pub width: usize,
    /// Row by row, `[height, width]`.
    pub classes: Vec<u32>,
}

/// Low and high neighbour of every output position and the weight of each, for a bilinear
/// resize with half-pixel centres. In f32 like PyTorch's kernel.
fn taps(n: usize, to: usize) -> Vec<(usize, usize, f32, f32)> {
    let scale = n as f32 / to as f32;
    (0..to)
        .map(|i| {
            let x = (scale * (i as f32 + 0.5) - 0.5).max(0.0);
            let lo = (x as usize).min(n - 1);
            let t = (x - lo as f32).clamp(0.0, 1.0);
            (lo, (lo + 1).min(n - 1), 1.0 - t, t)
        })
        .collect()
}

impl Segmentation {
    /// `post_process_semantic_segmentation` of one image: logits `[classes, h, w]` are
    /// resized bilinearly to `target` (height, width), then the largest wins, the lower id
    /// on a tie.
    pub fn from_logits(
        logits: &[f32],
        classes: usize,
        [h, w]: [usize; 2],
        target: [usize; 2],
    ) -> Result<Self> {
        ensure!(
            classes > 0 && h > 0 && w > 0 && logits.len() == classes * h * w,
            "{} logits are not [{classes}, {h}, {w}]",
            logits.len()
        );
        let [height, width] = target;
        ensure!(height > 0 && width > 0, "a {height}x{width} target");
        let (ys, xs) = (taps(h, height), taps(w, width));
        // one row of the grid at full width, for every class
        let widen = |y: usize| -> Vec<f32> {
            let mut out = Vec::with_capacity(classes * width);
            for c in 0..classes {
                let row = &logits[(c * h + y) * w..][..w];
                out.extend(xs.iter().map(|&(a, b, s, t)| row[a] * s + row[b] * t));
            }
            out
        };
        let (mut lo, mut hi) = ((usize::MAX, vec![]), (usize::MAX, vec![]));
        let mut out = Vec::with_capacity(height * width);
        let mut best = vec![0f32; width];
        let mut class = vec![0u32; width];
        for &(a, b, s, t) in &ys {
            if lo.0 != a {
                lo = if hi.0 == a {
                    std::mem::replace(&mut hi, (usize::MAX, vec![]))
                } else {
                    (a, widen(a))
                };
            }
            if hi.0 != b {
                hi = if a == b { lo.clone() } else { (b, widen(b)) };
            }
            best.fill(f32::NEG_INFINITY);
            class.fill(0);
            let rows = lo.1.chunks_exact(width).zip(hi.1.chunks_exact(width));
            for (c, (l, h)) in (0u32..).zip(rows) {
                for x in 0..width {
                    let v = l[x] * s + h[x] * t;
                    let more = v > best[x];
                    best[x] = if more { v } else { best[x] };
                    class[x] = if more { c } else { class[x] };
                }
            }
            out.extend_from_slice(&class);
        }
        Ok(Self {
            height,
            width,
            classes: out,
        })
    }

    /// The classes present and their share of the pixels, largest first.
    pub fn shares(&self) -> Vec<(usize, f64)> {
        let mut count = vec![0usize; self.classes.iter().max().map_or(0, |m| *m as usize + 1)];
        for &c in &self.classes {
            count[c as usize] += 1;
        }
        let mut out: Vec<(usize, f64)> = count
            .into_iter()
            .enumerate()
            .filter(|(_, n)| *n > 0)
            .map(|(c, n)| (c, n as f64 / self.classes.len() as f64))
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out
    }

    /// The class ids as a greyscale picture: 8 bits, or 16 if an id needs them.
    pub fn label_image(&self) -> Result<DynamicImage> {
        let (w, h) = (self.width as u32, self.height as u32);
        let max = self.classes.iter().copied().max().unwrap_or(0);
        ensure!(max <= u32::from(u16::MAX), "class {max} needs over 16 bits");
        let at = |x: u32, y: u32| self.classes[y as usize * self.width + x as usize];
        Ok(if max <= 255 {
            DynamicImage::ImageLuma8(GrayImage::from_fn(w, h, |x, y| Luma([at(x, y) as u8])))
        } else {
            DynamicImage::ImageLuma16(ImageBuffer::from_fn(w, h, |x, y| Luma([at(x, y) as u16])))
        })
    }

    /// The image with every class in its [`color`], `alpha` of 1 hiding the image.
    pub fn overlay(&self, image: &RgbImage, alpha: f32) -> Result<RgbImage> {
        ensure!(
            (image.height() as usize, image.width() as usize) == (self.height, self.width),
            "a {}x{} image under a {}x{} segmentation",
            image.height(),
            image.width(),
            self.height,
            self.width
        );
        ensure!((0.0..=1.0).contains(&alpha), "alpha {alpha} is not in 0..1");
        let mut out = image.clone();
        for (p, &c) in out.pixels_mut().zip(&self.classes) {
            for (v, over) in p.0.iter_mut().zip(color(c as usize)) {
                *v = (f32::from(*v) * (1.0 - alpha) + f32::from(over) * alpha).round() as u8;
            }
        }
        Ok(out)
    }
}

/// The PASCAL VOC colour map, starting after its black: 255 distinct colours.
pub fn color(class: usize) -> [u8; 3] {
    let id = class % 255 + 1;
    let mut out = [0u8; 3];
    for bit in 0..8 {
        for (c, v) in out.iter_mut().enumerate() {
            let on = bit * 3 + c < 8 && id >> (bit * 3 + c) & 1 == 1;
            *v |= u8::from(on) << (7 - bit);
        }
    }
    out
}
