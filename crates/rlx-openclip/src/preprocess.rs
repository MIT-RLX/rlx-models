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

//! `transformers`' PIL-backed `CLIPImageProcessor`: shortest edge to the target
//! with Pillow's bicubic, centre crop, CLIP normalisation.
//!
//! `rlx_core::image_preprocess::ImagePreprocessor::clip` follows torchvision, which
//! rounds the long edge; `transformers` truncates it, which moves the crop of some
//! images by a pixel.

use anyhow::{Result, ensure};
use rlx_core::image_preprocess::{Filter, pil_resize_rgb8_exact};

pub const CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
pub const CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

/// An RGB8 image (`[h, w, 3]`) → normalised `[3, size, size]`.
pub fn preprocess_rgb(rgb: &[u8], w: usize, h: usize, size: usize) -> Result<Vec<f32>> {
    ensure!(
        w > 0 && h > 0 && rgb.len() == w * h * 3,
        "{} bytes are not a {w}x{h} RGB image",
        rgb.len()
    );
    let long = size * w.max(h) / w.min(h);
    let (dw, dh) = if w <= h { (size, long) } else { (long, size) };
    let img = pil_resize_rgb8_exact(rgb, w, h, dw, dh, Filter::Bicubic);
    let (x0, y0) = ((dw - size) / 2, (dh - size) / 2);
    let mut out = Vec::with_capacity(3 * size * size);
    for c in 0..3 {
        for y in y0..y0 + size {
            for x in x0..x0 + size {
                let v = f32::from(img[(y * dw + x) * 3 + c]) / 255.0;
                out.push((v - CLIP_MEAN[c]) / CLIP_STD[c]);
            }
        }
    }
    Ok(out)
}

/// `[3, size, size]` → patches `[grid², 3·p·p]`, each in the channel-row-column
/// order of the patch convolution's kernel.
pub fn unfold_patches(pixels: &[f32], size: usize, p: usize) -> Vec<f32> {
    let grid = size / p;
    let mut out = Vec::with_capacity(grid * grid * 3 * p * p);
    for gy in 0..grid {
        for gx in 0..grid {
            for c in 0..3 {
                for y in gy * p..(gy + 1) * p {
                    let at = (c * size + y) * size + gx * p;
                    out.extend_from_slice(&pixels[at..at + p]);
                }
            }
        }
    }
    out
}
