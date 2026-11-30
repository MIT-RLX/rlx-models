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

//! Host-side input preparation: normalization and replicate padding.

use crate::config::{IMAGENET_MEAN, IMAGENET_STD, INPUT_MULTIPLE};

/// `to_normalized_tensor`: RGB `u8` HWC → normalized f32 CHW, in the
/// reference's order (`/255`, `−mean`, `/std`).
pub fn normalize_rgb(rgb: &[u8], height: usize, width: usize) -> Vec<f32> {
    assert_eq!(
        rgb.len(),
        height * width * 3,
        "rgb is not {height}×{width}×3"
    );
    let plane = height * width;
    let mut out = vec![0f32; 3 * plane];
    for (i, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
        for c in 0..3 {
            out[c * plane + i] = (px[c] as f32 / 255.0 - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
        }
    }
    out
}

/// The padded size `predict_inverse_depth` runs at.
pub fn padded_size(height: usize, width: usize) -> (usize, usize) {
    (
        height.next_multiple_of(INPUT_MULTIPLE),
        width.next_multiple_of(INPUT_MULTIPLE),
    )
}

/// `F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")` on `frames` CHW
/// frames: the last row and column repeat into the bottom / right margin.
pub fn pad_replicate(
    x: &[f32],
    frames: usize,
    height: usize,
    width: usize,
    out_h: usize,
    out_w: usize,
) -> Vec<f32> {
    assert_eq!(x.len(), frames * 3 * height * width);
    if (out_h, out_w) == (height, width) {
        return x.to_vec();
    }
    let mut out = Vec::with_capacity(frames * 3 * out_h * out_w);
    for plane in x.chunks_exact(height * width) {
        for y in 0..out_h {
            let row = &plane[y.min(height - 1) * width..][..width];
            out.extend_from_slice(row);
            out.extend(std::iter::repeat_n(row[width - 1], out_w - width));
        }
    }
    out
}

/// Keep the top-left `height × width` of `frames` maps of `in_h × in_w`.
pub fn crop(
    x: &[f32],
    frames: usize,
    in_h: usize,
    in_w: usize,
    height: usize,
    width: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(frames * height * width);
    for map in x.chunks_exact(in_h * in_w).take(frames) {
        for y in 0..height {
            out.extend_from_slice(&map[y * in_w..][..width]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replicate_pads_bottom_and_right() {
        // One frame, 3 planes of 2×2 → 3×3.
        let x: Vec<f32> = (0..12).map(|v| v as f32).collect();
        let y = pad_replicate(&x, 1, 2, 2, 3, 3);
        assert_eq!(&y[..9], &[0., 1., 1., 2., 3., 3., 2., 3., 3.]);
        assert_eq!(crop(&y, 3, 3, 3, 2, 2), x);
    }

    #[test]
    fn padded_to_32() {
        assert_eq!(padded_size(250, 330), (256, 352));
        assert_eq!(padded_size(256, 352), (256, 352));
    }
}
