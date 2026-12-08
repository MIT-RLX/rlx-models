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

//! Image preparation from the card's examples:
//! `ImageOps.pad(flatten_alpha(ImageOps.exif_transpose(image)), (2048, 2048),
//! BICUBIC, color=(127, 127, 127))`, then the plain `[-1, 1]` transform.
//!
//! The only step [`rlx_unlimited_ocr::preprocess`] lacks is the alpha
//! flattening: dropping alpha keeps whatever colour sits under transparent
//! pixels, usually black, where the card composites onto white.

use crate::config::IMAGE_SIZE;
use anyhow::Result;
use image::{DynamicImage, GenericImageView, RgbImage};
use rlx_unlimited_ocr::preprocess::{
    PAD_COLOR, PreprocessedImage, load_image_exif_corrected, pad_to_square, rgb_to_chw_normalized,
};
use std::path::Path;

/// `flatten_alpha`: composite onto white when the image has alpha, as PIL's
/// `white.paste(rgba, mask=alpha)` does (rounded `x * a / 255` blend).
pub fn flatten_alpha(image: &DynamicImage) -> RgbImage {
    if !image.color().has_alpha() {
        return image.to_rgb8();
    }
    let rgba = image.to_rgba8();
    let mut out = RgbImage::new(rgba.width(), rgba.height());
    for (dst, src) in out.pixels_mut().zip(rgba.pixels()) {
        let a = src[3] as u32;
        for c in 0..3 {
            let t = src[c] as u32 * a + 255 * (255 - a) + 128;
            dst[c] = ((t + (t >> 8)) >> 8) as u8;
        }
    }
    out
}

/// Prepare one decoded image: flatten alpha, letterbox to [`IMAGE_SIZE`].
pub fn preprocess(image: &DynamicImage) -> PreprocessedImage {
    let (orig_w, orig_h) = image.dimensions();
    let flat = DynamicImage::ImageRgb8(flatten_alpha(image));
    let view = pad_to_square(&flat, IMAGE_SIZE, PAD_COLOR);
    PreprocessedImage {
        global: rgb_to_chw_normalized(&view),
        global_size: IMAGE_SIZE,
        tiles: Vec::new(),
        tile_size: 0,
        spatial_crop: [1, 1],
        orig_w,
        orig_h,
    }
}

/// [`preprocess`] from a file, EXIF orientation applied.
pub fn preprocess_path(path: &Path) -> Result<PreprocessedImage> {
    Ok(preprocess(&load_image_exif_corrected(path)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgba, RgbaImage};

    #[test]
    fn transparent_pixels_become_white_not_black() {
        let mut img = RgbaImage::new(2, 1);
        img.put_pixel(0, 0, Rgba([0, 0, 0, 0]));
        img.put_pixel(1, 0, Rgba([10, 200, 30, 255]));
        let flat = flatten_alpha(&DynamicImage::ImageRgba8(img));
        assert_eq!(flat.get_pixel(0, 0).0, [255, 255, 255]);
        assert_eq!(flat.get_pixel(1, 0).0, [10, 200, 30]);
    }

    #[test]
    fn half_alpha_blends_like_pil() {
        // PIL: white.paste((0, 100, 255, 128)) -> (127, 177, 255).
        let img = RgbaImage::from_pixel(1, 1, Rgba([0, 100, 255, 128]));
        let flat = flatten_alpha(&DynamicImage::ImageRgba8(img));
        assert_eq!(flat.get_pixel(0, 0).0, [127, 177, 255]);
    }

    #[test]
    fn wide_image_is_letterboxed_to_one_2048_view() {
        let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(400, 100, image::Rgb([255; 3])));
        let pre = preprocess(&img);
        assert_eq!(pre.global_size, IMAGE_SIZE);
        assert_eq!(pre.global.len(), 3 * 2048 * 2048);
        assert!(pre.tiles.is_empty());
        assert_eq!((pre.orig_w, pre.orig_h), (400, 100));
        // Top row is the gray pad (127 -> -0.0039), the centre row the image (1.0).
        let (top, mid) = (pre.global[0], pre.global[1024 * 2048 + 1024]);
        assert!((top - (127.0 / 255.0 - 0.5) / 0.5).abs() < 1e-6, "{top}");
        assert!((mid - 1.0).abs() < 1e-6, "{mid}");
    }
}
