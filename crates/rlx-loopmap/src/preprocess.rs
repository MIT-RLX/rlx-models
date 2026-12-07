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

//! `loopmap.load_images`: EXIF-oriented RGB, resized with Pillow's bicubic
//! filter to a patch-aligned size whose long side is `long_side` (512).

use anyhow::{Context, Result, bail};
use image::{DynamicImage, ImageDecoder, metadata::Orientation};
use rlx_core::image_preprocess::{Filter, pil_resize_rgb8_exact};
use std::path::Path;

/// `inference_size_hw`: a patch-aligned `(height, width)` preserving the
/// aspect ratio up to rounding (half up).
pub fn inference_size(
    height: usize,
    width: usize,
    long_side: usize,
    patch: usize,
) -> (usize, usize) {
    let scale = long_side as f64 / height.max(width) as f64;
    let side = |s: usize| {
        let v = ((s as f64 * scale / patch as f64) + 0.5).floor() as usize * patch;
        v.max(patch)
    };
    (side(height), side(width))
}

/// Images in `[0, 1]`, `[F, 3, H, W]`, plus `(H, W)`. Every image takes the
/// first image's size; aspect ratios must agree within 1 % (the release's
/// `strict` policy).
pub fn load_images(
    paths: &[impl AsRef<Path>],
    long_side: usize,
    patch: usize,
) -> Result<(Vec<f32>, usize, usize)> {
    if paths.is_empty() {
        bail!("no images");
    }
    let mut size: Option<(usize, usize, f64)> = None;
    let mut out = Vec::new();
    for p in paths {
        let p = p.as_ref();
        let img = open_oriented(p)?.to_rgb8();
        let (w, h) = (img.width() as usize, img.height() as usize);
        let ratio = w as f64 / h as f64;
        let (th, tw) = match size {
            None => {
                let (th, tw) = inference_size(h, w, long_side, patch);
                size = Some((th, tw, ratio));
                (th, tw)
            }
            Some((th, tw, r0)) => {
                if (ratio - r0).abs() > 0.01 * ratio.abs().max(r0.abs()) {
                    bail!(
                        "{} differs in aspect ratio from the first image; crop the images to one aspect first",
                        p.display()
                    );
                }
                (th, tw)
            }
        };
        let resized = pil_resize_rgb8_exact(img.as_raw(), w, h, tw, th, Filter::Bicubic);
        let hw = th * tw;
        let base = out.len();
        out.resize(base + 3 * hw, 0.0);
        for (i, px) in resized.as_chunks::<3>().0.iter().enumerate() {
            for c in 0..3 {
                out[base + c * hw + i] = px[c] as f32 / 255.0;
            }
        }
    }
    let (h, w, _) = size.expect("at least one image");
    Ok((out, h, w))
}

/// `Image.open` + `ImageOps.exif_transpose`.
fn open_oriented(path: &Path) -> Result<DynamicImage> {
    let reader = image::ImageReader::open(path)
        .with_context(|| format!("open {}", path.display()))?
        .with_guessed_format()
        .with_context(|| format!("guess format of {}", path.display()))?;
    let mut decoder = reader
        .into_decoder()
        .with_context(|| format!("decode {}", path.display()))?;
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let mut img = DynamicImage::from_decoder(decoder)
        .with_context(|| format!("decode {}", path.display()))?;
    img.apply_orientation(orientation);
    Ok(img)
}
