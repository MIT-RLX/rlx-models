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

//! `transformers`' PIL-backed `CLIPImageProcessor` (`CLIPImageProcessorPil`), bit for
//! bit: transparency over white, Pillow's resize, centre crop, rescale, normalise.
//!
//! `rlx_core::image_preprocess::ImagePreprocessor::clip` follows torchvision, which
//! rounds the long edge; `transformers` truncates it, which moves some crops by a pixel.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use image::{ColorType, DynamicImage};
use rlx_core::image_preprocess::{Filter, pil13_resize_rgb8_exact};
use serde_json::Value;

pub const CLIP_MEAN: [f64; 3] = [0.48145466, 0.4578275, 0.40821073];
pub const CLIP_STD: [f64; 3] = [0.26862954, 0.26130258, 0.27577711];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resize {
    /// Shortest edge to this length, keeping the aspect ratio.
    Shortest(usize),
    /// To exactly (height, width).
    Exact(usize, usize),
}

/// `preprocessor_config.json`. A step that is `None` is skipped.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageProcessor {
    pub resize: Option<Resize>,
    pub filter: Filter,
    /// (height, width); smaller images are padded with black.
    pub crop: Option<(usize, usize)>,
    pub rescale: Option<f64>,
    /// Mean and standard deviation by channel.
    pub normalize: Option<([f64; 3], [f64; 3])>,
}

impl ImageProcessor {
    /// CLIP's processing for `size × size` inputs.
    pub fn new(size: usize) -> Self {
        Self {
            resize: Some(Resize::Shortest(size)),
            filter: Filter::Bicubic,
            crop: Some((size, size)),
            rescale: Some(1.0 / 255.0),
            normalize: Some((CLIP_MEAN, CLIP_STD)),
        }
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let text = rlx_core::weight_map::read_file_to_string(p)
            .with_context(|| format!("reading {}", p.display()))?;
        Self::from_json(&text).with_context(|| format!("parsing {}", p.display()))
    }

    /// Absent keys take `CLIPImageProcessor`'s defaults.
    pub fn from_json(text: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(text)?;
        let get = |k: &str| v.get(k).filter(|x| !x.is_null());
        let flag = |k: &str, default: bool| match get(k) {
            None => Ok(default),
            Some(x) => x.as_bool().with_context(|| format!("{k}: {x}")),
        };
        ensure!(!flag("do_pad", false)?, "do_pad is not supported");
        ensure!(
            flag("do_convert_rgb", true)?,
            "do_convert_rgb: false is not supported"
        );
        let three = |k: &str, default: [f64; 3]| -> Result<[f64; 3]> {
            let Some(x) = get(k) else { return Ok(default) };
            if let Some(x) = x.as_f64() {
                return Ok([x; 3]);
            }
            let a: Vec<f64> = serde_json::from_value(x.clone()).with_context(|| k.to_string())?;
            a.try_into()
                .map_err(|a| anyhow::anyhow!("{k}: 3 values expected, got {a:?}"))
        };
        let d = Self::new(224);
        Ok(Self {
            resize: if flag("do_resize", true)? {
                match get("size") {
                    None => d.resize,
                    Some(s) => Some(match edges(s, "size")? {
                        (Some(s), None) => Resize::Shortest(s),
                        (None, Some((h, w))) => Resize::Exact(h, w),
                        _ => bail!("size: {s} is not supported"),
                    }),
                }
            } else {
                None
            },
            filter: match get("resample").map(|r| (r, r.as_u64())) {
                None | Some((_, Some(3))) => Filter::Bicubic,
                Some((_, Some(1))) => Filter::Lanczos,
                Some((_, Some(2))) => Filter::Bilinear,
                Some((r, _)) => bail!("resample: {r} is not supported"),
            },
            crop: if flag("do_center_crop", true)? {
                match get("crop_size") {
                    None => d.crop,
                    Some(s) => Some(match edges(s, "crop_size")? {
                        (Some(s), None) => (s, s),
                        (None, Some(hw)) => hw,
                        _ => bail!("crop_size: {s} is not supported"),
                    }),
                }
            } else {
                None
            },
            rescale: match (flag("do_rescale", true)?, get("rescale_factor")) {
                (false, _) => None,
                (true, None) => d.rescale,
                (true, Some(x)) => Some(x.as_f64().context("rescale_factor")?),
            },
            normalize: if flag("do_normalize", true)? {
                Some((
                    three("image_mean", CLIP_MEAN)?,
                    three("image_std", CLIP_STD)?,
                ))
            } else {
                None
            },
        })
    }

    /// An image of any size → `(height, width, [3, height, width])`.
    pub fn process(&self, im: &DynamicImage) -> Result<(usize, usize, Vec<f32>)> {
        let (w, h) = (im.width() as usize, im.height() as usize);
        self.process_rgb(&to_rgb(im)?, w, h)
    }

    /// As [`Self::process`], from RGB8 `[h, w, 3]`.
    pub fn process_rgb(&self, rgb: &[u8], w: usize, h: usize) -> Result<(usize, usize, Vec<f32>)> {
        ensure!(
            w > 0 && h > 0 && rgb.len() == w * h * 3,
            "{} bytes are not a {w}x{h} RGB image",
            rgb.len()
        );
        let (dh, dw) = match self.resize {
            None => (h, w),
            Some(Resize::Exact(dh, dw)) => (dh, dw),
            Some(Resize::Shortest(s)) if w <= h => (s * h / w, s),
            Some(Resize::Shortest(s)) => (s, s * w / h),
        };
        ensure!(dh > 0 && dw > 0, "resize to {dw}x{dh}");
        let resized;
        let img = if (dh, dw) == (h, w) {
            rgb
        } else {
            resized = pil13_resize_rgb8_exact(rgb, w, h, dw, dh, self.filter);
            &resized
        };
        let (ch, cw) = self.crop.unwrap_or((dh, dw));
        let (ys, xs) = (crop_offset(dh, ch), crop_offset(dw, cw));
        let mut out = Vec::with_capacity(3 * ch * cw);
        for c in 0..3 {
            // one entry per 8-bit value: numpy rescales in f64, then works in f32
            let lut: Vec<f32> = (0..256u32)
                .map(|p| {
                    let v = self.rescale.map_or(p as f32, |f| (f64::from(p) * f) as f32);
                    match &self.normalize {
                        None => v,
                        Some((mean, std)) => (v - mean[c] as f32) / std[c] as f32,
                    }
                })
                .collect();
            for y in 0..ch as isize {
                for x in 0..cw as isize {
                    let (sy, sx) = (y + ys, x + xs);
                    let inside = sy >= 0 && sx >= 0 && sy < dh as isize && sx < dw as isize;
                    let p = if inside {
                        img[(sy as usize * dw + sx as usize) * 3 + c]
                    } else {
                        0
                    };
                    out.push(lut[usize::from(p)]);
                }
            }
        }
        Ok((ch, cw, out))
    }
}

/// `(shortest_edge, (height, width))` of a size entry; an integer is a shortest edge.
fn edges(v: &Value, what: &str) -> Result<(Option<usize>, Option<(usize, usize)>)> {
    let int = |x: &Value| {
        let n = x.as_u64().filter(|&n| n > 0);
        n.map(|n| n as usize)
            .with_context(|| format!("{what}: {v} is not supported"))
    };
    let Some(o) = v.as_object() else {
        return Ok((Some(int(v)?), None));
    };
    let mut keys: Vec<&str> = o
        .iter()
        .filter(|(_, x)| !x.is_null())
        .map(|(k, _)| k.as_str())
        .collect();
    keys.sort_unstable();
    match keys[..] {
        ["shortest_edge"] => Ok((Some(int(&o["shortest_edge"])?), None)),
        ["height", "width"] => Ok((None, Some((int(&o["height"])?, int(&o["width"])?)))),
        _ => bail!("{what}: {v} is not supported"),
    }
}

/// First source row of a centre crop of `crop` out of `n`; negative when it is padded.
fn crop_offset(n: usize, crop: usize) -> isize {
    let (n, crop) = (n as isize, crop as isize);
    // transformers: floor((n - crop) / 2) on both sides of zero
    (n - crop).div_euclid(2)
}

/// `transformers`' `convert_to_rgb`: transparency is composited over white.
fn to_rgb(im: &DynamicImage) -> Result<Vec<u8>> {
    // Pillow keeps the high byte of 16-bit colour, and clips 16-bit grey at 255
    let high = |v: Vec<u16>| v.into_iter().map(|x| (x >> 8) as u8).collect::<Vec<u8>>();
    Ok(match im.color() {
        ColorType::L8 | ColorType::Rgb8 => im.to_rgb8().into_raw(),
        ColorType::La8 | ColorType::Rgba8 => over_white(im.to_rgba8().as_raw()),
        ColorType::Rgb16 => high(im.to_rgb16().into_raw()),
        ColorType::Rgba16 => over_white(&high(im.to_rgba16().into_raw())),
        c => bail!("{c:?} images are not supported: convert to 8 bits per channel"),
    })
}

/// Pillow's `Image.alpha_composite` over opaque white.
fn over_white(rgba: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgba.len() / 4 * 3);
    for p in rgba.as_chunks::<4>().0 {
        let a = u32::from(p[3]) << 7;
        for &c in &p[..3] {
            let t = u32::from(c) * a + 255 * ((255 << 7) - a) + (0x80 << 7);
            out.push(((((t >> 8) + t) >> 8) >> 7) as u8);
        }
    }
    out
}

/// `[3, size, size]` → patches `[grid², 3·p·p]`, each in the channel-row-column order
/// of the patch convolution's kernel.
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
