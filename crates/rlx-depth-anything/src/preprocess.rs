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

//! transformers' `DPTImageProcessor`: resize near a target size, normalise.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rlx_core::image_preprocess::{Filter, pil13_resize_rgb8_exact, torch_resize_rgb8_aa};
use serde_json::Value;

/// Whose 8-bit resize arithmetic to reproduce.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resampler {
    /// torchvision, what `AutoImageProcessor` runs when it is installed.
    Torchvision,
    /// Pillow 13, what it runs otherwise.
    Pillow,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Preprocess {
    /// Target height and width; `None` leaves the image as it is.
    pub size: Option<[usize; 2]>,
    /// Use one scale for both sides: the one that changes the image least.
    pub keep_aspect_ratio: bool,
    /// Round both sides to this multiple.
    pub multiple: usize,
    pub filter: Filter,
    pub resampler: Resampler,
    /// Multiplies the 8-bit values.
    pub scale: f64,
    pub mean: [f64; 3],
    pub std: [f64; 3],
}

impl Preprocess {
    pub fn from_file(path: &Path) -> Result<Self> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        serde_json::from_str(&text)
            .map_err(Into::into)
            .and_then(|v| Self::from_json(&v))
            .with_context(|| format!("in {}", path.display()))
    }

    /// A `preprocessor_config.json`.
    pub fn from_json(p: &Value) -> Result<Self> {
        let get = |key: &str| p.get(key).filter(|v| !v.is_null());
        let flag = |key: &str, default: bool| match get(key) {
            None => Ok(default),
            Some(v) => v
                .as_bool()
                .with_context(|| format!("{key}: expected true or false, got {v}")),
        };
        let count = |key: &str, v: &Value| {
            v.as_u64()
                .filter(|&n| n > 0)
                .map(|n| n as usize)
                .with_context(|| format!("{key}: expected a positive integer, got {v}"))
        };
        for key in ["image_processor_type", "feature_extractor_type"] {
            if let Some(v) = get(key) {
                ensure!(
                    v.as_str().is_some_and(|s| s.starts_with("DPT")),
                    "image processor {v} is not supported, only DPTImageProcessor"
                );
            }
        }
        for key in ["do_pad", "do_center_crop"] {
            ensure!(!flag(key, false)?, "{key} is not supported");
        }
        let size = match get("size") {
            _ if !flag("do_resize", true)? => None,
            None => Some([384, 384]),
            Some(v) => Some(match (v.get("height"), v.get("width")) {
                (Some(h), Some(w)) => [count("size", h)?, count("size", w)?],
                _ => [count("size", v)?; 2],
            }),
        };
        let filter = match get("resample").map(Value::as_u64) {
            None | Some(Some(3)) => Filter::Bicubic,
            Some(Some(2)) => Filter::Bilinear,
            _ => bail!("resample is not supported (2 bilinear, 3 bicubic)"),
        };
        let normalize = flag("do_normalize", true)?;
        let stat = |key: &str, off: f64| match get(key) {
            _ if !normalize => Ok([off; 3]),
            None => Ok([0.5; 3]),
            Some(v) => serde_json::from_value::<[f64; 3]>(v.clone())
                .with_context(|| format!("{key}: expected three numbers, got {v}")),
        };
        let out = Self {
            size,
            keep_aspect_ratio: flag("keep_aspect_ratio", false)?,
            multiple: match get("ensure_multiple_of") {
                None => 1,
                Some(v) => count("ensure_multiple_of", v)?,
            },
            filter,
            resampler: Resampler::Torchvision,
            scale: match get("rescale_factor") {
                _ if !flag("do_rescale", true)? => 1.0,
                None => 1.0 / 255.0,
                Some(v) => v
                    .as_f64()
                    .with_context(|| format!("rescale_factor: expected a number, got {v}"))?,
            },
            mean: stat("image_mean", 0.0)?,
            std: stat("image_std", 1.0)?,
        };
        ensure!(out.std.iter().all(|s| *s != 0.0), "image_std has a zero");
        Ok(out)
    }

    /// Height and width an `h` x `w` image is resized to.
    pub fn output_size(&self, h: usize, w: usize) -> Result<[usize; 2]> {
        ensure!(h > 0 && w > 0, "empty image");
        let Some([th, tw]) = self.size else {
            return Ok([h, w]);
        };
        let (mut sh, mut sw) = (th as f64 / h as f64, tw as f64 / w as f64);
        if self.keep_aspect_ratio {
            if (1.0 - sw).abs() < (1.0 - sh).abs() {
                sh = sw;
            } else {
                sw = sh;
            }
        }
        // Python's round: half to even
        let m = self.multiple;
        let side =
            |scale: f64, n: usize| (scale * n as f64 / m as f64).round_ties_even() as usize * m;
        let out = [side(sh, h), side(sw, w)];
        ensure!(
            out[0] > 0 && out[1] > 0,
            "a {w}x{h} image is too narrow: it would be resized to {}x{}",
            out[1],
            out[0]
        );
        Ok(out)
    }

    /// An RGB8 image `[h, w, 3]` to normalised `[3, h', w']`, with `[h', w']`.
    pub fn apply(&self, rgb: &[u8], h: usize, w: usize) -> Result<(Vec<f32>, [usize; 2])> {
        ensure!(
            rgb.len() == h * w * 3,
            "{} bytes are not a {w}x{h} RGB image",
            rgb.len()
        );
        let [dh, dw] = self.output_size(h, w)?;
        let resize = match self.resampler {
            Resampler::Torchvision => torch_resize_rgb8_aa,
            Resampler::Pillow => pil13_resize_rgb8_exact,
        };
        let img = resize(rgb, w, h, dw, dh, self.filter);
        let mut out = Vec::with_capacity(img.len());
        for c in 0..3 {
            let table: Vec<f32> = (0..256)
                .map(|v| ((f64::from(v) * self.scale - self.mean[c]) / self.std[c]) as f32)
                .collect();
            out.extend(
                img.iter()
                    .skip(c)
                    .step_by(3)
                    .map(|&v| table[usize::from(v)]),
            );
        }
        Ok((out, [dh, dw]))
    }
}
