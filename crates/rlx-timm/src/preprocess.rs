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

//! Each checkpoint's own evaluation transform: resize, centre crop, normalise.

use anyhow::{Context, Result, bail, ensure};
use rlx_core::image_preprocess::{
    Filter, pil_resize_rgb8_exact, pil13_resize_rgb8_exact, torch_resize_rgb8_aa,
};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resize {
    None,
    /// To [height, width], whatever the aspect ratio.
    Exact([usize; 2]),
    /// The short side to this length; the long side is truncated, not rounded.
    Shortest(usize),
}

/// Whose 8-bit resize arithmetic to reproduce.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resampler {
    /// Pillow 13: timm, and transformers' `*ImageProcessorPil` classes.
    Pillow,
    /// Pillow 12 and older. Tall images differ on some pixels, by one 8-bit level with
    /// a bilinear filter and sometimes by more with a bicubic one.
    Pillow12,
    /// torchvision on `uint8` tensors, transformers' default when it is installed.
    Torchvision,
}

/// Where a crop with an odd margin starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CropOffset {
    /// transformers.
    Floor,
    /// torchvision: Python's `round`, half to even.
    HalfEven,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Preprocess {
    pub resize: Resize,
    pub filter: Filter,
    pub resampler: Resampler,
    /// Centre crop to [height, width].
    pub crop: Option<[usize; 2]>,
    pub crop_offset: CropOffset,
    /// Multiplies the 8-bit values.
    pub scale: f64,
    pub mean: [f64; 3],
    pub std: [f64; 3],
}

fn num(v: &Value, key: &str) -> Result<Option<f64>> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(x) => {
            Ok(Some(x.as_f64().with_context(|| {
                format!("{key}: expected a number, got {x}")
            })?))
        }
    }
}

fn flag(v: &Value, key: &str, default: bool) -> Result<bool> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(x) => x
            .as_bool()
            .with_context(|| format!("{key}: expected true or false, got {x}")),
    }
}

fn rgb(v: &Value, key: &str, default: [f64; 3]) -> Result<[f64; 3]> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Array(a)) => a
            .iter()
            .map(Value::as_f64)
            .collect::<Option<Vec<f64>>>()
            .and_then(|a| a.try_into().ok())
            .with_context(|| format!("{key}: expected three numbers")),
        Some(x) => {
            Ok([x.as_f64()
                .with_context(|| format!("{key}: expected numbers, got {x}"))?; 3])
        }
    }
}

/// A size as an integer, {height, width} or {shortest_edge}.
fn size_of(v: &Value, key: &str, int_is_square: bool) -> Result<Option<Resize>> {
    let n = |x: &Value| x.as_u64().filter(|&n| n > 0).map(|n| n as usize);
    let Some(s) = v.get(key).filter(|s| !s.is_null()) else {
        return Ok(None);
    };
    let got = if let Some(x) = n(s) {
        Some(if int_is_square {
            Resize::Exact([x, x])
        } else {
            Resize::Shortest(x)
        })
    } else {
        let keys = s.as_object().map(|o| o.len());
        match (s.get("height"), s.get("width"), s.get("shortest_edge")) {
            (Some(h), Some(w), None) if keys == Some(2) => {
                n(h).zip(n(w)).map(|(h, w)| Resize::Exact([h, w]))
            }
            (None, None, Some(e)) if keys == Some(1) => n(e).map(Resize::Shortest),
            _ => None,
        }
    };
    Ok(Some(
        got.with_context(|| format!("{key} {s} is not supported"))?,
    ))
}

impl Preprocess {
    /// A `preprocessor_config.json`. Files without a class name take the one
    /// transformers assigns to the model type.
    pub fn hugging_face(model_type: &str, p: &Value) -> Result<Self> {
        let class = ["image_processor_type", "feature_extractor_type"]
            .iter()
            .find_map(|k| p.get(k)?.as_str())
            .unwrap_or(match model_type {
                "vit" => "ViTImageProcessor",
                "resnet" => "ConvNextImageProcessor",
                other => bail!("no image processor known for model_type {other:?}"),
            });
        let convnext = match class {
            "ViTImageProcessor"
            | "ViTImageProcessorFast"
            | "ViTImageProcessorPil"
            | "ViTFeatureExtractor" => false,
            "ConvNextImageProcessor"
            | "ConvNextImageProcessorFast"
            | "ConvNextImageProcessorPil"
            | "ConvNextFeatureExtractor" => true,
            other => bail!("image processor {other:?} is not supported"),
        };
        ensure!(!flag(p, "do_pad", false)?, "do_pad is not supported");
        let mut crop = None;
        let mut resize = Resize::None;
        if flag(p, "do_resize", true)? {
            if convnext {
                let e = match size_of(p, "size", false)?.unwrap_or(Resize::Shortest(384)) {
                    Resize::Shortest(e) => e,
                    other => bail!("{class} takes a shortest_edge, got {other:?}"),
                };
                // from 384 on the image is squashed, not cropped
                resize = if e < 384 {
                    let pct = num(p, "crop_pct")?.unwrap_or(224.0 / 256.0);
                    ensure!(pct > 0.0 && pct <= 1.0, "crop_pct {pct}");
                    crop = Some([e, e]);
                    Resize::Shortest((e as f64 / pct) as usize)
                } else {
                    Resize::Exact([e, e])
                };
            } else {
                resize = size_of(p, "size", true)?.unwrap_or(Resize::Exact([224, 224]));
            }
        }
        if flag(p, "do_center_crop", false)? {
            crop = match size_of(p, "crop_size", true)? {
                Some(Resize::Exact(c)) => Some(c),
                other => bail!("do_center_crop with crop_size {other:?}"),
            };
        }
        let filter = match p.get("resample").filter(|r| !r.is_null()) {
            None if convnext => Filter::Bicubic,
            None => Filter::Bilinear,
            Some(r) => match r.as_u64() {
                Some(1) => Filter::Lanczos,
                Some(2) => Filter::Bilinear,
                Some(3) => Filter::Bicubic,
                _ => bail!("resample {r} is not supported (1 Lanczos, 2 bilinear, 3 bicubic)"),
            },
        };
        let normalize = flag(p, "do_normalize", true)?;
        let stat = |key: &str, off: f64| -> Result<[f64; 3]> {
            if normalize {
                rgb(p, key, [0.5; 3])
            } else {
                Ok([off; 3])
            }
        };
        let out = Self {
            resize,
            filter,
            resampler: Resampler::Pillow,
            crop,
            crop_offset: CropOffset::Floor,
            scale: if flag(p, "do_rescale", true)? {
                num(p, "rescale_factor")?.unwrap_or(1.0 / 255.0)
            } else {
                1.0
            },
            mean: stat("image_mean", 0.0)?,
            std: stat("image_std", 1.0)?,
        };
        ensure!(out.std.iter().all(|s| *s != 0.0), "image_std has a zero");
        Ok(out)
    }

    /// timm's evaluation transform for a `pretrained_cfg`.
    pub fn timm(p: &Value, test_size: bool) -> Result<Self> {
        let pick = |test: &'static str, base: &'static str| {
            if test_size && p.get(test).is_some_and(|v| !v.is_null()) {
                test
            } else {
                base
            }
        };
        let key = pick("test_input_size", "input_size");
        let size: Vec<u64> = match p.get(key) {
            None => vec![3, 224, 224],
            Some(v) => serde_json::from_value(v.clone()).with_context(|| format!("{key}: {v}"))?,
        };
        let [3, h, w] = size[..] else {
            bail!("{key} {size:?} is not [3, height, width]");
        };
        let size = [h as usize, w as usize];
        ensure!(h > 0 && w > 0, "{key} {size:?}");
        let pct = num(p, pick("test_crop_pct", "crop_pct"))?.unwrap_or(0.875);
        ensure!(pct > 0.0 && pct <= 1.0, "crop_pct {pct} is not supported");
        let scaled = size.map(|n| (n as f64 / pct).floor() as usize);
        let text = |key: &str, default: &'static str| -> Result<String> {
            match p.get(key).filter(|v| !v.is_null()) {
                None => Ok(default.into()),
                Some(v) => Ok(v
                    .as_str()
                    .with_context(|| format!("{key}: expected a string, got {v}"))?
                    .into()),
            }
        };
        let resize = match text("crop_mode", "center")?.as_str() {
            "center" => {
                ensure!(
                    h == w,
                    "center crop to a non-square {size:?} is not supported"
                );
                Resize::Shortest(scaled[0])
            }
            "squash" => Resize::Exact(scaled),
            other => bail!("crop_mode {other:?} is not supported"),
        };
        let filter = match text("interpolation", "bicubic")?.as_str() {
            "bicubic" => Filter::Bicubic,
            "bilinear" => Filter::Bilinear,
            "lanczos" => Filter::Lanczos,
            other => bail!("interpolation {other:?} is not supported"),
        };
        let out = Self {
            resize,
            filter,
            resampler: Resampler::Pillow,
            crop: Some(size),
            crop_offset: CropOffset::HalfEven,
            scale: 1.0 / 255.0,
            mean: rgb(p, "mean", [0.485, 0.456, 0.406])?,
            std: rgb(p, "std", [0.229, 0.224, 0.225])?,
        };
        ensure!(out.std.iter().all(|s| *s != 0.0), "std has a zero");
        Ok(out)
    }

    /// Height and width of every output.
    pub fn output_size(&self) -> Result<[usize; 2]> {
        match (self.crop, self.resize) {
            (Some(c), _) | (None, Resize::Exact(c)) => Ok(c),
            _ => bail!("preprocessing without a fixed output size is not supported"),
        }
    }

    /// An RGB8 image (`[h, w, 3]`) → normalised `[3, height, width]`.
    pub fn apply(&self, rgb: &[u8], w: usize, h: usize) -> Result<Vec<f32>> {
        ensure!(
            w > 0 && h > 0 && rgb.len() == w * h * 3,
            "{} bytes are not a {w}x{h} RGB image",
            rgb.len()
        );
        let [dh, dw] = match self.resize {
            Resize::None => [h, w],
            Resize::Exact(s) => s,
            Resize::Shortest(s) => {
                let long = s * w.max(h) / w.min(h);
                if w <= h { [long, s] } else { [s, long] }
            }
        };
        let img = match self.resampler {
            Resampler::Pillow => pil13_resize_rgb8_exact(rgb, w, h, dw, dh, self.filter),
            Resampler::Pillow12 => pil_resize_rgb8_exact(rgb, w, h, dw, dh, self.filter),
            Resampler::Torchvision => {
                ensure!(
                    self.filter != Filter::Lanczos,
                    "torchvision has no Lanczos resize for tensors"
                );
                torch_resize_rgb8_aa(rgb, w, h, dw, dh, self.filter)
            }
        };
        let [ch, cw] = self.output_size()?;
        ensure!(
            ch <= dh && cw <= dw,
            "cannot crop {cw}x{ch} from a {dw}x{dh} image"
        );
        let offset = |margin: usize| match self.crop_offset {
            CropOffset::Floor => margin / 2,
            // an odd margin 2k + 1 rounds to the even one of k, k + 1
            CropOffset::HalfEven => margin / 2 + usize::from(margin % 4 == 3),
        };
        let (y0, x0) = (offset(dh - ch), offset(dw - cw));
        let mut out = Vec::with_capacity(3 * ch * cw);
        for c in 0..3 {
            let table: Vec<f32> = (0..256)
                .map(|v| ((f64::from(v) * self.scale - self.mean[c]) / self.std[c]) as f32)
                .collect();
            for y in y0..y0 + ch {
                let row = &img[(y * dw + x0) * 3..(y * dw + x0 + cw) * 3];
                out.extend(
                    row.as_chunks::<3>()
                        .0
                        .iter()
                        .map(|p| table[usize::from(p[c])]),
                );
            }
        }
        Ok(out)
    }
}
