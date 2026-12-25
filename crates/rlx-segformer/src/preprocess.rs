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
//! `preprocessor_config.json`: resize, rescale, normalise; and the same resize for
//! ground-truth label maps.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageReader};
use rlx_core::image_preprocess::{Filter, pil13_resize_rgb8_exact, torch_resize_rgb8_aa};
use serde_json::Value;

/// The target of the resize, by the `size` entry's keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resize {
    None,
    /// [height, width], whatever the aspect ratio.
    Exact([usize; 2]),
    /// The short side to `edge`, keeping the aspect ratio, unless the long side would pass
    /// `longest`.
    Shortest {
        edge: usize,
        longest: Option<usize>,
    },
    /// The largest size of the same aspect ratio within [height, width].
    Within([usize; 2]),
}

/// Whose 8-bit resize arithmetic to reproduce.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resampler {
    /// torchvision on `uint8` tensors: what transformers 5 runs when it is installed.
    Torchvision,
    /// Pillow 13: transformers' `SegformerImageProcessorPil`.
    Pillow,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Preprocess {
    pub resize: Resize,
    pub filter: Filter,
    pub resampler: Resampler,
    /// Multiplies the 8-bit values.
    pub scale: f64,
    pub mean: [f64; 3],
    pub std: [f64; 3],
    /// The dataset's label maps number the classes from 1 and use 0 for "none of them".
    /// Only [`Self::labels`] reads it: the network's class ids start at 0 either way.
    pub reduce_labels: bool,
}

fn flag(v: &Value, key: &str, default: bool) -> Result<bool> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(x) => x
            .as_bool()
            .with_context(|| format!("{key}: expected true or false, got {x}")),
    }
}

/// A list of three numbers, or one for all channels.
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

/// Old files give one integer, the side of a square.
fn resize_of(size: &Value) -> Result<Resize> {
    let n = |x: &Value| x.as_u64().filter(|&n| n > 0).map(|n| n as usize);
    let get = |k: &str| size.get(k).filter(|x| !x.is_null());
    let known = [
        "height",
        "width",
        "shortest_edge",
        "longest_edge",
        "max_height",
        "max_width",
    ];
    let out = match size {
        Value::Array(a) => match &a[..] {
            [h, w] => n(h).zip(n(w)).map(|(h, w)| Resize::Exact([h, w])),
            _ => None,
        },
        Value::Object(o) if o.keys().all(|k| known.contains(&k.as_str())) => match known.map(get) {
            [Some(h), Some(w), None, None, None, None] => {
                n(h).zip(n(w)).map(|(h, w)| Resize::Exact([h, w]))
            }
            [None, None, Some(e), None, None, None] => n(e).map(|edge| Resize::Shortest {
                edge,
                longest: None,
            }),
            [None, None, Some(e), Some(l), None, None] => {
                n(e).zip(n(l)).map(|(edge, l)| Resize::Shortest {
                    edge,
                    longest: Some(l),
                })
            }
            [None, None, None, None, Some(h), Some(w)] => {
                n(h).zip(n(w)).map(|(h, w)| Resize::Within([h, w]))
            }
            _ => None,
        },
        x => n(x).map(|n| Resize::Exact([n, n])),
    };
    out.with_context(|| format!("size {size} is not supported"))
}

impl Preprocess {
    /// Read `preprocessor_config.json` of a checkpoint folder.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        Self::from_json(&crate::config::read_json(
            &dir.join("preprocessor_config.json"),
        )?)
    }

    pub fn from_json(p: &Value) -> Result<Self> {
        // files older than image processors name a feature extractor
        for key in ["image_processor_type", "feature_extractor_type"] {
            let class = p.get(key).and_then(Value::as_str);
            ensure!(
                matches!(
                    class,
                    None | Some(
                        "SegformerImageProcessor"
                            | "SegformerImageProcessorFast"
                            | "SegformerImageProcessorPil"
                            | "SegformerFeatureExtractor"
                    )
                ),
                "{key} {class:?} is not supported"
            );
        }
        for key in ["do_pad", "do_center_crop"] {
            ensure!(!flag(p, key, false)?, "{key} is not supported");
        }
        let resize = if !flag(p, "do_resize", true)? {
            Resize::None
        } else {
            match p.get("size").filter(|s| !s.is_null()) {
                None => Resize::Exact([512, 512]),
                Some(s) => resize_of(s)?,
            }
        };
        let filter = match p.get("resample").filter(|r| !r.is_null()) {
            None => Filter::Bilinear,
            Some(r) => match r.as_u64() {
                Some(2) => Filter::Bilinear,
                Some(3) => Filter::Bicubic,
                _ => bail!("resample {r} is not supported (2 bilinear, 3 bicubic)"),
            },
        };
        let (mean, std) = if flag(p, "do_normalize", true)? {
            (
                rgb(p, "image_mean", [0.485, 0.456, 0.406])?,
                rgb(p, "image_std", [0.229, 0.224, 0.225])?,
            )
        } else {
            ([0.0; 3], [1.0; 3])
        };
        ensure!(std.iter().all(|s| *s != 0.0), "image_std has a zero");
        let scale = match p.get("rescale_factor").filter(|r| !r.is_null()) {
            _ if !flag(p, "do_rescale", true)? => 1.0,
            None => 1.0 / 255.0,
            Some(r) => r
                .as_f64()
                .filter(|r| *r != 0.0)
                .with_context(|| format!("rescale_factor {r}"))?,
        };
        Ok(Self {
            resize,
            filter,
            resampler: Resampler::Torchvision,
            scale,
            mean,
            std,
            // renamed in 2023; the new name wins
            reduce_labels: flag(p, "do_reduce_labels", flag(p, "reduce_labels", false)?)?,
        })
    }

    /// Height and width the network sees for an image of this height and width.
    pub fn output_size(&self, [h, w]: [usize; 2]) -> Result<[usize; 2]> {
        let (hf, wf) = (h as f64, w as f64);
        let out = match self.resize {
            Resize::None => [h, w],
            Resize::Exact(s) => s,
            Resize::Shortest { edge, longest } => {
                let (short, long) = (hf.min(wf), hf.max(wf));
                let mut to = [edge as f64; 2];
                if let Some(max) = longest.map(|m| m as f64)
                    && long / short * edge as f64 > max
                {
                    let raw = max * short / long;
                    // Python's round; the long side comes from the unrounded value
                    to = [raw.round_ties_even(), raw];
                }
                let short_out = to[0] as usize;
                let long_out = (to[1] * long / short) as usize;
                if h.min(w) == short_out {
                    [h, w]
                } else if w <= h {
                    [long_out, short_out]
                } else {
                    [short_out, long_out]
                }
            }
            Resize::Within([mh, mw]) => {
                let s = (mh as f64 / hf).min(mw as f64 / wf);
                [(hf * s) as usize, (wf * s) as usize]
            }
        };
        ensure!(
            !out.contains(&0),
            "a {h}x{w} image would shrink to {}x{}",
            out[0],
            out[1]
        );
        Ok(out)
    }

    /// An RGB8 image (`[h, w, 3]`) to normalised `[3, height, width]` and that size.
    pub fn apply(&self, rgb: &[u8], h: usize, w: usize) -> Result<(Vec<f32>, [usize; 2])> {
        ensure!(
            w > 0 && h > 0 && rgb.len() == w * h * 3,
            "{} bytes are not a {h}x{w} RGB image",
            rgb.len()
        );
        let to = self.output_size([h, w])?;
        let resize = match self.resampler {
            Resampler::Torchvision => torch_resize_rgb8_aa,
            Resampler::Pillow => pil13_resize_rgb8_exact,
        };
        let img = resize(rgb, w, h, to[1], to[0], self.filter);
        let mut out = Vec::with_capacity(img.len());
        // the rescaling is folded into mean and std, in f32, as the processor does it
        let by = (1.0 / self.scale) as f32;
        for c in 0..3 {
            let (m, s) = (self.mean[c] as f32 * by, self.std[c] as f32 * by);
            let table: Vec<f32> = (0..=255u8).map(|v| (f32::from(v) - m) / s).collect();
            let pixels = img.as_chunks::<3>().0;
            out.extend(pixels.iter().map(|p| table[usize::from(p[c])]));
        }
        Ok((out, to))
    }

    /// A dataset's label map (`[h, w]`) as the processor prepares it for training or
    /// scoring: with `reduce_labels` every id drops by one and 0 becomes 255 (ignored), then
    /// the nearest-neighbour resize.
    pub fn labels(&self, map: &[u32], h: usize, w: usize) -> Result<(Vec<u32>, [usize; 2])> {
        ensure!(
            w > 0 && h > 0 && map.len() == w * h,
            "{} labels are not a {h}x{w} map",
            map.len()
        );
        let to = self.output_size([h, w])?;
        let source = |n: usize, to: usize| -> Vec<usize> {
            let scale = n as f32 / to as f32;
            (0..to)
                .map(|i| (((i as f32 + 0.5) * scale) as usize).min(n - 1))
                .collect()
        };
        let (ys, xs) = (source(h, to[0]), source(w, to[1]));
        let reduce = |v: u32| match v {
            v if !self.reduce_labels => v,
            0 | 255 => 255,
            v => v - 1,
        };
        let out = ys
            .iter()
            .flat_map(|y| xs.iter().map(move |x| reduce(map[y * w + x])))
            .collect();
        Ok((out, to))
    }
}

/// Decode a JPEG or PNG file and turn it upright by its EXIF tag, as transformers'
/// `load_image` does.
pub fn open_image(path: &Path) -> Result<DynamicImage> {
    let open = || -> Result<DynamicImage> {
        let mut decoder = ImageReader::open(path)?
            .with_guessed_format()?
            .into_decoder()?;
        let turn = decoder.orientation().unwrap_or(Orientation::NoTransforms);
        let mut img = DynamicImage::from_decoder(decoder)?;
        img.apply_orientation(turn);
        Ok(img)
    };
    open().with_context(|| format!("opening {}", path.display()))
}
