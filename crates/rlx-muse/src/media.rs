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

//! Pixels and samples on the way into the encoders: the released processors'
//! resizing, video frame sampling, patch layout, and the placeholder tokens a
//! prompt spends on each input.

use anyhow::{Context, Result, bail};
use rlx_core::image_preprocess::{Filter, torch_resize_rgb8_aa};
use std::path::Path;

/// An RGB image, `[height, width, 3]` bytes.
#[derive(Debug, Clone)]
pub struct Image {
    pub height: usize,
    pub width: usize,
    pub rgb: Vec<u8>,
}

impl Image {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let img = image::open(path)
            .with_context(|| format!("muse: reading {}", path.display()))?
            .to_rgb8();
        Ok(Self {
            height: img.height() as usize,
            width: img.width() as usize,
            rgb: img.into_raw(),
        })
    }

    fn resized(&self, h: usize, w: usize) -> Self {
        if (h, w) == (self.height, self.width) {
            return self.clone();
        }
        Self {
            height: h,
            width: w,
            rgb: torch_resize_rgb8_aa(&self.rgb, self.width, self.height, w, h, Filter::Lanczos),
        }
    }
}

/// CPython's hash of the tuple `(a, b)` of small non-negative ints.
fn py_tuple_hash(a: u64, b: u64) -> u64 {
    const P1: u64 = 11_400_714_785_074_694_791;
    const P2: u64 = 14_029_467_366_897_019_727;
    const P5: u64 = 2_870_177_450_012_600_261;
    let mut acc = P5;
    for lane in [a, b] {
        acc = acc
            .wrapping_add(lane.wrapping_mul(P2))
            .rotate_left(31)
            .wrapping_mul(P1);
    }
    acc.wrapping_add(2 ^ (P5 ^ 3_527_539))
}

/// The candidates in the order CPython iterates a set of them (8 slots, at
/// most 4 entries).
fn py_set_order(items: impl IntoIterator<Item = (usize, usize)>) -> Vec<(usize, usize)> {
    let mut slots = [None; 8];
    for it in items {
        let mut perturb = py_tuple_hash(it.0 as u64, it.1 as u64);
        let mut i = (perturb & 7) as usize;
        while slots[i].is_some_and(|x| x != it) {
            perturb >>= 5;
            i = (i * 5 + 1 + (perturb & 7) as usize) & 7;
        }
        slots[i] = Some(it);
    }
    slots.into_iter().flatten().collect()
}

/// The grid of `cell`-pixel cells closest to the image's aspect ratio under
/// `max_tokens` cells, in pixels (`smart_resize`).
///
/// Any square image whose side is not a multiple of `cell` ties between two
/// grids; the released processor takes whichever its Python set lists first,
/// so that order is reproduced.
pub fn smart_resize(height: usize, width: usize, cell: usize, max_tokens: usize) -> (usize, usize) {
    let (h, w) = (height as f64, width as f64);
    let (mut gh, mut gw) = (h / cell as f64, w / cell as f64);
    let ratio = gw / gh;
    if gh * gw > max_tokens as f64 {
        gh = (max_tokens as f64 / ratio).sqrt();
        gw = gh * ratio;
    }
    let pick = |x: f64| [x.floor() as usize, x.ceil() as usize];
    let grids = pick(gh).into_iter().flat_map(|a| pick(gw).map(|b| (a, b)));
    let mut best: Option<(f64, (usize, usize))> = None;
    for (a, b) in py_set_order(grids) {
        if a < 1 || b < 1 || a * b > max_tokens {
            continue;
        }
        let off = (a as f64 / b as f64 - h / w).abs();
        if best.is_none_or(|(o, _)| off < o) {
            best = Some((off, (a, b)));
        }
    }
    let r = |x: f64| x.round_ties_even().max(1.0) as usize;
    let (a, b) = best.map_or_else(|| (r(gh), r(gw)), |(_, g)| g);
    (a * cell, b * cell)
}

/// Two frames (the same one twice for a still image) cut into patches in
/// raster order: `[gh · gw, 2 · 3 · patch²]`, (frame, channel, row, column)
/// within a patch, normalized to [−1, 1].
#[derive(Debug, Clone)]
pub struct Patches {
    pub gh: usize,
    pub gw: usize,
    pub data: Vec<f32>,
}

pub fn patchify(first: &Image, second: &Image, patch: usize) -> Result<Patches> {
    if (first.height, first.width) != (second.height, second.width) {
        bail!("muse: frames of one clip must have one size");
    }
    let (gh, gw) = (first.height / patch, first.width / patch);
    if gh * patch != first.height || gw * patch != first.width || gh * gw == 0 {
        bail!(
            "muse: {}×{} is not a grid of {patch}-pixel patches",
            first.height,
            first.width
        );
    }
    let mut data = Vec::with_capacity(gh * gw * 6 * patch * patch);
    for r in 0..gh {
        for c in 0..gw {
            for img in [first, second] {
                for ch in 0..3 {
                    for y in 0..patch {
                        let at = ((r * patch + y) * img.width + c * patch) * 3 + ch;
                        data.extend(
                            (0..patch).map(|x| (img.rgb[at + 3 * x] as f32 - 127.5) / 127.5),
                        );
                    }
                }
            }
        }
    }
    Ok(Patches { gh, gw, data })
}

/// A still image, resized under `max_tokens` output tokens of `cell` pixels.
pub fn image_patches(img: &Image, patch: usize, cell: usize, max_tokens: usize) -> Result<Patches> {
    if img.height == 0 || img.width == 0 {
        bail!("muse: empty image");
    }
    let (h, w) = smart_resize(img.height, img.width, cell, max_tokens);
    let r = img.resized(h, w);
    patchify(&r, &r, patch)
}

/// The frames a clip of `total` at `src_fps` is sampled at: at most `fps` per
/// second and `max_frames`, evenly spaced, an even number of them.
pub fn sample_frames(total: usize, src_fps: f64, fps: f64, max_frames: usize) -> Vec<usize> {
    if total == 0 {
        return Vec::new();
    }
    let n = ((total as f64 * fps / src_fps) as usize)
        .min(max_frames)
        .min(total);
    let n = (n / 2 * 2).max(2).min(total);
    // `torch.linspace(..).long()`: f32 steps from both ends, truncated.
    let (end, steps) = ((total - 1) as f32, n);
    if steps == 1 {
        return vec![0];
    }
    let step = end / (steps - 1) as f32;
    (0..steps)
        .map(|i| {
            if i < steps / 2 {
                (step * i as f32) as usize
            } else {
                (end - step * (steps - 1 - i) as f32) as usize
            }
        })
        .collect()
}

/// A clip as pairs of frames with the time of each pair's first frame.
#[derive(Debug, Clone)]
pub struct Clip {
    pub pairs: Vec<Patches>,
    pub seconds: Vec<f64>,
}

/// Resize sampled frames `(image, time)` under `max_tokens` cells and pair them
/// (an odd last frame is repeated).
pub fn clip_patches(
    frames: &[(Image, f64)],
    patch: usize,
    cell: usize,
    max_tokens: usize,
) -> Result<Clip> {
    let Some((first, _)) = frames.first() else {
        bail!("muse: empty clip");
    };
    let (h, w) = smart_resize(first.height, first.width, cell, max_tokens);
    let mut clip = Clip {
        pairs: Vec::new(),
        seconds: Vec::new(),
    };
    for pair in frames.chunks(2) {
        if pair
            .iter()
            .any(|(f, _)| (f.height, f.width) != (first.height, first.width))
        {
            bail!("muse: frames of one clip must have one size");
        }
        let a = pair[0].0.resized(h, w);
        let b = pair.get(1).map(|(f, _)| f.resized(h, w));
        clip.pairs
            .push(patchify(&a, b.as_ref().unwrap_or(&a), patch)?);
        clip.seconds.push(pair[0].1);
    }
    Ok(clip)
}

/// What the encoders returned for one input: `rows` and how the prompt
/// introduces them.
#[derive(Debug, Clone)]
pub enum Media {
    Image {
        tokens: usize,
        rows: Vec<f32>,
    },
    /// `tokens` per frame pair.
    Video {
        tokens: usize,
        seconds: Vec<f64>,
        rows: Vec<f32>,
    },
    Audio {
        tokens: usize,
        rows: Vec<f32>,
    },
}

impl Media {
    /// The text the released processor puts in the prompt for this input.
    pub fn placeholder(&self) -> String {
        match self {
            Media::Image { tokens, .. } => {
                format!(
                    "<|image_start|>{}<|image_end|>",
                    "<|patch|>".repeat(*tokens)
                )
            }
            Media::Audio { tokens, .. } => format!(
                "<|soft_audio_start|>{}<|soft_audio_end|>",
                "<|audio|>".repeat(*tokens)
            ),
            Media::Video {
                tokens, seconds, ..
            } => {
                let one = "<|video|>".repeat(*tokens);
                let parts: Vec<String> = seconds
                    .iter()
                    .map(|s| format!("Time: {s:.1}s{one}"))
                    .collect();
                format!(
                    "<|vid_start|>{}<|vid_end|>",
                    parts.join("<|vid_frame_separator|>")
                )
            }
        }
    }

    pub fn rows(&self) -> &[f32] {
        match self {
            Media::Image { rows, .. } | Media::Video { rows, .. } | Media::Audio { rows, .. } => {
                rows
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values from transformers (`scripts/muse_reference.py processors`).
    #[test]
    fn matches_the_released_processors() {
        let v: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/processors.json")).unwrap();
        for c in v["resize"].as_array().unwrap() {
            let c: Vec<usize> = c
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as usize)
                .collect();
            assert_eq!(smart_resize(c[0], c[1], c[2], c[3]), (c[4], c[5]), "{c:?}");
        }
        for c in v["linspace"].as_array().unwrap() {
            let (total, n) = (
                c[0].as_u64().unwrap() as usize,
                c[1].as_u64().unwrap() as usize,
            );
            let want: Vec<usize> = c[2]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as usize)
                .collect();
            assert_eq!(sample_frames(total, 1.0, 1.0, n), want);
        }
    }

    #[test]
    fn frames_are_even_and_cover_the_clip() {
        assert_eq!(sample_frames(1, 24.0, 2.0, 96), [0]);
        assert_eq!(sample_frames(48, 24.0, 2.0, 96), [0, 15, 31, 47]);
        let v = sample_frames(100_000, 30.0, 2.0, 96);
        assert_eq!((v.len(), v[0], v[95]), (96, 0, 99_999));
    }

    #[test]
    fn video_prompt_text() {
        let v = Media::Video {
            tokens: 2,
            seconds: vec![0.0, 1.04],
            rows: vec![],
        };
        assert_eq!(
            v.placeholder(),
            "<|vid_start|>Time: 0.0s<|video|><|video|><|vid_frame_separator|>\
             Time: 1.0s<|video|><|video|><|vid_end|>"
        );
    }
}
