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

//! Pictures and videos to patches.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use image::ImageDecoder;
use rlx_core::image_preprocess::{Filter, torch_resize_rgb8_aa};

use crate::config::{FRAMES, Limits, MERGE, VisionConfig};

/// Longest side of a picture that is accepted.
const MAX_SIDE: usize = 1 << 16;
/// Frame rate assumed for a video that does not state one.
pub const DEFAULT_FPS: f64 = 24.0;

/// An RGB picture, row by row.
#[derive(Clone, Debug, PartialEq)]
pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

impl Picture {
    /// Read a picture file and turn it as its EXIF data say. Transparency is dropped.
    pub fn open(path: &Path) -> Result<Self> {
        let context = || format!("reading {}", path.display());
        let reader = image::ImageReader::open(path).and_then(|r| r.with_guessed_format());
        let mut decoder = reader
            .with_context(context)?
            .into_decoder()
            .with_context(context)?;
        let turn = decoder.orientation().with_context(context)?;
        // The limits of a reader do not reach a decoder taken out of it.
        decoder
            .set_limits(image::Limits::default())
            .with_context(context)?;
        let mut picture = image::DynamicImage::from_decoder(decoder).with_context(context)?;
        picture.apply_orientation(turn);
        let rgb = picture.to_rgb8();
        Ok(Self {
            width: rgb.width() as usize,
            height: rgb.height() as usize,
            rgb: rgb.into_raw(),
        })
    }

    pub(crate) fn check(&self) -> Result<()> {
        let (w, h) = (self.width, self.height);
        ensure!(
            (1..=MAX_SIDE).contains(&w) && (1..=MAX_SIDE).contains(&h),
            "a picture of {w} x {h} pixels"
        );
        ensure!(
            self.rgb.len() == w * h * 3,
            "a picture of {w} x {h} pixels has {} bytes, expected {}",
            self.rgb.len(),
            w * h * 3
        );
        Ok(())
    }
}

/// Frames of a video.
#[derive(Clone, Debug, PartialEq)]
pub struct Video {
    pub frames: Vec<Picture>,
    /// Frames per second, [`DEFAULT_FPS`] if unknown.
    pub fps: Option<f64>,
    /// If `frames` are only those the model sees, their numbers in the whole video.
    pub chosen: Option<Vec<usize>>,
}

/// The patches of a picture or of a pair of frames, row by row.
#[derive(Clone, Debug, PartialEq)]
pub struct Patches {
    /// In patches.
    pub height: usize,
    pub width: usize,
    /// Per patch two frames of `[3, side, side]`.
    pub data: Vec<f32>,
    pub video: bool,
}

/// Slot order of a set of up to four pairs in CPython, whose first best candidate the published
/// processors take.
fn python_set_order(pairs: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let hash = |(a, b): (u64, u64)| {
        const P1: u64 = 11_400_714_785_074_694_791;
        const P2: u64 = 14_029_467_366_897_019_727;
        const P5: u64 = 2_870_177_450_012_600_261;
        let mut acc = P5;
        for lane in [a, b] {
            acc = acc.wrapping_add(lane.wrapping_mul(P2));
            acc = acc.rotate_left(31).wrapping_mul(P1);
        }
        acc.wrapping_add(2 ^ (P5 ^ 3_527_539))
    };
    let mut slots = [None; 8];
    for &pair in pairs {
        let mut perturb = hash(pair);
        let mut i = perturb & 7;
        loop {
            match slots[i as usize] {
                None => slots[i as usize] = Some(pair),
                Some(p) if p != pair => {
                    perturb >>= 5;
                    i = (i * 5 + 1 + perturb) & 7;
                    continue;
                }
                _ => {}
            }
            break;
        }
    }
    slots.into_iter().flatten().collect()
}

/// Height and width in units of `unit` pixels that keep the shape best with at most `limit` units.
pub fn fit(height: usize, width: usize, unit: usize, limit: usize) -> (usize, usize) {
    let (h, w, max) = (height as f64, width as f64, limit as f64);
    let (mut down, mut across) = (h / unit as f64, w / unit as f64);
    let ratio = across / down;
    if down * across > max {
        down = (max / ratio).sqrt();
        across = down * ratio;
    }
    let mut pairs = Vec::new();
    for y in [down.floor(), down.ceil()] {
        for x in [across.floor(), across.ceil()] {
            pairs.push((y as u64, x as u64));
        }
    }
    let off = |(y, x): (u64, u64)| (y as f64 / x as f64 - h / w).abs();
    let mut best: Option<(u64, u64)> = None;
    for pair in python_set_order(&pairs) {
        let fits = pair.0 >= 1 && pair.1 >= 1 && pair.0 * pair.1 <= limit as u64;
        if fits && best.is_none_or(|b| off(pair) < off(b)) {
            best = Some(pair);
        }
    }
    let (y, x) = best.unwrap_or_else(|| {
        let near = |v: f64| (v.round_ties_even() as u64).max(1);
        (near(down), near(across))
    });
    (y as usize, x as usize)
}

/// A frame resized to `height` x `width` pixels, in -1 to 1.
fn frame(p: &Picture, height: usize, width: usize) -> Vec<f32> {
    let rgb = torch_resize_rgb8_aa(&p.rgb, p.width, p.height, width, height, Filter::Lanczos);
    rgb.iter()
        .map(|&v| (f32::from(v) - 127.5) / 127.5)
        .collect()
}

fn cut(frames: [&[f32]; FRAMES], height: usize, width: usize, side: usize) -> Vec<f32> {
    let row = width * side;
    let mut out = Vec::with_capacity(height * width * side * side * 3 * FRAMES);
    for patch in 0..height * width {
        let (top, left) = (patch / width * side, patch % width * side);
        for frame in frames {
            for channel in 0..3 {
                for y in top..top + side {
                    out.extend((left..left + side).map(|x| frame[(y * row + x) * 3 + channel]));
                }
            }
        }
    }
    out
}

/// The patches of a picture, at most `limit` tokens of them.
pub fn picture(p: &Picture, vision: &VisionConfig, limit: usize) -> Result<Patches> {
    p.check()?;
    ensure!(limit > 0, "a picture needs at least one token");
    let side = vision.patch;
    let (h, w) = fit(p.height, p.width, side * MERGE, limit);
    let (height, width) = (h * MERGE, w * MERGE);
    let pixels = frame(p, height * side, width * side);
    Ok(Patches {
        height,
        width,
        data: cut([&pixels, &pixels], height, width, side),
        video: false,
    })
}

/// `steps` places from 0 to `end` as torch.linspace gives them, cut to integers.
fn spread(end: usize, steps: usize, double: bool) -> Vec<usize> {
    let last = steps - 1;
    let at = |i: usize| {
        if last == 0 {
            return 0;
        }
        if double {
            let step = end as f64 / last as f64;
            if i < steps / 2 {
                (step * i as f64) as usize
            } else {
                (end as f64 - step * (last - i) as f64) as usize
            }
        } else {
            let step = end as f32 / last as f32;
            if i < steps / 2 {
                (step * i as f32) as usize
            } else {
                (end as f32 - step * (last - i) as f32) as usize
            }
        }
    };
    (0..steps).map(at).collect()
}

/// The frames the model sees of a video with `total` frames.
pub fn sample(total: usize, fps: f64, limits: &Limits, vision: &VisionConfig) -> Vec<usize> {
    let wanted = (total as f64 * limits.fps / fps) as usize;
    let even = |n: usize| (n / FRAMES * FRAMES).max(FRAMES);
    if vision.video_pool > 1 {
        let n = even(wanted.max(FRAMES).min(limits.frames).min(total));
        spread(total - 1, n, true)
    } else {
        let n = even(wanted.min(limits.frames).min(total)).min(total);
        spread(total - 1, n, false)
    }
}

/// The frame rate of a video.
fn speed(fps: Option<f64>, limits: &Limits) -> Result<f64> {
    let fps = fps.unwrap_or(DEFAULT_FPS);
    ensure!(
        fps.is_finite() && fps > 0.0,
        "a video with {fps} frames per second"
    );
    ensure!(
        limits.frame_tokens > 0 && limits.frames > 0 && limits.fps.is_finite() && limits.fps > 0.0,
        "limits that leave nothing of a video"
    );
    Ok(fps)
}

/// The video whose frames are the picture files `paths`. Only the frames the model sees are read.
pub fn read_video(
    paths: &[PathBuf],
    fps: Option<f64>,
    vision: &VisionConfig,
    limits: &Limits,
) -> Result<Video> {
    ensure!(!paths.is_empty(), "a video without frames");
    let chosen = sample(paths.len(), speed(fps, limits)?, limits, vision);
    let frames = chosen.iter().map(|&i| Picture::open(&paths[i]));
    Ok(Video {
        frames: frames.collect::<Result<_>>()?,
        fps,
        chosen: Some(chosen),
    })
}

/// A pair of frames and its time in seconds.
pub struct Moment {
    pub seconds: f64,
    pub patches: Patches,
}

/// The pairs of frames the model sees of a video.
pub fn video(v: &Video, vision: &VisionConfig, limits: &Limits) -> Result<Vec<Moment>> {
    let first = v.frames.first().context("a video without frames")?;
    let fps = speed(v.fps, limits)?;
    for f in &v.frames {
        f.check()?;
        ensure!(
            (f.width, f.height) == (first.width, first.height),
            "a video with frames of {} x {} and {} x {} pixels",
            first.width,
            first.height,
            f.width,
            f.height
        );
    }
    let side = vision.patch;
    let block = MERGE * vision.video_pool;
    let (h, w) = fit(first.height, first.width, side * block, limits.frame_tokens);
    let (height, width) = (h * block, w * block);
    let n = v.frames.len();
    let numbers = v.chosen.as_deref();
    ensure!(
        numbers.is_none_or(|c| c.len() == n),
        "{n} frames of a video with other numbers"
    );
    let at = match numbers {
        Some(_) => (0..n).collect(),
        None => sample(n, fps, limits, vision),
    };
    let moments = at.chunks(FRAMES).map(|pair| {
        let one = |i: usize| frame(&v.frames[i], height * side, width * side);
        let a = one(pair[0]);
        // A single last frame is shown twice.
        let b = pair.get(1).map(|&i| one(i));
        Moment {
            seconds: numbers.map_or(pair[0], |c| c[pair[0]]) as f64 / fps,
            patches: Patches {
                height,
                width,
                data: cut([&a, b.as_ref().unwrap_or(&a)], height, width, side),
                video: true,
            },
        }
    });
    Ok(moments.collect())
}
