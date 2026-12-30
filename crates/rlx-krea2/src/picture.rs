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

//! Pictures, and the sizes in which the networks get them.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use image::ImageDecoder;

use crate::config::{PATCH, SCALE};
use crate::vision::CELL;

/// Sizes of a picture are multiples of this.
pub const PIXELS: usize = PATCH * SCALE;

/// The text encoder sees a reference in at most so many pixels, the transformer in at most
/// [`MAX_REFERENCE`].
const MAX_SEEN: usize = 384 * 384;
const MAX_REFERENCE: usize = 1024 * 1024;
/// The processor of Qwen3-VL enlarges smaller pictures.
const MIN_SEEN: usize = 65_536;

/// A picture, 8 bits per channel.
#[derive(Clone, Debug, PartialEq)]
pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// The colors of a picture, one after the other, of `[height, width]` pixels each.
#[derive(Clone, Debug)]
pub struct Planes {
    pub size: [usize; 2],
    pub values: Vec<f32>,
}

impl Picture {
    /// Read a PNG or JPEG file, turned as its EXIF data say.
    pub fn open(path: &Path) -> Result<Self> {
        let context = || format!("reading {}", path.display());
        let open = || {
            let file = image::ImageReader::open(path).and_then(|r| r.with_guessed_format());
            file.with_context(context)
        };
        // Decoded in a second pass because only `decode` limits the memory a picture may take.
        let orientation = open()?.into_decoder().and_then(|mut d| d.orientation());
        let mut picture = open()?.decode().with_context(context)?;
        picture.apply_orientation(orientation.with_context(context)?);
        let picture = picture.to_rgb8();
        Ok(Self {
            width: picture.width() as usize,
            height: picture.height() as usize,
            rgb: picture.into_raw(),
        })
    }

    pub(crate) fn check(&self) -> Result<()> {
        let (w, h) = (self.width, self.height);
        let bytes = w.checked_mul(h).and_then(|n| n.checked_mul(3));
        ensure!(
            w > 0 && h > 0 && bytes == Some(self.rgb.len()),
            "a picture of {w}x{h} in {} bytes",
            self.rgb.len()
        );
        ensure!(
            w.max(h) / w.min(h) < 200,
            "a reference of {w}x{h}: one side is more than 200 times the other"
        );
        Ok(())
    }

    /// Colors in 0 to 1.
    fn planes(&self) -> Planes {
        let color = |c| self.rgb.iter().skip(c).step_by(3);
        Planes {
            size: [self.height, self.width],
            values: (0..3)
                .flat_map(color)
                .map(|&v| f32::from(v) / 255.0)
                .collect(),
        }
    }

    /// The picture as the vision tower gets it, in -1 to 1.
    pub fn for_vision(&self) -> Planes {
        let mut x = self.planes();
        let [h, w] = x.size.map(|n| n as f64);
        let scale = (MAX_SEEN as f64 / (h * w)).sqrt().min(1.0);
        x = x.cubic([h, w].map(|n| ((n * scale).round_ties_even() as usize).max(28)));
        x.values.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
        let size = in_cells(x.size);
        x.cubic(size).signed()
    }

    /// The picture as the autoencoder gets it, in -1 to 1.
    pub fn for_autoencoder(&self) -> Planes {
        let x = self.planes();
        let [mut h, mut w] = x.size.map(|n| n as f64);
        if h * w > MAX_REFERENCE as f64 {
            let ratio = h / w;
            h = (MAX_REFERENCE as f64 * ratio).sqrt();
            w = (MAX_REFERENCE as f64 / ratio).sqrt();
        }
        let whole = |n: f64| (n / PIXELS as f64).round_ties_even().max(1.0) as usize * PIXELS;
        x.linear([whole(h), whole(w)]).signed()
    }

    /// From colors in -1 to 1.
    pub fn from_planes(planes: &Planes) -> Self {
        let [height, width] = planes.size;
        let n = height * width;
        let one = |v: f32| ((v / 2.0 + 0.5).clamp(0.0, 1.0) * 255.0).round_ties_even() as u8;
        Self {
            width,
            height,
            rgb: (0..n)
                .flat_map(|i| (0..3).map(move |c| one(planes.values[c * n + i])))
                .collect(),
        }
    }
}

/// The size in whole tokens the processor of Qwen3-VL gives a picture; one that is seen is never
/// above its largest.
fn in_cells(size: [usize; 2]) -> [usize; 2] {
    let cell = CELL as f64;
    let near = size.map(|n| (n as f64 / cell).round_ties_even() as usize * CELL);
    if near[0] * near[1] >= MIN_SEEN {
        return near;
    }
    let beta = (MIN_SEEN as f64 / (size[0] * size[1]) as f64).sqrt();
    size.map(|n| (n as f64 * beta / cell).ceil() as usize * CELL)
}

/// The inputs of one output and their weights.
type Tap = (usize, Vec<f32>);

impl Planes {
    fn signed(mut self) -> Self {
        self.values.iter_mut().for_each(|v| *v = *v * 2.0 - 1.0);
        self
    }

    /// As the bicubic interpolation of torch with antialias, whose weights are in f32.
    fn cubic(self, size: [usize; 2]) -> Self {
        let taps = |from: usize, to: usize| -> Vec<Tap> {
            let scale = from as f32 / to as f32;
            let wide = scale.max(1.0);
            let one = |i: usize| {
                let center = scale * (i as f32 + 0.5);
                let start = ((center - 2.0 * wide + 0.5) as i64).max(0) as usize;
                let end = ((center + 2.0 * wide + 0.5) as usize).min(from);
                let weight = |j: usize| cubic((j as f32 - center + 0.5) / wide);
                let weights: Vec<f32> = (start..end).map(weight).collect();
                let sum: f32 = weights.iter().sum();
                (start, weights.iter().map(|w| w / sum).collect())
            };
            (0..to).map(one).collect()
        };
        self.resized(size, taps)
    }

    /// As the bilinear interpolation of torch.
    fn linear(self, size: [usize; 2]) -> Self {
        let taps = |from: usize, to: usize| -> Vec<Tap> {
            let scale = from as f32 / to as f32;
            let one = |i: usize| {
                let at = ((i as f32 + 0.5) * scale - 0.5).max(0.0);
                let low = (at as usize).min(from - 1);
                let part = at - low as f32;
                match low + 1 < from {
                    true => (low, vec![1.0 - part, part]),
                    false => (low, vec![1.0]),
                }
            };
            (0..to).map(one).collect()
        };
        self.resized(size, taps)
    }

    fn resized(self, size: [usize; 2], taps: impl Fn(usize, usize) -> Vec<Tap>) -> Self {
        if size == self.size {
            return self;
        }
        let [[h, w], [height, width]] = [self.size, size];
        let across = taps(w, width);
        let down = taps(h, height);
        let mut values = Vec::with_capacity(3 * height * width);
        for plane in self.values.chunks_exact(h * w) {
            let rows: Vec<f32> = plane
                .chunks_exact(w)
                .flat_map(|row| {
                    across.iter().map(|(start, weights)| {
                        let from = row[*start..].iter().zip(weights);
                        from.map(|(v, w)| v * w).sum::<f32>()
                    })
                })
                .collect();
            for (start, weights) in &down {
                let mut out = vec![0f32; width];
                for (row, w) in rows[start * width..].chunks_exact(width).zip(weights) {
                    out.iter_mut().zip(row).for_each(|(o, v)| *o += v * w);
                }
                values.extend(out);
            }
        }
        Self { size, values }
    }
}

/// The cubic filter with a = -0.5.
fn cubic(x: f32) -> f32 {
    let x = x.abs();
    if x < 1.0 {
        (1.5 * x - 2.5) * x * x + 1.0
    } else if x < 2.0 {
        ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_of_references() {
        let p = |width: usize, height: usize| Picture {
            width,
            height,
            rgb: vec![128; 3 * width * height],
        };
        assert_eq!(p(2000, 1000).for_autoencoder().size, [720, 1456]);
        assert_eq!(p(3, 200).for_autoencoder().size, [192, 16]);
        assert_eq!(p(500, 300).for_autoencoder().size, [304, 496]);
        // 543 x 272, then whole tokens.
        assert_eq!(p(2000, 1000).for_vision().size, [256, 544]);
        assert_eq!(p(100, 50).for_vision().size, [192, 384]);
        assert!(p(1, 200).check().is_err());
    }
}
