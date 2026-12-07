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

//! Optional digital surface model (`--dsm`, `reference_maps.py`): a north-up
//! height grid sampled bilinearly, with the deterministic map interventions
//! of the robustness experiments (`MapCondition`).

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Uniform};

use crate::npz;

/// Heights on the orthophoto's grid convention (`X = left + (col + 0.5) gsd`).
#[derive(Debug, Clone)]
pub struct GridSurface {
    pub height: Vec<f32>,
    pub w: usize,
    pub h: usize,
    pub left: f64,
    pub top: f64,
    pub gsd: f64,
}

impl GridSurface {
    /// Bilinear height at `(x, y)`; NaN outside the grid or on no-data.
    pub fn at(&self, x: f64, y: f64) -> f64 {
        let col = (x - self.left) / self.gsd - 0.5;
        let row = (self.top - y) / self.gsd - 0.5;
        if !(col >= 0.0 && row >= 0.0 && col < (self.w - 1) as f64 && row < (self.h - 1) as f64) {
            return f64::NAN;
        }
        let (c0, r0) = (col.floor() as usize, row.floor() as usize);
        let (fc, fr) = (col - c0 as f64, row - r0 as f64);
        let v = |r: usize, c: usize| self.height[r * self.w + c] as f64;
        (1.0 - fr) * ((1.0 - fc) * v(r0, c0) + fc * v(r0, c0 + 1))
            + fr * ((1.0 - fc) * v(r0 + 1, c0) + fc * v(r0 + 1, c0 + 1))
    }

    /// A prepared `.npz` (`height`, `bounds`, `gsd`) or a single-band float
    /// GeoTIFF (north-up, square cells; GDAL no-data becomes NaN).
    pub fn load(path: &Path) -> Result<Self> {
        if path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_lowercase)
            .as_deref()
            == Some("npz")
        {
            let z = npz::read_npz(path)?;
            let get = |k: &str| {
                z.get(k)
                    .with_context(|| format!("{}: missing {k}", path.display()))
            };
            let hgt = get("height")?;
            ensure!(hgt.shape.len() == 2, "DSM height must be 2-D");
            let b = get("bounds")?.as_f64()?;
            ensure!(b.len() == 4, "DSM bounds need 4 values");
            return Ok(Self {
                height: hgt.as_f64()?.iter().map(|v| *v as f32).collect(),
                h: hgt.shape[0],
                w: hgt.shape[1],
                left: b[0],
                top: b[3],
                gsd: get("gsd")?.as_f64()?[0],
            });
        }
        use tiff::decoder::{Decoder, DecodingResult};
        use tiff::tags::Tag;
        let file =
            std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut dec = Decoder::new(std::io::BufReader::new(file))?
            .with_limits(tiff::decoder::Limits::unlimited());
        let scale = dec
            .get_tag_f64_vec(Tag::ModelPixelScaleTag)
            .context("GeoTIFF without ModelPixelScaleTag")?;
        let tie = dec
            .get_tag_f64_vec(Tag::ModelTiepointTag)
            .context("GeoTIFF without ModelTiepointTag")?;
        ensure!(
            scale.len() >= 2
                && tie.len() >= 6
                && scale[0] > 0.0
                && (scale[0] - scale[1]).abs() <= 1e-9 * scale[0],
            "expected a north-up raster with square cells: {}",
            path.display()
        );
        let nodata = dec
            .get_tag_ascii_string(Tag::GdalNodata)
            .ok()
            .and_then(|s| s.trim().trim_end_matches('\0').parse::<f64>().ok());
        let (w, h) = dec.dimensions()?;
        let vals: Vec<f64> = match dec.read_image()? {
            DecodingResult::F32(v) => v.into_iter().map(f64::from).collect(),
            DecodingResult::F64(v) => v,
            DecodingResult::I16(v) => v.into_iter().map(f64::from).collect(),
            DecodingResult::U16(v) => v.into_iter().map(f64::from).collect(),
            DecodingResult::I32(v) => v.into_iter().map(f64::from).collect(),
            DecodingResult::U8(v) => v.into_iter().map(f64::from).collect(),
            _ => bail!("unsupported DSM sample type: {}", path.display()),
        };
        let n = (w * h) as usize;
        ensure!(
            vals.len() >= n,
            "expected a single-band DSM: {}",
            path.display()
        );
        let bands = vals.len() / n;
        let gsd = scale[0];
        Ok(Self {
            height: vals
                .iter()
                .step_by(bands)
                .map(|v| {
                    if Some(*v) == nodata {
                        f32::NAN
                    } else {
                        *v as f32
                    }
                })
                .collect(),
            w: w as usize,
            h: h as usize,
            left: tie[3] - tie[0] * gsd,
            top: tie[4] + tie[1] * gsd,
            gsd,
        })
    }
}

/// A deterministic map intervention (`MapCondition`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MapCondition {
    Clean,
    /// A diagonal offset with norm `level` (m).
    Shift {
        level: f64,
    },
    /// A smooth random height field of amplitude `level`.
    Noise {
        level: f64,
        seed: u64,
        correlation_m: f64,
    },
    /// `level` added to a quarter of the `block_m` blocks.
    Patch {
        level: f64,
        seed: u64,
        block_m: f64,
    },
}

/// A surface with an optional intervention (`ReferenceSurface`).
#[derive(Debug, Clone)]
pub struct Surface {
    pub grid: GridSurface,
    pub condition: MapCondition,
    waves: Vec<[f64; 2]>,
    phase: Vec<f64>,
}

impl Surface {
    pub fn new(grid: GridSurface, condition: MapCondition) -> Self {
        let (mut waves, mut phase) = (Vec::new(), Vec::new());
        if let MapCondition::Noise {
            seed,
            correlation_m,
            ..
        } = condition
        {
            let mut rng = StdRng::seed_from_u64(seed);
            let nd = Normal::new(0.0, 1.0).unwrap();
            waves = (0..16)
                .map(|_| {
                    [
                        nd.sample(&mut rng) / correlation_m,
                        nd.sample(&mut rng) / correlation_m,
                    ]
                })
                .collect();
            let u = Uniform::new(0.0, 2.0 * std::f64::consts::PI);
            phase = (0..16).map(|_| u.sample(&mut rng)).collect();
        }
        Self {
            grid,
            condition,
            waves,
            phase,
        }
    }

    pub fn clean(grid: GridSurface) -> Self {
        Self::new(grid, MapCondition::Clean)
    }

    /// Height at `(x, y)` in the surface's own reference; NaN outside.
    pub fn at(&self, x: f64, y: f64) -> f64 {
        match self.condition {
            MapCondition::Clean => self.grid.at(x, y),
            MapCondition::Shift { level } => {
                let s = level / 2f64.sqrt();
                self.grid.at(x - s, y - s)
            }
            MapCondition::Noise { level, .. } => {
                let field: f64 = self
                    .waves
                    .iter()
                    .zip(&self.phase)
                    .map(|(w, p)| (x * w[0] + y * w[1] + p).sin())
                    .sum::<f64>()
                    / 8f64.sqrt();
                self.grid.at(x, y) + level * field
            }
            MapCondition::Patch {
                level,
                seed,
                block_m,
            } => {
                self.grid.at(x, y)
                    + if block_uniform(x, y, block_m, seed) < 0.25 {
                        level
                    } else {
                        0.0
                    }
            }
        }
    }
}

/// Stable pseudo-random `U[0, 1)` per geographic block (`block_uniform`).
pub fn block_uniform(x: f64, y: f64, size: f64, seed: u64) -> f64 {
    let a = (x / size).floor() as i64 as u64;
    let b = (y / size).floor() as i64 as u64;
    let mut v = a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ b.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    v ^= seed;
    v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    v ^= v >> 31;
    (v >> 11) as f64 / (1u64 << 53) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bilinear_heights_and_no_data_outside() {
        let g = GridSurface {
            height: vec![0.0, 1.0, 2.0, 3.0],
            w: 2,
            h: 2,
            left: 0.0,
            top: 2.0,
            gsd: 1.0,
        };
        // cell centres at x = 0.5, 1.5 and y = 1.5, 0.5
        assert!((g.at(0.5, 1.5) - 0.0).abs() < 1e-12);
        assert!((g.at(1.0, 1.0 + 1e-9) - 1.5).abs() < 1e-6);
        assert!(g.at(1.6, 1.0).is_nan());
        let s = Surface::new(
            g,
            MapCondition::Patch {
                level: 5.0,
                seed: 1,
                block_m: 50.0,
            },
        );
        let v = s.at(0.5, 1.5);
        assert!(v == 0.0 || v == 5.0);
        // values of numpy's block_uniform
        assert_eq!(block_uniform(0.0, 0.0, 50.0, 0), 0.0);
        assert!((block_uniform(123.4, -56.7, 50.0, 3) - 0.032302331213037716).abs() < 1e-15);
        assert!((block_uniform(-1e4, 2e5, 20.0, 11) - 0.3526328850289433).abs() < 1e-15);
    }
}
