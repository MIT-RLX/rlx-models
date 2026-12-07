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

//! Rectification of raw camera frames to the calibrated pinhole grid
//! (`RectifiedImages`, `rectification.json`): OpenCV's
//! `initUndistortRectifyMap` with the identity rotation, fixed-point
//! (`CV_16SC2`, 1/32 px) maps and a bilinear `remap` with a zero border.

use std::path::Path;

use anyhow::{Context, Result, anyhow, ensure};
use rayon::prelude::*;
use serde_json::Value;

use crate::flexglue::Rgb;
use crate::lie::Mat3;

const TAB: i64 = 32;
const COEF: i64 = 1 << 15;

/// Remap of raw frames to the rectified camera.
pub struct Rectifier {
    pub size: (usize, usize),
    /// Per output pixel: the source position in 1/32 px.
    map: Vec<(i32, i32)>,
}

fn matrix(v: &Value) -> Result<Mat3> {
    let r: Vec<f64> = v
        .as_array()
        .ok_or_else(|| anyhow!("expected a 3x3 matrix"))?
        .iter()
        .flat_map(|row| {
            row.as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_f64)
        })
        .collect();
    ensure!(r.len() == 9, "expected a 3x3 matrix");
    Ok(Mat3::from_row_slice(&r))
}

/// OpenCV distortion of normalized coordinates (`k1 k2 p1 p2 [k3 [k4 k5 k6
/// [s1 s2 s3 s4]]]`).
pub fn distort(d: &[f64], x: f64, y: f64) -> (f64, f64) {
    let c = |i: usize| d.get(i).copied().unwrap_or(0.0);
    let (k1, k2, p1, p2, k3, k4, k5, k6) = (c(0), c(1), c(2), c(3), c(4), c(5), c(6), c(7));
    let (s1, s2, s3, s4) = (c(8), c(9), c(10), c(11));
    let r2 = x * x + y * y;
    let r4 = r2 * r2;
    let r6 = r4 * r2;
    let kr = (1.0 + k1 * r2 + k2 * r4 + k3 * r6) / (1.0 + k4 * r2 + k5 * r4 + k6 * r6);
    (
        x * kr + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x) + s1 * r2 + s2 * r4,
        y * kr + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y + s3 * r2 + s4 * r4,
    )
}

impl Rectifier {
    /// From `rectification.json` (`width`, `height`, `raw_K`,
    /// `raw_distortion`, `rectified_K`); its size and rectified intrinsics
    /// must equal the camera's.
    pub fn from_spec(spec: &Value, k: &Mat3, size: (usize, usize)) -> Result<Self> {
        let w = spec["width"].as_u64().unwrap_or(0) as usize;
        let h = spec["height"].as_u64().unwrap_or(0) as usize;
        ensure!((w, h) == size, "rectification and camera dimensions differ");
        let rk = matrix(&spec["rectified_K"])?;
        ensure!(
            (rk - k).abs().max() <= 1e-10,
            "rectification and camera intrinsics differ"
        );
        let raw_k = matrix(&spec["raw_K"])?;
        let d: Vec<f64> = spec["raw_distortion"]
            .as_array()
            .into_iter()
            .flatten()
            .flat_map(|v| match v {
                Value::Array(a) => a.iter().filter_map(Value::as_f64).collect(),
                _ => v.as_f64().into_iter().collect::<Vec<_>>(),
            })
            .collect();
        ensure!(
            matches!(d.len(), 4 | 5 | 8 | 12) || d.iter().skip(12).all(|v| *v == 0.0),
            "unsupported distortion model with {} coefficients",
            d.len()
        );
        let kinv = k
            .try_inverse()
            .ok_or_else(|| anyhow!("singular camera matrix"))?;
        let map = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (u, v) = ((i % w) as f64, (i / w) as f64);
                let p = kinv * nalgebra::Vector3::new(u, v, 1.0);
                let (x, y) = (p.x / p.z, p.y / p.z);
                let (xd, yd) = distort(&d, x, y);
                let su = raw_k[(0, 0)] * xd + raw_k[(0, 1)] * yd + raw_k[(0, 2)];
                let sv = raw_k[(1, 1)] * yd + raw_k[(1, 2)];
                let q = |s: f64| {
                    (s * TAB as f64)
                        .round()
                        .clamp(i32::MIN as f64, i32::MAX as f64) as i32
                };
                (q(su), q(sv))
            })
            .collect();
        Ok(Self { size, map })
    }

    pub fn load(path: &Path, k: &Mat3, size: (usize, usize)) -> Result<Self> {
        let spec: Value = serde_json::from_str(
            &std::fs::read_to_string(path)
                .with_context(|| format!("reading {}", path.display()))?,
        )?;
        Self::from_spec(&spec, k, size)
    }

    /// The rectified frame (`cv2.remap`, bilinear, zero border).
    pub fn apply(&self, img: &Rgb) -> Result<Rgb> {
        ensure!(
            (img.w, img.h) == self.size,
            "raw image dimensions differ from camera calibration"
        );
        let (w, h) = self.size;
        let mut data = vec![0u8; w * h * 3];
        data.par_chunks_mut(3)
            .zip(&self.map)
            .for_each(|(px, &(su, sv))| {
                let (x0, y0) = ((su as i64) >> 5, (sv as i64) >> 5);
                let (fx, fy) = (
                    (su as i64 & (TAB - 1)) as f64 / TAB as f64,
                    (sv as i64 & (TAB - 1)) as f64 / TAB as f64,
                );
                let wts = [
                    ((1.0 - fx) * (1.0 - fy) * COEF as f64).round() as i64,
                    (fx * (1.0 - fy) * COEF as f64).round() as i64,
                    ((1.0 - fx) * fy * COEF as f64).round() as i64,
                    (fx * fy * COEF as f64).round() as i64,
                ];
                let taps = [(x0, y0), (x0 + 1, y0), (x0, y0 + 1), (x0 + 1, y0 + 1)];
                for c in 0..3 {
                    let mut acc = 0i64;
                    for (wt, (x, y)) in wts.iter().zip(taps) {
                        if x >= 0 && y >= 0 && (x as usize) < img.w && (y as usize) < img.h {
                            acc += wt * img.data[(y as usize * img.w + x as usize) * 3 + c] as i64;
                        }
                    }
                    px[c] = ((acc + COEF / 2) >> 15).clamp(0, 255) as u8;
                }
            });
        Ok(Rgb { w, h, data })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn identity_rectification_keeps_the_image() {
        let k = Mat3::new(100.0, 0.0, 15.5, 0.0, 100.0, 9.5, 0.0, 0.0, 1.0);
        let kj = json!([[100.0, 0.0, 15.5], [0.0, 100.0, 9.5], [0.0, 0.0, 1.0]]);
        let spec = json!({"width": 32, "height": 20, "raw_K": kj, "rectified_K": kj, "raw_distortion": [0.0, 0.0, 0.0, 0.0]});
        let r = Rectifier::from_spec(&spec, &k, (32, 20)).unwrap();
        let img = Rgb {
            w: 32,
            h: 20,
            data: (0..32 * 20 * 3).map(|i| (i % 251) as u8).collect(),
        };
        assert_eq!(r.apply(&img).unwrap().data, img.data);
        let bad = json!({"width": 32, "height": 20, "raw_K": kj, "rectified_K": [[99.0, 0.0, 15.5], [0.0, 100.0, 9.5], [0.0, 0.0, 1.0]], "raw_distortion": [0.0, 0.0, 0.0, 0.0]});
        assert!(Rectifier::from_spec(&bad, &k, (32, 20)).is_err());
    }

    #[test]
    fn radial_distortion_pushes_points_out() {
        let (x, y) = distort(&[0.1, 0.0, 0.0, 0.0], 0.5, 0.0);
        assert!((x - 0.5 * (1.0 + 0.1 * 0.25)).abs() < 1e-12 && y == 0.0);
    }
}
