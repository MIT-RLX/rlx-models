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

//! The reference's single-scene `scene.json` (`lastkv.nvs.data.load_manifest`).
//!
//! ```json
//! { "context": [ { "file_path": "a.png", "fx": 512, "fy": 512, "cx": 256, "cy": 256,
//!                  "c2w": [[1,0,0,0],[0,1,0,0],[0,0,1,-2],[0,0,0,1]] } ],
//!   "targets": [ { "fx": 512, "fy": 512, "cx": 256, "cy": 256, "w2c": [...] } ] }
//! ```
//!
//! Context intrinsics refer to the original image; the image is resized to
//! cover the model resolution (Lanczos), center-cropped, and its intrinsics
//! scaled and shifted by the same transform. RGBA is composited on white.
//! Target intrinsics already refer to the output resolution. Exactly one of
//! `c2w` / `w2c` per frame (`w2c` is inverted).
//!
//! The resize is the `image` crate's Lanczos3, not PIL's: pixels can differ by
//! a few 8-bit levels from the reference loader. The camera arithmetic is the
//! reference's exactly.

use std::path::Path;

use anyhow::{Context, Result, bail};
use image::imageops::FilterType;
use serde_json::Value;

use super::Camera;
use super::render::ContextView;

/// A loaded scene.
#[derive(Debug, Clone)]
pub struct Scene {
    pub context: Vec<ContextView>,
    pub targets: Vec<Camera>,
}

/// Resize-to-cover + center-crop intrinsics: returns the new image size,
/// crop offsets and adjusted `[fx, fy, cx, cy]`.
pub fn cover_crop(
    old_w: usize,
    old_h: usize,
    size: usize,
    k: [f32; 4],
) -> ((usize, usize), (usize, usize), [f32; 4]) {
    let scale = (size as f64 / old_w as f64).max(size as f64 / old_h as f64);
    // Python `round` is round-half-even.
    let rnd = |x: f64| {
        let r = x.round();
        if (x - x.trunc()).abs() == 0.5 && (r as i64) % 2 != 0 {
            r - x.signum()
        } else {
            r
        }
    };
    let (nw, nh) = (
        rnd(old_w as f64 * scale) as usize,
        rnd(old_h as f64 * scale) as usize,
    );
    let (left, top) = ((nw - size) / 2, (nh - size) / 2);
    let (sx, sy) = (nw as f32 / old_w as f32, nh as f32 / old_h as f32);
    let [fx, fy, cx, cy] = k;
    (
        (nw, nh),
        (left, top),
        [
            fx * sx,
            fy * sy,
            cx * sx - left as f32,
            cy * sy - top as f32,
        ],
    )
}

fn invert4(m: [[f32; 4]; 4]) -> Result<[[f32; 4]; 4]> {
    // Gauss–Jordan in f64.
    let mut a = [[0f64; 8]; 4];
    for i in 0..4 {
        for j in 0..4 {
            a[i][j] = m[i][j] as f64;
        }
        a[i][4 + i] = 1.0;
    }
    for c in 0..4 {
        let p = (c..4)
            .max_by(|&x, &y| a[x][c].abs().total_cmp(&a[y][c].abs()))
            .unwrap();
        if a[p][c].abs() < 1e-12 {
            bail!("nvs: singular camera matrix");
        }
        a.swap(c, p);
        let piv = a[c][c];
        for v in &mut a[c] {
            *v /= piv;
        }
        for r in 0..4 {
            if r != c {
                let f = a[r][c];
                for j in 0..8 {
                    a[r][j] -= f * a[c][j];
                }
            }
        }
    }
    let mut out = [[0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            out[i][j] = a[i][4 + j] as f32;
        }
    }
    Ok(out)
}

fn camera(frame: &Value) -> Result<Camera> {
    let num = |k: &str| {
        frame
            .get(k)
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .with_context(|| format!("nvs: camera field `{k}` missing"))
    };
    let intrinsics = [num("fx")?, num("fy")?, num("cx")?, num("cy")?];
    let (c2w, w2c) = (frame.get("c2w"), frame.get("w2c"));
    let m = match (c2w, w2c) {
        (Some(m), None) | (None, Some(m)) => m,
        _ => bail!("nvs: each camera needs exactly one of c2w or w2c"),
    };
    let mut mat = [[0f32; 4]; 4];
    let rows = m.as_array().context("nvs: matrix must be 4×4")?;
    if rows.len() != 4 {
        bail!("nvs: matrix must be 4×4");
    }
    for (i, r) in rows.iter().enumerate() {
        let r = r
            .as_array()
            .filter(|r| r.len() == 4)
            .context("nvs: matrix must be 4×4")?;
        for (j, v) in r.iter().enumerate() {
            mat[i][j] = v.as_f64().context("nvs: matrix entries must be numbers")? as f32;
        }
    }
    let c2w = if w2c.is_some() { invert4(mat)? } else { mat };
    Ok(Camera { intrinsics, c2w })
}

/// Load `path` for a model of resolution `size`.
pub fn load_manifest(path: impl AsRef<Path>, size: usize) -> Result<Scene> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {path:?}"))?;
    let v: Value = serde_json::from_str(&text)?;
    let dir = path.parent().unwrap_or(Path::new("."));
    let mut context = Vec::new();
    for frame in v["context"].as_array().into_iter().flatten() {
        let mut cam = camera(frame)?;
        let file = frame["file_path"]
            .as_str()
            .context("nvs: context frame needs file_path")?;
        let img = image::open(dir.join(file)).with_context(|| format!("nvs: reading {file}"))?;
        let (w, h) = (img.width() as usize, img.height() as usize);
        let ((nw, nh), (left, top), k) = cover_crop(w, h, size, cam.intrinsics);
        cam.intrinsics = k;
        let has_alpha = img.color().has_alpha();
        let resized = img.resize_exact(nw as u32, nh as u32, FilterType::Lanczos3);
        let crop = resized.crop_imm(left as u32, top as u32, size as u32, size as u32);
        let rgba = crop.to_rgba8();
        let mut rgb = vec![0f32; 3 * size * size];
        for (x, y, p) in rgba.enumerate_pixels() {
            let a = if has_alpha { p[3] as f32 / 255.0 } else { 1.0 };
            for c in 0..3 {
                // PIL `paste(mask=A)` onto white, then /255.
                let v = (p[c] as f32 * a + 255.0 * (1.0 - a)).round();
                rgb[c * size * size + y as usize * size + x as usize] = v / 255.0;
            }
        }
        context.push(ContextView { rgb, camera: cam });
    }
    let targets = v["targets"]
        .as_array()
        .into_iter()
        .flatten()
        .map(camera)
        .collect::<Result<Vec<_>>>()?;
    if context.is_empty() || targets.is_empty() {
        bail!("nvs: manifest needs at least one context image and one target camera");
    }
    Ok(Scene { context, targets })
}
