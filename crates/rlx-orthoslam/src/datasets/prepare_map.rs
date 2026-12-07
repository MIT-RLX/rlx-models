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

//! Orthophotos and surface models in the scene map frame
//! (`datasets/prepare_map.py`).

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, anyhow, ensure};
use serde_json::{Value, json};

use crate::flexglue::Rgb;
use crate::npz::{self, Array};
use crate::scene::Orthophoto;
use crate::surface::GridSurface;

/// Per output index, `(source index, overlap)` of cells `t` wide on a grid
/// of `s`-wide source cells sharing the origin.
fn overlaps(n_in: usize, n_out: usize, s: f64, t: f64) -> Vec<Vec<(usize, f64)>> {
    (0..n_out)
        .map(|o| {
            let (a, b) = (o as f64 * t, (o + 1) as f64 * t);
            let i0 = (a / s).floor() as usize;
            let i1 = ((b / s).ceil() as usize).min(n_in);
            (i0..i1)
                .filter_map(|i| {
                    let lo = (i as f64 * s).max(a);
                    let hi = ((i + 1) as f64 * s).min(b);
                    (hi > lo).then_some((i, hi - lo))
                })
                .collect()
        })
        .collect()
}

/// Area-average resampling of an orthophoto to a coarser cell
/// (`resample_dop`, GDAL `average` on the same top-left origin); cells past
/// the source extent average what they cover.
pub fn resample_dop(img: &Rgb, spacing: f64, target: f64) -> Result<(Rgb, f64)> {
    ensure!(
        spacing > 0.0 && spacing <= target,
        "target spacing must be at least the native spacing"
    );
    let (w, h) = (
        (img.w as f64 * spacing / target).ceil() as usize,
        (img.h as f64 * spacing / target).ceil() as usize,
    );
    let (tx, ty) = (
        overlaps(img.w, w, spacing, target),
        overlaps(img.h, h, spacing, target),
    );
    let mut data = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0f64; 3];
            let mut total = 0.0;
            for &(iy, wy) in &ty[y] {
                for &(ix, wx) in &tx[x] {
                    let wt = wy * wx;
                    total += wt;
                    for (c, a) in acc.iter_mut().enumerate() {
                        *a += wt * img.data[(iy * img.w + ix) * 3 + c] as f64;
                    }
                }
            }
            if total > 0.0 {
                for c in 0..3 {
                    data[(y * w + x) * 3 + c] = (acc[c] / total).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
    Ok((Rgb { w, h, data }, target))
}

/// Adds a north-up GeoTIFF to a scene (`prepare`): an orthophoto as
/// `dop/<name>.png` registered in `meta.json`, or a surface model as
/// `dsm.npz`, with bounds relative to `origin`.
pub fn prepare(
    source: &Path,
    scene: &Path,
    name: &str,
    origin: [f64; 2],
    year: i64,
    true_dop: bool,
    dsm: bool,
) -> Result<()> {
    std::fs::create_dir_all(scene)?;
    if dsm {
        let g = GridSurface::load(source)?;
        let left = g.left - origin[0];
        let top = g.top - origin[1];
        let bounds = [
            left,
            top - g.h as f64 * g.gsd,
            left + g.w as f64 * g.gsd,
            top,
        ];
        let mut a = BTreeMap::new();
        a.insert(
            "height".into(),
            Array::f64(&[g.h, g.w], g.height.iter().map(|v| *v as f64).collect()),
        );
        a.insert("bounds".into(), Array::f64(&[4], bounds.to_vec()));
        a.insert("gsd".into(), Array::f64(&[], vec![g.gsd]));
        return npz::write_npz(&scene.join("dsm.npz"), &a);
    }
    let meta_path = scene.join("meta.json");
    ensure!(
        meta_path.is_file(),
        "create scene meta.json with camera dimensions before adding maps"
    );
    let mut meta: Value = serde_json::from_str(&std::fs::read_to_string(&meta_path)?)?;
    let o = Orthophoto::from_geotiff(source)?;
    let stem = Path::new(name)
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or_else(|| anyhow!("invalid map name {name}"))?
        .to_string();
    let rel = format!("dop/{stem}.png");
    std::fs::create_dir_all(scene.join("dop"))?;
    image::RgbImage::from_raw(o.rgb.w as u32, o.rgb.h as u32, o.rgb.data.clone())
        .context("orthophoto buffer")?
        .save(scene.join(&rel))?;
    let left = o.left - origin[0];
    let top = o.top - origin[1];
    let bounds = [
        left,
        top - o.rgb.h as f64 * o.gsd,
        left + o.rgb.w as f64 * o.gsd,
        top,
    ];
    meta["dops"][&stem] = json!({
        "file": rel,
        "year": year,
        "gsd": o.gsd,
        "bounds": bounds,
        "is_truedop": true_dop,
    });
    std::fs::write(meta_path, serde_json::to_string_pretty(&meta)? + "\n")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn averages_cells_and_partial_edges() {
        let img = Rgb {
            w: 3,
            h: 1,
            data: vec![0, 0, 0, 100, 100, 100, 200, 200, 200],
        };
        let (r, g) = resample_dop(&img, 0.2, 0.4).unwrap();
        assert_eq!((r.w, r.h, g), (2, 1, 0.4));
        assert_eq!(r.data[0], 50);
        assert_eq!(r.data[3], 200); // only the last source cell is covered
        let (r, _) = resample_dop(&img, 0.2, 0.3).unwrap();
        // ceil(3 * 0.2 / 0.3) is 3 in floating point, as in the original
        assert_eq!(r.w, 3);
        // first output covers 0.2 of cell 0 and 0.1 of cell 1
        assert_eq!(r.data[0], 33);
    }
}
