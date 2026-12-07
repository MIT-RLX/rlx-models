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

//! Run outputs for inspection (`visualization.py`): the causal trajectory
//! drawn over the orthophoto (`trajectory.png`) and a local-frame 3D map
//! (`map.ply`: landmarks in orthophoto colours, the camera path and keyframe
//! frusta, with `map_origin.json`).

use std::fmt::Write as _;
use std::path::Path;

use anyhow::Result;
use image::{ImageBuffer, Rgb as Px, imageops};
use serde_json::json;

use crate::lie::{Mat3, Vec3};
use crate::pipeline::RunResult;
use crate::scene::Orthophoto;

/// World `XY` -> orthophoto pixel (`map_pixels`).
fn map_pixel(o: &Orthophoto, x: f64, y: f64) -> [f64; 2] {
    [(x - o.left) / o.gsd - 0.5, (o.top - y) / o.gsd - 0.5]
}

/// PIL `Image.thumbnail` target size within `max` (shrink only).
fn thumbnail_size(w: u32, h: u32, max: u32) -> (u32, u32) {
    if w <= max && h <= max {
        return (w, h);
    }
    let aspect = w as f64 / h as f64;
    let (x, y) = (max as f64, max as f64);
    if x / y >= aspect {
        let n = y * aspect;
        let pick = [n.floor(), n.ceil()]
            .into_iter()
            .min_by(|a, b| (aspect - a / y).abs().total_cmp(&(aspect - b / y).abs()))
            .unwrap();
        (pick.max(1.0) as u32, max)
    } else {
        let n = x / aspect;
        let pick = [n.floor(), n.ceil()]
            .into_iter()
            .min_by(|a, b| {
                let f = |v: f64| {
                    if v == 0.0 {
                        0.0
                    } else {
                        (aspect - x / v).abs()
                    }
                };
                f(*a).total_cmp(&f(*b))
            })
            .unwrap();
        (max, pick.max(1.0) as u32)
    }
}

fn fill_disc(img: &mut ImageBuffer<Px<u8>, Vec<u8>>, c: [f64; 2], r: f64, color: [u8; 3]) {
    let (w, h) = (img.width() as i64, img.height() as i64);
    for y in (c[1] - r).floor() as i64..=(c[1] + r).ceil() as i64 {
        for x in (c[0] - r).floor() as i64..=(c[0] + r).ceil() as i64 {
            if x >= 0 && y >= 0 && x < w && y < h && (x as f64 - c[0]).hypot(y as f64 - c[1]) <= r {
                img.put_pixel(x as u32, y as u32, Px(color));
            }
        }
    }
}

/// A segment `width` px wide (PIL `ImageDraw.line`).
fn draw_segment(
    img: &mut ImageBuffer<Px<u8>, Vec<u8>>,
    a: [f64; 2],
    b: [f64; 2],
    width: f64,
    color: [u8; 3],
) {
    let (w, h) = (img.width() as i64, img.height() as i64);
    let half = width / 2.0;
    let (x0, x1) = (a[0].min(b[0]) - half, a[0].max(b[0]) + half);
    let (y0, y1) = (a[1].min(b[1]) - half, a[1].max(b[1]) + half);
    let d = [b[0] - a[0], b[1] - a[1]];
    let len2 = d[0] * d[0] + d[1] * d[1];
    for y in y0.floor() as i64..=y1.ceil() as i64 {
        for x in x0.floor() as i64..=x1.ceil() as i64 {
            if x < 0 || y < 0 || x >= w || y >= h {
                continue;
            }
            let p = [x as f64 - a[0], y as f64 - a[1]];
            let t = if len2 > 0.0 {
                ((p[0] * d[0] + p[1] * d[1]) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            if (p[0] - t * d[0]).hypot(p[1] - t * d[1]) <= half {
                img.put_pixel(x as u32, y as u32, Px(color));
            }
        }
    }
}

/// `trajectory.png`, `map.ply` and `map_origin.json` in `dir`
/// (`export_visualizations`).
pub fn export_visualizations(
    dir: &Path,
    ortho: &Orthophoto,
    res: &RunResult,
    k: &Mat3,
    size: (usize, usize),
) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let placed: Vec<&crate::system::FramePose> = res
        .poses
        .iter()
        .filter(|p| p.c_causal.iter().all(|v| v.is_finite()))
        .collect();
    if placed.is_empty() {
        return Ok(());
    }
    let (dw, dh) = (ortho.rgb.w as f64, ortho.rgb.h as f64);
    let path: Vec<[f64; 2]> = placed
        .iter()
        .map(|p| map_pixel(ortho, p.c_causal.x, p.c_causal.y))
        .collect();
    let pad = (50.0 / ortho.gsd).round();
    let mn = |d: usize| path.iter().map(|p| p[d]).fold(f64::INFINITY, f64::min);
    let mx = |d: usize| path.iter().map(|p| p[d]).fold(f64::NEG_INFINITY, f64::max);
    let mut lo = [
        (mn(0).floor() - pad).max(0.0),
        (mn(1).floor() - pad).max(0.0),
    ];
    let mut hi = [
        (mx(0).ceil() + pad + 1.0).min(dw),
        (mx(1).ceil() + pad + 1.0).min(dh),
    ];
    if hi[0] <= lo[0] || hi[1] <= lo[1] {
        lo = [0.0, 0.0];
        hi = [dw, dh];
    }
    let (x0, y0, x1, y1) = (
        lo[0] as usize,
        lo[1] as usize,
        hi[0] as usize,
        hi[1] as usize,
    );
    let crop = crate::imgproc::crop(&ortho.rgb, x0, y0, x1, y1);
    let base: ImageBuffer<Px<u8>, Vec<u8>> =
        ImageBuffer::from_raw(crop.w as u32, crop.h as u32, crop.data).expect("crop buffer");
    let (tw, th) = thumbnail_size(base.width(), base.height(), 1800);
    let mut overlay = if (tw, th) == (base.width(), base.height()) {
        base
    } else {
        imageops::resize(&base, tw, th, imageops::FilterType::Lanczos3)
    };
    let sx = tw as f64 / (hi[0] - lo[0]);
    let sy = th as f64 / (hi[1] - lo[1]);
    let pts: Vec<[f64; 2]> = path
        .iter()
        .map(|p| [(p[0] - lo[0]) * sx, (p[1] - lo[1]) * sy])
        .collect();
    let mut start = 0;
    for i in 1..=pts.len() {
        if i == pts.len() || placed[i].frame - placed[i - 1].frame > 1 {
            for s in start..i.saturating_sub(1) {
                draw_segment(&mut overlay, pts[s], pts[s + 1], 4.0, [255, 181, 46]);
            }
            start = i;
        }
    }
    fill_disc(&mut overlay, pts[0], 5.0, [0, 255, 0]);
    fill_disc(&mut overlay, pts[pts.len() - 1], 5.0, [255, 0, 0]);
    overlay.save(dir.join("trajectory.png"))?;

    // 3D map in a local frame at the first refined camera
    let valid: Vec<usize> = (0..res.points.len())
        .filter(|&i| {
            res.points[i].iter().all(|v| v.is_finite()) && (res.triangulated[i] || res.anchored[i])
        })
        .collect();
    let origin = res.poses[0].c;
    let mut vertices: Vec<(Vec3, [u8; 3])> = valid
        .iter()
        .map(|&i| {
            let p = res.points[i];
            let q = map_pixel(ortho, p.x, p.y);
            let (c, r) = (q[0].round(), q[1].round());
            let rgb = if c >= 0.0 && r >= 0.0 && c < dw && r < dh {
                let j = (r as usize * ortho.rgb.w + c as usize) * 3;
                [
                    ortho.rgb.data[j],
                    ortho.rgb.data[j + 1],
                    ortho.rgb.data[j + 2],
                ]
            } else {
                [175, 175, 175]
            };
            (p - origin, rgb)
        })
        .collect();
    let np = vertices.len();
    vertices.extend(res.poses.iter().map(|p| (p.c - origin, [255, 180, 40])));
    let mut edges: Vec<(usize, usize)> = (0..res.poses.len().saturating_sub(1))
        .filter(|&i| res.poses[i + 1].frame == res.poses[i].frame + 1)
        .map(|i| (np + i, np + i + 1))
        .collect();
    let (w, h) = (size.0 as f64, size.1 as f64);
    let kinv = k.try_inverse().unwrap_or_else(Mat3::identity);
    let rays: Vec<Vec3> = [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]]
        .iter()
        .map(|c| kinv * Vec3::new(c[0], c[1], 1.0))
        .collect();
    let key: Vec<usize> = (0..res.poses.len())
        .filter(|&i| res.keyframes.contains(&res.poses[i].frame))
        .collect();
    let step = (key.len() / 40).max(1);
    for &idx in key.iter().step_by(step) {
        let p = &res.poses[idx];
        let off = vertices.len();
        for ray in &rays {
            vertices.push((p.c - origin + 2.0 * (p.r * ray), [255, 180, 40]));
        }
        for i in 0..4 {
            edges.push((np + idx, off + i));
            edges.push((off + i, off + (i + 1) % 4));
        }
    }
    let mut s = String::new();
    write!(
        s,
        "ply\nformat ascii 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement edge {}\nproperty int vertex1\nproperty int vertex2\nend_header\n",
        vertices.len(),
        edges.len()
    )?;
    for (v, c) in &vertices {
        writeln!(
            s,
            "{:.5} {:.5} {:.5} {} {} {}",
            v.x, v.y, v.z, c[0], c[1], c[2]
        )?;
    }
    for (a, b) in &edges {
        writeln!(s, "{a} {b}")?;
    }
    std::fs::write(dir.join("map.ply"), s)?;
    std::fs::write(
        dir.join("map_origin.json"),
        serde_json::to_string(&json!({"origin": [origin.x, origin.y, origin.z]}))? + "\n",
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thumbnail_matches_pil_sizes() {
        assert_eq!(thumbnail_size(4000, 3000, 1800), (1800, 1350));
        assert_eq!(thumbnail_size(1000, 3001, 1800), (600, 1800));
        assert_eq!(thumbnail_size(900, 500, 1800), (900, 500));
    }
}
