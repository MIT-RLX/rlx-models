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

//! An independent Kume et al. CVIU 2015 reproduction (`baselines/kume/`):
//! gravity-rectified image to orthophoto matching with the paper's local
//! verification (Sec. 3.2, Eqs. 1-3), sampled bundle adjustment with
//! separated map views (Sec. 4.2) and the angular plus horizontal-control
//! bundle adjustment of Eqs. (4)-(8) (`solver.cpp`, here a sparse Schur
//! Levenberg-Marquardt solver).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Result, anyhow, bail, ensure};
use nalgebra::{DMatrix, DVector, Matrix3, Matrix6, Matrix6x3, Vector3, Vector6};
use serde_json::{Value, json};

use super::align::similarity;
use super::colmap::{Model, stem_frame};
use super::kdtree::KdTree;
use super::rng::NpRng;
use super::sift::{KeyPoint, Sift, knn2};
use super::{Matcher, load_rgb};
use crate::flexglue::Rgb;
use crate::image::Gray;
use crate::lie::{Mat3, SO3, Vec2, Vec3};
use crate::npz::{self, Array};
use crate::scene::Orthophoto;

// ---------------------------------------------------------------- geometry

/// Mean horizontal angle between each view's map rays and targets, Eqs.
/// (9)-(10) (`frame_angles`); `rotvec_wc` rotates world to camera.
pub fn frame_angles(
    rotvec_wc: &[Vec3],
    c: &[Vec3],
    map_cam: &[usize],
    map_rays: &[Vec2],
    map_xy: &[Vec2],
) -> BTreeMap<usize, f64> {
    let mut sums: BTreeMap<usize, (f64, usize)> = BTreeMap::new();
    for ((cam, ray), xy) in map_cam.iter().zip(map_rays).zip(map_xy) {
        let r = SO3::exp(&rotvec_wc[*cam]).matrix();
        let d = (r.transpose() * Vec3::new(ray.x, ray.y, 1.0)).xy();
        let t = xy - c[*cam].xy();
        let angle = if d.norm() < 1e-10 || t.norm() < 1e-10 {
            f64::INFINITY
        } else {
            (d.x * t.y - d.y * t.x).abs().atan2(d.dot(&t)).to_degrees()
        };
        let e = sums.entry(*cam).or_insert((0.0, 0));
        e.0 += angle;
        e.1 += 1;
    }
    sums.into_iter()
        .map(|(k, (s, n))| (k, s / n as f64))
        .collect()
}

/// Pairwise-separated mean map-match positions, Sec. 4.2 (`separated_sample`).
pub fn separated_sample(
    frame_ids: &[usize],
    centroids: &[Vec2],
    rng: &mut NpRng,
    count: usize,
    separation_m: f64,
) -> Result<Vec<usize>> {
    ensure!(
        frame_ids.len() >= count,
        "fewer locally verified frames than the fixed sample count"
    );
    for _ in 0..1000 {
        let ids = rng.choice(frame_ids.len(), count);
        let ok = (0..count).all(|a| {
            (a + 1..count).all(|b| (centroids[ids[a]] - centroids[ids[b]]).norm() > separation_m)
        });
        if ok {
            return Ok(ids.iter().map(|i| frame_ids[*i]).collect());
        }
    }
    bail!("cannot sample frames with the fixed spatial separation")
}

/// Bilinear sample of a gray image on OpenCV's 1/32 pixel grid, zero
/// outside (`warpPerspective`, `INTER_LINEAR`, constant border).
fn sample_linear(g: &Gray, x: f64, y: f64) -> u8 {
    let (qx, qy) = ((x * 32.0).round(), (y * 32.0).round());
    let (x0, y0) = ((qx / 32.0).floor(), (qy / 32.0).floor());
    let (fx, fy) = (qx / 32.0 - x0, qy / 32.0 - y0);
    let (x0, y0) = (x0 as i64, y0 as i64);
    let px = |c: i64, r: i64| -> f64 {
        if c < 0 || r < 0 || c >= g.w as i64 || r >= g.h as i64 {
            0.0
        } else {
            g.at(c as usize, r as usize) as f64
        }
    };
    let v = (1.0 - fy) * ((1.0 - fx) * px(x0, y0) + fx * px(x0 + 1, y0))
        + fy * ((1.0 - fx) * px(x0, y0 + 1) + fx * px(x0 + 1, y0 + 1));
    v.round().clamp(0.0, 255.0) as u8
}

pub(crate) fn warp_perspective(g: &Gray, h: &Mat3, w: usize, hh: usize, nearest: bool) -> Gray {
    let hinv = h.try_inverse().unwrap_or_else(Mat3::identity);
    let mut data = vec![0u8; w * hh];
    for y in 0..hh {
        for x in 0..w {
            let p = hinv * Vec3::new(x as f64, y as f64, 1.0);
            if p.z.abs() < 1e-12 {
                continue;
            }
            let (sx, sy) = (p.x / p.z, p.y / p.z);
            data[y * w + x] = if nearest {
                let (c, r) = (sx.round() as i64, sy.round() as i64);
                if c < 0 || r < 0 || c >= g.w as i64 || r >= g.h as i64 {
                    0
                } else {
                    g.at(c as usize, r as usize)
                }
            } else {
                sample_linear(g, sx, sy)
            };
        }
    }
    Gray::new(w, hh, data)
}

/// Minimum over a `k x k` window (`cv2.erode`, outside ignored).
fn erode(g: &Gray, k: usize) -> Gray {
    let r = (k / 2) as i64;
    let (w, h) = (g.w as i64, g.h as i64);
    let mut tmp = vec![0u8; g.data.len()];
    for y in 0..h {
        for x in 0..w {
            tmp[(y * w + x) as usize] = ((x - r).max(0)..=(x + r).min(w - 1))
                .map(|xx| g.at(xx as usize, y as usize))
                .min()
                .unwrap();
        }
    }
    let mut out = vec![0u8; g.data.len()];
    for y in 0..h {
        for x in 0..w {
            out[(y * w + x) as usize] = ((y - r).max(0)..=(y + r).min(h - 1))
                .map(|yy| tmp[(yy * w + x) as usize])
                .min()
                .unwrap();
        }
    }
    Gray::new(g.w, g.h, out)
}

/// The image on a plane perpendicular to measured gravity, its valid mask
/// and the homography (`gravity_rectify`); yaw stays free.
pub fn gravity_rectify(
    gray: &Gray,
    k: &Mat3,
    up_camera: &Vec3,
    max_side: f64,
) -> Result<(Gray, Gray, Mat3)> {
    let z = -up_camera.normalize();
    let mut x = Vec3::x() - z * z.x;
    if x.norm() < 1e-6 {
        x = Vec3::y() - z * z.y;
    }
    let x = x.normalize();
    let b = Mat3::from_rows(&[x.transpose(), z.cross(&x).transpose(), z.transpose()]);
    let kinv = k
        .try_inverse()
        .ok_or_else(|| anyhow!("singular intrinsics"))?;
    let mut hm = k * b * kinv;
    let (w, h) = (gray.w as f64, gray.h as f64);
    let corners: Vec<Vec3> = [
        [0.0, 0.0],
        [w - 1.0, 0.0],
        [w - 1.0, h - 1.0],
        [0.0, h - 1.0],
    ]
    .iter()
    .map(|c| hm * Vec3::new(c[0], c[1], 1.0))
    .collect();
    ensure!(
        corners.iter().all(|c| c.z > 1e-5),
        "image crosses the gravity-plane horizon"
    );
    let pts: Vec<Vec2> = corners.iter().map(|c| c.xy() / c.z).collect();
    let lo = Vec2::new(
        pts.iter().map(|p| p.x).fold(f64::INFINITY, f64::min),
        pts.iter().map(|p| p.y).fold(f64::INFINITY, f64::min),
    );
    let hi = Vec2::new(
        pts.iter().map(|p| p.x).fold(f64::NEG_INFINITY, f64::max),
        pts.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max),
    );
    let scale = 1f64.min(max_side / (hi - lo).max());
    let t = Mat3::new(
        scale,
        0.0,
        -scale * lo.x,
        0.0,
        scale,
        -scale * lo.y,
        0.0,
        0.0,
        1.0,
    );
    hm = t * hm;
    let size = ((scale * (hi - lo)).add_scalar(1.0)).map(|v| v.ceil().max(1.0) as usize);
    let warped = warp_perspective(gray, &hm, size.x, size.y, false);
    let ones = Gray::new(gray.w, gray.h, vec![255; gray.w * gray.h]);
    let valid = erode(&warp_perspective(&ones, &hm, size.x, size.y, true), 9);
    Ok((warped, valid, hm))
}

// ------------------------------------------------------------ verification

/// Two-match similarity RANSAC with joint position, keypoint-scale and
/// orientation gates, Eqs. (1)-(3) (`verify`).
#[allow(clippy::too_many_arguments)]
pub fn verify(
    g: &[Vec2],
    a: &[Vec2],
    gs: &[f64],
    asz: &[f64],
    ga: &[f64],
    aa: &[f64],
    trials: usize,
    seed: u64,
) -> Result<(Vec<bool>, Value)> {
    let (distance_px, scale_ratio, orientation_deg, minimum) = (2.0, 2.0, 40.0, 4);
    let n = g.len();
    ensure!(
        n >= 2
            && a.len() == n
            && [gs, asz, ga, aa]
                .iter()
                .all(|v| v.len() == n && v.iter().all(|x| x.is_finite()))
            && g.iter().chain(a).all(|p| p.iter().all(|x| x.is_finite()))
            && gs.iter().chain(asz).all(|s| *s > 0.0),
        "invalid tentative SIFT correspondences"
    );
    let mut rng = NpRng::new(seed);
    let mut best: Option<((usize, f64), Vec<bool>, f64, f64, Vec2)> = None;
    for _ in 0..trials {
        let ij = rng.choice(n, 2);
        let (i, j) = (ij[0], ij[1]);
        let (dg, da) = (g[j] - g[i], a[j] - a[i]);
        let den = dg.dot(&dg);
        if den < 1e-12 {
            continue;
        }
        let cosine = dg.dot(&da) / den;
        let sine = (dg.x * da.y - dg.y * da.x) / den;
        let s = cosine.hypot(sine);
        if s <= 1e-10 {
            continue;
        }
        let am = nalgebra::Matrix2::new(cosine, -sine, sine, cosine);
        let t = a[i] - am * g[i];
        let theta = sine.atan2(cosine).to_degrees();
        let res: Vec<f64> = g
            .iter()
            .zip(a)
            .map(|(p, q)| (am * p + t - q).norm())
            .collect();
        let mask: Vec<bool> = (0..n)
            .map(|k| {
                let ratio = gs[k] * s / asz[k];
                let angle = ((ga[k] + theta - aa[k] + 180.0).rem_euclid(360.0) - 180.0).abs();
                res[k] < distance_px
                    && ratio.max(1.0 / ratio) < scale_ratio
                    && angle < orientation_deg
            })
            .collect();
        let key = (
            mask.iter().filter(|m| **m).count(),
            -res.iter().map(|r| r.min(distance_px).powi(2)).sum::<f64>(),
        );
        if best
            .as_ref()
            .is_none_or(|(k, ..)| key.0 > k.0 || (key.0 == k.0 && key.1 > k.1))
        {
            best = Some((key, mask, s, theta, t));
        }
    }
    let Some(((count, _), mask, s, theta, t)) = best.filter(|b| b.0.0 >= minimum) else {
        bail!("insufficient local orientation/scale consensus")
    };
    Ok((
        mask,
        json!({"inliers": count, "tentative": n, "scale": s, "rotation_deg": theta, "translation_px": [t.x, t.y], "trials": trials}),
    ))
}

/// Kume's two-pair similarity model on positions only (`position_verify`).
pub fn position_verify(g: &[Vec2], a: &[Vec2], seed: u64) -> Result<Vec<bool>> {
    ensure!(g.len() >= 4, "fewer than four tentative matches");
    let mut rng = NpRng::new(seed);
    let mut best: Option<((usize, f64), Vec<bool>)> = None;
    for _ in 0..1000 {
        let ij = rng.choice(g.len(), 2);
        let (dg, da) = (g[ij[1]] - g[ij[0]], a[ij[1]] - a[ij[0]]);
        let den = dg.dot(&dg);
        if den < 1e-12 {
            continue;
        }
        let c = dg.dot(&da) / den;
        let s = (dg.x * da.y - dg.y * da.x) / den;
        if c.hypot(s) < 1e-10 {
            continue;
        }
        let am = nalgebra::Matrix2::new(c, -s, s, c);
        let t = a[ij[0]] - am * g[ij[0]];
        let res: Vec<f64> = g
            .iter()
            .zip(a)
            .map(|(p, q)| (am * p + t - q).norm())
            .collect();
        let mask: Vec<bool> = res.iter().map(|r| *r < 2.0).collect();
        let key = (
            mask.iter().filter(|m| **m).count(),
            -res.iter().map(|r| r.min(2.0).powi(2)).sum::<f64>(),
        );
        if best
            .as_ref()
            .is_none_or(|(k, _)| key.0 > k.0 || (key.0 == k.0 && key.1 > k.1))
        {
            best = Some((key, mask));
        }
    }
    match best {
        Some((k, m)) if k.0 >= 4 => Ok(m),
        _ => bail!("insufficient position-only similarity consensus"),
    }
}

/// Links verified rectified-image matches to the view's SfM keypoints
/// within 3 px, one per point (`associate`): point ids, map XY and pixels.
pub fn associate(
    g: &[Vec2],
    a: &[Vec2],
    keep: &[bool],
    h: &Mat3,
    affine: &[[f64; 3]; 2],
    observations: &[Vec2],
    point_ids: &[usize],
) -> (Vec<usize>, Vec<Vec2>, Vec<Vec2>) {
    let hinv = h.try_inverse().unwrap_or_else(Mat3::identity);
    let tree = KdTree::new(observations.iter().map(|p| [p.x, p.y]).collect());
    let mut linked: Vec<(f64, usize, usize, Vec2)> = Vec::new();
    let mut j = 0;
    for ((p, q), k) in g.iter().zip(a).zip(keep) {
        if !*k {
            continue;
        }
        let v = hinv * Vec3::new(p.x, p.y, 1.0);
        let xy = Vec2::new(
            affine[0][0] * q.x + affine[0][1] * q.y + affine[0][2],
            affine[1][0] * q.x + affine[1][1] * q.y + affine[1][2],
        );
        if let Some((d, n)) = tree.nearest(&[v.x / v.z, v.y / v.z], 3.0) {
            linked.push((d, j, n, xy));
        }
        j += 1;
    }
    linked.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
    let mut seen = std::collections::HashSet::new();
    let (mut ids, mut xys, mut uvs) = (Vec::new(), Vec::new(), Vec::new());
    for (_, _, n, xy) in linked {
        if seen.insert(point_ids[n]) {
            ids.push(point_ids[n]);
            xys.push(xy);
            uvs.push(observations[n]);
        }
    }
    (ids, xys, uvs)
}

// ----------------------------------------------------------------- problem

/// The bundle problem (`problem.npz`).
#[derive(Debug, Clone, Default)]
pub struct Problem {
    pub frames: Vec<i64>,
    pub rotvec_wc: Vec<Vec3>,
    pub c: Vec<Vec3>,
    pub x: Vec<Vec3>,
    pub cam: Vec<usize>,
    pub point: Vec<usize>,
    pub rays: Vec<Vec2>,
    pub map_cam: Vec<usize>,
    pub map_ids: Vec<usize>,
    pub map_xy: Vec<Vec2>,
    pub map_rays: Vec<Vec2>,
}

impl Problem {
    pub fn arrays(&self) -> BTreeMap<String, Array> {
        let ints = |v: &[usize]| Array::i64(v.iter().map(|x| *x as i64).collect());
        let mut a = BTreeMap::new();
        a.insert("frames".into(), Array::i64(self.frames.clone()));
        a.insert("rotvec_wc".into(), super::vec3s(&self.rotvec_wc));
        a.insert("C".into(), super::vec3s(&self.c));
        a.insert("X".into(), super::vec3s(&self.x));
        a.insert("cam".into(), ints(&self.cam));
        a.insert("point".into(), ints(&self.point));
        a.insert("map_cam".into(), ints(&self.map_cam));
        a.insert("map_ids".into(), ints(&self.map_ids));
        a.insert("rays".into(), super::vec2s(&self.rays));
        a.insert("map_xy".into(), super::vec2s(&self.map_xy));
        a.insert("map_rays".into(), super::vec2s(&self.map_rays));
        a
    }
}

/// Image-to-orthophoto matcher of [`prepare`].
pub enum KumeMatcher<'a> {
    Sift,
    Learned(&'a mut dyn Matcher),
}

fn gray_rgb(g: &Gray) -> Rgb {
    Rgb {
        w: g.w,
        h: g.h,
        data: g.data.iter().flat_map(|v| [*v, *v, *v]).collect(),
    }
}

/// SIFT matches of a rectified image to an orthophoto crop with the ratio
/// test and local verification (`sift_matches`).
fn sift_matches(
    query: &Gray,
    mask: &Gray,
    ortho: &Gray,
    seed: u64,
) -> Result<(Vec<Vec2>, Vec<Vec2>, Vec<bool>)> {
    let sift = Sift::new(8000);
    let (ka, da) = sift.detect_and_compute(query, Some(mask));
    let (kb, db) = sift.detect_and_compute(ortho, None);
    ensure!(
        !da.is_empty() && !db.is_empty(),
        "insufficient SIFT descriptors"
    );
    let pairs: Vec<(KeyPoint, KeyPoint)> = if db.len() >= 2 {
        knn2(&da, &db)
            .iter()
            .enumerate()
            .filter(|(_, m)| m[0].1 < 0.8 * m[1].1)
            .map(|(i, m)| (ka[i], kb[m[0].0]))
            .collect()
    } else {
        Vec::new()
    };
    ensure!(pairs.len() >= 4, "insufficient descriptor matches");
    let uv: Vec<Vec2> = pairs
        .iter()
        .map(|(a, _)| Vec2::new(a.x as f64, a.y as f64))
        .collect();
    let map_uv: Vec<Vec2> = pairs
        .iter()
        .map(|(_, b)| Vec2::new(b.x as f64, b.y as f64))
        .collect();
    let f = |sel: fn(&KeyPoint) -> f32, first: bool| -> Vec<f64> {
        pairs
            .iter()
            .map(|(a, b)| sel(if first { a } else { b }) as f64)
            .collect()
    };
    let (keep, _) = verify(
        &uv,
        &map_uv,
        &f(|k| k.size, true),
        &f(|k| k.size, false),
        &f(|k| k.angle, true),
        &f(|k| k.angle, false),
        1000,
        seed,
    )?;
    Ok((uv, map_uv, keep))
}

/// Kume controls (`kume_controls.npz`): noisy GPS and the measured up
/// vector in each camera.
pub struct Controls {
    pub frames: Vec<i64>,
    pub gps: Vec<Vec3>,
    pub up_camera: Vec<Vec3>,
}

impl Controls {
    pub fn load(path: &Path) -> Result<Self> {
        let a = npz::read_npz(path)?;
        Ok(Self {
            frames: a
                .get("frames")
                .ok_or_else(|| anyhow!("controls without frames"))?
                .as_f64()?
                .iter()
                .map(|v| *v as i64)
                .collect(),
            gps: super::array_vec3(&a, "gps")?,
            up_camera: super::array_vec3(&a, "up_camera")?,
        })
    }
}

/// Builds the bundle problem: the SfM model placed on the GPS fixes, its
/// image observations and the verified map controls (`prepare`).
pub fn prepare(
    model: &Model,
    image_dir: &Path,
    dop: &Orthophoto,
    controls: &Controls,
    mut matcher: KumeMatcher,
) -> Result<Problem> {
    let mut photos: Vec<(i64, &super::colmap::Image)> = model
        .images
        .values()
        .map(|im| Ok((stem_frame(&im.name)?, im)))
        .collect::<Result<_>>()?;
    photos.sort_by_key(|(f, _)| *f);
    let index: HashMap<i64, usize> = controls
        .frames
        .iter()
        .enumerate()
        .map(|(i, f)| (*f, i))
        .collect();
    let sel: Vec<usize> = photos
        .iter()
        .map(|(f, _)| {
            index
                .get(f)
                .copied()
                .ok_or_else(|| anyhow!("frame {f} has no control"))
        })
        .collect::<Result<_>>()?;
    let gps: Vec<Vec3> = sel.iter().map(|i| controls.gps[*i]).collect();
    let up: Vec<Vec3> = sel.iter().map(|i| controls.up_camera[*i]).collect();
    let local_c: Vec<Vec3> = photos.iter().map(|(_, im)| im.center()).collect();
    let local_r: Vec<Mat3> = photos.iter().map(|(_, im)| im.r.transpose()).collect();
    let (scale, rotation, translation) = similarity(&local_c, &gps);
    ensure!(
        scale.is_finite() && scale > 0.0,
        "degenerate GPS similarity"
    );
    let mut counts: HashMap<u64, usize> = HashMap::new();
    for (_, im) in &photos {
        for (_, p) in &im.points2d {
            if let Some(p) = p {
                *counts.entry(*p).or_insert(0) += 1;
            }
        }
    }
    let mut ids: Vec<u64> = counts
        .iter()
        .filter(|(p, c)| **c >= 2 && model.points.contains_key(p))
        .map(|(p, _)| *p)
        .collect();
    ids.sort_unstable();
    let point_index: HashMap<u64, usize> = ids.iter().enumerate().map(|(i, p)| (*p, i)).collect();
    let mut pb = Problem {
        frames: photos.iter().map(|(f, _)| *f).collect(),
        c: local_c
            .iter()
            .map(|c| scale * rotation * c + translation)
            .collect(),
        x: ids
            .iter()
            .map(|p| scale * rotation * model.points[p].xyz + translation)
            .collect(),
        ..Default::default()
    };
    let rotations: Vec<Mat3> = local_r.iter().map(|r| rotation * r).collect();
    pb.rotvec_wc = rotations
        .iter()
        .map(|r| SO3::from_matrix(&r.transpose()).log())
        .collect();
    for (i, (frame, image)) in photos.iter().enumerate() {
        let observed: Vec<(Vec2, usize)> = image
            .points2d
            .iter()
            .filter_map(|(xy, p)| p.and_then(|p| point_index.get(&p)).map(|k| (*xy, *k)))
            .collect();
        let uv: Vec<Vec2> = observed.iter().map(|(xy, _)| *xy).collect();
        let pids: Vec<usize> = observed.iter().map(|(_, k)| *k).collect();
        let k = model.cameras[&image.camera_id].k();
        let kinv = k
            .try_inverse()
            .ok_or_else(|| anyhow!("singular intrinsics"))?;
        let rays = |px: &[Vec2]| -> Vec<Vec2> {
            px.iter()
                .map(|p| {
                    let v = kinv * Vec3::new(p.x, p.y, 1.0);
                    v.xy() / v.z
                })
                .collect()
        };
        pb.cam.extend(std::iter::repeat_n(i, pids.len()));
        pb.point.extend(&pids);
        pb.rays.extend(rays(&uv));
        if pids.len() < 4 {
            continue;
        }
        let gray = super::gray(&load_rgb(&image_dir.join(&image.name))?);
        let seed = 365 + *frame as u64;
        let attempt = (|| -> Result<(Vec<usize>, Vec<Vec2>, Vec<Vec2>)> {
            let (rectified, mask, h) = gravity_rectify(&gray, &k, &up[i], 1024.0)?;
            let (query, map, keep, affine) = match &mut matcher {
                KumeMatcher::Sift => {
                    let out_w = 16usize.max((50.0 / dop.gsd).round() as usize);
                    let (crop, affine) = dop.crop(gps[i].xy(), 0.0, 25.0, 25.0, out_w);
                    let (q, m, keep) = sift_matches(&rectified, &mask, &super::gray(&crop), seed)?;
                    (q, m, keep, affine)
                }
                KumeMatcher::Learned(glue) => {
                    let xs: Vec<f64> = pids.iter().map(|p| pb.x[*p].x).collect();
                    let ys: Vec<f64> = pids.iter().map(|p| pb.x[*p].y).collect();
                    let q = |v: &[f64], p: f64| super::dop::percentile(v, p);
                    let (lo, hi) = (
                        Vec2::new(q(&xs, 2.0), q(&ys, 2.0)),
                        Vec2::new(q(&xs, 98.0), q(&ys, 98.0)),
                    );
                    let half = (hi - lo) / 2.0 + Vec2::new(25.0, 25.0);
                    let out_w =
                        4096usize.min(16usize.max((2.0 * half.x / dop.gsd).round() as usize));
                    let (crop, affine) = dop.crop((lo + hi) / 2.0, 0.0, half.x, half.y, out_w);
                    glue.seed(seed);
                    let m =
                        glue.pair(&gray_rgb(&rectified), &gray_rgb(&super::gray(&crop)), 5000)?;
                    let (mut qs, mut ms) = (Vec::new(), Vec::new());
                    for (a, b) in m.a.iter().zip(&m.b) {
                        let (x, y) = (a.x.round_ties_even() as i64, a.y.round_ties_even() as i64);
                        if x >= 0
                            && y >= 0
                            && (x as usize) < mask.w
                            && (y as usize) < mask.h
                            && mask.at(x as usize, y as usize) != 0
                        {
                            qs.push(*a);
                            ms.push(*b);
                        }
                    }
                    let keep = position_verify(&qs, &ms, seed)?;
                    (qs, ms, keep, affine)
                }
            };
            Ok(associate(&query, &map, &keep, &h, &affine, &uv, &pids))
        })();
        let Ok((indices, xy, track_uv)) = attempt else {
            continue;
        };
        if indices.len() >= 4 {
            pb.map_cam.extend(std::iter::repeat_n(i, indices.len()));
            pb.map_ids.extend(&indices);
            pb.map_xy.extend(xy);
            pb.map_rays.extend(rays(&track_uv));
        }
    }
    Ok(pb)
}

// ------------------------------------------------------------------ solver

/// Result of [`bundle_adjust`].
pub struct Solution {
    pub rotvec_wc: Vec<Vec3>,
    pub c: Vec<Vec3>,
    pub x: Vec<Vec3>,
    pub usable: bool,
    pub converged: bool,
    pub iterations: usize,
    pub initial_energy: f64,
    pub final_energy: f64,
}

/// Angular residual of `point` seen along `ray` (`Angular` of `solver.cpp`).
fn angular(rv: &Vec3, c: &Vec3, p: &Vec3, ray: &Vec2) -> [f64; 2] {
    let q = SO3::exp(rv).matrix() * (p - c);
    [
        (q.x - ray.x * q.z).atan2(ray.x * q.x + q.z),
        (q.y - ray.y * q.z).atan2(ray.y * q.y + q.z),
    ]
}

struct Blocks {
    /// Per observation: residual (2), d/d camera (2x6), d/d point (2x3).
    obs: Vec<([f64; 2], nalgebra::Matrix2x6<f64>, nalgebra::Matrix2x3<f64>)>,
}

/// Eqs. (4)-(8) bundle adjustment: angular image residuals (weight
/// `1/sqrt(n)`) and horizontal map controls (weight `sqrt(omega/m)`); the
/// first observed camera's height fixes the vertical gauge.
#[allow(clippy::too_many_arguments)]
pub fn bundle_adjust(
    rotvec: &[Vec3],
    centers: &[Vec3],
    points: &[Vec3],
    cameras: &[usize],
    point_ids: &[usize],
    rays: &[Vec2],
    map_ids: &[usize],
    map_xy: &[Vec2],
    omega: f64,
    max_iterations: usize,
) -> Result<Solution> {
    ensure!(
        !cameras.is_empty()
            && !map_ids.is_empty()
            && cameras.len() == point_ids.len()
            && rays.len() == cameras.len()
            && map_xy.len() == map_ids.len()
            && omega > 0.0,
        "invalid Kume BA input shapes or settings"
    );
    let (nc, np) = (centers.len(), points.len());
    let mut used_c = vec![false; nc];
    let mut used_p = vec![false; np];
    for (c, p) in cameras.iter().zip(point_ids) {
        ensure!(*c < nc && *p < np, "image observation index out of range");
        used_c[*c] = true;
        used_p[*p] = true;
    }
    for m in map_ids {
        ensure!(
            *m < np && used_p[*m],
            "map point has no perspective observation"
        );
    }
    let gauge = used_c.iter().position(|u| *u).unwrap();
    let wi = 1.0 / (cameras.len() as f64).sqrt();
    let wm = (omega / map_ids.len() as f64).sqrt();
    let (mut rv, mut cc, mut xx) = (rotvec.to_vec(), centers.to_vec(), points.to_vec());

    let cost = |rv: &[Vec3], cc: &[Vec3], xx: &[Vec3]| -> f64 {
        let mut s = 0.0;
        for ((c, p), ray) in cameras.iter().zip(point_ids).zip(rays) {
            let r = angular(&rv[*c], &cc[*c], &xx[*p], ray);
            s += wi * wi * (r[0] * r[0] + r[1] * r[1]);
        }
        for (m, xy) in map_ids.iter().zip(map_xy) {
            s += wm * wm * (xx[*m].xy() - xy).norm_squared();
        }
        0.5 * s
    };
    let linearize = |rv: &[Vec3], cc: &[Vec3], xx: &[Vec3]| -> Blocks {
        use rayon::prelude::*;
        let obs = (0..cameras.len())
            .into_par_iter()
            .map(|i| {
                let (c, p, ray) = (cameras[i], point_ids[i], &rays[i]);
                let r0 = angular(&rv[c], &cc[c], &xx[p], ray);
                let mut jc = nalgebra::Matrix2x6::zeros();
                let mut jp = nalgebra::Matrix2x3::zeros();
                for k in 0..9 {
                    let h = 1e-7
                        * if k < 3 {
                            1.0
                        } else if k < 6 {
                            cc[c][k - 3].abs().max(1.0)
                        } else {
                            xx[p][k - 6].abs().max(1.0)
                        };
                    let eval = |s: f64| {
                        let (mut a, mut b, mut q) = (rv[c], cc[c], xx[p]);
                        match k {
                            0..3 => a[k] += s,
                            3..6 => b[k - 3] += s,
                            _ => q[k - 6] += s,
                        }
                        angular(&a, &b, &q, ray)
                    };
                    let (fp, fm) = (eval(h), eval(-h));
                    for row in 0..2 {
                        let d = wi * (fp[row] - fm[row]) / (2.0 * h);
                        if k < 6 {
                            jc[(row, k)] = d;
                        } else {
                            jp[(row, k - 6)] = d;
                        }
                    }
                }
                ([wi * r0[0], wi * r0[1]], jc, jp)
            })
            .collect();
        Blocks { obs }
    };

    let initial = cost(&rv, &cc, &xx);
    let mut current = initial;
    let mut radius = 1e4;
    let mut decrease = 2.0;
    let mut converged = false;
    let mut iterations = 0;
    // camera index -> position among optimized cameras
    let cam_ids: Vec<usize> = (0..nc).filter(|c| used_c[*c]).collect();
    let cam_pos: HashMap<usize, usize> = cam_ids.iter().enumerate().map(|(i, c)| (*c, i)).collect();
    let m = cam_ids.len();
    while iterations < max_iterations {
        iterations += 1;
        let b = linearize(&rv, &cc, &xx);
        let mut hcc = vec![Matrix6::<f64>::zeros(); m];
        let mut gc = vec![Vector6::<f64>::zeros(); m];
        let mut hpp = vec![Matrix3::<f64>::zeros(); np];
        let mut gp = vec![Vector3::<f64>::zeros(); np];
        let mut hcp: HashMap<(usize, usize), Matrix6x3<f64>> = HashMap::new();
        for (i, (r, jc, jp)) in b.obs.iter().enumerate() {
            let (c, p) = (cam_pos[&cameras[i]], point_ids[i]);
            let rr = nalgebra::Vector2::new(r[0], r[1]);
            hcc[c] += jc.transpose() * jc;
            gc[c] += jc.transpose() * rr;
            hpp[p] += jp.transpose() * jp;
            gp[p] += jp.transpose() * rr;
            *hcp.entry((c, p)).or_insert_with(Matrix6x3::zeros) += jc.transpose() * jp;
        }
        for (mid, xy) in map_ids.iter().zip(map_xy) {
            let e = wm * (xx[*mid].xy() - xy);
            for k in 0..2 {
                hpp[*mid][(k, k)] += wm * wm;
                gp[*mid][k] += wm * e[k];
            }
        }
        // gauge: the first observed camera's height is held fixed
        let g_cam = cam_pos[&gauge];
        for k in 0..6 {
            hcc[g_cam][(5, k)] = 0.0;
            hcc[g_cam][(k, 5)] = 0.0;
        }
        gc[g_cam][5] = 0.0;
        for ((c, _), v) in hcp.iter_mut() {
            if *c == g_cam {
                for k in 0..3 {
                    v[(5, k)] = 0.0;
                }
            }
        }
        let gnorm = gc
            .iter()
            .map(|g| g.amax())
            .chain(gp.iter().map(|g| g.amax()))
            .fold(0.0, f64::max);
        if gnorm < 1e-12 {
            converged = true;
            break;
        }
        // diagonal of J^T J, clamped like Ceres' LM
        let dc: Vec<Vector6<f64>> = hcc
            .iter()
            .map(|h| h.diagonal().map(|v| v.clamp(1e-6, 1e32)))
            .collect();
        let dp: Vec<Vector3<f64>> = hpp
            .iter()
            .map(|h| h.diagonal().map(|v| v.clamp(1e-6, 1e32)))
            .collect();
        let mut accepted = false;
        while !accepted {
            let mu = 1.0 / radius;
            let hpp_inv: Vec<Option<Matrix3<f64>>> = hpp
                .iter()
                .zip(&dp)
                .enumerate()
                .map(|(p, (h, d))| {
                    used_p[p]
                        .then(|| (h + Matrix3::from_diagonal(&(d * mu))).try_inverse())
                        .flatten()
                })
                .collect();
            let mut s = DMatrix::<f64>::zeros(6 * m, 6 * m);
            let mut rhs = DVector::<f64>::zeros(6 * m);
            for c in 0..m {
                let hd = hcc[c] + Matrix6::from_diagonal(&(dc[c] * mu));
                s.fixed_view_mut::<6, 6>(6 * c, 6 * c).copy_from(&hd);
                rhs.fixed_rows_mut::<6>(6 * c).copy_from(&(-gc[c]));
            }
            if g_cam < m {
                for k in 0..6 * m {
                    s[(6 * g_cam + 5, k)] = 0.0;
                    s[(k, 6 * g_cam + 5)] = 0.0;
                }
            }
            // Schur complement over the points
            let mut by_point: HashMap<usize, Vec<(usize, Matrix6x3<f64>)>> = HashMap::new();
            for ((c, p), v) in &hcp {
                by_point.entry(*p).or_default().push((*c, *v));
            }
            for (p, list) in &by_point {
                let Some(inv) = hpp_inv[*p] else { continue };
                for (ca, wa) in list {
                    let wa_inv = wa * inv;
                    let rp = wa_inv * gp[*p];
                    let mut seg = rhs.fixed_rows_mut::<6>(6 * ca);
                    seg += rp;
                    for (cb, wb) in list {
                        let blk = wa_inv * wb.transpose();
                        let mut v = s.fixed_view_mut::<6, 6>(6 * ca, 6 * cb);
                        v -= blk;
                    }
                }
            }
            s[(6 * g_cam + 5, 6 * g_cam + 5)] = 1.0;
            rhs[6 * g_cam + 5] = 0.0;
            let dcams = match s.clone().cholesky() {
                Some(ch) => ch.solve(&rhs),
                None => match s.lu().solve(&rhs) {
                    Some(v) => v,
                    None => {
                        radius /= decrease;
                        decrease *= 2.0;
                        if radius < 1e-32 {
                            break;
                        }
                        continue;
                    }
                },
            };
            let mut dpts = vec![Vector3::<f64>::zeros(); np];
            for p in 0..np {
                let Some(inv) = hpp_inv[p] else { continue };
                let mut r = -gp[p];
                if let Some(list) = by_point.get(&p) {
                    for (c, w) in list {
                        r -= w.transpose() * dcams.fixed_rows::<6>(6 * c);
                    }
                }
                dpts[p] = inv * r;
            }
            let (mut rv2, mut cc2, mut xx2) = (rv.clone(), cc.clone(), xx.clone());
            let mut step2 = 0.0;
            for (i, c) in cam_ids.iter().enumerate() {
                let d = dcams.fixed_rows::<6>(6 * i);
                rv2[*c] += Vec3::new(d[0], d[1], d[2]);
                cc2[*c] += Vec3::new(d[3], d[4], d[5]);
                step2 += d.norm_squared();
            }
            for p in 0..np {
                xx2[p] += dpts[p];
                step2 += dpts[p].norm_squared();
            }
            // model decrease: -g.d - 0.5 d^T H d, from the linearized residuals
            let mut model = 0.0;
            for (i, (r, jc, jp)) in b.obs.iter().enumerate() {
                let c = cam_pos[&cameras[i]];
                let lin = jc * dcams.fixed_rows::<6>(6 * c) + jp * dpts[point_ids[i]];
                let r0 = nalgebra::Vector2::new(r[0], r[1]);
                model += r0.norm_squared() - (r0 + lin).norm_squared();
            }
            for (mid, xy) in map_ids.iter().zip(map_xy) {
                let e = wm * (xx[*mid].xy() - xy);
                let lin = wm * dpts[*mid].xy();
                model += e.norm_squared() - (e + lin).norm_squared();
            }
            model *= 0.5;
            let new = cost(&rv2, &cc2, &xx2);
            let rho = (current - new) / model.max(1e-300);
            if new.is_finite() && model > 0.0 && rho > 1e-3 {
                let xnorm2: f64 = rv
                    .iter()
                    .chain(&cc)
                    .chain(&xx)
                    .map(|v| v.norm_squared())
                    .sum();
                let small_cost = (current - new) < 1e-8 * current;
                let small_step = step2.sqrt() < 1e-10 * (xnorm2.sqrt() + 1e-10);
                rv = rv2;
                cc = cc2;
                xx = xx2;
                current = new;
                radius /= (1.0f64 / 3.0).max(1.0 - (2.0 * rho - 1.0).powi(3));
                decrease = 2.0;
                accepted = true;
                if small_cost || small_step {
                    converged = true;
                }
            } else {
                radius /= decrease;
                decrease *= 2.0;
                if radius < 1e-32 {
                    break;
                }
            }
        }
        if !accepted || converged {
            converged |= !accepted && current < 1e-30;
            break;
        }
    }
    let usable = rv
        .iter()
        .chain(&cc)
        .chain(&xx)
        .all(|v| v.iter().all(|x| x.is_finite()));
    Ok(Solution {
        rotvec_wc: rv,
        c: cc,
        x: xx,
        usable,
        converged,
        iterations,
        initial_energy: 2.0 * initial,
        final_energy: 2.0 * current,
    })
}

/// Registered views: camera-to-world `r`, centres and adjusted points.
pub struct Registered {
    pub frames: Vec<i64>,
    pub c: Vec<Vec3>,
    pub r: Vec<Mat3>,
    pub x: Vec<Vec3>,
}

/// Sampled bundle adjustments over separated map views, then the final
/// adjustment of the inlier views (`optimize`); `Err(reason)` without map
/// support (`RegistrationFailure`).
pub fn optimize(data: &Problem, trials: usize) -> Result<std::result::Result<Registered, String>> {
    let mut frame_ids: Vec<usize> = data.map_cam.clone();
    frame_ids.sort_unstable();
    frame_ids.dedup();
    if frame_ids.len() < 4 {
        return Ok(Err("At least four matched views are required".into()));
    }
    let centroids: Vec<Vec2> = frame_ids
        .iter()
        .map(|f| {
            let pts: Vec<Vec2> = data
                .map_cam
                .iter()
                .zip(&data.map_xy)
                .filter(|(c, _)| *c == f)
                .map(|(_, p)| *p)
                .collect();
            pts.iter().sum::<Vec2>() / pts.len() as f64
        })
        .collect();
    let mut rng = NpRng::new(365);
    let solve = |rv: &[Vec3], c: &[Vec3], x: &[Vec3], selected: &[usize]| -> Result<Solution> {
        let keep: Vec<bool> = data.map_cam.iter().map(|c| selected.contains(c)).collect();
        let pick = |v: &[usize]| -> Vec<usize> {
            v.iter()
                .zip(&keep)
                .filter(|(_, k)| **k)
                .map(|(x, _)| *x)
                .collect()
        };
        let xy: Vec<Vec2> = data
            .map_xy
            .iter()
            .zip(&keep)
            .filter(|(_, k)| **k)
            .map(|(x, _)| *x)
            .collect();
        bundle_adjust(
            rv,
            c,
            x,
            &data.cam,
            &data.point,
            &data.rays,
            &pick(&data.map_ids),
            &xy,
            1e-5,
            100,
        )
    };
    let mut best: Option<(Solution, Vec<usize>)> = None;
    for _ in 0..trials {
        let sample = separated_sample(&frame_ids, &centroids, &mut rng, 4, 25.0)?;
        let sol = solve(&data.rotvec_wc, &data.c, &data.x, &sample)?;
        if sol.usable {
            let means = frame_angles(
                &sol.rotvec_wc,
                &sol.c,
                &data.map_cam,
                &data.map_rays,
                &data.map_xy,
            );
            let inliers: Vec<usize> = means
                .iter()
                .filter(|(_, a)| **a < 5.0)
                .map(|(i, _)| *i)
                .collect();
            let all = inliers.len() == frame_ids.len();
            if best.as_ref().is_none_or(|(_, b)| inliers.len() > b.len()) {
                best = Some((sol, inliers));
            }
            if all {
                break;
            }
        }
    }
    let Some((sol, inliers)) = best.filter(|(_, i)| i.len() >= 4) else {
        return Ok(Err("Fewer than four inlier views".into()));
    };
    let fin = solve(&sol.rotvec_wc, &sol.c, &sol.x, &inliers)?;
    ensure!(fin.usable, "final inlier bundle adjustment failed");
    Ok(Ok(Registered {
        frames: data.frames.clone(),
        r: fin
            .rotvec_wc
            .iter()
            .map(|v| SO3::exp(v).matrix().transpose())
            .collect(),
        c: fin.c,
        x: fin.x,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_finds_the_similarity() {
        let n = 30;
        let g: Vec<Vec2> = (0..n)
            .map(|i| Vec2::new((i * 13 % 29) as f64, (i * 7 % 31) as f64))
            .collect();
        let (s, th) = (1.5f64, 0.3f64);
        let a: Vec<Vec2> = g
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let q = s * Vec2::new(
                    th.cos() * p.x - th.sin() * p.y,
                    th.sin() * p.x + th.cos() * p.y,
                ) + Vec2::new(5.0, 9.0);
                if i % 5 == 0 {
                    q + Vec2::new(20.0, 0.0)
                } else {
                    q
                }
            })
            .collect();
        let gs = vec![2.0; n];
        let asz = vec![3.0; n];
        let ga = vec![10.0; n];
        let aa = vec![10.0 + th.to_degrees(); n];
        let (mask, info) = verify(&g, &a, &gs, &asz, &ga, &aa, 1000, 365).unwrap();
        assert_eq!(info["inliers"], 24);
        assert!(mask.iter().enumerate().all(|(i, m)| *m == (i % 5 != 0)));
        // with noise the winning pair is the original's (same numpy draws)
        let a2: Vec<Vec2> = a
            .iter()
            .enumerate()
            .map(|(i, p)| p + (i as f64 * 1.3).sin() * Vec2::new(0.7, -0.4))
            .collect();
        let (_, info) = verify(&g, &a2, &gs, &asz, &ga, &aa, 1000, 365).unwrap();
        assert_eq!(info["inliers"], 24);
        assert!((info["scale"].as_f64().unwrap() - 1.4971857486018565).abs() < 1e-12);
        assert!((info["rotation_deg"].as_f64().unwrap() - 16.743978101741885).abs() < 1e-10);
        let keep = position_verify(&g, &a2, 7).unwrap();
        assert!(keep.iter().enumerate().all(|(i, m)| *m == (i % 5 != 0)));
    }

    #[test]
    fn rectification_of_a_level_camera_is_a_scaling() {
        let g = Gray::new(64, 48, (0..64 * 48).map(|i| (i % 251) as u8).collect());
        let k = Mat3::new(50.0, 0.0, 32.0, 0.0, 50.0, 24.0, 0.0, 0.0, 1.0);
        // camera looking straight down: up is -z in the camera
        let (w, mask, h) = gravity_rectify(&g, &k, &Vec3::new(0.0, 0.0, -1.0), 1024.0).unwrap();
        assert!((h - Mat3::identity()).abs().max() < 1e-12);
        assert_eq!((w.w, w.h), (64, 48));
        assert_eq!(w.data, g.data);
        assert_eq!(mask.at(32, 24), 255);
        assert_eq!(mask.at(0, 0), 255);
        // a tilted camera against the original (OpenCV warpPerspective)
        let (w, mask, h) = gravity_rectify(&g, &k, &Vec3::new(0.2, -0.1, -1.0), 1024.0).unwrap();
        let expected = [
            0.8987670775609508,
            0.06042131613855131,
            0.0,
            -0.13940134548835595,
            1.064737862954167,
            8.782284765766425,
            -0.003903600291794133,
            0.0019518001458970664,
            1.0539720787844158,
        ];
        assert!((h - Mat3::from_row_slice(&expected)).abs().max() < 1e-12);
        assert_eq!((w.w, w.h), (72, 57));
        assert_eq!((w.at(30, 20), w.at(40, 5)), (164, 118));
        let sum: i64 = w.data.iter().map(|v| *v as i64).sum();
        assert!((sum - 419944).abs() < 200, "{sum}");
        assert_eq!(mask.data.iter().filter(|v| **v > 0).count(), 2470);
    }

    #[test]
    fn bundle_adjustment_reaches_the_map_controls() {
        // four nadir cameras over a textured ground; the start is shifted
        let truth_c: Vec<Vec3> = (0..4)
            .map(|i| Vec3::new(40.0 * (i % 2) as f64, 40.0 * (i / 2) as f64, 60.0))
            .collect();
        let down = SO3::exp(&Vec3::new(std::f64::consts::PI, 0.0, 0.0)).matrix();
        let rv_wc: Vec<Vec3> = (0..4)
            .map(|_| SO3::from_matrix(&down.transpose()).log())
            .collect();
        let pts: Vec<Vec3> = (0..64)
            .map(|i| {
                Vec3::new(
                    (i % 8) as f64 * 8.0 - 8.0,
                    (i / 8) as f64 * 8.0 - 8.0,
                    ((i * 7) % 5) as f64,
                )
            })
            .collect();
        let (mut cams, mut pids, mut rays) = (Vec::new(), Vec::new(), Vec::new());
        for (c, center) in truth_c.iter().enumerate() {
            for (p, x) in pts.iter().enumerate() {
                let q = down.transpose() * (x - center);
                cams.push(c);
                pids.push(p);
                rays.push(q.xy() / q.z);
            }
        }
        let map_ids: Vec<usize> = (0..64).collect();
        let map_xy: Vec<Vec2> = pts.iter().map(|p| p.xy()).collect();
        let start_c: Vec<Vec3> = truth_c
            .iter()
            .map(|c| c + Vec3::new(3.0, -2.0, 0.0))
            .collect();
        let start_x: Vec<Vec3> = pts.iter().map(|p| p + Vec3::new(3.0, -2.0, 0.0)).collect();
        let sol = bundle_adjust(
            &rv_wc, &start_c, &start_x, &cams, &pids, &rays, &map_ids, &map_xy, 1e-5, 100,
        )
        .unwrap();
        assert!(
            sol.usable && sol.final_energy < 1e-12,
            "{}",
            sol.final_energy
        );
        for (c, t) in sol.c.iter().zip(&truth_c) {
            assert!((c - t).norm() < 1e-4, "{c:?} {t:?}");
        }
    }
}
