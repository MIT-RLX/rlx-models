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

//! Georeferencing of a local trajectory from map poses or point
//! correspondences (`baselines/shared/align.py`).

use std::collections::HashMap;

use anyhow::{Result, bail, ensure};
use nalgebra::Matrix3;

use super::SceneData;
use super::rng::NpRng;
use crate::lie::{Mat3, Vec2, Vec3};
use crate::surface::GridSurface;

/// Moves a trajectory so that its first pose is `(center, rotation)`.
pub fn align_first(
    centers: &[Vec3],
    rotations: &[Mat3],
    center: Vec3,
    rotation: Mat3,
) -> (Vec<Vec3>, Vec<Mat3>) {
    let t = rotation * rotations[0].transpose();
    (
        centers
            .iter()
            .map(|c| t * (c - centers[0]) + center)
            .collect(),
        rotations.iter().map(|r| t * r).collect(),
    )
}

/// Aligns segments between map anchors by the first anchor's orientation and
/// the two anchors' distance (`align_segments`).
pub fn align_segments(
    frames: &[i64],
    centers: &[Vec3],
    rotations: &[Mat3],
    anchors: &HashMap<i64, (Vec3, Mat3)>,
) -> Result<(Vec<Vec3>, Vec<Mat3>)> {
    let lookup: HashMap<i64, usize> = frames.iter().enumerate().map(|(i, f)| (*f, i)).collect();
    let mut keys: Vec<i64> = anchors
        .keys()
        .copied()
        .filter(|k| lookup.contains_key(k))
        .collect();
    keys.sort_unstable();
    ensure!(
        keys.len() >= 2,
        "at least two map anchors must intersect the trajectory"
    );
    let mut oc = vec![Vec3::zeros(); centers.len()];
    let mut or = vec![Mat3::zeros(); rotations.len()];
    for (index, w) in keys.windows(2).enumerate() {
        let (i, j) = (lookup[&w[0]], lookup[&w[1]]);
        let (center, rotation) = anchors[&w[0]];
        let t = rotation * rotations[i].transpose();
        let local = (centers[j] - centers[i]).norm();
        let map = (anchors[&w[1]].0 - center).norm();
        let scale = if local > 1e-6 && map > 1e-4 {
            map / local
        } else {
            1.0
        };
        let lo = if index == 0 { 0 } else { i };
        let hi = if index == keys.len() - 2 {
            frames.len()
        } else {
            j
        };
        for k in lo..hi {
            oc[k] = scale * (t * (centers[k] - centers[i])) + center;
            or[k] = t * rotations[k];
        }
    }
    Ok((oc, or))
}

/// Least-squares similarity `target = s R source + t` (`similarity`).
pub fn similarity(source: &[Vec3], target: &[Vec3]) -> (f64, Mat3, Vec3) {
    let n = source.len() as f64;
    let ms = source.iter().sum::<Vec3>() / n;
    let mt = target.iter().sum::<Vec3>() / n;
    let mut cov = Mat3::zeros();
    let mut var = 0.0;
    for (s, t) in source.iter().zip(target) {
        cov += (t - mt) * (s - ms).transpose();
        var += (s - ms).norm_squared();
    }
    let (u, sv, vt) = svd3(&cov);
    let sign = (u * vt).determinant().signum();
    let d = Mat3::from_diagonal(&Vec3::new(1.0, 1.0, sign));
    let r = u * d * vt;
    let scale = (sv[0] + sv[1] + sign * sv[2]) / var;
    (scale, r, mt - scale * r * ms)
}

/// SVD with singular values in descending order: `(U, s, V^T)`.
pub fn svd3(m: &Mat3) -> (Mat3, Vec3, Mat3) {
    let svd = m.svd(true, true);
    let (u, s, vt) = (svd.u.unwrap(), svd.singular_values, svd.v_t.unwrap());
    let mut order = [0usize, 1, 2];
    order.sort_by(|a, b| s[*b].total_cmp(&s[*a]));
    let uu = Matrix3::from_columns(&[u.column(order[0]), u.column(order[1]), u.column(order[2])]);
    let vv = Matrix3::from_rows(&[vt.row(order[0]), vt.row(order[1]), vt.row(order[2])]);
    (uu, Vec3::new(s[order[0]], s[order[1]], s[order[2]]), vv)
}

fn rank3(points: [Vec3; 3]) -> usize {
    let m = Mat3::from_columns(&[Vec3::zeros(), points[1] - points[0], points[2] - points[0]])
        .transpose();
    let s = m.singular_values();
    let tol = s.max() * 3.0 * f64::EPSILON;
    s.iter().filter(|v| **v > tol).count()
}

/// Similarity from model points to DSM points under `xy` (`fit_gcp`).
pub fn fit_gcp(
    points: &[Vec3],
    xy: &[Vec2],
    surface: &GridSurface,
    seed: u64,
) -> Result<(f64, Mat3, Vec3)> {
    let mut source = Vec::new();
    let mut target = Vec::new();
    for (p, q) in points.iter().zip(xy) {
        let h = surface.at(q.x, q.y);
        if h.is_finite() {
            source.push(*p);
            target.push(Vec3::new(q.x, q.y, h));
        }
    }
    ensure!(
        source.len() >= 30,
        "fewer than 30 valid DSM correspondences"
    );
    let inliers = |s: f64, r: &Mat3, t: &Vec3| -> Vec<bool> {
        source
            .iter()
            .zip(&target)
            .map(|(p, q)| (s * r * p + t - q).norm() < 1.5)
            .collect()
    };
    let count = |m: &[bool]| m.iter().filter(|b| **b).count();
    let mut best = vec![false; source.len()];
    let mut rng = NpRng::new(seed);
    for _ in 0..2000 {
        let idx = rng.choice(source.len(), 3);
        if rank3([source[idx[0]], source[idx[1]], source[idx[2]]]) < 2 {
            continue;
        }
        let s3: Vec<Vec3> = idx.iter().map(|i| source[*i]).collect();
        let t3: Vec<Vec3> = idx.iter().map(|i| target[*i]).collect();
        let (s, r, t) = similarity(&s3, &t3);
        let m = inliers(s, &r, &t);
        if count(&m) > count(&best) {
            best = m;
        }
    }
    let pick = |m: &[bool], v: &[Vec3]| -> Vec<Vec3> {
        v.iter()
            .zip(m)
            .filter(|(_, b)| **b)
            .map(|(p, _)| *p)
            .collect()
    };
    let mut fit = None;
    for _ in 0..3 {
        ensure!(count(&best) >= 30, "fewer than 30 inliers in DSM alignment");
        let (s, r, t) = similarity(&pick(&best, &source), &pick(&best, &target));
        best = inliers(s, &r, &t);
        fit = Some((s, r, t));
    }
    ensure!(count(&best) >= 30, "fewer than 30 inliers in DSM alignment");
    match fit {
        Some(f) => Ok(f),
        None => bail!("no DSM alignment"),
    }
}

/// `np.random.default_rng(0)`: `normal(0, 10)` then `normal(0, 10, 2)`, the
/// MultiFly prior perturbation of `camera_reference`.
const MULTIFLY_YAW_DEG: f64 = 1.257302210933933;
const MULTIFLY_XY_M: [f64; 2] = [-1.3210486329130189, 6.40422650443282];

/// The camera prior and elevation of the reconstruction's first frame
/// (`camera_reference`); MultiFly frames past the stream's first get the
/// benchmark's fixed perturbation of the reference pose.
pub fn camera_reference(
    scene: &SceneData,
    frame: i64,
    dataset: &str,
) -> Result<((Mat3, Vec2, f64), f64)> {
    let root = &scene.scene.root;
    let mut prior = crate::experiments::load_prior(&root.join("prior.json"))?;
    let (reference, _) = super::load_trajectory(&root.join("reference.npz"))?;
    let i = reference
        .frames
        .iter()
        .position(|f| *f == frame)
        .ok_or_else(|| anyhow::anyhow!("frame {frame} outside the reference"))?;
    if dataset == "MultiFly" && frame != scene.stream.frames[0] {
        let yaw = MULTIFLY_YAW_DEG.to_radians();
        let rz = crate::lie::SO3::exp(&Vec3::new(0.0, 0.0, yaw)).matrix();
        let c = reference.c[i];
        prior = (
            rz * reference.r[i],
            Vec2::new(c.x + MULTIFLY_XY_M[0], c.y + MULTIFLY_XY_M[1]),
            prior.2,
        );
    }
    Ok((prior, reference.c[i].z))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similarity_recovers_a_transform() {
        let r = crate::lie::SO3::exp(&Vec3::new(0.1, -0.2, 0.3)).matrix();
        let src: Vec<Vec3> = (0..10)
            .map(|i| Vec3::new(i as f64, (i * i) as f64 * 0.1, (i % 3) as f64))
            .collect();
        let dst: Vec<Vec3> = src
            .iter()
            .map(|p| 2.5 * r * p + Vec3::new(1.0, 2.0, 3.0))
            .collect();
        let (s, rr, t) = similarity(&src, &dst);
        assert!((s - 2.5).abs() < 1e-9);
        assert!((rr - r).abs().max() < 1e-9);
        assert!((t - Vec3::new(1.0, 2.0, 3.0)).norm() < 1e-9);
    }

    #[test]
    fn segments_follow_anchor_distances() {
        let frames: Vec<i64> = (0..5).collect();
        let c: Vec<Vec3> = (0..5).map(|i| Vec3::new(i as f64, 0.0, 0.0)).collect();
        let r = vec![Mat3::identity(); 5];
        let mut anchors = HashMap::new();
        anchors.insert(0, (Vec3::new(10.0, 0.0, 0.0), Mat3::identity()));
        anchors.insert(2, (Vec3::new(14.0, 0.0, 0.0), Mat3::identity()));
        let (oc, _) = align_segments(&frames, &c, &r, &anchors).unwrap();
        assert!((oc[1].x - 12.0).abs() < 1e-12);
        assert!((oc[4].x - 18.0).abs() < 1e-12);
    }
}
