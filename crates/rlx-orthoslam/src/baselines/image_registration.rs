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

//! Map alignment from reconstructed camera views matched to orthophoto
//! crops (`baselines/shared/image_registration.py`).

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Result, anyhow, ensure};

use super::colmap::{Image, Model};
use super::dop::{Fit, LocalModel, MapMatches, count, fit_dop, ransac_fixed_tilt};
use super::kdtree::KdTree;
use super::{Matcher, load_rgb};
use crate::lie::{Mat3, Vec2, Vec3};
use crate::scene::{Orthophoto, estimate_crop};

/// Options of [`align_images`].
pub struct ImageAlignment<'a> {
    /// Dense points replacing each sparse observation by its nearest.
    pub dense: Option<&'a [Vec3]>,
    pub frame_id: &'a dyn Fn(&str) -> Result<i64>,
    /// Collect matches with this fit instead of estimating one.
    pub guide: Option<Fit>,
    /// Hold the first camera's tilt (`ransac_fixed_tilt`) instead of `fit_dop`.
    pub fixed_tilt: bool,
}

/// Matches prior-guided crops in two rounds and fits the map alignment
/// (`align_images`); with a guide only the matches are returned.
#[allow(clippy::too_many_arguments)]
pub fn align_images(
    model: &Model,
    trajectory: &LocalModel,
    dop: &Orthophoto,
    image_dir: &Path,
    prior: &(Mat3, Vec2, f64),
    matcher: &mut dyn Matcher,
    opt: &ImageAlignment,
) -> Result<(Option<Fit>, MapMatches)> {
    let (centers, rotations) = (&trajectory.c, &trajectory.r);
    let (attitude, origin, height) = (prior.0, prior.1, prior.2);
    let tilt = attitude * rotations[0].transpose();
    let med = |k: usize| {
        let v: Vec<f64> = trajectory.sparse_xyz.iter().map(|p| p[k]).collect();
        super::dop::median(&v)
    };
    let sparse_median = Vec3::new(med(0), med(1), med(2));
    let height_in_model = tilt.row(2).transpose().dot(&(centers[0] - sparse_median));
    ensure!(
        height_in_model.is_finite() && height_in_model > 0.0,
        "the initial camera must lie above the reconstructed points"
    );
    let initial_scale = height / height_in_model;
    let n = centers.len();
    let m = n.min(10);
    let mut selected: Vec<usize> = (0..m)
        .map(|i| {
            let v = if m > 1 {
                i as f64 * (n - 1) as f64 / (m - 1) as f64
            } else {
                0.0
            };
            v.round_ties_even() as usize
        })
        .collect();
    selected.dedup();
    let mut views: HashMap<i64, &Image> = HashMap::new();
    for im in model.images.values() {
        views.insert((opt.frame_id)(&im.name)?, im);
    }
    let dense_tree = opt
        .dense
        .filter(|d| !d.is_empty())
        .map(|d| KdTree::new(d.iter().map(|p| [p.x, p.y, p.z]).collect()));

    let mut collect = |scale: f64, rotation: &Mat3, shift: Vec2| -> Result<MapMatches> {
        let mut out = MapMatches::default();
        for &index in &selected {
            let view = views
                .get(&trajectory.frames[index])
                .ok_or_else(|| anyhow!("frame {} has no view", trajectory.frames[index]))?;
            let camera = &model.cameras[&view.camera_id];
            let k = camera.k();
            let kinv = k.try_inverse().unwrap_or_else(Mat3::identity);
            let (center, cam_r) = (centers[index], rotations[index]);
            let obs: Vec<(Vec2, u64)> = view
                .points2d
                .iter()
                .filter_map(|(xy, p)| p.map(|p| (*xy, p)))
                .collect();
            if obs.len() < 30 {
                continue;
            }
            let uv: Vec<Vec2> = obs.iter().map(|(xy, _)| *xy).collect();
            let mut points: Vec<Vec3> = obs.iter().map(|(_, p)| model.points[p].xyz).collect();
            if let (Some(tree), Some(dense)) = (&dense_tree, opt.dense) {
                points = points
                    .iter()
                    .map(|p| dense[tree.nearest(&[p.x, p.y, p.z], f64::INFINITY).unwrap().1])
                    .collect();
            }
            let crop_height = (height * scale / initial_scale
                + scale * rotation.row(2).transpose().dot(&(center - centers[0])))
            .clamp(10f64.max(0.5 * height), 10f64.max(3.0 * height));
            let cxy = scale * rotation.fixed_view::<2, 3>(0, 0) * center + shift;
            let size = (camera.width, camera.height);
            let (ctr, yaw, hw, hh) =
                estimate_crop(&k, &(rotation * cam_r), cxy, crop_height, size, 1.4, 20.0);
            let (crop, a) = dop.crop(ctr, yaw, hw, hh, 640);
            let image = load_rgb(&image_dir.join(&view.name))?;
            let mm = matcher.pair(&image, &crop, 8000)?;
            let tree = KdTree::new(uv.iter().map(|p| [p.x, p.y]).collect());
            for ((u, v), c) in mm.a.iter().zip(&mm.b).zip(&mm.confidence) {
                let Some((_, j)) = tree.nearest(&[u.x, u.y], 4.0) else {
                    continue;
                };
                if *c <= 0.5 {
                    continue;
                }
                let p = points[j];
                let xy = Vec2::new(
                    a[0][0] * v.x + a[0][1] * v.y + a[0][2],
                    a[1][0] * v.x + a[1][1] * v.y + a[1][2],
                );
                if (scale * rotation.fixed_view::<2, 3>(0, 0) * p + shift - xy).norm() >= 100.0 {
                    continue;
                }
                let b = cam_r * (kinv * Vec3::new(uv[j].x, uv[j].y, 1.0));
                out.points.push(p);
                out.xy.push(xy);
                out.centers.push(center);
                out.bearings.push(b.normalize());
            }
        }
        ensure!(
            out.points.len() >= 30,
            "fewer than 30 image-to-map point correspondences"
        );
        Ok(out)
    };

    let robust_fit = |m: &MapMatches, threshold: f64| -> Result<(Fit, Vec<bool>)> {
        let (fit, inliers) = if opt.fixed_tilt {
            ransac_fixed_tilt(&m.points, &m.xy, threshold, &tilt)
        } else {
            fit_dop(&m.points, &m.xy, threshold, &tilt)
        };
        match fit {
            Some(f) if count(&inliers) >= 30 => Ok((f, inliers)),
            _ => Err(anyhow!(
                "fewer than 30 image-to-map inliers at {threshold} m"
            )),
        }
    };

    if let Some((s, r, t)) = opt.guide {
        return Ok((None, collect(s, &r, t)?));
    }
    let first = collect(
        initial_scale,
        &tilt,
        origin - initial_scale * tilt.fixed_view::<2, 3>(0, 0) * centers[0],
    )?;
    let (fit, _) = robust_fit(&first, 5.0)?;
    let second = collect(fit.0, &fit.1, fit.2).unwrap_or(first);
    let (fit, inliers) = robust_fit(&second, 1.5)?;
    Ok((Some(fit), MapMatches { inliers, ..second }))
}
