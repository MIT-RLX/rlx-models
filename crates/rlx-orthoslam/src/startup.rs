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

//! First camera pose without a prior (`retrieval/startup.py`,
//! `retrieval/pose.py`): the map region found by retrieval is refined with a
//! two-pass RoMa v2 crop, matched at the `fast` setting, and the pose is
//! fitted by RANSAC on the most precise matches plus a precision-weighted
//! refinement over all of them.

use anyhow::{Result, anyhow, bail};
use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::flexglue::Rgb;
use crate::lie::{Mat3, Vec2};
use crate::ortho::{ransac_ortho, refine_ortho_weighted};
use crate::retrieval::{DopLocalizer, roma_matches};
use crate::romav2::{RomaV2, Setting};
use crate::scene::Orthophoto;

/// A crop of the orthophoto: crop pixel `(u, v)` -> world `XY = A (u, v, 1)`.
pub type Crop = (Rgb, [[f64; 3]; 2]);

/// Map matches and the single-frame pose of the first frame (the `cache`
/// `run` initializes from).
#[derive(Debug, Clone)]
pub struct FirstPose {
    /// Camera-grid pixels and map `XY` of the kept matches.
    pub x: Vec<Vec2>,
    pub xy: Vec<Vec2>,
    /// Optional DSM heights of `xy` (filled by the caller).
    pub z: Vec<f64>,
    pub r: Mat3,
    pub cxy: Vec2,
}

fn apply_a(a: &[[f64; 3]; 2], u: f64, v: f64) -> Vec2 {
    Vec2::new(
        a[0][0] * u + a[0][1] * v + a[0][2],
        a[1][0] * u + a[1][1] * v + a[1][2],
    )
}

/// Linear-interpolation quantile of sorted values (`numpy.quantile`).
fn quantile(sorted: &[f64], q: f64) -> f64 {
    let pos = q * (sorted.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

/// The part of a map crop the confident turbo matches land in (2-98 %
/// quantiles, 15 % margin per side, not finer than the map), or the crop
/// itself when the confident share is below `min_share` (`two_pass_crop`).
pub fn two_pass_crop(
    roma: &mut RomaV2,
    ortho: &Orthophoto,
    im: &Rgb,
    crop: Crop,
    min_share: f64,
) -> Result<Crop> {
    let (first_conf, margin) = (0.5f32, 0.15);
    let prev = roma.use_setting(Setting::Turbo);
    let preds = roma.match_pair(im, &crop.0);
    roma.use_setting(prev);
    let preds = preds?;
    let size = [crop.0.w as f64, crop.0.h as f64];
    let mut us: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
    for (w, o) in preds.warp.iter().zip(&preds.overlap) {
        if *o >= first_conf && w[0].abs().max(w[1].abs()) < 1.0 {
            for d in 0..2 {
                us[d].push((w[d] as f64 + 1.0) / 2.0 * size[d]);
            }
        }
    }
    let n = us[0].len();
    if n < 100 || (n as f64) < min_share * preds.warp.len() as f64 {
        return Ok(crop);
    }
    let a = crop.1;
    let mut half = [0.0; 2];
    let mut mid = [0.0; 2];
    for d in 0..2 {
        us[d].sort_by(|x, y| x.total_cmp(y));
        let (lo, hi) = (quantile(&us[d], 0.02), quantile(&us[d], 0.98));
        half[d] = ((0.5 + margin) * (hi - lo)).min(size[d] / 2.0);
        mid[d] = ((lo + hi) / 2.0).clamp(half[d], size[d] - half[d]);
    }
    let scale = a[0][0].hypot(a[1][0]);
    let (mut hw, mut hh) = (half[0] * scale, half[1] * scale);
    let limit = 320.0 * ortho.gsd;
    if hw.max(hh) < limit {
        let f = limit / hw.max(hh);
        hw *= f;
        hh *= f;
    }
    let out_w = if hw >= hh {
        640
    } else {
        (640.0 * hw / hh).round() as usize
    };
    let center = apply_a(&a, mid[0], mid[1]);
    Ok(ortho.crop(center, a[1][0].atan2(a[0][0]), hw, hh, out_w))
}

/// First-frame matches and pose from the image and a map crop alone
/// (`DopMatcher.first_pose` with OrthoSLAM's startup settings: `fast`,
/// 2000 samples, the most precise quarter for RANSAC, two-pass crop at 5 %,
/// weighted refinement). `wh` is the camera grid the pixels are expressed on.
#[allow(clippy::too_many_arguments)]
pub fn first_pose(
    roma: &mut RomaV2,
    ortho: &Orthophoto,
    k: &Mat3,
    wh: (usize, usize),
    im: &Rgb,
    crop: Crop,
    n: usize,
    keep: f64,
    min_share: f64,
    seed: u64,
) -> Result<Option<FirstPose>> {
    let (crop_img, a) = two_pass_crop(roma, ortho, im, crop, min_share)?;
    let prev = roma.use_setting(Setting::Fast);
    let mut rng = StdRng::seed_from_u64(seed);
    let m = roma_matches(roma, im, &crop_img, n, &mut rng);
    roma.use_setting(prev);
    let m = m?;
    let (sx, sy) = (wh.0 as f64 / im.w as f64, wh.1 as f64 / im.h as f64);
    let x_all: Vec<Vec2> =
        m.a.iter()
            .map(|p| Vec2::new((p[0] + 0.5) * sx - 0.5, (p[1] + 0.5) * sy - 0.5))
            .collect();
    let xy_all: Vec<Vec2> = m.b.iter().map(|p| apply_a(&a, p[0], p[1])).collect();
    let trace = &m.trace;
    let (x, xy) = if keep < 1.0 {
        let mut order: Vec<usize> = (0..x_all.len()).collect();
        order.sort_by(|&i, &j| trace[j].total_cmp(&trace[i]));
        let n_keep = ((keep * x_all.len() as f64).round() as usize)
            .max(8)
            .min(x_all.len());
        let mut pick = order[..n_keep].to_vec();
        pick.sort();
        (
            pick.iter().map(|&i| x_all[i]).collect::<Vec<_>>(),
            pick.iter().map(|&i| xy_all[i]).collect::<Vec<_>>(),
        )
    } else {
        (x_all.clone(), xy_all.clone())
    };
    let mut prng = StdRng::seed_from_u64(seed);
    let Some(pose) = ransac_ortho(k, &x, &xy, 4.0, 1000, &mut prng) else {
        return Ok(None);
    };
    if pose.num_inliers() < 5 {
        return Ok(None);
    }
    let mean = trace.iter().sum::<f64>() / trace.len() as f64;
    let positive = |v: f64| v.is_finite() && v > 0.0;
    if !positive(mean) || !trace.iter().all(|t| positive(*t)) {
        return Ok(None);
    }
    let w: Vec<f64> = trace.iter().map(|t| (t / mean).powi(2)).collect();
    let (mut r, mut cxy) = (pose.r, pose.cxy);
    if refine_ortho_weighted(k, &x_all, &xy_all, &w, &mut r, &mut cxy, 4.0, 3).is_none() {
        return Ok(None);
    }
    Ok(Some(FirstPose {
        x,
        xy,
        z: Vec::new(),
        r,
        cxy,
    }))
}

/// Retrieval, verification and the first pose of `frame`
/// (`estimate_first_pose`).
pub fn estimate_first_pose(
    localizer: &mut DopLocalizer,
    roma: &mut RomaV2,
    frame: &Rgb,
    log: &mut dyn FnMut(&str),
) -> Result<FirstPose> {
    let found = localizer.localize(frame, roma)?;
    for v in &localizer.last {
        log(&format!(
            "  candidate tile {:?} rotation {:.0} deg: {} inliers of {} matches, certainty {:.2}",
            v.candidate.tile, v.rotation_deg, v.inliers, v.n_matches, v.mean_certainty
        ));
    }
    if !found.success {
        bail!("no orthophoto retrieval candidate passed geometric verification");
    }
    let (center, yaw, hw, hh) = found
        .oriented_crop(&localizer.dop, localizer.wh)
        .ok_or_else(|| anyhow!("verified candidate without a homography"))?;
    let crop = localizer.dop.crop(center, yaw, hw, hh, 640);
    let ortho = localizer.dop.clone();
    first_pose(
        roma,
        &ortho,
        &localizer.k,
        localizer.wh,
        frame,
        crop,
        2000,
        0.25,
        0.05,
        0,
    )?
    .ok_or_else(|| anyhow!("the retrieved map crop did not yield a first camera pose"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantile_interpolates_like_numpy() {
        let v = [1.0, 2.0, 4.0, 8.0];
        assert_eq!(quantile(&v, 0.0), 1.0);
        assert_eq!(quantile(&v, 1.0), 8.0);
        assert!((quantile(&v, 0.5) - 3.0).abs() < 1e-12);
        assert!((quantile(&v, 0.02) - 1.06).abs() < 1e-12);
    }
}
