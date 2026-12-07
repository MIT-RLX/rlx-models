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

//! Orthographic-perspective geometry and single-frame orthophoto pose solvers
//! (port of OrthoSLAM `ortho.cpp`, BSD-3-Clause, OrthoSLAM contributors).
//!
//! Pose `(R, C)`: `R` camera-to-world, `C` the camera centre,
//! `x ~ K R^T (P - C)`. An orthophoto point `(X, Y)` is a vertical line; the
//! ortho-epipolar constraint measures only the azimuth of each ray, so `C_z`
//! does not enter it.

use nalgebra::{DMatrix, DVector, SVector};
use rand::Rng;
use rand::rngs::StdRng;

use crate::lie::{Mat3, SO3, Vec2, Vec3};
use crate::lsq::{Loss, LsqOptions, least_squares};

/// Pixel and depth of a world point.
pub fn project_point(k: &Mat3, r: &Mat3, c: &Vec3, p: &Vec3) -> (Vec2, f64) {
    let pc = r.transpose() * (p - c);
    let uv = k * pc;
    (Vec2::new(uv.x / uv.z, uv.y / uv.z), pc.z)
}

/// World direction of the ray through pixel `x` (not normalized).
pub fn ray_world(kinv: &Mat3, r: &Mat3, x: &Vec2) -> Vec3 {
    r * (kinv * Vec3::new(x.x, x.y, 1.0))
}

pub fn ortho_f(k: &Mat3, r: &Mat3, c: &Vec3) -> Mat3 {
    let m = Mat3::new(0.0, -1.0, c.y, 1.0, 0.0, -c.x, 0.0, 0.0, 0.0);
    k.try_inverse().unwrap_or_else(Mat3::identity).transpose() * r.transpose() * m
}

/// Signed pixel distance of `x` to its epipolar line `F (X, Y, 1)`.
pub fn epi_residual(f: &Mat3, x: &Vec2, xy: &Vec2) -> f64 {
    let l = f * Vec3::new(xy.x, xy.y, 1.0);
    (x.x * l.x + x.y * l.y + l.z) / (l.x * l.x + l.y * l.y).sqrt()
}

/// Height relative to the camera (`Z - C_z`) of the point of the vertical
/// line `XY` closest to the ray of `x`, and the horizontal miss distance.
pub fn triangulate_height(kinv: &Mat3, r: &Mat3, c: &Vec3, x: &Vec2, xy: &Vec2) -> (f64, f64) {
    let d = ray_world(kinv, r, x);
    let g = xy - c.xy();
    let dh = d.xy();
    let t = g.dot(&dh) / dh.norm_squared();
    let miss = (dh.x * g.y - dh.y * g.x).abs() / dh.norm();
    (t * d.z, miss)
}

#[derive(Debug, Clone)]
pub struct OrthoPose {
    pub r: Mat3,
    pub cxy: Vec2,
    pub inliers: Vec<bool>,
}

impl OrthoPose {
    pub fn num_inliers(&self) -> usize {
        self.inliers.iter().filter(|b| **b).count()
    }
}

pub fn select<T: Copy>(v: &[T], mask: &[bool]) -> Vec<T> {
    v.iter()
        .zip(mask)
        .filter(|(_, m)| **m)
        .map(|(p, _)| *p)
        .collect()
}

fn sample_distinct(n: usize, k: usize, rng: &mut StdRng) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..n).collect();
    for i in 0..k {
        let j = rng.gen_range(i..n);
        idx.swap(i, j);
    }
    idx.truncate(k);
    idx
}

fn left_rotate(r0: &Mat3, w: &Vec3) -> Mat3 {
    SO3::exp(w).matrix() * r0
}

/// `|epipolar residual| < thr`, optionally with horizontal cheirality.
fn ortho_inliers(
    k: &Mat3,
    r: &Mat3,
    cxy: &Vec2,
    x: &[Vec2],
    xy: &[Vec2],
    thr: f64,
    cheirality: bool,
) -> Vec<bool> {
    let f = ortho_f(k, r, &Vec3::new(cxy.x, cxy.y, 0.0));
    let kinv = k.try_inverse().unwrap_or_else(Mat3::identity);
    x.iter()
        .zip(xy)
        .map(|(xi, xyi)| {
            let mut ok = epi_residual(&f, xi, xyi).abs() < thr;
            if ok && cheirality {
                let d = ray_world(&kinv, r, xi);
                ok = d.xy().dot(&(xyi - cxy)) > 0.0;
            }
            ok
        })
        .collect()
}

/// Right null vector of `a` (the singular vector of the smallest singular
/// value; rows are zero-padded so the SVD is full) and the singular values.
fn null_vector(a: &DMatrix<f64>) -> (DVector<f64>, DVector<f64>) {
    let cols = a.ncols();
    let a = if a.nrows() < cols {
        let mut p = DMatrix::<f64>::zeros(cols, cols);
        p.view_mut((0, 0), (a.nrows(), cols)).copy_from(a);
        p
    } else {
        a.clone()
    };
    let svd = a.svd(false, true);
    let vt = svd.v_t.expect("svd v_t");
    (vt.row(cols - 1).transpose(), svd.singular_values)
}

/// 8-point DLT for the ortho-epipolar matrix, projected onto the 5-DoF manifold.
pub fn linear_ortho_f(k: &Mat3, x: &[Vec2], xy: &[Vec2]) -> Option<(Mat3, Vec2)> {
    let n = x.len();
    let kinv = k.try_inverse()?;
    let mu = xy.iter().fold(Vec2::zeros(), |a, p| a + p) / n as f64;
    let mean_dist = xy.iter().map(|p| (p - mu).norm()).sum::<f64>() / n as f64;
    if mean_dist.partial_cmp(&1e-12) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    let s = 2f64.sqrt() / mean_dist;
    let t = Mat3::new(s, 0.0, -s * mu.x, 0.0, s, -s * mu.y, 0.0, 0.0, 1.0);
    let mut a = DMatrix::<f64>::zeros(n, 9);
    let mut m = Vec::with_capacity(n);
    for i in 0..n {
        let mi = kinv * Vec3::new(x[i].x, x[i].y, 1.0);
        let p = t * Vec3::new(xy[i].x, xy[i].y, 1.0);
        for r in 0..3 {
            for c in 0..3 {
                a[(i, 3 * r + c)] = mi[r] * p[c];
            }
        }
        m.push(mi);
    }
    let (v, _) = null_vector(&a);
    let fn_ = Mat3::new(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]);
    let fh = fn_ * t;
    let svd_f = fh.svd(false, true);
    let nul: Vec3 = svd_f.v_t?.row(2).transpose();
    if nul.z.abs() < 1e-15 {
        return None;
    }
    let cxy = Vec2::new(nul.x / nul.z, nul.y / nul.z);
    // B = [[0,-1],[1,0],[0,0]]; Fh.leftCols<2>() * B^T.
    let left = fh.fixed_view::<3, 2>(0, 0).into_owned();
    let bt = nalgebra::Matrix2x3::new(0.0, 1.0, 0.0, -1.0, 0.0, 0.0);
    let mut best_score = -1.0;
    let mut best_r = None;
    for sgn in [1.0, -1.0] {
        let mm: Mat3 = (left * bt) * sgn;
        let svd = mm.svd(true, true);
        let (u, vt) = (svd.u?, svd.v_t?);
        let det = (u * vt).determinant();
        let rt = u * Mat3::from_diagonal(&Vec3::new(1.0, 1.0, det)) * vt;
        let r = rt.transpose();
        let front = (0..n)
            .filter(|&i| (r * m[i]).xy().dot(&(xy[i] - cxy)) > 0.0)
            .count();
        let score = front as f64 / n as f64;
        if score > best_score {
            best_score = score;
            best_r = Some(r);
        }
    }
    let r = best_r?;
    if !r.iter().all(|v| v.is_finite()) || !cxy.iter().all(|v| v.is_finite()) {
        return None;
    }
    Some((r, cxy))
}

/// Known-vertical 3-point solver (Larsson et al. ICCV 2021, supplement Sec. 7).
pub fn linear_ortho_gravity(
    k: &Mat3,
    x: &[Vec2],
    xy: &[Vec2],
    r_tilt: &Mat3,
) -> Option<(Mat3, Vec2)> {
    let n = x.len();
    if n < 3 {
        return None;
    }
    let center = xy.iter().fold(Vec2::zeros(), |a, p| a + p) / n as f64;
    let ss: f64 = xy.iter().map(|p| (p - center).norm_squared()).sum();
    let scale = (ss / n as f64).sqrt();
    if !scale.is_finite() || scale < 1e-9 {
        return None;
    }
    let kinv = k.try_inverse()?;
    let mut a = DMatrix::<f64>::zeros(n, 4);
    let mut bearings = Vec::with_capacity(n);
    for i in 0..n {
        let b = r_tilt * (kinv * Vec3::new(x[i].x, x[i].y, 1.0));
        let norm = b.xy().norm();
        if norm < 1e-10 {
            return None;
        }
        let (aa, bb) = (b.x / norm, b.y / norm);
        let q = (xy[i] - center) / scale;
        a[(i, 0)] = aa * q.y - bb * q.x;
        a[(i, 1)] = -aa * q.x - bb * q.y;
        a[(i, 2)] = bb;
        a[(i, 3)] = -aa;
        bearings.push(b);
    }
    let (mut v, sing) = null_vector(&a);
    if sing[2] < 1e-10 * sing[0] {
        return None;
    }
    let norm = (v[0] * v[0] + v[1] * v[1]).sqrt();
    if norm < 1e-10 {
        return None;
    }
    v /= norm;
    let mut best_front = -1.0;
    let mut best = None;
    for sign in [1.0, -1.0] {
        let (c, s, tx, ty) = (sign * v[0], sign * v[1], sign * v[2], sign * v[3]);
        let rz2 = nalgebra::Matrix2::new(c, -s, s, c);
        let cxy = center + scale * (rz2 * Vec2::new(tx, ty));
        let front = (0..n)
            .filter(|&i| (rz2 * bearings[i].xy()).dot(&(xy[i] - cxy)) > 0.0)
            .count();
        let f = front as f64 / n as f64;
        if f > best_front {
            best_front = f;
            let rz = Mat3::new(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0);
            best = Some((rz * r_tilt, cxy));
        }
    }
    if best_front < 0.9 {
        return None;
    }
    best
}

fn epi_residuals(k: &Mat3, r: &Mat3, cxy: &Vec2, x: &[Vec2], xy: &[Vec2]) -> DVector<f64> {
    let f = ortho_f(k, r, &Vec3::new(cxy.x, cxy.y, 0.0));
    DVector::from_iterator(
        x.len(),
        x.iter().zip(xy).map(|(a, b)| epi_residual(&f, a, b)),
    )
}

/// ML refinement of the epipolar distances (soft-L1); yaw only if `fix_tilt`.
pub fn refine_ortho(
    k: &Mat3,
    x: &[Vec2],
    xy: &[Vec2],
    r: &mut Mat3,
    cxy: &mut Vec2,
    fix_tilt: bool,
) {
    let r0 = *r;
    let opt = LsqOptions {
        loss: Loss::SoftL1,
        ..Default::default()
    };
    if fix_tilt {
        let sol = least_squares::<3>(
            |th| {
                epi_residuals(
                    k,
                    &left_rotate(&r0, &Vec3::new(0.0, 0.0, th[0])),
                    &Vec2::new(th[1], th[2]),
                    x,
                    xy,
                )
            },
            SVector::<f64, 3>::new(0.0, cxy.x, cxy.y),
            &opt,
        );
        *r = left_rotate(&r0, &Vec3::new(0.0, 0.0, sol[0]));
        *cxy = Vec2::new(sol[1], sol[2]);
    } else {
        let sol = least_squares::<5>(
            |th| {
                epi_residuals(
                    k,
                    &left_rotate(&r0, &Vec3::new(th[0], th[1], th[2])),
                    &Vec2::new(th[3], th[4]),
                    x,
                    xy,
                )
            },
            SVector::<f64, 5>::from([0.0, 0.0, 0.0, cxy.x, cxy.y]),
            &opt,
        );
        *r = left_rotate(&r0, &Vec3::new(sol[0], sol[1], sol[2]));
        *cxy = Vec2::new(sol[3], sol[4]);
    }
}

/// Epipolar distances (sigma `sig_px`) plus a tilt prior on the gravity direction.
#[allow(clippy::too_many_arguments)]
pub fn refine_ortho_prior(
    k: &Mat3,
    x: &[Vec2],
    xy: &[Vec2],
    r: &mut Mat3,
    cxy: &mut Vec2,
    r_prior: &Mat3,
    sig_prior_deg: f64,
    sig_px: f64,
) {
    let r0 = *r;
    let s_pr = sig_prior_deg.to_radians();
    let g_pr = r_prior.transpose() * Vec3::z();
    let n = x.len();
    let sol = least_squares::<5>(
        |th| {
            let ri = left_rotate(&r0, &Vec3::new(th[0], th[1], th[2]));
            let f = ortho_f(k, &ri, &Vec3::new(th[3], th[4], 0.0));
            let mut res = DVector::<f64>::zeros(n + 2);
            for i in 0..n {
                res[i] = epi_residual(&f, &x[i], &xy[i]) / sig_px;
            }
            let d = ri * g_pr.cross(&(ri.transpose() * Vec3::z()));
            res[n] = d.x / s_pr;
            res[n + 1] = d.y / s_pr;
            res
        },
        SVector::<f64, 5>::from([0.0, 0.0, 0.0, cxy.x, cxy.y]),
        &LsqOptions::default(),
    );
    *r = left_rotate(&r0, &Vec3::new(sol[0], sol[1], sol[2]));
    *cxy = Vec2::new(sol[3], sol[4]);
}

/// Weighted re-selection refinement (first pose, optional): `rounds` x
/// (inliers among all matches at `thr_px`, then least squares of the epipolar
/// distances scaled by sqrt(w_i / mean w over the inliers); linear loss, no
/// tilt prior), starting from `r`, `cxy`. Returns the inlier mask at the final
/// pose, or `None` (pose left at the last good round) when a round has fewer
/// than 5 inliers.
#[allow(clippy::too_many_arguments)]
pub fn refine_ortho_weighted(
    k: &Mat3,
    x: &[Vec2],
    xy: &[Vec2],
    w: &[f64],
    r: &mut Mat3,
    cxy: &mut Vec2,
    thr_px: f64,
    rounds: usize,
) -> Option<Vec<bool>> {
    assert!(
        w.len() == x.len() && xy.len() == x.len(),
        "refine_ortho_weighted: x, XY and w need one row per match"
    );
    assert!(
        w.iter().all(|v| v.is_finite() && *v > 0.0),
        "refine_ortho_weighted: weights must be positive and finite"
    );
    for _ in 0..rounds {
        let inl = ortho_inliers(k, r, cxy, x, xy, thr_px, false);
        let idx: Vec<usize> = (0..x.len()).filter(|&i| inl[i]).collect();
        if idx.len() < 5 {
            return None;
        }
        let mean = idx.iter().map(|&i| w[i]).sum::<f64>() / idx.len() as f64;
        let sw: Vec<f64> = idx.iter().map(|&i| (w[i] / mean).sqrt()).collect();
        let r0 = *r;
        let sol = least_squares::<5>(
            |th| {
                let f = ortho_f(
                    k,
                    &left_rotate(&r0, &Vec3::new(th[0], th[1], th[2])),
                    &Vec3::new(th[3], th[4], 0.0),
                );
                DVector::from_iterator(
                    idx.len(),
                    idx.iter()
                        .zip(&sw)
                        .map(|(&i, s)| epi_residual(&f, &x[i], &xy[i]) * s),
                )
            },
            SVector::<f64, 5>::from([0.0, 0.0, 0.0, cxy.x, cxy.y]),
            &LsqOptions::default(),
        );
        *r = left_rotate(&r0, &Vec3::new(sol[0], sol[1], sol[2]));
        *cxy = Vec2::new(sol[3], sol[4]);
    }
    Some(ortho_inliers(k, r, cxy, x, xy, thr_px, false))
}

/// `|ortho-epipolar residual| < thr` at (`r`, `cxy`): the inlier rule of
/// [`ransac_ortho`] without the cheirality test.
pub fn epi_inliers(k: &Mat3, r: &Mat3, cxy: &Vec2, x: &[Vec2], xy: &[Vec2], thr: f64) -> Vec<bool> {
    ortho_inliers(k, r, cxy, x, xy, thr, false)
}

pub fn ransac_ortho(
    k: &Mat3,
    x: &[Vec2],
    xy: &[Vec2],
    thr_px: f64,
    iters: usize,
    rng: &mut StdRng,
) -> Option<OrthoPose> {
    let n = x.len();
    if n < 8 {
        return None;
    }
    let mut best = 0;
    let mut out: Option<OrthoPose> = None;
    for _ in 0..iters {
        let idx = sample_distinct(n, 8, rng);
        let xs: Vec<Vec2> = idx.iter().map(|&i| x[i]).collect();
        let xys: Vec<Vec2> = idx.iter().map(|&i| xy[i]).collect();
        let Some((r, cxy)) = linear_ortho_f(k, &xs, &xys) else {
            continue;
        };
        let inl = ortho_inliers(k, &r, &cxy, x, xy, thr_px, false);
        let cnt = inl.iter().filter(|b| **b).count();
        if cnt > best {
            best = cnt;
            out = Some(OrthoPose {
                r,
                cxy,
                inliers: inl,
            });
        }
    }
    let mut out = out?;
    // 3 x (refine, re-select) + final refine
    for round in 0..4 {
        if out.num_inliers() < 5 {
            return None;
        }
        let (xs, xys) = (select(x, &out.inliers), select(xy, &out.inliers));
        refine_ortho(k, &xs, &xys, &mut out.r, &mut out.cxy, false);
        if round < 3 {
            out.inliers = ortho_inliers(k, &out.r, &out.cxy, x, xy, thr_px, false);
        }
    }
    Some(out)
}

pub fn ransac_ortho_gravity(
    k: &Mat3,
    x: &[Vec2],
    xy: &[Vec2],
    r_tilt: &Mat3,
    thr_px: f64,
    iters: usize,
    rng: &mut StdRng,
) -> Option<OrthoPose> {
    let n = x.len();
    if n < 3 {
        return None;
    }
    let mut best = 0;
    let mut out: Option<OrthoPose> = None;
    for _ in 0..iters {
        let idx = sample_distinct(n, 3, rng);
        let xs: Vec<Vec2> = idx.iter().map(|&i| x[i]).collect();
        let xys: Vec<Vec2> = idx.iter().map(|&i| xy[i]).collect();
        let Some((r, cxy)) = linear_ortho_gravity(k, &xs, &xys, r_tilt) else {
            continue;
        };
        let inl = ortho_inliers(k, &r, &cxy, x, xy, thr_px, true);
        let cnt = inl.iter().filter(|b| **b).count();
        if cnt >= 3 && cnt > best {
            best = cnt;
            out = Some(OrthoPose {
                r,
                cxy,
                inliers: inl,
            });
        }
    }
    let mut out = out?;
    for _ in 0..3 {
        let (xs, xys) = (select(x, &out.inliers), select(xy, &out.inliers));
        refine_ortho(k, &xs, &xys, &mut out.r, &mut out.cxy, true);
        out.inliers = ortho_inliers(k, &out.r, &out.cxy, x, xy, thr_px, true);
        if out.num_inliers() < 3 {
            return None;
        }
    }
    Some(out)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use rand::SeedableRng;

    pub fn nadir_camera(yaw: f64, tilt: f64) -> Mat3 {
        // Camera looking down: camera z = world -z, then yaw and a small tilt.
        let down = Mat3::new(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0);
        SO3::exp(&Vec3::new(tilt, 0.0, yaw)).matrix() * down
    }

    pub fn synth(
        n: usize,
        r: &Mat3,
        c: &Vec3,
        k: &Mat3,
        rng: &mut StdRng,
    ) -> (Vec<Vec2>, Vec<Vec2>) {
        let mut x = Vec::new();
        let mut xy = Vec::new();
        while x.len() < n {
            let p = Vec3::new(
                c.x + rng.gen_range(-40.0..40.0),
                c.y + rng.gen_range(-30.0..30.0),
                rng.gen_range(-5.0..15.0),
            );
            let (uv, d) = project_point(k, r, c, &p);
            if d > 0.0 && uv.x > 0.0 && uv.y > 0.0 && uv.x < 1280.0 && uv.y < 720.0 {
                x.push(uv);
                xy.push(p.xy());
            }
        }
        (x, xy)
    }

    pub fn intrinsics() -> Mat3 {
        Mat3::new(900.0, 0.0, 640.0, 0.0, 900.0, 360.0, 0.0, 0.0, 1.0)
    }

    #[test]
    fn ransac_recovers_pose_with_outliers() {
        let mut rng = StdRng::seed_from_u64(1);
        let k = intrinsics();
        let r = nadir_camera(0.7, 0.05);
        let c = Vec3::new(500.0, 300.0, 80.0);
        let (x, mut xy) = synth(300, &r, &c, &k, &mut rng);
        for p in xy.iter_mut().take(60) {
            *p += Vec2::new(rng.gen_range(-30.0..30.0), rng.gen_range(-30.0..30.0));
        }
        let pose = ransac_ortho(&k, &x, &xy, 4.0, 500, &mut rng).expect("pose");
        assert!((pose.cxy - c.xy()).norm() < 0.05, "{:?}", pose.cxy);
        assert!((pose.r - r).norm() < 1e-3);
        assert!(pose.num_inliers() >= 230);
    }

    #[test]
    fn gravity_solver_recovers_yaw() {
        let mut rng = StdRng::seed_from_u64(2);
        let k = intrinsics();
        let r = nadir_camera(-1.2, 0.08);
        let c = Vec3::new(-20.0, 40.0, 60.0);
        let (x, xy) = synth(100, &r, &c, &k, &mut rng);
        // Tilt only: remove the yaw from the true rotation.
        let yaw = SO3::exp(&Vec3::new(0.0, 0.0, 0.4)).matrix();
        let r_tilt = yaw * r;
        let pose = ransac_ortho_gravity(&k, &x, &xy, &r_tilt, 4.0, 200, &mut rng).expect("pose");
        assert!((pose.cxy - c.xy()).norm() < 1e-3);
        assert!((pose.r - r).norm() < 1e-6);
    }

    #[test]
    fn height_triangulation() {
        let k = intrinsics();
        let r = nadir_camera(0.3, 0.1);
        let c = Vec3::new(10.0, 20.0, 50.0);
        let p = Vec3::new(18.0, 13.0, 4.0);
        let (uv, _) = project_point(&k, &r, &c, &p);
        let (dz, miss) = triangulate_height(&k.try_inverse().unwrap(), &r, &c, &uv, &p.xy());
        assert!((dz - (p.z - c.z)).abs() < 1e-9 && miss < 1e-9);
    }
}
