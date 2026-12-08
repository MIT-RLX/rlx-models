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

//! The Mao et al. adaptation (`baselines/mao/`): VINS-Mono keyframes
//! matched to the orthophoto with SIFT give map positions (`geopose`), fused
//! with the relative VIO motion in a pose graph (Eqs. 13-14, `fuse`).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result, anyhow, ensure};
use nalgebra::{DVector, Matrix6, SVector, UnitQuaternion, Vector6};
use serde_json::{Value, json};

use super::rng::NpRng;
use super::sift::{Descriptor, KeyPoint, Sift};
use crate::evaluation::Trajectory;
use crate::image::Gray;
use crate::lie::{Mat3, SO3, Vec2, Vec3};
use crate::lsq::{LsqOptions, least_squares};
use crate::scene::Orthophoto;

// --------------------------------------------------------------- pose graph

/// Information scales of the graph (`GraphNoise`).
#[derive(Debug, Clone, Copy)]
pub struct GraphNoise {
    pub relative_position_m: f64,
    pub relative_rotation_deg: f64,
    pub absolute_position_m: f64,
    pub absolute_huber_norm: f64,
}

impl Default for GraphNoise {
    fn default() -> Self {
        Self {
            relative_position_m: 0.5,
            relative_rotation_deg: 1.0,
            absolute_position_m: 1.0,
            absolute_huber_norm: 2.0,
        }
    }
}

/// The map shift supported by most points within `threshold_m`
/// (`translation_consensus`).
pub fn translation_consensus(
    points: &[Vec3],
    xy: &[Vec2],
    threshold_m: f64,
    minimum: usize,
) -> Result<(Vec3, Vec<bool>)> {
    let shifts: Vec<Vec2> = xy.iter().zip(points).map(|(q, p)| q - p.xy()).collect();
    ensure!(
        shifts.len() >= minimum && shifts.iter().all(|s| s.iter().all(|v| v.is_finite())),
        "insufficient finite translation correspondences"
    );
    let counts: Vec<usize> = shifts
        .iter()
        .map(|a| {
            shifts
                .iter()
                .filter(|b| (a - *b).norm() <= threshold_m)
                .count()
        })
        .collect();
    let best = counts
        .iter()
        .enumerate()
        .fold(0, |b, (i, c)| if *c > counts[b] { i } else { b });
    let mask: Vec<bool> = shifts
        .iter()
        .map(|s| (s - shifts[best]).norm() <= threshold_m)
        .collect();
    let n = mask.iter().filter(|m| **m).count();
    ensure!(n >= minimum, "insufficient translation consensus");
    let mean = shifts
        .iter()
        .zip(&mask)
        .filter(|(_, m)| **m)
        .map(|(s, _)| *s)
        .sum::<Vec2>()
        / n as f64;
    Ok((Vec3::new(mean.x, mean.y, 0.0), mask))
}

/// Pixel projection and depth of points in a camera `(R, C)` (camera-to-world).
pub fn project(k: &Mat3, r: &Mat3, c: &Vec3, p: &Vec3) -> (Vec2, f64) {
    let q = k * (r.transpose() * (p - c));
    (q.xy() / q.z, q.z)
}

fn reprojection(k: &Mat3, x: &SVector<f64, 6>, obj: &[Vec3], img: &[Vec2]) -> DVector<f64> {
    let w = SO3::exp(&Vec3::new(x[0], x[1], x[2])).matrix();
    let t = Vec3::new(x[3], x[4], x[5]);
    DVector::from_iterator(
        2 * obj.len(),
        obj.iter().zip(img).flat_map(|(p, u)| {
            let q = k * (w * p + t);
            let e = q.xy() / q.z - u;
            [e.x, e.y]
        }),
    )
}

/// Iterative PnP from a guess (`solvePnP`, `SOLVEPNP_ITERATIVE`); the pose is
/// `(rvec, tvec)` of world-to-camera.
pub fn solve_pnp(k: &Mat3, obj: &[Vec3], img: &[Vec2], guess: SVector<f64, 6>) -> SVector<f64, 6> {
    least_squares(
        |x| reprojection(k, x, obj, img),
        guess,
        &LsqOptions {
            max_iterations: 20,
            ftol: 1e-10,
            xtol: 1e-10,
            ..Default::default()
        },
    )
}

/// `solvePnPRansac` with an extrinsic guess: five-point samples refined from
/// the guess, the consensus within `threshold` pixels and a final iterative
/// refinement on it. OpenCV's EPnP kernel is replaced by guess-started
/// refinement; samples come from the seeded numpy generator.
pub fn solve_pnp_ransac(
    k: &Mat3,
    obj: &[Vec3],
    img: &[Vec2],
    guess: SVector<f64, 6>,
    iterations: usize,
    threshold: f64,
    confidence: f64,
    seed: u64,
) -> Option<(SVector<f64, 6>, Vec<usize>)> {
    const MODEL: usize = 5;
    if obj.len() < MODEL {
        return None;
    }
    let mut rng = NpRng::new(seed);
    let mut best: Option<(SVector<f64, 6>, Vec<usize>)> = None;
    let mut budget = iterations;
    let mut it = 0;
    while it < budget {
        it += 1;
        let ids = rng.choice(obj.len(), MODEL);
        let o: Vec<Vec3> = ids.iter().map(|i| obj[*i]).collect();
        let u: Vec<Vec2> = ids.iter().map(|i| img[*i]).collect();
        let x = solve_pnp(k, &o, &u, guess);
        let r = reprojection(k, &x, obj, img);
        let inl: Vec<usize> = (0..obj.len())
            .filter(|i| {
                let (ex, ey) = (r[2 * i], r[2 * i + 1]);
                (ex * ex + ey * ey).is_finite() && ex * ex + ey * ey <= threshold * threshold
            })
            .collect();
        if best.as_ref().is_none_or(|(_, b)| inl.len() > b.len()) {
            let ratio = 1.0 - inl.len() as f64 / obj.len() as f64;
            let num = (1.0 - confidence).max(f64::MIN_POSITIVE).ln();
            let denom = (1.0 - (1.0 - ratio).powi(MODEL as i32)).ln();
            if denom < 0.0 {
                budget = budget.min((num / denom).round().max(0.0) as usize);
            }
            best = Some((x, inl));
        }
    }
    let (x, inl) = best?;
    if inl.len() < MODEL {
        return None;
    }
    let o: Vec<Vec3> = inl.iter().map(|i| obj[*i]).collect();
    let u: Vec<Vec2> = inl.iter().map(|i| img[*i]).collect();
    Some((solve_pnp(k, &o, &u, x), inl))
}

fn world_to_cv(r: &Mat3, c: &Vec3) -> SVector<f64, 6> {
    let w = r.transpose();
    let rv = SO3::from_matrix(&w).log();
    let t = -w * c;
    SVector::<f64, 6>::from_column_slice(&[rv.x, rv.y, rv.z, t.x, t.y, t.z])
}

fn cv_to_world(x: &SVector<f64, 6>) -> (Mat3, Vec3) {
    let r = SO3::exp(&Vec3::new(x[0], x[1], x[2])).matrix().transpose();
    (r, -r * Vec3::new(x[3], x[4], x[5]))
}

/// A map pose of a metric VINS-Mono keyframe from its tracked points and
/// their map matches (`geopose`).
pub fn geopose(
    k: &Mat3,
    r: &Mat3,
    c: &Vec3,
    points: &[Vec3],
    pixels: &[Vec2],
    xy: &[Vec2],
    seed: u64,
) -> Result<(Mat3, Vec3, Value)> {
    let n = points.len();
    ensure!(
        pixels.len() == n && xy.len() == n,
        "inconsistent per-camera match arrays"
    );
    let selected: Vec<bool> = points
        .iter()
        .zip(pixels)
        .map(|(p, u)| {
            let (uv, depth) = project(k, r, c, p);
            depth > 0.0 && p.iter().all(|v| v.is_finite()) && (uv - u).norm() < 8.0
        })
        .collect();
    let n_sel = selected.iter().filter(|s| **s).count();
    ensure!(n_sel > 20, "at most 20 reprojection-selected points");
    let ids: Vec<usize> = (0..n)
        .filter(|i| selected[*i] && xy[*i].iter().all(|v| v.is_finite()))
        .collect();
    let pts: Vec<Vec3> = ids.iter().map(|i| points[*i]).collect();
    let xys: Vec<Vec2> = ids.iter().map(|i| xy[*i]).collect();
    let (shift, consensus) = translation_consensus(&pts, &xys, 9.0, 15)?;
    let ids: Vec<usize> = ids
        .into_iter()
        .zip(&consensus)
        .filter(|(_, c)| **c)
        .map(|(i, _)| i)
        .collect();
    let obj: Vec<Vec3> = ids.iter().map(|i| points[*i] + shift).collect();
    let img: Vec<Vec2> = ids.iter().map(|i| pixels[*i]).collect();
    let guess = world_to_cv(r, &(c + shift));
    let (x, inside) = solve_pnp_ransac(k, &obj, &img, guess, 100, 8.0, 0.99, seed)
        .ok_or_else(|| anyhow!("insufficient PnP consensus"))?;
    ensure!(inside.len() >= 15, "insufficient PnP consensus");
    let o: Vec<Vec3> = inside.iter().map(|i| obj[*i]).collect();
    let u: Vec<Vec2> = inside.iter().map(|i| img[*i]).collect();
    let x = solve_pnp(k, &o, &u, x);
    let (rg, cg) = cv_to_world(&x);
    ensure!(
        cg.iter().all(|v| v.is_finite()) && o.iter().all(|p| (p - cg).dot(&rg.column(2)) > 0.0),
        "invalid PnP solution"
    );
    let info = json!({
        "selected": n_sel,
        "registration_inliers": ids.len(),
        "pnp_inliers": inside.len(),
        "translation": [shift.x, shift.y, shift.z],
        "map_indices": inside.iter().map(|i| ids[*i]).collect::<Vec<_>>(),
    });
    Ok((rg, cg, info))
}

fn relative(r: &[Mat3], c: &[Vec3]) -> (Vec<Mat3>, Vec<Vec3>) {
    (
        r.windows(2).map(|w| w[0].transpose() * w[1]).collect(),
        r.windows(2)
            .zip(c.windows(2))
            .map(|(rw, cw)| rw[0].transpose() * (cw[1] - cw[0]))
            .collect(),
    )
}

/// Relative and absolute residuals of one edge or node, Eqs. (13)-(14).
fn edge_residual(
    r0: &Mat3,
    c0: &Vec3,
    r1: &Mat3,
    c1: &Vec3,
    rel_r: &Mat3,
    rel_t: &Vec3,
    noise: &GraphNoise,
) -> [f64; 6] {
    let pr = r0.transpose() * r1;
    let pt = r0.transpose() * (c1 - c0);
    let mut q = UnitQuaternion::from_matrix(&(pr * rel_r.transpose()));
    if q.w < 0.0 {
        q = UnitQuaternion::new_unchecked(-q.into_inner());
    }
    let sigma = (noise.relative_rotation_deg.to_radians() / 2.0).sin();
    let e = (pt - rel_t) / noise.relative_position_m;
    [e.x, e.y, e.z, q.i / sigma, q.j / sigma, q.k / sigma]
}

fn absolute_residual(c: &Vec3, geo: &Vec3, noise: &GraphNoise) -> Vec3 {
    let a = (c - geo) / noise.absolute_position_m;
    let n = a.norm();
    let h = noise.absolute_huber_norm;
    if n > h {
        a * ((2.0 * h * n - h * h) / (n * n)).sqrt()
    } else {
        a
    }
}

/// `graph_residuals`: all relative edges, then the absolute positions.
pub fn graph_residuals(
    r: &[Mat3],
    c: &[Vec3],
    rel_r: &[Mat3],
    rel_t: &[Vec3],
    geo: &[Option<Vec3>],
    noise: &GraphNoise,
) -> Vec<f64> {
    let mut out = Vec::new();
    for i in 0..r.len() - 1 {
        out.extend(edge_residual(
            &r[i],
            &c[i],
            &r[i + 1],
            &c[i + 1],
            &rel_r[i],
            &rel_t[i],
            noise,
        ));
    }
    for (ci, g) in c.iter().zip(geo) {
        if let Some(g) = g {
            out.extend(absolute_residual(ci, g, noise).iter());
        }
    }
    out
}

/// Keeps the initial orientation along global rotations the map positions
/// leave free (`preserve_unobserved_orientation`).
pub fn preserve_unobserved_orientation(
    r: &[Mat3],
    c: &[Vec3],
    geo: &[Option<Vec3>],
    reference: &Mat3,
) -> (Vec<Mat3>, Vec<Vec3>, Value) {
    let pts: Vec<Vec3> = geo.iter().flatten().copied().collect();
    let origin = pts[0];
    let m = nalgebra::DMatrix::from_fn(pts.len().max(3), 3, |i, j| {
        if i < pts.len() {
            pts[i][j] - origin[j]
        } else {
            0.0
        }
    });
    let svd = m.svd(false, true);
    let mut order: Vec<usize> = (0..3).collect();
    order.sort_by(|a, b| svd.singular_values[*b].total_cmp(&svd.singular_values[*a]));
    let s: Vec<f64> = order.iter().map(|i| svd.singular_values[*i]).collect();
    let vt = svd.v_t.unwrap();
    let tol = 1e-10 * s[0].max(1.0);
    let rank = s.iter().filter(|v| **v > tol).count();
    let desired = reference * r[0].transpose();
    let q = match rank {
        0 => desired,
        1 => {
            let axis = Vec3::new(vt[(order[0], 0)], vt[(order[0], 1)], vt[(order[0], 2)]);
            let uq = UnitQuaternion::from_matrix(&desired);
            let angle = 2.0 * Vec3::new(uq.i, uq.j, uq.k).dot(&axis).atan2(uq.w);
            SO3::exp(&(angle * axis)).matrix()
        }
        _ => Mat3::identity(),
    };
    let info = json!({
        "absolute_position_rank": rank,
        "singular_values_m": s[..pts.len().min(3)],
        "unobserved_rotation_dof": match rank { 0 => 3, 1 => 1, _ => 0 },
        "gauge_rotation_deg": SO3::from_matrix(&q).log().norm().to_degrees(),
    });
    (
        r.iter().map(|x| q * x).collect(),
        c.iter().map(|x| q * (x - origin) + origin).collect(),
        info,
    )
}

/// Levenberg-Marquardt on the block-tridiagonal pose graph.
fn graph_lm(
    r0: &[Mat3],
    c0: &[Vec3],
    rel_r: &[Mat3],
    rel_t: &[Vec3],
    geo: &[Option<Vec3>],
    noise: &GraphNoise,
    max_iter: usize,
) -> (Vec<Vector6<f64>>, usize, bool) {
    let n = r0.len();
    let unpack = |d: &Vector6<f64>, i: usize| {
        (
            SO3::exp(&Vec3::new(d[0], d[1], d[2])).matrix() * r0[i],
            c0[i] + Vec3::new(d[3], d[4], d[5]),
        )
    };
    let cost = |x: &[Vector6<f64>]| -> f64 {
        let (r, c): (Vec<Mat3>, Vec<Vec3>) = (0..n).map(|i| unpack(&x[i], i)).unzip();
        0.5 * graph_residuals(&r, &c, rel_r, rel_t, geo, noise)
            .iter()
            .map(|v| v * v)
            .sum::<f64>()
    };
    let mut x = vec![Vector6::<f64>::zeros(); n];
    let mut current = cost(&x);
    let mut lambda = 1e-3;
    let mut nfev = 1;
    let mut converged = false;
    for _ in 0..max_iter {
        // block-tridiagonal normal equations from numeric block Jacobians
        let mut diag = vec![Matrix6::<f64>::zeros(); n];
        let mut off = vec![Matrix6::<f64>::zeros(); n.saturating_sub(1)];
        let mut g = vec![Vector6::<f64>::zeros(); n];
        for i in 0..n - 1 {
            let f = |a: &Vector6<f64>, b: &Vector6<f64>| {
                let (ra, ca) = unpack(a, i);
                let (rb, cb) = unpack(b, i + 1);
                Vector6::from(edge_residual(
                    &ra, &ca, &rb, &cb, &rel_r[i], &rel_t[i], noise,
                ))
            };
            let e = f(&x[i], &x[i + 1]);
            let mut ja = Matrix6::zeros();
            let mut jb = Matrix6::zeros();
            for k in 0..6 {
                let h = 1e-7;
                let mut p = x[i];
                let mut m = x[i];
                p[k] += h;
                m[k] -= h;
                ja.set_column(k, &((f(&p, &x[i + 1]) - f(&m, &x[i + 1])) / (2.0 * h)));
                let mut p = x[i + 1];
                let mut m = x[i + 1];
                p[k] += h;
                m[k] -= h;
                jb.set_column(k, &((f(&x[i], &p) - f(&x[i], &m)) / (2.0 * h)));
            }
            diag[i] += ja.transpose() * ja;
            diag[i + 1] += jb.transpose() * jb;
            off[i] += ja.transpose() * jb;
            g[i] += ja.transpose() * e;
            g[i + 1] += jb.transpose() * e;
        }
        for i in 0..n {
            if let Some(geo_i) = &geo[i] {
                let f = |a: &Vector6<f64>| absolute_residual(&unpack(a, i).1, geo_i, noise);
                let e = f(&x[i]);
                let mut j = nalgebra::Matrix3x6::zeros();
                for k in 3..6 {
                    let h = 1e-7;
                    let mut p = x[i];
                    let mut m = x[i];
                    p[k] += h;
                    m[k] -= h;
                    j.set_column(k, &((f(&p) - f(&m)) / (2.0 * h)));
                }
                diag[i] += j.transpose() * j;
                g[i] += j.transpose() * e;
            }
        }
        let gmax = g.iter().map(|v| v.amax()).fold(0.0, f64::max);
        if gmax < 1e-7 {
            converged = true;
            break;
        }
        let mut accepted = false;
        for _ in 0..12 {
            // block Thomas algorithm on (H + lambda diag(H)) dx = -g
            let mut dd: Vec<Matrix6<f64>> = diag
                .iter()
                .map(|d| d + Matrix6::from_diagonal(&d.diagonal().map(|v| lambda * v.max(1e-12))))
                .collect();
            let mut rhs: Vec<Vector6<f64>> = g.iter().map(|v| -v).collect();
            let mut ok = true;
            for i in 1..n {
                let Some(inv) = dd[i - 1].try_inverse() else {
                    ok = false;
                    break;
                };
                let l = off[i - 1].transpose() * inv;
                dd[i] -= l * off[i - 1];
                let r = l * rhs[i - 1];
                rhs[i] -= r;
            }
            let mut dx = vec![Vector6::<f64>::zeros(); n];
            if ok {
                for i in (0..n).rev() {
                    let mut r = rhs[i];
                    if i + 1 < n {
                        r -= off[i] * dx[i + 1];
                    }
                    match dd[i].try_inverse() {
                        Some(inv) => dx[i] = inv * r,
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            if !ok || dx.iter().any(|d| !d.iter().all(|v| v.is_finite())) {
                lambda *= 10.0;
                continue;
            }
            let xn: Vec<Vector6<f64>> = x.iter().zip(&dx).map(|(a, b)| a + b).collect();
            let cn = cost(&xn);
            nfev += 1;
            if cn.is_finite() && cn < current {
                let step: f64 = dx.iter().map(|d| d.norm_squared()).sum::<f64>().sqrt();
                let size: f64 = x.iter().map(|d| d.norm_squared()).sum::<f64>().sqrt();
                let small = current - cn < 1e-7 * current || step < 1e-7 * (1e-7 + size);
                x = xn;
                current = cn;
                lambda = (lambda / 10.0).max(1e-12);
                accepted = true;
                converged = small;
                break;
            }
            lambda *= 10.0;
        }
        if !accepted || converged {
            break;
        }
    }
    (x, nfev, converged)
}

/// Map positions fused with the relative VIO motion (`fuse`).
pub fn fuse(
    local_r: &[Mat3],
    local_c: &[Vec3],
    geo: &[Option<Vec3>],
    noise: &GraphNoise,
    max_nfev: usize,
) -> Result<(Vec<Mat3>, Vec<Vec3>, Value)> {
    let n = local_c.len();
    ensure!(
        n >= 2 && local_r.len() == n && geo.len() == n,
        "inconsistent pose graph"
    );
    ensure!(
        local_r.iter().all(|r| r.iter().all(|v| v.is_finite()))
            && local_c.iter().all(|c| c.iter().all(|v| v.is_finite())),
        "nonfinite odometry"
    );
    let first = geo
        .iter()
        .position(Option::is_some)
        .ok_or_else(|| anyhow!("no georegistered node"))?;
    let (rel_r, rel_t) = relative(local_r, local_c);
    let r0 = local_r.to_vec();
    let c0: Vec<Vec3> = local_c
        .iter()
        .map(|c| c + geo[first].unwrap() - local_c[first])
        .collect();
    let before: f64 = graph_residuals(&r0, &c0, &rel_r, &rel_t, geo, noise)
        .iter()
        .map(|v| v * v)
        .sum();
    let (x, nfev, converged) = graph_lm(&r0, &c0, &rel_r, &rel_t, geo, noise, max_nfev);
    let (r, c): (Vec<Mat3>, Vec<Vec3>) = x
        .iter()
        .enumerate()
        .map(|(i, d)| {
            (
                SO3::exp(&Vec3::new(d[0], d[1], d[2])).matrix() * r0[i],
                c0[i] + Vec3::new(d[3], d[4], d[5]),
            )
        })
        .unzip();
    let after: f64 = graph_residuals(&r, &c, &rel_r, &rel_t, geo, noise)
        .iter()
        .map(|v| v * v)
        .sum();
    let (r, c, gauge) = preserve_unobserved_orientation(&r, &c, geo, &r0[0]);
    let checked: f64 = graph_residuals(&r, &c, &rel_r, &rel_t, geo, noise)
        .iter()
        .map(|v| v * v)
        .sum();
    ensure!(
        (checked - after).abs() <= 1e-7 * after.max(1.0),
        "gauge choice changed the pose-graph objective"
    );
    ensure!(
        c.iter().all(|v| v.iter().all(|x| x.is_finite()))
            && checked.is_finite()
            && checked <= before + 1e-7 * before.max(1.0),
        "invalid global pose-graph update"
    );
    let info = json!({
        "nodes": n,
        "relative_edges": n - 1,
        "absolute_edges": geo.iter().filter(|g| g.is_some()).count(),
        "cost_before": before,
        "cost_after": checked,
        "nfev": nfev,
        "converged": converged,
        "gauge": gauge,
    });
    Ok((r, c, info))
}

// --------------------------------------------------------------- map fusion

/// Dense SIFT descriptors of the orthophoto on a 10 px grid (`SiftMap`).
pub struct SiftMap {
    xy: Vec<Vec2>,
    descriptors: Vec<Descriptor>,
    gsd: f64,
}

impl SiftMap {
    pub fn new(dop: &Orthophoto) -> Result<Self> {
        let g = super::gray(&dop.rgb);
        let (w, h) = (g.w, g.h);
        let mut kps = Vec::new();
        let mut y = 5;
        while y + 5 < h {
            let mut x = 5;
            while x + 5 < w {
                kps.push(KeyPoint::at(x as f32, y as f32, 10.0, 0.0));
                x += 10;
            }
            y += 10;
        }
        ensure!(!kps.is_empty(), "the orthophoto has no SIFT descriptors");
        let descriptors = Sift::new(0).compute(&g, &kps);
        let xy = kps
            .iter()
            .map(|k| {
                Vec2::new(
                    dop.left + (k.x as f64 + 0.5) * dop.gsd,
                    dop.top - (k.y as f64 + 0.5) * dop.gsd,
                )
            })
            .collect();
        Ok(Self {
            xy,
            descriptors,
            gsd: dop.gsd,
        })
    }

    /// Map XY of each tracked pixel of a keyframe image warped to the map's
    /// scale and heading (`SiftMap.match`); NaN where unmatched.
    pub fn match_image(
        &self,
        image: &Gray,
        pixels: &[Vec2],
        heading: f64,
        agl: f64,
        focal: f64,
    ) -> Vec<Vec2> {
        let nan = Vec2::new(f64::NAN, f64::NAN);
        let scale = agl / (focal * self.gsd);
        if !(0.1 < scale && scale < 10.0) {
            return vec![nan; pixels.len()];
        }
        let (c, s) = (heading.cos(), heading.sin());
        let rot = scale * nalgebra::Matrix2::new(c, s, -s, c);
        let (w, h) = (image.w as f64, image.h as f64);
        let corners: Vec<Vec2> = [
            [0.0, 0.0],
            [w - 1.0, 0.0],
            [0.0, h - 1.0],
            [w - 1.0, h - 1.0],
        ]
        .iter()
        .map(|p| rot * Vec2::new(p[0], p[1]))
        .collect();
        let low = Vec2::new(
            corners.iter().map(|p| p.x).fold(f64::INFINITY, f64::min),
            corners.iter().map(|p| p.y).fold(f64::INFINITY, f64::min),
        );
        let high = Vec2::new(
            corners
                .iter()
                .map(|p| p.x)
                .fold(f64::NEG_INFINITY, f64::max),
            corners
                .iter()
                .map(|p| p.y)
                .fold(f64::NEG_INFINITY, f64::max),
        );
        let shift = Vec2::new(16.0, 16.0) - low;
        let size = (high - low).add_scalar(32.0).map(|v| v.ceil() as usize);
        let mut m = Mat3::identity();
        m.fixed_view_mut::<2, 2>(0, 0).copy_from(&rot);
        m[(0, 2)] = shift.x;
        m[(1, 2)] = shift.y;
        let warped = super::kume::warp_perspective(image, &m, size.x, size.y, false);
        let mut out = vec![nan; pixels.len()];
        let mut keys = Vec::new();
        let mut owners = Vec::new();
        for (i, p) in pixels.iter().enumerate() {
            let uv = rot * p + shift;
            if uv.iter().all(|v| v.is_finite())
                && uv.x >= 8.0
                && uv.y >= 8.0
                && uv.x < size.x as f64 - 8.0
                && uv.y < size.y as f64 - 8.0
            {
                keys.push(KeyPoint::at(uv.x as f32, uv.y as f32, 10.0, 0.0));
                owners.push(i);
            }
        }
        if keys.is_empty() {
            return out;
        }
        let desc = Sift::new(0).compute(&warped, &keys);
        // all queries in one parallel pass over the index
        for (m, i) in super::sift::knn2(&desc, &self.descriptors)
            .iter()
            .zip(owners)
        {
            out[i] = self.xy[m[0].0];
        }
        out
    }
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .into_iter()
        .flatten()
        .map(|x| x.as_f64().unwrap_or(f64::NAN))
        .collect()
}

/// Map poses of a VINS-Mono capture: keyframes matched to the orthophoto,
/// each arrival's graph fused causally and applied to the odometry stream
/// (`map_fusion`).
pub fn map_fusion(
    dop: &Orthophoto,
    capture: &Path,
    heading: &dyn Fn(i64) -> Option<f64>,
) -> Result<Trajectory> {
    let manifest = crate::experiments::read_json(&capture.join("manifest.json"))?;
    let first = manifest["first_frame"]
        .as_i64()
        .context("manifest without first_frame")?;
    let k = crate::experiments::mat3(&manifest["K"])?;
    let q = crate::experiments::mat3(&manifest["R_camera_to_imu"])?;
    let lever = {
        let v = floats(&manifest["p_camera_in_imu"]);
        Vec3::new(v[0], v[1], v[2])
    };
    let images: Vec<String> = manifest["images"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|v| v.as_str().map(String::from))
        .collect();
    let camera = |row: &Value| -> Option<(Mat3, Vec3)> {
        let qv = floats(&row["quaternion_xyzw"]);
        let p = floats(&row["position"]);
        if qv.len() != 4 || p.len() != 3 || !qv.iter().chain(&p).all(|v| v.is_finite()) {
            return None;
        }
        let att =
            UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(qv[3], qv[0], qv[1], qv[2]))
                .to_rotation_matrix()
                .into_inner();
        Some((att * q, Vec3::new(p[0], p[1], p[2]) + att * lever))
    };
    let mut poses: BTreeMap<i64, (Mat3, Vec3)> = BTreeMap::new();
    let mut keyframes: BTreeMap<i64, (Mat3, Vec3)> = BTreeMap::new();
    let mut clouds = Vec::new();
    for line in std::fs::read_to_string(capture.join("messages.jsonl"))?.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let row: Value = serde_json::from_str(line)?;
        let frame = row["frame"].as_i64().unwrap_or(-1);
        match row["kind"].as_str() {
            Some("odometry") => {
                if let Some(p) = camera(&row) {
                    poses.insert(frame, p);
                }
            }
            Some("keyframe_pose") => {
                if let Some(p) = camera(&row) {
                    keyframes.insert(frame, p);
                }
            }
            Some("keyframe_points") => clouds.push(row),
            _ => {}
        }
    }
    let frames: Vec<i64> = poses.keys().copied().collect();
    let mut result = Trajectory::default();
    if frames.is_empty() || clouds.is_empty() {
        return Ok(result);
    }
    let index = SiftMap::new(dop)?;
    let yaw = |r: &Mat3| r[(1, 0)].atan2(r[(0, 0)]);
    let mut groups: Vec<Vec<i64>> = Vec::new();
    for f in &frames {
        match groups.last_mut() {
            Some(g) if *f - *g.last().unwrap() <= 1 => g.push(*f),
            _ => groups.push(vec![*f]),
        }
    }
    for group in groups {
        let (r0, c0) = poses[&group[0]];
        let h0 = heading(first + group[0])
            .ok_or_else(|| anyhow!("no heading for frame {}", first + group[0]))?;
        let turn = SO3::exp(&Vec3::new(0.0, 0.0, h0 - yaw(&r0))).matrix();
        let (lo, hi) = (group[0], *group.last().unwrap());
        let mut measurements: BTreeMap<i64, (i64, Vec3)> = BTreeMap::new();
        for cloud in &clouds {
            let frame = cloud["frame"].as_i64().unwrap_or(-1);
            let Some((local_r, local_c)) = keyframes
                .get(&frame)
                .copied()
                .filter(|_| frame >= lo && frame <= hi)
            else {
                continue;
            };
            let pts = floats(&cloud["points"]);
            let ch = floats(&cloud["channels"]);
            let mut points = Vec::new();
            let mut pixels = Vec::new();
            for (p, c) in pts.as_chunks::<3>().0.iter().zip(ch.as_chunks::<5>().0) {
                let p = Vec3::new(p[0], p[1], p[2]);
                let px = Vec2::new(c[2], c[3]);
                let proj = k * (local_r.transpose() * (p - local_c));
                let err = (proj.xy() / proj.z - px).norm();
                if proj.z > 0.0 && err < 8.0 && (px.x != 0.0 || px.y != 0.0) {
                    points.push(turn * (p - c0));
                    pixels.push(px);
                }
            }
            if points.len() <= 20 {
                continue;
            }
            let (r, c) = (turn * local_r, turn * (local_c - c0));
            let heights: Vec<f64> = points.iter().map(|p| c.z - p.z).collect();
            let height = super::dop::median(&heights);
            let path = images
                .get(frame as usize)
                .ok_or_else(|| anyhow!("frame {frame} has no image"))?;
            let img = super::gray(&super::load_rgb(Path::new(path))?);
            let Some(hf) = heading(first + frame) else {
                continue;
            };
            let xy = index.match_image(&img, &pixels, hf, height, k[(0, 0)]);
            let Ok((_, estimate, _)) = geopose(&k, &r, &c, &points, &pixels, &xy, 160) else {
                continue;
            };
            let arrival = cloud["arrival_frame"].as_i64().unwrap_or(frame);
            measurements.insert(frame, (frame.max(arrival), estimate));
        }
        if measurements.is_empty() {
            continue;
        }
        let mut arrivals_list: Vec<i64> = measurements.values().map(|(t, _)| *t).collect();
        arrivals_list.sort_unstable();
        arrivals_list.dedup();
        let mut corrections: Vec<(i64, Mat3, Vec3)> = Vec::new();
        for arrival in arrivals_list {
            let current: Vec<i64> = measurements
                .iter()
                .filter(|(_, (t, _))| *t <= arrival)
                .map(|(f, _)| *f)
                .collect();
            let rel_r: Vec<Mat3> = current.iter().map(|f| turn * keyframes[f].0).collect();
            let rel_c: Vec<Vec3> = current
                .iter()
                .map(|f| turn * (keyframes[f].1 - c0))
                .collect();
            let map_c: Vec<Vec3> = current.iter().map(|f| measurements[f].1).collect();
            let (fr, fc) = if current.len() == 1 {
                (rel_r, map_c)
            } else {
                let geo: Vec<Option<Vec3>> = map_c.iter().map(|c| Some(*c)).collect();
                let (r, c, _) = fuse(&rel_r, &rel_c, &geo, &GraphNoise::default(), 100)?;
                (r, c)
            };
            let newest = *current.last().unwrap();
            let Some((pr, pc)) = poses.get(&newest) else {
                continue;
            };
            let correction = fr[fr.len() - 1] * pr.transpose();
            corrections.push((arrival, correction, fc[fc.len() - 1] - correction * pc));
        }
        for f in &group {
            let step = corrections.partition_point(|(a, _, _)| *a <= *f);
            if step > 0 {
                let (_, t, s) = &corrections[step - 1];
                let (r, c) = poses[f];
                result.frames.push(first + f);
                result.r.push(t * r);
                result.c.push(t * c + s);
            }
        }
    }
    Ok(result)
}

/// Heading samples (`mao_heading.npz`: `frames`, `heading_rad`).
pub fn load_heading(path: &Path) -> Result<HashMap<i64, f64>> {
    let a = crate::npz::read_npz(path)?;
    let f = a
        .get("frames")
        .context("heading without frames")?
        .as_f64()?;
    let h = a
        .get("heading_rad")
        .context("heading without heading_rad")?
        .as_f64()?;
    ensure!(f.len() == h.len(), "heading arrays differ in length");
    Ok(f.iter().zip(h).map(|(f, h)| (*f as i64, h)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fuse_places_odometry_on_map_positions() {
        // a curved local track, rotated and shifted on the map
        let yaw = SO3::exp(&Vec3::new(0.0, 0.0, 0.4)).matrix();
        let n = 12;
        let local_r: Vec<Mat3> = (0..n)
            .map(|i| SO3::exp(&Vec3::new(0.01 * i as f64, 0.0, 0.02)).matrix())
            .collect();
        let local_c: Vec<Vec3> = (0..n)
            .map(|i| Vec3::new(3.0 * i as f64, 0.2 * (i * i) as f64, 50.0))
            .collect();
        let geo: Vec<Option<Vec3>> = local_c
            .iter()
            .enumerate()
            .map(|(i, c)| (i % 3 == 0).then(|| yaw * c + Vec3::new(100.0, -40.0, 0.0)))
            .collect();
        let (_, c, info) = fuse(&local_r, &local_c, &geo, &GraphNoise::default(), 100).unwrap();
        assert_eq!(info["gauge"]["absolute_position_rank"], 2);
        for (i, ci) in c.iter().enumerate() {
            let t = yaw * local_c[i] + Vec3::new(100.0, -40.0, 0.0);
            assert!((ci - t).norm() < 0.05, "{i}: {ci:?} {t:?}");
        }
    }

    #[test]
    fn pnp_ransac_recovers_a_pose() {
        let k = Mat3::new(400.0, 0.0, 320.0, 0.0, 400.0, 240.0, 0.0, 0.0, 1.0);
        let truth = SVector::<f64, 6>::from_column_slice(&[0.05, -0.02, 0.3, 1.0, -2.0, 30.0]);
        let mut obj = Vec::new();
        let mut img = Vec::new();
        for i in 0..40 {
            let p = Vec3::new(
                (i % 8) as f64 * 3.0 - 10.0,
                (i / 8) as f64 * 3.0 - 6.0,
                ((i * 7) % 5) as f64,
            );
            let mut u = reprojection(&k, &truth, &[p], &[Vec2::zeros()]);
            if i % 9 == 0 {
                u[0] += 50.0;
            }
            obj.push(p);
            img.push(Vec2::new(u[0], u[1]));
        }
        let guess =
            truth + SVector::<f64, 6>::from_column_slice(&[0.02, 0.01, -0.03, 0.5, 0.5, -1.0]);
        let (x, inl) = solve_pnp_ransac(&k, &obj, &img, guess, 100, 8.0, 0.99, 160).unwrap();
        assert_eq!(inl.len(), 35);
        assert!((x - truth).norm() < 1e-6);
    }

    #[test]
    fn consensus_picks_the_dominant_shift() {
        let pts: Vec<Vec3> = (0..20).map(|i| Vec3::new(i as f64, 0.0, 0.0)).collect();
        let xy: Vec<Vec2> = pts
            .iter()
            .enumerate()
            .map(|(i, p)| {
                p.xy()
                    + if i < 16 {
                        Vec2::new(5.0, 5.0)
                    } else {
                        Vec2::new(-30.0, 0.0)
                    }
            })
            .collect();
        let (s, m) = translation_consensus(&pts, &xy, 9.0, 15).unwrap();
        assert_eq!(m.iter().filter(|v| **v).count(), 16);
        assert!((s - Vec3::new(5.0, 5.0, 0.0)).norm() < 1e-12);
    }
}
