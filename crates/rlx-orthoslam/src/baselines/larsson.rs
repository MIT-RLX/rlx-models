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

//! Larsson et al., ICCV 2021, Secs. 3, 4.2, 5.4 (`baselines/colmap/larsson.py`).
//!
//! Generalized perspective rays are registered to an orthographic image. The
//! unknowns are a rotation, a positive scale and a horizontal translation;
//! vertical translation is a gauge. The six-point solver builds the paper's
//! polynomial constraints into a numerical Macaulay matrix and reads the
//! roots off action matrices; roots must satisfy the original equations.
//! RANSAC and refinement use the ray-line distance in map metres.

use std::collections::HashMap;

use anyhow::{Result, bail, ensure};
use nalgebra::{DMatrix, DVector, SVector};
use serde_json::{Value, json};

use super::rng::NpRng;
use crate::lie::{Mat3, SO3, Vec2, Vec3};
use crate::lsq::{Loss, LsqOptions, least_squares};

/// World = `scale Q local + t` with `t.z = 0`.
#[derive(Debug, Clone)]
pub struct Similarity {
    pub q: Mat3,
    pub scale: f64,
    pub t: Vec3,
}

/// Signed perpendicular ray-line distance and forward ray depth in map
/// metres (`ray_errors`).
pub fn ray_errors(
    m: &Similarity,
    centers: &[Vec3],
    bearings: &[Vec3],
    xy: &[Vec2],
) -> (Vec<f64>, Vec<f64>) {
    let mut err = Vec::with_capacity(xy.len());
    let mut depth = Vec::with_capacity(xy.len());
    for ((c, b), p) in centers.iter().zip(bearings).zip(xy) {
        let c = m.scale * m.q * c + m.t;
        let d = m.q * b;
        let delta = p - c.xy();
        let norm = d.xy().norm();
        let e = (d.y * delta.x - d.x * delta.y) / norm.max(1e-12);
        err.push(if norm < 1e-8 { f64::INFINITY } else { e });
        depth.push(delta.dot(&d.xy()) / (norm * norm).max(1e-24));
    }
    (err, depth)
}

/// Eq. (36) with `c` the positive camera centre (`generalized_design`).
fn design(centers: &[Vec3], bearings: &[Vec3], xy: &[Vec2]) -> DMatrix<f64> {
    let mut a = DMatrix::zeros(xy.len(), 12);
    for (i, ((c, b), p)) in centers.iter().zip(bearings).zip(xy).enumerate() {
        let h = [p.x, p.y, 1.0];
        for r in 0..3 {
            for k in 0..3 {
                a[(i, 3 * r + k)] = h[r] * b[k];
            }
        }
        let x = -c.cross(b);
        for k in 0..3 {
            a[(i, 9 + k)] = x[k];
        }
    }
    a
}

fn decode(e: &Mat3, h: &Vec3) -> Option<Similarity> {
    let norm = 0.5 * (e.row(0).norm() + e.row(1).norm());
    if norm < 1e-10 {
        return None;
    }
    let (mut e, mut h) = (e / norm, h / norm);
    let (r1, r2) = (-e.row(1).transpose(), e.row(0).transpose());
    let q0 = Mat3::from_rows(&[r1.transpose(), r2.transpose(), r1.cross(&r2).transpose()]);
    let (u, _, vt) = super::align::svd3(&q0);
    let mut q = u * Mat3::from_diagonal(&Vec3::new(1.0, 1.0, (u * vt).determinant())) * vt;
    let mut scale = h.dot(&q.row(2).transpose());
    if scale < 0.0 {
        e = -e;
        h = -h;
        for j in 0..3 {
            q[(0, j)] = -q[(0, j)];
            q[(1, j)] = -q[(1, j)];
        }
        scale = h.dot(&q.row(2).transpose());
    }
    if scale <= 1e-8 || (h - scale * q.row(2).transpose()).norm() > 1e-3 * scale.max(1.0) {
        return None;
    }
    let e2 = e.row(2).transpose();
    Some(Similarity {
        t: Vec3::new(
            -e2.dot(&q.row(1).transpose()),
            e2.dot(&q.row(0).transpose()),
            0.0,
        ),
        q,
        scale,
    })
}

type Mono = [u8; 5];
type Poly = HashMap<Mono, f64>;

fn add(polys: &[&Poly]) -> Poly {
    let mut out = Poly::new();
    for p in polys {
        for (m, v) in p.iter() {
            *out.entry(*m).or_insert(0.0) += v;
        }
    }
    out
}

fn mul(a: &Poly, b: &Poly) -> Poly {
    let mut out = Poly::new();
    for (x, u) in a {
        for (y, v) in b {
            let m = std::array::from_fn(|i| x[i] + y[i]);
            *out.entry(m).or_insert(0.0) += u * v;
        }
    }
    out
}

fn scaled(p: &Poly, a: f64) -> Poly {
    p.iter().map(|(m, v)| (*m, a * v)).collect()
}

fn sum(polys: Vec<Poly>) -> Poly {
    add(&polys.iter().collect::<Vec<_>>())
}

fn degree(m: &Mono) -> u8 {
    m.iter().sum()
}

/// All monomials of total degree `<= d` in five unknowns, by degree then
/// lexicographically (`_monomials`).
fn monomials(d: u8) -> Vec<Mono> {
    let mut out = Vec::new();
    for a in 0..=d {
        for b in 0..=d - a {
            for c in 0..=d - a - b {
                for e in 0..=d - a - b - c {
                    for f in 0..=d - a - b - c - e {
                        out.push([a, b, c, e, f]);
                    }
                }
            }
        }
    }
    out.sort_by_key(|m| (degree(m), *m));
    out
}

/// The ortho-perspective constraints on the nullspace parameters
/// `(a0, ..., a4, 1)`, Eq. (41) (`_constraints`).
fn constraints(basis: &DMatrix<f64>) -> Vec<Poly> {
    let exps: Vec<Mono> = (0..6)
        .map(|j| std::array::from_fn(|i| u8::from(i == j)))
        .collect();
    let lin: Vec<Poly> = (0..12)
        .map(|r| (0..6).map(|j| (exps[j], basis[(r, j)])).collect())
        .collect();
    let e = |i: usize, j: usize| &lin[3 * i + j];
    let h = |j: usize| &lin[9 + j];
    let gram: Vec<Vec<Poly>> = (0..3)
        .map(|i| {
            (0..3)
                .map(|j| sum((0..3).map(|k| mul(e(i, k), e(j, k))).collect()))
                .collect()
        })
        .collect();
    let trace = add(&[&gram[0][0], &gram[1][1]]);
    let mut eq = Vec::new();
    for i in 0..3 {
        for j in 0..3 {
            let s = sum((0..2).map(|k| mul(&gram[i][k], e(k, j))).collect());
            eq.push(add(&[
                &scaled(&s, 2.0),
                &scaled(&mul(&trace, e(i, j)), -1.0),
            ]));
        }
    }
    let perms = [
        (0, 1, 2, 1.0),
        (1, 2, 0, 1.0),
        (2, 0, 1, 1.0),
        (2, 1, 0, -1.0),
        (1, 0, 2, -1.0),
        (0, 2, 1, -1.0),
    ];
    eq.push(sum(perms
        .iter()
        .map(|(a, b, c, s)| scaled(&mul(e(0, *a), &mul(e(1, *b), e(2, *c))), *s))
        .collect()));
    eq.push(gram[0][1].clone());
    eq.push(add(&[&gram[0][0], &scaled(&gram[1][1], -1.0)]));
    for i in 0..3 {
        eq.push(sum((0..3).map(|j| mul(e(i, j), h(j))).collect()));
    }
    eq
}

/// Singular values (descending) and the matching right singular vectors as
/// rows, the full `n x n` set for an `m x n` matrix.
fn right_singular(a: DMatrix<f64>) -> (Vec<f64>, DMatrix<f64>) {
    let n = a.ncols();
    // reduce a tall matrix with a QR first; the singular values are kept
    let r = if a.nrows() > n { a.qr().r() } else { a };
    let r = if r.nrows() < n {
        let mut p = DMatrix::zeros(n, n);
        p.view_mut((0, 0), (r.nrows(), n)).copy_from(&r);
        p
    } else {
        r
    };
    let svd = r.svd(false, true);
    let vt = svd.v_t.expect("v_t");
    let s = svd.singular_values;
    let mut order: Vec<usize> = (0..s.len()).collect();
    order.sort_by(|a, b| s[*b].total_cmp(&s[*a]));
    let sv = order.iter().map(|i| s[*i]).collect();
    let vt = DMatrix::from_fn(order.len(), n, |i, j| vt[(order[i], j)]);
    (sv, vt)
}

/// Greedy column pivoting (`scipy.linalg.qr(..., pivoting=True)`): the
/// first `k` pivot columns of `a`.
fn pivot_columns(a: &DMatrix<f64>, k: usize) -> Vec<usize> {
    let mut cols: Vec<DVector<f64>> = (0..a.ncols()).map(|j| a.column(j).into_owned()).collect();
    let mut used = vec![false; cols.len()];
    let mut out = Vec::new();
    for _ in 0..k {
        let mut best = None;
        let mut best_norm = -1.0;
        for (j, c) in cols.iter().enumerate() {
            let nn = c.norm_squared();
            if !used[j] && nn > best_norm {
                best_norm = nn;
                best = Some(j);
            }
        }
        let Some(p) = best else { break };
        used[p] = true;
        out.push(p);
        let q = &cols[p] / best_norm.sqrt().max(1e-300);
        for (j, c) in cols.iter_mut().enumerate() {
            if !used[j] {
                let d = q.dot(c);
                *c -= &q * d;
            }
        }
    }
    out
}

/// Real roots of the constraints from five action matrices (`_action_roots`).
fn action_roots(basis: &DMatrix<f64>) -> Result<Vec<[f64; 5]>> {
    const DEG: u8 = 5;
    let mons = monomials(DEG);
    let index: HashMap<Mono, usize> = mons.iter().enumerate().map(|(i, m)| (*m, i)).collect();
    let mut rows: Vec<Vec<(usize, f64)>> = Vec::new();
    for p in constraints(basis) {
        let d = p.keys().map(degree).max().unwrap_or(0);
        let norm = p.values().map(|v| v * v).sum::<f64>().sqrt();
        if norm < 1e-14 {
            continue;
        }
        for shift in monomials(DEG - d) {
            rows.push(
                p.iter()
                    .map(|(m, v)| (index[&std::array::from_fn(|i| m[i] + shift[i])], v / norm))
                    .collect(),
            );
        }
    }
    let mut a = DMatrix::zeros(rows.len(), mons.len());
    for (i, r) in rows.iter().enumerate() {
        for (j, v) in r {
            a[(i, *j)] += v;
        }
    }
    let (s, vt) = right_singular(a);
    let nullity = s.iter().filter(|v| **v < s[0] * 1e-9).count();
    ensure!(
        nullity == 16,
        "degenerate polynomial quotient: {nullity} roots"
    );
    let n_rows = vt.nrows();
    let null = DMatrix::from_fn(mons.len(), 16, |i, j| vt[(n_rows - 16 + j, i)]);
    let low: Vec<usize> = (0..mons.len())
        .filter(|i| degree(&mons[*i]) < DEG)
        .collect();
    let low_t = DMatrix::from_fn(16, low.len(), |i, j| null[(low[j], i)]);
    let base: Vec<usize> = pivot_columns(&low_t, 16).iter().map(|i| low[*i]).collect();
    let b = DMatrix::from_fn(16, 16, |i, j| null[(base[i], j)]);
    let sv = b.singular_values();
    ensure!(
        sv.max() / sv.min() <= 1e10,
        "ill-conditioned monomial basis"
    );
    let lu = b.lu();
    let mut actions = Vec::new();
    for k in 0..5 {
        let target = DMatrix::from_fn(16, 16, |i, j| {
            let mut m = mons[base[i]];
            m[k] += 1;
            null[(index[&m], j)]
        });
        actions.push(
            lu.solve(&target)
                .ok_or_else(|| anyhow::anyhow!("singular monomial basis"))?,
        );
    }
    // real eigenvalues of the first action matrix; each eigenvector, the
    // null vector of the shifted matrix, carries all five coordinates
    let mut roots = Vec::new();
    for lam in actions[0].clone().complex_eigenvalues().iter() {
        if lam.im.abs() > 1e-5 {
            continue;
        }
        let shifted = &actions[0] - DMatrix::identity(16, 16) * lam.re;
        let (_, vt) = right_singular(shifted);
        let v = vt.row(15).transpose();
        let vv = v.norm_squared();
        let root: [f64; 5] = std::array::from_fn(|k| v.dot(&(&actions[k] * &v)) / vv);
        let rn = root.iter().map(|x| x * x).sum::<f64>().sqrt();
        let resid = (0..5)
            .map(|k| (&actions[k] * &v - &v * root[k]).norm())
            .fold(0.0, f64::max);
        if resid <= 1e-4 * rn.max(1.0) {
            roots.push(root);
        }
    }
    Ok(roots)
}

/// All verified real solutions of six rays (`six_point`).
pub fn six_point(centers: &[Vec3], bearings: &[Vec3], xy: &[Vec2]) -> Result<Vec<Similarity>> {
    ensure!(
        centers.len() == 6 && bearings.len() == 6 && xy.len() == 6,
        "six rays and six orthographic correspondences required"
    );
    let finite = centers
        .iter()
        .chain(bearings)
        .all(|v| v.iter().all(|x| x.is_finite()))
        && xy.iter().all(|v| v.iter().all(|x| x.is_finite()));
    ensure!(finite, "nonfinite observations");
    let c0 = centers.iter().sum::<Vec3>() / 6.0;
    let y0 = xy.iter().sum::<Vec2>() / 6.0;
    let cs = (centers.iter().map(|c| (c - c0).norm_squared()).sum::<f64>() / 6.0).sqrt();
    let ys = (xy.iter().map(|y| (y - y0).norm_squared()).sum::<f64>() / 6.0).sqrt();
    ensure!(
        cs.min(ys) >= 1e-8,
        "central or coincident generalized sample"
    );
    let c: Vec<Vec3> = centers.iter().map(|v| (v - c0) / cs).collect();
    let y: Vec<Vec2> = xy.iter().map(|v| (v - y0) / ys).collect();
    let d: Vec<Vec3> = bearings.iter().map(|b| b.normalize()).collect();
    let (s, vt) = right_singular(design(&c, &d, &y));
    ensure!(s[5] >= s[0] * 1e-10, "rank-deficient six-ray sample");
    let basis = DMatrix::from_fn(12, 6, |i, j| vt[(6 + j, i)]);
    let mut models: Vec<Similarity> = Vec::new();
    for root in action_roots(&basis)? {
        let p = &basis * DVector::from_column_slice(&root).push(1.0);
        let e = Mat3::from_row_slice(&p.as_slice()[..9]);
        let h = Vec3::new(p[9], p[10], p[11]);
        let Some(mut m) = decode(&e, &h) else {
            continue;
        };
        let (err, _) = ray_errors(&m, &c, &d, &y);
        if !err.iter().all(|v| v.abs() <= 1e-4) {
            continue;
        }
        m.scale *= ys / cs;
        let off = y0 + ys * m.t.xy() - (m.scale * m.q * c0).xy();
        m.t = Vec3::new(off.x, off.y, 0.0);
        if !models
            .iter()
            .any(|q| (m.q - q.q).norm() < 1e-5 && (m.scale - q.scale).abs() < 1e-5)
        {
            models.push(m);
        }
    }
    ensure!(
        !models.is_empty(),
        "no real consistent generalized solution"
    );
    Ok(models)
}

fn huber_cost(r: &[f64], scale: f64) -> f64 {
    0.5 * scale
        * scale
        * r.iter()
            .map(|v| {
                let z = (v / scale).powi(2);
                if z <= 1.0 { z } else { 2.0 * z.sqrt() - 1.0 }
            })
            .sum::<f64>()
}

/// Fixed-correspondence ray-line refinement under a Huber loss (`refine`);
/// the log-scale step is bounded to `[-8, 8]`.
pub fn refine(
    m: &Similarity,
    centers: &[Vec3],
    bearings: &[Vec3],
    xy: &[Vec2],
    robust_scale: f64,
    max_nfev: usize,
) -> Result<Similarity> {
    let unpack = |x: &SVector<f64, 6>| Similarity {
        q: SO3::exp(&Vec3::new(x[0], x[1], x[2])).matrix() * m.q,
        scale: m.scale * x[3].clamp(-8.0, 8.0).exp(),
        t: m.t + Vec3::new(x[4], x[5], 0.0),
    };
    let residual = |x: &SVector<f64, 6>| -> Vec<f64> {
        ray_errors(&unpack(x), centers, bearings, xy)
            .0
            .into_iter()
            .map(|e| e.clamp(-1e6, 1e6))
            .collect()
    };
    let before = huber_cost(&residual(&SVector::zeros()), robust_scale);
    let x = least_squares(
        |x| DVector::from_vec(residual(x)),
        SVector::zeros(),
        &LsqOptions {
            loss: Loss::Huber,
            f_scale: robust_scale,
            max_iterations: max_nfev,
            ftol: 1e-9,
            xtol: 1e-9,
        },
    );
    ensure!(
        x.iter().all(|v| v.is_finite()),
        "generalized refinement failed"
    );
    let after = huber_cost(&residual(&x), robust_scale);
    ensure!(
        after <= before + 1e-9 * before.max(1.0),
        "generalized refinement increased the robust cost"
    );
    Ok(unpack(&x))
}

fn select<T: Copy>(v: &[T], mask: &[bool]) -> Vec<T> {
    v.iter()
        .zip(mask)
        .filter(|(_, m)| **m)
        .map(|(p, _)| *p)
        .collect()
}

/// Six-point RANSAC, then ray-line refinement on the consensus (`register`).
pub fn register(
    centers: &[Vec3],
    bearings: &[Vec3],
    xy: &[Vec2],
    threshold_m: f64,
    max_trials: usize,
    seed: u64,
) -> Result<(Similarity, Vec<bool>, Value)> {
    let n = xy.len();
    ensure!(
        centers.len() == n && bearings.len() == n && n >= 6,
        "insufficient or inconsistent generalized correspondences"
    );
    ensure!(
        centers
            .iter()
            .chain(bearings)
            .all(|v| v.iter().all(|x| x.is_finite()))
            && xy.iter().all(|v| v.iter().all(|x| x.is_finite()))
            && bearings.iter().all(|b| b.norm() >= 1e-8),
        "nonfinite or zero input ray"
    );
    ensure!(
        threshold_m > 0.0 && max_trials >= 1,
        "invalid RANSAC configuration"
    );
    let mut rng = NpRng::new(seed);
    let mut best: Option<((usize, f64), Similarity, Vec<bool>)> = None;
    let (mut failures, mut attempted, mut budget) = (0, 0, max_trials);
    for trial in 0..max_trials {
        if trial >= budget {
            break;
        }
        attempted += 1;
        let ids = rng.choice(n, 6);
        let c: Vec<Vec3> = ids.iter().map(|i| centers[*i]).collect();
        let b: Vec<Vec3> = ids.iter().map(|i| bearings[*i]).collect();
        let y: Vec<Vec2> = ids.iter().map(|i| xy[*i]).collect();
        let Ok(candidates) = six_point(&c, &b, &y) else {
            failures += 1;
            continue;
        };
        for m in candidates {
            let (e, depth) = ray_errors(&m, centers, bearings, xy);
            let mask: Vec<bool> = e
                .iter()
                .zip(&depth)
                .map(|(e, d)| e.abs() <= threshold_m && *d > 0.0)
                .collect();
            let key = (
                mask.iter().filter(|b| **b).count(),
                -e.iter()
                    .map(|v| v.abs().min(threshold_m).powi(2))
                    .sum::<f64>(),
            );
            let better = best
                .as_ref()
                .is_none_or(|(k, _, _)| key.0 > k.0 || (key.0 == k.0 && key.1 > k.1));
            if better {
                let p = (key.0 as f64 / n as f64).powi(6);
                best = Some((key, m, mask));
                if p > 0.0 {
                    // a tiny consensus probability keeps the full budget
                    let log_failure = if p < 1.0 {
                        (-p).ln_1p()
                    } else {
                        f64::NEG_INFINITY
                    };
                    let required = 0.001f64.ln() / log_failure;
                    if required < budget as f64 {
                        budget = budget.min(16usize.max(required.ceil() as usize));
                    }
                }
            }
        }
    }
    let Some(((count, _), model, mask)) = best else {
        bail!("no generalized registration consensus")
    };
    ensure!(count >= 6, "no generalized registration consensus");
    let model = refine(
        &model,
        &select(centers, &mask),
        &select(bearings, &mask),
        &select(xy, &mask),
        2.0,
        80,
    )?;
    let (e, depth) = ray_errors(&model, centers, bearings, xy);
    let mask: Vec<bool> = e
        .iter()
        .zip(&depth)
        .map(|(e, d)| e.abs() <= threshold_m && *d > 0.0)
        .collect();
    let inliers = mask.iter().filter(|b| **b).count();
    ensure!(inliers >= 6, "generalized refinement lost support");
    let stats = json!({
        "trials": attempted,
        "solver_failures": failures,
        "inliers": inliers,
        "observations": n,
        "threshold_m": threshold_m,
        "scale": model.scale,
        "translation_z": "unobservable; gauge fixed to zero",
    });
    Ok((model, mask, stats))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rays of local cameras through world points under a known similarity.
    fn rays(n: usize) -> (Similarity, Vec<Vec3>, Vec<Vec3>, Vec<Vec2>) {
        let truth = Similarity {
            q: SO3::exp(&Vec3::new(0.2, -0.1, 1.1)).matrix(),
            scale: 2.5,
            t: Vec3::new(30.0, -12.0, 0.0),
        };
        let mut rng = NpRng::new(7);
        let mut u = |a: f64, b: f64| a + (b - a) * rng.random();
        let (mut c, mut b, mut xy) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..n {
            let local = Vec3::new(u(-10.0, 10.0), u(-3.0, 3.0), u(-1.0, 1.0));
            let cw = truth.scale * truth.q * local + truth.t;
            let world = Vec3::new(
                cw.x + u(-30.0, 30.0),
                cw.y + u(-30.0, 30.0),
                cw.z - u(30.0, 60.0),
            );
            c.push(local);
            b.push((truth.q.transpose() * (world - cw)).normalize());
            xy.push(world.xy());
        }
        (truth, c, b, xy)
    }

    #[test]
    fn six_point_recovers_the_similarity() {
        let (truth, c, b, xy) = rays(6);
        let models = six_point(&c, &b, &xy).unwrap();
        assert!(
            models.iter().any(|m| (m.q - truth.q).norm() < 1e-6
                && (m.scale - truth.scale).abs() < 1e-6
                && (m.t - truth.t).norm() < 1e-5),
            "{models:?}"
        );
    }

    #[test]
    fn register_rejects_outlier_rays() {
        let (truth, c, b, mut xy) = rays(60);
        // move every seventh point across its ray, well off the line
        for (i, p) in xy.iter_mut().enumerate().step_by(7) {
            let d = (truth.q * b[i]).xy().normalize();
            *p += 40.0 * Vec2::new(-d.y, d.x);
        }
        let (m, mask, stats) = register(&c, &b, &xy, 3.0, 256, 160).unwrap();
        // the original runs the same 16 trials without solver failures
        assert_eq!(
            (
                stats["trials"].as_u64(),
                stats["solver_failures"].as_u64(),
                stats["inliers"].as_u64()
            ),
            (Some(16), Some(0), Some(51))
        );
        assert!(mask.iter().enumerate().all(|(i, m)| *m == (i % 7 != 0)));
        assert!((m.q - truth.q).norm() < 1e-6 && (m.scale - truth.scale).abs() < 1e-6);
    }
}
