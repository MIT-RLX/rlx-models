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

//! Robust homography for the retrieval verification, in place of OpenCV's
//! `findHomography(..., USAC_MAGSAC)`: normalized 4-point DLT inside an
//! adaptive RANSAC with local optimization (least-squares refits on the
//! inliers); inliers have a one-way reprojection error below the threshold.

use nalgebra::{DMatrix, Matrix3};
use rand::Rng;
use rand::rngs::StdRng;

use crate::imgproc::M3;

fn normalizer(p: &[[f64; 2]]) -> Matrix3<f64> {
    let n = p.len() as f64;
    let (mx, my) = p
        .iter()
        .fold((0.0, 0.0), |a, q| (a.0 + q[0] / n, a.1 + q[1] / n));
    let d = p
        .iter()
        .map(|q| ((q[0] - mx).powi(2) + (q[1] - my).powi(2)).sqrt())
        .sum::<f64>()
        / n;
    let s = if d > 1e-12 {
        std::f64::consts::SQRT_2 / d
    } else {
        1.0
    };
    Matrix3::new(s, 0.0, -s * mx, 0.0, s, -s * my, 0.0, 0.0, 1.0)
}

/// Least-squares DLT homography `dst ~ H src` of >= 4 correspondences.
pub fn dlt(src: &[[f64; 2]], dst: &[[f64; 2]]) -> Option<Matrix3<f64>> {
    let n = src.len();
    if n < 4 {
        return None;
    }
    let (ts, td) = (normalizer(src), normalizer(dst));
    let rows = (2 * n).max(9);
    let mut a = DMatrix::<f64>::zeros(rows, 9);
    for i in 0..n {
        let p = ts * nalgebra::Vector3::new(src[i][0], src[i][1], 1.0);
        let q = td * nalgebra::Vector3::new(dst[i][0], dst[i][1], 1.0);
        let (x, y, u, v) = (p.x / p.z, p.y / p.z, q.x / q.z, q.y / q.z);
        let r0 = [-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u];
        let r1 = [0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v];
        for j in 0..9 {
            a[(2 * i, j)] = r0[j];
            a[(2 * i + 1, j)] = r1[j];
        }
    }
    let svd = a.svd(false, true);
    let vt = svd.v_t?;
    let (k, _) = svd
        .singular_values
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))?;
    let h = Matrix3::from_row_slice(&vt.row(k).iter().copied().collect::<Vec<_>>());
    let h = td.try_inverse()? * h * ts;
    let s = h[(2, 2)];
    if !s.is_finite() || s.abs() < 1e-12 {
        return None;
    }
    let h = h / s;
    h.iter().all(|v| v.is_finite()).then_some(h)
}

fn error(h: &Matrix3<f64>, p: [f64; 2], q: [f64; 2]) -> f64 {
    let z = h[(2, 0)] * p[0] + h[(2, 1)] * p[1] + h[(2, 2)];
    let x = (h[(0, 0)] * p[0] + h[(0, 1)] * p[1] + h[(0, 2)]) / z;
    let y = (h[(1, 0)] * p[0] + h[(1, 1)] * p[1] + h[(1, 2)]) / z;
    let e = (x - q[0]).powi(2) + (y - q[1]).powi(2);
    if e.is_finite() { e } else { f64::INFINITY }
}

fn inliers(h: &Matrix3<f64>, src: &[[f64; 2]], dst: &[[f64; 2]], thr2: f64) -> Vec<bool> {
    src.iter()
        .zip(dst)
        .map(|(p, q)| error(h, *p, *q) < thr2)
        .collect()
}

fn collinear(p: &[[f64; 2]]) -> bool {
    for i in 0..p.len() {
        for j in i + 1..p.len() {
            for k in j + 1..p.len() {
                let area = (p[j][0] - p[i][0]) * (p[k][1] - p[i][1])
                    - (p[j][1] - p[i][1]) * (p[k][0] - p[i][0]);
                if area.abs() < 1e-6 {
                    return true;
                }
            }
        }
    }
    false
}

/// Refits on the inliers until the support stops growing.
fn local_optimize(
    h: Matrix3<f64>,
    src: &[[f64; 2]],
    dst: &[[f64; 2]],
    thr2: f64,
) -> (Matrix3<f64>, Vec<bool>) {
    let mut best = (h, inliers(&h, src, dst, thr2));
    for _ in 0..4 {
        let (s, d): (Vec<_>, Vec<_>) = src
            .iter()
            .zip(dst)
            .zip(&best.1)
            .filter(|(_, m)| **m)
            .map(|((a, b), _)| (*a, *b))
            .unzip();
        let Some(h2) = dlt(&s, &d) else { break };
        let m2 = inliers(&h2, src, dst, thr2);
        if m2.iter().filter(|v| **v).count() <= best.1.iter().filter(|v| **v).count() {
            break;
        }
        best = (h2, m2);
    }
    best
}

/// Robust homography `dst ~ H src` with a reprojection threshold in pixels.
/// Returns `H` and the inlier mask.
pub fn find_homography(
    src: &[[f64; 2]],
    dst: &[[f64; 2]],
    thr_px: f64,
    max_iters: usize,
    confidence: f64,
    rng: &mut StdRng,
) -> Option<(M3, Vec<bool>)> {
    let n = src.len();
    if n < 4 {
        return None;
    }
    let thr2 = thr_px * thr_px;
    let mut best: Option<(Matrix3<f64>, Vec<bool>, usize)> = None;
    let mut iters = max_iters;
    let mut it = 0;
    while it < iters {
        it += 1;
        let mut idx = [0usize; 4];
        for k in 0..4 {
            loop {
                let v = rng.gen_range(0..n);
                if !idx[..k].contains(&v) {
                    idx[k] = v;
                    break;
                }
            }
        }
        let s: Vec<[f64; 2]> = idx.iter().map(|&i| src[i]).collect();
        let d: Vec<[f64; 2]> = idx.iter().map(|&i| dst[i]).collect();
        if collinear(&s) || collinear(&d) {
            continue;
        }
        let Some(h) = dlt(&s, &d) else { continue };
        let count = inliers(&h, src, dst, thr2).iter().filter(|v| **v).count();
        if best.as_ref().is_none_or(|b| count > b.2) {
            let (h, m) = local_optimize(h, src, dst, thr2);
            let c = m.iter().filter(|v| **v).count().max(count);
            best = Some((h, m, c));
            let w = c as f64 / n as f64;
            let p = 1.0 - w.powi(4);
            if p <= 0.0 {
                iters = it;
            } else {
                let need = ((1.0 - confidence).ln() / p.ln()).ceil();
                if need.is_finite() && need >= 0.0 {
                    iters = iters.min(need as usize);
                }
            }
        }
    }
    let (h, _, _) = best?;
    let (h, mask) = local_optimize(h, src, dst, thr2);
    Some((
        std::array::from_fn(|i| std::array::from_fn(|j| h[(i, j)])),
        mask,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn recovers_a_homography_with_outliers() {
        let h = Matrix3::new(1.1, 0.05, 30.0, -0.04, 0.95, -12.0, 1e-4, -2e-4, 1.0);
        let mut rng = StdRng::seed_from_u64(1);
        let mut src = Vec::new();
        let mut dst = Vec::new();
        for i in 0..300 {
            let p = [rng.gen_range(0.0..640.0), rng.gen_range(0.0..480.0)];
            let z = h[(2, 0)] * p[0] + h[(2, 1)] * p[1] + h[(2, 2)];
            let mut q = [
                (h[(0, 0)] * p[0] + h[(0, 1)] * p[1] + h[(0, 2)]) / z,
                (h[(1, 0)] * p[0] + h[(1, 1)] * p[1] + h[(1, 2)]) / z,
            ];
            if i % 3 == 0 {
                q = [rng.gen_range(0.0..640.0), rng.gen_range(0.0..480.0)];
            } else {
                q[0] += rng.gen_range(-0.5..0.5);
                q[1] += rng.gen_range(-0.5..0.5);
            }
            src.push(p);
            dst.push(q);
        }
        let (est, mask) = find_homography(&src, &dst, 3.0, 5000, 0.999, &mut rng).unwrap();
        let n_in = mask.iter().filter(|v| **v).count();
        assert!((195..=205).contains(&n_in), "{n_in}");
        let p = [320.0, 240.0];
        let a = crate::imgproc::apply_h(&est, p);
        let z = h[(2, 0)] * p[0] + h[(2, 1)] * p[1] + 1.0;
        let b = [
            (h[(0, 0)] * p[0] + h[(0, 1)] * p[1] + h[(0, 2)]) / z,
            (h[(1, 0)] * p[0] + h[(1, 1)] * p[1] + h[(1, 2)]) / z,
        ];
        assert!((a[0] - b[0]).hypot(a[1] - b[1]) < 0.5);
    }
}
