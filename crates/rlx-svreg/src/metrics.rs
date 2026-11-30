//! Content and geometry measures of Section 3 / Appendix C.5, on host f64.
//!
//! - **content**: held-out R² of a ridge readout ([`ridge_r2`], α = 1 in the
//!   paper), fit on one set of frames and scored on another;
//! - **geometry**: jaggedness `J` (Equation (4), 9-step moving average),
//!   Spearman rank correlation of latent and true distances
//!   ([`distance_rank_correlation`]), and the participation ratio
//!   (Equation (5), "eff. dim").

use crate::rng::Rng;

/// A row-major matrix view.
#[derive(Clone, Copy, Debug)]
pub struct Rows<'a> {
    pub data: &'a [f32],
    pub cols: usize,
}

impl<'a> Rows<'a> {
    pub fn new(data: &'a [f32], cols: usize) -> Self {
        assert!(
            cols > 0 && data.len().is_multiple_of(cols),
            "not a [n, {cols}] matrix"
        );
        Self { data, cols }
    }

    pub fn n(&self) -> usize {
        self.data.len() / self.cols
    }

    pub fn row(&self, i: usize) -> &'a [f32] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }
}

/// Solve the symmetric positive-definite system `a x = b` (Cholesky);
/// `b` has `m` right-hand sides, row-major `[k, m]`.
fn spd_solve(a: &mut [f64], k: usize, b: &mut [f64], m: usize) {
    for j in 0..k {
        let mut d = a[j * k + j];
        for p in 0..j {
            d -= a[j * k + p] * a[j * k + p];
        }
        let d = d.max(1e-300).sqrt();
        a[j * k + j] = d;
        for i in j + 1..k {
            let mut s = a[i * k + j];
            for p in 0..j {
                s -= a[i * k + p] * a[j * k + p];
            }
            a[i * k + j] = s / d;
        }
    }
    for c in 0..m {
        for i in 0..k {
            let mut s = b[i * m + c];
            for p in 0..i {
                s -= a[i * k + p] * b[p * m + c];
            }
            b[i * m + c] = s / a[i * k + i];
        }
        for i in (0..k).rev() {
            let mut s = b[i * m + c];
            for p in i + 1..k {
                s -= a[p * k + i] * b[p * m + c];
            }
            b[i * m + c] = s / a[i * k + i];
        }
    }
}

fn col_means(x: Rows) -> Vec<f64> {
    let mut m = vec![0.0; x.cols];
    for i in 0..x.n() {
        for (j, v) in x.row(i).iter().enumerate() {
            m[j] += f64::from(*v);
        }
    }
    m.iter_mut().for_each(|v| *v /= x.n() as f64);
    m
}

/// A fitted ridge readout `y ≈ (x − x̄) W + ȳ`.
#[derive(Clone, Debug)]
pub struct Ridge {
    x_mean: Vec<f64>,
    y_mean: Vec<f64>,
    /// `[x_cols, y_cols]`.
    w: Vec<f64>,
}

impl Ridge {
    /// Fit with penalty `alpha` on the weights (not the intercept).
    ///
    /// With more columns than rows (and `alpha > 0`) the same weights come
    /// from the dual form `W = Xcᵀ (Xc Xcᵀ + αI)⁻¹ Yc`, an `n×n` solve
    /// instead of `k×k`.
    pub fn fit(x: Rows, y: Rows, alpha: f64) -> Self {
        assert_eq!(x.n(), y.n(), "ridge: row counts differ");
        if x.cols > x.n() && alpha > 0.0 {
            return Self::fit_dual(x, y, alpha);
        }
        Self::fit_primal(x, y, alpha)
    }

    /// The `n×n` (kernel) form of [`Ridge::fit`].
    fn fit_dual(x: Rows, y: Rows, alpha: f64) -> Self {
        let (n, k, m) = (x.n(), x.cols, y.cols);
        let (x_mean, y_mean) = (col_means(x), col_means(y));
        let xc: Vec<f64> = (0..n)
            .flat_map(|i| {
                x.row(i)
                    .iter()
                    .zip(&x_mean)
                    .map(|(v, mu)| f64::from(*v) - mu)
                    .collect::<Vec<_>>()
            })
            .collect();
        let mut g = vec![0.0; n * n];
        for i in 0..n {
            for j in i..n {
                let d: f64 = (0..k).map(|p| xc[i * k + p] * xc[j * k + p]).sum();
                g[i * n + j] = d;
                g[j * n + i] = d;
            }
            g[i * n + i] += alpha;
        }
        let mut c: Vec<f64> = (0..n)
            .flat_map(|i| {
                y.row(i)
                    .iter()
                    .zip(&y_mean)
                    .map(|(v, mu)| f64::from(*v) - mu)
                    .collect::<Vec<_>>()
            })
            .collect();
        spd_solve(&mut g, n, &mut c, m);
        let mut w = vec![0.0; k * m];
        for i in 0..n {
            for p in 0..k {
                let xv = xc[i * k + p];
                for col in 0..m {
                    w[p * m + col] += xv * c[i * m + col];
                }
            }
        }
        Self { x_mean, y_mean, w }
    }

    /// The `k×k` (normal equations) form of [`Ridge::fit`].
    fn fit_primal(x: Rows, y: Rows, alpha: f64) -> Self {
        let (k, m) = (x.cols, y.cols);
        let (x_mean, y_mean) = (col_means(x), col_means(y));
        let mut a = vec![0.0; k * k];
        let mut b = vec![0.0; k * m];
        for i in 0..x.n() {
            let xr: Vec<f64> = x
                .row(i)
                .iter()
                .zip(&x_mean)
                .map(|(v, mu)| f64::from(*v) - mu)
                .collect();
            let yr: Vec<f64> = y
                .row(i)
                .iter()
                .zip(&y_mean)
                .map(|(v, mu)| f64::from(*v) - mu)
                .collect();
            for p in 0..k {
                for q in 0..k {
                    a[p * k + q] += xr[p] * xr[q];
                }
                for c in 0..m {
                    b[p * m + c] += xr[p] * yr[c];
                }
            }
        }
        for p in 0..k {
            a[p * k + p] += alpha;
        }
        spd_solve(&mut a, k, &mut b, m);
        Self {
            x_mean,
            y_mean,
            w: b,
        }
    }

    pub fn predict_row(&self, x: &[f32]) -> Vec<f64> {
        let m = self.y_mean.len();
        let mut out = self.y_mean.clone();
        for (p, v) in x.iter().enumerate() {
            let xc = f64::from(*v) - self.x_mean[p];
            for c in 0..m {
                out[c] += xc * self.w[p * m + c];
            }
        }
        out
    }

    /// R² on `(x, y)`, averaged uniformly over the output columns (each
    /// column's total variance taken around its own mean on this set).
    pub fn r2(&self, x: Rows, y: Rows) -> f64 {
        let m = y.cols;
        let mu = col_means(y);
        let (mut sse, mut sst) = (vec![0.0; m], vec![0.0; m]);
        for i in 0..x.n() {
            let p = self.predict_row(x.row(i));
            for c in 0..m {
                let t = f64::from(y.row(i)[c]);
                sse[c] += (t - p[c]).powi(2);
                sst[c] += (t - mu[c]).powi(2);
            }
        }
        (0..m)
            .map(|c| 1.0 - sse[c] / sst[c].max(1e-300))
            .sum::<f64>()
            / m as f64
    }
}

/// Held-out readout R²: fit a ridge on `(x_fit, y_fit)`, score on
/// `(x_eval, y_eval)`.
pub fn ridge_r2(x_fit: Rows, y_fit: Rows, x_eval: Rows, y_eval: Rows, alpha: f64) -> f64 {
    Ridge::fit(x_fit, y_fit, alpha).r2(x_eval, y_eval)
}

/// Jaggedness, Equation (4): the path length of `z` over the path length of
/// its centred `window`-step moving average (the paper uses 9). Smooth paths
/// give `J ≈ 1`.
pub fn jaggedness(z: Rows, window: usize) -> f64 {
    let (n, r) = (z.n(), z.cols);
    assert!(n > window, "jaggedness: need more than {window} frames");
    let len = |rows: &dyn Fn(usize) -> Vec<f64>, count: usize| -> f64 {
        (0..count - 1)
            .map(|t| {
                let (a, b) = (rows(t), rows(t + 1));
                a.iter()
                    .zip(&b)
                    .map(|(x, y)| (y - x).powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
            .sum()
    };
    let raw = |t: usize| z.row(t).iter().map(|v| f64::from(*v)).collect::<Vec<_>>();
    let smooth = |t: usize| {
        let mut acc = vec![0.0; r];
        for s in t..t + window {
            for (a, v) in acc.iter_mut().zip(z.row(s)) {
                *a += f64::from(*v);
            }
        }
        acc.iter_mut().for_each(|a| *a /= window as f64);
        acc
    };
    // Compare the raw path on the same span the moving average covers.
    let half = window / 2;
    let count = n - window + 1;
    let raw_span = |t: usize| raw(t + half);
    len(&raw_span, count) / len(&smooth, count).max(1e-300)
}

/// Participation ratio, Equation (5): `(Σμ)² / Σμ²` over the eigenvalues of
/// the latent covariance, computed as `(tr C)² / ‖C‖_F²`.
pub fn participation_ratio(z: Rows) -> f64 {
    let (n, r) = (z.n(), z.cols);
    let mu = col_means(z);
    let mut c = vec![0.0; r * r];
    for i in 0..n {
        let row = z.row(i);
        for a in 0..r {
            let da = f64::from(row[a]) - mu[a];
            for b in 0..r {
                c[a * r + b] += da * (f64::from(row[b]) - mu[b]);
            }
        }
    }
    let tr: f64 = (0..r).map(|a| c[a * r + a]).sum();
    let fro: f64 = c.iter().map(|v| v * v).sum();
    tr * tr / fro.max(1e-300)
}

/// Average ranks (ties share their mean rank).
fn ranks(x: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    let mut r = vec![0.0; x.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && x[idx[j + 1]] == x[idx[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0;
        for &k in &idx[i..=j] {
            r[k] = avg;
        }
        i = j + 1;
    }
    r
}

fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        sab += (x - ma) * (y - mb);
        saa += (x - ma).powi(2);
        sbb += (y - mb).powi(2);
    }
    sab / (saa * sbb).sqrt().max(1e-300)
}

/// Spearman rank correlation.
pub fn spearman(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    pearson(&ranks(a), &ranks(b))
}

fn l2(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// Spearman correlation between latent L2 distance and true-state L2
/// distance over `pairs` random frame pairs (the "cost-to-goal ρ" / "dist. ρ"
/// of Appendix C.5).
pub fn distance_rank_correlation(z: Rows, state: Rows, pairs: usize, rng: &mut Rng) -> f64 {
    assert_eq!(z.n(), state.n());
    let n = z.n();
    let (mut dz, mut ds) = (Vec::with_capacity(pairs), Vec::with_capacity(pairs));
    for _ in 0..pairs {
        let (i, j) = (rng.below(n), rng.below(n));
        if i == j {
            continue;
        }
        dz.push(l2(z.row(i), z.row(j)));
        ds.push(l2(state.row(i), state.row(j)));
    }
    spearman(&dz, &ds)
}

/// Principal components of `z` (top `k`), projected: `[n, k]`. Power
/// iteration with deflation — for plots and map scores, not for speed.
pub fn pca_project(z: Rows, k: usize) -> Vec<f32> {
    let (n, r) = (z.n(), z.cols);
    let mu = col_means(z);
    let mut c = vec![0.0; r * r];
    for i in 0..n {
        let row = z.row(i);
        for a in 0..r {
            for b in 0..r {
                c[a * r + b] += (f64::from(row[a]) - mu[a]) * (f64::from(row[b]) - mu[b]);
            }
        }
    }
    let mut comps: Vec<Vec<f64>> = Vec::new();
    for _ in 0..k.min(r) {
        let mut v: Vec<f64> = (0..r).map(|i| 1.0 + i as f64 * 0.37).collect();
        for _ in 0..500 {
            let mut w: Vec<f64> = (0..r)
                .map(|a| (0..r).map(|b| c[a * r + b] * v[b]).sum())
                .collect();
            for p in &comps {
                let d: f64 = w.iter().zip(p).map(|(x, y)| x * y).sum();
                w.iter_mut().zip(p).for_each(|(x, y)| *x -= d * y);
            }
            let nrm = w.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-300);
            v = w.iter().map(|x| x / nrm).collect();
        }
        comps.push(v);
    }
    let mut out = vec![0f32; n * comps.len()];
    for i in 0..n {
        for (j, p) in comps.iter().enumerate() {
            out[i * comps.len() + j] = z
                .row(i)
                .iter()
                .zip(&mu)
                .zip(p)
                .map(|((x, m), w)| (f64::from(*x) - m) * w)
                .sum::<f64>() as f32;
        }
    }
    out
}

/// Area under the ROC curve of `scores` for binary `labels` (Mann–Whitney,
/// ties counted half). 0.5 is chance.
pub fn auc(scores: &[f64], labels: &[bool]) -> f64 {
    assert_eq!(scores.len(), labels.len());
    let r = ranks(scores);
    let pos = labels.iter().filter(|l| **l).count() as f64;
    let neg = labels.len() as f64 - pos;
    if pos == 0.0 || neg == 0.0 {
        return 0.5;
    }
    let rank_sum: f64 = r
        .iter()
        .zip(labels)
        .filter(|(_, l)| **l)
        .map(|(r, _)| r + 1.0)
        .sum();
    (rank_sum - pos * (pos + 1.0) / 2.0) / (pos * neg)
}

/// Held-out AUC of a linear readout for a binary factor: ridge-regress the
/// 0/1 label on `x_fit`, score `x_eval` (the contact AUC of App. C.5).
pub fn readout_auc(x_fit: Rows, y_fit: &[bool], x_eval: Rows, y_eval: &[bool], alpha: f64) -> f64 {
    let yf: Vec<f32> = y_fit.iter().map(|b| f32::from(u8::from(*b))).collect();
    let ridge = Ridge::fit(x_fit, Rows::new(&yf, 1), alpha);
    let scores: Vec<f64> = (0..x_eval.n())
        .map(|i| ridge.predict_row(x_eval.row(i))[0])
        .collect();
    auc(&scores, y_eval)
}

/// Mean overlap (0 to 1) between the `k` nearest neighbours of each of
/// `anchors` random frames in latent space and in true-state space (the
/// 10-NN measure of App. C.5).
pub fn knn_overlap(z: Rows, state: Rows, k: usize, anchors: usize, rng: &mut Rng) -> f64 {
    assert_eq!(z.n(), state.n());
    let n = z.n();
    assert!(n > k, "knn_overlap: need more than {k} frames");
    let nearest = |m: Rows, i: usize| {
        let mut d: Vec<(f64, usize)> = (0..n)
            .filter(|&j| j != i)
            .map(|j| (l2(m.row(i), m.row(j)), j))
            .collect();
        d.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
        let mut v: Vec<usize> = d[..k].iter().map(|x| x.1).collect();
        v.sort_unstable();
        v
    };
    let mut acc = 0.0;
    for _ in 0..anchors {
        let i = rng.below(n);
        let (a, b) = (nearest(z, i), nearest(state, i));
        acc += a.iter().filter(|j| b.binary_search(j).is_ok()).count() as f64 / k as f64;
    }
    acc / anchors as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_ridge_equals_primal() {
        // 12 rows, 30 columns, 3 outputs.
        let mut rng = crate::Rng::new(5);
        let (n, k, m) = (12, 30, 3);
        let x: Vec<f32> = (0..n * k).map(|_| rng.normal() as f32).collect();
        let y: Vec<f32> = (0..n * m).map(|_| rng.normal() as f32).collect();
        for alpha in [0.1, 1.0, 100.0] {
            let (xr, yr) = (Rows::new(&x, k), Rows::new(&y, m));
            let (d, p) = (
                Ridge::fit_dual(xr, yr, alpha),
                Ridge::fit_primal(xr, yr, alpha),
            );
            let err =
                d.w.iter()
                    .zip(&p.w)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
            let scale = p.w.iter().fold(0f64, |a, b| a.max(b.abs()));
            assert!(
                err < 1e-8 * scale.max(1.0),
                "alpha {alpha}: weights differ by {err}"
            );
            let row = &x[..k];
            let (a, b) = (d.predict_row(row), p.predict_row(row));
            assert!(a.iter().zip(&b).all(|(u, v)| (u - v).abs() < 1e-8));
        }
    }
}
