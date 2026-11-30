//! The objective terms of the paper as graph builders on [`Tensor`].
//!
//! Every function takes latents laid out as rows (`[n, r]`, or `[b, w, r]` for
//! the temporal terms) and returns a rank-0 loss. All of them are
//! differentiable end to end, so whether gradients reach the target branch is
//! decided by the caller (see [`crate::model`]), not here.
//!
//! [`reference`](mod@reference) holds f64 host versions of the same formulas; the tests check
//! the graph terms against them.

use rlx_tensor::{DType, GraphScope, Tensor};

/// Added to every variance before the square root, so `std` has a finite
/// gradient at a collapsed direction (VICReg uses the same guard).
pub const STD_EPS: f64 = 1e-4;

/// Standard deviation of each column of `x [n, k]` over the rows → `[k]`.
fn col_std(x: &Tensor) -> Tensor {
    (&x.var([0], false) + STD_EPS).sqrt()
}

/// Sliced variance regularization, Equation (1):
/// `E_u [ max(0, 1 − std_t(z_t · u))² ]`.
///
/// `z` is `[n, r]` (every latent of the estimation sample), `dirs` is `[r, k]`
/// with unit-norm columns drawn from `Unif(S^{r-1})` — resample them every
/// step ([`crate::Rng::sphere_columns`]). The expectation over `u` is the mean
/// over the `k` columns.
pub fn svreg(z: &Tensor, dirs: &Tensor) -> Tensor {
    variance_floor(&z.matmul(dirs))
}

/// Two-sided SVReg: `mean_j (1 − std(z u_j))²` over the columns of `dirs`,
/// so every slice is pulled to unit spread from either side.
pub fn svreg_two_sided(z: &Tensor, dirs: &Tensor) -> Tensor {
    let h = 1.0_f64 - &col_std(&z.matmul(dirs));
    (&h * &h).mean_all()
}

/// The squared hinge `mean_j max(0, 1 − std(p_j))²` over the columns of
/// `p [n, k]`. With `p = z` this is the element-wise floor — SVReg with its
/// directions restricted to the coordinate axes, the ablation of Section 5.6.
pub fn variance_floor(p: &Tensor) -> Tensor {
    let h = (1.0_f64 - &col_std(p)).relu();
    (&h * &h).mean_all()
}

/// VICReg's variance + covariance terms on `z [n, r]` (Bardes et al., 2022):
/// `mean_i max(0, 1 − std(z_i)) + Σ_{i≠j} C_ij² / r`, with `C` the sample
/// covariance. The invariance term of the original method is the JEPA
/// prediction loss here.
pub fn vicreg(z: &Tensor) -> Tensor {
    let dims = z.dims();
    let (n, r) = (dims[0] as f64, dims[1] as f64);
    let var_term = (1.0_f64 - &col_std(z)).relu().mean_all();
    let zc = z - &z.mean([0], true);
    let cov = &zc.t().matmul(&zc) * (1.0 / (n - 1.0).max(1.0));
    // Σ_{i≠j} C_ij² = Σ C² − Σ diag(C)²; diag(C) is the unbiased variance.
    let diag = &z.var([0], false) * (n / (n - 1.0).max(1.0));
    let off = &(&cov * &cov).sum_all() - &(&diag * &diag).sum_all();
    &var_term + &(&off * (1.0 / r))
}

/// `Σ_{i≠j} C_ij² / r` of `z [n, r]`, `C` the sample covariance.
fn off_diagonal(z: &Tensor) -> Tensor {
    let dims = z.dims();
    let (n, r) = (dims[0] as f64, dims[1] as f64);
    let zc = z - &z.mean([0], true);
    let cov = &zc.t().matmul(&zc) * (1.0 / (n - 1.0).max(1.0));
    let diag = &z.var([0], false) * (n / (n - 1.0).max(1.0));
    let off = &(&cov * &cov).sum_all() - &(&diag * &diag).sum_all();
    &off * (1.0 / r)
}

/// Whitening term `‖C − I‖²_F / r` on `z [n, r]`, `C` the (unbiased)
/// sample covariance: zero exactly when every direction has unit variance
/// and no two are correlated (Barlow Twins / W-MSE style). Unlike a floor on
/// random slices, which one direction of variance ≈ r already satisfies, it
/// constrains the whole spectrum.
pub fn whitening(z: &Tensor) -> Tensor {
    let dims = z.dims();
    let (n, r) = (dims[0] as f64, dims[1]);
    let zc = z - &z.mean([0], true);
    let cov = &zc.t().matmul(&zc) * (1.0 / (n - 1.0).max(1.0));
    // ‖C − I‖² = ‖C‖² − 2 tr C + r.
    let diag = &z.var([0], false) * (n / (n - 1.0).max(1.0));
    let frob = (&cov * &cov).sum_all();
    &(&(&frob - &(&diag.sum_all() * 2.0)) + r as f64) * (1.0 / r as f64)
}

/// [`whitening`] toward given standard deviations: `‖D^{-½} C D^{-½} − I‖²_F
/// / r` with `D = diag(std²)`, so every column keeps the variance asked of
/// it and no two are correlated.
pub fn target_covariance(s: &mut GraphScope, z: &Tensor, std: &[f64]) -> Tensor {
    whitening(&scaled(s, z, std))
}

/// [`target_covariance`] with the covariance pooled within `groups` equal,
/// consecutive blocks of rows: each block is centered on its own mean, so
/// differences between blocks (subjects) do not count as variance.
pub fn grouped_covariance(s: &mut GraphScope, z: &Tensor, std: &[f64], groups: usize) -> Tensor {
    let dims = z.dims();
    let (n, r) = (dims[0], dims[1]);
    let x = group_centered(&scaled(s, z, std), groups).reshape(vec![n as i64, r as i64]);
    let scale = 1.0 / (n - groups).max(1) as f64;
    let cov = &x.t().matmul(&x) * scale;
    let trace = &(&x * &x).sum_all() * scale;
    let frob = (&cov * &cov).sum_all();
    &(&(&frob - &(&trace * 2.0)) + r as f64) * (1.0 / r as f64)
}

/// [`whitening`] of each of `groups` equal, consecutive blocks of rows on
/// its own, averaged: every dimension carries unit variance, uncorrelated,
/// inside every block (dataset).
pub fn domain_whitening(z: &Tensor, groups: usize) -> Tensor {
    let terms: Vec<Tensor> = blocks(z, groups).iter().map(whitening).collect();
    mean_of(&terms)
}

/// A latent divided between blocks: the first `groups · private` columns are
/// private (`private` per block, in block order) and the rest shared. In
/// each block its own private columns and the shared ones are whitened, and
/// the other blocks' private columns are held at zero (mean square); the
/// average over blocks.
pub fn split_whitening(z: &Tensor, groups: usize, private: usize) -> Tensor {
    let r = z.dims()[1];
    let shared = r - groups * private;
    let terms: Vec<Tensor> = blocks(z, groups)
        .iter()
        .enumerate()
        .map(|(g, x)| {
            let own = x.narrow(1, g * private, private);
            let active = rlx_tensor::cat(&[&own, &x.narrow(1, groups * private, shared)], 1);
            let others: Vec<Tensor> = (0..groups)
                .filter(|o| *o != g)
                .map(|o| x.narrow(1, o * private, private))
                .collect();
            let idle = rlx_tensor::cat(&others.iter().collect::<Vec<_>>(), 1);
            &whitening(&active) + &(&idle * &idle).mean_all()
        })
        .collect();
    mean_of(&terms)
}

/// Distance between the first two moments of the first block and each
/// other: `(‖μ_0 − μ_g‖² + ‖C_0 − C_g‖²_F) / r`, averaged (CORAL with means).
pub fn moment_match(z: &Tensor, groups: usize) -> Tensor {
    let r = z.dims()[1] as f64;
    let moments: Vec<(Tensor, Tensor)> = blocks(z, groups)
        .iter()
        .map(|x| {
            let mu = x.mean([0], true);
            let c = x - &mu;
            let n = x.dims()[0] as f64;
            (mu, &c.t().matmul(&c) * (1.0 / (n - 1.0).max(1.0)))
        })
        .collect();
    let (m0, c0) = &moments[0];
    let terms: Vec<Tensor> = moments[1..]
        .iter()
        .map(|(m, c)| {
            let (dm, dc) = (m0 - m, c0 - c);
            &(&(&dm * &dm).sum_all() + &(&dc * &dc).sum_all()) * (1.0 / r)
        })
        .collect();
    mean_of(&terms)
}

/// `groups` equal, consecutive blocks of the rows of `z`.
fn blocks(z: &Tensor, groups: usize) -> Vec<Tensor> {
    let n = z.dims()[0];
    assert!(
        groups > 1 && n.is_multiple_of(groups),
        "{n} rows do not form {groups} groups"
    );
    let m = n / groups;
    (0..groups).map(|g| z.narrow(0, g * m, m)).collect()
}

fn mean_of(terms: &[Tensor]) -> Tensor {
    let mut sum = terms[0].clone();
    for t in &terms[1..] {
        sum = &sum + t;
    }
    &sum * (1.0 / terms.len() as f64)
}

/// `mean_{g,j} (1 − std_g(z_j) / std_j)²`: every block's own standard
/// deviation of every column, from either side.
pub fn group_variance(s: &mut GraphScope, z: &Tensor, std: &[f64], groups: usize) -> Tensor {
    let x = group_centered(&scaled(s, z, std), groups);
    let sd = (&(&x * &x).mean([1], false) + STD_EPS).sqrt();
    let h = 1.0_f64 - &sd;
    (&h * &h).mean_all()
}

/// `z [n, r]` as `[groups, n / groups, r]`, each block minus its mean.
fn group_centered(z: &Tensor, groups: usize) -> Tensor {
    let dims = z.dims();
    let (n, r) = (dims[0], dims[1]);
    assert!(
        groups > 0 && n.is_multiple_of(groups) && n / groups > 1,
        "{n} rows do not form {groups} groups"
    );
    let x = z.reshape(vec![groups as i64, (n / groups) as i64, r as i64]);
    &x - &x.mean([1], true)
}

/// Floor on given columns: `mean_j max(0, 1 − std(z_j) / std_j)²`. With
/// `decorrelate`, plus `Σ_{i≠j} C_ij² / r` of the scaled columns (without it,
/// copies of one column satisfy the floor).
pub fn axis_floor(s: &mut GraphScope, z: &Tensor, std: &[f64], decorrelate: bool) -> Tensor {
    let x = scaled(s, z, std);
    let floor = variance_floor(&x);
    if decorrelate {
        &floor + &off_diagonal(&x)
    } else {
        floor
    }
}

/// `z [n, r]` with column `j` divided by `std[j]`.
fn scaled(s: &mut GraphScope, z: &Tensor, std: &[f64]) -> Tensor {
    let inv: Vec<f64> = std.iter().map(|v| 1.0 / v).collect();
    z * &s.constant_nd(inv, vec![std.len()], DType::F32)
}

/// Mean squared correlation between the columns of `a [n, p]` and
/// `b [n, q]`.
pub fn cross_correlation(a: &Tensor, b: &Tensor) -> Tensor {
    let standard = |x: &Tensor| &(x - &x.mean([0], true)) / &(&x.var([0], true) + STD_EPS).sqrt();
    let n = a.dims()[0] as f64;
    let c = &standard(a).t().matmul(&standard(b)) * (1.0 / n);
    (&c * &c).mean_all()
}

/// Share of the variance of `z [bsz, w, r]` found inside windows:
/// `E ‖z_t − z̄_window‖² / tr Var(z)`, in `[0, 1]`.
pub fn within_window(z: &Tensor) -> Tensor {
    let dims = z.dims();
    let d = z - &z.mean([1], true);
    let num = (&d * &d).sum([2], false).mean_all();
    let flat = z.reshape(vec![(dims[0] * dims[1]) as i64, dims[2] as i64]);
    &num / &(&flat.var([0], false).sum_all() + STD_EPS)
}

/// Newton iterations of [`batch_whiten`].
const WHITEN_ITERS: usize = 12;
/// Shrinkage of the covariance in [`batch_whiten`], relative to its mean
/// variance.
pub const WHITEN_SHRINK: f64 = 1e-2;

/// `(z − μ) C^{-½}` with the batch's own mean and (shrunk) covariance. The
/// inverse square root is the coupled Newton iteration `T = (3I − P Y) / 2`,
/// `Y ← Y T`, `P ← T P` on the trace-normalized covariance, which needs only
/// products (the uncoupled form `P ← (3P − P³ Σ) / 2` diverges from rounding
/// once it has converged).
pub fn batch_whiten(s: &mut GraphScope, z: &Tensor) -> Tensor {
    let dims = z.dims();
    let (n, r) = (dims[0] as f64, dims[1]);
    let eye: Vec<f64> = (0..r * r)
        .map(|i| if i % (r + 1) == 0 { 1.0 } else { 0.0 })
        .collect();
    let eye = s.constant_nd(eye, vec![r, r], DType::F32);
    let zc = z - &z.mean([0], true);
    let c = &zc.t().matmul(&zc) * (1.0 / (n - 1.0).max(1.0));
    let tr = &(&z.var([0], false).sum_all() * (n / (n - 1.0).max(1.0))) + 1e-6_f64;
    let sigma =
        &(&(&c / &tr) + &(&eye * (WHITEN_SHRINK / r as f64))) * (1.0 / (1.0 + WHITEN_SHRINK));
    let (mut y, mut p) = (sigma, eye.clone());
    for _ in 0..WHITEN_ITERS {
        let t = &(&eye * 1.5) - &(&p.matmul(&y) * 0.5);
        y = y.matmul(&t);
        p = t.matmul(&p);
    }
    let scale = (&tr * (1.0 + WHITEN_SHRINK)).sqrt();
    &zc.matmul(&p) / &scale
}

/// The variance-normalized slowness term, Equation (2):
/// `E_t ‖b_{t+1} − b_t‖² / (2 tr Var(b))`.
///
/// `b` is `[bsz, w, k]` — the slow channels of `bsz` windows of `w` frames.
/// The numerator averages over every consecutive pair inside a window; the
/// variance is taken over all `bsz·w` frames. Shrinking `b` cannot reduce the
/// ratio, so the term only asks for slow change.
pub fn slowness(b: &Tensor) -> Tensor {
    let dims = b.dims();
    let (bsz, w, k) = (dims[0], dims[1], dims[2]);
    assert!(w >= 2, "slowness needs windows of at least 2 frames");
    let d = &b.narrow(1, 1, w - 1) - &b.narrow(1, 0, w - 1);
    let num = (&d * &d).sum([2], false).mean_all();
    let flat = b.reshape(vec![(bsz * w) as i64, k as i64]);
    let tr_var = &flat.var([0], false).sum_all() + STD_EPS;
    &num / &(&tr_var * 2.0)
}

/// Temporal straightening curvature, Equation (6):
/// `mean_t (1 − cos(z_{t+1} − z_t, z_{t+2} − z_{t+1}))` over `z [bsz, w, r]`,
/// `w ≥ 3` — the `SG + straightening` baseline (Wang et al., 2026b).
pub fn curvature(z: &Tensor) -> Tensor {
    let w = z.dims()[1];
    assert!(w >= 3, "curvature needs windows of at least 3 frames");
    let v1 = &z.narrow(1, 1, w - 2) - &z.narrow(1, 0, w - 2);
    let v2 = &z.narrow(1, 2, w - 2) - &z.narrow(1, 1, w - 2);
    let dot = (&v1 * &v2).sum([2], false);
    let n1 = (&(&v1 * &v1).sum([2], false) + 1e-8_f64).sqrt();
    let n2 = (&(&v2 * &v2).sum([2], false) + 1e-8_f64).sqrt();
    (1.0_f64 - &(&dot / &(&n1 * &n2))).mean_all()
}

/// Quadrature of the Epps–Pulley integral: knots `t_j` on `[0, 3]`
/// (17 points), trapezoid weights times `2·e^{−t²/2}` (the integrand is even
/// in `t`), and the standard-normal characteristic function `e^{−t²/2}`.
pub struct SigregKnots {
    pub t: Tensor,
    pub weight: Tensor,
    pub phi: Tensor,
}

/// Knot count of [`SigregKnots`].
pub const SIGREG_KNOTS: usize = 17;
/// Upper integration limit of [`SigregKnots`].
pub const SIGREG_T_MAX: f64 = 3.0;

/// `(t_j, w_j, φ(t_j))` of the quadrature, shared with [`reference`](mod@reference).
pub fn sigreg_quadrature() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = SIGREG_KNOTS;
    let h = SIGREG_T_MAX / (n - 1) as f64;
    let t: Vec<f64> = (0..n).map(|j| j as f64 * h).collect();
    let phi: Vec<f64> = t.iter().map(|t| (-t * t / 2.0).exp()).collect();
    let w: Vec<f64> = (0..n)
        .map(|j| {
            let trap = if j == 0 || j == n - 1 { h / 2.0 } else { h };
            2.0 * trap * phi[j]
        })
        .collect();
    (t, w, phi)
}

impl SigregKnots {
    pub fn new(s: &mut GraphScope) -> Self {
        Self::for_shape(s, Shape::Gaussian)
    }

    /// Knots whose target characteristic function is `shape`'s (same
    /// quadrature points and weights).
    pub fn for_shape(s: &mut GraphScope, shape: Shape) -> Self {
        let (t, w, _) = sigreg_quadrature();
        let phi: Vec<f64> = t.iter().map(|t| shape.cf(*t)).collect();
        let n = t.len();
        Self {
            t: s.constant_nd(t, vec![n], DType::F32),
            weight: s.constant_nd(w, vec![n], DType::F32),
            phi: s.constant_nd(phi, vec![n], DType::F32),
        }
    }
}

/// Target distribution of a sliced shape regularizer: all have mean 0 and
/// variance 1, and are symmetric, so their characteristic functions are
/// real.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Shape {
    /// `N(0, 1)`: `e^{−t²/2}` (SIGReg / LeJEPA).
    Gaussian,
    /// Uniform on `[−√3, √3]`: `sin(√3 t) / (√3 t)`.
    Uniform,
    /// Laplace with scale `1/√2` (heavy tails): `1 / (1 + t²/2)`.
    Laplace,
    /// Equal mixture of `N(±0.9, 0.436²)` (two clusters):
    /// `cos(0.9 t) · e^{−0.095 t²}`.
    Bimodal,
}

impl Shape {
    pub const ALL: [Shape; 4] = [
        Shape::Gaussian,
        Shape::Uniform,
        Shape::Laplace,
        Shape::Bimodal,
    ];

    /// Characteristic function at `t`.
    pub fn cf(self, t: f64) -> f64 {
        match self {
            Shape::Gaussian => (-t * t / 2.0).exp(),
            Shape::Uniform => {
                let a = 3f64.sqrt() * t;
                if a.abs() < 1e-8 { 1.0 } else { a.sin() / a }
            }
            Shape::Laplace => 1.0 / (1.0 + t * t / 2.0),
            Shape::Bimodal => {
                let (m, s) = (0.9, (1.0f64 - 0.81).sqrt());
                (m * t).cos() * (-s * s * t * t / 2.0).exp()
            }
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Shape::Gaussian => "Gaussian",
            Shape::Uniform => "uniform",
            Shape::Laplace => "Laplace",
            Shape::Bimodal => "bimodal",
        }
    }
}

/// Epps–Pulley statistic `Σ_j w_j |φ̂(t_j) − φ(t_j)|²` from the empirical
/// characteristic function over axis 0 of `p [n, …]`; returns `p`'s shape
/// with axis 0 reduced.
fn epps_pulley(p: &Tensor, knots: &SigregKnots) -> Tensor {
    let rank = p.rank();
    let arg = &p.unsqueeze(rank) * &knots.t; // [n, …, T]
    let c = &arg.cos().mean([0], false) - &knots.phi;
    let sn = arg.sin().mean([0], false);
    let err = &(&c * &c) + &(&sn * &sn);
    (&err * &knots.weight).sum([rank - 1], false)
}

/// SIGReg (Balestriero & LeCun, 2025): mean over the `k` columns of
/// `p [n, k]` — latents projected on random unit directions — of the
/// Epps–Pulley distance between each column and `N(0, 1)`, with statistics
/// pooled over all `n` rows. Not multiplied by `n`: the weight is tuned.
pub fn sigreg(p: &Tensor, knots: &SigregKnots) -> Tensor {
    epps_pulley(p, knots).mean_all()
}

/// [`sigreg`] with per-frame statistics: `p [b, w, k]`, the characteristic
/// function taken over the batch axis separately for each frame (LeWM).
pub fn sigreg_frames(p: &Tensor, knots: &SigregKnots) -> Tensor {
    epps_pulley(p, knots).mean_all()
}

/// Host f64 implementations of the same formulas, row-major.
pub mod reference {
    use super::STD_EPS;

    fn col_std(x: &[f64], n: usize, k: usize) -> Vec<f64> {
        (0..k)
            .map(|j| {
                let m = (0..n).map(|i| x[i * k + j]).sum::<f64>() / n as f64;
                let v = (0..n).map(|i| (x[i * k + j] - m).powi(2)).sum::<f64>() / n as f64;
                (v + STD_EPS).sqrt()
            })
            .collect()
    }

    /// [`super::variance_floor`].
    pub fn variance_floor(p: &[f64], n: usize, k: usize) -> f64 {
        col_std(p, n, k)
            .iter()
            .map(|s| (1.0 - s).max(0.0).powi(2))
            .sum::<f64>()
            / k as f64
    }

    /// [`super::svreg`] with `dirs [r, k]`.
    pub fn svreg(z: &[f64], n: usize, r: usize, dirs: &[f64], k: usize) -> f64 {
        let mut p = vec![0.0; n * k];
        for i in 0..n {
            for j in 0..k {
                p[i * k + j] = (0..r).map(|a| z[i * r + a] * dirs[a * k + j]).sum();
            }
        }
        variance_floor(&p, n, k)
    }

    /// [`super::svreg_two_sided`] with `dirs [r, k]`.
    pub fn svreg_two_sided(z: &[f64], n: usize, r: usize, dirs: &[f64], k: usize) -> f64 {
        let mut p = vec![0.0; n * k];
        for i in 0..n {
            for j in 0..k {
                p[i * k + j] = (0..r).map(|a| z[i * r + a] * dirs[a * k + j]).sum();
            }
        }
        col_std(&p, n, k)
            .iter()
            .map(|s| (1.0 - s).powi(2))
            .sum::<f64>()
            / k as f64
    }

    /// [`super::whitening`].
    pub fn whitening(z: &[f64], n: usize, r: usize) -> f64 {
        let mean: Vec<f64> = (0..r)
            .map(|j| (0..n).map(|i| z[i * r + j]).sum::<f64>() / n as f64)
            .collect();
        let mut sum = 0.0;
        for a in 0..r {
            for b in 0..r {
                let c: f64 = (0..n)
                    .map(|i| (z[i * r + a] - mean[a]) * (z[i * r + b] - mean[b]))
                    .sum::<f64>()
                    / (n as f64 - 1.0);
                let target = if a == b { 1.0 } else { 0.0 };
                sum += (c - target).powi(2);
            }
        }
        sum / r as f64
    }

    /// [`super::target_covariance`].
    pub fn target_covariance(z: &[f64], n: usize, std: &[f64]) -> f64 {
        let r = std.len();
        let x: Vec<f64> = z.iter().enumerate().map(|(i, v)| v / std[i % r]).collect();
        whitening(&x, n, r)
    }

    /// [`super::domain_whitening`].
    pub fn domain_whitening(z: &[f64], n: usize, r: usize, groups: usize) -> f64 {
        let m = n / groups;
        let each = z.chunks(m * r).map(|b| whitening(b, m, r));
        each.sum::<f64>() / groups as f64
    }

    /// [`super::split_whitening`].
    pub fn split_whitening(z: &[f64], n: usize, r: usize, groups: usize, private: usize) -> f64 {
        let m = n / groups;
        let mut sum = 0.0;
        for (g, block) in z.chunks(m * r).enumerate() {
            let on = |j: usize| j >= groups * private || j / private == g;
            let pick = |want: bool| -> Vec<f64> {
                let keep = |(i, v): (usize, &f64)| (on(i % r) == want).then_some(*v);
                block.iter().enumerate().filter_map(keep).collect()
            };
            let (active, idle) = (pick(true), pick(false));
            sum += whitening(&active, m, active.len() / m);
            sum += idle.iter().map(|v| v * v).sum::<f64>() / idle.len() as f64;
        }
        sum / groups as f64
    }

    /// [`super::moment_match`].
    pub fn moment_match(z: &[f64], n: usize, r: usize, groups: usize) -> f64 {
        let m = n / groups;
        let moments: Vec<(Vec<f64>, Vec<f64>)> = z
            .chunks(m * r)
            .map(|b| {
                let mu: Vec<f64> = (0..r)
                    .map(|j| (0..m).map(|i| b[i * r + j]).sum::<f64>() / m as f64)
                    .collect();
                let mut c = vec![0.0; r * r];
                for row in b.chunks(r) {
                    for a in 0..r {
                        for k in 0..r {
                            c[a * r + k] += (row[a] - mu[a]) * (row[k] - mu[k]) / (m as f64 - 1.0);
                        }
                    }
                }
                (mu, c)
            })
            .collect();
        let d =
            |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum() };
        let (m0, c0) = &moments[0];
        let each = moments[1..].iter().map(|(m, c)| d(m0, m) + d(c0, c));
        each.sum::<f64>() / r as f64 / (groups - 1) as f64
    }

    fn group_centered(z: &[f64], n: usize, std: &[f64], groups: usize) -> Vec<f64> {
        let (r, m) = (std.len(), n / groups);
        let mut x: Vec<f64> = z.iter().enumerate().map(|(i, v)| v / std[i % r]).collect();
        for block in x.chunks_mut(m * r) {
            for j in 0..r {
                let mean = (0..m).map(|i| block[i * r + j]).sum::<f64>() / m as f64;
                (0..m).for_each(|i| block[i * r + j] -= mean);
            }
        }
        x
    }

    /// [`super::grouped_covariance`].
    pub fn grouped_covariance(z: &[f64], n: usize, std: &[f64], groups: usize) -> f64 {
        let r = std.len();
        let x = group_centered(z, n, std, groups);
        let mut sum = 0.0;
        for a in 0..r {
            for b in 0..r {
                let c =
                    (0..n).map(|i| x[i * r + a] * x[i * r + b]).sum::<f64>() / (n - groups) as f64;
                sum += (c - if a == b { 1.0 } else { 0.0 }).powi(2);
            }
        }
        sum / r as f64
    }

    /// [`super::group_variance`].
    pub fn group_variance(z: &[f64], n: usize, std: &[f64], groups: usize) -> f64 {
        let (r, m) = (std.len(), n / groups);
        let x = group_centered(z, n, std, groups);
        let mut sum = 0.0;
        for block in x.chunks(m * r) {
            for j in 0..r {
                let v = (0..m).map(|i| block[i * r + j].powi(2)).sum::<f64>() / m as f64;
                sum += (1.0 - (v + STD_EPS).sqrt()).powi(2);
            }
        }
        sum / (groups * r) as f64
    }

    /// [`super::axis_floor`].
    pub fn axis_floor(z: &[f64], n: usize, std: &[f64], decorrelate: bool) -> f64 {
        let r = std.len();
        let x: Vec<f64> = z.iter().enumerate().map(|(i, v)| v / std[i % r]).collect();
        let floor = variance_floor(&x, n, r);
        if !decorrelate {
            return floor;
        }
        let m: Vec<f64> = (0..r)
            .map(|j| (0..n).map(|i| x[i * r + j]).sum::<f64>() / n as f64)
            .collect();
        let mut off = 0.0;
        for a in 0..r {
            for b in (0..r).filter(|b| *b != a) {
                let c: f64 = (0..n)
                    .map(|i| (x[i * r + a] - m[a]) * (x[i * r + b] - m[b]))
                    .sum::<f64>()
                    / (n as f64 - 1.0);
                off += c * c;
            }
        }
        floor + off / r as f64
    }

    /// [`super::cross_correlation`] with `a [n, p]`, `b [n, q]`.
    pub fn cross_correlation(a: &[f64], p: usize, b: &[f64], q: usize, n: usize) -> f64 {
        let mean =
            |x: &[f64], k: usize, j: usize| (0..n).map(|i| x[i * k + j]).sum::<f64>() / n as f64;
        let (sa, sb) = (col_std(a, n, p), col_std(b, n, q));
        let mut acc = 0.0;
        for j in 0..p {
            for l in 0..q {
                let (ma, mb) = (mean(a, p, j), mean(b, q, l));
                let c = (0..n)
                    .map(|i| (a[i * p + j] - ma) * (b[i * q + l] - mb))
                    .sum::<f64>()
                    / n as f64;
                acc += (c / (sa[j] * sb[l])).powi(2);
            }
        }
        acc / (p * q) as f64
    }

    /// [`super::within_window`] with `z [bsz, w, r]`.
    pub fn within_window(z: &[f64], bsz: usize, w: usize, r: usize) -> f64 {
        let n = bsz * w;
        let (mut num, mut tr) = (0.0, 0.0);
        for j in 0..r {
            let m = (0..n).map(|i| z[i * r + j]).sum::<f64>() / n as f64;
            tr += (0..n).map(|i| (z[i * r + j] - m).powi(2)).sum::<f64>() / n as f64;
            for b in 0..bsz {
                let mw = (0..w).map(|t| z[(b * w + t) * r + j]).sum::<f64>() / w as f64;
                num += (0..w)
                    .map(|t| (z[(b * w + t) * r + j] - mw).powi(2))
                    .sum::<f64>();
            }
        }
        num / n as f64 / (tr + STD_EPS)
    }

    /// `(μ, C^{-½})` of `z [n, r]` with the covariance shrunk as in
    /// [`super::batch_whiten`], iterated to convergence.
    pub fn whitening_map(z: &[f64], n: usize, r: usize) -> (Vec<f64>, Vec<f64>) {
        let mu: Vec<f64> = (0..r)
            .map(|j| (0..n).map(|i| z[i * r + j]).sum::<f64>() / n as f64)
            .collect();
        let mut c = vec![0.0; r * r];
        for row in z.chunks(r) {
            for a in 0..r {
                for b in 0..r {
                    c[a * r + b] += (row[a] - mu[a]) * (row[b] - mu[b]) / (n as f64 - 1.0);
                }
            }
        }
        let tr = (0..r).map(|a| c[a * r + a]).sum::<f64>() + 1e-6;
        for a in 0..r {
            c[a * r + a] += super::WHITEN_SHRINK * tr / r as f64;
        }
        let scale = tr * (1.0 + super::WHITEN_SHRINK);
        c.iter_mut().for_each(|v| *v /= scale);
        let mul = |x: &[f64], y: &[f64]| -> Vec<f64> {
            let mut o = vec![0.0; r * r];
            for i in 0..r {
                for k in 0..r {
                    for j in 0..r {
                        o[i * r + j] += x[i * r + k] * y[k * r + j];
                    }
                }
            }
            o
        };
        let mut p: Vec<f64> = (0..r * r)
            .map(|i| if i % (r + 1) == 0 { 1.0 } else { 0.0 })
            .collect();
        let eye = p.clone();
        let mut y = c;
        for _ in 0..40 {
            let t: Vec<f64> = mul(&p, &y)
                .iter()
                .zip(&eye)
                .map(|(a, e)| 1.5 * e - 0.5 * a)
                .collect();
            y = mul(&y, &t);
            p = mul(&t, &p);
        }
        p.iter_mut().for_each(|v| *v /= scale.sqrt());
        (mu, p)
    }

    /// [`super::sigreg`] against `shape`'s characteristic function.
    pub fn sigreg_shape(p: &[f64], n: usize, k: usize, shape: super::Shape) -> f64 {
        let (t, w, _) = super::sigreg_quadrature();
        let mut acc = 0.0;
        for j in 0..k {
            for q in 0..t.len() {
                let (mut c, mut sn) = (0.0, 0.0);
                for i in 0..n {
                    c += (t[q] * p[i * k + j]).cos();
                    sn += (t[q] * p[i * k + j]).sin();
                }
                let (c, sn) = (c / n as f64 - shape.cf(t[q]), sn / n as f64);
                acc += w[q] * (c * c + sn * sn);
            }
        }
        acc / k as f64
    }

    /// [`super::vicreg`].
    pub fn vicreg(z: &[f64], n: usize, r: usize) -> f64 {
        let s = col_std(z, n, r);
        let var_term = s.iter().map(|s| (1.0 - s).max(0.0)).sum::<f64>() / r as f64;
        let mean: Vec<f64> = (0..r)
            .map(|j| (0..n).map(|i| z[i * r + j]).sum::<f64>() / n as f64)
            .collect();
        let mut off = 0.0;
        for a in 0..r {
            for b in 0..r {
                if a != b {
                    let c = (0..n)
                        .map(|i| (z[i * r + a] - mean[a]) * (z[i * r + b] - mean[b]))
                        .sum::<f64>()
                        / (n as f64 - 1.0);
                    off += c * c;
                }
            }
        }
        var_term + off / r as f64
    }

    /// [`super::slowness`] with `b [bsz, w, k]`.
    pub fn slowness(b: &[f64], bsz: usize, w: usize, k: usize) -> f64 {
        let at = |i: usize, t: usize, j: usize| b[(i * w + t) * k + j];
        let mut num = 0.0;
        for i in 0..bsz {
            for t in 0..w - 1 {
                num += (0..k)
                    .map(|j| (at(i, t + 1, j) - at(i, t, j)).powi(2))
                    .sum::<f64>();
            }
        }
        num /= (bsz * (w - 1)) as f64;
        let n = bsz * w;
        let tr: f64 = (0..k)
            .map(|j| {
                let m = (0..n).map(|f| b[f * k + j]).sum::<f64>() / n as f64;
                (0..n).map(|f| (b[f * k + j] - m).powi(2)).sum::<f64>() / n as f64
            })
            .sum();
        num / (2.0 * (tr + STD_EPS))
    }

    /// [`super::curvature`] with `z [bsz, w, r]`.
    pub fn curvature(z: &[f64], bsz: usize, w: usize, r: usize) -> f64 {
        let at = |i: usize, t: usize, j: usize| z[(i * w + t) * r + j];
        let mut acc = 0.0;
        for i in 0..bsz {
            for t in 0..w - 2 {
                let v1: Vec<f64> = (0..r).map(|j| at(i, t + 1, j) - at(i, t, j)).collect();
                let v2: Vec<f64> = (0..r).map(|j| at(i, t + 2, j) - at(i, t + 1, j)).collect();
                let dot: f64 = v1.iter().zip(&v2).map(|(a, b)| a * b).sum();
                let n1 = (v1.iter().map(|a| a * a).sum::<f64>() + 1e-8_f64).sqrt();
                let n2 = (v2.iter().map(|a| a * a).sum::<f64>() + 1e-8_f64).sqrt();
                acc += 1.0 - dot / (n1 * n2);
            }
        }
        acc / (bsz * (w - 2)) as f64
    }
    /// [`super::sigreg`] on `p [n, k]`.
    pub fn sigreg(p: &[f64], n: usize, k: usize) -> f64 {
        let (t, w, phi) = super::sigreg_quadrature();
        let mut acc = 0.0;
        for j in 0..k {
            for q in 0..t.len() {
                let (mut c, mut sn) = (0.0, 0.0);
                for i in 0..n {
                    c += (t[q] * p[i * k + j]).cos();
                    sn += (t[q] * p[i * k + j]).sin();
                }
                let (c, sn) = (c / n as f64 - phi[q], sn / n as f64);
                acc += w[q] * (c * c + sn * sn);
            }
        }
        acc / k as f64
    }
}
