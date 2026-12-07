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

//! Small dense robust least squares (Levenberg-Marquardt with IRLS weights
//! and central-difference Jacobians) for the front end's few-parameter
//! problems, mirroring `scipy.optimize.least_squares` losses.

use nalgebra::{DMatrix, DVector, SMatrix, SVector};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Loss {
    Linear,
    SoftL1,
    Cauchy,
    Huber,
}

#[derive(Debug, Clone, Copy)]
pub struct LsqOptions {
    pub loss: Loss,
    pub f_scale: f64,
    pub max_iterations: usize,
    pub ftol: f64,
    pub xtol: f64,
}

impl Default for LsqOptions {
    fn default() -> Self {
        Self {
            loss: Loss::Linear,
            f_scale: 1.0,
            max_iterations: 50,
            ftol: 1e-8,
            xtol: 1e-8,
        }
    }
}

/// `rho(z)` and `rho'(z)` of scipy's losses, `z = (r / f_scale)^2`.
fn robust(loss: Loss, z: f64) -> (f64, f64) {
    match loss {
        Loss::Linear => (z, 1.0),
        Loss::SoftL1 => (2.0 * ((1.0 + z).sqrt() - 1.0), 1.0 / (1.0 + z).sqrt()),
        Loss::Cauchy => (z.ln_1p(), 1.0 / (1.0 + z)),
        Loss::Huber if z <= 1.0 => (z, 1.0),
        Loss::Huber => (2.0 * z.sqrt() - 1.0, 1.0 / z.sqrt()),
    }
}

/// Minimizes `sum f^2 rho((r_i(x) / f)^2)` for `r = f(x)`; returns the solution.
pub fn least_squares<const N: usize>(
    f: impl Fn(&SVector<f64, N>) -> DVector<f64>,
    x0: SVector<f64, N>,
    opt: &LsqOptions,
) -> SVector<f64, N> {
    let f2 = opt.f_scale * opt.f_scale;
    let cost = |r: &DVector<f64>| {
        0.5 * r
            .iter()
            .map(|v| f2 * robust(opt.loss, v * v / f2).0)
            .sum::<f64>()
    };
    let jac = |x: &SVector<f64, N>, rows: usize| {
        let mut j = DMatrix::<f64>::zeros(rows, N);
        for k in 0..N {
            let h = 1e-6 * x[k].abs().max(1.0);
            let mut xp = *x;
            let mut xm = *x;
            xp[k] += h;
            xm[k] -= h;
            j.set_column(k, &((f(&xp) - f(&xm)) / (2.0 * h)));
        }
        j
    };

    let mut x = x0;
    let mut r = f(&x);
    let mut c = cost(&r);
    let mut lambda = 1e-3;
    let mut it = 0;
    while it < opt.max_iterations {
        let j = jac(&x, r.len());
        let w = DVector::from_iterator(r.len(), r.iter().map(|v| robust(opt.loss, v * v / f2).1));
        let jw = DMatrix::from_fn(j.nrows(), N, |i, k| j[(i, k)] * w[i]);
        let h: SMatrix<f64, N, N> = (jw.transpose() * &j).fixed_view::<N, N>(0, 0).into();
        let g: SVector<f64, N> = (j.transpose() * r.component_mul(&w))
            .fixed_rows::<N>(0)
            .into();
        let mut accepted = false;
        let mut attempt = 0;
        while attempt < 10 && !accepted {
            attempt += 1;
            let mut hd = h;
            for i in 0..N {
                hd[(i, i)] += lambda * h[(i, i)].max(1e-12);
            }
            let dx = match ldlt_solve(&hd, &g) {
                Some(d) => -d,
                None => {
                    lambda *= 10.0;
                    continue;
                }
            };
            if !dx.iter().all(|v| v.is_finite()) {
                lambda *= 10.0;
                continue;
            }
            let xn = x + dx;
            let rn = f(&xn);
            let cn = cost(&rn);
            if cn.is_finite() && cn < c {
                let small_step = dx.norm() < opt.xtol * (opt.xtol + x.norm());
                let small_cost = c - cn < opt.ftol * c;
                x = xn;
                r = rn;
                c = cn;
                lambda = (lambda / 10.0).max(1e-12);
                accepted = true;
                if small_step || small_cost {
                    it = opt.max_iterations;
                }
            } else {
                lambda *= 10.0;
            }
        }
        if !accepted {
            break;
        }
        it += 1;
    }
    x
}

/// Solves `A x = b` for symmetric positive semi-definite `A` (Cholesky, else LU).
pub fn ldlt_solve<const N: usize>(
    a: &SMatrix<f64, N, N>,
    b: &SVector<f64, N>,
) -> Option<SVector<f64, N>> {
    let ad = DMatrix::from_fn(N, N, |i, j| a[(i, j)]);
    let bd = DVector::from_fn(N, |i, _| b[i]);
    let x = match ad.clone().cholesky() {
        Some(ch) => ch.solve(&bd),
        None => ad.lu().solve(&bd)?,
    };
    Some(SVector::<f64, N>::from_fn(|i, _| x[i]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fits_a_line_robustly() {
        // y = 2 x + 1 with one gross outlier.
        let xs: Vec<f64> = (0..20).map(|i| i as f64).collect();
        let mut ys: Vec<f64> = xs.iter().map(|x| 2.0 * x + 1.0).collect();
        ys[7] += 50.0;
        let opt = LsqOptions {
            loss: Loss::Cauchy,
            ..Default::default()
        };
        let sol = least_squares::<2>(
            |p| {
                DVector::from_iterator(
                    xs.len(),
                    xs.iter().zip(&ys).map(|(x, y)| p[0] * x + p[1] - y),
                )
            },
            SVector::<f64, 2>::zeros(),
            &opt,
        );
        assert!(
            (sol[0] - 2.0).abs() < 1e-2 && (sol[1] - 1.0).abs() < 0.2,
            "{sol:?}"
        );
    }
}
