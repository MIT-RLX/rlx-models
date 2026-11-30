//! Each objective term as a graph == its f64 host reference, and its autodiff
//! gradient == central finite differences of the reference.

use rlx_svreg::{Rng, loss};
use rlx_tensor::{DType, Device, Func, GraphScope, Shape, Tensor};

const N: usize = 24;
const R: usize = 5;
const K: usize = 7;

fn data(seed: u64, n: usize, scale: f64) -> Vec<f64> {
    let mut rng = Rng::new(seed);
    // Mixed scales so some directions sit under the floor and some above it.
    (0..n)
        .map(|i| rng.normal() * scale * (0.3 + (i % R) as f64 * 0.35))
        .collect()
}

fn f32s(x: &[f64]) -> Vec<f32> {
    x.iter().map(|v| *v as f32).collect()
}

/// `term` evaluated in a graph with `z` as a parameter: (value, d/dz).
fn value_and_grad(
    dims: Vec<usize>,
    z: &[f64],
    extra: Option<(&str, Vec<usize>, Vec<f32>)>,
    term: impl Fn(&mut GraphScope, &Tensor, Option<&Tensor>) -> Tensor + 'static,
) -> (f64, Vec<f64>) {
    let extra_spec = extra.as_ref().map(|(n, d, _)| (n.to_string(), d.clone()));
    let f = Func::new("term", move |s| {
        let z = s.param("z", Shape::new(&dims, DType::F32));
        let e = extra_spec
            .as_ref()
            .map(|(n, d)| s.input(n.clone(), Shape::new(d, DType::F32)));
        term(s, &z, e.as_ref())
    })
    .with_param("z", f32s(z));
    let feed: Vec<(&str, &[f32])> = extra
        .as_ref()
        .map(|(n, _, v)| (*n, v.as_slice()))
        .into_iter()
        .collect();
    let out = f.value_and_grad(&["z"]).run_on(Device::Cpu, &feed);
    (
        f64::from(out[0][0]),
        out[1].iter().map(|v| f64::from(*v)).collect(),
    )
}

fn fd_grad(z: &[f64], f: impl Fn(&[f64]) -> f64) -> Vec<f64> {
    let h = 1e-5;
    (0..z.len())
        .map(|i| {
            let mut p = z.to_vec();
            let mut m = z.to_vec();
            p[i] += h;
            m[i] -= h;
            (f(&p) - f(&m)) / (2.0 * h)
        })
        .collect()
}

fn assert_close(what: &str, got: f64, want: f64, tol: f64) {
    assert!(
        (got - want).abs() <= tol * (1.0 + want.abs()),
        "{what}: graph {got:.7} vs reference {want:.7}"
    );
}

fn assert_grad(what: &str, got: &[f64], want: &[f64]) {
    let scale = want.iter().map(|v| v.abs()).fold(0.0, f64::max).max(1e-6);
    let err = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(
        err <= 2e-3 * scale + 1e-5,
        "{what}: max |autodiff − FD| = {err:.3e} (grad scale {scale:.3e})"
    );
}

#[test]
fn svreg_matches_reference() {
    let z = data(1, N * R, 1.0);
    let mut rng = Rng::new(9);
    let dirs32 = rng.sphere_columns(R, K);
    let dirs: Vec<f64> = dirs32.iter().map(|v| f64::from(*v)).collect();
    let (v, g) = value_and_grad(
        vec![N, R],
        &z,
        Some(("dirs", vec![R, K], dirs32.clone())),
        |_, z, d| loss::svreg(z, d.unwrap()),
    );
    let reference = |z: &[f64]| loss::reference::svreg(z, N, R, &dirs, K);
    let want = reference(&z);
    assert!(want > 1e-3, "test data never hits the floor");
    assert_close("svreg", v, want, 1e-5);
    assert_grad("svreg grad", &g, &fd_grad(&z, reference));
}

#[test]
fn svreg_is_zero_above_the_floor() {
    // Independent columns with std ≥ 1.8: every unit direction clears the floor.
    let z: Vec<f64> = data(2, N * R, 6.0);
    let dirs = Rng::new(3).sphere_columns(R, K);
    let (v, _) = value_and_grad(
        vec![N, R],
        &z,
        Some(("dirs", vec![R, K], dirs)),
        |_, z, d| loss::svreg(z, d.unwrap()),
    );
    assert!(v.abs() < 1e-6, "loss {v} for a latent wider than the floor");
}

#[test]
fn two_sided_svreg_matches_reference_and_penalizes_wide_slices() {
    let z = data(11, N * R, 1.0);
    let mut rng = Rng::new(9);
    let dirs32 = rng.sphere_columns(R, K);
    let dirs: Vec<f64> = dirs32.iter().map(|v| f64::from(*v)).collect();
    let (v, g) = value_and_grad(
        vec![N, R],
        &z,
        Some(("dirs", vec![R, K], dirs32.clone())),
        |_, z, d| loss::svreg_two_sided(z, d.unwrap()),
    );
    let reference = |z: &[f64]| loss::reference::svreg_two_sided(z, N, R, &dirs, K);
    assert_close("two-sided svreg", v, reference(&z), 1e-5);
    assert_grad("two-sided svreg grad", &g, &fd_grad(&z, reference));
    // A latent wider than 1 everywhere: the one-sided floor is zero, the
    // two-sided term is not.
    let wide = data(2, N * R, 6.0);
    let one = loss::reference::svreg(&wide, N, R, &dirs, K);
    let two = loss::reference::svreg_two_sided(&wide, N, R, &dirs, K);
    assert!(one < 1e-9 && two > 1.0, "one-sided {one}, two-sided {two}");
}

#[test]
fn whitening_matches_reference_and_is_zero_when_white() {
    let z = data(12, N * R, 1.0);
    let (v, g) = value_and_grad(vec![N, R], &z, None, |_, z, _| loss::whitening(z));
    let reference = |z: &[f64]| loss::reference::whitening(z, N, R);
    assert_close("whitening", v, reference(&z), 1e-5);
    assert_grad("whitening grad", &g, &fd_grad(&z, reference));
    // A latent with identity covariance scores ~0; one direction of variance
    // R (all slices still ≈ 1 in spread) scores far above it.
    let n = 4000;
    let mut rng = Rng::new(3);
    let white: Vec<f64> = (0..n * R).map(|_| rng.normal()).collect();
    let one: Vec<f64> = (0..n)
        .flat_map(|_| {
            let a = rng.normal() * (R as f64).sqrt();
            (0..R).map(move |j| if j == 0 { a } else { 0.0 })
        })
        .collect();
    let (w, o) = (
        loss::reference::whitening(&white, n, R),
        loss::reference::whitening(&one, n, R),
    );
    assert!(w < 0.01, "white latent scores {w}");
    assert!(o > 1.0, "one-direction latent scores {o}");
}

#[test]
fn sliced_shapes_match_reference_and_recognize_their_samples() {
    use rlx_svreg::loss::Shape;
    let z = data(13, N * K, 1.0);
    for shape in Shape::ALL {
        let (v, g) = value_and_grad(vec![N, K], &z, None, move |s, z, _| {
            let knots = loss::SigregKnots::for_shape(s, shape);
            loss::sigreg(z, &knots)
        });
        let reference = |z: &[f64]| loss::reference::sigreg_shape(z, N, K, shape);
        assert_close(shape.name(), v, reference(&z), 1e-4);
        assert_grad(shape.name(), &g, &fd_grad(&z, reference));
    }
    // 20 000 samples of each shape: smallest statistic under its own target.
    let n = 20_000;
    let mut rng = Rng::new(17);
    let draw = |shape: Shape, rng: &mut Rng| -> Vec<f64> {
        (0..n)
            .map(|_| match shape {
                Shape::Gaussian => rng.normal(),
                Shape::Uniform => (rng.uniform() - 0.5) * 2.0 * 3f64.sqrt(),
                Shape::Laplace => {
                    let u = rng.uniform() - 0.5;
                    -u.signum() * (1.0 - 2.0 * u.abs()).max(1e-12).ln() / 2f64.sqrt()
                }
                Shape::Bimodal => {
                    let side = if rng.uniform() < 0.5 { -0.9 } else { 0.9 };
                    side + (1.0f64 - 0.81).sqrt() * rng.normal()
                }
            })
            .collect()
    };
    for truth in Shape::ALL {
        let x = draw(truth, &mut rng);
        let own = loss::reference::sigreg_shape(&x, n, 1, truth);
        for other in Shape::ALL {
            if other != truth {
                let d = loss::reference::sigreg_shape(&x, n, 1, other);
                assert!(
                    own < d,
                    "{} samples: own {own:.2e} vs {} {d:.2e}",
                    truth.name(),
                    other.name()
                );
            }
        }
        assert!(
            own < 1e-3,
            "{} samples score {own:.2e} under their own target",
            truth.name()
        );
    }
}

#[test]
fn axis_floor_matches_reference() {
    let z = data(4, N * R, 1.0);
    let (v, g) = value_and_grad(vec![N, R], &z, None, |_, z, _| loss::variance_floor(z));
    let reference = |z: &[f64]| loss::reference::variance_floor(z, N, R);
    assert_close("floor", v, reference(&z), 1e-5);
    assert_grad("floor grad", &g, &fd_grad(&z, reference));
}

#[test]
fn vicreg_matches_reference() {
    let z = data(5, N * R, 1.0);
    let (v, g) = value_and_grad(vec![N, R], &z, None, |_, z, _| loss::vicreg(z));
    let reference = |z: &[f64]| loss::reference::vicreg(z, N, R);
    assert_close("vicreg", v, reference(&z), 1e-5);
    assert_grad("vicreg grad", &g, &fd_grad(&z, reference));
}

#[test]
fn slowness_matches_reference() {
    let (b, w, k) = (4, 5, 3);
    let z = data(6, b * w * k, 1.0);
    let (v, g) = value_and_grad(vec![b, w, k], &z, None, |_, z, _| loss::slowness(z));
    let reference = |z: &[f64]| loss::reference::slowness(z, b, w, k);
    assert_close("slowness", v, reference(&z), 1e-5);
    assert_grad("slowness grad", &g, &fd_grad(&z, reference));
    // Scale invariance: shrinking the channels cannot lower the term.
    let half: Vec<f64> = z.iter().map(|v| v * 0.5).collect();
    assert_close("slowness(z/2)", reference(&half), reference(&z), 1e-3);
}

#[test]
fn curvature_matches_reference() {
    let (b, w, r) = (3, 6, 4);
    let z = data(7, b * w * r, 1.0);
    let (v, g) = value_and_grad(vec![b, w, r], &z, None, |_, z, _| loss::curvature(z));
    let reference = |z: &[f64]| loss::reference::curvature(z, b, w, r);
    assert_close("curvature", v, reference(&z), 1e-5);
    assert_grad("curvature grad", &g, &fd_grad(&z, reference));
}

#[test]
fn slowness_on_narrowed_channels() {
    // The training graph slices windows with `narrow`; make sure a narrowed
    // slowness term on the last channels equals the reference on those channels.
    let (b, w, r, k) = (2, 4, 6, 2);
    let z = data(8, b * w * r, 1.0);
    let (v, _) = value_and_grad(vec![b, w, r], &z, None, move |_, z, _| {
        loss::slowness(&z.narrow(2, r - k, k))
    });
    let tail: Vec<f64> = z
        .chunks(r)
        .flat_map(|row| row[r - k..].iter().copied())
        .collect();
    assert_close(
        "slowness(last channels)",
        v,
        loss::reference::slowness(&tail, b, w, k),
        1e-5,
    );
}

#[test]
fn sigreg_matches_reference() {
    let z = data(9, N * K, 1.0);
    let (v, g) = value_and_grad(vec![N, K], &z, None, |s, p, _| {
        let knots = loss::SigregKnots::new(s);
        loss::sigreg(p, &knots)
    });
    let reference = |z: &[f64]| loss::reference::sigreg(z, N, K);
    assert_close("sigreg", v, reference(&z), 1e-4);
    assert_grad("sigreg grad", &g, &fd_grad(&z, reference));
}

#[test]
fn sigreg_is_small_for_gaussian_and_large_for_collapsed() {
    let n = 2000;
    let mut rng = Rng::new(4);
    let gauss: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
    let narrow: Vec<f64> = gauss.iter().map(|v| 0.1 * v).collect();
    let (g, c) = (
        loss::reference::sigreg(&gauss, n, 1),
        loss::reference::sigreg(&narrow, n, 1),
    );
    assert!(
        g < 0.01 && c > 20.0 * g,
        "Gaussian {g:.4}, collapsed {c:.4}"
    );
}

fn target_stds() -> Vec<f64> {
    (0..R).map(|j| 1.5 - 0.2 * j as f64).collect()
}

#[test]
fn variance_targets_match_reference() {
    let z = data(21, N * R, 1.0);
    let std = target_stds();
    let sd = std.clone();
    let (v, g) = value_and_grad(vec![N, R], &z, None, move |s, z, _| {
        loss::target_covariance(s, z, &sd)
    });
    let reference = |z: &[f64]| loss::reference::target_covariance(z, N, &std);
    assert_close("target covariance", v, reference(&z), 1e-5);
    assert_grad("target covariance grad", &g, &fd_grad(&z, reference));
    for decorrelate in [false, true] {
        let sd = std.clone();
        let (v, g) = value_and_grad(vec![N, R], &z, None, move |s, z, _| {
            loss::axis_floor(s, z, &sd, decorrelate)
        });
        let reference = |z: &[f64]| loss::reference::axis_floor(z, N, &std, decorrelate);
        assert!(reference(&z) > 1e-3, "test data never hits the floor");
        assert_close("axis floor", v, reference(&z), 1e-5);
        assert_grad("axis floor grad", &g, &fd_grad(&z, reference));
    }
}

#[test]
fn cross_correlation_and_within_window_match_reference() {
    let z = data(22, N * R, 1.0);
    let (p, q) = (2, R - 2);
    let (v, g) = value_and_grad(vec![N, R], &z, None, move |_, z, _| {
        loss::cross_correlation(&z.narrow(1, 0, p), &z.narrow(1, p, q))
    });
    let reference = |z: &[f64]| {
        let pick = |from: usize, k: usize| -> Vec<f64> {
            z.chunks(R)
                .flat_map(|r| r[from..from + k].to_vec())
                .collect()
        };
        loss::reference::cross_correlation(&pick(0, p), p, &pick(p, q), q, N)
    };
    assert_close("cross correlation", v, reference(&z), 1e-5);
    assert_grad("cross correlation grad", &g, &fd_grad(&z, reference));
    let (v, g) = value_and_grad(vec![N / 4, 4, R], &z, None, |_, z, _| {
        loss::within_window(z)
    });
    let reference = |z: &[f64]| loss::reference::within_window(z, N / 4, 4, R);
    assert_close("within window", v, reference(&z), 1e-5);
    assert_grad("within window grad", &g, &fd_grad(&z, reference));
}

#[test]
fn batch_whitening_gives_identity_covariance_and_matches_fd() {
    let n = 60;
    let z = data(23, n * R, 1.0);
    // Scored through a fixed nonlinear readout so the gradient is not zero.
    let readout = |w: &[f64]| -> f64 {
        w.iter()
            .enumerate()
            .map(|(i, v)| v * v * v * ((i % 7) as f64 - 3.0))
            .sum::<f64>()
            / w.len() as f64
    };
    let coef: Vec<f64> = (0..n * R).map(|i| (i % 7) as f64 - 3.0).collect();
    let (v, g) = value_and_grad(vec![n, R], &z, None, move |s, z, _| {
        let w = loss::batch_whiten(s, z);
        let c = s.constant_nd(coef.clone(), vec![n, R], DType::F32);
        (&(&(&w * &w) * &w) * &c).mean_all()
    });
    let white = |z: &[f64]| -> Vec<f64> {
        let (mu, m) = loss::reference::whitening_map(z, n, R);
        z.chunks(R)
            .flat_map(|row| {
                (0..R)
                    .map(|j| (0..R).map(|k| (row[k] - mu[k]) * m[k * R + j]).sum::<f64>())
                    .collect::<Vec<_>>()
            })
            .collect()
    };
    let w = white(&z);
    let term = loss::reference::whitening(&w, n, R);
    assert!(term < 0.01, "whitened covariance is off by {term}");
    assert_close("batch whiten", v, readout(&w), 1e-2);
    let want = fd_grad(&z, |z| readout(&white(z)));
    let scale = want.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let err = g
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(
        err < 0.03 * scale,
        "gradient error {err:.2e} of {scale:.2e}"
    );
}

#[test]
fn grouped_terms_match_reference_and_ignore_group_offsets() {
    let z = data(24, N * R, 1.0);
    let (std, groups) = (target_stds(), 4);
    let sd = std.clone();
    let (v, g) = value_and_grad(vec![N, R], &z, None, move |s, z, _| {
        loss::grouped_covariance(s, z, &sd, groups)
    });
    let cov = |z: &[f64]| loss::reference::grouped_covariance(z, N, &std, groups);
    assert_close("grouped covariance", v, cov(&z), 1e-5);
    assert_grad("grouped covariance grad", &g, &fd_grad(&z, cov));
    let sd = std.clone();
    let (v, g) = value_and_grad(vec![N, R], &z, None, move |s, z, _| {
        loss::group_variance(s, z, &sd, groups)
    });
    let var = |z: &[f64]| loss::reference::group_variance(z, N, &std, groups);
    assert_close("group variance", v, var(&z), 1e-5);
    assert_grad("group variance grad", &g, &fd_grad(&z, var));
    // An offset per group changes neither, but does change the pooled term.
    let moved: Vec<f64> = z
        .iter()
        .enumerate()
        .map(|(i, v)| v + (i / (N / groups * R)) as f64 * 3.0)
        .collect();
    assert!((cov(&moved) - cov(&z)).abs() < 1e-9 && (var(&moved) - var(&z)).abs() < 1e-9);
    let pooled = |z: &[f64]| loss::reference::target_covariance(z, N, &std);
    assert!((pooled(&moved) - pooled(&z)).abs() > 1.0);
}

#[test]
fn domain_terms_match_reference() {
    let z = data(25, N * R, 1.0);
    let groups = 2;
    let (v, g) = value_and_grad(vec![N, R], &z, None, move |_, z, _| {
        loss::domain_whitening(z, groups)
    });
    let f = |z: &[f64]| loss::reference::domain_whitening(z, N, R, groups);
    assert_close("domain whitening", v, f(&z), 1e-5);
    assert_grad("domain whitening grad", &g, &fd_grad(&z, f));
    let (v, g) = value_and_grad(vec![N, R], &z, None, move |_, z, _| {
        loss::split_whitening(z, groups, 1)
    });
    let f = |z: &[f64]| loss::reference::split_whitening(z, N, R, groups, 1);
    assert_close("split whitening", v, f(&z), 1e-5);
    assert_grad("split whitening grad", &g, &fd_grad(&z, f));
    let (v, g) = value_and_grad(vec![N, R], &z, None, move |_, z, _| {
        loss::moment_match(z, groups)
    });
    let f = |z: &[f64]| loss::reference::moment_match(z, N, R, groups);
    assert_close("moment match", v, f(&z), 1e-5);
    assert_grad("moment match grad", &g, &fd_grad(&z, f));
}

#[test]
fn domain_whitening_sees_what_pooled_whitening_misses() {
    // Column 0 varies only between the two blocks, column 1 within both.
    let (n, mut rng) = (2000, Rng::new(4));
    let z: Vec<f64> = (0..n)
        .flat_map(|i| [if i < n / 2 { 1.0 } else { -1.0 }, rng.normal()])
        .collect();
    let pooled = loss::reference::whitening(&z, n, 2);
    let domain = loss::reference::domain_whitening(&z, n, 2, 2);
    assert!(
        pooled < 0.05 && domain > 0.4,
        "pooled {pooled}, domain {domain}"
    );
    assert!(loss::reference::moment_match(&z, n, 2, 2) > 1.5);
}
