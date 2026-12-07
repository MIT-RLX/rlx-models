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

//! Map alignment of a reconstruction from rendered-overhead to orthophoto
//! correspondences (`baselines/shared/dop.py`).

use anyhow::{Result, bail, ensure};
use nalgebra::{DMatrix, DVector, Matrix2, Matrix2x3, SVector};

use super::rng::NpRng;
use super::{Cloud, Matcher};
use crate::flexglue::Rgb;
use crate::lie::{Mat3, SO3, Vec2, Vec3};
use crate::lsq::{LsqOptions, least_squares};
use crate::scene::Orthophoto;

pub const PX: f64 = 0.25;
const SEED: u64 = 0;

/// A similarity `xy = s R[:2] X + t` (2D `t`) or `XYZ = s R X + t` (3D `t`).
pub type Fit = (f64, Mat3, Vec2);

/// A local reconstruction: registered cameras (camera-to-world `R`), the
/// shared intrinsics and its sparse points (`cameras`).
#[derive(Debug, Clone, Default)]
pub struct LocalModel {
    pub frames: Vec<i64>,
    pub c: Vec<Vec3>,
    pub r: Vec<Mat3>,
    pub k: Mat3,
    pub image_size: (usize, usize),
    pub sparse_xyz: Vec<Vec3>,
}

/// Correspondences of the map alignment (`dop_matches.npz`).
#[derive(Debug, Clone, Default)]
pub struct MapMatches {
    pub points: Vec<Vec3>,
    pub xy: Vec<Vec2>,
    pub inliers: Vec<bool>,
    pub centers: Vec<Vec3>,
    pub bearings: Vec<Vec3>,
}

/// numpy's default `percentile` (linear interpolation).
pub fn percentile(v: &[f64], q: f64) -> f64 {
    let mut s: Vec<f64> = v.to_vec();
    s.sort_by(f64::total_cmp);
    let pos = q / 100.0 * (s.len() - 1) as f64;
    let (i, f) = (pos.floor() as usize, pos - pos.floor());
    if i + 1 < s.len() {
        s[i] + f * (s[i + 1] - s[i])
    } else {
        s[i]
    }
}

pub fn median(v: &[f64]) -> f64 {
    percentile(v, 50.0)
}

/// The highest point per `px` cell of world-placed points inside `[lo, hi)`
/// with two nearest-cell fills (`render`): the image and the point index
/// per pixel (`-1` empty).
pub fn render(
    w_pts: &[Vec3],
    rgb: &[[u8; 3]],
    lo: Vec2,
    hi: Vec2,
    px: f64,
    fill: usize,
) -> (Rgb, Vec<i64>, usize, usize) {
    let w = ((hi.x - lo.x) / px).ceil() as usize;
    let h = ((hi.y - lo.y) / px).ceil() as usize;
    let mut idx = vec![-1i64; w * h];
    let mut sel: Vec<usize> = (0..w_pts.len())
        .filter(|&i| {
            let p = w_pts[i];
            p.x >= lo.x && p.y >= lo.y && p.x < hi.x && p.y < hi.y
        })
        .collect();
    sel.sort_by(|a, b| w_pts[*a].z.total_cmp(&w_pts[*b].z));
    for &i in &sel {
        let p = w_pts[i];
        let c = (((p.x - lo.x) / px).floor() as usize).min(w - 1);
        let r = (((p.y - lo.y) / px).floor() as usize).min(h - 1);
        idx[(h - 1 - r) * w + c] = i as i64;
    }
    for _ in 0..fill {
        let empty: Vec<bool> = idx.iter().map(|v| *v < 0).collect();
        for (dr, dc) in [(0i64, 1i64), (0, -1), (1, 0), (-1, 0)] {
            let shifted: Vec<i64> = (0..w * h)
                .map(|k| {
                    let (r, c) = ((k / w) as i64, (k % w) as i64);
                    let rr = (r - dr).rem_euclid(h as i64) as usize;
                    let cc = (c - dc).rem_euclid(w as i64) as usize;
                    idx[rr * w + cc]
                })
                .collect();
            for k in 0..w * h {
                if empty[k] && idx[k] < 0 && shifted[k] >= 0 {
                    idx[k] = shifted[k];
                }
            }
        }
    }
    let data = idx
        .iter()
        .flat_map(|i| if *i >= 0 { rgb[*i as usize] } else { [0, 0, 0] })
        .collect();
    (Rgb { w, h, data }, idx, w, h)
}

/// Gaussian blur of an RGB image (`cv2.GaussianBlur(img, (0, 0), sigma)`,
/// reflect-101 border).
pub fn gaussian_blur(img: &Rgb, sigma: f64) -> Rgb {
    let ks = (((sigma * 3.0 * 2.0 + 1.0).round() as i64) | 1).max(1) as usize;
    let r = ks / 2;
    let mut k: Vec<f64> = (0..ks)
        .map(|i| {
            let x = i as f64 - r as f64;
            (-x * x / (2.0 * sigma * sigma)).exp()
        })
        .collect();
    let s: f64 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= s);
    let reflect = |i: i64, n: usize| -> usize {
        let n = n as i64;
        if n == 1 {
            return 0;
        }
        let mut i = i;
        while i < 0 || i >= n {
            i = if i < 0 { -i } else { 2 * n - 2 - i };
        }
        i as usize
    };
    let (w, h) = (img.w, img.h);
    let mut tmp = vec![0f64; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                let mut a = 0.0;
                for (t, kv) in k.iter().enumerate() {
                    let xx = reflect(x as i64 + t as i64 - r as i64, w);
                    a += kv * img.data[(y * w + xx) * 3 + c] as f64;
                }
                tmp[(y * w + x) * 3 + c] = a;
            }
        }
    }
    let mut data = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                let mut a = 0.0;
                for (t, kv) in k.iter().enumerate() {
                    let yy = reflect(y as i64 + t as i64 - r as i64, h);
                    a += kv * tmp[(yy * w + x) * 3 + c];
                }
                data[(y * w + x) * 3 + c] = a.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    Rgb { w, h, data }
}

/// Bilinear sample with a zero border (`cv2.remap`, `INTER_LINEAR`,
/// `BORDER_CONSTANT`; coordinates on OpenCV's 1/32 pixel grid).
pub fn remap_linear(img: &Rgb, col: f64, row: f64, out: &mut [u8]) {
    let (qc, qr) = ((col * 32.0).round(), (row * 32.0).round());
    let (c0, r0) = ((qc / 32.0).floor(), (qr / 32.0).floor());
    let (fx, fy) = (qc / 32.0 - c0, qr / 32.0 - r0);
    let (c0, r0) = (c0 as i64, r0 as i64);
    for (ch, o) in out.iter_mut().enumerate().take(3) {
        let px = |cc: i64, rr: i64| -> f64 {
            if cc < 0 || rr < 0 || cc >= img.w as i64 || rr >= img.h as i64 {
                0.0
            } else {
                img.data[(rr as usize * img.w + cc as usize) * 3 + ch] as f64
            }
        };
        let v = (1.0 - fy) * ((1.0 - fx) * px(c0, r0) + fx * px(c0 + 1, r0))
            + fy * ((1.0 - fx) * px(c0, r0 + 1) + fx * px(c0 + 1, r0 + 1));
        *o = v.round().clamp(0.0, 255.0) as u8;
    }
}

/// The orthophoto resampled on the `px` grid of `[lo, hi]` (`dop_window`).
pub fn dop_window(dop: &Orthophoto, lo: Vec2, hi: Vec2, px: f64) -> Rgb {
    let w = ((hi.x - lo.x) / px).ceil() as usize;
    let h = ((hi.y - lo.y) / px).ceil() as usize;
    let blurred;
    let src = if px > 1.5 * dop.gsd {
        blurred = gaussian_blur(&dop.rgb, 0.5 * px / dop.gsd);
        &blurred
    } else {
        &dop.rgb
    };
    let mut data = vec![0u8; w * h * 3];
    for r in 0..h {
        let y = hi.y - (r as f64 + 0.5) * px;
        let row = ((dop.top - y) / dop.gsd - 0.5) as f32 as f64;
        for c in 0..w {
            let x = lo.x + (c as f64 + 0.5) * px;
            let col = ((x - dop.left) / dop.gsd - 0.5) as f32 as f64;
            remap_linear(
                src,
                col,
                row,
                &mut data[(r * w + c) * 3..(r * w + c) * 3 + 3],
            );
        }
    }
    Rgb { w, h, data }
}

fn svd2x3(a: &Matrix2x3<f64>) -> (Matrix2<f64>, [f64; 2], Matrix2x3<f64>) {
    let svd = a.svd(true, true);
    let (u, s, vt) = (svd.u.unwrap(), svd.singular_values, svd.v_t.unwrap());
    if s[0] >= s[1] {
        (u, [s[0], s[1]], vt)
    } else {
        (
            Matrix2::from_columns(&[u.column(1), u.column(0)]),
            [s[1], s[0]],
            Matrix2x3::from_rows(&[vt.row(1), vt.row(0)]),
        )
    }
}

fn mean3(v: &[Vec3]) -> Vec3 {
    v.iter().sum::<Vec3>() / v.len() as f64
}

fn mean2(v: &[Vec2]) -> Vec2 {
    v.iter().sum::<Vec2>() / v.len() as f64
}

/// Least squares `xy = A X + t` projected onto a scaled rotation
/// (`ortho_similarity`).
pub fn ortho_similarity(x: &[Vec3], xy: &[Vec2]) -> Option<Fit> {
    let (xm, ym) = (mean3(x), mean2(xy));
    let a = DMatrix::from_fn(x.len(), 3, |i, j| x[i][j] - xm[j]);
    let b = DMatrix::from_fn(x.len(), 2, |i, j| xy[i][j] - ym[j]);
    let svd = a.svd(true, true);
    let smax = svd.singular_values.max();
    let sol = svd
        .solve(&b, smax * x.len().max(3) as f64 * f64::EPSILON)
        .ok()?;
    let am = Matrix2x3::from_fn(|i, j| sol[(j, i)]);
    let (u, s, vt) = svd2x3(&am);
    let scale = 0.5 * (s[0] + s[1]);
    let r2 = u * vt;
    let (r0, r1) = (r2.row(0).transpose(), r2.row(1).transpose());
    let r = Mat3::from_rows(&[r0.transpose(), r1.transpose(), r0.cross(&r1).transpose()]);
    let t = ym - scale * (r.fixed_view::<2, 3>(0, 0) * xm);
    Some((scale, r, t))
}

/// Fits scale, map yaw and XY with the first camera's tilt fixed
/// (`yaw_similarity`).
pub fn yaw_similarity(x: &[Vec3], xy: &[Vec2], attitude: &Mat3) -> Option<Fit> {
    let top = attitude.fixed_view::<2, 3>(0, 0).into_owned();
    let p: Vec<Vec2> = x.iter().map(|v| top * v).collect();
    let (mx, my) = (mean2(&p), mean2(xy));
    let n = x.len() as f64;
    let mut cov = Matrix2::zeros();
    let mut var = 0.0;
    for (a, b) in p.iter().zip(xy) {
        cov += (b - my) * (a - mx).transpose();
        var += (a - mx).norm_squared();
    }
    cov /= n;
    var /= n;
    let svd = cov.svd(true, true);
    let (mut u, mut s, mut vt) = (svd.u?, svd.singular_values, svd.v_t?);
    if s[0] < s[1] {
        u = Matrix2::from_columns(&[u.column(1), u.column(0)]);
        vt = Matrix2::from_rows(&[vt.row(1), vt.row(0)]);
        s = nalgebra::Vector2::new(s[1], s[0]);
    }
    let det = (u * vt).determinant();
    let sign = if det > 0.0 {
        1.0
    } else if det < 0.0 {
        -1.0
    } else {
        0.0
    };
    let refl = Matrix2::new(1.0, 0.0, 0.0, sign);
    let yaw2 = u * refl * vt;
    let scale = (s[0] + sign * s[1]) / var;
    let mut yaw3 = Mat3::identity();
    yaw3.fixed_view_mut::<2, 2>(0, 0).copy_from(&yaw2);
    Some((scale, yaw3 * attitude, my - scale * yaw2 * mx))
}

fn residual(fit: &Fit, x: &Vec3, xy: &Vec2) -> f64 {
    let (s, r, t) = fit;
    (*s * r.fixed_view::<2, 3>(0, 0) * x + t - xy).norm()
}

fn inliers_of(fit: &Fit, x: &[Vec3], xy: &[Vec2], thr: f64) -> Vec<bool> {
    x.iter()
        .zip(xy)
        .map(|(a, b)| residual(fit, a, b) < thr)
        .collect()
}

pub fn count(m: &[bool]) -> usize {
    m.iter().filter(|b| **b).count()
}

fn pick<T: Copy>(v: &[T], m: &[bool]) -> Vec<T> {
    v.iter()
        .zip(m)
        .filter(|(_, b)| **b)
        .map(|(p, _)| *p)
        .collect()
}

fn ransac_with(
    x: &[Vec3],
    xy: &[Vec2],
    thr: f64,
    solver: impl Fn(&[Vec3], &[Vec2]) -> Option<Fit>,
) -> (Option<Fit>, Vec<bool>) {
    let mut rng = NpRng::new(SEED);
    let mut best = vec![false; x.len()];
    for _ in 0..2000 {
        let i = rng.choice(x.len(), 4);
        let xs: Vec<Vec3> = i.iter().map(|k| x[*k]).collect();
        let ys: Vec<Vec2> = i.iter().map(|k| xy[*k]).collect();
        let Some(fit) = solver(&xs, &ys) else {
            continue;
        };
        if !fit.0.is_finite() || fit.0 <= 0.0 {
            continue;
        }
        let inl = inliers_of(&fit, x, xy, thr);
        if count(&inl) > count(&best) {
            best = inl;
        }
    }
    if count(&best) < 4 {
        return (None, best);
    }
    let mut fit = None;
    for _ in 0..3 {
        let Some(f) = solver(&pick(x, &best), &pick(xy, &best)) else {
            break;
        };
        best = inliers_of(&f, x, xy, thr);
        fit = Some(f);
    }
    (fit, best)
}

/// Four-point similarity RANSAC with three consensus refits (`ransac`).
pub fn ransac(x: &[Vec3], xy: &[Vec2], thr: f64) -> (Option<Fit>, Vec<bool>) {
    ransac_with(x, xy, thr, ortho_similarity)
}

/// [`ransac`] with the tilt held at `attitude` (`ransac_fixed_tilt`).
pub fn ransac_fixed_tilt(
    x: &[Vec3],
    xy: &[Vec2],
    thr: f64,
    attitude: &Mat3,
) -> (Option<Fit>, Vec<bool>) {
    ransac_with(x, xy, thr, |a, b| yaw_similarity(a, b, attitude))
}

/// Robust similarity hypotheses, then the XY objective optimized on the
/// consensus (`fit_dop`).
pub fn fit_dop(
    x: &[Vec3],
    xy: &[Vec2],
    threshold: f64,
    prior_r: &Mat3,
) -> (Option<Fit>, Vec<bool>) {
    if x.len() < 30 {
        return (None, vec![false; x.len()]);
    }
    let mut candidates = Vec::new();
    for (fit, inl) in [
        ransac(x, xy, threshold),
        ransac_fixed_tilt(x, xy, threshold, prior_r),
    ] {
        if let Some(f) = fit
            && count(&inl) >= 4
        {
            candidates.push((f, inl));
        }
    }
    let rank = |(f, m): &(Fit, Vec<bool>)| -> (usize, f64) {
        let e: Vec<f64> = x
            .iter()
            .zip(xy)
            .zip(m)
            .filter(|(_, b)| **b)
            .map(|((a, b), _)| residual(f, a, b))
            .collect();
        (count(m), -median(&e))
    };
    let Some((mut model, mut inliers)) = candidates.into_iter().max_by(|a, b| {
        let (ra, rb) = (rank(a), rank(b));
        ra.0.cmp(&rb.0).then(ra.1.total_cmp(&rb.1))
    }) else {
        return (None, vec![false; x.len()]);
    };
    for _ in 0..3 {
        if count(&inliers) < 4 {
            break;
        }
        let (s, r, t) = model;
        let xs = pick(x, &inliers);
        let ys = pick(xy, &inliers);
        let centre = mean3(&xs);
        let q: Vec<Vec3> = xs.iter().map(|p| p - centre).collect();
        let offset = s * r.fixed_view::<2, 3>(0, 0) * centre + t;
        let unpack = |v: &SVector<f64, 6>| -> Fit {
            let rn = SO3::exp(&Vec3::new(v[1], v[2], v[3])).matrix() * r;
            (v[0].exp(), rn, Vec2::new(v[4], v[5]))
        };
        let f = |v: &SVector<f64, 6>| -> DVector<f64> {
            let (sn, rn, tn) = unpack(v);
            let top = rn.fixed_view::<2, 3>(0, 0).into_owned();
            DVector::from_iterator(
                2 * q.len(),
                q.iter().zip(&ys).flat_map(|(p, y)| {
                    let e = sn * top * p + tn - y;
                    [e.x, e.y]
                }),
            )
        };
        let x0 = SVector::<f64, 6>::from_column_slice(&[s.ln(), 0.0, 0.0, 0.0, offset.x, offset.y]);
        let sol = least_squares(
            f,
            x0,
            &LsqOptions {
                max_iterations: 100,
                ..Default::default()
            },
        );
        let (sn, rn, tn) = unpack(&sol);
        let cand = (sn, rn, tn - sn * rn.fixed_view::<2, 3>(0, 0) * centre);
        let mask = inliers_of(&cand, x, xy, threshold);
        if count(&mask) < count(&inliers) {
            break;
        }
        model = cand;
        inliers = mask;
    }
    (Some(model), inliers)
}

/// Overlapping alignment crops covering `[lo, hi]` (`tiles`).
pub fn tiles(lo: Vec2, hi: Vec2) -> Vec<(Vec2, Vec2)> {
    let (lo, hi) = (lo.add_scalar(-40.0), hi.add_scalar(40.0));
    let n = |i: usize| (((hi[i] - lo[i]) / 200.0).ceil() as usize).clamp(1, 6);
    let (nx, ny) = (n(0), n(1));
    let edge = |i: usize, k: usize, m: usize| lo[i] + (hi[i] - lo[i]) * k as f64 / m as f64;
    let mut out = Vec::new();
    for i in 0..nx {
        for j in 0..ny {
            out.push((
                Vec2::new(edge(0, i, nx), edge(1, j, ny)).add_scalar(-20.0),
                Vec2::new(edge(0, i + 1, nx), edge(1, j + 1, ny)).add_scalar(20.0),
            ));
        }
    }
    out
}

/// Matches of a render to a DOP window: the model point index per match and
/// the map XY (`correspondences`).
#[allow(clippy::too_many_arguments)]
pub fn correspondences(
    matcher: &mut dyn Matcher,
    img: &Rgb,
    idx: &[i64],
    dop: &Rgb,
    lo: Vec2,
    hi: Vec2,
    px: f64,
    n: usize,
) -> Result<(Vec<usize>, Vec<Vec2>)> {
    let filled = idx.iter().filter(|i| **i >= 0).count() as f64 / idx.len().max(1) as f64;
    if filled < 0.02 {
        return Ok((Vec::new(), Vec::new()));
    }
    let m = matcher.pair(img, dop, n)?;
    let mut ids = Vec::new();
    let mut xy = Vec::new();
    for ((a, b), c) in m.a.iter().zip(&m.b).zip(&m.confidence) {
        let (u, v) = (a.x.round_ties_even() as i64, a.y.round_ties_even() as i64);
        if !(*c > 0.5 && u >= 0 && v >= 0 && (u as usize) < img.w && (v as usize) < img.h) {
            continue;
        }
        let pid = idx[v as usize * img.w + u as usize];
        if pid < 0 {
            continue;
        }
        ids.push(pid as usize);
        xy.push(Vec2::new(lo.x + (b.x + 0.5) * px, hi.y - (b.y + 0.5) * px));
    }
    Ok((ids, xy))
}

fn place(points: &[Vec3], s: f64, r: &Mat3, t: Vec2) -> Vec<Vec3> {
    points
        .iter()
        .map(|p| {
            let mut q = s * r * p;
            q.x += t.x;
            q.y += t.y;
            q
        })
        .collect()
}

fn xy_percentiles(placed: &[Vec3], q: f64) -> Vec2 {
    let xs: Vec<f64> = placed.iter().map(|p| p.x).collect();
    let ys: Vec<f64> = placed.iter().map(|p| p.y).collect();
    Vec2::new(percentile(&xs, q), percentile(&ys, q))
}

/// Matches a full overhead render of the placed reconstruction, then refines
/// the fit on smaller map crops (`align_render`); the returned translation
/// is 3D with the first camera at `elevation`.
pub fn align_render(
    model: &LocalModel,
    cloud: &Cloud,
    dop: &Orthophoto,
    prior: &(Mat3, Vec2, f64),
    elevation: f64,
    matcher: &mut dyn Matcher,
) -> Result<((f64, Mat3, Vec3), MapMatches)> {
    let (c0, r0, k) = (model.c[0], model.r[0], model.k);
    let (xy_prior, agl) = (prior.1, prior.2);
    let r_prior = prior.0 * r0.transpose();
    let n = cloud.xyz.len();
    let ids = NpRng::new(0).choice(n, n.min(3_000_000));
    let points: Vec<Vec3> = ids.iter().map(|i| cloud.xyz[*i]).collect();
    let colors: Vec<[u8; 3]> = ids.iter().map(|i| cloud.rgb[*i]).collect();
    ensure!(
        points.len() >= 1000,
        "map alignment requires at least 1,000 reconstructed points"
    );
    let (iw, ih) = (model.image_size.0 as f64, model.image_size.1 as f64);
    let mut heights = Vec::new();
    for p in &points {
        let cam = r0.transpose() * (p - c0);
        let hom = k * cam;
        let (u, v) = (hom.x / hom.z, hom.y / hom.z);
        let height = r_prior.row(2).transpose().dot(&(c0 - p));
        if cam.z > 0.0
            && u > 0.05 * iw
            && v > 0.05 * ih
            && u < 0.95 * iw
            && v < 0.95 * ih
            && height > 0.0
        {
            heights.push(height);
        }
    }
    ensure!(
        heights.len() >= 20,
        "too few reconstructed points under the first camera"
    );
    let scale = agl / median(&heights);
    let shift = xy_prior - scale * r_prior.fixed_view::<2, 3>(0, 0) * c0;
    let placed = place(&points, scale, &r_prior, shift);
    let lo = xy_percentiles(&placed, 1.0).add_scalar(-20.0);
    let mut hi = xy_percentiles(&placed, 99.0).add_scalar(20.0);
    ensure!(
        placed.iter().all(|p| p.iter().all(|v| v.is_finite())) && (hi - lo).max() <= 2500.0,
        "prior-placed reconstruction lies outside the alignment region"
    );
    let spacing = PX.max((hi - lo).max() / 1024.0);
    hi = lo + ((hi - lo) / spacing).map(f64::ceil) * spacing;
    let (render_image, index, _, _) = render(&placed, &colors, lo, hi, spacing, 2);
    let distance = 30f64.max(0.2 * (hi - lo).max());
    let mut best: Option<Fit> = None;
    let mut best_count = 29;
    for dx in [-distance, 0.0, distance] {
        for dy in [-distance, 0.0, distance] {
            let off = Vec2::new(dx, dy);
            let map_image = dop_window(dop, lo + off, hi + off, spacing);
            let (i, xy) = correspondences(
                matcher,
                &render_image,
                &index,
                &map_image,
                lo + off,
                hi + off,
                spacing,
                5000,
            )?;
            let xs: Vec<Vec3> = i.iter().map(|k| points[*k]).collect();
            let (fit, inl) = fit_dop(&xs, &xy, 5.0, &r_prior);
            if let Some(f) = fit
                && count(&inl) > best_count
            {
                best = Some(f);
                best_count = count(&inl);
            }
        }
    }
    let Some((scale, rotation, translation)) = best else {
        bail!("no alignment with at least 30 DOP inliers")
    };
    let placed = place(&points, scale, &rotation, translation);
    let (lo, hi) = (xy_percentiles(&placed, 1.0), xy_percentiles(&placed, 99.0));
    ensure!(
        (hi - lo).max() <= 2500.0,
        "map-aligned model exceeds the alignment region"
    );
    let mut samples = Vec::new();
    let mut destinations = Vec::new();
    for (a, b) in tiles(lo, hi) {
        let (image, index, _, _) = render(&placed, &colors, a, b, PX, 2);
        let filled = index.iter().filter(|i| **i >= 0).count() as f64 / index.len().max(1) as f64;
        if filled >= 0.05 {
            let (i, xy) = correspondences(
                matcher,
                &image,
                &index,
                &dop_window(dop, a, b, PX),
                a,
                b,
                PX,
                3000,
            )?;
            samples.extend(i.iter().map(|k| points[*k]));
            destinations.extend(xy);
        }
    }
    ensure!(
        !samples.is_empty(),
        "no local crop overlaps the reconstruction"
    );
    let (fit, inliers) = fit_dop(&samples, &destinations, 1.5, &rotation);
    let Some((scale, rotation, t)) = fit.filter(|_| count(&inliers) >= 30) else {
        bail!("no refined alignment with at least 30 DOP inliers")
    };
    let tz = elevation - scale * rotation.row(2).transpose().dot(&c0);
    Ok((
        (scale, rotation, Vec3::new(t.x, t.y, tz)),
        MapMatches {
            points: samples,
            xy: destinations,
            inliers,
            ..Default::default()
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene() -> (Vec<Vec3>, Vec<Vec2>, f64, Mat3, Vec2) {
        let r = SO3::exp(&Vec3::new(0.05, -0.03, 0.8)).matrix();
        let (s, t) = (3.0, Vec2::new(100.0, -50.0));
        let mut x = Vec::new();
        let mut xy = Vec::new();
        for i in 0..60 {
            let p = Vec3::new((i % 8) as f64, (i / 8) as f64, 0.3 * ((i * 7) % 5) as f64);
            let mut q = s * r.fixed_view::<2, 3>(0, 0) * p + t;
            if i % 6 == 0 {
                q += Vec2::new(40.0, -25.0);
            }
            x.push(p);
            xy.push(q);
        }
        (x, xy, s, r, t)
    }

    #[test]
    fn fit_dop_rejects_outliers() {
        let (x, xy, s, r, t) = scene();
        let (fit, inl) = fit_dop(&x, &xy, 1.0, &r);
        let (fs, fr, ft) = fit.unwrap();
        assert_eq!(count(&inl), 50);
        assert!((fs - s).abs() < 1e-6 && (fr - r).abs().max() < 1e-6 && (ft - t).norm() < 1e-5);
    }

    #[test]
    fn tiles_match_the_original() {
        let t = tiles(Vec2::new(0.0, 0.0), Vec2::new(450.0, 90.0));
        assert_eq!(t.len(), 3);
        assert!((t[0].1 - Vec2::new(156.66666666666666, 150.0)).norm() < 1e-9);
        assert!((t[2].0 - Vec2::new(293.3333333333333, -60.0)).norm() < 1e-9);
    }

    #[test]
    fn render_keeps_the_highest_point() {
        let pts = [Vec3::new(0.1, 0.1, 1.0), Vec3::new(0.12, 0.1, 5.0)];
        let rgb = [[10, 10, 10], [200, 200, 200]];
        let (img, idx, w, h) = render(
            &pts,
            &rgb,
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 1.0),
            0.25,
            0,
        );
        assert_eq!((w, h), (4, 4));
        assert_eq!(idx[3 * 4], 1);
        assert_eq!(img.data[3 * 4 * 3], 200);
    }
}
