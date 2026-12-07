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

//! Feature tracking with Basalt's coarse-to-fine patch flow (port of
//! OrthoSLAM `tracker.cpp` and Basalt `optical_flow/patch.h`; BSD-3-Clause).
//! Tracks start from a predicted position and local affine warp;
//! forward-backward and ZNCC tests reject unreliable tracks.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use nalgebra::{Matrix2, Matrix3, SMatrix, SVector, Vector2, Vector3};
use rayon::prelude::*;

use crate::image::{Gray, Image16, fast_window, min_eigen, pyramid};
use crate::lie::{Mat3, Vec2};

pub type Vec2f = Vector2<f32>;
pub type Mat2f = Matrix2<f32>;

const PATTERN_SIZE: usize = 52;
type VecP = SVector<f32, PATTERN_SIZE>;
type Mat3P = SMatrix<f32, 3, PATTERN_SIZE>;

/// Basalt `Pattern51`: half of `Pattern52`.
fn pattern() -> &'static [Vec2f; PATTERN_SIZE] {
    static P: OnceLock<[Vec2f; PATTERN_SIZE]> = OnceLock::new();
    P.get_or_init(|| {
        const RAW: [[f32; 2]; PATTERN_SIZE] = [
            [-3., 7.],
            [-1., 7.],
            [1., 7.],
            [3., 7.],
            [-5., 5.],
            [-3., 5.],
            [-1., 5.],
            [1., 5.],
            [3., 5.],
            [5., 5.],
            [-7., 3.],
            [-5., 3.],
            [-3., 3.],
            [-1., 3.],
            [1., 3.],
            [3., 3.],
            [5., 3.],
            [7., 3.],
            [-7., 1.],
            [-5., 1.],
            [-3., 1.],
            [-1., 1.],
            [1., 1.],
            [3., 1.],
            [5., 1.],
            [7., 1.],
            [-7., -1.],
            [-5., -1.],
            [-3., -1.],
            [-1., -1.],
            [1., -1.],
            [3., -1.],
            [5., -1.],
            [7., -1.],
            [-7., -3.],
            [-5., -3.],
            [-3., -3.],
            [-1., -3.],
            [1., -3.],
            [3., -3.],
            [5., -3.],
            [7., -3.],
            [-5., -5.],
            [-3., -5.],
            [-1., -5.],
            [1., -5.],
            [3., -5.],
            [5., -5.],
            [-3., -7.],
            [-1., -7.],
            [1., -7.],
            [3., -7.],
        ];
        std::array::from_fn(|i| Vec2f::new(RAW[i][0] * 0.5, RAW[i][1] * 0.5))
    })
}

/// Basalt `OpticalFlowPatch<float, Pattern51>`.
#[derive(Debug, Clone)]
struct Patch {
    data: VecP,
    h_inv_jt: Mat3P,
    valid: bool,
}

impl Patch {
    fn from_image(img: &Image16, pos: Vec2f) -> Self {
        let pat = pattern();
        let mut data = VecP::zeros();
        let mut j = SMatrix::<f32, PATTERN_SIZE, 3>::zeros();
        let mut n_valid = 0;
        let mut sum = 0.0f32;
        let mut grad_sum = Vector3::<f32>::zeros();
        for i in 0..PATTERN_SIZE {
            let p = pos + pat[i];
            if img.in_bounds(p.x, p.y, 2.0) {
                let [v, gx, gy] = img.interp_grad(p.x, p.y);
                data[i] = v;
                sum += v;
                // Jw_se2 = [1 0 -py; 0 1 px]
                let row = Vector3::new(gx, gy, -gx * pat[i].y + gy * pat[i].x);
                j.set_row(i, &row.transpose());
                grad_sum += row;
                n_valid += 1;
            } else {
                data[i] = -1.0;
            }
        }
        let mean_inv = n_valid as f32 / sum;
        for i in 0..PATTERN_SIZE {
            if data[i] >= 0.0 {
                let r = j.row(i) - grad_sum.transpose() * data[i] / sum;
                j.set_row(i, &r);
                data[i] *= mean_inv;
            } else {
                j.set_row(i, &nalgebra::RowVector3::zeros());
            }
        }
        j *= mean_inv;
        let h = j.transpose() * j;
        let h_inv = h.cholesky().map(|c| c.inverse()).unwrap_or_else(|| {
            h.try_inverse()
                .unwrap_or_else(|| Matrix3::from_element(f32::NAN))
        });
        let h_inv_jt = h_inv * j.transpose();
        let mean = sum / n_valid as f32;
        let valid = mean > f32::EPSILON
            && h_inv_jt.iter().all(|v| v.is_finite())
            && data.iter().all(|v| v.is_finite());
        Self {
            data,
            h_inv_jt,
            valid,
        }
    }

    fn residual(&self, img: &Image16, lin: &Mat2f, tr: &Vec2f, res: &mut VecP) -> bool {
        let pat = pattern();
        let mut sum = 0.0f32;
        let mut n_valid = 0;
        for i in 0..PATTERN_SIZE {
            let p = lin * pat[i] + tr;
            if img.in_bounds(p.x, p.y, 2.0) {
                res[i] = img.interp(p.x, p.y);
                sum += res[i];
                n_valid += 1;
            } else {
                res[i] = -1.0;
            }
        }
        if sum < f32::EPSILON {
            res.fill(0.0);
            return false;
        }
        let mut n_res = 0;
        for i in 0..PATTERN_SIZE {
            if res[i] >= 0.0 && self.data[i] >= 0.0 {
                res[i] = n_valid as f32 * res[i] / sum - self.data[i];
                n_res += 1;
            } else {
                res[i] = 0.0;
            }
        }
        n_res > PATTERN_SIZE / 2
    }
}

/// Sophus `SE2f::exp(tx, ty, theta)` as `(R, t)`.
fn se2_exp(inc: &Vector3<f32>) -> (Mat2f, Vec2f) {
    let th = inc.z;
    let (s, c) = th.sin_cos();
    let (a, b) = if th.abs() < 1e-6 {
        (1.0 - th * th / 6.0, 0.5 * th)
    } else {
        (s / th, (1.0 - c) / th)
    };
    let v = Mat2f::new(a, -b, b, a);
    (Mat2f::new(c, -s, s, c), v * Vec2f::new(inc.x, inc.y))
}

/// Inverse-compositional update at one pyramid level.
fn track_at_level(
    img: &Image16,
    p: &Patch,
    lin: &mut Mat2f,
    tr: &mut Vec2f,
    max_iter: usize,
) -> bool {
    let mut valid = true;
    let mut res = VecP::zeros();
    for _ in 0..max_iter {
        if !valid {
            break;
        }
        valid &= p.residual(img, lin, tr, &mut res);
        if valid {
            let inc = -(p.h_inv_jt * res);
            valid &= inc.iter().all(|v| v.is_finite());
            valid &= inc.amax() < 1e6;
            if valid {
                let (r, t) = se2_exp(&inc);
                *tr += *lin * t;
                *lin *= r;
                valid &= img.in_bounds(tr.x, tr.y, 2.0);
            }
        }
    }
    valid
}

/// Basalt `trackPoint` from the caller's start transform.
fn track_point(
    old_pyr: &[Image16],
    pyr: &[Image16],
    old_pt: Vec2f,
    lin: &mut Mat2f,
    tr: &mut Vec2f,
    levels: usize,
    max_iter: usize,
    cached: Option<&[Patch]>,
) -> bool {
    let mut valid = true;
    for level in (0..=levels).rev() {
        if !valid {
            break;
        }
        let scale = (1u32 << level) as f32;
        *tr /= scale;
        let tmp;
        let p = match cached {
            Some(c) => &c[level],
            None => {
                tmp = Patch::from_image(&old_pyr[level], old_pt / scale);
                &tmp
            }
        };
        valid &= p.valid;
        if valid {
            valid &= track_at_level(&pyr[level], p, lin, tr, max_iter);
        }
        *tr *= scale;
    }
    valid
}

/// A tracking-resolution image with its pyramid and lazily computed texture.
pub struct TrackingImage {
    pub gray: Gray,
    pyr: Vec<Image16>,
    min_eig: OnceLock<(Vec<f32>, f32)>,
    cache: Mutex<HashMap<(u64, usize), Arc<Vec<Patch>>>>,
}

pub type ImagePtr = Arc<TrackingImage>;

impl std::fmt::Debug for TrackingImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TrackingImage({}x{})", self.gray.w, self.gray.h)
    }
}

impl TrackingImage {
    pub fn new(gray: Gray, levels: usize) -> ImagePtr {
        let pyr = pyramid(&gray, levels);
        Arc::new(Self {
            gray,
            pyr,
            min_eig: OnceLock::new(),
            cache: Mutex::new(HashMap::new()),
        })
    }

    /// Texture gate: min eigenvalue at `p` above `tex_rel` * p95 of this image.
    pub fn textured(&self, p: &Vec2f, tex_rel: f64) -> bool {
        if tex_rel <= 0.0 {
            return true;
        }
        let (eig, thr) = self.min_eig.get_or_init(|| {
            let e = min_eigen(&self.gray);
            let mut v = e.clone();
            let k = (0.95 * (v.len() - 1) as f64) as usize;
            let (_, kth, _) = v.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
            let thr = tex_rel as f32 * *kth;
            (e, thr)
        });
        let x = (p.x.round() as i64).clamp(0, self.gray.w as i64 - 1) as usize;
        let y = (p.y.round() as i64).clamp(0, self.gray.h as i64 - 1) as usize;
        eig[y * self.gray.w + x] > *thr
    }

    fn reference_patches(&self, point: &Vec2f, levels: usize) -> Arc<Vec<Patch>> {
        let key = (
            ((point.x.to_bits() as u64) << 32) | point.y.to_bits() as u64,
            levels,
        );
        if let Some(p) = self.cache.lock().unwrap().get(&key) {
            return p.clone();
        }
        let patches: Vec<Patch> = (0..=levels)
            .map(|l| Patch::from_image(&self.pyr[l], point / (1u32 << l) as f32))
            .collect();
        let patches = Arc::new(patches);
        self.cache
            .lock()
            .unwrap()
            .entry(key)
            .or_insert(patches)
            .clone()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FlowConfig {
    pub levels: usize,
    pub max_iterations: usize,
    /// Forward-backward, px^2.
    pub max_recovered_dist2: f32,
    /// 15 x 15 ZNCC patches.
    pub zncc_radius: i32,
    pub cache_reference_patches: bool,
}

impl Default for FlowConfig {
    fn default() -> Self {
        Self {
            levels: 3,
            max_iterations: 5,
            max_recovered_dist2: 0.04,
            zncc_radius: 7,
            cache_reference_patches: true,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FlowTrack {
    pub src: Vec2f,
    /// Local source -> target affine.
    pub a: Mat2f,
    pub guess: Vec2f,
    pub dst: Vec2f,
    pub ok: bool,
    pub zncc: f32,
}

impl FlowTrack {
    pub fn new(src: Vec2f, guess: Vec2f, a: Mat2f) -> Self {
        Self {
            src,
            a,
            guess,
            dst: Vec2f::zeros(),
            ok: false,
            zncc: -1.0,
        }
    }
}

/// Zero-mean NCC of a `(2r+1)^2` patch at `a` in `A` and its affine image at `b`.
fn zncc(ia: &Gray, ib: &Gray, a: &Vec2f, b: &Vec2f, m: &Mat2f, r: i32) -> f32 {
    let row_sum = (m[(0, 0)].abs() + m[(0, 1)].abs()).max(m[(1, 0)].abs() + m[(1, 1)].abs());
    let ext = r as f32 * row_sum.max(1.0) + 2.0;
    let rf = r as f32;
    if a.x < rf + 1.0
        || a.y < rf + 1.0
        || a.x > ia.w as f32 - rf - 2.0
        || a.y > ia.h as f32 - rf - 2.0
    {
        return -1.0;
    }
    if b.x < ext || b.y < ext || b.x > ib.w as f32 - ext - 1.0 || b.y > ib.h as f32 - ext - 1.0 {
        return -1.0;
    }
    let n = ((2 * r + 1) * (2 * r + 1)) as usize;
    let mut pa = Vec::with_capacity(n);
    let mut pb = Vec::with_capacity(n);
    for dy in -r..=r {
        for dx in -r..=r {
            pa.push(ia.bilinear(a.x + dx as f32, a.y + dy as f32));
            let q = b + m * Vec2f::new(dx as f32, dy as f32);
            pb.push(ib.bilinear(q.x, q.y));
        }
    }
    let ma = pa.iter().sum::<f32>() / n as f32;
    let mb = pb.iter().sum::<f32>() / n as f32;
    let (mut saa, mut sbb, mut sab) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..n {
        let (u, v) = (pa[i] - ma, pb[i] - mb);
        saa += u * u;
        sbb += v * v;
        sab += u * v;
    }
    let d = (saa * sbb).sqrt();
    if d > 1e-6 { sab / d } else { -1.0 }
}

/// Tracks from one reference image.
pub struct FlowBatch<'a> {
    pub source: &'a TrackingImage,
    pub tracks: &'a mut [FlowTrack],
    pub config: FlowConfig,
}

/// Tracks every batch into `dst` in parallel; each track keeps its slot.
pub fn track_patch_batches(dst: &TrackingImage, batches: Vec<FlowBatch<'_>>) {
    let mut work: Vec<(&TrackingImage, &mut FlowTrack, FlowConfig)> = Vec::new();
    for b in batches {
        for t in b.tracks.iter_mut() {
            work.push((b.source, t, b.config));
        }
    }
    work.par_iter_mut().for_each(|(src, t, cfg)| {
        let cached = if cfg.cache_reference_patches {
            Some(src.reference_patches(&t.src, cfg.levels))
        } else {
            None
        };
        let mut lin = t.a;
        let mut tr = t.guess;
        t.ok = track_point(
            &src.pyr,
            &dst.pyr,
            t.src,
            &mut lin,
            &mut tr,
            cfg.levels,
            cfg.max_iterations,
            cached.as_deref().map(|v| v.as_slice()),
        );
        if t.ok {
            let mut blin = lin.try_inverse().unwrap_or_else(Mat2f::identity);
            let mut btr = t.src;
            t.ok = track_point(
                &dst.pyr,
                &src.pyr,
                tr,
                &mut blin,
                &mut btr,
                cfg.levels,
                cfg.max_iterations,
                None,
            ) && (btr - t.src).norm_squared() < cfg.max_recovered_dist2;
        }
        t.dst = tr;
        if t.ok {
            t.zncc = zncc(&src.gray, &dst.gray, &t.src, &t.dst, &lin, cfg.zncc_radius);
        }
    });
}

pub fn track_patches(
    src: &TrackingImage,
    dst: &TrackingImage,
    tracks: &mut [FlowTrack],
    config: FlowConfig,
) {
    track_patch_batches(
        dst,
        vec![FlowBatch {
            source: src,
            tracks,
            config,
        }],
    );
}

#[derive(Debug, Clone, Copy)]
pub struct DetectConfig {
    /// px at tracking resolution
    pub grid_size: usize,
    pub min_threshold: i32,
    pub max_threshold: i32,
    pub border: usize,
}

impl Default for DetectConfig {
    fn default() -> Self {
        Self {
            grid_size: 50,
            min_threshold: 5,
            max_threshold: 40,
            border: 8,
        }
    }
}

/// FAST corners, at most one per grid cell without an existing point.
pub fn detect_grid_fast(gray: &Gray, existing: &[Vec2f], cfg: &DetectConfig) -> Vec<Vec2f> {
    let p = cfg.grid_size;
    let (nx, ny) = (gray.w / p, gray.h / p);
    let (xs, ys) = ((gray.w % p) / 2, (gray.h % p) / 2);
    let mut occupied = vec![false; nx * ny];
    for e in existing {
        let cx = ((e.x - xs as f32) / p as f32).floor();
        let cy = ((e.y - ys as f32) / p as f32).floor();
        if cx >= 0.0 && cy >= 0.0 && (cx as usize) < nx && (cy as usize) < ny {
            occupied[cy as usize * nx + cx as usize] = true;
        }
    }
    let mut out = Vec::new();
    for cy in 0..ny {
        for cx in 0..nx {
            if occupied[cy * nx + cx] {
                continue;
            }
            let (x, y) = (xs + cx * p, ys + cy * p);
            let mut threshold = cfg.max_threshold;
            while threshold >= cfg.min_threshold {
                let mut kps = fast_window(gray, x, y, p, p, threshold);
                kps.sort_by_key(|k| std::cmp::Reverse(k.2));
                let hit = kps.iter().find(|(kx, ky, _)| {
                    let (fx, fy) = (x + kx, y + ky);
                    fx >= cfg.border
                        && fy >= cfg.border
                        && fx < gray.w - cfg.border
                        && fy < gray.h - cfg.border
                });
                if let Some((kx, ky, _)) = hit {
                    out.push(Vec2f::new((x + kx) as f32, (y + ky) as f32));
                    break;
                }
                threshold /= 2;
            }
        }
    }
    out
}

/// Local affine of the homography `H` at `p` (maps a small offset at `p`).
pub fn homography_jacobian(h: &Mat3, p: &Vec2) -> Mat2f {
    let q = h * nalgebra::Vector3::new(p.x, p.y, 1.0);
    let j = nalgebra::Matrix2x3::new(
        1.0 / q.z,
        0.0,
        -q.x / (q.z * q.z),
        0.0,
        1.0 / q.z,
        -q.y / (q.z * q.z),
    );
    (j * h.fixed_view::<3, 2>(0, 0)).map(|v| v as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn textured(w: usize, h: usize, shift: (f32, f32)) -> Gray {
        let mut d = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let (xf, yf) = (x as f32 - shift.0, y as f32 - shift.1);
                let v = 128.0
                    + 60.0 * (xf * 0.21).sin() * (yf * 0.17).cos()
                    + 40.0 * ((xf + yf) * 0.07).sin();
                d[y * w + x] = v.clamp(0.0, 255.0) as u8;
            }
        }
        Gray::new(w, h, d)
    }

    #[test]
    fn tracks_a_translation() {
        let a = TrackingImage::new(textured(160, 120, (0.0, 0.0)), 3);
        let b = TrackingImage::new(textured(160, 120, (3.4, -2.2)), 3);
        let mut tracks: Vec<FlowTrack> = [(60.0, 50.0), (90.0, 70.0), (80.0, 40.0)]
            .iter()
            .map(|&(x, y)| FlowTrack::new(Vec2f::new(x, y), Vec2f::new(x, y), Mat2f::identity()))
            .collect();
        track_patches(&a, &b, &mut tracks, FlowConfig::default());
        for t in &tracks {
            assert!(t.ok, "{t:?}");
            assert!(
                (t.dst - t.src - Vec2f::new(3.4, -2.2)).norm() < 0.2,
                "{t:?}"
            );
            assert!(t.zncc > 0.95);
        }
    }

    #[test]
    fn detects_one_corner_per_free_cell() {
        let g = textured(200, 150, (0.0, 0.0));
        let pts = detect_grid_fast(&g, &[Vec2f::new(10.0, 10.0)], &DetectConfig::default());
        // 4 x 3 cells of 50 px, one occupied.
        assert!(!pts.is_empty() && pts.len() <= 11, "{}", pts.len());
    }
}

#[cfg(test)]
mod affine_tests {
    use super::*;

    fn tex(x: f32, y: f32) -> f32 {
        128.0
            + 60.0 * (x * 0.21).sin() * (y * 0.17).cos()
            + 40.0 * ((x + y) * 0.07).sin()
            + 20.0 * (x * 0.5 - y * 0.3).sin()
    }

    #[test]
    fn tracks_under_rotation_and_scale() {
        let (w, h) = (200usize, 160usize);
        let a = Gray::new(
            w,
            h,
            (0..w * h)
                .map(|i| tex((i % w) as f32, (i / w) as f32) as u8)
                .collect(),
        );
        // Target: x_b = A (x_a - c) + c + t
        let (th, s) = (0.25f32, 1.1f32);
        let am = Mat2f::new(th.cos(), -th.sin(), th.sin(), th.cos()) * s;
        let ai = am.try_inverse().unwrap();
        let c = Vec2f::new(100.0, 80.0);
        let t = Vec2f::new(3.3, -1.7);
        let b = Gray::new(
            w,
            h,
            (0..w * h)
                .map(|i| {
                    let p = Vec2f::new((i % w) as f32, (i / w) as f32);
                    let q = ai * (p - c - t) + c;
                    tex(q.x, q.y) as u8
                })
                .collect(),
        );
        let ia = TrackingImage::new(a, 3);
        let ib = TrackingImage::new(b, 3);
        let mut tracks: Vec<FlowTrack> = [(80.0, 70.0), (110.0, 90.0), (95.0, 60.0), (120.0, 75.0)]
            .iter()
            .map(|&(x, y)| {
                let src = Vec2f::new(x, y);
                let truth = am * (src - c) + c + t;
                FlowTrack::new(src, truth + Vec2f::new(1.5, -1.0), am)
            })
            .collect();
        track_patches(&ia, &ib, &mut tracks, FlowConfig::default());
        for tr in &tracks {
            let truth = am * (tr.src - c) + c + t;
            eprintln!("{:?} ok {} err {}", tr.src, tr.ok, (tr.dst - truth).norm());
            assert!(tr.ok && (tr.dst - truth).norm() < 0.3);
        }
    }
}
