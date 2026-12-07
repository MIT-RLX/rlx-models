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

//! Random-depth detached post-training (Sec. 3.4) with the reconstruction
//! loss of App. A. The release ships no training code; this follows the
//! paper.
//!
//! Each step draws `k ~ U{1, …, K_train}`, runs the first `k − 1` passes
//! forward only (the inference graphs, synced to the current weights), and
//! back-propagates through pass `k` alone: the training graph takes the
//! detached state `Z^(k−1)` as a plain input, so activation memory is one
//! forward pass whatever `k` is. The encoder runs inside the training graph
//! (it is trained too, through the last pass's use of `x₀`) unless frozen.
//!
//! The loss's stop-gradient quantities are computed on the host from a
//! forward decode of pass `k` with the same weights: the median depth ratio
//! `s`, the trimmed pixel sets `Ω′` (5 % largest errors dropped per view /
//! pair), the view pairs and the quaternion-norm pair mask. Everything with
//! a gradient — points, rays, relative poses, normals, the quaternion
//! penalty and the mean-distance normalization — is in the graph.
//! [`host_terms`](crate::train::host_terms) evaluates the same loss in `f64` (the reference the graph
//! is tested against).
//!
//! Points the paper leaves open, as implemented here:
//!
//! - predicted translations are normalized by the predicted mean point
//!   distance, ground truth by its own;
//! - a depth discontinuity is a 2×2 patch whose ground-truth depths differ by
//!   more than [`LossOptions::discontinuity`](crate::train::LossOptions::discontinuity) (relative), and a triangle's
//!   degeneracy is twice its area over its longest edge squared;
//! - the quaternion penalty averages over views;
//! - one learning rate for every parameter (the paper lowers the patch
//!   embedding's to half).

use anyhow::{Context, Result, bail, ensure};
use rlx_depth_pro2::Weights;
use rlx_ir::hir::HirNodeId;
use rlx_ir::op::{Activation, BinaryOp};
use rlx_ir::{Graph, HirGraphExt, NodeId, Op};
use rlx_runtime::Device;
use rlx_tune::{Checkpoint, DpConfig, ParamSlot, Trainer};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use crate::camera::Mat3;
use crate::config::{LoopMapConfig, POSE_DIM};
use crate::graph::{Geometry, Model};
use crate::nn::{Built, CONST_PREFIX, Net};
use crate::runner::{LoopMap, normalize};
use crate::synthetic::Rng;

/// One training image set with ground truth.
#[derive(Debug, Clone)]
pub struct Sample {
    /// Views and image size.
    pub geometry: Geometry,
    /// Images `[F, 3, H, W]` in `[0, 1]`.
    pub images: Vec<f32>,
    /// Ground-truth z-depth `[F, H, W]`; `0` (or non-finite) marks no depth.
    pub depth: Vec<f32>,
    /// Ground-truth pinhole intrinsics (integer pixel centers).
    pub intrinsics: Vec<Mat3>,
    /// Ground-truth camera-from-world `[R | t]`, OpenCV axes.
    pub cam_from_world: Vec<[[f32; 4]; 3]>,
}

impl Sample {
    /// Read a sample file: safetensors with `images` `[F, 3, H, W]`, `depth`
    /// `[F, H, W]`, `intrinsics` `[F, 3, 3]` and `cam_from_world` `[F, 3, 4]`.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let w = Weights::open(path).with_context(|| format!("sample {}", path.display()))?;
        let (images, s) = w.get("images")?;
        ensure!(
            s.len() == 4 && s[1] == 3,
            "images must be [F, 3, H, W], got {s:?}"
        );
        let g = Geometry {
            frames: s[0],
            height: s[2],
            width: s[3],
        };
        let (depth, ds) = w.get("depth")?;
        ensure!(ds == &[g.frames, g.height, g.width], "depth is {ds:?}");
        let (k, ks) = w.get("intrinsics")?;
        ensure!(ks == &[g.frames, 3, 3], "intrinsics is {ks:?}");
        let (e, es) = w.get("cam_from_world")?;
        ensure!(es == &[g.frames, 3, 4], "cam_from_world is {es:?}");
        let intrinsics = k
            .as_chunks::<9>()
            .0
            .iter()
            .map(|m| [[m[0], m[1], m[2]], [m[3], m[4], m[5]], [m[6], m[7], m[8]]])
            .collect();
        let cam_from_world = e
            .as_chunks::<12>()
            .0
            .iter()
            .map(|m| {
                [
                    [m[0], m[1], m[2], m[3]],
                    [m[4], m[5], m[6], m[7]],
                    [m[8], m[9], m[10], m[11]],
                ]
            })
            .collect();
        Ok(Self {
            geometry: g,
            images: images.clone(),
            depth: depth.clone(),
            intrinsics,
            cam_from_world,
        })
    }

    /// Write the [`Self::load`] format.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let g = self.geometry;
        let k: Vec<f32> = self
            .intrinsics
            .iter()
            .flatten()
            .flatten()
            .copied()
            .collect();
        let e: Vec<f32> = self
            .cam_from_world
            .iter()
            .flatten()
            .flatten()
            .copied()
            .collect();
        save_f32(
            path.as_ref(),
            &[
                ("images", &self.images, vec![g.frames, 3, g.height, g.width]),
                ("depth", &self.depth, vec![g.frames, g.height, g.width]),
                ("intrinsics", &k, vec![g.frames, 3, 3]),
                ("cam_from_world", &e, vec![g.frames, 3, 4]),
            ],
            None,
        )
    }
}

/// Write f32 tensors as safetensors.
fn save_f32(
    path: &Path,
    tensors: &[(&str, &Vec<f32>, Vec<usize>)],
    metadata: Option<HashMap<String, String>>,
) -> Result<()> {
    use safetensors::tensor::{Dtype, TensorView};
    let bytes: Vec<Vec<u8>> = tensors
        .iter()
        .map(|(_, d, _)| d.iter().flat_map(|v| v.to_le_bytes()).collect())
        .collect();
    let views: Vec<(String, TensorView<'_>)> = tensors
        .iter()
        .zip(&bytes)
        .map(|((name, _, shape), b)| {
            Ok((
                name.to_string(),
                TensorView::new(Dtype::F32, shape.clone(), b)?,
            ))
        })
        .collect::<Result<_>>()?;
    safetensors::serialize_to_file(views, metadata, path)
        .with_context(|| format!("writing {}", path.display()))
}

/// Term weights (App. A).
#[derive(Debug, Clone, Copy)]
pub struct LossWeights {
    /// Camera-frame point maps.
    pub point: f32,
    /// Relative point maps.
    pub relative: f32,
    /// Unit pixel rays (intrinsics).
    pub ray: f32,
    /// Relative translations.
    pub translation: f32,
    /// Relative rotations (geodesic angle).
    pub rotation: f32,
    /// Surface normals.
    pub normal: f32,
    /// Quaternion-norm penalty.
    pub quaternion: f32,
}

impl Default for LossWeights {
    fn default() -> Self {
        Self {
            point: 10.0,
            relative: 10.0,
            ray: 1.0,
            translation: 1.0,
            rotation: 1.0,
            normal: 0.1,
            quaternion: 0.1,
        }
    }
}

/// Loss settings.
#[derive(Debug, Clone, Copy)]
pub struct LossOptions {
    /// Term weights.
    pub weights: LossWeights,
    /// Fraction of valid pixels with the largest error dropped from the point
    /// and relative terms (`Ω′`), per view / pair.
    pub trim: f32,
    /// Fraction of the most degenerate normal triangles dropped.
    pub normal_trim: f32,
    /// Relative depth range above which a 2×2 patch spans a discontinuity.
    pub discontinuity: f32,
    /// Ordered view pairs supervised on cameras, at most.
    pub max_pairs: usize,
    /// Views whose predicted quaternion is shorter leave the pair terms.
    pub min_quat_norm: f32,
}

impl Default for LossOptions {
    fn default() -> Self {
        Self {
            weights: LossWeights::default(),
            trim: 0.05,
            normal_trim: 0.1,
            discontinuity: 0.05,
            max_pairs: 1024,
            min_quat_norm: 0.5,
        }
    }
}

/// Shapes of the loss inputs for one geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LossLayout {
    /// Image-set geometry.
    pub geometry: Geometry,
    /// Camera pairs `P`.
    pub pairs: usize,
    /// Relative-point pairs (`N` for `N` views).
    pub rel_pairs: usize,
}

impl LossLayout {
    /// The layout of `g` under `opts`.
    pub fn new(g: Geometry, opts: &LossOptions) -> Self {
        let all = g.frames * (g.frames - 1);
        Self {
            geometry: g,
            pairs: all.min(opts.max_pairs),
            rel_pairs: if all == 0 { 0 } else { g.frames },
        }
    }

    fn normals(&self) -> bool {
        self.geometry.height >= 2 && self.geometry.width >= 2
    }

    fn patches(&self) -> usize {
        (self.geometry.height - 1) * (self.geometry.width - 1)
    }
}

/// The loss's terms, unweighted, and the weighted total.
#[derive(Debug, Clone, Copy, Default)]
pub struct Terms {
    /// `L_point`.
    pub point: f64,
    /// `L_relative`.
    pub relative: f64,
    /// `L_ray`.
    pub ray: f64,
    /// `L_trans`.
    pub translation: f64,
    /// `L_rot` (radians).
    pub rotation: f64,
    /// `L_normal` (radians).
    pub normal: f64,
    /// Quaternion penalty.
    pub quaternion: f64,
    /// Weighted sum.
    pub total: f64,
}

/// The stop-gradient inputs of one sample's loss at a prediction, plus the
/// host's evaluation of the loss there.
#[derive(Debug, Clone)]
pub struct Targets {
    /// Median depth ratio `s`.
    pub s: f32,
    /// Graph inputs by name.
    pub inputs: Vec<(String, Vec<f32>)>,
    /// The loss at the prediction the targets were built from.
    pub terms: Terms,
}

const EPS: f64 = 1e-12;

type V3 = [f64; 3];
type M3 = [[f64; 3]; 3];

fn norm(v: V3) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + EPS).sqrt()
}

/// `f(v) = v / ‖v‖ · log(1 + ‖v‖)`.
fn log_norm(v: V3) -> V3 {
    let n = norm(v);
    let k = (1.0 + n).ln() / n;
    [v[0] * k, v[1] * k, v[2] * k]
}

fn dist(a: V3, b: V3) -> f64 {
    norm([a[0] - b[0], a[1] - b[1], a[2] - b[2]])
}

fn mat_mul(a: &M3, b: &M3) -> M3 {
    let mut o = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            o[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    o
}

fn transpose(a: &M3) -> M3 {
    let mut o = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            o[i][j] = a[j][i];
        }
    }
    o
}

fn apply(r: &M3, v: V3) -> V3 {
    [
        r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
        r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
        r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
    ]
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Geodesic angle between rotations `a` and `b` (`atan2` form of
/// `arccos((tr(aᵀb) − 1) / 2)`).
fn rot_angle(a: &M3, b: &M3) -> f64 {
    let m = mat_mul(&transpose(a), b);
    let c = (m[0][0] + m[1][1] + m[2][2] - 1.0) * 0.5;
    let v = [m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1]];
    let s = 0.5 * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + EPS).sqrt();
    s.atan2(c)
}

/// Angle between two vectors (`atan2(‖a × b‖, a · b)`).
fn vec_angle(a: V3, b: V3) -> f64 {
    let c = cross(a, b);
    let s = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2] + EPS).sqrt();
    s.atan2(a[0] * b[0] + a[1] * b[1] + a[2] * b[2])
}

/// Camera-frame geometry of one side (prediction or ground truth).
struct Side {
    /// Points `[F][HW]` (normalized by the mean distance).
    points: Vec<Vec<V3>>,
    /// Unit rays `[F][HW]`.
    rays: Vec<Vec<V3>>,
    /// Camera-from-world rotations.
    rot: Vec<M3>,
    /// Translations (normalized like the points).
    trans: Vec<V3>,
    /// Raw camera-frame points `[F][HW]` (for normals).
    raw: Vec<Vec<V3>>,
}

fn side(
    g: Geometry,
    depth: &[f32],
    unproject: impl Fn(usize, usize, usize) -> V3,
    rot: Vec<M3>,
    trans: Vec<V3>,
    valid: &[bool],
) -> Result<(Side, f64)> {
    let hw = g.height * g.width;
    let mut raw = vec![Vec::with_capacity(hw); g.frames];
    let mut rays = vec![Vec::with_capacity(hw); g.frames];
    let (mut sum, mut count) = (0.0, 0usize);
    for f in 0..g.frames {
        for v in 0..g.height {
            for u in 0..g.width {
                let r = unproject(f, u, v);
                let d = depth[f * hw + v * g.width + u] as f64;
                let p = [r[0] * d, r[1] * d, r[2] * d];
                if valid[f * hw + v * g.width + u] {
                    sum += norm(p);
                    count += 1;
                }
                let n = norm(r);
                rays[f].push([r[0] / n, r[1] / n, r[2] / n]);
                raw[f].push(p);
            }
        }
    }
    ensure!(count > 0, "sample has no valid depth");
    let m = sum / count as f64;
    let points = raw
        .iter()
        .map(|view| {
            view.iter()
                .map(|p| [p[0] / m, p[1] / m, p[2] / m])
                .collect()
        })
        .collect();
    let trans = trans
        .iter()
        .map(|t| [t[0] / m, t[1] / m, t[2] / m])
        .collect();
    Ok((
        Side {
            points,
            rays,
            rot,
            trans,
            raw,
        },
        m,
    ))
}

impl Side {
    /// `(R_ij, t_ij)`: camera `i` frame → camera `j` frame.
    fn relative(&self, i: usize, j: usize) -> (M3, V3) {
        let r = mat_mul(&self.rot[j], &transpose(&self.rot[i]));
        let ri = apply(&r, self.trans[i]);
        let t = [
            self.trans[j][0] - ri[0],
            self.trans[j][1] - ri[1],
            self.trans[j][2] - ri[2],
        ];
        (r, t)
    }
}

/// The predicted side: pose encodings `[F, 9]` and depth `[F, H, W]`.
fn predicted(
    g: Geometry,
    pose: &[f32],
    depth: &[f32],
    valid: &[bool],
) -> Result<(Side, f64, Vec<f64>)> {
    let mut rot = Vec::new();
    let mut trans = Vec::new();
    let mut tans = Vec::new();
    let mut qnorm = Vec::new();
    for f in 0..g.frames {
        let e = &pose[f * POSE_DIM..(f + 1) * POSE_DIM];
        let q = [e[3], e[4], e[5], e[6]];
        let qn = q.iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
        ensure!(qn > 0.0, "zero predicted quaternion");
        qnorm.push((qn + EPS).sqrt());
        let r = quat_to_mat_f64([q[0] as f64, q[1] as f64, q[2] as f64, q[3] as f64]);
        rot.push(r);
        trans.push([e[0] as f64, e[1] as f64, e[2] as f64]);
        tans.push((((e[7] as f64) * 0.5).tan(), ((e[8] as f64) * 0.5).tan()));
    }
    let (hh, hw) = (g.height as f64 / 2.0, g.width as f64 / 2.0);
    let unproject = |f: usize, u: usize, v: usize| {
        let (th, tw) = tans[f];
        [(u as f64 - hw) / hw * tw, (v as f64 - hh) / hh * th, 1.0]
    };
    let (s, m) = side(g, depth, unproject, rot, trans, valid)?;
    Ok((s, m, qnorm))
}

fn quat_to_mat_f64(q: [f64; 4]) -> M3 {
    let [i, j, k, r] = q;
    let two_s = 2.0 / (i * i + j * j + k * k + r * r);
    [
        [
            1.0 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
        ],
        [
            two_s * (i * j + k * r),
            1.0 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
        ],
        [
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1.0 - two_s * (i * i + j * j),
        ],
    ]
}

/// The ground-truth side of `sample`.
fn ground_truth(sample: &Sample, valid: &[bool]) -> Result<Side> {
    let g = sample.geometry;
    let rot = sample
        .cam_from_world
        .iter()
        .map(|e| {
            let mut r = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    r[i][j] = e[i][j] as f64;
                }
            }
            r
        })
        .collect();
    let trans = sample
        .cam_from_world
        .iter()
        .map(|e| [e[0][3] as f64, e[1][3] as f64, e[2][3] as f64])
        .collect();
    let unproject = |f: usize, u: usize, v: usize| {
        let k = &sample.intrinsics[f];
        let y = (v as f64 - k[1][2] as f64) / k[1][1] as f64;
        let x = (u as f64 - k[0][2] as f64 - k[0][1] as f64 * y) / k[0][0] as f64;
        [x, y, 1.0]
    };
    Ok(side(g, &sample.depth, unproject, rot, trans, valid)?.0)
}

/// Keep all but the `trim` fraction of `idx` with the largest `err`.
fn trimmed(mut idx: Vec<usize>, err: impl Fn(usize) -> f64, trim: f32) -> Vec<usize> {
    let drop = ((idx.len() as f64) * trim as f64).floor() as usize;
    if drop == 0 {
        return idx;
    }
    idx.sort_by(|&a, &b| err(a).total_cmp(&err(b)));
    idx.truncate(idx.len() - drop);
    idx
}

/// Triangles of a 2×2 patch with corners `a b / c d`, each omitting one
/// corner, in the cyclic order `a → b → d → c`.
const TRIANGLES: [[usize; 3]; 4] = [[1, 3, 2], [0, 3, 2], [0, 1, 2], [0, 1, 3]];

fn triangle_normal(p: [V3; 4], t: [usize; 3]) -> V3 {
    let (a, b, c) = (p[t[0]], p[t[1]], p[t[2]]);
    cross(
        [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
        [c[0] - a[0], c[1] - a[1], c[2] - a[2]],
    )
}

fn patch(points: &[V3], w: usize, y: usize, x: usize) -> [V3; 4] {
    [
        points[y * w + x],
        points[y * w + x + 1],
        points[(y + 1) * w + x],
        points[(y + 1) * w + x + 1],
    ]
}

/// Build the stop-gradient inputs of `sample`'s loss at the prediction
/// (`pose` `[F, 9]`, `depth` `[F, H, W]`), drawing pairs from `rng`.
pub fn targets(
    sample: &Sample,
    pose: &[f32],
    depth: &[f32],
    layout: &LossLayout,
    opts: &LossOptions,
    rng: &mut Rng,
) -> Result<Targets> {
    let g = sample.geometry;
    ensure!(layout.geometry == g, "layout is for another geometry");
    let (f, h, w) = (g.frames, g.height, g.width);
    let hw = h * w;
    let valid: Vec<bool> = sample
        .depth
        .iter()
        .map(|d| d.is_finite() && *d > 0.0)
        .collect();
    let gt = ground_truth(sample, &valid)?;
    let (pr, _, qnorm) = predicted(g, pose, depth, &valid)?;

    // s = sg[median(Ẑ* / Ẑ)] over every valid pixel.
    let mut ratios: Vec<f64> = (0..f * hw)
        .filter(|&i| valid[i])
        .map(|i| gt.points[i / hw][i % hw][2] / pr.points[i / hw][i % hw][2])
        .filter(|r| r.is_finite())
        .collect();
    ensure!(!ratios.is_empty(), "no finite depth ratio");
    ratios.sort_by(f64::total_cmp);
    let s = median(&ratios);
    let scale = |v: V3| [v[0] * s, v[1] * s, v[2] * s];

    // Point term over Ω′_i.
    let mut pt_target = vec![0f32; f * hw * 3];
    let mut pt_mask = vec![0f32; f * hw];
    let (mut pt_sum, mut pt_n) = (0.0, 0usize);
    for i in 0..f {
        let tgt: Vec<V3> = gt.points[i].iter().map(|&p| log_norm(p)).collect();
        for (u, t) in tgt.iter().enumerate() {
            for c in 0..3 {
                pt_target[(i * hw + u) * 3 + c] = t[c] as f32;
            }
        }
        let err = |u: usize| dist(log_norm(scale(pr.points[i][u])), tgt[u]);
        let idx: Vec<usize> = (0..hw).filter(|&u| valid[i * hw + u]).collect();
        for u in trimmed(idx, err, opts.trim) {
            pt_mask[i * hw + u] = 1.0;
            pt_sum += err(u);
            pt_n += 1;
        }
    }

    // Ray term over Ω.
    let mut ray_target = vec![0f32; f * hw * 3];
    let mut ray_mask = vec![0f32; f * hw];
    let (mut ray_sum, mut ray_n) = (0.0, 0usize);
    for i in 0..f {
        for u in 0..hw {
            for c in 0..3 {
                ray_target[(i * hw + u) * 3 + c] = gt.rays[i][u][c] as f32;
            }
            if valid[i * hw + u] {
                ray_mask[i * hw + u] = 1.0;
                ray_sum += dist(pr.rays[i][u], gt.rays[i][u]);
                ray_n += 1;
            }
        }
    }

    let mut inputs: Vec<(String, Vec<f32>)> = vec![
        ("loss_s".into(), vec![s as f32]),
        (
            "loss_valid".into(),
            valid.iter().map(|&v| v as u8 as f32).collect(),
        ),
        (
            "loss_valid_inv".into(),
            vec![1.0 / valid.iter().filter(|&&v| v).count() as f32],
        ),
        ("loss_pt_target".into(), pt_target),
        ("loss_pt_mask".into(), pt_mask),
        ("loss_pt_inv".into(), vec![inv(pt_n)]),
        ("loss_ray_target".into(), ray_target),
        ("loss_ray_mask".into(), ray_mask),
        ("loss_ray_inv".into(), vec![inv(ray_n)]),
    ];
    let mut terms = Terms {
        point: mean(pt_sum, pt_n),
        ray: mean(ray_sum, ray_n),
        ..Terms::default()
    };

    let q_ok = |i: usize| qnorm[i] >= opts.min_quat_norm as f64;
    if layout.pairs > 0 {
        // Camera pairs: every ordered pair, or a random subset of `pairs`.
        let mut all: Vec<(usize, usize)> = (0..f)
            .flat_map(|i| (0..f).filter(move |&j| j != i).map(move |j| (i, j)))
            .collect();
        shuffle(&mut all, rng);
        all.truncate(layout.pairs);
        all.sort_unstable();
        let p = all.len();
        let (mut si, mut sj) = (vec![0f32; p * f], vec![0f32; p * f]);
        let mut tr_target = vec![0f32; p * 3];
        let mut rot_target = vec![0f32; p * 9];
        let mut pair_mask = vec![0f32; p];
        let (mut tr_sum, mut rot_sum, mut pn) = (0.0, 0.0, 0usize);
        for (k, &(i, j)) in all.iter().enumerate() {
            si[k * f + i] = 1.0;
            sj[k * f + j] = 1.0;
            let (rg, tg) = gt.relative(i, j);
            let tt = log_norm(tg);
            for c in 0..3 {
                tr_target[k * 3 + c] = tt[c] as f32;
                for d in 0..3 {
                    rot_target[k * 9 + c * 3 + d] = rg[c][d] as f32;
                }
            }
            if q_ok(i) && q_ok(j) {
                pair_mask[k] = 1.0;
                let (rp, tp) = pr.relative(i, j);
                tr_sum += dist(log_norm(scale(tp)), tt);
                rot_sum += rot_angle(&rp, &rg);
                pn += 1;
            }
        }
        terms.translation = mean(tr_sum, pn);
        terms.rotation = mean(rot_sum, pn);
        inputs.extend([
            ("loss_pair_i".into(), si),
            ("loss_pair_j".into(), sj),
            ("loss_tr_target".into(), tr_target),
            ("loss_rot_target".into(), rot_target),
            ("loss_pair_mask".into(), pair_mask),
            ("loss_pair_inv".into(), vec![inv(pn)]),
        ]);

        // Relative point maps on N random pairs, Ω′_ij per pair.
        let np = layout.rel_pairs;
        let (mut ri, mut rj) = (vec![0f32; np * f], vec![0f32; np * f]);
        let mut rel_target = vec![0f32; np * hw * 3];
        let mut rel_mask = vec![0f32; np * hw];
        let (mut rel_sum, mut rel_n) = (0.0, 0usize);
        for k in 0..np {
            let i = rng.int(0, f - 1);
            let mut j = rng.int(0, f - 2);
            if j >= i {
                j += 1;
            }
            ri[k * f + i] = 1.0;
            rj[k * f + j] = 1.0;
            let (rg, tg) = gt.relative(i, j);
            let tgt: Vec<V3> = gt.points[i]
                .iter()
                .map(|&x| {
                    let y = apply(&rg, x);
                    log_norm([y[0] + tg[0], y[1] + tg[1], y[2] + tg[2]])
                })
                .collect();
            for (u, t) in tgt.iter().enumerate() {
                for c in 0..3 {
                    rel_target[(k * hw + u) * 3 + c] = t[c] as f32;
                }
            }
            if !(q_ok(i) && q_ok(j)) {
                continue;
            }
            let (rp, tp) = pr.relative(i, j);
            let err = |u: usize| {
                let y = apply(&rp, pr.points[i][u]);
                dist(
                    log_norm(scale([y[0] + tp[0], y[1] + tp[1], y[2] + tp[2]])),
                    tgt[u],
                )
            };
            let idx: Vec<usize> = (0..hw).filter(|&u| valid[i * hw + u]).collect();
            for u in trimmed(idx, err, opts.trim) {
                rel_mask[k * hw + u] = 1.0;
                rel_sum += err(u);
                rel_n += 1;
            }
        }
        terms.relative = mean(rel_sum, rel_n);
        inputs.extend([
            ("loss_rel_i".into(), ri),
            ("loss_rel_j".into(), rj),
            ("loss_rel_target".into(), rel_target),
            ("loss_rel_mask".into(), rel_mask),
            ("loss_rel_inv".into(), vec![inv(rel_n)]),
        ]);
    }

    if layout.normals() {
        let q = layout.patches();
        let mut nrm_target = vec![0f32; 4 * f * q * 3];
        let mut nrm_mask = vec![0f32; 4 * f * q];
        let mut cands: Vec<(usize, f64)> = Vec::new();
        for i in 0..f {
            for y in 0..h - 1 {
                for x in 0..w - 1 {
                    let pidx = y * (w - 1) + x;
                    let corners = [
                        i * hw + y * w + x,
                        i * hw + y * w + x + 1,
                        i * hw + (y + 1) * w + x,
                        i * hw + (y + 1) * w + x + 1,
                    ];
                    let pts = patch(&gt.raw[i], w, y, x);
                    for (t, tri) in TRIANGLES.iter().enumerate() {
                        let n = triangle_normal(pts, *tri);
                        let slot = (t * f + i) * q + pidx;
                        for c in 0..3 {
                            nrm_target[slot * 3 + c] = n[c] as f32;
                        }
                        if !corners.iter().all(|&c| valid[c]) {
                            continue;
                        }
                        let ds: Vec<f64> =
                            corners.iter().map(|&c| sample.depth[c] as f64).collect();
                        let (lo, hi) = ds
                            .iter()
                            .fold((f64::MAX, f64::MIN), |(a, b), &d| (a.min(d), b.max(d)));
                        if hi > lo * (1.0 + opts.discontinuity as f64) {
                            continue;
                        }
                        let e = |a: usize, b: usize| dist(pts[tri[a]], pts[tri[b]]);
                        let longest = e(0, 1).max(e(1, 2)).max(e(0, 2));
                        cands.push((slot, norm(n) / (longest * longest).max(EPS)));
                    }
                }
            }
        }
        // Drop the most degenerate (smallest area / longest edge²) triangles.
        cands.sort_by(|a, b| b.1.total_cmp(&a.1));
        let keep = cands.len() - ((cands.len() as f64) * opts.normal_trim as f64).floor() as usize;
        let (lo, hi) = (1f64.to_radians(), 90f64.to_radians());
        let (mut n_sum, mut n_n) = (0.0, 0usize);
        for &(slot, _) in &cands[..keep] {
            nrm_mask[slot] = 1.0;
            let t = slot / (f * q);
            let i = (slot / q) % f;
            let pidx = slot % q;
            let (y, x) = (pidx / (w - 1), pidx % (w - 1));
            let pn = triangle_normal(patch(&pr.raw[i], w, y, x), TRIANGLES[t]);
            let gn = [
                nrm_target[slot * 3] as f64,
                nrm_target[slot * 3 + 1] as f64,
                nrm_target[slot * 3 + 2] as f64,
            ];
            n_sum += vec_angle(pn, gn).clamp(lo, hi);
            n_n += 1;
        }
        terms.normal = mean(n_sum, n_n);
        inputs.extend([
            ("loss_nrm_target".into(), nrm_target),
            ("loss_nrm_mask".into(), nrm_mask),
            ("loss_nrm_inv".into(), vec![inv(n_n)]),
        ]);
    }

    terms.quaternion = qnorm
        .iter()
        .map(|&n| (1.0 - n).max(0.0).powi(2))
        .sum::<f64>()
        / f as f64;
    let wt = &opts.weights;
    terms.total = wt.point as f64 * terms.point
        + wt.relative as f64 * terms.relative
        + wt.ray as f64 * terms.ray
        + wt.translation as f64 * terms.translation
        + wt.rotation as f64 * terms.rotation
        + wt.normal as f64 * terms.normal
        + wt.quaternion as f64 * terms.quaternion;
    Ok(Targets {
        s: s as f32,
        inputs,
        terms,
    })
}

fn median(sorted: &[f64]) -> f64 {
    // torch.median: the lower of the two middle values.
    sorted[(sorted.len() - 1) / 2]
}

fn inv(n: usize) -> f32 {
    if n == 0 { 0.0 } else { 1.0 / n as f32 }
}

fn mean(sum: f64, n: usize) -> f64 {
    if n == 0 { 0.0 } else { sum / n as f64 }
}

fn shuffle<T>(v: &mut [T], rng: &mut Rng) {
    for i in (1..v.len()).rev() {
        let j = rng.int(0, i);
        v.swap(i, j);
    }
}

/// The host loss at a prediction (convenience over [`targets`]).
pub fn host_terms(
    sample: &Sample,
    pose: &[f32],
    depth: &[f32],
    opts: &LossOptions,
    seed: u64,
) -> Result<Terms> {
    let layout = LossLayout::new(sample.geometry, opts);
    Ok(targets(sample, pose, depth, &layout, opts, &mut Rng::new(seed))?.terms)
}

// ── the loss in the graph ──────────────────────────────────────────────

/// Graph helpers over `[…, 3]` vectors.
struct L<'a, 'w> {
    n: &'a mut Net<'w>,
}

impl L<'_, '_> {
    fn dims(&mut self, x: HirNodeId) -> Vec<usize> {
        self.n.b.dims(x)
    }
    fn scalar(&mut self, name: &str, v: f32) -> HirNodeId {
        self.n.constant(&format!("loss.{name}"), vec![v], &[1])
    }
    /// Broadcast `s` (any shape of one element) to `like`'s shape.
    fn bcast(&mut self, s: HirNodeId, like: HirNodeId) -> HirNodeId {
        let d = self.dims(like);
        let mut g = self.n.b.g();
        let s = g.reshape_(s, vec![1; d.len()]);
        g.expand_(s, d.iter().map(|&v| v as i64).collect())
    }
    /// `x` with a trailing size-1 axis broadcast to `like`'s last axis.
    fn bcast_last(&mut self, x: HirNodeId, like: HirNodeId) -> HirNodeId {
        let d = self.dims(like);
        let mut g = self.n.b.g();
        let mut s: Vec<i64> = d[..d.len() - 1].iter().map(|&v| v as i64).collect();
        s.push(1);
        let x = g.reshape_(x, s);
        g.expand_(x, d.iter().map(|&v| v as i64).collect())
    }
    fn unary(&mut self, act: Activation, x: HirNodeId) -> HirNodeId {
        let s = self.n.b.g().shape(x).clone();
        self.n.b.g().activation(act, x, s)
    }
    fn binary(&mut self, op: BinaryOp, a: HirNodeId, b: HirNodeId) -> HirNodeId {
        let s = self.n.b.g().shape(a).clone();
        self.n.b.g().inner().mir(Op::Binary(op), vec![a, b], s)
    }
    /// `‖v‖` over the last axis (`+ ε` under the root).
    fn norm(&mut self, v: HirNodeId) -> HirNodeId {
        let eps = self.scalar("eps", EPS as f32);
        let sq = self.n.b.g().mul(v, v);
        let last = self.dims(v).len() - 1;
        let s = self.n.b.g().sum(sq, vec![last], false);
        let e = self.bcast(eps, s);
        let s = self.n.b.g().add(s, e);
        self.n.b.g().sqrt(s)
    }
    /// `f(v) = v · log(1 + ‖v‖) / ‖v‖`.
    fn log_norm(&mut self, v: HirNodeId) -> HirNodeId {
        let n = self.norm(v);
        let one = self.scalar("one", 1.0);
        let one = self.bcast(one, n);
        let l = self.n.b.g().add(one, n);
        let l = self.unary(Activation::Log, l);
        let k = self.n.b.g().div(l, n);
        let k = self.bcast_last(k, v);
        self.n.b.g().mul(v, k)
    }
    fn scale(&mut self, v: HirNodeId, s: HirNodeId) -> HirNodeId {
        let s = self.bcast(s, v);
        self.n.b.g().mul(v, s)
    }
    /// `Σ(e · mask) · inv`, `[1]`.
    fn masked_mean(&mut self, e: HirNodeId, mask: HirNodeId, inv: HirNodeId) -> HirNodeId {
        let x = self.n.b.g().mul(e, mask);
        let axes: Vec<usize> = (0..self.dims(x).len()).collect();
        let s = self.n.b.g().sum(x, axes, false);
        let s = self.n.b.g().reshape_(s, vec![1]);
        self.n.b.g().mul(s, inv)
    }
    fn comp(&mut self, v: HirNodeId, i: usize) -> HirNodeId {
        let r = self.dims(v).len() - 1;
        self.n.b.g().narrow_(v, r, i, 1)
    }
    fn cross(&mut self, a: HirNodeId, b: HirNodeId) -> HirNodeId {
        let (a0, a1, a2) = (self.comp(a, 0), self.comp(a, 1), self.comp(a, 2));
        let (b0, b1, b2) = (self.comp(b, 0), self.comp(b, 1), self.comp(b, 2));
        let mut g = self.n.b.g();
        let mut term = |p: HirNodeId, q: HirNodeId, r: HirNodeId, s: HirNodeId| {
            let x = g.mul(p, q);
            let y = g.mul(r, s);
            g.sub(x, y)
        };
        let c0 = term(a1, b2, a2, b1);
        let c1 = term(a2, b0, a0, b2);
        let c2 = term(a0, b1, a1, b0);
        let r = self.dims(a).len() - 1;
        self.n.b.g().concat_(vec![c0, c1, c2], r)
    }
    /// `atan2(‖a × b‖, a · b)` over the last axis.
    fn angle(&mut self, a: HirNodeId, b: HirNodeId) -> HirNodeId {
        let c = self.cross(a, b);
        let s = self.norm(c);
        let ab = self.n.b.g().mul(a, b);
        let last = self.dims(a).len() - 1;
        let d = self.n.b.g().sum(ab, vec![last], false);
        self.binary(BinaryOp::Atan2, s, d)
    }
    /// Camera-from-world rotations `[F, 3, 3]` of quaternions `[F, 4]`.
    fn rotations(&mut self, q: HirNodeId) -> HirNodeId {
        let f = self.dims(q)[0];
        let c: Vec<HirNodeId> = (0..4).map(|k| self.n.b.g().narrow_(q, 1, k, 1)).collect();
        let (i, j, k, r) = (c[0], c[1], c[2], c[3]);
        let two = self.scalar("two", 2.0);
        let one = self.scalar("one", 1.0);
        let mut g = self.n.b.g();
        let qq = g.mul(q, q);
        let n2 = g.sum(qq, vec![1], true);
        let two = g.reshape_(two, vec![1, 1]);
        let two = g.expand_(two, vec![f as i64, 1]);
        let one = g.reshape_(one, vec![1, 1]);
        let one = g.expand_(one, vec![f as i64, 1]);
        let ts = g.div(two, n2);
        let mut prod = |a: HirNodeId, b: HirNodeId| g.mul(a, b);
        let (ii, jj, kk) = (prod(i, i), prod(j, j), prod(k, k));
        let (ij, ik, jk) = (prod(i, j), prod(i, k), prod(j, k));
        let (ir, jr, kr) = (prod(i, r), prod(j, r), prod(k, r));
        let diag = |g: &mut rlx_ir::hir::HirMut<'_>, a: HirNodeId, b: HirNodeId| {
            let s = g.add(a, b);
            let s = g.mul(ts, s);
            g.sub(one, s)
        };
        let off = |g: &mut rlx_ir::hir::HirMut<'_>, a: HirNodeId, b: HirNodeId, plus: bool| {
            let s = if plus { g.add(a, b) } else { g.sub(a, b) };
            g.mul(ts, s)
        };
        let e = [
            diag(&mut g, jj, kk),
            off(&mut g, ij, kr, false),
            off(&mut g, ik, jr, true),
            off(&mut g, ij, kr, true),
            diag(&mut g, ii, kk),
            off(&mut g, jk, ir, false),
            off(&mut g, ik, jr, false),
            off(&mut g, jk, ir, true),
            diag(&mut g, ii, jj),
        ];
        let m = g.concat_(e.to_vec(), 1);
        g.reshape_(m, vec![f as i64, 3, 3])
    }
    /// Rows of `x` `[F, …]` picked by the one-hot `sel` `[P, F]`.
    fn pick(&mut self, sel: HirNodeId, x: HirNodeId) -> HirNodeId {
        let d = self.dims(x);
        let p = self.dims(sel)[0];
        let rest: usize = d[1..].iter().product();
        let mut g = self.n.b.g();
        let flat = g.reshape_(x, vec![d[0] as i64, rest as i64]);
        let y = g.mm(sel, flat);
        let mut shape = vec![p as i64];
        shape.extend(d[1..].iter().map(|&v| v as i64));
        g.reshape_(y, shape)
    }
    /// `(R_ij, t_ij)` `[P, 3, 3]`, `[P, 3]` for the pairs `(si, sj)`.
    fn relative(
        &mut self,
        si: HirNodeId,
        sj: HirNodeId,
        rot: HirNodeId,
        t: HirNodeId,
    ) -> (HirNodeId, HirNodeId) {
        let ri = self.pick(si, rot);
        let rj = self.pick(sj, rot);
        let ti = self.pick(si, t);
        let tj = self.pick(sj, t);
        let p = self.dims(ri)[0];
        let mut g = self.n.b.g();
        let rit = g.transpose_(ri, vec![0, 2, 1]);
        let rij = g.mm(rj, rit);
        let ti = g.reshape_(ti, vec![p as i64, 3, 1]);
        let rt = g.mm(rij, ti);
        let rt = g.reshape_(rt, vec![p as i64, 3]);
        (rij, g.sub(tj, rt))
    }
}

/// The weighted loss `[1]` of predictions `pose` `[F, 9]` and `depth`
/// `[F, H, W]`, reading the [`targets`] inputs.
pub fn loss_graph(
    n: &mut Net<'_>,
    pose: HirNodeId,
    depth: HirNodeId,
    layout: &LossLayout,
    opts: &LossOptions,
) -> Result<HirNodeId> {
    let g = layout.geometry;
    let (f, h, w) = (g.frames, g.height, g.width);
    let hw = h * w;
    let wt = opts.weights;
    let mut l = L { n };
    let input = |l: &mut L<'_, '_>, name: &str, dims: &[usize]| l.n.b.input(name, dims);
    let s = input(&mut l, "loss_s", &[1]);
    let valid = input(&mut l, "loss_valid", &[f, hw]);
    let valid_inv = input(&mut l, "loss_valid_inv", &[1]);

    // Predicted rays K⁻¹ũ = ((u − W/2)/(W/2)·tan(fov_w/2), (v − H/2)/(H/2)·tan(fov_h/2), 1).
    let fov = l.n.b.g().narrow_(pose, 1, 7, 2);
    let halfc = l.scalar("half", 0.5);
    let halfc = l.bcast(halfc, fov);
    let half = l.n.b.g().mul(fov, halfc);
    let sin = l.unary(Activation::Sin, half);
    let cos = l.unary(Activation::Cos, half);
    let tan = l.n.b.g().div(sin, cos);
    let (gx, gy): (Vec<f32>, Vec<f32>) = (0..hw)
        .map(|p| {
            let (v, u) = ((p / w) as f32, (p % w) as f32);
            let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
            ((u - cx) / cx, (v - cy) / cy)
        })
        .unzip();
    let gx = l.n.constant(&format!("loss.gx.{h}x{w}"), gx, &[1, hw]);
    let gy = l.n.constant(&format!("loss.gy.{h}x{w}"), gy, &[1, hw]);
    let ones =
        l.n.constant(&format!("loss.ones.{f}x{hw}"), vec![1.0; f * hw], &[f, hw]);
    let (rx, ry) = {
        let mut gr = l.n.b.g();
        let th = gr.narrow_(tan, 1, 0, 1);
        let tw = gr.narrow_(tan, 1, 1, 1);
        let th = gr.expand_(th, vec![f as i64, hw as i64]);
        let tw = gr.expand_(tw, vec![f as i64, hw as i64]);
        let gx = gr.expand_(gx, vec![f as i64, hw as i64]);
        let gy = gr.expand_(gy, vec![f as i64, hw as i64]);
        (gr.mul(gx, tw), gr.mul(gy, th))
    };
    let d = l.n.b.g().reshape_(depth, vec![f as i64, hw as i64]);
    let ray = {
        let mut gr = l.n.b.g();
        let parts: Vec<HirNodeId> = [rx, ry, ones]
            .iter()
            .map(|&c| gr.reshape_(c, vec![f as i64, hw as i64, 1]))
            .collect();
        gr.concat_(parts, 2)
    };
    let x = {
        let d3 = l.bcast_last(d, ray);
        l.n.b.g().mul(ray, d3)
    };
    // Mean point distance over valid pixels; X̂ = X / m.
    let xn = l.norm(x);
    let m = l.masked_mean(xn, valid, valid_inv);
    let one = l.scalar("one", 1.0);
    let inv_m = l.n.b.g().div(one, m);
    let xh = l.scale(x, inv_m);
    let mut total = l.scalar("zero", 0.0);
    let mut add = |l: &mut L<'_, '_>, term: HirNodeId, weight: f32| {
        let k = l.scalar(&format!("w{weight}"), weight);
        let t = l.n.b.g().mul(term, k);
        total = l.n.b.g().add(total, t);
    };

    // Points.
    {
        let tgt = input(&mut l, "loss_pt_target", &[f, hw, 3]);
        let mask = input(&mut l, "loss_pt_mask", &[f, hw]);
        let inv = input(&mut l, "loss_pt_inv", &[1]);
        let p = l.scale(xh, s);
        let p = l.log_norm(p);
        let e = l.n.b.g().sub(p, tgt);
        let e = l.norm(e);
        let t = l.masked_mean(e, mask, inv);
        add(&mut l, t, wt.point);
    }
    // Rays.
    {
        let tgt = input(&mut l, "loss_ray_target", &[f, hw, 3]);
        let mask = input(&mut l, "loss_ray_mask", &[f, hw]);
        let inv = input(&mut l, "loss_ray_inv", &[1]);
        let rn = l.norm(ray);
        let rn = l.bcast_last(rn, ray);
        let r = l.n.b.g().div(ray, rn);
        let e = l.n.b.g().sub(r, tgt);
        let e = l.norm(e);
        let t = l.masked_mean(e, mask, inv);
        add(&mut l, t, wt.ray);
    }
    let q = l.n.b.g().narrow_(pose, 1, 3, 4);
    if layout.pairs > 0 {
        let p = layout.pairs;
        let rot = l.rotations(q);
        let t = l.n.b.g().narrow_(pose, 1, 0, 3);
        let inv_m3 = l.bcast(inv_m, t);
        let th = l.n.b.g().mul(t, inv_m3);
        let si = input(&mut l, "loss_pair_i", &[p, f]);
        let sj = input(&mut l, "loss_pair_j", &[p, f]);
        let tr_tgt = input(&mut l, "loss_tr_target", &[p, 3]);
        let rot_tgt = input(&mut l, "loss_rot_target", &[p, 3, 3]);
        let pmask = input(&mut l, "loss_pair_mask", &[p]);
        let pinv = input(&mut l, "loss_pair_inv", &[1]);
        let (rij, tij) = l.relative(si, sj, rot, th);
        // Translation.
        let ts = l.scale(tij, s);
        let ts = l.log_norm(ts);
        let e = l.n.b.g().sub(ts, tr_tgt);
        let e = l.norm(e);
        let tt = l.masked_mean(e, pmask, pinv);
        add(&mut l, tt, wt.translation);
        // Rotation: atan2(‖vee(M − Mᵀ)‖ / 2, (tr M − 1) / 2), M = R_ijᵀ R*_ij.
        let mm = {
            let mut gr = l.n.b.g();
            let rt = gr.transpose_(rij, vec![0, 2, 1]);
            let mm = gr.mm(rt, rot_tgt);
            gr.reshape_(mm, vec![p as i64, 9])
        };
        let e: Vec<HirNodeId> = (0..9).map(|k| l.n.b.g().narrow_(mm, 1, k, 1)).collect();
        let halfp = l.scalar("half", 0.5);
        let halfp = l.bcast(halfp, e[0]);
        let onep = l.scalar("one", 1.0);
        let onep = l.bcast(onep, e[0]);
        let (cosv, vee) = {
            let mut gr = l.n.b.g();
            let tr = gr.add(e[0], e[4]);
            let tr = gr.add(tr, e[8]);
            let c = gr.sub(tr, onep);
            let c = gr.mul(c, halfp);
            let v0 = gr.sub(e[7], e[5]);
            let v1 = gr.sub(e[2], e[6]);
            let v2 = gr.sub(e[3], e[1]);
            (c, gr.concat_(vec![v0, v1, v2], 1))
        };
        let sv = l.norm(vee);
        let sv = l.n.b.g().reshape_(sv, vec![p as i64, 1]);
        let sv = l.n.b.g().mul(sv, halfp);
        let ang = l.binary(BinaryOp::Atan2, sv, cosv);
        let ang = l.n.b.g().reshape_(ang, vec![p as i64]);
        let rt = l.masked_mean(ang, pmask, pinv);
        add(&mut l, rt, wt.rotation);

        // Relative point maps.
        let np = layout.rel_pairs;
        let ri = input(&mut l, "loss_rel_i", &[np, f]);
        let rj = input(&mut l, "loss_rel_j", &[np, f]);
        let tgt = input(&mut l, "loss_rel_target", &[np, hw, 3]);
        let mask = input(&mut l, "loss_rel_mask", &[np, hw]);
        let inv = input(&mut l, "loss_rel_inv", &[1]);
        let (rr, tr) = l.relative(ri, rj, rot, th);
        let xi = l.pick(ri, xh);
        let y = {
            let mut gr = l.n.b.g();
            let rt = gr.transpose_(rr, vec![0, 2, 1]);
            let y = gr.mm(xi, rt);
            let tr = gr.reshape_(tr, vec![np as i64, 1, 3]);
            let tr = gr.expand_(tr, vec![np as i64, hw as i64, 3]);
            gr.add(y, tr)
        };
        let y = l.scale(y, s);
        let y = l.log_norm(y);
        let e = l.n.b.g().sub(y, tgt);
        let e = l.norm(e);
        let t = l.masked_mean(e, mask, inv);
        add(&mut l, t, wt.relative);
    }
    if layout.normals() {
        let qn = layout.patches();
        let tgt = input(&mut l, "loss_nrm_target", &[4, f, qn, 3]);
        let mask = input(&mut l, "loss_nrm_mask", &[4, f, qn]);
        let inv = input(&mut l, "loss_nrm_inv", &[1]);
        let xg = l.n.b.g().reshape_(x, vec![f as i64, h as i64, w as i64, 3]);
        let corner = |l: &mut L<'_, '_>, dy: usize, dx: usize| {
            let mut gr = l.n.b.g();
            let c = gr.narrow_(xg, 1, dy, h - 1);
            let c = gr.narrow_(c, 2, dx, w - 1);
            gr.reshape_(c, vec![f as i64, qn as i64, 3])
        };
        let pts = [
            corner(&mut l, 0, 0),
            corner(&mut l, 0, 1),
            corner(&mut l, 1, 0),
            corner(&mut l, 1, 1),
        ];
        let mut normals = Vec::new();
        for tri in TRIANGLES {
            let (a, b, c) = (pts[tri[0]], pts[tri[1]], pts[tri[2]]);
            let e1 = l.n.b.g().sub(b, a);
            let e2 = l.n.b.g().sub(c, a);
            let nn = l.cross(e1, e2);
            normals.push(l.n.b.g().reshape_(nn, vec![1, f as i64, qn as i64, 3]));
        }
        let nn = l.n.b.g().concat_(normals, 0);
        let ang = l.angle(nn, tgt);
        let lo = l.scalar("deg1", 1f32.to_radians());
        let lo = l.bcast(lo, ang);
        let hi = l.scalar("deg90", 90f32.to_radians());
        let hi = l.bcast(hi, ang);
        let ang = l.binary(BinaryOp::Max, ang, lo);
        let ang = l.binary(BinaryOp::Min, ang, hi);
        let t = l.masked_mean(ang, mask, inv);
        add(&mut l, t, wt.normal);
    }
    // ‖q‖ penalty: mean over views of max(0, 1 − ‖q‖)².
    {
        let qn = l.norm(q);
        let one = l.scalar("one", 1.0);
        let one = l.bcast(one, qn);
        let gap = l.n.b.g().sub(one, qn);
        let gap = l.n.b.g().relu(gap);
        let sq = l.n.b.g().mul(gap, gap);
        let t = l.n.b.g().mean(sq, vec![0], true);
        let t = l.n.b.g().reshape_(t, vec![1]);
        add(&mut l, t, wt.quaternion);
    }
    Ok(total)
}

// ── the training graph ──────────────────────────────────────────────────

/// The training graph of one geometry: images (or a frozen encoder's `x₀`),
/// the detached state and gate in; the loss out.
pub fn training_graph(
    model: &Model,
    w: &Weights,
    layout: &LossLayout,
    opts: &LossOptions,
    train_encoder: bool,
) -> Result<Built> {
    let g = layout.geometry;
    let (f, t, c) = (g.frames, model.tokens(g), model.config.embed_dim);
    let mut n = Net::new("loopmap_train", w);
    let x0 = if train_encoder {
        let images = n.b.input("images", &[f, 3, g.height, g.width]);
        model.encode(&mut n, images, g, true)?
    } else {
        n.b.input("x0", &[f, t, c])
    };
    let z = n.b.input("z", &[f, t, c]);
    let gate = n.b.input("gate", &[f]);
    let a = model.fuse(&mut n, x0, z, gate, g)?;
    let pass = model.aggregate(&mut n, a, g)?;
    let last = *pass.cached.last().expect("final layer is cached");
    let pose = model.camera_head(&mut n, last, g)?;
    let pts = model.config.patch_token_start();
    let layers: Vec<HirNodeId> = pass
        .cached
        .iter()
        .map(|&l| n.b.g().narrow_(l, 1, pts, t - pts))
        .collect();
    let depth = model.dense_head(&mut n, &layers, g)?;
    let loss = loss_graph(&mut n, pose, depth, layout, opts)?;
    n.finish(vec![loss])
}

/// A standalone loss graph over `pose` and `depth` inputs (tests, tools).
pub fn loss_only_graph(w: &Weights, layout: &LossLayout, opts: &LossOptions) -> Result<Built> {
    let g = layout.geometry;
    let mut n = Net::new("loopmap_loss", w);
    let pose = n.b.input("pose", &[g.frames, POSE_DIM]);
    let depth = n.b.input("depth", &[g.frames, g.height, g.width]);
    let loss = loss_graph(&mut n, pose, depth, layout, opts)?;
    n.finish(vec![loss])
}

/// Param nodes of `graph` by name.
pub fn param_nodes(graph: &Graph) -> HashMap<String, NodeId> {
    graph
        .nodes()
        .iter()
        .filter_map(|n| match &n.op {
            Op::Param { name } => Some((name.clone(), n.id)),
            _ => None,
        })
        .collect()
}

/// Whether a builder parameter is trained (not a host constant).
pub fn is_trainable(name: &str) -> bool {
    !name.starts_with(CONST_PREFIX)
}

// ── random-depth detached training ──────────────────────────────────────

/// Training settings (App. B defaults, scaled by the caller).
#[derive(Debug, Clone, Copy)]
pub struct TrainOptions {
    /// `K_train`: passes drawn uniformly from `1..=k_train` per step.
    pub k_train: usize,
    /// Peak learning rate.
    pub lr: f32,
    /// Decoupled weight decay.
    pub weight_decay: f32,
    /// Adam β₂ (β₁ = 0.9).
    pub beta2: f32,
    /// Gradient-norm clip.
    pub clip: f32,
    /// Linear warmup steps.
    pub warmup: usize,
    /// Final linear-decay steps (warmup–stable–decay).
    pub decay: usize,
    /// Total steps (drives the schedule).
    pub steps: usize,
    /// Muon on matrices (single geometry only: its state does not move
    /// between the per-geometry graphs).
    pub muon: bool,
    /// Train the image encoder too (otherwise `x₀` is computed forward only).
    pub train_encoder: bool,
    /// Loss settings.
    pub loss: LossOptions,
    /// Seed of the depth / pair draws.
    pub seed: u64,
    /// Backend.
    pub device: Device,
}

impl Default for TrainOptions {
    fn default() -> Self {
        Self {
            k_train: 4,
            lr: 1e-5,
            weight_decay: 0.05,
            beta2: 0.95,
            clip: 1.0,
            warmup: 3500,
            decay: 14000,
            steps: 70_000,
            muon: false,
            train_encoder: true,
            loss: LossOptions::default(),
            seed: 0,
            device: Device::Cpu,
        }
    }
}

/// What one step did.
#[derive(Debug, Clone)]
pub struct StepReport {
    /// Step index.
    pub step: usize,
    /// Passes of this step's trajectory (`k`).
    pub k: usize,
    /// The graph's loss.
    pub loss: f32,
    /// The host's terms at the same prediction.
    pub terms: Terms,
    /// Learning rate used.
    pub lr: f32,
    /// Wall-clock milliseconds.
    pub ms: f64,
}

/// Random-depth detached post-training of a LoopMap checkpoint.
pub struct RddTrainer {
    lm: LoopMap,
    opts: TrainOptions,
    banks: HashMap<Geometry, Trainer<'static>>,
    active: Option<Geometry>,
    trainable: BTreeMap<String, Vec<f32>>,
    rng: Rng,
    step: usize,
}

impl RddTrainer {
    /// Start from the checkpoint loaded in `lm` (its device runs the
    /// detached passes; `opts.device` runs the training graph).
    pub fn new(lm: LoopMap, opts: TrainOptions) -> Result<Self> {
        ensure!(opts.k_train >= 1, "k_train must be at least 1");
        Ok(Self {
            lm,
            rng: Rng::new(opts.seed),
            opts,
            banks: HashMap::new(),
            active: None,
            trainable: BTreeMap::new(),
            step: 0,
        })
    }

    /// The inference model, synced to the trained weights.
    pub fn loopmap(&mut self) -> &mut LoopMap {
        &mut self.lm
    }

    /// Steps taken.
    pub fn steps(&self) -> usize {
        self.step
    }

    /// The trainable parameters by builder name.
    pub fn params(&self) -> &BTreeMap<String, Vec<f32>> {
        &self.trainable
    }

    /// One step on `sample`, with `k` drawn from `1..=k_train`.
    pub fn step(&mut self, sample: &Sample) -> Result<StepReport> {
        let k = self.rng.int(1, self.opts.k_train);
        self.step_with_k(sample, k)
    }

    /// One step on `sample` through exactly `k` passes (`k − 1` detached).
    pub fn step_with_k(&mut self, sample: &Sample, k: usize) -> Result<StepReport> {
        let t0 = std::time::Instant::now();
        let g = sample.geometry;
        ensure!(k >= 1, "k must be at least 1");
        let layout = LossLayout::new(g, &self.opts.loss);
        self.activate(&layout)?;

        // Detached history: k − 1 passes forward, then pass k decoded for
        // the stop-gradient targets (same weights as the training graph).
        let mut state = self.lm.encode(&sample.images, g)?;
        for _ in 0..k {
            self.lm.step(&mut state)?;
        }
        let pred = self.lm.decode(&state)?;
        let (z_prev, gate_prev) = state.last_input().context("no pass ran")?;
        let tg = targets(
            sample,
            &pred.pose_enc,
            &pred.depth,
            &layout,
            &self.opts.loss,
            &mut self.rng,
        )?;
        let mut inputs = tg.inputs;
        if self.opts.train_encoder {
            inputs.push(("images".into(), normalize(&sample.images, g)));
        } else {
            inputs.push(("x0".into(), state.x0.clone()));
        }
        inputs.push(("z".into(), z_prev.to_vec()));
        inputs.push(("gate".into(), gate_prev.to_vec()));
        let trainer = self.banks.get_mut(&g).expect("activated");
        let m = trainer.step(&mut |_, _| inputs.clone())?;
        ensure!(m.loss.is_finite(), "non-finite loss at step {}", self.step);
        let params = trainer.params();
        for (name, v) in &params {
            self.trainable.insert(name.clone(), v.clone());
        }
        self.lm.set_params(&params);
        self.step += 1;
        Ok(StepReport {
            step: self.step - 1,
            k,
            loss: m.loss,
            terms: tg.terms,
            lr: m.lr,
            ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }

    /// Make the trainer of `layout`'s geometry current, moving the optimizer
    /// state from the previous one.
    fn activate(&mut self, layout: &LossLayout) -> Result<()> {
        let g = layout.geometry;
        if self.active == Some(g) {
            return Ok(());
        }
        if self.opts.muon && self.active.is_some() {
            bail!("Muon trains one geometry per run (its state does not move between geometries)");
        }
        let carried: Option<Checkpoint> = self
            .active
            .and_then(|a| self.banks.get(&a))
            .map(|t| t.checkpoint());
        if !self.banks.contains_key(&g) {
            let model = self.lm.model().clone();
            let built = training_graph(
                &model,
                self.lm.weights(),
                layout,
                &self.opts.loss,
                self.opts.train_encoder,
            )?;
            let nodes = param_nodes(&built.graph);
            let mut wrt: Vec<ParamSlot> = nodes
                .into_iter()
                .filter(|(name, _)| is_trainable(name))
                .map(|(name, node)| ParamSlot { name, node })
                .collect();
            wrt.sort_by(|a, b| a.name.cmp(&b.name));
            let mut params = built.params;
            for (name, v) in &self.trainable {
                if let Some(p) = params.get_mut(name) {
                    p.clone_from(v);
                }
            }
            if self.trainable.is_empty() {
                for slot in &wrt {
                    self.trainable
                        .insert(slot.name.clone(), params[&slot.name].clone());
                }
            }
            let o = &self.opts;
            let mut cfg = DpConfig::new(o.lr)
                .device(o.device)
                .weight_decay(o.weight_decay)
                .clip(o.clip)
                .warmup(o.warmup)
                .warmup_stable_decay(o.decay, 0.0);
            cfg.adam.beta2 = o.beta2;
            if o.muon {
                cfg = cfg.muon();
            }
            let trainer = Trainer::new(built.graph, &wrt, &params, o.steps.max(1), None, &cfg)?;
            self.banks.insert(g, trainer);
        }
        if let Some(ck) = carried {
            self.banks.get_mut(&g).expect("inserted").restore(&ck);
        }
        self.active = Some(g);
        Ok(())
    }

    /// Write the trained checkpoint (`model.safetensors` + `config.json`,
    /// the released names) to `dir`.
    pub fn export(&self, dir: impl AsRef<Path>) -> Result<()> {
        export_checkpoint(
            self.lm.weights(),
            &self.lm.model().config,
            &self.trainable,
            dir.as_ref(),
        )
    }
}

/// Fold builder parameters back into checkpoint tensors and write
/// `model.safetensors` + `config.json` to `dir`: `X.weight.t` is transposed
/// back, `X.weight.{i}` / `X.bias.{i}` are the row blocks of a fused `qkv`;
/// every other name is the checkpoint's own. Tensors without a trained
/// value keep the checkpoint's.
pub fn export_checkpoint(
    base: &Weights,
    config: &LoopMapConfig,
    trained: &BTreeMap<String, Vec<f32>>,
    dir: &Path,
) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let mut out: BTreeMap<String, (Vec<f32>, Vec<usize>)> = base
        .names()
        .into_iter()
        .map(|n| (n.to_string(), base.get(n).expect("listed").clone()))
        .collect();
    for (name, v) in trained {
        if let Some(key) = name.strip_suffix(".weight.t") {
            let key = format!("{key}.weight");
            let (data, shape) = out.get_mut(&key).with_context(|| format!("no {key}"))?;
            let (o, i) = (shape[0], shape[1]);
            ensure!(v.len() == o * i, "{name} has {} values", v.len());
            for r in 0..o {
                for c in 0..i {
                    data[r * i + c] = v[c * o + r];
                }
            }
            continue;
        }
        if let Some((key, part)) = split_part(name, ".weight.") {
            let key = format!("{key}.weight");
            let (data, shape) = out.get_mut(&key).with_context(|| format!("no {key}"))?;
            let (o, i) = (shape[0], shape[1]);
            let n = o / 3;
            ensure!(v.len() == n * i, "{name} has {} values", v.len());
            for r in 0..n {
                for c in 0..i {
                    data[(part * n + r) * i + c] = v[c * n + r];
                }
            }
            continue;
        }
        if let Some((key, part)) = split_part(name, ".bias.") {
            let key = format!("{key}.bias");
            let (data, _) = out.get_mut(&key).with_context(|| format!("no {key}"))?;
            let n = data.len() / 3;
            ensure!(v.len() == n, "{name} has {} values", v.len());
            data[part * n..(part + 1) * n].copy_from_slice(v);
            continue;
        }
        let (data, _) = out
            .get_mut(name)
            .with_context(|| format!("no checkpoint tensor {name}"))?;
        ensure!(
            data.len() == v.len(),
            "{name}: {} vs {} values",
            data.len(),
            v.len()
        );
        data.copy_from_slice(v);
    }
    let tensors: Vec<(&str, &Vec<f32>, Vec<usize>)> = out
        .iter()
        .map(|(n, (d, s))| (n.as_str(), d, s.clone()))
        .collect();
    save_f32(&dir.join("model.safetensors"), &tensors, None)?;
    let cfg = serde_json::json!({
        "patch_size": config.patch_size,
        "embed_dim": config.embed_dim,
        "depth": config.depth,
        "num_heads": config.num_heads,
        "mlp_ratio": config.mlp_ratio,
        "num_register_tokens": config.num_register_tokens,
        "register_attention_block_indices": config.register_attention_block_indices,
        "cached_layer_indices": config.cached_layer_indices,
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&cfg)? + "\n",
    )?;
    Ok(())
}

/// `("a.b.qkv", 1)` from `"a.b.qkv.weight.1"` with `sep = ".weight."`.
fn split_part<'a>(name: &'a str, sep: &str) -> Option<(&'a str, usize)> {
    let (key, part) = name.rsplit_once(sep)?;
    let part: usize = part.parse().ok()?;
    (part < 3).then_some((key, part))
}

/// A forward-only compile of a [`Built`] graph (loss evaluation in tests).
pub fn compile_forward(built: Built, device: Device) -> rlx_runtime::CompiledGraph {
    let opts = rlx_core::flow_bridge::compile_options_for_profile(
        &rlx_flow::CompileProfile::encoder(),
        device,
    );
    let mut c = rlx_runtime::Session::new(device).compile_with(built.graph, &opts);
    rlx_core::flow_util::attach_built_params(&mut c, built.params, &[]);
    c
}
