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

//! Sliding-window bundle adjustment (port of OrthoSLAM `backend.cpp`,
//! `linearization.cpp`, `landmark_block.h`, `geometry.h`, `window_state.h`,
//! and Basalt's `marg_helper.cpp`; BSD-3-Clause, OrthoSLAM contributors and
//! Vladyslav Usenko and Nikolaus Demmel).
//!
//! Levenberg-Marquardt on the QR-reduced pose system: every landmark block
//! eliminates its three parameters by Householder QR, relative poses are
//! linearized at first estimates, non-keyframes are dropped and keyframes are
//! marginalized into a square-root prior. Two landmark types: free points
//! (host-relative stereographic bearing + inverse distance) and orthophoto
//! cells (a vertical line at the cell centre with an XY correction and a
//! height). The gauge is the altitude of the first frame.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use nalgebra::{DMatrix, DVector, Matrix2x3, Matrix4x3, SMatrix};
use rayon::prelude::*;

use crate::camera::{Pinhole, stereo_project, stereo_unproject};
use crate::imu::{ImuMeasurement, PoseVelBiasState, StateWithLin, Vec15};
use crate::lie::{Mat3, Mat4, Mat6, SE3, SO3, Vec2, Vec3, Vec4, Vec6, hat, right_jacobian_inv};

pub type FrameId = i64;
pub type LandmarkId = i64;

pub const POSE_SIZE: usize = 6;
pub const STATE_SIZE: usize = 15;

type Mat26 = SMatrix<f64, 2, 6>;
type Mat15x30 = SMatrix<f64, 15, 30>;

// ------------------------------------------------------------------ state

/// Free landmark: the point in the host camera frame is
/// `unproject(direction) / inv_dist` (stereographic bearing).
#[derive(Debug, Clone)]
pub struct FreeLandmark {
    pub id: LandmarkId,
    pub host: FrameId,
    pub direction: Vec2,
    pub inv_dist: f64,
    /// Includes the host observation.
    pub obs: BTreeMap<FrameId, Vec2>,
    backup: (Vec2, f64),
}

/// Orthophoto cell: state `(dX, dY, Z)`, world point `[xy + dxy, Z]`.
#[derive(Debug, Clone)]
pub struct MapLandmark {
    pub id: LandmarkId,
    pub xy: Vec2,
    pub state: Vec3,
    pub sigma_xy: f64,
    /// `(height, sigma)`: DSM heights or a height anchor.
    pub z_prior: Option<(f64, f64)>,
    /// Observations in window frames only.
    pub obs: BTreeMap<FrameId, Vec2>,
    backup: Vec3,
}

impl MapLandmark {
    pub fn point(&self) -> Vec3 {
        Vec3::new(
            self.xy.x + self.state.x,
            self.xy.y + self.state.y,
            self.state.z,
        )
    }
}

/// Measured attitude as a 2-DoF tilt prior.
#[derive(Debug, Clone, Copy)]
pub struct TiltPrior {
    /// World up expressed in the body frame.
    pub up_body: Vec3,
    /// rad
    pub sigma: f64,
}

/// Full-pose prior; an infinite position sigma leaves that axis unmeasured.
#[derive(Debug, Clone, Copy)]
pub struct PosePrior {
    pub t_ref: SE3,
    pub sigma_rot: f64,
    pub sigma_pos: Vec3,
}

#[derive(Debug, Clone)]
pub struct ImuEdge {
    pub end: FrameId,
    pub meas: ImuMeasurement,
}

#[derive(Debug, Clone, Default)]
pub struct AbsOrderMap {
    pub map: BTreeMap<FrameId, (usize, usize)>,
    pub items: usize,
    pub total_size: usize,
}

#[derive(Debug, Clone)]
pub struct MargLinData {
    pub order: AbsOrderMap,
    pub h: DMatrix<f64>,
    pub b: DVector<f64>,
}

impl Default for MargLinData {
    fn default() -> Self {
        Self {
            order: AbsOrderMap::default(),
            h: DMatrix::zeros(0, 0),
            b: DVector::zeros(0),
        }
    }
}

#[derive(Debug, Clone)]
pub struct WindowState {
    pub cam: Pinhole,
    pub frame_poses: BTreeMap<FrameId, StateWithLin>,
    pub inertial: bool,
    pub gravity: Vec3,
    pub gyro_bias_weight_sqrt: Vec3,
    pub accel_bias_weight_sqrt: Vec3,
    /// Keyed by their start frame.
    pub imu_edges: BTreeMap<FrameId, ImuEdge>,
    pub free_lms: HashMap<LandmarkId, FreeLandmark>,
    /// All cells ever created: only observations are window-local, so a
    /// revisited cell keeps its estimate.
    pub map_lms: HashMap<LandmarkId, MapLandmark>,
    pub tilt_priors: BTreeMap<FrameId, TiltPrior>,
    pub pose_priors: BTreeMap<FrameId, PosePrior>,
}

impl WindowState {
    pub fn frame_size(&self) -> usize {
        if self.inertial { STATE_SIZE } else { POSE_SIZE }
    }

    fn backup(&mut self) {
        for p in self.frame_poses.values_mut() {
            p.backup();
        }
        for lm in self.free_lms.values_mut() {
            lm.backup = (lm.direction, lm.inv_dist);
        }
        for lm in self.map_lms.values_mut() {
            if !lm.obs.is_empty() {
                lm.backup = lm.state;
            }
        }
    }

    fn restore(&mut self) {
        for p in self.frame_poses.values_mut() {
            p.restore();
        }
        for lm in self.free_lms.values_mut() {
            (lm.direction, lm.inv_dist) = lm.backup;
        }
        for lm in self.map_lms.values_mut() {
            if !lm.obs.is_empty() {
                lm.state = lm.backup;
            }
        }
    }

    /// Increment of the marginalized states relative to their linearization point.
    fn marg_delta(&self, order: &AbsOrderMap) -> DVector<f64> {
        let mut d = DVector::zeros(order.total_size);
        for (t, &(idx, size)) in &order.map {
            let p = &self.frame_poses[t];
            d.rows_mut(idx, size).copy_from(&p.delta().rows(0, size));
        }
        d
    }

    fn marg_prior_error(&self, m: &MargLinData) -> f64 {
        let delta = self.marg_delta(&m.order);
        delta.dot(&(m.h.transpose() * (0.5 * &m.h * &delta + &m.b)))
    }

    fn add_marg_prior(&self, m: &MargLinData, h: &mut DMatrix<f64>, b: &mut DVector<f64>) {
        let n = m.order.total_size;
        let delta = self.marg_delta(&m.order);
        let mut hv = h.view_mut((0, 0), (n, n));
        hv += m.h.transpose() * &m.h;
        let mut bv = b.rows_mut(0, n);
        bv += m.h.transpose() * (&m.b + &m.h * &delta);
    }

    fn marg_prior_model_cost_change(&self, m: &MargLinData, inc: &DVector<f64>) -> f64 {
        let jinc = &m.h * inc.rows(0, m.order.total_size);
        -jinc.dot(&(&m.h * self.marg_delta(&m.order) + &m.b + 0.5 * &jinc))
    }
}

// ------------------------------------------------------------------ residual models

/// Host-camera to target-camera transform (body = camera) with Jacobians
/// w.r.t. the host and target body-pose increments (Basalt `computeRelPose`).
fn compute_rel_pose(t_w_h: &SE3, t_w_t: &SE3) -> (SE3, Mat6, Mat6) {
    let rti = t_w_t.so3.inverse();
    let t_t_h = SE3::new(rti * t_w_h.so3, rti.rotate(&(t_w_h.t - t_w_t.t)));
    let block = |r: Mat3| {
        let mut m = Mat6::zeros();
        m.fixed_view_mut::<3, 3>(0, 0).copy_from(&r);
        m.fixed_view_mut::<3, 3>(3, 3).copy_from(&r);
        m
    };
    let d_h = t_t_h.adj() * block(t_w_h.so3.inverse().matrix());
    let d_t = -block(rti.matrix());
    (t_t_h, d_h, d_t)
}

/// Reprojection residual of a free landmark in a target camera; Jacobians
/// w.r.t. the relative-pose increment and `[direction, inv_dist]`.
fn free_residual(
    obs: &Vec2,
    direction: &Vec2,
    inv_dist: f64,
    t_t_h: &Mat4,
    cam: &Pinhole,
    jac: bool,
) -> Option<(Vec2, Mat26, Matrix2x3<f64>)> {
    let (mut p_h, jup) = stereo_unproject(direction);
    p_h[3] = inv_dist;
    let p_t: Vec4 = t_t_h * p_h;
    let (uv, valid, jp) = cam.project4(&p_t);
    if !valid || !uv.iter().all(|v| v.is_finite()) {
        return None;
    }
    let res = uv - obs;
    if !jac {
        return Some((res, Mat26::zeros(), Matrix2x3::zeros()));
    }
    let mut d_point = SMatrix::<f64, 4, 6>::zeros();
    d_point
        .fixed_view_mut::<3, 3>(0, 0)
        .copy_from(&(Mat3::identity() * inv_dist));
    d_point
        .fixed_view_mut::<3, 3>(0, 3)
        .copy_from(&(-hat(&p_t.xyz())));
    let jxi = jp * d_point;
    let mut jpp = Matrix4x3::<f64>::zeros();
    let top = t_t_h.fixed_view::<3, 4>(0, 0) * jup;
    jpp.fixed_view_mut::<3, 2>(0, 0).copy_from(&top);
    jpp.set_column(2, &t_t_h.column(3));
    let jl: Matrix2x3<f64> = jp * jpp;
    Some((res, jxi, jl))
}

/// Reprojection residual of the world point `P` in the camera of `T_w_i`
/// (residual at the current pose, Jacobians at the linearization pose).
fn map_residual(
    obs: &Vec2,
    p: &Vec3,
    t_w_i: &SE3,
    t_w_i_lin: &SE3,
    cam: &Pinhole,
    jac: bool,
) -> Option<(Vec2, Mat26, Matrix2x3<f64>)> {
    let p_c = t_w_i.inverse().transform(p);
    let (uv, valid, _) = cam.project(&p_c);
    if !valid || !uv.iter().all(|v| v.is_finite()) {
        return None;
    }
    let res = uv - obs;
    if !jac {
        return Some((res, Mat26::zeros(), Matrix2x3::zeros()));
    }
    let t_c_w_lin = t_w_i_lin.inverse();
    let (_, ok, jp) = cam.project(&t_c_w_lin.transform(p));
    if !ok {
        return None;
    }
    let ja = jp * t_c_w_lin.so3.matrix();
    let mut jxi = Mat26::zeros();
    jxi.fixed_view_mut::<2, 3>(0, 0).copy_from(&(-ja));
    jxi.fixed_view_mut::<2, 3>(0, 3)
        .copy_from(&(ja * hat(&(p - t_w_i_lin.t))));
    Some((res, jxi, ja))
}

fn tilt_residual(up_body: &Vec3, t_w_i: &SE3, t_w_i_lin: &SE3) -> (Vec2, Mat26) {
    let mut j = Mat26::zeros();
    let h = -hat(&t_w_i_lin.so3.rotate(up_body));
    j.fixed_view_mut::<2, 3>(0, 3)
        .copy_from(&h.fixed_view::<2, 3>(0, 0));
    (t_w_i.so3.rotate(up_body).xy(), j)
}

fn pose_prior_residual(t_ref: &SE3, t_w_i: &SE3, t_w_i_lin: &SE3) -> (Vec6, Mat6) {
    let mut j = Mat6::zeros();
    j.fixed_view_mut::<3, 3>(3, 0).copy_from(&Mat3::identity());
    let phi_lin = (t_w_i_lin.so3 * t_ref.so3.inverse()).log();
    j.fixed_view_mut::<3, 3>(0, 3)
        .copy_from(&right_jacobian_inv(&(-phi_lin)));
    let mut r = Vec6::zeros();
    r.fixed_rows_mut::<3>(0)
        .copy_from(&(t_w_i.so3 * t_ref.so3.inverse()).log());
    r.fixed_rows_mut::<3>(3).copy_from(&(t_w_i.t - t_ref.t));
    (r, j)
}

// ------------------------------------------------------------------ dense row-major helpers

/// Row-major dense matrix with Householder / Givens primitives.
#[derive(Debug, Clone)]
struct RowMat {
    rows: usize,
    cols: usize,
    d: Vec<f64>,
}

impl RowMat {
    fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            d: vec![0.0; rows * cols],
        }
    }
    #[inline]
    fn at(&self, r: usize, c: usize) -> f64 {
        self.d[r * self.cols + c]
    }
    #[inline]
    fn set(&mut self, r: usize, c: usize, v: f64) {
        self.d[r * self.cols + c] = v;
    }
    #[inline]
    fn add(&mut self, r: usize, c: usize, v: f64) {
        self.d[r * self.cols + c] += v;
    }

    /// Householder of column `col` (rows `r0..r0+n`) applied on the left to
    /// those rows, all columns (the landmark QR of a block).
    fn householder(&mut self, col: usize, r0: usize, n: usize) {
        let (_, tau, ess) = make_householder(self, col, r0, n);
        let mut scratch = vec![0.0; self.rows];
        apply_householder(self, 0, r0, tau, &ess, &mut scratch);
    }

    /// Eigen `applyOnTheLeft(p, q, J(c, s))`: `x = c x + s y; y = -s x + c y`.
    fn rotate_rows(&mut self, p: usize, q: usize, c: f64, s: f64) {
        for k in 0..self.cols {
            let (x, y) = (self.at(p, k), self.at(q, k));
            self.set(p, k, c * x + s * y);
            self.set(q, k, -s * x + c * y);
        }
    }
}

/// Eigen `JacobiRotation::makeGivens(p, q)` (real case): `(c, s)`.
fn make_givens(p: f64, q: f64) -> (f64, f64) {
    if q == 0.0 {
        (if p < 0.0 { -1.0 } else { 1.0 }, 0.0)
    } else if p == 0.0 {
        (0.0, if q < 0.0 { 1.0 } else { -1.0 })
    } else if p.abs() > q.abs() {
        let t = q / p;
        let mut u = (1.0 + t * t).sqrt();
        if p < 0.0 {
            u = -u;
        }
        let c = 1.0 / u;
        (c, -t * c)
    } else {
        let t = p / q;
        let mut u = (1.0 + t * t).sqrt();
        if q < 0.0 {
            u = -u;
        }
        let s = -1.0 / u;
        (-t * s, s)
    }
}

// ------------------------------------------------------------------ landmark blocks

#[derive(Debug, Clone, Copy, Default)]
struct BlockOptions {
    huber: f64,
    obs_std_dev: f64,
}

impl BlockOptions {
    /// Huber cost (Basalt/Ceres `0.5 rho`) and the residual row scale.
    fn robust(&self, res: &Vec2) -> (f64, f64) {
        let r2 = res.norm_squared();
        let k = self.huber;
        let w = if k > 0.0 && r2 > k * k {
            k / r2.sqrt()
        } else {
            1.0
        };
        let s2 = self.obs_std_dev * self.obs_std_dev;
        (0.5 * (2.0 - w) * w * r2 / s2, w.sqrt() / self.obs_std_dev)
    }
}

#[derive(Debug, Clone, Copy)]
struct RelPoseLin {
    t_t_h: Mat4,
    d_h: Mat6,
    d_t: Mat6,
}

impl Default for RelPoseLin {
    fn default() -> Self {
        Self {
            t_t_h: Mat4::identity(),
            d_h: Mat6::zeros(),
            d_t: Mat6::zeros(),
        }
    }
}

type RelPoseMap = HashMap<(FrameId, FrameId), RelPoseLin>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LmKind {
    Free,
    Map,
}

/// Per-landmark storage `[J_p | J_l | r]` plus 3 damping rows.
#[derive(Debug, Clone)]
struct LandmarkBlock {
    kind: LmKind,
    id: LandmarkId,
    s: RowMat,
    lm_idx: usize,
    res_idx: usize,
    jl_scale: Vec3,
    rotations: Vec<(f64, f64)>,
}

impl LandmarkBlock {
    fn new(kind: LmKind, id: LandmarkId, residual_rows: usize, total_size: usize) -> Self {
        let lm_idx = total_size;
        Self {
            kind,
            id,
            s: RowMat::zeros(residual_rows + 3, lm_idx + 4),
            lm_idx,
            res_idx: lm_idx + 3,
            jl_scale: Vec3::repeat(1.0),
            rotations: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.s.d.fill(0.0);
        self.rotations.clear();
        self.jl_scale = Vec3::repeat(1.0);
    }

    fn write_obs(&mut self, row: usize, sw: f64, res: &Vec2, jl: &Matrix2x3<f64>) {
        for r in 0..2 {
            for c in 0..3 {
                self.s.set(row + r, self.lm_idx + c, sw * jl[(r, c)]);
            }
            self.s.set(row + r, self.res_idx, sw * res[r]);
        }
    }

    fn add_pose(&mut self, row: usize, idx: usize, j: &Mat26) {
        for r in 0..2 {
            for c in 0..6 {
                self.s.add(row + r, idx + c, j[(r, c)]);
            }
        }
    }

    fn linearize(
        &mut self,
        st: &WindowState,
        aom: &AbsOrderMap,
        rel: &RelPoseMap,
        opt: &BlockOptions,
    ) -> f64 {
        self.reset();
        let pidx = |t: &FrameId| aom.map.get(t).map(|v| v.0);
        let mut cost = 0.0;
        match self.kind {
            LmKind::Free => {
                let lm = &st.free_lms[&self.id];
                let h_idx = pidx(&lm.host);
                for (i, (t, obs)) in lm.obs.iter().enumerate() {
                    let (Some(t_idx), Some(h_idx), Some(rp)) =
                        (pidx(t), h_idx, rel.get(&(lm.host, *t)))
                    else {
                        continue;
                    };
                    if let Some((res, jxi, jl)) =
                        free_residual(obs, &lm.direction, lm.inv_dist, &rp.t_t_h, &st.cam, true)
                    {
                        let (c, sw) = opt.robust(&res);
                        cost += c;
                        self.write_obs(2 * i, sw, &res, &jl);
                        let jxi = jxi * sw;
                        self.add_pose(2 * i, h_idx, &(jxi * rp.d_h));
                        self.add_pose(2 * i, t_idx, &(jxi * rp.d_t));
                    }
                }
            }
            LmKind::Map => {
                let lm = &st.map_lms[&self.id];
                let p = lm.point();
                for (i, (t, obs)) in lm.obs.iter().enumerate() {
                    let Some(t_idx) = pidx(t) else { continue };
                    let s = &st.frame_poses[t];
                    if let Some((res, jxi, jp)) =
                        map_residual(obs, &p, &s.pose(), &s.pose_lin(), &st.cam, true)
                    {
                        let (c, sw) = opt.robust(&res);
                        cost += c;
                        self.write_obs(2 * i, sw, &res, &jp);
                        self.add_pose(2 * i, t_idx, &(jxi * sw));
                    }
                }
                let mut row = 2 * lm.obs.len();
                for k in 0..2 {
                    self.s.set(row, self.lm_idx + k, 1.0 / lm.sigma_xy);
                    let r = lm.state[k] / lm.sigma_xy;
                    self.s.set(row, self.res_idx, r);
                    cost += 0.5 * r * r;
                    row += 1;
                }
                if let Some((z0, sz)) = lm.z_prior {
                    self.s.set(row, self.lm_idx + 2, 1.0 / sz);
                    let r = (lm.state.z - z0) / sz;
                    self.s.set(row, self.res_idx, r);
                    cost += 0.5 * r * r;
                }
            }
        }
        cost
    }

    fn scale_jl_cols(&mut self) {
        let n = self.s.rows - 3;
        for c in 0..3 {
            let norm = (0..n)
                .map(|r| self.s.at(r, self.lm_idx + c).powi(2))
                .sum::<f64>()
                .sqrt();
            let sc = 1.0 / (1e-6 + norm);
            self.jl_scale[c] = sc;
            for r in 0..n {
                let v = self.s.at(r, self.lm_idx + c);
                self.s.set(r, self.lm_idx + c, v * sc);
            }
        }
    }

    fn perform_qr(&mut self) {
        for k in 0..3 {
            let rows = self.s.rows - k - 3;
            self.s.householder(self.lm_idx + k, k, rows);
        }
    }

    fn set_damping(&mut self, lambda: f64) {
        let nr = self.s.rows;
        if !self.rotations.is_empty() {
            for n in (0..3).rev() {
                for m in (0..=n).rev() {
                    let (c, s) = self.rotations.pop().unwrap();
                    // adjoint
                    self.s.rotate_rows(nr - 3 + n - m, n, c, -s);
                }
            }
        }
        if lambda == 0.0 {
            for i in 0..3 {
                self.s.set(nr - 3 + i, self.lm_idx + i, 0.0);
            }
            return;
        }
        for i in 0..3 {
            self.s.set(nr - 3 + i, self.lm_idx + i, lambda.sqrt());
        }
        for n in 0..3 {
            for m in 0..=n {
                let (c, s) = make_givens(
                    self.s.at(n, self.lm_idx + n),
                    self.s.at(nr - 3 + n - m, self.lm_idx + n),
                );
                self.rotations.push((c, s));
                self.s.rotate_rows(nr - 3 + n - m, n, c, s);
            }
        }
    }

    fn r_upper(&self) -> Mat3 {
        let mut r = Mat3::zeros();
        for i in 0..3 {
            for j in i..3 {
                r[(i, j)] = self.s.at(i, self.lm_idx + j);
            }
        }
        r
    }

    /// Landmark increment (already unscaled) and the undamped model cost decrease.
    fn back_substitute(&mut self, pose_inc: &DVector<f64>) -> Option<(Vec3, f64)> {
        let np = self.lm_idx;
        let r = self.r_upper();
        if r.determinant().abs() == 0.0 {
            return None;
        }
        let mut rhs = Vec3::zeros();
        for i in 0..3 {
            let mut v = self.s.at(i, self.res_idx);
            for c in 0..np {
                v += self.s.at(i, c) * pose_inc[c];
            }
            rhs[i] = v;
        }
        let mut inc = -r.solve_upper_triangular(&rhs)?;
        self.set_damping(0.0);
        let rows = self.s.rows - 3;
        let mut qj = DVector::<f64>::zeros(rows);
        for i in 0..rows {
            let mut v = 0.0;
            for c in 0..np {
                v += self.s.at(i, c) * pose_inc[c];
            }
            qj[i] = v;
        }
        let r0 = self.r_upper();
        let add = r0 * inc;
        for i in 0..3 {
            qj[i] += add[i];
        }
        let mut l = 0.0;
        for i in 0..rows {
            l += qj[i] * (0.5 * qj[i] + self.s.at(i, self.res_idx));
        }
        inc.component_mul_assign(&self.jl_scale);
        Some((inc, -l))
    }

    fn add_dense_hb(&self, h: &mut DMatrix<f64>, b: &mut DVector<f64>) {
        let np = self.lm_idx;
        let mut nz = Vec::new();
        for r in 3..self.s.rows {
            nz.clear();
            for c in 0..np {
                let v = self.s.at(r, c);
                if v != 0.0 {
                    nz.push((c, v));
                }
            }
            let rr = self.s.at(r, self.res_idx);
            for &(i, vi) in &nz {
                b[i] += vi * rr;
                for &(j, vj) in &nz {
                    h[(i, j)] += vi * vj;
                }
            }
        }
    }

    fn q2_rows(&self) -> usize {
        self.s.rows - 3
    }

    fn write_q2(&self, q2jp: &mut DMatrix<f64>, q2r: &mut DVector<f64>, start: usize) {
        for r in 3..self.s.rows {
            for c in 0..self.lm_idx {
                q2jp[(start + r - 3, c)] = self.s.at(r, c);
            }
            q2r[start + r - 3] = self.s.at(r, self.res_idx);
        }
    }
}

// ------------------------------------------------------------------ window linearization

#[derive(Debug, Clone, Copy)]
enum UnaryKind {
    Tilt,
    Pose,
}

#[derive(Debug, Clone, Copy)]
struct UnaryLin {
    kind: UnaryKind,
    frame: FrameId,
    idx: usize,
    rows: usize,
    r: Vec6,
    j: Mat6,
}

#[derive(Debug, Clone)]
struct ImuLin {
    start: FrameId,
    end: FrameId,
    idx0: usize,
    idx1: usize,
    j: Mat15x30,
    r: Vec15,
}

struct WindowLinearization<'a> {
    aom: &'a AbsOrderMap,
    opt: BlockOptions,
    marg: Option<&'a MargLinData>,
    rel: RelPoseMap,
    blocks: Vec<LandmarkBlock>,
    unary: Vec<UnaryLin>,
    imu: Vec<ImuLin>,
    q2_start: Vec<usize>,
    num_q2_rows: usize,
    num_unary_rows: usize,
}

impl<'a> WindowLinearization<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        st: &WindowState,
        aom: &'a AbsOrderMap,
        opt: BlockOptions,
        marg: Option<&'a MargLinData>,
        free_ids: &[LandmarkId],
        map_ids: &[LandmarkId],
        prior_frames: &[FrameId],
        imu_edges: &[FrameId],
    ) -> Self {
        let mut imu = Vec::new();
        for &t in imu_edges {
            let end = st.imu_edges[&t].end;
            imu.push(ImuLin {
                start: t,
                end,
                idx0: aom.map[&t].0,
                idx1: aom.map[&end].0,
                j: Mat15x30::zeros(),
                r: Vec15::zeros(),
            });
        }
        let mut num_unary_rows = STATE_SIZE * imu.len();
        let mut unary = Vec::new();
        for &t in prior_frames {
            let idx = aom.map[&t].0;
            if st.tilt_priors.contains_key(&t) {
                unary.push(UnaryLin {
                    kind: UnaryKind::Tilt,
                    frame: t,
                    idx,
                    rows: 2,
                    r: Vec6::zeros(),
                    j: Mat6::zeros(),
                });
            }
            if st.pose_priors.contains_key(&t) {
                unary.push(UnaryLin {
                    kind: UnaryKind::Pose,
                    frame: t,
                    idx,
                    rows: 6,
                    r: Vec6::zeros(),
                    j: Mat6::zeros(),
                });
            }
        }
        num_unary_rows += unary.iter().map(|u| u.rows).sum::<usize>();
        let mut rel = RelPoseMap::new();
        let mut blocks = Vec::new();
        for &id in free_ids {
            let lm = &st.free_lms[&id];
            for t in lm.obs.keys() {
                rel.entry((lm.host, *t)).or_default();
            }
            blocks.push(LandmarkBlock::new(
                LmKind::Free,
                id,
                2 * lm.obs.len(),
                aom.total_size,
            ));
        }
        for &id in map_ids {
            let lm = &st.map_lms[&id];
            let rows = 2 * lm.obs.len() + 2 + usize::from(lm.z_prior.is_some());
            blocks.push(LandmarkBlock::new(LmKind::Map, id, rows, aom.total_size));
        }
        let mut q2_start = Vec::with_capacity(blocks.len());
        let mut num_q2_rows = 0;
        for b in &blocks {
            q2_start.push(num_q2_rows);
            num_q2_rows += b.q2_rows();
        }
        Self {
            aom,
            opt,
            marg,
            rel,
            blocks,
            unary,
            imu,
            q2_start,
            num_q2_rows,
            num_unary_rows,
        }
    }

    fn linearize(&mut self, st: &WindowState) -> f64 {
        for ((h, t), rp) in self.rel.iter_mut() {
            if h == t {
                *rp = RelPoseLin::default();
                continue;
            }
            let (sh, stt) = (&st.frame_poses[h], &st.frame_poses[t]);
            let (mut t_t_h, d_h, d_t) = compute_rel_pose(&sh.pose_lin(), &stt.pose_lin());
            if sh.is_linearized() || stt.is_linearized() {
                t_t_h = compute_rel_pose(&sh.pose(), &stt.pose()).0;
            }
            *rp = RelPoseLin {
                t_t_h: t_t_h.matrix(),
                d_h,
                d_t,
            };
        }
        let (aom, rel, opt) = (self.aom, &self.rel, self.opt);
        let mut cost: f64 = self
            .blocks
            .par_iter_mut()
            .map(|b| {
                let c = b.linearize(st, aom, rel, &opt);
                b.scale_jl_cols();
                c
            })
            .collect::<Vec<f64>>()
            .iter()
            .sum();
        for u in &mut self.unary {
            let s = &st.frame_poses[&u.frame];
            match u.kind {
                UnaryKind::Tilt => {
                    let p = st.tilt_priors[&u.frame];
                    let (r, j) = tilt_residual(&p.up_body, &s.pose(), &s.pose_lin());
                    u.r = Vec6::zeros();
                    u.r.fixed_rows_mut::<2>(0).copy_from(&(r / p.sigma));
                    u.j = Mat6::zeros();
                    u.j.fixed_view_mut::<2, 6>(0, 0).copy_from(&(j / p.sigma));
                }
                UnaryKind::Pose => {
                    let p = st.pose_priors[&u.frame];
                    let (r, j) = pose_prior_residual(&p.t_ref, &s.pose(), &s.pose_lin());
                    let w = Vec6::new(
                        1.0 / p.sigma_rot,
                        1.0 / p.sigma_rot,
                        1.0 / p.sigma_rot,
                        1.0 / p.sigma_pos.x,
                        1.0 / p.sigma_pos.y,
                        1.0 / p.sigma_pos.z,
                    );
                    let wd = Mat6::from_diagonal(&w);
                    u.r = wd * r;
                    u.j = wd * j;
                }
            }
            cost += 0.5 * u.r.rows(0, u.rows).norm_squared();
        }
        for f in &mut self.imu {
            cost += linearize_imu(st, f);
        }
        if let Some(m) = self.marg {
            cost += st.marg_prior_error(m);
        }
        cost
    }

    fn perform_qr(&mut self) {
        self.blocks.par_iter_mut().for_each(|b| b.perform_qr());
    }

    fn set_landmark_damping(&mut self, lambda: f64) {
        self.blocks
            .par_iter_mut()
            .for_each(|b| b.set_damping(lambda));
    }

    fn dense_hb(&self, st: &WindowState) -> (DMatrix<f64>, DVector<f64>) {
        let n = self.aom.total_size;
        let (mut h, mut b) = self
            .blocks
            .par_chunks(64)
            .map(|chunk| {
                let mut h = DMatrix::<f64>::zeros(n, n);
                let mut b = DVector::<f64>::zeros(n);
                for blk in chunk {
                    blk.add_dense_hb(&mut h, &mut b);
                }
                (h, b)
            })
            .reduce(
                || (DMatrix::zeros(n, n), DVector::zeros(n)),
                |(h1, b1), (h2, b2)| (h1 + h2, b1 + b2),
            );
        for u in &self.unary {
            let j = u.j.rows(0, u.rows);
            let jtj = j.transpose() * j;
            let jtr = j.transpose() * u.r.rows(0, u.rows);
            let mut hv = h.view_mut((u.idx, u.idx), (POSE_SIZE, POSE_SIZE));
            hv += jtj;
            let mut bv = b.rows_mut(u.idx, POSE_SIZE);
            bv += jtr;
        }
        for f in &self.imu {
            let jtj = f.j.transpose() * f.j;
            let jtr = f.j.transpose() * f.r;
            let idx = [f.idx0, f.idx1];
            for a in 0..2 {
                let mut bv = b.rows_mut(idx[a], STATE_SIZE);
                bv += jtr.fixed_rows::<STATE_SIZE>(a * STATE_SIZE);
                for c in 0..2 {
                    let mut hv = h.view_mut((idx[a], idx[c]), (STATE_SIZE, STATE_SIZE));
                    hv += jtj.fixed_view::<STATE_SIZE, STATE_SIZE>(a * STATE_SIZE, c * STATE_SIZE);
                }
            }
        }
        if let Some(m) = self.marg {
            st.add_marg_prior(m, &mut h, &mut b);
        }
        (h, b)
    }

    fn dense_q2(&self, st: &WindowState) -> (DMatrix<f64>, DVector<f64>) {
        let marg_rows = self.marg.map_or(0, |m| m.h.nrows());
        let rows = self.num_q2_rows + self.num_unary_rows + marg_rows;
        let mut q2jp = DMatrix::<f64>::zeros(rows, self.aom.total_size);
        let mut q2r = DVector::<f64>::zeros(rows);
        for (b, &start) in self.blocks.iter().zip(&self.q2_start) {
            b.write_q2(&mut q2jp, &mut q2r, start);
        }
        let mut row = self.num_q2_rows;
        for u in &self.unary {
            q2jp.view_mut((row, u.idx), (u.rows, POSE_SIZE))
                .copy_from(&u.j.rows(0, u.rows));
            q2r.rows_mut(row, u.rows).copy_from(&u.r.rows(0, u.rows));
            row += u.rows;
        }
        for f in &self.imu {
            let mut a = q2jp.view_mut((row, f.idx0), (STATE_SIZE, STATE_SIZE));
            a += f.j.fixed_view::<STATE_SIZE, STATE_SIZE>(0, 0);
            let mut c = q2jp.view_mut((row, f.idx1), (STATE_SIZE, STATE_SIZE));
            c += f.j.fixed_view::<STATE_SIZE, STATE_SIZE>(0, STATE_SIZE);
            q2r.rows_mut(row, STATE_SIZE).copy_from(&f.r);
            row += STATE_SIZE;
        }
        if let Some(m) = self.marg {
            q2jp.view_mut((row, 0), (marg_rows, m.h.ncols()))
                .copy_from(&m.h);
            let v = &m.h * st.marg_delta(&m.order) + &m.b;
            q2r.rows_mut(row, marg_rows).copy_from(&v);
        }
        (q2jp, q2r)
    }

    /// Updates the landmarks for the pose increment; returns the model cost decrease.
    fn back_substitute(&mut self, st: &mut WindowState, pose_inc: &DVector<f64>) -> f64 {
        let results: Vec<Option<(Vec3, f64)>> = self
            .blocks
            .par_iter_mut()
            .map(|b| b.back_substitute(pose_inc))
            .collect();
        let mut l_diff = 0.0;
        for (b, r) in self.blocks.iter().zip(results) {
            let Some((inc, l)) = r else { continue };
            l_diff += l;
            match b.kind {
                LmKind::Free => {
                    let lm = st.free_lms.get_mut(&b.id).unwrap();
                    lm.direction += inc.xy();
                    lm.inv_dist = (lm.inv_dist + inc.z).max(0.0);
                }
                LmKind::Map => {
                    st.map_lms.get_mut(&b.id).unwrap().state += inc;
                }
            }
        }
        for u in &self.unary {
            let jinc = u.j.rows(0, u.rows) * pose_inc.rows(u.idx, POSE_SIZE);
            l_diff -= jinc.dot(&(u.r.rows(0, u.rows) + 0.5 * &jinc));
        }
        for f in &self.imu {
            let mut inc = SMatrix::<f64, 30, 1>::zeros();
            inc.fixed_rows_mut::<15>(0)
                .copy_from(&pose_inc.rows(f.idx0, STATE_SIZE));
            inc.fixed_rows_mut::<15>(15)
                .copy_from(&pose_inc.rows(f.idx1, STATE_SIZE));
            let jinc = f.j * inc;
            l_diff -= jinc.dot(&(f.r + 0.5 * jinc));
        }
        if let Some(m) = self.marg {
            l_diff += st.marg_prior_model_cost_change(m, pose_inc);
        }
        l_diff
    }
}

/// Basalt `ImuBlock::linearizeImu`: Jacobians at the first estimates,
/// residual at the current states.
fn linearize_imu(st: &WindowState, f: &mut ImuLin) -> f64 {
    let meas = &st.imu_edges[&f.start].meas;
    let (s0, s1) = (&st.frame_poses[&f.start], &st.frame_poses[&f.end]);
    let (l0, l1) = (s0.state_lin(), s1.state_lin());
    let (mut res, jac) = meas.residual(l0, &st.gravity, l1, &l0.bias_gyro, &l0.bias_accel, true);
    let jac = jac.unwrap();
    if s0.is_linearized() || s1.is_linearized() {
        let (c0, c1) = (s0.state(), s1.state());
        res = meas
            .residual(c0, &st.gravity, c1, &c0.bias_gyro, &c0.bias_accel, false)
            .0;
    }
    let w = meas.sqrt_cov_inv_ref();
    f.j = Mat15x30::zeros();
    f.r = Vec15::zeros();
    f.j.fixed_view_mut::<9, 9>(0, 0)
        .copy_from(&(w * jac.d_state0));
    f.j.fixed_view_mut::<9, 9>(0, STATE_SIZE)
        .copy_from(&(w * jac.d_state1));
    f.j.fixed_view_mut::<9, 3>(0, 9).copy_from(&(w * jac.d_bg));
    f.j.fixed_view_mut::<9, 3>(0, 12).copy_from(&(w * jac.d_ba));
    f.r.fixed_rows_mut::<9>(0).copy_from(&(w * res));
    let dt = meas.dt_ns() as f64 * 1e-9;
    let wg = st.gyro_bias_weight_sqrt / dt.sqrt();
    let wa = st.accel_bias_weight_sqrt / dt.sqrt();
    let (c0, c1) = (s0.state(), s1.state());
    for i in 0..3 {
        f.j[(9 + i, 9 + i)] = wg[i];
        f.j[(9 + i, STATE_SIZE + 9 + i)] = -wg[i];
        f.r[9 + i] = wg[i] * (c0.bias_gyro[i] - c1.bias_gyro[i]);
        f.j[(12 + i, 12 + i)] = wa[i];
        f.j[(12 + i, STATE_SIZE + 12 + i)] = -wa[i];
        f.r[12 + i] = wa[i] * (c0.bias_accel[i] - c1.bias_accel[i]);
    }
    0.5 * f.r.norm_squared()
}

/// Basalt `MargHelper::marginalizeHelperSqrtToSqrt`.
fn marginalize_sqrt_to_sqrt(
    q2jp: &DMatrix<f64>,
    q2r: &DVector<f64>,
    idx_keep: &BTreeSet<usize>,
    idx_marg: &BTreeSet<usize>,
) -> (DMatrix<f64>, DVector<f64>) {
    let (keep, marg) = (idx_keep.len(), idx_marg.len());
    let order: Vec<usize> = idx_marg.iter().chain(idx_keep.iter()).copied().collect();
    let (rows, cols) = (q2jp.nrows(), order.len());
    let mut m = RowMat::zeros(rows, cols);
    for r in 0..rows {
        for (c, &src) in order.iter().enumerate() {
            m.set(r, c, q2jp[(r, src)]);
        }
    }
    let mut res: Vec<f64> = q2r.iter().copied().collect();
    let thr = f64::EPSILON.sqrt();
    let (mut marg_rank, mut total_rank) = (0, 0);
    let mut k = 0;
    while k < cols && total_rank < rows {
        let remaining = rows - total_rank;
        let (beta, tau, ess) = make_householder(&m, k, total_rank, remaining);
        if beta.abs() > thr {
            m.set(total_rank, k, beta);
            apply_householder(&mut m, k + 1, total_rank, tau, &ess, &mut res);
            total_rank += 1;
        } else {
            m.set(total_rank, k, 0.0);
        }
        // Householder vectors are overwritten with zeros.
        for i in 1..remaining {
            m.set(rows - remaining + i, k, 0.0);
        }
        if k + 1 == marg {
            marg_rank = total_rank;
        }
        k += 1;
    }
    let valid = (total_rank - marg_rank).max(1);
    let mut h = DMatrix::<f64>::zeros(valid, keep);
    let mut b = DVector::<f64>::zeros(valid);
    for r in 0..valid {
        for c in 0..keep {
            h[(r, c)] = m.at(marg_rank + r, marg + c);
        }
        b[r] = res[marg_rank + r];
    }
    (h, b)
}

/// Eigen `makeHouseholder` of column `col`, rows `r0..r0+n`: `(beta, tau, essential)`.
fn make_householder(m: &RowMat, col: usize, r0: usize, n: usize) -> (f64, f64, Vec<f64>) {
    let c0v = m.at(r0, col);
    let tail: f64 = (1..n).map(|i| m.at(r0 + i, col).powi(2)).sum();
    if tail <= f64::MIN_POSITIVE {
        return (c0v, 0.0, vec![0.0; n.saturating_sub(1)]);
    }
    let mut beta = (c0v * c0v + tail).sqrt();
    if c0v >= 0.0 {
        beta = -beta;
    }
    let scale = 1.0 / (c0v - beta);
    let ess = (1..n).map(|i| m.at(r0 + i, col) * scale).collect();
    (beta, (beta - c0v) / beta, ess)
}

/// Applies `I - tau [1; ess] [1; ess]^T` to rows `r0..`, columns `c0..`, and `res`.
fn apply_householder(m: &mut RowMat, c0: usize, r0: usize, tau: f64, ess: &[f64], res: &mut [f64]) {
    if tau == 0.0 {
        return;
    }
    for c in c0..m.cols {
        let mut tmp = m.at(r0, c);
        for (i, e) in ess.iter().enumerate() {
            tmp += e * m.at(r0 + 1 + i, c);
        }
        m.add(r0, c, -tau * tmp);
        for (i, e) in ess.iter().enumerate() {
            m.add(r0 + 1 + i, c, -tau * e * tmp);
        }
    }
    let mut tmp = res[r0];
    for (i, e) in ess.iter().enumerate() {
        tmp += e * res[r0 + 1 + i];
    }
    res[r0] -= tau * tmp;
    for (i, e) in ess.iter().enumerate() {
        res[r0 + 1 + i] -= tau * e * tmp;
    }
}

// ------------------------------------------------------------------ backend

#[derive(Debug, Clone)]
pub struct BackendConfig {
    /// Keyframes in the window.
    pub max_kfs: usize,
    /// px
    pub obs_std_dev: f64,
    /// px
    pub huber_thresh: f64,
    pub max_iterations: usize,
    pub lambda_initial: f64,
    pub lambda_min: f64,
    pub lambda_max: f64,
    pub kf_marg_feature_ratio: f64,
    /// m, first-frame altitude datum
    pub height_anchor_sigma: f64,
    /// px
    pub outlier_threshold: f64,
    pub marginalize_tilt_priors: bool,
    pub inertial: bool,
    pub gravity: Vec3,
    pub gyro_noise: f64,
    pub accel_noise: f64,
    pub gyro_bias_walk: f64,
    pub accel_bias_walk: f64,
    pub init_vel_sigma: f64,
    pub init_bg_sigma: f64,
    pub init_ba_sigma: f64,
}

impl Default for BackendConfig {
    fn default() -> Self {
        Self {
            max_kfs: 8,
            obs_std_dev: 1.0,
            huber_thresh: 2.0,
            max_iterations: 7,
            lambda_initial: 1e-4,
            lambda_min: 1e-6,
            lambda_max: 1e2,
            kf_marg_feature_ratio: 0.1,
            height_anchor_sigma: 1e-3,
            outlier_threshold: 4.0,
            marginalize_tilt_priors: true,
            inertial: false,
            gravity: Vec3::new(0.0, 0.0, -9.81),
            gyro_noise: 1.7e-4,
            accel_noise: 2e-3,
            gyro_bias_walk: 1.9e-5,
            accel_bias_walk: 3e-3,
            init_vel_sigma: 10.0,
            init_bg_sigma: 0.01,
            init_ba_sigma: 0.2,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct OptimizeStats {
    pub iterations: usize,
    pub rejected: usize,
    pub initial_cost: f64,
    pub final_cost: f64,
    pub converged: bool,
}

#[derive(Debug, Clone)]
pub struct Backend {
    cfg: BackendConfig,
    opt: BlockOptions,
    st: WindowState,
    marg: MargLinData,
    kf_ids: BTreeSet<FrameId>,
    num_points_kf: BTreeMap<FrameId, usize>,
    last_state: FrameId,
}

impl Backend {
    pub fn new(cam: Pinhole, cfg: BackendConfig) -> Self {
        let st = WindowState {
            cam,
            frame_poses: BTreeMap::new(),
            inertial: cfg.inertial,
            gravity: cfg.gravity,
            gyro_bias_weight_sqrt: Vec3::repeat(1.0 / cfg.gyro_bias_walk),
            accel_bias_weight_sqrt: Vec3::repeat(1.0 / cfg.accel_bias_walk),
            imu_edges: BTreeMap::new(),
            free_lms: HashMap::new(),
            map_lms: HashMap::new(),
            tilt_priors: BTreeMap::new(),
            pose_priors: BTreeMap::new(),
        };
        Self {
            opt: BlockOptions {
                huber: cfg.huber_thresh,
                obs_std_dev: cfg.obs_std_dev,
            },
            cfg,
            st,
            marg: MargLinData::default(),
            kf_ids: BTreeSet::new(),
            num_points_kf: BTreeMap::new(),
            last_state: -1,
        }
    }

    pub fn config(&self) -> &BackendConfig {
        &self.cfg
    }
    pub fn state(&self) -> &WindowState {
        &self.st
    }
    pub fn keyframes(&self) -> &BTreeSet<FrameId> {
        &self.kf_ids
    }
    pub fn has_frame(&self, t: FrameId) -> bool {
        self.st.frame_poses.contains_key(&t)
    }
    pub fn frame_state(&self, t: FrameId) -> &PoseVelBiasState {
        self.st.frame_poses[&t].state()
    }
    pub fn pose(&self, t: FrameId) -> SE3 {
        self.st.frame_poses[&t].pose()
    }
    pub fn inertial(&self) -> bool {
        self.st.inertial
    }

    /// The first frame is a keyframe whose altitude defines the vertical datum.
    pub fn initialize(&mut self, t: FrameId, t_w_i: SE3, vel: Vec3, bg: Vec3, ba: Vec3) {
        self.initialize_with(t, t_w_i, vel, bg, ba, None);
    }

    /// [`Backend::initialize`] with a first-keyframe velocity sigma replacing
    /// `init_vel_sigma` (e.g. a velocity from the prior-free bootstrap).
    pub fn initialize_with(
        &mut self,
        t: FrameId,
        t_w_i: SE3,
        vel: Vec3,
        bg: Vec3,
        ba: Vec3,
        vel_sigma: Option<f64>,
    ) {
        let s = PoseVelBiasState {
            t_ns: t,
            t_w_i,
            vel_w_i: vel,
            bias_gyro: bg,
            bias_accel: ba,
        };
        self.st.frame_poses.insert(t, StateWithLin::new(s, true));
        self.kf_ids.insert(t);
        self.last_state = t;
        let n = self.st.frame_size();
        let mut order = AbsOrderMap::default();
        order.map.insert(t, (0, n));
        order.total_size = n;
        order.items = 1;
        let mut h = DMatrix::zeros(n, n);
        h[(2, 2)] = 1.0 / self.cfg.height_anchor_sigma;
        if self.st.inertial {
            let vs = vel_sigma
                .filter(|v| *v > 0.0)
                .unwrap_or(self.cfg.init_vel_sigma);
            for i in 6..9 {
                h[(i, i)] = 1.0 / vs;
            }
            for i in 9..12 {
                h[(i, i)] = 1.0 / self.cfg.init_bg_sigma;
            }
            for i in 12..15 {
                h[(i, i)] = 1.0 / self.cfg.init_ba_sigma;
            }
        }
        self.marg = MargLinData {
            order,
            h,
            b: DVector::zeros(n),
        };
    }

    /// Re-expresses the window in another world frame, `x_new = G x_old`
    /// with `G` a rotation about the vertical and a translation (the
    /// visual-inertial gauge): states and their linearization points,
    /// velocities, pose priors and the square-root marginalization prior
    /// (world-frame increments rotate with `G`). Free landmarks are
    /// host-relative; map landmarks must not exist yet.
    pub fn apply_gauge(&mut self, g: &SE3) {
        assert!(
            self.st.map_lms.is_empty(),
            "the gauge moves before the first orthophoto cell"
        );
        let rg = g.so3.matrix();
        let n = self.st.frame_size();
        let mut p = DMatrix::<f64>::identity(n, n);
        for b in (0..n.min(9)).step_by(3) {
            p.view_mut((b, b), (3, 3)).copy_from(&rg);
        }
        for s in self.st.frame_poses.values_mut() {
            let lin = *s.state_lin();
            let moved = PoseVelBiasState {
                t_ns: lin.t_ns,
                t_w_i: *g * lin.t_w_i,
                vel_w_i: rg * lin.vel_w_i,
                bias_gyro: lin.bias_gyro,
                bias_accel: lin.bias_accel,
            };
            let mut out = StateWithLin::new(moved, s.is_linearized());
            if s.is_linearized() {
                let mut d = Vec15::zeros();
                let head = &p * s.delta().rows(0, n);
                d.rows_mut(0, n).copy_from(&head);
                out.apply_inc(&d);
            }
            *s = out;
        }
        for pp in self.st.pose_priors.values_mut() {
            pp.t_ref = *g * pp.t_ref;
        }
        // r = H delta + b with delta = P^T delta_new: H_new = H blockdiag(P^T)
        let pt = p.transpose();
        for &(start, size) in self.marg.order.map.values() {
            let cols = self.marg.h.columns(start, size) * &pt;
            self.marg.h.columns_mut(start, size).copy_from(&cols);
        }
    }

    /// Frames arrive in increasing id order.
    pub fn add_frame(
        &mut self,
        t: FrameId,
        t_w_i: SE3,
        keyframe: bool,
        vel: Vec3,
        bg: Vec3,
        ba: Vec3,
    ) {
        assert!(
            t > self.last_state,
            "frames must arrive in increasing order"
        );
        let s = PoseVelBiasState {
            t_ns: t,
            t_w_i,
            vel_w_i: vel,
            bias_gyro: bg,
            bias_accel: ba,
        };
        self.st.frame_poses.insert(t, StateWithLin::new(s, false));
        if keyframe {
            self.kf_ids.insert(t);
        }
        self.last_state = t;
    }

    pub fn add_imu_measurement(&mut self, start: FrameId, end: FrameId, meas: ImuMeasurement) {
        let mut meas = meas;
        meas.sqrt_cov_inv();
        self.st.imu_edges.insert(start, ImuEdge { end, meas });
    }

    /// Creates a cell at `xy` with state `(dX, dY, Z)`, or keeps an existing one.
    pub fn add_map_landmark(
        &mut self,
        id: LandmarkId,
        xy: Vec2,
        state: Vec3,
        sigma_xy: f64,
        z_prior: Option<(f64, f64)>,
    ) {
        self.st.map_lms.entry(id).or_insert_with(|| MapLandmark {
            id,
            xy,
            state,
            sigma_xy,
            z_prior,
            obs: BTreeMap::new(),
            backup: state,
        });
    }

    pub fn add_map_observation(&mut self, id: LandmarkId, t: FrameId, px: Vec2) {
        self.st.map_lms.get_mut(&id).unwrap().obs.insert(t, px);
    }

    /// Free landmark hosted in keyframe `host` at the world point `p_w`.
    pub fn add_free_landmark(&mut self, id: LandmarkId, host: FrameId, p_w: Vec3) {
        let t_c_w = self.st.frame_poses[&host].pose().inverse();
        let p_c = t_c_w.transform(&p_w);
        let lm = FreeLandmark {
            id,
            host,
            direction: stereo_project(&Vec4::new(p_c.x, p_c.y, p_c.z, 0.0)),
            inv_dist: 1.0 / p_c.norm(),
            obs: BTreeMap::new(),
            backup: (Vec2::zeros(), 0.0),
        };
        self.st.free_lms.insert(id, lm);
    }

    pub fn add_free_observation(&mut self, id: LandmarkId, t: FrameId, px: Vec2) {
        self.st.free_lms.get_mut(&id).unwrap().obs.insert(t, px);
    }

    pub fn add_tilt_prior(&mut self, t: FrameId, up_body: Vec3, sigma_deg: f64) {
        self.st.tilt_priors.insert(
            t,
            TiltPrior {
                up_body: up_body.normalize(),
                sigma: sigma_deg.to_radians(),
            },
        );
    }

    pub fn add_pose_prior(&mut self, t: FrameId, t_ref: SE3, sigma_rot_deg: f64, sigma_pos: Vec3) {
        self.st.pose_priors.insert(
            t,
            PosePrior {
                t_ref,
                sigma_rot: sigma_rot_deg.to_radians(),
                sigma_pos,
            },
        );
    }

    /// Removes all observations made in frame `t`, keeping the landmarks.
    pub fn clear_observations(&mut self, t: FrameId) {
        for lm in self.st.free_lms.values_mut() {
            lm.obs.remove(&t);
        }
        for lm in self.st.map_lms.values_mut() {
            lm.obs.remove(&t);
        }
    }

    pub fn free_point_world(&self, id: LandmarkId) -> Vec3 {
        let lm = &self.st.free_lms[&id];
        let (mut p, _) = stereo_unproject(&lm.direction);
        p[3] = lm.inv_dist;
        self.st.frame_poses[&lm.host]
            .pose()
            .transform(&(p.xyz() / p[3]))
    }

    fn imu_edges(&self, touching: Option<&BTreeSet<FrameId>>) -> Vec<FrameId> {
        self.st
            .imu_edges
            .iter()
            .filter(|(t, e)| {
                self.st.frame_poses.contains_key(t) && self.st.frame_poses.contains_key(&e.end)
            })
            .filter(|(t, e)| touching.is_none_or(|s| s.contains(t) || s.contains(&e.end)))
            .map(|(t, _)| *t)
            .collect()
    }

    fn imu_error(&self) -> f64 {
        let mut err = 0.0;
        for t in self.imu_edges(None) {
            let e = &self.st.imu_edges[&t];
            let (s0, s1) = (
                self.st.frame_poses[&t].state(),
                self.st.frame_poses[&e.end].state(),
            );
            let (r, _) = e.meas.residual(
                s0,
                &self.st.gravity,
                s1,
                &s0.bias_gyro,
                &s0.bias_accel,
                false,
            );
            err += 0.5 * (e.meas.sqrt_cov_inv_ref() * r).norm_squared();
            let dt = e.meas.dt_ns() as f64 * 1e-9;
            err += 0.5
                * self
                    .st
                    .gyro_bias_weight_sqrt
                    .component_mul(&(s0.bias_gyro - s1.bias_gyro))
                    .norm_squared()
                / dt;
            err += 0.5
                * self
                    .st
                    .accel_bias_weight_sqrt
                    .component_mul(&(s0.bias_accel - s1.bias_accel))
                    .norm_squared()
                / dt;
        }
        err
    }

    fn apply_increment(&mut self, aom: &AbsOrderMap, inc: &DVector<f64>) {
        let fs = self.st.frame_size();
        for (t, p) in self.st.frame_poses.iter_mut() {
            let idx = aom.map[t].0;
            let mut full = Vec15::zeros();
            full.rows_mut(0, fs).copy_from(&inc.rows(idx, fs));
            p.apply_inc(&full);
        }
    }

    fn prior_frames(&self, only: Option<&BTreeSet<FrameId>>) -> Vec<FrameId> {
        let frames: BTreeSet<FrameId> = self
            .st
            .tilt_priors
            .keys()
            .chain(self.st.pose_priors.keys())
            .copied()
            .collect();
        frames
            .into_iter()
            .filter(|t| self.st.frame_poses.contains_key(t) && only.is_none_or(|s| s.contains(t)))
            .collect()
    }

    /// Marginalization prior first, then the remaining frames.
    fn window_order(&self) -> AbsOrderMap {
        let mut aom = self.marg.order.clone();
        let fs = self.st.frame_size();
        for t in self.st.frame_poses.keys() {
            if aom.map.contains_key(t) {
                continue;
            }
            aom.map.insert(*t, (aom.total_size, fs));
            aom.total_size += fs;
            aom.items += 1;
        }
        aom
    }

    pub fn compute_error(&self) -> f64 {
        let st = &self.st;
        let mut err: f64 = st
            .free_lms
            .values()
            .filter(|lm| lm.obs.len() >= 2)
            .map(|lm| {
                let t_w_h = st.frame_poses[&lm.host].pose();
                lm.obs
                    .iter()
                    .filter_map(|(t, obs)| {
                        let tth = if *t == lm.host {
                            Mat4::identity()
                        } else {
                            compute_rel_pose(&t_w_h, &st.frame_poses[t].pose())
                                .0
                                .matrix()
                        };
                        free_residual(obs, &lm.direction, lm.inv_dist, &tth, &st.cam, false)
                            .map(|(r, _, _)| self.opt.robust(&r).0)
                    })
                    .sum::<f64>()
            })
            .sum();
        for lm in st.map_lms.values().filter(|lm| !lm.obs.is_empty()) {
            let p = lm.point();
            for (t, obs) in &lm.obs {
                let pose = st.frame_poses[t].pose();
                if let Some((r, _, _)) = map_residual(obs, &p, &pose, &pose, &st.cam, false) {
                    err += self.opt.robust(&r).0;
                }
            }
            err += 0.5 * (lm.state.xy() / lm.sigma_xy).norm_squared();
            if let Some((z0, sz)) = lm.z_prior {
                err += 0.5 * ((lm.state.z - z0) / sz).powi(2);
            }
        }
        for t in self.prior_frames(None) {
            let pose = st.frame_poses[&t].pose();
            if let Some(p) = st.tilt_priors.get(&t) {
                err += 0.5 * (tilt_residual(&p.up_body, &pose, &pose).0 / p.sigma).norm_squared();
            }
            if let Some(p) = st.pose_priors.get(&t) {
                let w = Vec6::new(
                    1.0 / p.sigma_rot,
                    1.0 / p.sigma_rot,
                    1.0 / p.sigma_rot,
                    1.0 / p.sigma_pos.x,
                    1.0 / p.sigma_pos.y,
                    1.0 / p.sigma_pos.z,
                );
                err += 0.5
                    * pose_prior_residual(&p.t_ref, &pose, &pose)
                        .0
                        .component_mul(&w)
                        .norm_squared();
            }
        }
        err + self.imu_error() + st.marg_prior_error(&self.marg)
    }

    pub fn optimize(&mut self) -> OptimizeStats {
        let mut stats = OptimizeStats::default();
        let aom = self.window_order();
        let mut free_ids: Vec<LandmarkId> = self
            .st
            .free_lms
            .iter()
            .filter(|(_, l)| l.obs.len() >= 2)
            .map(|(id, _)| *id)
            .collect();
        let mut map_ids: Vec<LandmarkId> = self
            .st
            .map_lms
            .iter()
            .filter(|(_, l)| !l.obs.is_empty())
            .map(|(id, _)| *id)
            .collect();
        free_ids.sort_unstable();
        map_ids.sort_unstable();
        let marg = self.marg.clone();
        let priors = self.prior_frames(None);
        let imu = self.imu_edges(None);
        let mut lqr = WindowLinearization::new(
            &self.st,
            &aom,
            self.opt,
            Some(&marg),
            &free_ids,
            &map_ids,
            &priors,
            &imu,
        );

        let mut lambda = self.cfg.lambda_initial;
        let mut lambda_vee = 2.0;
        let mut terminated = false;
        let mut it = 0;
        while it <= self.cfg.max_iterations && !terminated {
            let error_total = lqr.linearize(&self.st);
            if it == 0 {
                stats.initial_cost = error_total;
            }
            lqr.perform_qr();
            while it <= self.cfg.max_iterations && !terminated {
                lqr.set_landmark_damping(lambda);
                let (mut h, b) = lqr.dense_hb(&self.st);
                for i in 0..h.nrows() {
                    h[(i, i)] += (h[(i, i)] * lambda).max(self.cfg.lambda_min);
                }
                let inc = solve_spd(&h, &b)
                    .map(|x| -x)
                    .unwrap_or_else(|| DVector::from_element(b.len(), f64::NAN));
                self.st.backup();
                let l_diff = lqr.back_substitute(&mut self.st, &inc);
                self.apply_increment(&aom, &inc);
                let after = self.compute_error();
                let f_diff = error_total - after;
                let rho = f_diff / l_diff;
                it += 1;
                let finite = inc.iter().all(|v| v.is_finite());
                if finite && l_diff > 0.0 && rho > 0.0 {
                    lambda = self
                        .cfg
                        .lambda_min
                        .max(lambda * (1.0 / 3.0f64).max(1.0 - (2.0 * rho - 1.0).powi(3)));
                    lambda_vee = 2.0;
                    stats.final_cost = after;
                    stats.iterations = it;
                    if (f_diff > 0.0 && f_diff < 1e-6) || inc.amax() < 1e-4 {
                        stats.converged = true;
                        terminated = true;
                    }
                    break;
                }
                lambda *= lambda_vee;
                lambda_vee *= 2.0;
                self.st.restore();
                stats.rejected += 1;
                if lambda > self.cfg.lambda_max {
                    terminated = true;
                }
            }
        }
        if stats.iterations == 0 {
            stats.final_cost = stats.initial_cost;
        }
        stats
    }

    fn connected_points(&self, kf: FrameId) -> usize {
        let free = self
            .st
            .free_lms
            .values()
            .filter(|l| l.host == kf && l.obs.contains_key(&self.last_state))
            .count();
        let map = self
            .st
            .map_lms
            .values()
            .filter(|l| l.obs.contains_key(&kf) && l.obs.contains_key(&self.last_state))
            .count();
        free + map
    }

    /// A keyframe that lost most of its points, else the most redundant one.
    fn select_keyframe_to_marg(&self) -> FrameId {
        let kfs: Vec<FrameId> = self.kf_ids.iter().copied().collect();
        let cand = &kfs[..kfs.len() - 2];
        for &k in cand {
            match self.num_points_kf.get(&k) {
                None | Some(0) => return k,
                Some(&n)
                    if (self.connected_points(k) as f64 / n as f64)
                        < self.cfg.kf_marg_feature_ratio =>
                {
                    return k;
                }
                _ => {}
            }
        }
        let last = self.pose(*kfs.last().unwrap()).t;
        let mut best = kfs[0];
        let mut min_score = f64::MAX;
        for &k1 in cand {
            let p1 = self.pose(k1).t;
            let denom: f64 = cand
                .iter()
                .map(|&k2| 1.0 / ((p1 - self.pose(k2).t).norm() + 1e-5))
                .sum();
            let score = (p1 - last).norm().sqrt() * denom;
            if score < min_score {
                min_score = score;
                best = k1;
            }
        }
        best
    }

    /// Removes everything attached to a frame leaving the window.
    fn remove_frame_data(&mut self, t: FrameId) {
        self.st.free_lms.retain(|_, lm| {
            let removed = lm.obs.remove(&t).is_some();
            !(lm.host == t || (removed && lm.obs.len() < 2))
        });
        for lm in self.st.map_lms.values_mut() {
            lm.obs.remove(&t);
        }
        self.st.tilt_priors.remove(&t);
        self.st.pose_priors.remove(&t);
        self.st.imu_edges.retain(|s, e| *s != t && e.end != t);
    }

    /// Drops non-keyframes and marginalizes keyframes beyond `max_kfs`.
    pub fn marginalize(&mut self) {
        self.marginalize_keyframes();
        self.st.map_lms.retain(|_, lm| !lm.obs.is_empty());
    }

    fn marginalize_keyframes(&mut self) {
        if self.kf_ids.contains(&self.last_state)
            && !self.num_points_kf.contains_key(&self.last_state)
        {
            let ls = self.last_state;
            let n = self.st.free_lms.values().filter(|l| l.host == ls).count()
                + self
                    .st
                    .map_lms
                    .values()
                    .filter(|l| l.obs.contains_key(&ls))
                    .count();
            self.num_points_kf.insert(ls, n);
        }
        let drop: Vec<FrameId> = self
            .st
            .frame_poses
            .keys()
            .filter(|t| {
                !self.kf_ids.contains(t)
                    && **t != self.last_state
                    && !self.marg.order.map.contains_key(t)
            })
            .copied()
            .collect();
        for t in drop {
            self.remove_frame_data(t);
            self.st.frame_poses.remove(&t);
        }

        let mut to_marg = BTreeSet::new();
        while self.kf_ids.len() > self.cfg.max_kfs {
            let id = self.select_keyframe_to_marg();
            to_marg.insert(id);
            self.kf_ids.remove(&id);
        }
        if to_marg.is_empty() {
            return;
        }
        let mut free_ids: Vec<LandmarkId> = self
            .st
            .free_lms
            .iter()
            .filter(|(_, l)| to_marg.contains(&l.host) && l.obs.len() >= 2)
            .map(|(id, _)| *id)
            .collect();
        free_ids.sort_unstable();

        let mut aom = self.marg.order.clone();
        let mut involved = BTreeSet::new();
        for id in &free_ids {
            involved.extend(self.st.free_lms[id].obs.keys().copied());
        }
        let imu_edges = self.imu_edges(Some(&to_marg));
        for t in &imu_edges {
            involved.insert(*t);
            involved.insert(self.st.imu_edges[t].end);
        }
        if !imu_edges.is_empty() {
            involved.extend(to_marg.iter().copied());
        }
        let n = self.st.frame_size();
        for t in involved {
            if aom.map.contains_key(&t) {
                continue;
            }
            aom.map.insert(t, (aom.total_size, n));
            aom.total_size += n;
            aom.items += 1;
        }
        // A keyframe not connected to the prior is simply dropped.
        let unconnected: Vec<FrameId> = to_marg
            .iter()
            .filter(|t| !aom.map.contains_key(t))
            .copied()
            .collect();
        for t in unconnected {
            self.remove_frame_data(t);
            self.st.frame_poses.remove(&t);
            self.num_points_kf.remove(&t);
            to_marg.remove(&t);
        }
        if to_marg.is_empty() {
            return;
        }
        if !self.cfg.marginalize_tilt_priors {
            for t in &to_marg {
                self.st.tilt_priors.remove(t);
            }
        }
        let priors = self.prior_frames(Some(&to_marg));
        let marg = self.marg.clone();
        let (q2jp, q2r) = {
            let mut lqr = WindowLinearization::new(
                &self.st,
                &aom,
                self.opt,
                Some(&marg),
                &free_ids,
                &[],
                &priors,
                &imu_edges,
            );
            lqr.linearize(&self.st);
            lqr.perform_qr();
            lqr.dense_q2(&self.st)
        };
        let mut keep = BTreeSet::new();
        let mut margi = BTreeSet::new();
        for (t, &(idx, size)) in &aom.map {
            for i in 0..size {
                if to_marg.contains(t) {
                    margi.insert(idx + i);
                } else {
                    keep.insert(idx + i);
                }
            }
        }
        let (h_new, b_new) = marginalize_sqrt_to_sqrt(&q2jp, &q2r, &keep, &margi);

        // First-estimate Jacobians from now on for every state in the prior.
        for t in aom.map.keys() {
            if !to_marg.contains(t) {
                let p = self.st.frame_poses.get_mut(t).unwrap();
                if !p.is_linearized() {
                    p.set_lin_true();
                }
            }
        }
        for t in &to_marg {
            self.remove_frame_data(*t);
            self.st.frame_poses.remove(t);
            self.num_points_kf.remove(t);
        }
        let mut kept: Vec<(usize, FrameId)> = aom
            .map
            .iter()
            .filter(|(t, _)| !to_marg.contains(t))
            .map(|(t, v)| (v.0, *t))
            .collect();
        kept.sort_unstable();
        let mut order = AbsOrderMap::default();
        for (_, t) in kept {
            order.map.insert(t, (order.total_size, n));
            order.total_size += n;
            order.items += 1;
        }
        let delta = self.st.marg_delta(&order);
        self.marg = MargLinData {
            b: b_new - &h_new * delta,
            h: h_new,
            order,
        };
    }

    /// Removes observations whose reprojection error exceeds the threshold.
    pub fn filter_outliers(&mut self) {
        let thr = self.cfg.outlier_threshold;
        if thr <= 0.0 {
            return;
        }
        let poses: HashMap<FrameId, SE3> = self
            .st
            .frame_poses
            .iter()
            .map(|(t, p)| (*t, p.pose()))
            .collect();
        let cam = self.st.cam;
        self.st.free_lms.retain(|_, lm| {
            let t_w_h = poses[&lm.host];
            let mut host_outlier = false;
            let mut removed = false;
            let (dir, inv) = (lm.direction, lm.inv_dist);
            let host = lm.host;
            lm.obs.retain(|t, obs| {
                let tth = if *t == host {
                    Mat4::identity()
                } else {
                    compute_rel_pose(&t_w_h, &poses[t]).0.matrix()
                };
                let bad = match free_residual(obs, &dir, inv, &tth, &cam, false) {
                    Some((r, _, _)) => r.norm() > thr,
                    None => true,
                };
                if bad {
                    host_outlier |= *t == host;
                    removed = true;
                }
                !bad
            });
            !(host_outlier || (removed && lm.obs.len() < 2))
        });
        for lm in self.st.map_lms.values_mut() {
            let p = lm.point();
            lm.obs.retain(|t, obs| {
                let pose = poses[t];
                matches!(map_residual(obs, &p, &pose, &pose, &cam, false), Some((r, _, _)) if r.norm() <= thr)
            });
        }
    }
}

/// `H x = b` for the damped normal equations (Cholesky, else LU like Eigen's LDLT fallback).
fn solve_spd(h: &DMatrix<f64>, b: &DVector<f64>) -> Option<DVector<f64>> {
    if let Some(ch) = h.clone().cholesky() {
        return Some(ch.solve(b));
    }
    h.clone().lu().solve(b)
}

/// Pose of a body frame from a camera-to-world rotation and centre.
pub fn to_se3(r: &Mat3, c: &Vec3) -> SE3 {
    SE3::new(SO3::from_matrix(r), *c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ortho::{
        project_point,
        tests::{intrinsics, nadir_camera},
    };
    use rand::{Rng, SeedableRng, rngs::StdRng};

    fn backend(inertial: bool) -> Backend {
        let cfg = BackendConfig {
            inertial,
            ..Default::default()
        };
        Backend::new(Pinhole::from_k(&intrinsics()), cfg)
    }

    #[test]
    fn factor_jacobians_match_finite_differences() {
        let cam = Pinhole::from_k(&intrinsics());
        let inc_pose = |t: &SE3, d: &Vec6| {
            SE3::new(
                SO3::exp(&d.fixed_rows::<3>(3).into()) * t.so3,
                t.t + d.fixed_rows::<3>(0),
            )
        };
        let th = SE3::from_rc(&nadir_camera(0.3, 0.05), &Vec3::new(1.0, 2.0, 50.0));
        let tt = SE3::from_rc(&nadir_camera(0.35, -0.02), &Vec3::new(6.0, 3.0, 49.0));
        let p_w = Vec3::new(4.0, 1.0, 2.0);
        let p_c = th.inverse().transform(&p_w);
        let dir = stereo_project(&Vec4::new(p_c.x, p_c.y, p_c.z, 0.0));
        let inv = 1.0 / p_c.norm();
        let (rel, d_h, d_t) = compute_rel_pose(&th, &tt);
        let obs = Vec2::new(300.0, 200.0);
        let (r0, jxi, jl) = free_residual(&obs, &dir, inv, &rel.matrix(), &cam, true).unwrap();
        let h = 1e-6;
        for k in 0..6 {
            let mut d = Vec6::zeros();
            d[k] = h;
            let rh = compute_rel_pose(&inc_pose(&th, &d), &tt).0;
            let r1 = free_residual(&obs, &dir, inv, &rh.matrix(), &cam, false)
                .unwrap()
                .0;
            let a = (jxi * d_h).column(k).into_owned();
            assert!(
                ((r1 - r0) / h - a).norm() < 1e-3 * (1.0 + a.norm()),
                "host col {k}: {:?} vs {:?}",
                (r1 - r0) / h,
                a
            );
            let rt = compute_rel_pose(&th, &inc_pose(&tt, &d)).0;
            let r1 = free_residual(&obs, &dir, inv, &rt.matrix(), &cam, false)
                .unwrap()
                .0;
            let a = (jxi * d_t).column(k).into_owned();
            assert!(
                ((r1 - r0) / h - a).norm() < 1e-3 * (1.0 + a.norm()),
                "target col {k}: {:?} vs {:?}",
                (r1 - r0) / h,
                a
            );
        }
        for k in 0..3 {
            let (mut dd, mut ii) = (dir, inv);
            if k < 2 {
                dd[k] += h;
            } else {
                ii += h;
            }
            let r1 = free_residual(&obs, &dd, ii, &rel.matrix(), &cam, false)
                .unwrap()
                .0;
            let a = jl.column(k).into_owned();
            assert!(
                ((r1 - r0) / h - a).norm() < 1e-3 * (1.0 + a.norm()),
                "lm col {k}"
            );
        }
        // Map residual and the pose prior.
        let (m0, mj, mp) = map_residual(&obs, &p_w, &tt, &tt, &cam, true).unwrap();
        for k in 0..6 {
            let mut d = Vec6::zeros();
            d[k] = h;
            let t1 = inc_pose(&tt, &d);
            let r1 = map_residual(&obs, &p_w, &t1, &t1, &cam, false).unwrap().0;
            assert!(
                ((r1 - m0) / h - mj.column(k)).norm() < 1e-3 * (1.0 + mj.column(k).norm()),
                "map col {k}"
            );
        }
        for k in 0..3 {
            let mut q = p_w;
            q[k] += h;
            let r1 = map_residual(&obs, &q, &tt, &tt, &cam, false).unwrap().0;
            assert!(
                ((r1 - m0) / h - mp.column(k)).norm() < 1e-3 * (1.0 + mp.column(k).norm()),
                "map point col {k}"
            );
        }
        let tref = SE3::from_rc(&nadir_camera(0.33, 0.0), &Vec3::new(5.0, 3.5, 48.0));
        let (pr0, pj) = pose_prior_residual(&tref, &tt, &tt);
        for k in 0..6 {
            let mut d = Vec6::zeros();
            d[k] = h;
            let t1 = inc_pose(&tt, &d);
            let r1 = pose_prior_residual(&tref, &t1, &t1).0;
            assert!(
                ((r1 - pr0) / h - pj.column(k)).norm() < 1e-4,
                "prior col {k}"
            );
        }
    }

    /// Cells and free points seen from a short flight; perturbed initial poses
    /// and heights converge back to the truth.
    #[test]
    fn window_ba_recovers_poses_and_heights() {
        let mut rng = StdRng::seed_from_u64(3);
        let k = intrinsics();
        let mut be = backend(false);
        let poses: Vec<(Mat3, Vec3)> = (0..6)
            .map(|i| {
                (
                    nadir_camera(0.2 + 0.01 * i as f64, 0.02),
                    Vec3::new(8.0 * i as f64, 1.5 * i as f64, 60.0),
                )
            })
            .collect();
        let pts: Vec<Vec3> = (0..250)
            .map(|_| {
                Vec3::new(
                    rng.gen_range(-20.0..60.0),
                    rng.gen_range(-25.0..30.0),
                    rng.gen_range(-3.0..12.0),
                )
            })
            .collect();
        for (i, (r, c)) in poses.iter().enumerate() {
            let noisy = if i == 0 {
                *c
            } else {
                c + Vec3::new(
                    rng.gen_range(-1.0..1.0),
                    rng.gen_range(-1.0..1.0),
                    rng.gen_range(-0.5..0.5),
                )
            };
            if i == 0 {
                be.initialize(
                    0,
                    to_se3(r, &noisy),
                    Vec3::zeros(),
                    Vec3::zeros(),
                    Vec3::zeros(),
                );
            } else {
                be.add_frame(
                    i as i64,
                    to_se3(r, &noisy),
                    true,
                    Vec3::zeros(),
                    Vec3::zeros(),
                    Vec3::zeros(),
                );
            }
        }
        for (j, p) in pts.iter().enumerate() {
            let id = j as i64;
            be.add_map_landmark(
                id,
                p.xy(),
                Vec3::new(0.0, 0.0, p.z + rng.gen_range(-2.0..2.0)),
                1.0,
                None,
            );
            for (i, (r, c)) in poses.iter().enumerate() {
                let (uv, d) = project_point(&k, r, c, p);
                if d > 0.0 && uv.x > 0.0 && uv.y > 0.0 && uv.x < 1280.0 && uv.y < 720.0 {
                    be.add_map_observation(id, i as i64, uv);
                }
            }
        }
        let stats = be.optimize();
        assert!(
            stats.final_cost < 1e-3 * stats.initial_cost.max(1.0),
            "{stats:?}"
        );
        for (i, (_, c)) in poses.iter().enumerate() {
            assert!(
                (be.pose(i as i64).t - c).norm() < 0.05,
                "frame {i}: {:?} vs {c:?}",
                be.pose(i as i64).t
            );
        }
        for (j, p) in pts.iter().enumerate().take(50) {
            let lm = &be.state().map_lms[&(j as i64)];
            if lm.obs.len() >= 3 {
                assert!((lm.point() - p).norm() < 0.1, "lm {j}");
            }
        }
        // Marginalizing keeps a consistent prior.
        be.marginalize();
        let before = be.compute_error();
        assert!(before.is_finite());
    }

    #[test]
    fn marginalization_shrinks_window() {
        let mut rng = StdRng::seed_from_u64(9);
        let k = intrinsics();
        let mut be = backend(false);
        let n_frames = 12;
        let poses: Vec<(Mat3, Vec3)> = (0..n_frames)
            .map(|i| (nadir_camera(0.1, 0.0), Vec3::new(3.0 * i as f64, 0.0, 50.0)))
            .collect();
        let pts: Vec<Vec3> = (0..400)
            .map(|_| {
                Vec3::new(
                    rng.gen_range(-20.0..60.0),
                    rng.gen_range(-20.0..20.0),
                    rng.gen_range(0.0..5.0),
                )
            })
            .collect();
        for (i, (r, c)) in poses.iter().enumerate() {
            if i == 0 {
                be.initialize(0, to_se3(r, c), Vec3::zeros(), Vec3::zeros(), Vec3::zeros());
            } else {
                be.add_frame(
                    i as i64,
                    to_se3(r, c),
                    true,
                    Vec3::zeros(),
                    Vec3::zeros(),
                    Vec3::zeros(),
                );
            }
            for (j, p) in pts.iter().enumerate() {
                let (uv, d) = project_point(&k, r, c, p);
                if d > 0.0 && uv.x > 0.0 && uv.y > 0.0 && uv.x < 1280.0 && uv.y < 720.0 {
                    be.add_map_landmark(j as i64, p.xy(), Vec3::new(0.0, 0.0, p.z), 1.0, None);
                    be.add_map_observation(j as i64, i as i64, uv);
                }
            }
            be.optimize();
            be.marginalize();
            assert!(be.keyframes().len() <= 8);
        }
        assert_eq!(be.keyframes().len(), 8);
        for t in be.keyframes() {
            assert!((be.pose(*t).t - poses[*t as usize].1).norm() < 1e-3);
        }
    }
}
