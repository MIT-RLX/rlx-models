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

//! IMU states and preintegration — port of Basalt's `imu_types.h`,
//! `utils/imu_types.h` (`PoseVelBiasStateWithLin`) and `preintegration.h`
//! (BSD-3-Clause, Vladyslav Usenko and Nikolaus Demmel).
//!
//! State increments are `[p, R, v, b_g, b_a]` with `p' = p + dp`,
//! `R' = exp(dR) R`.

use nalgebra::{SMatrix, SVector};

use crate::lie::{
    Mat3, SE3, SO3, Vec3, hat, left_jacobian_inv, right_jacobian, right_jacobian_inv,
};

pub type Vec9 = SVector<f64, 9>;
pub type Vec15 = SVector<f64, 15>;
pub type Mat9 = SMatrix<f64, 9, 9>;
pub type Mat93 = SMatrix<f64, 9, 3>;

/// One IMU sample in the body (camera) frame.
#[derive(Debug, Clone, Copy, Default)]
pub struct ImuData {
    pub t_ns: i64,
    pub accel: Vec3,
    pub gyro: Vec3,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PoseVelState {
    pub t_ns: i64,
    pub t_w_i: SE3,
    pub vel_w_i: Vec3,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PoseVelBiasState {
    pub t_ns: i64,
    pub t_w_i: SE3,
    pub vel_w_i: Vec3,
    pub bias_gyro: Vec3,
    pub bias_accel: Vec3,
}

impl PoseVelBiasState {
    pub fn pose_vel(&self) -> PoseVelState {
        PoseVelState {
            t_ns: self.t_ns,
            t_w_i: self.t_w_i,
            vel_w_i: self.vel_w_i,
        }
    }

    pub fn apply_inc(&mut self, inc: &Vec15) {
        self.t_w_i.t += inc.fixed_rows::<3>(0);
        self.t_w_i.so3 = SO3::exp(&inc.fixed_rows::<3>(3).into()) * self.t_w_i.so3;
        self.vel_w_i += inc.fixed_rows::<3>(6);
        self.bias_gyro += inc.fixed_rows::<3>(9);
        self.bias_accel += inc.fixed_rows::<3>(12);
    }
}

/// Frame state with first-estimate linearization (Basalt
/// `PoseVelBiasStateWithLin`). Once linearized, increments accumulate in a
/// delta on top of the fixed linearization point.
#[derive(Debug, Clone, Copy)]
pub struct StateWithLin {
    linearized: bool,
    delta: Vec15,
    lin: PoseVelBiasState,
    current: PoseVelBiasState,
    backup: (Vec15, PoseVelBiasState, PoseVelBiasState),
}

impl StateWithLin {
    pub fn new(state: PoseVelBiasState, linearized: bool) -> Self {
        Self {
            linearized,
            delta: Vec15::zeros(),
            lin: state,
            current: state,
            backup: (Vec15::zeros(), state, state),
        }
    }

    pub fn set_lin_true(&mut self) {
        self.linearized = true;
        self.current = self.lin;
    }

    pub fn apply_inc(&mut self, inc: &Vec15) {
        if !self.linearized {
            self.lin.apply_inc(inc);
        } else {
            self.delta += inc;
            self.current = self.lin;
            self.current.apply_inc(&self.delta);
        }
    }

    pub fn state(&self) -> &PoseVelBiasState {
        if self.linearized {
            &self.current
        } else {
            &self.lin
        }
    }
    pub fn state_lin(&self) -> &PoseVelBiasState {
        &self.lin
    }
    pub fn pose(&self) -> SE3 {
        self.state().t_w_i
    }
    pub fn pose_lin(&self) -> SE3 {
        self.lin.t_w_i
    }
    pub fn is_linearized(&self) -> bool {
        self.linearized
    }
    pub fn delta(&self) -> &Vec15 {
        &self.delta
    }
    pub fn backup(&mut self) {
        self.backup = (self.delta, self.lin, self.current);
    }
    pub fn restore(&mut self) {
        (self.delta, self.lin, self.current) = self.backup;
    }
}

/// Basalt `IntegratedImuMeasurement<double>`.
#[derive(Debug, Clone)]
pub struct ImuMeasurement {
    start_t_ns: i64,
    delta: PoseVelState,
    cov: Mat9,
    sqrt_cov_inv: Option<Mat9>,
    d_state_d_ba: Mat93,
    d_state_d_bg: Mat93,
    bias_gyro_lin: Vec3,
    bias_accel_lin: Vec3,
}

/// Jacobians of [`ImuMeasurement::residual`].
pub struct ImuResidualJac {
    pub d_state0: Mat9,
    pub d_state1: Mat9,
    pub d_bg: Mat93,
    pub d_ba: Mat93,
}

impl ImuMeasurement {
    pub fn new(start_t_ns: i64, bias_gyro_lin: Vec3, bias_accel_lin: Vec3) -> Self {
        Self {
            start_t_ns,
            delta: PoseVelState::default(),
            cov: Mat9::zeros(),
            sqrt_cov_inv: None,
            d_state_d_ba: Mat93::zeros(),
            d_state_d_bg: Mat93::zeros(),
            bias_gyro_lin,
            bias_accel_lin,
        }
    }

    fn propagate(curr: &PoseVelState, data: &ImuData) -> (PoseVelState, Mat9, Mat93, Mat93) {
        let dt = (data.t_ns - curr.t_ns) as f64 * 1e-9;
        let r_half = curr.t_w_i.so3 * SO3::exp(&(0.5 * dt * data.gyro));
        let rr_half = r_half.matrix();
        let accel_world = rr_half * data.accel;
        let so3 = curr.t_w_i.so3 * SO3::exp(&(dt * data.gyro));
        let next = PoseVelState {
            t_ns: data.t_ns,
            t_w_i: SE3::new(
                so3,
                curr.t_w_i.t + curr.vel_w_i * dt + 0.5 * accel_world * dt * dt,
            ),
            vel_w_i: curr.vel_w_i + accel_world * dt,
        };
        let mut f = Mat9::identity();
        for i in 0..3 {
            f[(i, 6 + i)] = dt;
        }
        let ha = hat(&(-accel_world * dt));
        f.fixed_view_mut::<3, 3>(6, 3).copy_from(&ha);
        f.fixed_view_mut::<3, 3>(0, 3).copy_from(&(ha * dt * 0.5));
        let mut a = Mat93::zeros();
        a.fixed_view_mut::<3, 3>(0, 0)
            .copy_from(&(0.5 * rr_half * dt * dt));
        a.fixed_view_mut::<3, 3>(6, 0).copy_from(&(rr_half * dt));
        let mut g = Mat93::zeros();
        let jr = right_jacobian(&(dt * data.gyro));
        let jr2 = right_jacobian(&(0.5 * dt * data.gyro));
        g.fixed_view_mut::<3, 3>(3, 0)
            .copy_from(&(next.t_w_i.so3.matrix() * jr * dt));
        let g6 = ha * rr_half * jr2 * 0.5 * dt;
        g.fixed_view_mut::<3, 3>(6, 0).copy_from(&g6);
        g.fixed_view_mut::<3, 3>(0, 0).copy_from(&(0.5 * dt * g6));
        (next, f, a, g)
    }

    pub fn integrate(&mut self, data: &ImuData, accel_cov: &Vec3, gyro_cov: &Vec3) {
        let corrected = ImuData {
            t_ns: data.t_ns - self.start_t_ns,
            accel: data.accel - self.bias_accel_lin,
            gyro: data.gyro - self.bias_gyro_lin,
        };
        let (next, f, a, g) = Self::propagate(&self.delta, &corrected);
        self.delta = next;
        self.cov = f * self.cov * f.transpose()
            + a * Mat3::from_diagonal(accel_cov) * a.transpose()
            + g * Mat3::from_diagonal(gyro_cov) * g.transpose();
        self.sqrt_cov_inv = None;
        self.d_state_d_ba = -a + f * self.d_state_d_ba;
        self.d_state_d_bg = -g + f * self.d_state_d_bg;
    }

    pub fn predict_state(&self, s0: &PoseVelBiasState, g: &Vec3) -> PoseVelState {
        let dt = self.delta.t_ns as f64 * 1e-9;
        PoseVelState {
            t_ns: s0.t_ns + self.delta.t_ns,
            t_w_i: SE3::new(
                s0.t_w_i.so3 * self.delta.t_w_i.so3,
                s0.t_w_i.t
                    + s0.vel_w_i * dt
                    + 0.5 * g * dt * dt
                    + s0.t_w_i.so3.rotate(&self.delta.t_w_i.t),
            ),
            vel_w_i: s0.vel_w_i + g * dt + s0.t_w_i.so3.rotate(&self.delta.vel_w_i),
        }
    }

    pub fn residual(
        &self,
        s0: &PoseVelBiasState,
        g: &Vec3,
        s1: &PoseVelBiasState,
        bg: &Vec3,
        ba: &Vec3,
        jac: bool,
    ) -> (Vec9, Option<ImuResidualJac>) {
        let dt = self.delta.t_ns as f64 * 1e-9;
        let bg_diff = self.d_state_d_bg * (bg - self.bias_gyro_lin);
        let ba_diff = self.d_state_d_ba * (ba - self.bias_accel_lin);
        let r0_inv = s0.t_w_i.so3.inverse().matrix();
        let tmp = r0_inv * (s1.t_w_i.t - s0.t_w_i.t - s0.vel_w_i * dt - 0.5 * g * dt * dt);
        let mut res = Vec9::zeros();
        let p =
            tmp - (self.delta.t_w_i.t + bg_diff.fixed_rows::<3>(0) + ba_diff.fixed_rows::<3>(0));
        res.fixed_rows_mut::<3>(0).copy_from(&p);
        let rot = (SO3::exp(&bg_diff.fixed_rows::<3>(3).into())
            * self.delta.t_w_i.so3
            * s1.t_w_i.so3.inverse()
            * s0.t_w_i.so3)
            .log();
        res.fixed_rows_mut::<3>(3).copy_from(&rot);
        let tmp2 = r0_inv * (s1.vel_w_i - s0.vel_w_i - g * dt);
        let v =
            tmp2 - (self.delta.vel_w_i + bg_diff.fixed_rows::<3>(6) + ba_diff.fixed_rows::<3>(6));
        res.fixed_rows_mut::<3>(6).copy_from(&v);
        if !jac {
            return (res, None);
        }
        let j = right_jacobian_inv(&rot);
        let mut d0 = Mat9::zeros();
        d0.fixed_view_mut::<3, 3>(0, 0).copy_from(&(-r0_inv));
        d0.fixed_view_mut::<3, 3>(0, 3)
            .copy_from(&(hat(&tmp) * r0_inv));
        d0.fixed_view_mut::<3, 3>(3, 3).copy_from(&(j * r0_inv));
        d0.fixed_view_mut::<3, 3>(6, 3)
            .copy_from(&(hat(&tmp2) * r0_inv));
        d0.fixed_view_mut::<3, 3>(0, 6).copy_from(&(-r0_inv * dt));
        d0.fixed_view_mut::<3, 3>(6, 6).copy_from(&(-r0_inv));
        let mut d1 = Mat9::zeros();
        d1.fixed_view_mut::<3, 3>(0, 0).copy_from(&r0_inv);
        d1.fixed_view_mut::<3, 3>(3, 3).copy_from(&(-j * r0_inv));
        d1.fixed_view_mut::<3, 3>(6, 6).copy_from(&r0_inv);
        let mut d_bg = -self.d_state_d_bg;
        let jl = left_jacobian_inv(&rot);
        let blk = jl * self.d_state_d_bg.fixed_view::<3, 3>(3, 0);
        d_bg.fixed_view_mut::<3, 3>(3, 0).copy_from(&blk);
        (
            res,
            Some(ImuResidualJac {
                d_state0: d0,
                d_state1: d1,
                d_bg,
                d_ba: -self.d_state_d_ba,
            }),
        )
    }

    pub fn dt_ns(&self) -> i64 {
        self.delta.t_ns
    }

    /// `W` with `W^T W = cov^-1`; zero rows where the covariance is singular.
    pub fn sqrt_cov_inv(&mut self) -> Mat9 {
        if let Some(w) = self.sqrt_cov_inv {
            return w;
        }
        let w = sqrt_inverse(&self.cov);
        self.sqrt_cov_inv = Some(w);
        w
    }

    /// Like [`Self::sqrt_cov_inv`] without caching (for shared references).
    pub fn sqrt_cov_inv_ref(&self) -> Mat9 {
        self.sqrt_cov_inv.unwrap_or_else(|| sqrt_inverse(&self.cov))
    }
}

/// Square-root information of a symmetric PSD covariance: `D^-1/2 V^T` from
/// its eigen-decomposition (singular directions get zero weight, like
/// Basalt's LDLT with `D < min`).
fn sqrt_inverse(cov: &Mat9) -> Mat9 {
    let eig = cov.symmetric_eigen();
    let mut w = Mat9::zeros();
    for i in 0..9 {
        let d = eig.eigenvalues[i];
        if d > f64::MIN_POSITIVE {
            let row = eig.eigenvectors.column(i).transpose() / d.sqrt();
            w.set_row(i, &row);
        }
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preintegration_predicts_constant_acceleration() {
        let g = Vec3::new(0.0, 0.0, -9.81);
        let mut m = ImuMeasurement::new(0, Vec3::zeros(), Vec3::zeros());
        // Hovering body accelerating along x at 1 m/s^2: specific force = a - g.
        let a = Vec3::new(1.0, 0.0, 0.0);
        let cov = Vec3::repeat(1e-4);
        for k in 1..=200 {
            m.integrate(
                &ImuData {
                    t_ns: k * 5_000_000,
                    accel: a - g,
                    gyro: Vec3::zeros(),
                },
                &cov,
                &cov,
            );
        }
        let s0 = PoseVelBiasState::default();
        let s1 = m.predict_state(&s0, &g);
        assert!((s1.t_w_i.t - Vec3::new(0.5, 0.0, 0.0)).norm() < 1e-9);
        assert!((s1.vel_w_i - Vec3::new(1.0, 0.0, 0.0)).norm() < 1e-9);
        let s1b = PoseVelBiasState {
            t_ns: s1.t_ns,
            t_w_i: s1.t_w_i,
            vel_w_i: s1.vel_w_i,
            ..Default::default()
        };
        let (r, _) = m.residual(&s0, &g, &s1b, &Vec3::zeros(), &Vec3::zeros(), false);
        assert!(r.norm() < 1e-9);
        let w = m.sqrt_cov_inv();
        let back = w.transpose() * w * m.cov;
        assert!((back - Mat9::identity()).norm() < 1e-6);
    }

    #[test]
    fn residual_jacobians_match_finite_differences() {
        let g = Vec3::new(0.0, 0.0, -9.81);
        let mut m = ImuMeasurement::new(0, Vec3::new(0.01, -0.02, 0.0), Vec3::new(0.1, 0.0, -0.1));
        let cov = Vec3::repeat(1e-4);
        for k in 1..=50 {
            let t = k as f64 * 0.01;
            m.integrate(
                &ImuData {
                    t_ns: k * 10_000_000,
                    accel: Vec3::new(0.3 * t.sin(), 0.2, 9.7),
                    gyro: Vec3::new(0.1, -0.2 * t, 0.05),
                },
                &cov,
                &cov,
            );
        }
        let s0 = PoseVelBiasState {
            t_w_i: SE3::new(
                SO3::exp(&Vec3::new(0.1, 0.2, -0.3)),
                Vec3::new(1.0, 2.0, 3.0),
            ),
            vel_w_i: Vec3::new(0.5, -0.2, 0.1),
            ..Default::default()
        };
        let mut s1 = s0;
        s1.t_w_i = SE3::new(
            SO3::exp(&Vec3::new(0.15, 0.1, -0.2)),
            Vec3::new(1.4, 2.1, 2.9),
        );
        s1.vel_w_i = Vec3::new(0.6, -0.1, 0.0);
        let bg = Vec3::new(0.012, -0.018, 0.001);
        let ba = Vec3::new(0.11, 0.01, -0.09);
        let (r, j) = m.residual(&s0, &g, &s1, &bg, &ba, true);
        let j = j.unwrap();
        let h = 1e-6;
        for k in 0..9 {
            let mut inc = Vec15::zeros();
            inc[k] = h;
            let mut s = s0;
            s.apply_inc(&inc);
            let (rp, _) = m.residual(&s, &g, &s1, &bg, &ba, false);
            assert!(
                ((rp - r) / h - j.d_state0.column(k)).norm() < 1e-4,
                "d0 col {k}"
            );
            let mut s = s1;
            s.apply_inc(&inc);
            let (rp, _) = m.residual(&s0, &g, &s, &bg, &ba, false);
            assert!(
                ((rp - r) / h - j.d_state1.column(k)).norm() < 1e-4,
                "d1 col {k}"
            );
        }
        for k in 0..3 {
            let mut d = Vec3::zeros();
            d[k] = h;
            let (rp, _) = m.residual(&s0, &g, &s1, &(bg + d), &ba, false);
            assert!(
                ((rp - r) / h - j.d_bg.column(k)).norm() < 1e-3,
                "bg col {k}"
            );
            let (rp, _) = m.residual(&s0, &g, &s1, &bg, &(ba + d), false);
            assert!(
                ((rp - r) / h - j.d_ba.column(k)).norm() < 1e-4,
                "ba col {k}"
            );
        }
    }
}
