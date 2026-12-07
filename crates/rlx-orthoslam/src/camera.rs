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

//! Camera models of the estimator: Basalt's pinhole (the window's model),
//! the rad-tan distortion of raw footage (`PinholeRadtan8Camera` with
//! `k3..k6 = 0`) and the stereographic bearing of free landmarks.

use nalgebra::{Matrix2, Matrix2x3, Matrix2x4, Matrix4x2};

use crate::lie::{EPS, Mat3, Vec2, Vec3, Vec4};

/// Basalt `PinholeCamera<double>`; valid for `z >= sqrt(1e-10)`.
#[derive(Debug, Clone, Copy)]
pub struct Pinhole {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
}

impl Pinhole {
    pub fn from_k(k: &Mat3) -> Self {
        Self {
            fx: k[(0, 0)],
            fy: k[(1, 1)],
            cx: k[(0, 2)],
            cy: k[(1, 2)],
        }
    }

    /// Projects `p` (3D); returns the pixel, its validity and the 2x3 Jacobian.
    pub fn project(&self, p: &Vec3) -> (Vec2, bool, Matrix2x3<f64>) {
        let (x, y, z) = (p.x, p.y, p.z);
        let uv = Vec2::new(self.fx * x / z + self.cx, self.fy * y / z + self.cy);
        let z2 = z * z;
        let j = Matrix2x3::new(
            self.fx / z,
            0.0,
            -self.fx * x / z2,
            0.0,
            self.fy / z,
            -self.fy * y / z2,
        );
        (uv, z >= EPS.sqrt(), j)
    }

    /// Homogeneous variant (`Vec4`): the 4th coordinate does not enter.
    pub fn project4(&self, p: &Vec4) -> (Vec2, bool, Matrix2x4<f64>) {
        let (uv, ok, j3) = self.project(&p.xyz());
        let mut j = Matrix2x4::zeros();
        j.fixed_view_mut::<2, 3>(0, 0).copy_from(&j3);
        (uv, ok, j)
    }
}

/// Rad-tan distortion (k1, k2, p1, p2) on top of a pinhole `K`.
#[derive(Debug, Clone, Copy)]
pub struct RadTan {
    pub pin: Pinhole,
    pub k1: f64,
    pub k2: f64,
    pub p1: f64,
    pub p2: f64,
}

impl RadTan {
    fn distort_norm(&self, xp: f64, yp: f64) -> (Vec2, Matrix2<f64>) {
        let (k1, k2, p1, p2) = (self.k1, self.k2, self.p1, self.p2);
        let r2 = xp * xp + yp * yp;
        let cd = 1.0 + r2 * (k1 + r2 * k2);
        let dcd = k1 + 2.0 * k2 * r2; // d cd / d r2
        let dx = 2.0 * p1 * xp * yp + p2 * (r2 + 2.0 * xp * xp);
        let dy = 2.0 * p2 * xp * yp + p1 * (r2 + 2.0 * yp * yp);
        let out = Vec2::new(xp * cd + dx, yp * cd + dy);
        let j = Matrix2::new(
            cd + xp * dcd * 2.0 * xp + 2.0 * p1 * yp + 6.0 * p2 * xp,
            xp * dcd * 2.0 * yp + 2.0 * p1 * xp + 2.0 * p2 * yp,
            yp * dcd * 2.0 * xp + 2.0 * p2 * yp + 2.0 * p1 * xp,
            cd + yp * dcd * 2.0 * yp + 2.0 * p2 * xp + 6.0 * p1 * yp,
        );
        (out, j)
    }

    /// Pixel of the 3D point `p`.
    pub fn project(&self, p: &Vec3) -> Vec2 {
        let (d, _) = self.distort_norm(p.x / p.z, p.y / p.z);
        Vec2::new(
            self.pin.fx * d.x + self.pin.cx,
            self.pin.fy * d.y + self.pin.cy,
        )
    }

    /// Unit ray of a raw pixel (Basalt: 5 Gauss-Newton steps).
    pub fn unproject(&self, px: &Vec2) -> Vec3 {
        let dist = Vec2::new(
            (px.x - self.pin.cx) / self.pin.fx,
            (px.y - self.pin.cy) / self.pin.fy,
        );
        let mut und = dist;
        for _ in 0..5 {
            let (f, j) = self.distort_norm(und.x, und.y);
            let r = f - dist;
            if let Some(ji) = j.try_inverse() {
                und -= ji * r;
            }
            if r.norm() < EPS.sqrt() {
                break;
            }
        }
        let n = 1.0 / (und.norm_squared() + 1.0).sqrt();
        Vec3::new(und.x * n, und.y * n, n)
    }
}

/// Basalt `StereographicParam::project` of a host-frame point.
pub fn stereo_project(p: &Vec4) -> Vec2 {
    let s = p.xyz().norm();
    let n = 1.0 / (p.z + s);
    Vec2::new(p.x * n, p.y * n)
}

/// Basalt `StereographicParam::unproject` with its 4x2 Jacobian.
pub fn stereo_unproject(proj: &Vec2) -> (Vec4, Matrix4x2<f64>) {
    let x2 = proj.x * proj.x;
    let y2 = proj.y * proj.y;
    let r2 = x2 + y2;
    let ni = 2.0 / (1.0 + r2);
    let p = Vec4::new(proj.x * ni, proj.y * ni, ni - 1.0, 0.0);
    let ni2 = ni * ni;
    let xy = proj.x * proj.y;
    let j = Matrix4x2::new(
        ni - x2 * ni2,
        -xy * ni2,
        -xy * ni2,
        ni - y2 * ni2,
        -proj.x * ni2,
        -proj.y * ni2,
        0.0,
        0.0,
    );
    (p, j)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radtan_roundtrip() {
        let cam = RadTan {
            pin: Pinhole {
                fx: 800.0,
                fy: 790.0,
                cx: 640.0,
                cy: 360.0,
            },
            k1: -0.12,
            k2: 0.03,
            p1: 1e-3,
            p2: -5e-4,
        };
        let p = Vec3::new(0.3, -0.2, 1.0);
        let px = cam.project(&p);
        let r = cam.unproject(&px);
        assert!((r / r.z - p).norm() < 1e-9);
    }

    #[test]
    fn stereographic_roundtrip_and_jacobian() {
        let d = Vec2::new(0.2, -0.1);
        let (p, j) = stereo_unproject(&d);
        assert!((stereo_project(&p) - d).norm() < 1e-12);
        let h = 1e-6;
        for k in 0..2 {
            let mut dp = d;
            dp[k] += h;
            let num = (stereo_unproject(&dp).0 - p) / h;
            assert!((num - j.column(k)).norm() < 1e-5);
        }
    }
}
