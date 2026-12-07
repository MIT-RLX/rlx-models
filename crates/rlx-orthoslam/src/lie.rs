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

//! SO(3) / SE(3) with the conventions of Sophus and Basalt's `sophus_utils`.
//!
//! Increments of a body pose are `[v, w]`: `p' = p + v`, `R' = exp(w) R`
//! (Basalt `PoseState::incPose`). The adjoint is Sophus' `[R, t^R; 0, R]`
//! (translation first).

use nalgebra::{Matrix3, Matrix4, Matrix6, UnitQuaternion, Vector3};

pub type Vec2 = nalgebra::Vector2<f64>;
pub type Vec3 = Vector3<f64>;
pub type Vec4 = nalgebra::Vector4<f64>;
pub type Vec6 = nalgebra::Vector6<f64>;
pub type Mat2 = nalgebra::Matrix2<f64>;
pub type Mat3 = Matrix3<f64>;
pub type Mat4 = Matrix4<f64>;
pub type Mat6 = Matrix6<f64>;

/// Sophus `Constants<double>::epsilon()`.
pub const EPS: f64 = 1e-10;

/// Skew-symmetric matrix of `v`.
pub fn hat(v: &Vec3) -> Mat3 {
    Mat3::new(0.0, -v.z, v.y, v.z, 0.0, -v.x, -v.y, v.x, 0.0)
}

/// Rotation in SO(3), stored as a unit quaternion like Sophus.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SO3(pub UnitQuaternion<f64>);

impl Default for SO3 {
    fn default() -> Self {
        Self::identity()
    }
}

impl SO3 {
    pub fn identity() -> Self {
        Self(UnitQuaternion::identity())
    }
    pub fn exp(w: &Vec3) -> Self {
        Self(UnitQuaternion::from_scaled_axis(*w))
    }
    /// Rotation vector with angle in `[0, pi]`.
    pub fn log(&self) -> Vec3 {
        self.0.scaled_axis()
    }
    /// Nearest rotation of a (nearly orthogonal) matrix, via the quaternion
    /// like Eigen's `Quaterniond(R).normalized()`.
    pub fn from_matrix(r: &Mat3) -> Self {
        let rot = nalgebra::Rotation3::from_matrix_unchecked(*r);
        Self(UnitQuaternion::from_rotation_matrix(&rot))
    }
    pub fn matrix(&self) -> Mat3 {
        self.0.to_rotation_matrix().into_inner()
    }
    pub fn inverse(&self) -> Self {
        Self(self.0.inverse())
    }
    pub fn rotate(&self, p: &Vec3) -> Vec3 {
        self.0 * p
    }
}

impl std::ops::Mul for SO3 {
    type Output = SO3;
    fn mul(self, rhs: SO3) -> SO3 {
        SO3(self.0 * rhs.0)
    }
}

/// Rigid transform `x -> R x + t`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SE3 {
    pub so3: SO3,
    pub t: Vec3,
}

impl Default for SE3 {
    fn default() -> Self {
        Self::identity()
    }
}

impl SE3 {
    pub fn identity() -> Self {
        Self {
            so3: SO3::identity(),
            t: Vec3::zeros(),
        }
    }
    pub fn new(so3: SO3, t: Vec3) -> Self {
        Self { so3, t }
    }
    /// Camera-to-world rotation and centre (`toSE3` of the C++ system).
    pub fn from_rc(r: &Mat3, c: &Vec3) -> Self {
        Self::new(SO3::from_matrix(r), *c)
    }
    pub fn inverse(&self) -> Self {
        let ri = self.so3.inverse();
        Self::new(ri, -ri.rotate(&self.t))
    }
    pub fn transform(&self, p: &Vec3) -> Vec3 {
        self.so3.rotate(p) + self.t
    }
    pub fn matrix(&self) -> Mat4 {
        let mut m = Mat4::identity();
        m.fixed_view_mut::<3, 3>(0, 0).copy_from(&self.so3.matrix());
        m.fixed_view_mut::<3, 1>(0, 3).copy_from(&self.t);
        m
    }
    /// Sophus `SE3::Adj()`: `[R, hat(t) R; 0, R]`.
    pub fn adj(&self) -> Mat6 {
        let r = self.so3.matrix();
        let mut a = Mat6::zeros();
        a.fixed_view_mut::<3, 3>(0, 0).copy_from(&r);
        a.fixed_view_mut::<3, 3>(3, 3).copy_from(&r);
        a.fixed_view_mut::<3, 3>(0, 3)
            .copy_from(&(hat(&self.t) * r));
        a
    }
}

impl std::ops::Mul for SE3 {
    type Output = SE3;
    fn mul(self, rhs: SE3) -> SE3 {
        SE3::new(self.so3 * rhs.so3, self.so3.rotate(&rhs.t) + self.t)
    }
}

/// Basalt `rightJacobianSO3`.
pub fn right_jacobian(phi: &Vec3) -> Mat3 {
    let n2 = phi.norm_squared();
    let ph = hat(phi);
    let ph2 = ph * ph;
    let mut j = Mat3::identity();
    if n2 > EPS {
        let n = n2.sqrt();
        j -= ph * ((1.0 - n.cos()) / n2);
        j += ph2 * ((n - n.sin()) / (n2 * n));
    } else {
        j -= ph / 2.0;
        j += ph2 / 6.0;
    }
    j
}

/// Basalt `rightJacobianInvSO3`.
pub fn right_jacobian_inv(phi: &Vec3) -> Mat3 {
    jacobian_inv(phi, 1.0)
}

/// Basalt `leftJacobianInvSO3` (`J_l^-1(phi) = J_r^-1(-phi)`).
pub fn left_jacobian_inv(phi: &Vec3) -> Mat3 {
    jacobian_inv(phi, -1.0)
}

fn jacobian_inv(phi: &Vec3, sign: f64) -> Mat3 {
    let n2 = phi.norm_squared();
    let ph = hat(phi);
    let ph2 = ph * ph;
    let mut j = Mat3::identity() + ph * (sign / 2.0);
    if n2 > EPS {
        let n = n2.sqrt();
        if n < std::f64::consts::PI - EPS.sqrt() {
            j += ph2 * (1.0 / n2 - (1.0 + n.cos()) / (2.0 * n * n.sin()));
        } else {
            j += ph2 / (std::f64::consts::PI * std::f64::consts::PI);
        }
    } else {
        j += ph2 / 12.0;
    }
    j
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_log_roundtrip() {
        let w = Vec3::new(0.3, -0.2, 0.9);
        assert!((SO3::exp(&w).log() - w).norm() < 1e-12);
    }

    #[test]
    fn right_jacobian_inverse() {
        let w = Vec3::new(0.4, 0.1, -0.7);
        let p = right_jacobian(&w) * right_jacobian_inv(&w);
        assert!((p - Mat3::identity()).norm() < 1e-10);
    }

    #[test]
    fn adjoint_matches_conjugation() {
        let t = SE3::new(
            SO3::exp(&Vec3::new(0.1, 0.2, 0.3)),
            Vec3::new(1.0, -2.0, 0.5),
        );
        let xi = Vec6::new(0.3, 0.2, -0.5, 0.2, -0.1, 0.4);
        // T hat(xi) T^-1 == hat(Adj xi), xi = [v, w].
        let hat6 = |x: &Vec6| {
            let mut m = Mat4::zeros();
            m.fixed_view_mut::<3, 3>(0, 0)
                .copy_from(&hat(&x.fixed_rows::<3>(3).into()));
            m.fixed_view_mut::<3, 1>(0, 3)
                .copy_from(&x.fixed_rows::<3>(0));
            m
        };
        let lhs = t.matrix() * hat6(&xi) * t.inverse().matrix();
        let rhs = hat6(&(t.adj() * xi));
        assert!((lhs - rhs).norm() < 1e-12);
    }
}
