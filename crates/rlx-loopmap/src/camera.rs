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

//! The camera head's pose encoding → cameras and points
//! (`loopmap.utils.camera`, `decode_cameras_and_points`).
//!
//! The encoding is translation (3), quaternion (4, x y z w, not necessarily
//! unit) and vertical / horizontal field of view (2, radians) of the
//! camera-from-world transform, OpenCV axes. Intrinsics are zero-skew
//! pinholes with the principal point at `(W/2, H/2)` and integer pixel
//! centers.

use anyhow::{Result, ensure};

use crate::config::POSE_DIM;

/// 3×3 row-major.
pub type Mat3 = [[f32; 3]; 3];

/// Decoded cameras of `frames` views.
#[derive(Debug, Clone)]
pub struct Cameras {
    /// Camera-to-world `[F][3][4]` (rotation | translation).
    pub camera_to_world: Vec<[[f32; 4]; 3]>,
    /// Intrinsics `[F]`.
    pub intrinsics: Vec<Mat3>,
    /// World points `[F, H, W, 3]`.
    pub points: Vec<f32>,
}

/// Rotation of the quaternion `(x, y, z, w)` (`quat_to_mat`, scaled by
/// `2 / |q|²` so a non-unit quaternion still yields a rotation).
pub fn quat_to_mat(q: [f32; 4]) -> Mat3 {
    let [i, j, k, r] = q;
    let two_s = 2.0 / (q.iter().map(|v| v * v).sum::<f32>());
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

/// `encoding_to_camera`: camera-from-world `[R | t]` and intrinsics.
pub fn encoding_to_camera(
    enc: &[f32],
    height: usize,
    width: usize,
) -> Result<([[f32; 4]; 3], Mat3)> {
    ensure!(
        enc.len() == POSE_DIM,
        "pose encoding has {} values",
        enc.len()
    );
    ensure!(
        enc.iter().all(|v| v.is_finite()),
        "non-finite pose encoding"
    );
    let q = [enc[3], enc[4], enc[5], enc[6]];
    ensure!(q.iter().any(|&v| v != 0.0), "zero quaternion");
    let (fov_h, fov_w) = (enc[7], enc[8]);
    let pi = std::f32::consts::PI;
    ensure!(
        fov_h > 0.0 && fov_h < pi && fov_w > 0.0 && fov_w < pi,
        "field of view outside (0, π)"
    );
    let r = quat_to_mat(q);
    let mut e = [[0f32; 4]; 3];
    for i in 0..3 {
        e[i][..3].copy_from_slice(&r[i]);
        e[i][3] = enc[i];
    }
    let fy = (height as f32 / 2.0) / (fov_h / 2.0).tan();
    let fx = (width as f32 / 2.0) / (fov_w / 2.0).tan();
    let k = [
        [fx, 0.0, width as f32 / 2.0],
        [0.0, fy, height as f32 / 2.0],
        [0.0, 0.0, 1.0],
    ];
    Ok((e, k))
}

/// Inverse of a rigid `[R | t]`.
pub fn invert_rigid(m: &[[f32; 4]; 3]) -> [[f32; 4]; 3] {
    let mut out = [[0f32; 4]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = m[j][i];
        }
        out[i][3] = -(0..3).map(|j| m[j][i] * m[j][3]).sum::<f32>();
    }
    out
}

/// `a ∘ b` of rigid transforms.
pub fn compose(a: &[[f32; 4]; 3], b: &[[f32; 4]; 3]) -> [[f32; 4]; 3] {
    let mut out = [[0f32; 4]; 3];
    for i in 0..3 {
        for j in 0..4 {
            let mut s: f32 = (0..3).map(|k| a[i][k] * b[k][j]).sum();
            if j == 3 {
                s += a[i][3];
            }
            out[i][j] = s;
        }
    }
    out
}

/// `decode_cameras_and_points`: `[F, 9]` encodings and `[F, H, W]` depth →
/// camera-to-world poses, intrinsics and world points; with
/// `relative_to_first_view` the first camera is the identity.
pub fn decode_cameras_and_points(
    pose_enc: &[f32],
    depth: &[f32],
    frames: usize,
    height: usize,
    width: usize,
    relative_to_first_view: bool,
) -> Result<Cameras> {
    ensure!(
        pose_enc.len() == frames * POSE_DIM,
        "pose encodings are not [{frames}, 9]"
    );
    let hw = height * width;
    ensure!(
        depth.len() == frames * hw,
        "depth is not [{frames}, {height}, {width}]"
    );
    ensure!(
        depth.iter().all(|d| d.is_finite() && *d > 0.0),
        "predicted depth has non-finite or non-positive values"
    );
    let mut c2w = Vec::with_capacity(frames);
    let mut ks = Vec::with_capacity(frames);
    for f in 0..frames {
        let (e, k) =
            encoding_to_camera(&pose_enc[f * POSE_DIM..(f + 1) * POSE_DIM], height, width)?;
        c2w.push(invert_rigid(&e));
        ks.push(k);
    }
    if relative_to_first_view {
        let first_inv = invert_rigid(&c2w[0]);
        for m in &mut c2w {
            *m = compose(&first_inv, m);
        }
    }
    let mut points = vec![0f32; frames * hw * 3];
    for f in 0..frames {
        let k = &ks[f];
        let m = &c2w[f];
        for v in 0..height {
            for u in 0..width {
                let d = depth[f * hw + v * width + u];
                let y = (v as f32 - k[1][2]) / k[1][1];
                let x = (u as f32 - k[0][2] - k[0][1] * y) / k[0][0];
                let cam = [x * d, y * d, d];
                let o = (f * hw + v * width + u) * 3;
                for i in 0..3 {
                    points[o + i] =
                        m[i][0] * cam[0] + m[i][1] * cam[1] + m[i][2] * cam[2] + m[i][3];
                }
            }
        }
    }
    Ok(Cameras {
        camera_to_world: c2w,
        intrinsics: ks,
        points,
    })
}
