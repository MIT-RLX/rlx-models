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

//! Monocular-inertial ORB-SLAM3 (`baselines/orbslam3/`): the calibrated
//! stream piped to the C++ runner (`scripts/baselines/orbslam3/`), the
//! camera prior propagated to the first metric pose with preintegrated IMU,
//! and that pose placed on the orthophoto by a robust 5-DoF map pose.

use std::io::Write as _;
use std::path::Path;
use std::process::{Command, Stdio};

use anyhow::{Context, Result, anyhow, bail, ensure};
use nalgebra::{DMatrix, DVector, SMatrix, SVector};
use serde_json::{Value, json};

use super::rng::NpRng;
use super::{Matcher, SceneData};
use crate::evaluation::Trajectory;
use crate::lie::{Mat3, SO3, Vec2, Vec3, hat};
use crate::lsq::{Loss, LsqOptions, least_squares};
use crate::scene::{Orthophoto, estimate_crop};

pub const CAMERA_OFFSETS: &str = include_str!("../../configs/orbslam3_camera_offsets.json");
pub const MAP_PRIORS: &str = include_str!("../../configs/orbslam3_map_priors.json");

// ------------------------------------------------------------------ stream

/// The ORB-SLAM3 settings file (`config_text`).
pub fn config_text(
    scene: &SceneData,
    k: &Mat3,
    wh: (usize, usize),
    fps: i64,
    features: usize,
) -> String {
    let s = &scene.stream;
    // the stream holds IMU -> camera; ORB-SLAM3 expects camera -> IMU
    let r = s.q.transpose();
    let p = -r * scene.lever();
    let mut t = [0f64; 16];
    for i in 0..3 {
        for j in 0..3 {
            t[4 * i + j] = r[(i, j)];
        }
        t[4 * i + 3] = p[i];
    }
    t[15] = 1.0;
    let mat: Vec<String> = t.iter().map(|v| sci9(*v as f32 as f64)).collect();
    let [ng, na, gw, aw] = s.noise;
    let mut dt: Vec<f64> = s.imu_times.windows(2).map(|w| w[1] - w[0]).collect();
    dt.sort_by(f64::total_cmp);
    let freq = 1.0 / super::dop::median(&dt);
    let e = sci9;
    format!(
        "%YAML:1.0\nFile.version: \"1.0\"\nCamera.type: \"PinHole\"\nCamera1.fx: {}\nCamera1.fy: {}\nCamera1.cx: {}\nCamera1.cy: {}\n\
Camera1.k1: 0.0\nCamera1.k2: 0.0\nCamera1.p1: 0.0\nCamera1.p2: 0.0\nCamera.width: {w}\nCamera.height: {h}\nCamera.newWidth: {w}\n\
Camera.newHeight: {h}\nCamera.fps: {fps}\nCamera.RGB: 1\nIMU.T_b_c1: !!opencv-matrix\n   rows: 4\n   cols: 4\n   dt: f\n   data: [{}]\n\
IMU.NoiseGyro: {}\nIMU.NoiseAcc: {}\nIMU.GyroWalk: {}\nIMU.AccWalk: {}\nIMU.Frequency: {}\nORBextractor.nFeatures: {features}\n\
ORBextractor.scaleFactor: 1.2\nORBextractor.nLevels: 8\nORBextractor.iniThFAST: 20\nORBextractor.minThFAST: 7\nViewer.KeyFrameSize: 0.05\n\
Viewer.KeyFrameLineWidth: 1.0\nViewer.GraphLineWidth: 0.9\nViewer.PointSize: 2.0\nViewer.CameraSize: 0.08\nViewer.CameraLineWidth: 3.0\n\
Viewer.ViewpointX: 0.0\nViewer.ViewpointY: -0.7\nViewer.ViewpointZ: -3.5\nViewer.ViewpointF: 500.0\n",
        e(k[(0, 0)]),
        e(k[(1, 1)]),
        e(k[(0, 2)]),
        e(k[(1, 2)]),
        mat.join(", "),
        e(ng),
        e(na),
        e(gw),
        e(aw),
        e(freq),
        w = wh.0,
        h = wh.1,
    )
}

/// Streams frames and IMU readings to the runner and reads its per-frame
/// poses into `local.npz` (`run`).
#[allow(clippy::too_many_arguments)]
pub fn run_stream(
    scene: &SceneData,
    frames: &[i64],
    binary: &Path,
    vocabulary: &Path,
    output: &Path,
    scale: f64,
    frame_rate: i64,
    features: usize,
) -> Result<Trajectory> {
    let s = &scene.stream;
    let (k, (w, h)) = scene.scaled_camera(scale);
    std::fs::create_dir_all(output)?;
    let (config, csv, log) = (
        output.join("camera.yaml"),
        output.join("poses.csv"),
        output.join("orbslam3.log"),
    );
    std::fs::write(
        &config,
        config_text(scene, &k, (w, h), frame_rate, features),
    )?;
    let logf = std::fs::File::create(&log)?;
    let mut child = Command::new(
        std::fs::canonicalize(binary)
            .with_context(|| format!("ORB-SLAM3 runner {}", binary.display()))?,
    )
    .arg(vocabulary)
    .arg(&config)
    .arg(&csv)
    .stdin(Stdio::piped())
    .stdout(logf.try_clone()?)
    .stderr(logf)
    .spawn()
    .context("starting the ORB-SLAM3 runner")?;
    let result = (|| -> Result<()> {
        let mut stdin = std::io::BufWriter::new(child.stdin.take().context("runner stdin")?);
        let t0 = s.time(frames[0])?;
        let mut k_imu = s.imu_times.partition_point(|t| *t <= t0).saturating_sub(1);
        for &f in frames {
            let t = s.time(f)?;
            let stop = s.imu_times.partition_point(|x| *x <= t);
            let img = scene.frames.frame(f)?;
            let gray: Vec<u8> = if scale != 1.0 {
                super::vins::gray_area(&img, w, h)
            } else {
                super::gray(&img).data
            };
            ensure!(
                gray.len() == w * h,
                "frame {f} dimensions differ from the tracker camera"
            );
            writeln!(stdin, "FRAME {f} {t:.12} {w} {h} {}", stop - k_imu)?;
            for i in k_imu..stop {
                let [gx, gy, gz, ax, ay, az] = s.imu[i];
                writeln!(
                    stdin,
                    "{:.12} {} {} {} {} {} {}",
                    s.imu_times[i],
                    g9(ax),
                    g9(ay),
                    g9(az),
                    g9(gx),
                    g9(gy),
                    g9(gz)
                )?;
            }
            stdin.write_all(&gray)?;
            k_imu = stop;
        }
        stdin.flush()?;
        Ok(())
    })();
    if let Err(e) = result {
        let _ = child.kill();
        let _ = child.wait();
        bail!(
            "ORB-SLAM3 stopped while reading inputs ({e}); see {}",
            log.display()
        );
    }
    let status = child.wait()?;
    ensure!(status.success(), "ORB-SLAM3 failed; see {}", log.display());
    let text = std::fs::read_to_string(&csv)?;
    let mut lines = text.lines();
    let header: Vec<&str> = lines
        .next()
        .context("empty ORB-SLAM3 output")?
        .split(',')
        .collect();
    let col = |n: &str| {
        header
            .iter()
            .position(|h| *h == n)
            .ok_or_else(|| anyhow!("ORB-SLAM3 output without {n}"))
    };
    let (cf, cg) = (col("frame")?, col("gauge_valid")?);
    let cc = [col("cx")?, col("cy")?, col("cz")?];
    let cr: Vec<usize> = (0..9)
        .map(|i| col(&format!("r{}{}", i / 3, i % 3)))
        .collect::<Result<_>>()?;
    let mut out = Trajectory::default();
    let mut seen = Vec::new();
    for l in lines.filter(|l| !l.trim().is_empty()) {
        let v: Vec<f64> = l
            .split(',')
            .map(|x| x.trim().parse::<f64>().unwrap_or(f64::NAN))
            .collect();
        let frame = v[cf] as i64;
        seen.push(frame);
        if v[cc[0]].is_finite() && v[cg] != 0.0 {
            out.frames.push(frame);
            out.c.push(Vec3::new(v[cc[0]], v[cc[1]], v[cc[2]]));
            out.r
                .push(Mat3::from_iterator(cr.iter().map(|i| v[*i])).transpose());
        }
    }
    ensure!(
        seen == frames,
        "ORB-SLAM3 output frame IDs differ from the requested frames"
    );
    super::save_trajectory(&output.join("local.npz"), &out)?;
    Ok(out)
}

/// Python's `{:.9e}` formatting (signed two-digit exponent).
fn sci9(v: f64) -> String {
    let s = format!("{v:.9e}");
    let (m, e) = s.split_once('e').unwrap();
    let e: i32 = e.parse().unwrap();
    format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
}

/// numpy's `{:.9g}` formatting.
fn g9(v: f64) -> String {
    if v == 0.0 {
        return "0".into();
    }
    let exp = v.abs().log10().floor() as i32;
    if !(-5..9).contains(&exp) {
        let s = format!("{v:.8e}");
        let (m, e) = s.split_once('e').unwrap();
        let m = m.trim_end_matches('0').trim_end_matches('.');
        let e: i32 = e.parse().unwrap();
        return format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs());
    }
    let decimals = (8 - exp).max(0) as usize;
    let s = format!("{v:.decimals$}");
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

// ------------------------------------------------------------------- prior

/// A propagated camera prior (`CropPrior`).
#[derive(Debug, Clone)]
pub struct CropPrior {
    pub r: Mat3,
    pub xy: Vec2,
    pub dz: f64,
    pub radius: f64,
    pub tilt_sigma: f64,
    pub heading_sigma: f64,
}

type Mat15 = SMatrix<f64, 15, 15>;

/// Zero-bias IMU increments over `(t0, t1)` with covariance and bias
/// sensitivity (`preintegrate`).
pub fn preintegrate(
    s: &crate::scene::SensorStream,
    t0: f64,
    t1: f64,
) -> Result<(Mat3, Vec3, Vec3, Mat15, SMatrix<f64, 9, 6>)> {
    let mut times = vec![t0];
    times.extend(s.imu_times.iter().copied().filter(|t| *t > t0 && *t < t1));
    times.push(t1);
    let idx: Vec<isize> = times[..times.len() - 1]
        .iter()
        .map(|t| s.imu_times.partition_point(|x| *x <= *t) as isize - 1)
        .collect();
    let steps: Vec<f64> = times.windows(2).map(|w| w[1] - w[0]).collect();
    ensure!(
        idx[0] >= 0 && t1 <= s.imu_times[s.imu_times.len() - 1] && steps.iter().all(|d| *d <= 0.05),
        "IMU data do not cover the prior propagation interval"
    );
    let (mut rot, mut pos, mut vel) = (Mat3::identity(), Vec3::zeros(), Vec3::zeros());
    let mut cov = Mat15::zeros();
    let mut jac = SMatrix::<f64, 15, 6>::zeros();
    jac.fixed_view_mut::<6, 6>(9, 0).fill_with_identity();
    let [gyro, accel, gyro_walk, accel_walk] = s.noise;
    let i3 = Mat3::identity();
    for (&dt, i) in steps.iter().zip(&idx) {
        let [wx, wy, wz, ax, ay, az] = s.imu[*i as usize];
        let ang = Vec3::new(wx, wy, wz) * dt;
        let acc = Vec3::new(ax, ay, az);
        let dr = SO3::exp(&ang).matrix();
        let th = ang.norm();
        let w = hat(&ang);
        let b = if th < 1e-5 {
            0.5 - th * th / 24.0
        } else {
            (1.0 - th.cos()) / (th * th)
        };
        let c = if th < 1e-5 {
            1.0 / 6.0 - th * th / 120.0
        } else {
            (th - th.sin()) / th.powi(3)
        };
        let rj = i3 - b * w + c * w * w;
        let mut f = Mat15::identity();
        f.fixed_view_mut::<3, 3>(0, 0).copy_from(&dr.transpose());
        f.fixed_view_mut::<3, 3>(0, 9).copy_from(&(-rj * dt));
        f.fixed_view_mut::<3, 3>(3, 0)
            .copy_from(&(-0.5 * rot * hat(&acc) * dt * dt));
        f.fixed_view_mut::<3, 3>(3, 6).copy_from(&(i3 * dt));
        f.fixed_view_mut::<3, 3>(3, 12)
            .copy_from(&(-0.5 * rot * dt * dt));
        f.fixed_view_mut::<3, 3>(6, 0)
            .copy_from(&(-rot * hat(&acc) * dt));
        f.fixed_view_mut::<3, 3>(6, 12).copy_from(&(-rot * dt));
        let mut g = SMatrix::<f64, 15, 12>::zeros();
        g.fixed_view_mut::<3, 3>(0, 0)
            .copy_from(&(-rj * dt.sqrt() * gyro));
        g.fixed_view_mut::<3, 3>(3, 3)
            .copy_from(&(-0.5 * rot * dt.powf(1.5) * accel));
        g.fixed_view_mut::<3, 3>(6, 3)
            .copy_from(&(-rot * dt.sqrt() * accel));
        g.fixed_view_mut::<3, 3>(9, 6)
            .copy_from(&(i3 * dt.sqrt() * gyro_walk));
        g.fixed_view_mut::<3, 3>(12, 9)
            .copy_from(&(i3 * dt.sqrt() * accel_walk));
        cov = f * cov * f.transpose() + g * g.transpose();
        jac = f * jac;
        pos += vel * dt + 0.5 * (rot * acc) * dt * dt;
        vel += rot * acc * dt;
        rot *= dr;
    }
    let cov = (cov + cov.transpose()) * 0.5;
    Ok((
        rot,
        pos,
        vel,
        cov,
        jac.fixed_view::<9, 6>(0, 0).into_owned(),
    ))
}

/// End velocity over the contiguous half second after the first pose
/// (`native_velocity`).
pub fn native_velocity(t: &Trajectory, scene: &SceneData) -> Result<(Vec3, f64)> {
    let times: Vec<f64> = t
        .frames
        .iter()
        .map(|f| scene.stream.time(*f))
        .collect::<Result<_>>()?;
    let length = (0..t.frames.len())
        .find(|i| t.frames[*i] != t.frames[0] + *i as i64 || times[*i] - times[0] > 0.5)
        .unwrap_or(t.frames.len());
    if length < 2 {
        return Ok((Vec3::zeros(), 20.0));
    }
    let lever = scene.lever();
    let ts: Vec<f64> = times[..length].iter().map(|x| x - times[0]).collect();
    let centers: Vec<Vec3> = (0..length).map(|i| t.c[i] + t.r[i] * lever).collect();
    let cols = if length >= 3 { 3 } else { 2 };
    let design = DMatrix::from_fn(length, cols, |i, j| ts[i].powi(j as i32));
    let rhs = DMatrix::from_fn(length, 3, |i, j| centers[i][j] - centers[0][j]);
    let coef = design
        .clone()
        .svd(true, true)
        .solve(&rhs, 1e-12)
        .map_err(|e| anyhow!(e))?;
    let resid = &rhs - &design * &coef;
    let std = Vec3::from_fn(|j, _| {
        let col: Vec<f64> = (0..length).map(|i| resid[(i, j)]).collect();
        let m = col.iter().sum::<f64>() / length as f64;
        (col.iter().map(|v| (v - m).powi(2)).sum::<f64>() / length as f64).sqrt()
    });
    let unc = std.norm() / ts[length - 1].max(1e-6);
    Ok((
        Vec3::new(coef[(1, 0)], coef[(1, 1)], coef[(1, 2)]),
        unc.max(2.0),
    ))
}

fn max_eig(m: &DMatrix<f64>) -> f64 {
    m.clone().symmetric_eigen().eigenvalues.max()
}

/// Transfers the noisy heading, position and tilt to the first metric pose
/// (`propagate`).
pub fn propagate(
    scene: &SceneData,
    t: &Trajectory,
    start: i64,
    prior_r: &Mat3,
    prior_xy: Vec2,
    tilt: &Mat3,
) -> Result<CropPrior> {
    let first = t.frames[0];
    let rel = prior_r * tilt.transpose();
    let yaw = (rel[(1, 0)] - rel[(0, 1)]).atan2(rel[(0, 0)] + rel[(1, 1)]);
    let initial = SO3::exp(&Vec3::new(0.0, 0.0, yaw)).matrix() * tilt;
    let (tilt_sigma, heading_sigma) = (0.3f64.to_radians(), 10f64.to_radians());
    if first == start {
        return Ok(CropPrior {
            r: initial,
            xy: prior_xy,
            dz: 0.0,
            radius: 30.0,
            tilt_sigma,
            heading_sigma,
        });
    }
    let s = &scene.stream;
    let (t0, t1) = (s.time(start)?, s.time(first)?);
    let delay = t1 - t0;
    let (dr, position, velocity, cov, jac) = preintegrate(&scene.stream, t0, t1)?;
    let imu_initial = initial * s.q;
    let rotation = imu_initial * dr * s.q.transpose();
    let to_map = rotation * t.r[0].transpose();
    let (native_v, v_sigma) = native_velocity(t, scene)?;
    let imu_disp = (to_map * native_v) * delay
        - imu_initial * (delay * velocity - position)
        - 0.5 * scene.gravity() * delay * delay;
    let lever = scene.lever();
    let disp = imu_disp - rotation * lever + initial * lever;
    let mut a = SMatrix::<f64, 3, 9>::zeros();
    a.fixed_view_mut::<3, 3>(0, 3).fill_with_identity();
    a.fixed_view_mut::<3, 3>(0, 6)
        .copy_from(&(-delay * Mat3::identity()));
    let c9 = cov.fixed_view::<9, 9>(0, 0).into_owned();
    let mut pcov = a * c9 * a.transpose();
    let bias = crate::experiments::floats(&s.metadata["initial_bias_sigma"]);
    ensure!(
        bias.len() == 2,
        "metadata.initial_bias_sigma needs two values"
    );
    let mut j = a * jac;
    for col in 0..6 {
        let sc = bias[col / 3];
        for row in 0..3 {
            j[(row, col)] *= sc;
        }
    }
    pcov += j * j.transpose();
    let pose_sigma = disp.norm() * heading_sigma + 0.5 * 9.81 * tilt_sigma * delay * delay;
    let pd = DMatrix::from_fn(3, 3, |r, c| pcov[(r, c)]);
    let unc = max_eig(&pd).max(0.0).sqrt() + v_sigma * delay + pose_sigma;
    let gd = DMatrix::from_fn(3, 3, |r, c| cov[(r, c)]);
    let gyro_sigma = max_eig(&gd).max(0.0).sqrt() + bias[0] * delay;
    Ok(CropPrior {
        r: rotation,
        xy: prior_xy + disp.xy(),
        dz: disp.z,
        radius: 30.0 + 3.0 * unc,
        tilt_sigma: tilt_sigma.hypot(gyro_sigma),
        heading_sigma: heading_sigma.hypot(gyro_sigma),
    })
}

// ---------------------------------------------------------------- map pose

const PIXEL_THRESHOLD: f64 = 4.0;
const PIXEL_SIGMA: f64 = 1.0;
const MIN_INLIERS: usize = 30;
const MIN_FRACTION: f64 = 0.1;
const MAX_TRIALS: usize = 1024;
const MIN_TRIALS: usize = 64;
const CONFIDENCE: f64 = 0.999;
const REFINE_STEPS: usize = 3;

/// A 5-DoF map pose; altitude stays a separate datum (`MapPose`).
#[derive(Debug, Clone)]
pub struct MapPose {
    pub r: Mat3,
    pub xy: Vec2,
    pub inliers: usize,
    pub cost: f64,
}

/// Known-vertical 3-point solver, Larsson et al. ICCV 2021 supplement
/// Sec. 7 (`linear_ortho_gravity`).
pub fn linear_ortho_gravity(
    k: &Mat3,
    x: &[Vec2],
    xy: &[Vec2],
    r_tilt: &Mat3,
) -> Option<(Mat3, Vec2)> {
    if x.len() < 3 {
        return None;
    }
    let center = xy.iter().sum::<Vec2>() / xy.len() as f64;
    let scale =
        (xy.iter().map(|p| (p - center).norm_squared()).sum::<f64>() / xy.len() as f64).sqrt();
    if !scale.is_finite() || scale < 1e-9 {
        return None;
    }
    let kinv = k.try_inverse()?;
    let mut rows = Vec::new();
    let mut bearings = Vec::new();
    for (p, q) in x.iter().zip(xy) {
        let b = r_tilt * (kinv * Vec3::new(p.x, p.y, 1.0));
        let n = b.xy().norm();
        if n < 1e-10 {
            return None;
        }
        let (a, bb) = (b.x / n, b.y / n);
        let qn = (q - center) / scale;
        rows.push([a * qn.y - bb * qn.x, -a * qn.x - bb * qn.y, bb, -a]);
        bearings.push(b);
    }
    let m = DMatrix::from_fn(rows.len().max(4), 4, |i, j| {
        if i < rows.len() { rows[i][j] } else { 0.0 }
    });
    let (s, vt) = sorted_svd(&m);
    if s[2] < 1e-10 * s[0] {
        return None;
    }
    let v = vt.row(3).transpose();
    let norm = v.rows(0, 2).norm();
    if norm < 1e-10 {
        return None;
    }
    let v = v / norm;
    let mut best: Option<(f64, Mat3, Vec2)> = None;
    for sign in [1.0, -1.0] {
        let (c, sn, tx, ty) = (sign * v[0], sign * v[1], sign * v[2], sign * v[3]);
        let rz = Mat3::new(c, -sn, 0.0, sn, c, 0.0, 0.0, 0.0, 1.0);
        let cxy = center + scale * Vec2::new(c * tx - sn * ty, sn * tx + c * ty);
        let front = bearings
            .iter()
            .zip(xy)
            .filter(|(b, q)| {
                let dh = rz.fixed_view::<2, 2>(0, 0) * b.xy();
                dh.dot(&(*q - cxy)) > 0.0
            })
            .count() as f64
            / xy.len() as f64;
        if best.as_ref().is_none_or(|b| front > b.0) {
            best = Some((front, rz * r_tilt, cxy));
        }
    }
    let (front, r, c) = best?;
    (front >= 0.9).then_some((r, c))
}

/// Singular values (descending) and right singular vectors (rows).
fn sorted_svd(m: &DMatrix<f64>) -> (Vec<f64>, DMatrix<f64>) {
    let svd = m.clone().svd(false, true);
    let vt = svd.v_t.unwrap();
    let mut order: Vec<usize> = (0..svd.singular_values.len()).collect();
    order.sort_by(|a, b| svd.singular_values[*b].total_cmp(&svd.singular_values[*a]));
    (
        order.iter().map(|i| svd.singular_values[*i]).collect(),
        DMatrix::from_fn(order.len(), m.ncols(), |i, j| vt[(order[i], j)]),
    )
}

/// Pixel distance to the epipolar line of each map point and horizontal
/// cheirality (`residuals`).
fn residuals(
    kinv: &Mat3,
    pixels: &[Vec3],
    map_xy: &[Vec2],
    r: &Mat3,
    xy: &Vec2,
) -> (Vec<f64>, Vec<bool>) {
    let mut res = Vec::with_capacity(pixels.len());
    let mut front = Vec::with_capacity(pixels.len());
    for (p, m) in pixels.iter().zip(map_xy) {
        let d = m - xy;
        let normal = Vec3::new(-d.y, d.x, 0.0);
        let line = (normal.transpose() * r * kinv).transpose();
        let n = line.xy().norm();
        res.push(p.dot(&line) / n.max(1e-12));
        let dir = r * (kinv * p);
        front.push(dir.xy().dot(&d) > 0.0 && n > 1e-12);
    }
    (res, front)
}

/// Normalized DLT of the ortho-perspective matrix (`linear_pose`).
pub fn linear_pose(k: &Mat3, uv: &[Vec2], xy: &[Vec2]) -> Option<(Mat3, Vec2)> {
    let kinv = k.try_inverse()?;
    let bearings: Vec<Vec3> = uv.iter().map(|p| kinv * Vec3::new(p.x, p.y, 1.0)).collect();
    let center = xy.iter().sum::<Vec2>() / xy.len() as f64;
    let spread = xy.iter().map(|p| (p - center).norm()).sum::<f64>() / xy.len() as f64;
    if spread < 1e-9 {
        return None;
    }
    let scale = 2f64.sqrt() / spread;
    let design = DMatrix::from_fn(uv.len().max(9), 9, |i, j| {
        if i >= uv.len() {
            return 0.0;
        }
        let q = (xy[i] - center) * scale;
        let n = [q.x, q.y, 1.0];
        bearings[i][j / 3] * n[j % 3]
    });
    let (_, vt) = sorted_svd(&design);
    let f = Mat3::from_iterator(vt.row(8).iter().copied()).transpose();
    let fsvd = f.svd(false, true);
    let fvt = fsvd.v_t?;
    let imin =
        (0..3).min_by(|a, b| fsvd.singular_values[*a].total_cmp(&fsvd.singular_values[*b]))?;
    let nadir = fvt.row(imin).transpose();
    if nadir.z.abs() < 1e-12 {
        return None;
    }
    let camera = center + nadir.xy() / nadir.z / scale;
    let bm = nalgebra::Matrix3x2::new(0.0, -1.0, 1.0, 0.0, 0.0, 0.0);
    let mut best: Option<(f64, Mat3)> = None;
    for sign in [1.0, -1.0] {
        let f2 = sign * f.fixed_view::<3, 2>(0, 0) * bm.transpose();
        let (u, _, vt) = super::align::svd3(&f2);
        let r = (u * Mat3::from_diagonal(&Vec3::new(1.0, 1.0, (u * vt).determinant())) * vt)
            .transpose();
        let front = bearings
            .iter()
            .zip(xy)
            .filter(|(b, q)| (r * *b).xy().dot(&(*q - camera)) > 0.0)
            .count() as f64
            / xy.len() as f64;
        if best.as_ref().is_none_or(|b| front > b.0) {
            best = Some((front, r));
        }
    }
    Some((best?.1, camera))
}

/// Robust 5-DoF map pose with a soft attitude prior (`first_pose`).
pub fn first_pose(
    k: &Mat3,
    uv: &[Vec2],
    map_xy: &[Vec2],
    prior_r: &Mat3,
    tilt_sigma: f64,
    heading_sigma: f64,
    seed: u64,
) -> Result<Option<MapPose>> {
    let n = uv.len();
    let required = MIN_INLIERS.max((MIN_FRACTION * n as f64).ceil() as usize);
    if n < required {
        return Ok(None);
    }
    ensure!(
        uv.iter()
            .chain(map_xy)
            .all(|p| p.iter().all(|v| v.is_finite()))
            && tilt_sigma > 0.0
            && heading_sigma > 0.0,
        "invalid matches or attitude uncertainty"
    );
    let kinv = k
        .try_inverse()
        .ok_or_else(|| anyhow!("singular intrinsics"))?;
    let pixels: Vec<Vec3> = uv.iter().map(|p| Vec3::new(p.x, p.y, 1.0)).collect();
    let origin = map_xy.iter().sum::<Vec2>() / n as f64;
    let local: Vec<Vec2> = map_xy.iter().map(|p| p - origin).collect();
    let sigmas = Vec3::new(tilt_sigma, tilt_sigma, heading_sigma);
    type Key = (usize, f64);
    let score = |r: &Mat3, xy: &Vec2| -> (Key, Vec<bool>) {
        let (res, front) = residuals(&kinv, &pixels, &local, r, xy);
        let mask: Vec<bool> = res
            .iter()
            .zip(&front)
            .map(|(e, f)| e.abs() < PIXEL_THRESHOLD && *f)
            .collect();
        let cost: f64 = res
            .iter()
            .zip(&front)
            .map(|(e, f)| {
                if *f {
                    e.abs().min(PIXEL_THRESHOLD)
                } else {
                    PIXEL_THRESHOLD
                }
            })
            .sum();
        ((mask.iter().filter(|m| **m).count(), -cost), mask)
    };
    let gt = |a: &Key, b: &Key| a.0 > b.0 || (a.0 == b.0 && a.1 > b.1);
    let refine = |r0: &Mat3, xy0: &Vec2, mask: &[bool]| -> (Mat3, Vec2) {
        let px: Vec<Vec3> = pixels
            .iter()
            .zip(mask)
            .filter(|(_, m)| **m)
            .map(|(p, _)| *p)
            .collect();
        let lc: Vec<Vec2> = local
            .iter()
            .zip(mask)
            .filter(|(_, m)| **m)
            .map(|(p, _)| *p)
            .collect();
        let unpack = |p: &SVector<f64, 5>| {
            (
                SO3::exp(&Vec3::new(p[0], p[1], p[2])).matrix() * r0,
                xy0 + Vec2::new(p[3], p[4]),
            )
        };
        let x = least_squares(
            |p| {
                let (r, xy) = unpack(p);
                let data = residuals(&kinv, &px, &lc, &r, &xy).0;
                let delta = SO3::from_matrix(&(r * prior_r.transpose()))
                    .log()
                    .component_div(&sigmas);
                DVector::from_iterator(
                    data.len() + 3,
                    data.iter()
                        .map(|d| d / PIXEL_SIGMA)
                        .chain(delta.iter().copied()),
                )
            },
            SVector::zeros(),
            &LsqOptions {
                loss: Loss::Huber,
                f_scale: 2.0,
                max_iterations: 100,
                ..Default::default()
            },
        );
        unpack(&x)
    };
    type Best = Option<(Key, Mat3, Vec2, Vec<bool>)>;
    let mut best: Best = None;
    let consider = |best: &mut Best, r: Mat3, xy: Vec2| {
        if !r.iter().chain(xy.iter()).all(|v| v.is_finite()) {
            return;
        }
        let (key, mask) = score(&r, &xy);
        if best.as_ref().is_some_and(|b| !gt(&key, &b.0)) {
            return;
        }
        let mut cand = (key, r, xy, mask.clone());
        if key.0 >= required {
            let (mut r, mut xy, mut mask) = (r, xy, mask);
            for _ in 0..REFINE_STEPS {
                let (r1, xy1) = refine(&r, &xy, &mask);
                let (k1, m1) = score(&r1, &xy1);
                if gt(&k1, &cand.0) {
                    cand = (k1, r1, xy1, m1.clone());
                }
                if m1 == mask {
                    break;
                }
                (r, xy, mask) = (r1, xy1, m1);
                if mask.iter().filter(|m| **m).count() < required {
                    break;
                }
            }
        }
        if best.as_ref().is_none_or(|b| gt(&cand.0, &b.0)) {
            *best = Some(cand);
        }
    };
    if let Some((r, c)) = linear_pose(k, uv, &local) {
        consider(&mut best, r, c);
    }
    if let Some((r, c)) = linear_ortho_gravity(k, uv, &local, prior_r) {
        consider(&mut best, r, c);
    }
    let mut rng = NpRng::new(seed);
    let mut budget = MAX_TRIALS;
    let mut trial = 0;
    while trial < budget {
        let ids = rng.choice(n, 8);
        let u: Vec<Vec2> = ids.iter().map(|i| uv[*i]).collect();
        let l: Vec<Vec2> = ids.iter().map(|i| local[*i]).collect();
        if let Some((r, c)) = linear_pose(k, &u, &l) {
            consider(&mut best, r, c);
        }
        if let Some((r, c)) = linear_ortho_gravity(k, &u[..3], &l[..3], prior_r) {
            consider(&mut best, r, c);
        }
        trial += 1;
        if let Some(b) = &best
            && b.0.0 >= required
        {
            let p = (b.0.0 as f64 / n as f64).powi(8).clamp(1e-15, 1.0 - 1e-15);
            let needed = ((-CONFIDENCE).ln_1p() / (-p).ln_1p()).ceil() as usize;
            budget = budget.min(MIN_TRIALS.max(needed));
        }
    }
    let Some((key, r, xy, mask)) = best.filter(|b| b.0.0 >= required) else {
        return Ok(None);
    };
    let _ = key;
    // refit the consensus once with the declared prior
    let (r, xy) = refine(&r, &xy, &mask);
    let (key, mask) = score(&r, &xy);
    if key.0 < required {
        return Ok(None);
    }
    // observability of the image residuals with the finite attitude prior
    let px: Vec<Vec3> = pixels
        .iter()
        .zip(&mask)
        .filter(|(_, m)| **m)
        .map(|(p, _)| *p)
        .collect();
    let lc: Vec<Vec2> = local
        .iter()
        .zip(&mask)
        .filter(|(_, m)| **m)
        .map(|(p, _)| *p)
        .collect();
    let mut data_cols = DMatrix::zeros(px.len() + 3, 5);
    for (j, eps) in [1e-5, 1e-5, 1e-5, 1e-3, 1e-3].iter().enumerate() {
        let mut step = SVector::<f64, 5>::zeros();
        step[j] = *eps;
        let at = |s: f64| {
            let rr = SO3::exp(&(s * Vec3::new(step[0], step[1], step[2]))).matrix() * r;
            let xx = xy + s * Vec2::new(step[3], step[4]);
            let d = residuals(&kinv, &px, &lc, &rr, &xx).0;
            let pr = SO3::from_matrix(&(rr * prior_r.transpose()))
                .log()
                .component_div(&sigmas);
            (d, pr)
        };
        let ((dp, pp), (dm, pm)) = (at(1.0), at(-1.0));
        for i in 0..px.len() {
            data_cols[(i, j)] = (dp[i] - dm[i]) / (2.0 * eps) / PIXEL_SIGMA;
        }
        for i in 0..3 {
            data_cols[(px.len() + i, j)] = (pp[i] - pm[i]) / (2.0 * eps);
        }
    }
    let sv = data_cols.singular_values();
    if sv.min() <= sv.max() * 1e-8 {
        return Ok(None);
    }
    Ok(Some(MapPose {
        r,
        xy: xy + origin,
        inliers: key.0,
        cost: -key.1,
    }))
}

// ------------------------------------------------------------ registration

/// Overlapping fixed-size crops covering the prior's search region, nearest
/// first (`crop_centers`).
pub fn crop_centers(
    prior: &CropPrior,
    bounds: [f64; 4],
    footprint: (Vec2, f64, f64, f64),
) -> Vec<Vec2> {
    let (center, yaw, hw, hh) = footprint;
    let (c, s) = (yaw.cos().abs(), yaw.sin().abs());
    let extent = Vec2::new(c * hw + s * hh, s * hw + c * hh);
    let off = center - prior.xy;
    let support_lo = Vec2::new(bounds[0], bounds[1]) - off - extent;
    let support_hi = Vec2::new(bounds[2], bounds[3]) - off + extent;
    let lo = support_lo.sup(&prior.xy.add_scalar(-prior.radius));
    let hi = support_hi.inf(&prior.xy.add_scalar(prior.radius));
    if lo.x > hi.x || lo.y > hi.y {
        return Vec::new();
    }
    let spacing = 40f64.min(1f64.max(hw.min(hh)));
    let axis = |a: f64, b: f64| -> Vec<f64> {
        let m = 1usize.max(((b - a) / spacing).ceil() as usize + 1);
        if m == 1 {
            vec![a]
        } else {
            (0..m)
                .map(|i| a + (b - a) * i as f64 / (m - 1) as f64)
                .collect()
        }
    };
    let mut centers: Vec<Vec2> = axis(lo.x, hi.x)
        .iter()
        .flat_map(|x| axis(lo.y, hi.y).into_iter().map(move |y| Vec2::new(*x, y)))
        .collect();
    let nominal = prior.xy.sup(&lo).inf(&hi);
    if !centers.iter().any(|p| (p - nominal).abs().max() <= 1e-6) {
        centers.push(nominal);
    }
    centers.sort_by(|a, b| (a - prior.xy).norm().total_cmp(&(b - prior.xy).norm()));
    centers
}

fn match_crop(
    matcher: &mut dyn Matcher,
    image: &crate::flexglue::Rgb,
    crop: &crate::flexglue::Rgb,
    affine: &[[f64; 3]; 2],
    seed: u64,
) -> Result<(Vec<Vec2>, Vec<Vec2>)> {
    matcher.seed(seed);
    let m = matcher.pair(image, crop, 5000)?;
    let mut uv = Vec::new();
    let mut xy = Vec::new();
    for ((a, b), c) in m.a.iter().zip(&m.b).zip(&m.confidence) {
        if c.is_finite() && *c > 0.5 {
            uv.push(*a);
            xy.push(Vec2::new(
                affine[0][0] * b.x + affine[0][1] * b.y + affine[0][2],
                affine[1][0] * b.x + affine[1][1] * b.y + affine[1][2],
            ));
        }
    }
    if uv.len() > 4096 {
        let n = uv.len();
        let idx: Vec<usize> = (0..4096)
            .map(|i| (i as f64 * (n - 1) as f64 / 4095.0) as usize)
            .collect();
        uv = idx.iter().map(|i| uv[*i]).collect();
        xy = idx.iter().map(|i| xy[*i]).collect();
    }
    Ok((uv, xy))
}

/// Places metric ORB-SLAM3 poses with one unit-scale transform from the
/// first available image matched around the propagated prior (`register`).
pub fn register(
    scene: &SceneData,
    dataset: &str,
    start: i64,
    trajectory: &Trajectory,
    matcher: &mut dyn Matcher,
) -> Result<(Trajectory, Value)> {
    let priors: Value = serde_json::from_str(MAP_PRIORS)?;
    let spec = priors
        .get(dataset)
        .and_then(|d| d.get(scene.name()))
        .cloned();
    let multifly = dataset == "MultiFly" && spec.is_some();
    let prior_frame = if multifly {
        50
    } else if matches!(dataset, "MovingDrone" | "UAVScenes") {
        scene.stream.frames[0]
    } else {
        start
    };
    let mut placed = Trajectory::default();
    for i in 0..trajectory.frames.len() {
        let finite = trajectory.c[i]
            .iter()
            .chain(trajectory.r[i].iter())
            .all(|v| v.is_finite());
        if finite && trajectory.frames[i] >= start.max(prior_frame) {
            placed.frames.push(trajectory.frames[i]);
            placed.c.push(trajectory.c[i]);
            placed.r.push(trajectory.r[i]);
        }
    }
    if placed.frames.is_empty() {
        return Ok((placed, json!({"status": "no_metric_poses"})));
    }
    let root = &scene.scene.root;
    let benchmark = crate::experiments::read_json(&root.join("benchmark.json"))?;
    let mut xy_offset = Vec2::zeros();
    let (prior_r, prior_xy, agl, tilt, dop) = if multifly {
        let spec = spec.as_ref().unwrap();
        let r = crate::experiments::mat3(&spec["R"])?;
        let xy = crate::experiments::floats(&spec["xy"]);
        let alt = crate::experiments::read_json(&root.join("startup.json"))?;
        let origin = crate::experiments::floats(&spec["tile_origin_xy"]);
        let off = crate::experiments::floats(&alt["reference_xy_offset"]);
        xy_offset = Vec2::new(off[0] - origin[0], off[1] - origin[1]);
        let b = crate::experiments::floats(&alt["bounds"]);
        let path = root.join(alt["map"].as_str().context("startup.json without map")?);
        if let Some(digest) = alt["map_sha256"].as_str() {
            ensure!(
                crate::datasets::sha256_file(&path)? == digest,
                "orthophoto does not match the prepared map: {}",
                path.display()
            );
        }
        let bounds = [
            b[0] + origin[0],
            b[1] + origin[1],
            b[2] + origin[0],
            b[3] + origin[1],
        ];
        let dop = Orthophoto::from_image(
            &path,
            bounds,
            alt["gsd"].as_f64().context("startup.json without gsd")?,
        )?;
        (
            r,
            Vec2::new(xy[0], xy[1]),
            spec["agl"].as_f64().context("prior without agl")?,
            crate::experiments::mat3(&spec["tilt"])?,
            dop,
        )
    } else {
        let (r, xy, agl) = crate::experiments::load_prior(&root.join("prior.json"))?;
        let tilt = match spec
            .as_ref()
            .map(|s| &s["tilt"])
            .or(benchmark.get("initial_tilt"))
        {
            Some(t) if !t.is_null() => crate::experiments::mat3(t)?,
            _ => scene.stream.gravity_attitude(prior_frame)?,
        };
        let year = (dataset == "MovingDrone").then_some(2025);
        (r, xy, agl, tilt, scene.scene.orthophoto_kind("any", year)?)
    };
    let first = placed.frames[0];
    let prior = propagate(scene, &placed, prior_frame, &prior_r, prior_xy, &tilt)?;
    let agl = (agl + prior.dz).clamp(0.5 * agl, 3.0 * agl);
    let (k, size) = (scene.scene.k, scene.scene.size);
    let footprint = estimate_crop(&k, &prior.r, prior.xy, agl, size, 1.4, 20.0);
    let bounds = [
        dop.left,
        dop.top - dop.rgb.h as f64 * dop.gsd,
        dop.left + dop.rgb.w as f64 * dop.gsd,
        dop.top,
    ];
    let centers = crop_centers(&prior, bounds, footprint);
    let mut best: Option<((usize, f64, i64), usize, MapPose)> = None;
    if !centers.is_empty() {
        let image = scene.frames.frame(first)?;
        for (index, center) in centers.iter().enumerate() {
            let (ctr, yaw, hw, hh) = estimate_crop(&k, &prior.r, *center, agl, size, 1.4, 20.0);
            let (crop, affine) = dop.crop(ctr, yaw, hw, hh, 640);
            let seed = 160 + index as u64;
            let (uv, xy) = match_crop(matcher, &image, &crop, &affine, seed)?;
            if let Some(c) = first_pose(
                &k,
                &uv,
                &xy,
                &prior.r,
                prior.tilt_sigma,
                prior.heading_sigma,
                seed,
            )? {
                let rank = (c.inliers, -c.cost, -(index as i64));
                let better = best.as_ref().is_none_or(|(b, _, _)| {
                    rank.0 > b.0
                        || (rank.0 == b.0 && (rank.1 > b.1 || (rank.1 == b.1 && rank.2 > b.2)))
                });
                if better {
                    best = Some((rank, index, c));
                }
            }
        }
    }
    let mut receipt = json!({"status": "no_map_pose", "first_metric_frame": first, "candidate_crops": centers.len()});
    let Some((_, index, pose)) = best else {
        return Ok((Trajectory::default(), receipt));
    };
    let (mut c, r) = super::align::align_first(
        &placed.c,
        &placed.r,
        Vec3::new(pose.xy.x, pose.xy.y, prior.dz),
        pose.r,
    );
    let dz = crate::experiments::floats(&benchmark["offset"])
        .get(2)
        .copied()
        .unwrap_or(0.0);
    for ci in c.iter_mut() {
        ci.x += xy_offset.x;
        ci.y += xy_offset.y;
        ci.z += dz;
    }
    receipt["status"] = json!("finished");
    receipt["selected_crop"] = json!(index);
    receipt["inliers"] = json!(pose.inliers);
    Ok((
        Trajectory {
            frames: placed.frames,
            c,
            r,
            timestamps: Vec::new(),
        },
        receipt,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `preintegrate` of the original on the same synthetic readings.
    #[test]
    fn preintegration_matches_the_original() {
        let t: Vec<f64> = (0..600).map(|i| i as f64 * 0.005).collect();
        let imu: Vec<[f64; 6]> = t
            .iter()
            .map(|t| {
                [
                    0.1 * t.sin(),
                    0.05 * (2.0 * t).cos(),
                    0.2 * (0.5 * t).sin(),
                    0.3 * t.cos(),
                    0.1 * (3.0 * t).sin(),
                    9.81 + 0.2 * t.sin(),
                ]
            })
            .collect();
        let meta = json!({
            "schema": "orthostereo_sensors_v1",
            "admitted_to_estimator": true,
            "R_imu_to_camera": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "imu_noise": [1.7e-3, 2e-2, 1.9e-5, 3e-3],
        });
        let s = crate::scene::SensorStream::from_parts(
            vec![0, 1],
            vec![0.5, 1.0],
            t,
            imu,
            vec![0.0, 0.0],
            meta,
        )
        .unwrap();
        let (r, p, v, c, j) = preintegrate(&s, 0.4021, 1.7133).unwrap();
        let er = [
            0.9914145993290309,
            -0.12946803597221898,
            -0.01830628030900918,
            0.12676538924009664,
            0.9860156020267522,
            -0.1081839574550237,
            0.0320566424951622,
            0.10493455208519124,
            0.9939623289896937,
        ];
        assert!((r - Mat3::from_row_slice(&er)).abs().max() < 1e-13);
        assert!(
            (p - Vec3::new(0.19399671120149103, -0.20046362669137616, 8.547326066860716)).norm()
                < 1e-12
        );
        assert!(
            (v - Vec3::new(0.17952718886347355, -0.6057178906642182, 13.04986405934337)).norm()
                < 1e-12
        );
        for (got, want) in [
            (c[(3, 3)], 0.0003573813307874918),
            (c[(0, 0)], 3.7896373231324434e-06),
            (c[(6, 4)], 4.206604696024038e-08),
            (c[(12, 12)], 1.1800799999999963e-05),
            (j[(3, 3)], -0.858884062359289),
            (j[(6, 5)], 0.0004269618506870858),
            (j[(0, 0)], -1.3059878854195501),
        ] {
            assert!(
                (got - want).abs() <= 1e-12 * want.abs().max(1e-6),
                "{got} {want}"
            );
        }
    }

    #[test]
    fn numpy_g9_formatting() {
        assert_eq!(g9(9.80665), "9.80665");
        assert_eq!(g9(-0.0123456789123), "-0.0123456789");
        assert_eq!(g9(1.5e-7), "1.5e-07");
        assert_eq!(g9(0.0), "0");
        assert_eq!(g9(123456789012.0), "1.23456789e+11");
        assert_eq!(sci9(200.0), "2.000000000e+02");
        assert_eq!(sci9(-0.0017), "-1.700000000e-03");
    }

    #[test]
    fn first_pose_recovers_a_synthetic_view() {
        let k = Mat3::new(500.0, 0.0, 320.0, 0.0, 500.0, 240.0, 0.0, 0.0, 1.0);
        // camera 80 m above flat ground, slightly tilted
        let r = SO3::exp(&Vec3::new(0.0, 0.0, 0.7)).matrix()
            * SO3::exp(&Vec3::new(std::f64::consts::PI + 0.05, 0.02, 0.0)).matrix();
        let c = Vec3::new(1000.0, 2000.0, 80.0);
        let mut uv = Vec::new();
        let mut xy = Vec::new();
        for i in 0..200 {
            let p = Vec2::new(
                40.0 + 560.0 * ((i * 37) % 97) as f64 / 97.0,
                30.0 + 420.0 * ((i * 53) % 89) as f64 / 89.0,
            );
            let d = r * (k.try_inverse().unwrap() * Vec3::new(p.x, p.y, 1.0));
            let t = -c.z / d.z;
            let mut g = c.xy() + t * d.xy();
            if i % 10 == 0 {
                g += Vec2::new(30.0, -20.0);
            }
            uv.push(p);
            xy.push(g);
        }
        let prior = SO3::exp(&Vec3::new(0.0, 0.0, 0.05)).matrix() * r;
        let pose = first_pose(
            &k,
            &uv,
            &xy,
            &prior,
            0.3f64.to_radians(),
            10f64.to_radians(),
            160,
        )
        .unwrap()
        .unwrap();
        // `first_pose` of the original on the same matches: the soft heading
        // prior (0.05 rad away) moves the pose by 7 cm
        assert_eq!(pose.inliers, 181);
        assert!(
            (pose.xy - Vec2::new(999.9591021984043, 1999.9386810843675)).norm() < 1e-6,
            "{:?}",
            pose.xy
        );
        assert!(
            (SO3::from_matrix(&(pose.r * r.transpose())).log().norm() - 0.0009216762336527543)
                .abs()
                < 1e-7
        );
        assert!(
            (pose.cost - 76.10150726815151).abs() < 1e-4,
            "{}",
            pose.cost
        );
    }

    #[test]
    fn crop_centers_cover_the_search_region() {
        let prior = CropPrior {
            r: Mat3::identity(),
            xy: Vec2::new(0.0, 0.0),
            dz: 0.0,
            radius: 60.0,
            tilt_sigma: 0.01,
            heading_sigma: 0.1,
        };
        let c = crop_centers(
            &prior,
            [-1000.0, -1000.0, 1000.0, 1000.0],
            (Vec2::new(0.0, 0.0), 0.0, 50.0, 40.0),
        );
        assert_eq!(c[0], Vec2::new(0.0, 0.0));
        assert_eq!(c.len(), 17);
        assert_eq!(c[1], Vec2::new(-20.0, -20.0));
    }
}
