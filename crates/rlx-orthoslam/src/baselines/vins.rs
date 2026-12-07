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

//! Calibrated frames, inertial readings and the configuration of the
//! unchanged author VINS-Mono executables (`baselines/mao/vins_mono/prepare.py`).
//! The ROS replay (`scripts/baselines/vins_mono/`) stays a ROS program.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use anyhow::{Result, ensure};
use serde_json::json;

use super::SceneData;
use crate::datasets::sha256_file;
use crate::flexglue::Rgb;
use crate::lie::{Mat3, Vec3};
use crate::npz::{self, Array};

/// An OpenCV `FileStorage` YAML document.
#[derive(Default)]
struct FileStorage(String);

impl FileStorage {
    fn new() -> Self {
        Self("%YAML:1.0\n---\n".into())
    }
    fn str(&mut self, k: &str, v: &str) {
        let _ = writeln!(self.0, "{k}: \"{v}\"");
    }
    fn int(&mut self, k: &str, v: i64) {
        let _ = writeln!(self.0, "{k}: {v}");
    }
    fn real(&mut self, k: &str, v: f64) {
        let _ = writeln!(self.0, "{k}: {}", real(v));
    }
    fn map(&mut self, k: &str, entries: &[(&str, f64)]) {
        let _ = writeln!(self.0, "{k}:");
        for (n, v) in entries {
            let _ = writeln!(self.0, "   {n}: {}", real(*v));
        }
    }
    fn matrix(&mut self, k: &str, rows: usize, cols: usize, data: &[f64]) {
        let v: Vec<String> = data.iter().map(|x| real(*x)).collect();
        let _ = writeln!(
            self.0,
            "{k}: !!opencv-matrix\n   rows: {rows}\n   cols: {cols}\n   dt: d\n   data: [ {} ]",
            v.join(", ")
        );
    }
}

/// OpenCV's real formatting (`%.17g` with a decimal point).
fn real(v: f64) -> String {
    let s = format!("{v:?}");
    if s.contains('.') || s.contains('e') || s.contains("inf") || s.contains("NaN") {
        s
    } else {
        format!("{s}.")
    }
}

pub(crate) fn gray_area(img: &Rgb, w: usize, h: usize) -> Vec<u8> {
    let g = super::gray(img);
    let rgb = Rgb {
        w: g.w,
        h: g.h,
        data: g.data.iter().flat_map(|v| [*v, *v, *v]).collect(),
    };
    crate::imgproc::resize_area(&rgb, w, h)
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| p[0])
        .collect()
}

/// Writes `images/`, `inputs.npz`, `config.yaml` and `manifest.json` for
/// VINS-Mono (`prepare`): half-size frames except on MovingDrone, the IMU in
/// the dataset's VINS axes, times shifted to start at 10 s.
pub fn prepare(scene: &SceneData, dataset: &str, frames: &[i64], output: &Path) -> Result<()> {
    std::fs::create_dir_all(output)?;
    let output = std::fs::canonicalize(output)?;
    let image_dir = output.join("images");
    std::fs::create_dir_all(&image_dir)?;
    let estimates = output.join("output");
    std::fs::create_dir_all(&estimates)?;
    let scale = if dataset == "MovingDrone" { 1.0 } else { 0.5 };
    let (k, (w, h)) = scene.scaled_camera(scale);
    let mut paths = Vec::new();
    for &f in frames {
        let img = scene.frames.frame(f)?;
        let path = image_dir.join(format!("{f:06}.png"));
        image::GrayImage::from_raw(w as u32, h as u32, gray_area(&img, w, h))
            .ok_or_else(|| anyhow::anyhow!("image buffer"))?
            .save(&path)?;
        paths.push(path.to_string_lossy().into_owned());
    }
    let basis = match dataset {
        "MovingDrone" => Mat3::new(1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0),
        "UAVScenes" => Mat3::new(0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0),
        _ => Mat3::identity(),
    };
    let s = &scene.stream;
    let q = basis * s.q.transpose();
    let lever = -q * scene.lever();
    let times: Vec<f64> = frames.iter().map(|f| s.time(*f)).collect::<Result<_>>()?;
    let lo = s.imu_times.partition_point(|t| *t < times[0] - 1.0);
    let hi = s
        .imu_times
        .partition_point(|t| *t < times[times.len() - 1] + 0.1);
    ensure!(
        hi >= lo + 2
            && s.imu_times[lo] <= times[0]
            && s.imu_times[hi - 1] >= times[times.len() - 1],
        "IMU readings must span the selected camera frames"
    );
    let shift = 10.0 - times[0];
    let mut imu = Vec::with_capacity((hi - lo) * 7);
    for i in lo..hi {
        let v = s.imu[i];
        let g = basis * Vec3::new(v[0], v[1], v[2]);
        let a = basis * Vec3::new(v[3], v[4], v[5]);
        imu.extend([s.imu_times[i] + shift, g.x, g.y, g.z, a.x, a.y, a.z]);
    }
    let mut arrays = BTreeMap::new();
    arrays.insert(
        "image_times".into(),
        Array::f64(&[times.len()], times.iter().map(|t| t + shift).collect()),
    );
    arrays.insert("imu".into(), Array::f64(&[hi - lo, 7], imu));
    npz::write_npz(&output.join("inputs.npz"), &arrays)?;
    let [gyro, accel, gyro_walk, accel_walk] = s.noise;
    let mut dt: Vec<f64> = s.imu_times[lo..hi]
        .windows(2)
        .map(|w| w[1] - w[0])
        .collect();
    dt.sort_by(f64::total_cmp);
    let noise_scale = super::dop::median(&dt).sqrt();
    let mut fs = FileStorage::new();
    fs.str("imu_topic", "/imu0");
    fs.str("image_topic", "/cam0/image_raw");
    fs.str("output_path", &estimates.to_string_lossy());
    fs.str("model_type", "PINHOLE");
    fs.str("camera_name", "calibrated");
    fs.int("image_width", w as i64);
    fs.int("image_height", h as i64);
    for (key, v) in [
        ("estimate_extrinsic", 0),
        ("max_cnt", 150),
        ("min_dist", 30),
        ("freq", 0),
    ] {
        fs.int(key, v);
    }
    fs.real("F_threshold", 1.0);
    fs.int("show_track", 0);
    fs.int("equalize", 1);
    fs.int("fisheye", 0);
    fs.real("max_solver_time", 0.04);
    fs.int("max_num_iterations", 8);
    fs.real("keyframe_parallax", 10.0);
    fs.real("g_norm", scene.gravity().norm());
    for key in [
        "loop_closure",
        "load_previous_pose_graph",
        "fast_relocalization",
    ] {
        fs.int(key, 0);
    }
    fs.str("pose_graph_save_path", &estimates.to_string_lossy());
    fs.int("estimate_td", 0);
    fs.real("td", 0.0);
    fs.int("rolling_shutter", 0);
    fs.real("rolling_shutter_tr", 0.0);
    fs.int("save_image", 0);
    fs.int("visualize_imu_forward", 0);
    fs.real("visualize_camera_size", 0.4);
    fs.real("gyr_n", gyro / noise_scale);
    fs.real("acc_n", accel / noise_scale);
    fs.real("gyr_w", gyro_walk);
    fs.real("acc_w", accel_walk);
    fs.map(
        "distortion_parameters",
        &[("k1", 0.0), ("k2", 0.0), ("p1", 0.0), ("p2", 0.0)],
    );
    fs.map(
        "projection_parameters",
        &[
            ("fx", k[(0, 0)]),
            ("fy", k[(1, 1)]),
            ("cx", k[(0, 2)]),
            ("cy", k[(1, 2)]),
        ],
    );
    fs.matrix(
        "extrinsicRotation",
        3,
        3,
        &(0..9).map(|i| q[(i / 3, i % 3)]).collect::<Vec<_>>(),
    );
    fs.matrix("extrinsicTranslation", 3, 1, &[lever.x, lever.y, lever.z]);
    std::fs::write(output.join("config.yaml"), fs.0)?;
    let rows = |m: &Mat3| {
        (0..3)
            .map(|i| vec![m[(i, 0)], m[(i, 1)], m[(i, 2)]])
            .collect::<Vec<_>>()
    };
    let mut manifest = json!({
        "frames": frames.len(),
        "first_frame": frames[0],
        "image_width": w,
        "image_height": h,
        "images": paths,
        "K": rows(&k),
        "R_camera_to_imu": rows(&q),
        "p_camera_in_imu": [lever.x, lever.y, lever.z],
    });
    for (kind, name) in [("input", "inputs.npz"), ("config", "config.yaml")] {
        manifest[format!("{kind}_file")] = json!(name);
        manifest[format!("{kind}_sha256")] = json!(sha256_file(&output.join(name))?);
    }
    std::fs::write(
        output.join("manifest.json"),
        serde_json::to_string_pretty(&manifest)? + "\n",
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_storage_matches_opencv_layout() {
        let mut fs = FileStorage::new();
        fs.int("max_cnt", 150);
        fs.real("td", 0.0);
        fs.matrix("extrinsicTranslation", 3, 1, &[0.5, -1.0, 2.0]);
        assert_eq!(
            fs.0,
            "%YAML:1.0\n---\nmax_cnt: 150\ntd: 0.0\nextrinsicTranslation: !!opencv-matrix\n   rows: 3\n   cols: 1\n   dt: d\n   data: [ 0.5, -1.0, 2.0 ]\n"
        );
    }
}
