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

//! DROID-SLAM and DPVO with optional two-anchor segment alignment
//! (`baselines/shared/run_odometry.py`, `visual_odometry.py`). The published
//! models run through `scripts/baselines/odometry.py` in their own Python.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use nalgebra::{Quaternion, UnitQuaternion};
use serde_json::json;

use super::SceneData;
use super::align::align_segments;
use crate::evaluation::Trajectory;
use crate::lie::Vec3;

/// The crate's Python adapters (`scripts/`).
pub fn scripts_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("scripts")
}

/// Options of [`run`].
pub struct OdometryArgs {
    /// `droid` or `dpvo`.
    pub method: String,
    pub scene: PathBuf,
    pub checkout: PathBuf,
    pub checkpoint: PathBuf,
    pub python: String,
    pub anchors: Option<PathBuf>,
    /// Generate turbo map anchors with this OrthoTrack checkout.
    pub orthotrack: Option<PathBuf>,
    pub orthotrack_python: String,
    pub anchor_stride: i64,
    pub start: i64,
    pub end: i64,
    pub output: PathBuf,
    pub buffer: usize,
}

/// Calibrated frames at the model's input area, the upstream model in its
/// environment and the valid poses (`run_local`).
pub fn run_local(a: &OdometryArgs, scene: &SceneData, frames: &[i64]) -> Result<Trajectory> {
    let area = if a.method == "droid" {
        384.0 * 512.0
    } else {
        320.0 * 512.0
    };
    let (sw, sh) = scene.scene.size;
    let scale = 1f64.min((area / (sw as f64 * sh as f64)).sqrt());
    let (w, h) = (
        ((sw as f64 * scale) as usize) / 8 * 8,
        ((sh as f64 * scale) as usize) / 8 * 8,
    );
    let (sx, sy) = (w as f64 / sw as f64, h as f64 / sh as f64);
    let k = scene.scene.k;
    let work = a.output.join("odometry_inputs");
    let images = work.join("frames");
    std::fs::create_dir_all(&images)?;
    for &f in frames {
        let img = crate::imgproc::resize_area(&scene.frames.frame(f)?, w, h);
        super::save_rgb(&img, &images.join(format!("{f:06}.png")))?;
    }
    let calibration = json!([
        k[(0, 0)] * sx,
        k[(1, 1)] * sy,
        (k[(0, 2)] + 0.5) * sx - 0.5,
        (k[(1, 2)] + 0.5) * sy - 0.5
    ]);
    std::fs::write(work.join("calibration.json"), calibration.to_string())?;
    let poses_path = work.join("poses.npz");
    let status = Command::new(&a.python)
        .arg(scripts_dir().join("baselines/odometry.py"))
        .arg(&a.method)
        .arg("--images")
        .arg(&images)
        .arg("--calibration")
        .arg(work.join("calibration.json"))
        .arg("--checkout")
        .arg(&a.checkout)
        .arg("--checkpoint")
        .arg(&a.checkpoint)
        .args(["--buffer", &a.buffer.to_string()])
        .arg("--output")
        .arg(&poses_path)
        .env("PYTHONPATH", scripts_dir())
        .status()
        .with_context(|| format!("running {} with {}", a.method, a.python))?;
    ensure!(status.success(), "{} failed with {status}", a.method);
    let z = crate::npz::read_npz(&poses_path)?;
    let poses = z.get("poses").context("odometry without poses")?.as_f64()?;
    let out_frames: Vec<i64> = z
        .get("frames")
        .context("odometry without frames")?
        .as_f64()?
        .iter()
        .map(|v| *v as i64)
        .collect();
    let mut unique = out_frames.clone();
    unique.sort_unstable();
    unique.dedup();
    ensure!(
        poses.len() == 7 * out_frames.len() && unique.len() == out_frames.len(),
        "native odometry returned an invalid frame grid"
    );
    let mut t = Trajectory::default();
    for (p, f) in poses.as_chunks::<7>().0.iter().zip(out_frames) {
        let q = Vec3::new(p[3], p[4], p[5]);
        let qn = (q.norm_squared() + p[6] * p[6]).sqrt();
        if p.iter().all(|v| v.is_finite()) && qn > 0.5 {
            t.frames.push(f);
            t.c.push(Vec3::new(p[0], p[1], p[2]));
            t.r.push(
                UnitQuaternion::from_quaternion(Quaternion::new(p[6], p[3], p[4], p[5]))
                    .to_rotation_matrix()
                    .into_inner(),
            );
        }
    }
    Ok(t)
}

/// Odometry over `[start, end)`, aligned segment-wise to map anchors when
/// given or generated (`main` of `run_odometry.py`).
pub fn run(a: &OdometryArgs) -> Result<()> {
    ensure!(a.start < a.end, "the requested frame range is empty");
    let mut anchors_path = a.anchors.clone();
    let mut anchor_s = None;
    if let Some(checkout) = &a.orthotrack {
        let folder = a.output.join("map_anchors");
        let begin = Instant::now();
        super::orthotrack::run(&super::orthotrack::OrthoTrackArgs {
            scene: a.scene.clone(),
            checkout: checkout.clone(),
            output: folder.clone(),
            fine_matcher: "turbo".into(),
            coarse_matcher: None,
            stride: a.anchor_stride,
            min_agl: None,
            python: a.orthotrack_python.clone(),
            prepared: true,
            start: a.start,
            end: a.end,
        })?;
        anchor_s = Some(begin.elapsed().as_secs_f64());
        anchors_path = Some(folder.join("anchors.npz"));
    }
    let scene = SceneData::open(&a.scene)?;
    std::fs::create_dir_all(&a.output)?;
    let begin = Instant::now();
    let frames: Vec<i64> = (a.start..a.end).collect();
    let mut result = run_local(a, &scene, &frames)?;
    let elapsed = begin.elapsed().as_secs_f64();
    super::save_trajectory(&a.output.join("local.npz"), &result)?;
    let mut alignment_s = 0.0;
    if let Some(path) = &anchors_path {
        let begin = Instant::now();
        let anchors = Trajectory::load(path, "")?;
        let map: HashMap<i64, (Vec3, crate::lie::Mat3)> = anchors
            .frames
            .iter()
            .enumerate()
            .map(|(i, f)| (*f, (anchors.c[i], anchors.r[i])))
            .collect();
        let (c, r) = align_segments(&result.frames, &result.c, &result.r, &map)?;
        result.c = c;
        result.r = r;
        alignment_s = begin.elapsed().as_secs_f64();
        super::save_trajectory(&a.output.join("trajectory.npz"), &result)?;
    }
    let timing = json!({
        "odometry_s": elapsed,
        "segment_alignment_s": alignment_s,
        "precomputed_anchors": a.anchors.is_some(),
        "anchor_generation_wall_s": anchor_s,
        "frames_requested": a.end - a.start,
        "poses": result.frames.len(),
    });
    std::fs::write(
        a.output.join("timing.json"),
        serde_json::to_string_pretty(&timing)? + "\n",
    )?;
    Ok(())
}

/// The scene directory of a flight under a dataset root.
pub fn scene_path(data: &Path, dataset: &str, scene: &str) -> PathBuf {
    data.join(dataset).join("scenes").join(scene)
}
