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

//! Learned reconstructions run in their upstream environments: VGGT-SLAM 2.0
//! (`baselines/vggt_slam/`, through `scripts/baselines/vggt_slam/`) and
//! calibrated VidMap (`baselines/vidmap/`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, anyhow, ensure};

use super::colmap::{Model, export_images};
use super::dop::LocalModel;
use super::odometry::scripts_dir;
use super::{Cloud, SceneData, resize_lanczos, save_rgb};

/// VGGT-SLAM on the requested views at half size: local cameras and the
/// map points (`align_vggt` up to the map alignment).
pub fn vggt(
    scene: &SceneData,
    frames: &[i64],
    checkout: &Path,
    checkpoint: &Path,
    python: &str,
    output: &Path,
) -> Result<(LocalModel, Cloud)> {
    let inputs = output.join("images");
    export_images(scene, frames, &inputs, 0.5)?;
    let working = output.join("vggt");
    let status = Command::new(python)
        .arg(scripts_dir().join("baselines/vggt_slam/native_run.py"))
        .arg(&inputs)
        .arg("--checkout")
        .arg(checkout)
        .arg("--checkpoint")
        .arg(checkpoint)
        .arg("--output")
        .arg(&working)
        .env("PYTHONPATH", scripts_dir())
        .status()
        .with_context(|| format!("running VGGT-SLAM with {python}"))?;
    ensure!(status.success(), "VGGT-SLAM failed with {status}");
    Ok((
        super::colmap::load_local(&working.join("local.npz"))?,
        Cloud::load(&working.join("cloud.npz"))?,
    ))
}

/// Python's `repr` of a float list joined like `json.dumps`.
fn json_floats(v: &[f64]) -> String {
    let s: Vec<String> = v.iter().map(|x| format!("{x:?}")).collect();
    format!("[{}]", s.join(", "))
}

/// Calibrated VidMap on 10 Hz half-size frames (`reconstruct_video`): the
/// COLMAP model directory, the image directory and image name -> frame.
pub fn vidmap(
    scene: &SceneData,
    frames: &[i64],
    checkout: &Path,
    python: &str,
    output: &Path,
) -> Result<(PathBuf, PathBuf, BTreeMap<String, i64>)> {
    let image_dir = output.join("images");
    let camera_dir = image_dir.join("cam0");
    std::fs::create_dir_all(&camera_dir)?;
    let first_time = scene.stream.time(frames[0])?;
    let (w, h) = scene.scene.size;
    let size = (
        (w as f64 / 2.0).round() as usize,
        (h as f64 / 2.0).round() as usize,
    );
    let mut names = BTreeMap::new();
    let mut next_time = first_time;
    for &f in frames {
        let t = scene.stream.time(f)?;
        if t + 0.005 < next_time {
            continue;
        }
        let name = format!("{:010.3}.jpg", t - first_time);
        save_rgb(
            &resize_lanczos(&scene.frames.frame(f)?, size.0, size.1),
            &camera_dir.join(&name),
        )?;
        names.insert(name, f);
        next_time += 0.1;
        if next_time < t {
            next_time = t + 0.1;
        }
    }
    ensure!(names.len() >= 2, "VidMap needs at least two camera images");
    let k = scene.scene.k;
    let params = [
        k[(0, 0)] / 2.0,
        k[(1, 1)] / 2.0,
        (k[(0, 2)] - 0.5) / 2.0,
        (k[(1, 2)] - 0.5) / 2.0,
    ];
    let calibration = format!(
        "frontend.rig.cameras=[{{camera_model_name:PINHOLE,camera_params:{}}}]",
        json_floats(&params)
    );
    std::fs::write(
        output.join("frame_ids.json"),
        serde_json::to_string_pretty(&names)? + "\n",
    )?;
    let pipeline = output.join("vidmap");
    let status = Command::new(python)
        .args(["-m", "vidmap.run", "--input_data"])
        .arg(&image_dir)
        .arg("--output")
        .arg(&pipeline)
        .args([
            "--frontend-conf",
            "calib/base",
            "--mapping-conf",
            "calib/base",
            &calibration,
        ])
        .current_dir(checkout)
        .status()
        .with_context(|| format!("running VidMap with {python}"))?;
    ensure!(status.success(), "VidMap failed with {status}");
    Ok((pipeline.join("rec"), image_dir, names))
}

/// The frame of a VidMap image name.
pub fn vidmap_frame(names: &BTreeMap<String, i64>, name: &str) -> Result<i64> {
    let base = Path::new(name)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(name);
    names
        .get(base)
        .copied()
        .ok_or_else(|| anyhow!("VidMap image {name} has no frame"))
}

/// Reads VidMap's model.
pub fn vidmap_model(dir: &Path) -> Result<Model> {
    Model::read(dir)
}

#[cfg(test)]
mod tests {
    #[test]
    fn floats_like_python_json() {
        assert_eq!(
            super::json_floats(&[500.0, 512.25, 319.75, 0.1]),
            "[500.0, 512.25, 319.75, 0.1]"
        );
        let mut m = std::collections::BTreeMap::new();
        m.insert("0000000.100.jpg".to_string(), 7);
        assert_eq!(super::vidmap_frame(&m, "cam0/0000000.100.jpg").unwrap(), 7);
        assert_eq!(format!("{:010.3}", 1.25f64), "000001.250");
    }
}
