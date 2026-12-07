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

//! The upstream OrthoTrack tracker run on a prepared scene, its successful
//! map keyframes exported as anchors (`baselines/orthotrack/run.py`).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, ensure};
use nalgebra::{Quaternion, UnitQuaternion};
use serde_json::{Value, json};
use tiff::encoder::{TiffEncoder, colortype};
use tiff::tags::Tag;

use crate::evaluation::Trajectory;
use crate::lie::Vec3;
use crate::scene::{Orthophoto, Scene};

/// GeoTIFF georeferencing of a north-up grid (`from_origin(left, top, gsd, gsd)`).
fn geo_tags<
    W: std::io::Write + std::io::Seek,
    C: colortype::ColorType,
    K: tiff::encoder::TiffKind,
>(
    image: &mut tiff::encoder::ImageEncoder<W, C, K>,
    left: f64,
    top: f64,
    gsd: f64,
) -> Result<()> {
    let enc = image.encoder();
    enc.write_tag(Tag::ModelPixelScaleTag, &[gsd, gsd, 0.0][..])?;
    enc.write_tag(Tag::ModelTiepointTag, &[0.0, 0.0, 0.0, left, top, 0.0][..])?;
    Ok(())
}

/// An RGB GeoTIFF of an orthophoto.
pub fn write_dop_tiff(path: &Path, dop: &Orthophoto) -> Result<()> {
    let mut enc = TiffEncoder::new(std::io::BufWriter::new(std::fs::File::create(path)?))?;
    let mut image = enc.new_image::<colortype::RGB8>(dop.rgb.w as u32, dop.rgb.h as u32)?;
    geo_tags(&mut image, dop.left, dop.top, dop.gsd)?;
    image.write_data(&dop.rgb.data)?;
    Ok(())
}

/// A float32 GeoTIFF of a height grid with NaN no-data.
pub fn write_height_tiff(
    path: &Path,
    height: &[f32],
    w: usize,
    h: usize,
    left: f64,
    top: f64,
    gsd: f64,
) -> Result<()> {
    let mut enc = TiffEncoder::new(std::io::BufWriter::new(std::fs::File::create(path)?))?;
    let mut image = enc.new_image::<colortype::Gray32Float>(w as u32, h as u32)?;
    geo_tags(&mut image, left, top, gsd)?;
    image.encoder().write_tag(Tag::GdalNodata, "nan")?;
    image.write_data(height)?;
    Ok(())
}

/// GeoTIFF map, surface and calibration inputs of a prepared scene
/// (`prepared_inputs`); returns the tracker arguments.
pub fn prepared_inputs(root: &Path, output: &Path) -> Result<Vec<String>> {
    let scene = Scene::open(root)?;
    let inputs = output.join("inputs");
    std::fs::create_dir_all(&inputs)?;
    write_dop_tiff(
        &inputs.join("dop.tif"),
        &scene.orthophoto_kind("any", None)?,
    )?;
    let dsm = crate::surface::GridSurface::load(&root.join("dsm.npz"))?;
    write_height_tiff(
        &inputs.join("dsm.tif"),
        &dsm.height,
        dsm.w,
        dsm.h,
        dsm.left,
        dsm.top,
        dsm.gsd,
    )?;
    let mut intrinsics = crate::experiments::read_json(&root.join("intrinsics.json"))?;
    let rect = root.join("rectification.json");
    if rect.is_file() {
        let cal = crate::experiments::read_json(&rect)?;
        let k = crate::experiments::mat3(&cal["raw_K"])?;
        intrinsics["fx"] = json!(k[(0, 0)]);
        intrinsics["fy"] = json!(k[(1, 1)]);
        intrinsics["cx"] = json!(k[(0, 2)]);
        intrinsics["cy"] = json!(k[(1, 2)]);
        intrinsics["dist_coef"] = cal["raw_distortion"].clone();
    }
    std::fs::write(
        inputs.join("intrinsics.json"),
        serde_json::to_string(&intrinsics)?,
    )?;
    let footage = if root.join("video.mp4").is_file() {
        root.join("video.mp4")
    } else {
        root.join("images")
    };
    let s = |p: PathBuf| p.to_string_lossy().into_owned();
    Ok(vec![
        "--footage".into(),
        s(footage),
        "--dop".into(),
        s(inputs.join("dop.tif")),
        "--dsm".into(),
        s(inputs.join("dsm.tif")),
        "--intrinsics".into(),
        s(inputs.join("intrinsics.json")),
        "--fps".into(),
        scene.meta["frame_rate"].to_string(),
    ])
}

fn truthy(v: &Value) -> bool {
    v == &json!(true) || v == &json!("True")
}

/// Successful tracker rows as `trajectory.npz` and keyframes as
/// `anchors.npz` (`convert`).
pub fn convert(rows: &[Value], dir: &Path) -> Result<(Trajectory, Trajectory)> {
    let mut all = Trajectory::default();
    let mut keys = Trajectory::default();
    for row in rows {
        if !truthy(&row["success"]) {
            continue;
        }
        let get = |n: &str| row.get(format!("est_{n}")).and_then(Value::as_f64);
        let (Some(x), Some(y), Some(z), Some(qx), Some(qy), Some(qz), Some(qw)) = (
            get("x"),
            get("y"),
            get("z"),
            get("qx"),
            get("qy"),
            get("qz"),
            get("qw"),
        ) else {
            continue;
        };
        let frame = row["frame_id"]
            .as_i64()
            .or_else(|| row["frame_id"].as_str().and_then(|s| s.parse().ok()))
            .ok_or_else(|| anyhow!("row without frame_id"))?;
        let r = UnitQuaternion::from_quaternion(Quaternion::new(qw, qx, qy, qz))
            .to_rotation_matrix()
            .into_inner();
        for t in std::iter::once(&mut all).chain(truthy(&row["is_keyframe"]).then_some(&mut keys)) {
            t.frames.push(frame);
            t.c.push(Vec3::new(x, y, z));
            t.r.push(r);
        }
    }
    super::save_trajectory(&dir.join("trajectory.npz"), &all)?;
    super::save_trajectory(&dir.join("anchors.npz"), &keys)?;
    Ok((all, keys))
}

/// Options of [`run`].
pub struct OrthoTrackArgs {
    pub scene: PathBuf,
    pub checkout: PathBuf,
    pub output: PathBuf,
    pub fine_matcher: String,
    pub coarse_matcher: Option<String>,
    pub stride: i64,
    pub min_agl: Option<f64>,
    pub python: String,
    pub prepared: bool,
    pub start: i64,
    pub end: i64,
}

fn find_results(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for e in std::fs::read_dir(dir)? {
        let p = e?.path();
        if p.is_dir() {
            find_results(&p, out)?;
        } else if p.file_name().is_some_and(|n| n == "results.json") {
            out.push(p);
        }
    }
    Ok(())
}

/// Runs `scripts/run_tracking.py` of the checkout and exports its poses.
pub fn run(a: &OrthoTrackArgs) -> Result<Value> {
    let root = std::fs::canonicalize(&a.checkout)?;
    std::fs::create_dir_all(&a.output)?;
    let output = std::fs::canonicalize(&a.output)?;
    let scene = std::fs::canonicalize(&a.scene)?;
    let inputs = if a.prepared {
        prepared_inputs(&scene, &output)?
    } else {
        vec![
            "--sequence_dir".into(),
            scene.to_string_lossy().into_owned(),
        ]
    };
    let coarse = a.coarse_matcher.clone().unwrap_or_else(|| {
        if a.fine_matcher == "turbo" {
            "turbo".into()
        } else {
            "base".into()
        }
    });
    let min_agl = a.min_agl.unwrap_or_else(|| {
        let multifly = scene
            .parent()
            .and_then(Path::parent)
            .and_then(Path::file_name)
            .is_some_and(|n| n == "MultiFly");
        if multifly { 0.0 } else { 50.0 }
    });
    let pythonpath = std::env::join_paths([root.clone(), root.join("thirdparty/RoMaV2/src")])?;
    let started = Instant::now();
    let status = Command::new(&a.python)
        .arg("scripts/run_tracking.py")
        .args(&inputs)
        .args([
            "--fine_matcher",
            &a.fine_matcher,
            "--coarse_matcher",
            &coarse,
        ])
        .args([
            "--skip_frames",
            &a.stride.to_string(),
            "--min_matching_agl",
            &min_agl.to_string(),
        ])
        .arg("--output")
        .arg(&output)
        .args([
            "--start_frame",
            &a.start.to_string(),
            "--end_frame",
            &a.end.to_string(),
        ])
        .current_dir(&root)
        .env("PYTHONPATH", pythonpath)
        .status()
        .with_context(|| format!("running OrthoTrack with {}", a.python))?;
    ensure!(status.success(), "OrthoTrack failed with {status}");
    let elapsed = started.elapsed().as_secs_f64();
    let mut files = Vec::new();
    find_results(&output, &mut files)?;
    ensure!(
        files.len() == 1,
        "could not identify OrthoTrack results.json"
    );
    let results = crate::experiments::read_json(&files[0])?;
    let rows: Vec<Value> = results["frames"].as_array().cloned().unwrap_or_default();
    convert(&rows, &output)?;
    let keyframe_times: Vec<f64> = rows
        .iter()
        .filter(|r| truthy(&r["is_keyframe"]) && truthy(&r["success"]))
        .filter_map(|r| r["processing_time"].as_f64())
        .collect();
    let timing = json!({
        "wall_s": elapsed,
        "frames_processed": rows.len(),
        "successful_keyframes": keyframe_times.len(),
        "keyframe_service_s": keyframe_times.iter().sum::<f64>(),
    });
    std::fs::write(
        output.join("timing.json"),
        serde_json::to_string_pretty(&timing)? + "\n",
    )?;
    Ok(timing)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_successful_keyframes() {
        let dir = tempfile::tempdir().unwrap();
        let rows = vec![
            json!({"frame_id": 3, "success": true, "is_keyframe": true, "est_x": 1.0, "est_y": 2.0, "est_z": 3.0, "est_qx": 0.0, "est_qy": 0.0, "est_qz": 0.0, "est_qw": 1.0}),
            json!({"frame_id": "4", "success": "True", "is_keyframe": false, "est_x": 1.5, "est_y": 2.0, "est_z": 3.0, "est_qx": 0.0, "est_qy": 0.0, "est_qz": 1.0, "est_qw": 0.0}),
            json!({"frame_id": 5, "success": false}),
        ];
        let (all, keys) = convert(&rows, dir.path()).unwrap();
        assert_eq!(all.frames, vec![3, 4]);
        assert_eq!(keys.frames, vec![3]);
        assert!((all.r[1][(0, 0)] + 1.0).abs() < 1e-12);
        let back = Trajectory::load(&dir.path().join("anchors.npz"), "").unwrap();
        assert_eq!(back.frames, vec![3]);
    }

    #[test]
    fn geotiffs_read_back() {
        let dir = tempfile::tempdir().unwrap();
        let dop = Orthophoto {
            rgb: crate::flexglue::Rgb {
                w: 3,
                h: 2,
                data: (0..18).collect(),
            },
            left: 100.0,
            top: 50.0,
            gsd: 0.5,
        };
        let p = dir.path().join("dop.tif");
        write_dop_tiff(&p, &dop).unwrap();
        let back = Orthophoto::from_geotiff(&p).unwrap();
        assert_eq!((back.left, back.top, back.gsd), (100.0, 50.0, 0.5));
        assert_eq!(back.rgb.data, dop.rgb.data);
        let q = dir.path().join("dsm.tif");
        write_height_tiff(&q, &[1.0, f32::NAN, 3.0, 4.0], 2, 2, 10.0, 20.0, 1.0).unwrap();
        let g = crate::surface::GridSurface::load(&q).unwrap();
        assert_eq!((g.w, g.h, g.left, g.top), (2, 2, 10.0, 20.0));
        assert!(g.height[1].is_nan() && g.height[3] == 4.0);
    }
}
