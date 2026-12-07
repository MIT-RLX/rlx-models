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

//! Baseline adapters on a small prepared scene: VINS-Mono inputs, the
//! OrthoTrack map inputs, and the ORB-SLAM3 stream protocol against a
//! stand-in runner (a Python script reading the same stdin format and
//! answering with one pose per frame).

use std::collections::BTreeMap;
use std::path::Path;

use rlx_orthoslam::baselines::SceneData;
use rlx_orthoslam::npz::{self, Array, Data};
use serde_json::json;

const W: usize = 64;
const H: usize = 48;

fn scene(dir: &Path) {
    std::fs::create_dir_all(dir.join("images")).unwrap();
    std::fs::create_dir_all(dir.join("dop")).unwrap();
    std::fs::write(
        dir.join("meta.json"),
        json!({
            "width": W, "height": H, "frame_rate": 10,
            "dops": {"map": {"file": "dop/map.png", "year": 2024, "gsd": 0.5, "bounds": [0.0, 0.0, 40.0, 30.0], "is_truedop": true}}
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(
        dir.join("intrinsics.json"),
        json!({"fx": 50.0, "fy": 50.0, "cx": 31.5, "cy": 23.5, "width": W, "height": H})
            .to_string(),
    )
    .unwrap();
    image::RgbImage::from_fn(80, 60, |x, y| {
        image::Rgb([(x * 3) as u8, (y * 4) as u8, 90])
    })
    .save(dir.join("dop/map.png"))
    .unwrap();
    for f in 0..6 {
        image::RgbImage::from_fn(W as u32, H as u32, |x, y| {
            image::Rgb([(x * 4 + f) as u8, (y * 5) as u8, ((x + y) * 2) as u8])
        })
        .save(dir.join(format!("images/{f:06}.png")))
        .unwrap();
    }
    let imu_t: Vec<f64> = (0..140).map(|i| i as f64 * 0.005).collect();
    let imu: Vec<f64> = imu_t
        .iter()
        .flat_map(|t| [0.01 * t, 0.0, -0.02, 0.1, 0.0, 9.81])
        .collect();
    let meta = json!({
        "schema": "orthostereo_sensors_v1",
        "admitted_to_estimator": true,
        "R_imu_to_camera": [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
        "p_imu_in_camera": [0.01, -0.02, 0.03],
        "gravity_world": [0.0, 0.0, -9.81],
        "imu_noise": [1.7e-3, 2e-2, 1.9e-5, 3e-3],
        "initial_bias_sigma": [0.01, 0.1],
    });
    let mut a = BTreeMap::new();
    a.insert("frames".into(), Array::i64((0..6).collect()));
    a.insert(
        "camera_times".into(),
        Array::f64(&[6], (0..6).map(|i| 0.02 + 0.1 * i as f64).collect()),
    );
    a.insert(
        "imu_times".into(),
        Array::f64(&[imu_t.len()], imu_t.clone()),
    );
    a.insert("imu".into(), Array::f64(&[imu_t.len(), 6], imu));
    a.insert("altitude".into(), Array::f64(&[6], vec![50.0; 6]));
    a.insert(
        "metadata".into(),
        Array {
            shape: vec![],
            data: Data::Str(meta.to_string()),
        },
    );
    npz::write_npz(&dir.join("sensors.npz"), &a).unwrap();
    let mut d = BTreeMap::new();
    d.insert(
        "height".into(),
        Array::f64(
            &[3, 4],
            vec![
                1.0,
                2.0,
                f64::NAN,
                4.0,
                5.0,
                6.0,
                7.0,
                8.0,
                9.0,
                10.0,
                11.0,
                12.0,
            ],
        ),
    );
    d.insert("bounds".into(), Array::f64(&[4], vec![0.0, 0.0, 8.0, 6.0]));
    d.insert("gsd".into(), Array::f64(&[], vec![2.0]));
    npz::write_npz(&dir.join("dsm.npz"), &d).unwrap();
}

fn args(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

#[test]
fn prepares_vins_mono_inputs() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("scene");
    scene(&root);
    let out = dir.path().join("vins");
    rlx_orthoslam::baselines::cli::run(&args(&[
        "mao",
        "--scene",
        root.to_str().unwrap(),
        "--prepare-vins",
        "--dataset",
        "UAVScenes",
        "--start",
        "1",
        "--end",
        "5",
        "--output",
        out.to_str().unwrap(),
    ]))
    .unwrap();
    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest["frames"], 4);
    assert_eq!(
        (
            manifest["image_width"].as_u64(),
            manifest["image_height"].as_u64()
        ),
        (Some(32), Some(24))
    );
    // UAVScenes axes: basis [[0,0,1],[0,1,0],[-1,0,0]] after camera -> IMU
    assert_eq!(
        manifest["R_camera_to_imu"],
        json!([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    );
    let img = image::open(out.join("images/000001.png")).unwrap();
    assert_eq!((img.width(), img.height()), (32, 24));
    let inputs = npz::read_npz(&out.join("inputs.npz")).unwrap();
    let times = inputs["image_times"].as_f64().unwrap();
    assert!((times[0] - 10.0).abs() < 1e-12 && (times[3] - 10.3).abs() < 1e-9);
    assert_eq!(inputs["imu"].shape[1], 7);
    let config = std::fs::read_to_string(out.join("config.yaml")).unwrap();
    assert!(
        config.starts_with("%YAML:1.0\n")
            && config.contains("image_width: 32")
            && config.contains("   fx: 25.0")
    );
}

#[test]
fn writes_orthotrack_map_inputs() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("scene");
    scene(&root);
    let out = dir.path().join("ot");
    let a = rlx_orthoslam::baselines::orthotrack::prepared_inputs(&root, &out).unwrap();
    assert_eq!(a[a.len() - 1], "10");
    let dop = rlx_orthoslam::scene::Orthophoto::from_geotiff(&out.join("inputs/dop.tif")).unwrap();
    assert_eq!(
        (dop.rgb.w, dop.rgb.h, dop.left, dop.top, dop.gsd),
        (80, 60, 0.0, 30.0, 0.5)
    );
    let dsm = rlx_orthoslam::surface::GridSurface::load(&out.join("inputs/dsm.tif")).unwrap();
    assert_eq!((dsm.w, dsm.h, dsm.top, dsm.gsd), (4, 3, 6.0, 2.0));
    assert!(dsm.height[2].is_nan());
}

const RUNNER: &str = r#"import sys
_, vocab, settings, out = sys.argv
inp = sys.stdin.buffer
rows = ["frame,time,state,imu_ready,gauge_valid,r00,r01,r02,r10,r11,r12,r20,r21,r22,cx,cy,cz"]
while True:
    header = inp.readline()
    if not header:
        break
    marker, frame, t, w, h, n = header.split()
    assert marker == b"FRAME"
    for _ in range(int(n)):
        assert len(inp.readline().split()) == 7
    pixels = inp.read(int(w) * int(h))
    assert len(pixels) == int(w) * int(h)
    f = int(frame)
    valid = 1 if f >= 2 else 0
    rows.append(f"{f},{t.decode()},2,1,{valid},1,0,0,0,1,0,0,0,1,{f}.0,{sum(pixels) % 7}.0,0.5")
open(out, "w").write("\n".join(rows) + "\n")
"#;

#[test]
fn streams_frames_to_the_orbslam3_runner() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("scene");
    scene(&root);
    let runner = dir.path().join("runner");
    std::fs::write(&runner, format!("#!/usr/bin/env python3\n{RUNNER}")).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&runner, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    if std::process::Command::new("python3")
        .arg("--version")
        .output()
        .is_err()
    {
        eprintln!("skipped: python3 is not available");
        return;
    }
    let s = SceneData::open(&root).unwrap();
    let out = dir.path().join("orb");
    let t = rlx_orthoslam::baselines::orbslam3::run_stream(
        &s,
        &[0, 1, 2, 3, 4],
        &runner,
        Path::new("vocab.txt"),
        &out,
        0.5,
        10,
        1000,
    )
    .unwrap();
    assert_eq!(t.frames, vec![2, 3, 4]);
    assert_eq!(t.c[1].x, 3.0);
    let config = std::fs::read_to_string(out.join("camera.yaml")).unwrap();
    assert!(
        config.contains("Camera.width: 32") && config.contains("IMU.Frequency: 2.000000000e+02")
    );
    let local = rlx_orthoslam::evaluation::Trajectory::load(&out.join("local.npz"), "").unwrap();
    assert_eq!(local.frames, vec![2, 3, 4]);
}
