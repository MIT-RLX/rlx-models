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

//! The dataset readers against a scene with exact geometry: a ray-cast
//! synthetic scene written in every supported layout must read back with
//! its intrinsics, poses, depth and pixels; resized and cropped views must
//! stay geometrically consistent with each other; covisibility must link
//! neighboring views.

use rlx_core::colmap;
use rlx_loopmap::Geometry;
use rlx_loopmap::dataset::{Dataset, DatasetOptions, Scene, SceneSpec, write_scene_json};
use rlx_loopmap::synthetic::{Rng, scene};
use rlx_loopmap::train::Sample;
use std::path::Path;

fn rgb8(s: &Sample, f: usize) -> Vec<u8> {
    let g = s.geometry;
    let hw = g.height * g.width;
    (0..hw)
        .flat_map(|p| (0..3).map(move |c| (p, c)))
        .map(|(p, c)| (s.images[(f * 3 + c) * hw + p] * 255.0).round() as u8)
        .collect()
}

fn depth_of(s: &Sample, f: usize) -> Vec<f32> {
    let hw = s.geometry.height * s.geometry.width;
    s.depth[f * hw..(f + 1) * hw].to_vec()
}

fn save_rgb(path: &Path, rgb: Vec<u8>, w: usize, h: usize) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    image::RgbImage::from_raw(w as u32, h as u32, rgb)
        .unwrap()
        .save(path)
        .unwrap();
}

fn save_png16(path: &Path, d: &[f32], scale: f32, w: usize, h: usize) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let v: Vec<u16> = d
        .iter()
        .map(|x| (x / scale).round().min(65535.0) as u16)
        .collect();
    image::ImageBuffer::<image::Luma<u16>, _>::from_raw(w as u32, h as u32, v)
        .unwrap()
        .save(path)
        .unwrap();
}

fn save_npy(path: &Path, d: &[f32], w: usize, h: usize) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({h}, {w}), }}");
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut b = b"\x93NUMPY\x01\x00".to_vec();
    b.extend((header.len() as u16).to_le_bytes());
    b.extend(header.as_bytes());
    for v in d {
        b.extend(v.to_le_bytes());
    }
    std::fs::write(path, b).unwrap();
}

fn save_pfm(path: &Path, d: &[f32], w: usize, h: usize) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut b = format!("Pf\n{w} {h}\n-1.0\n").into_bytes();
    for y in (0..h).rev() {
        for x in 0..w {
            b.extend(d[y * w + x].to_le_bytes());
        }
    }
    std::fs::write(path, b).unwrap();
}

/// Every view of `scene` at its native size matches `s`.
fn check_native(scene: &Scene, s: &Sample, depth_tol: f32) {
    let g = s.geometry;
    assert_eq!(scene.frames.len(), g.frames);
    let idx: Vec<usize> = (0..g.frames).collect();
    let got = scene
        .sample(&idx, g.height, g.width, false, &mut Rng::new(0))
        .unwrap();
    for f in 0..g.frames {
        for i in 0..3 {
            for j in 0..3 {
                let (a, b) = (got.intrinsics[f][i][j], s.intrinsics[f][i][j]);
                assert!((a - b).abs() < 1e-3, "K[{f}][{i}][{j}] {a} vs {b}");
            }
            for j in 0..4 {
                let (a, b) = (got.cam_from_world[f][i][j], s.cam_from_world[f][i][j]);
                assert!((a - b).abs() < 1e-4, "pose[{f}][{i}][{j}] {a} vs {b}");
            }
        }
        let (dg, ds) = (depth_of(&got, f), depth_of(s, f));
        let worst = dg
            .iter()
            .zip(&ds)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            worst <= depth_tol,
            "view {f} depth off by {worst} (tolerance {depth_tol})"
        );
        assert_eq!(rgb8(&got, f), rgb8(s, f), "view {f} pixels");
    }
}

/// Fraction of view 0's depth points that land in view 1 at a depth view 1
/// agrees with (resampled views must keep the geometry).
fn cross_view_consistency(s: &Sample) -> f32 {
    let g = s.geometry;
    let (w, h) = (g.width, g.height);
    let (d0, d1) = (depth_of(s, 0), depth_of(s, 1));
    let (k0, k1) = (s.intrinsics[0], s.intrinsics[1]);
    let (e0, e1) = (s.cam_from_world[0], s.cam_from_world[1]);
    let (mut inside, mut agree) = (0, 0);
    for y in 0..h {
        for x in 0..w {
            let z = d0[y * w + x];
            if z <= 0.0 {
                continue;
            }
            let cy = (y as f32 - k0[1][2]) / k0[1][1];
            let cx = (x as f32 - k0[0][2]) / k0[0][0];
            let c = [cx * z, cy * z, z];
            // camera 0 → world → camera 1
            let wpt: Vec<f32> = (0..3)
                .map(|i| (0..3).map(|j| e0[j][i] * (c[j] - e0[j][3])).sum())
                .collect();
            let p: Vec<f32> = (0..3)
                .map(|i| (0..3).map(|j| e1[i][j] * wpt[j]).sum::<f32>() + e1[i][3])
                .collect();
            if p[2] <= 0.0 {
                continue;
            }
            let u = (k1[0][0] * p[0] / p[2] + k1[0][2]).round();
            let v = (k1[1][1] * p[1] / p[2] + k1[1][2]).round();
            if u < 0.0 || v < 0.0 || u >= w as f32 || v >= h as f32 {
                continue;
            }
            inside += 1;
            let d = d1[v as usize * w + u as usize];
            if d > 0.0 && (d - p[2]).abs() < 0.03 * d {
                agree += 1;
            }
        }
    }
    assert!(inside > 100, "views barely overlap ({inside} points)");
    agree as f32 / inside as f32
}

const G: Geometry = Geometry {
    frames: 5,
    height: 96,
    width: 128,
};

#[test]
fn scene_json_reads_back_and_resamples_consistently() {
    let s = scene(21, G);
    let dir = tempfile::tempdir().unwrap();
    let frames: Vec<_> = (0..G.frames)
        .map(|f| {
            (
                rgb8(&s, f),
                G.width,
                G.height,
                depth_of(&s, f),
                s.intrinsics[f],
                s.cam_from_world[f],
            )
        })
        .collect();
    write_scene_json(dir.path(), &frames).unwrap();
    let spec: SceneSpec = format!("scene:{}", dir.path().display()).parse().unwrap();
    let mut sc = Scene::open(&spec).unwrap();
    check_native(&sc, &s, 0.6e-3);

    // Covisibility: neighbors on the arc see each other.
    sc.covisibility(&Default::default()).unwrap();
    let (edges, comp) = sc.graph_stats();
    eprintln!("covisible edges {edges}, largest component {comp}");
    assert_eq!(comp, G.frames);
    assert!(sc.neighbors[0].contains(&1));

    // Scaled + randomly cropped views keep the cross-view geometry: as
    // consistent as the original views (occlusions bound both).
    let mut rng = Rng::new(4);
    let native = sc
        .sample(&[0, 1], G.height, G.width, false, &mut rng)
        .unwrap();
    let base = cross_view_consistency(&native);
    for _ in 0..3 {
        let t = sc.sample(&[0, 1], 64, 80, true, &mut rng).unwrap();
        let c = cross_view_consistency(&t);
        eprintln!(
            "cropped 64×80: {:.1} % of reprojected depth agrees (native {:.1} %)",
            c * 100.0,
            base * 100.0
        );
        assert!(c > base - 0.05, "cropped views disagree ({c} vs {base})");
    }

    // The dataset draws samples of the asked geometry.
    let ds = Dataset::open(
        &[spec],
        DatasetOptions {
            views: vec![2, 3],
            size: (48, 64),
            ..DatasetOptions::default()
        },
    )
    .unwrap();
    let mut rng = Rng::new(9);
    for _ in 0..6 {
        let t = ds.sample(&mut rng).unwrap();
        assert!(t.geometry.frames == 2 || t.geometry.frames == 3);
        assert_eq!((t.geometry.height, t.geometry.width), (48, 64));
    }
}

#[test]
fn colmap_with_npy_depth_reads_back() {
    let s = scene(22, G);
    let dir = tempfile::tempdir().unwrap();
    let mut model = colmap::Model::default();
    for f in 0..G.frames {
        let k = s.intrinsics[f];
        model.cameras.insert(
            f as u32 + 1,
            colmap::Camera {
                model: "PINHOLE".into(),
                width: G.width,
                height: G.height,
                // COLMAP's principal point is half a pixel further.
                params: vec![
                    k[0][0] as f64,
                    k[1][1] as f64,
                    k[0][2] as f64 + 0.5,
                    k[1][2] as f64 + 0.5,
                ],
            },
        );
        let e = s.cam_from_world[f];
        let r: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| e[i][j] as f64));
        let name = format!("view_{f:03}.png");
        model.images.insert(
            f as u32 + 1,
            colmap::Image {
                name: name.clone(),
                camera_id: f as u32 + 1,
                qvec: colmap::rotation_to_qvec(&r),
                tvec: [e[0][3] as f64, e[1][3] as f64, e[2][3] as f64],
            },
        );
        save_rgb(
            &dir.path().join("images").join(&name),
            rgb8(&s, f),
            G.width,
            G.height,
        );
        save_npy(
            &dir.path().join(format!("depth/view_{f:03}.npy")),
            &depth_of(&s, f),
            G.width,
            G.height,
        );
    }
    model.write_text(dir.path().join("sparse/0")).unwrap();
    let sc = Scene::open(&format!("colmap:{}", dir.path().display()).parse().unwrap()).unwrap();
    check_native(&sc, &s, 0.0);
}

#[test]
fn nerf_transforms_with_pfm_depth_reads_back() {
    let s = scene(23, G);
    let dir = tempfile::tempdir().unwrap();
    let k = s.intrinsics[0];
    let mut frames = Vec::new();
    for f in 0..G.frames {
        let e = s.cam_from_world[f];
        // OpenCV camera-from-world → OpenGL camera-to-world.
        let mut c2w = vec![vec![0f64; 4]; 4];
        for i in 0..3 {
            for j in 0..3 {
                c2w[i][j] = e[j][i] as f64;
            }
            c2w[i][3] = -(0..3).map(|j| e[j][i] as f64 * e[j][3] as f64).sum::<f64>();
        }
        for row in c2w.iter_mut().take(3) {
            row[1] = -row[1];
            row[2] = -row[2];
        }
        c2w[3][3] = 1.0;
        save_rgb(
            &dir.path().join(format!("images/{f}.png")),
            rgb8(&s, f),
            G.width,
            G.height,
        );
        save_pfm(
            &dir.path().join(format!("depth/{f}.pfm")),
            &depth_of(&s, f),
            G.width,
            G.height,
        );
        frames.push(serde_json::json!({
            "file_path": format!("images/{f}"),
            "depth_file_path": format!("depth/{f}.pfm"),
            "transform_matrix": c2w,
        }));
    }
    let j = serde_json::json!({
        "fl_x": k[0][0], "fl_y": k[1][1], "cx": k[0][2] + 0.5, "cy": k[1][2] + 0.5,
        "w": G.width, "h": G.height, "frames": frames,
    });
    std::fs::write(dir.path().join("transforms.json"), j.to_string()).unwrap();
    let sc = Scene::open(&format!("nerf:{}", dir.path().display()).parse().unwrap()).unwrap();
    check_native(&sc, &s, 0.0);
}

#[test]
fn tum_rgbd_reads_back() {
    let g = Geometry {
        frames: 3,
        height: 480,
        width: 640,
    };
    let mut s = scene(24, g);
    // TUM's 16-bit depth / 5000 tops out at 13.1 m: no depth beyond.
    s.depth
        .iter_mut()
        .filter(|d| **d > 13.0)
        .for_each(|d| *d = 0.0);
    let dir = tempfile::tempdir().unwrap();
    let (mut rgb, mut depth, mut gt) = (String::new(), String::new(), String::new());
    for f in 0..g.frames {
        let t = 1000.0 + f as f64 * 0.1;
        save_rgb(
            &dir.path().join(format!("rgb/{t:.6}.png")),
            rgb8(&s, f),
            g.width,
            g.height,
        );
        save_png16(
            &dir.path().join(format!("depth/{t:.6}.png")),
            &depth_of(&s, f),
            1.0 / 5000.0,
            g.width,
            g.height,
        );
        rgb.push_str(&format!("{t:.6} rgb/{t:.6}.png\n"));
        depth.push_str(&format!("{:.6} depth/{t:.6}.png\n", t + 0.004));
        let e = s.cam_from_world[f];
        let r: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| e[j][i] as f64));
        let c: Vec<f64> = (0..3)
            .map(|i| -(0..3).map(|j| e[j][i] as f64 * e[j][3] as f64).sum::<f64>())
            .collect();
        let [qw, qx, qy, qz] = colmap::rotation_to_qvec(&r);
        gt.push_str(&format!(
            "{:.6} {} {} {} {qx} {qy} {qz} {qw}\n",
            t - 0.003,
            c[0],
            c[1],
            c[2]
        ));
    }
    std::fs::write(dir.path().join("rgb.txt"), rgb).unwrap();
    std::fs::write(dir.path().join("depth.txt"), depth).unwrap();
    std::fs::write(dir.path().join("groundtruth.txt"), gt).unwrap();
    let k = s.intrinsics[0];
    let spec = format!(
        "tum:{}?fx={}&fy={}&cx={}&cy={}",
        dir.path().display(),
        k[0][0],
        k[1][1],
        k[0][2],
        k[1][2]
    );
    let sc = Scene::open(&spec.parse().unwrap()).unwrap();
    check_native(&sc, &s, 1.0 / 5000.0);
}

/// COLMAP's binary format, written by an independent implementation:
/// `colmap-rs` (`../colmap-rs`, `COLMAP_RS_BIN` = its `colmap` binary)
/// converts our text model to `.bin`, and the reader must get back the same
/// cameras and poses. Skipped without the binary.
#[test]
fn colmap_binary_model_written_by_colmap_rs() {
    let Ok(bin) = rlx_ir::env::read("COLMAP_RS_BIN") else {
        eprintln!("COLMAP_RS_BIN unset; skipping");
        return;
    };
    let s = scene(25, G);
    let dir = tempfile::tempdir().unwrap();
    let mut model = colmap::Model::default();
    for f in 0..G.frames {
        let k = s.intrinsics[f];
        model.cameras.insert(
            f as u32 + 1,
            colmap::Camera {
                model: if f % 2 == 0 {
                    "PINHOLE"
                } else {
                    "SIMPLE_PINHOLE"
                }
                .into(),
                width: G.width,
                height: G.height,
                params: if f % 2 == 0 {
                    vec![
                        k[0][0] as f64,
                        k[1][1] as f64,
                        k[0][2] as f64 + 0.5,
                        k[1][2] as f64 + 0.5,
                    ]
                } else {
                    vec![k[0][0] as f64, k[0][2] as f64 + 0.5, k[1][2] as f64 + 0.5]
                },
            },
        );
        let e = s.cam_from_world[f];
        let r: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| e[i][j] as f64));
        model.images.insert(
            f as u32 + 1,
            colmap::Image {
                name: format!("view_{f:03}.png"),
                camera_id: f as u32 + 1,
                qvec: colmap::rotation_to_qvec(&r),
                tvec: [e[0][3] as f64, e[1][3] as f64, e[2][3] as f64],
            },
        );
    }
    let txt = dir.path().join("txt");
    let bin_dir = dir.path().join("bin");
    model.write_text(&txt).unwrap();
    std::fs::create_dir_all(&bin_dir).unwrap();
    let status = std::process::Command::new(&bin)
        .args(["model-converter", "--input-path"])
        .arg(&txt)
        .arg("--output-path")
        .arg(&bin_dir)
        .args(["--output-type", "BIN"])
        .status()
        .unwrap();
    assert!(status.success(), "colmap-rs model-converter failed");
    assert!(bin_dir.join("images.bin").is_file());
    let back = colmap::Model::read(&bin_dir).unwrap();
    assert_eq!(back.cameras.len(), model.cameras.len());
    assert_eq!(back.images.len(), model.images.len());
    for (id, im) in &model.images {
        let b = &back.images[id];
        assert_eq!(b.name, im.name);
        assert_eq!(b.camera_id, im.camera_id);
        let (rb, ra) = (b.cam_from_world(), im.cam_from_world());
        for i in 0..3 {
            for j in 0..4 {
                assert!((rb[i][j] - ra[i][j]).abs() < 1e-9, "image {id} pose");
            }
        }
    }
    for (id, c) in &model.cameras {
        let b = &back.cameras[id];
        assert_eq!(
            (b.model.as_str(), b.width, b.height),
            (c.model.as_str(), c.width, c.height)
        );
        assert_eq!(b.pinhole(), c.pinhole(), "camera {id}");
    }
}
