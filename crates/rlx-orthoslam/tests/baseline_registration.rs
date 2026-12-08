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

//! The map-registered baselines on a rendered flight: perspective views of
//! a textured terrain, a reconstruction of it in an arbitrary similarity
//! frame (a COLMAP model in memory) and the orthophoto of the same terrain.
//!
//! - Kume et al.: gravity rectification, SIFT, local verification and the
//!   sampled bundle adjustment from noisy GPS;
//! - Mao et al.: a VINS-Mono capture (odometry, keyframes, tracked points)
//!   fused with SIFT orthophoto positions;
//! - image-to-map alignment and Larsson et al. registration with RoMa v2
//!   (needs `ROMAV2_PT`; `ROMAV2_DEVICE` selects the backend).

use std::collections::BTreeMap;
use std::path::Path;

use rlx_orthoslam::baselines::colmap::{Camera, Image, Model, Point, cameras, stem_frame};
use rlx_orthoslam::baselines::image_registration::{ImageAlignment, align_images};
use rlx_orthoslam::baselines::kume::{Controls, KumeMatcher, optimize, prepare};
use rlx_orthoslam::flexglue::Rgb;
use rlx_orthoslam::lie::{Mat3, SO3, Vec2, Vec3};
use rlx_orthoslam::scene::Orthophoto;
use serde_json::json;

fn hash(ix: i64, iy: i64) -> f64 {
    let mut h = (ix.wrapping_mul(73_856_093) ^ iy.wrapping_mul(19_349_663)) as u64;
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    (h % 10_000) as f64 / 10_000.0
}

fn noise(x: f64, y: f64, s: f64, seed: i64) -> f64 {
    let (u, v) = (x / s, y / s);
    let (ix, iy) = (u.floor() as i64, v.floor() as i64);
    let (fx, fy) = (u - ix as f64, v - iy as f64);
    let g = |a: i64, b: i64| hash(a + seed * 7919, b - seed * 104_729);
    let top = g(ix, iy) * (1.0 - fx) + g(ix + 1, iy) * fx;
    let bot = g(ix, iy + 1) * (1.0 - fx) + g(ix + 1, iy + 1) * fx;
    top * (1.0 - fy) + bot * fy
}

/// Fields, a road, buildings and trees at map position `(x, y)`.
fn colour(x: f64, y: f64) -> [f64; 3] {
    let base =
        60.0 * noise(x, y, 25.0, 1) + 50.0 * noise(x, y, 6.0, 2) + 40.0 * noise(x, y, 1.5, 3);
    let mut c = [40.0 + 0.6 * base, 60.0 + base, 30.0 + 0.4 * base];
    if ((x / 37.0).sin() + (y / 53.0).cos()).abs() < 0.08 {
        c = [170.0, 165.0, 160.0];
    }
    // buildings: one per 20 m cell, sharp-edged roofs
    let (bx, by) = ((x / 20.0).floor() as i64, (y / 20.0).floor() as i64);
    if hash(bx, by + 17) > 0.55 {
        let (cx, cy) = (bx as f64 * 20.0 + 10.0, by as f64 * 20.0 + 10.0);
        let (hw, hh) = (3.0 + 5.0 * hash(bx + 3, by), 3.0 + 5.0 * hash(bx, by + 5));
        if (x - cx).abs() < hw && (y - cy).abs() < hh {
            let tone = hash(bx + 11, by - 7);
            let ridge = if (x - cx).abs() < 0.3 {
                0.6
            } else if x > cx {
                1.0
            } else {
                0.8
            };
            c = [
                (90.0 + 150.0 * tone) * ridge,
                (60.0 + 80.0 * tone) * ridge,
                (50.0 + 60.0 * (1.0 - tone)) * ridge,
            ];
        }
    }
    // trees: dark crowns on a 5 m grid
    let (tx, ty) = ((x / 5.0).floor() as i64, (y / 5.0).floor() as i64);
    if hash(tx - 31, ty + 9) > 0.6 {
        let (cx, cy) = (
            tx as f64 * 5.0 + 1.5 + 2.0 * hash(tx, ty),
            ty as f64 * 5.0 + 1.5 + 2.0 * hash(ty, tx),
        );
        let r = 0.8 + 1.0 * hash(tx + 2, ty + 2);
        let d = ((x - cx).powi(2) + (y - cy).powi(2)).sqrt();
        if d < r {
            let shade = 1.0 - 0.5 * d / r;
            c = [20.0 * shade, 70.0 * shade, 25.0 * shade];
        }
    }
    c.map(|v: f64| v.clamp(0.0, 255.0))
}

fn ground(x: f64, y: f64) -> f64 {
    2.0 * (x / 23.0).sin() + 1.5 * (y / 17.0).cos()
}

const W: usize = 320;
const H: usize = 240;
const GSD: f64 = 0.25;
const LEFT: f64 = 900.0;
const BOTTOM: f64 = 1900.0;

fn k() -> Mat3 {
    Mat3::new(300.0, 0.0, 159.5, 0.0, 300.0, 119.5, 0.0, 0.0, 1.0)
}

fn orthophoto() -> Orthophoto {
    let (w, h) = (1600usize, 1200usize);
    let top = BOTTOM + h as f64 * GSD;
    let mut data = Vec::with_capacity(w * h * 3);
    for r in 0..h {
        for c in 0..w {
            let px = colour(LEFT + (c as f64 + 0.5) * GSD, top - (r as f64 + 0.5) * GSD);
            data.extend(px.map(|v| v.round() as u8));
        }
    }
    Orthophoto {
        rgb: Rgb { w, h, data },
        left: LEFT,
        top,
        gsd: GSD,
    }
}

/// Ray-terrain intersection by fixed-point iteration on the height.
fn intersect(c: &Vec3, d: &Vec3) -> Vec3 {
    let mut p = c + d * ((c.z - 0.0) / -d.z);
    for _ in 0..8 {
        p = c + d * ((c.z - ground(p.x, p.y)) / -d.z);
    }
    p
}

/// A camera-to-world rotation looking down with heading `yaw` and a tilt.
fn camera(yaw: f64, tilt: [f64; 2]) -> Mat3 {
    SO3::exp(&Vec3::new(0.0, 0.0, yaw)).matrix()
        * SO3::exp(&Vec3::new(std::f64::consts::PI + tilt[0], tilt[1], 0.0)).matrix()
}

fn render(r: &Mat3, c: &Vec3) -> Rgb {
    let kinv = k().try_inverse().unwrap();
    let mut data = Vec::with_capacity(W * H * 3);
    for v in 0..H {
        for u in 0..W {
            let mut acc = [0.0; 3];
            for (du, dv) in [(-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25)] {
                let p = intersect(
                    c,
                    &(r * (kinv * Vec3::new(u as f64 + du, v as f64 + dv, 1.0))),
                );
                let col = colour(p.x, p.y);
                for i in 0..3 {
                    acc[i] += 0.25 * col[i];
                }
            }
            data.extend(acc.map(|x| x.round() as u8));
        }
    }
    Rgb { w: W, h: H, data }
}

fn project(r: &Mat3, c: &Vec3, p: &Vec3) -> Option<Vec2> {
    let q = k() * (r.transpose() * (p - c));
    let uv = q.xy() / q.z;
    (q.z > 0.0 && uv.x >= 2.0 && uv.y >= 2.0 && uv.x < W as f64 - 3.0 && uv.y < H as f64 - 3.0)
        .then_some(uv)
}

/// The flight: camera poses (world), on a curve 80 m above the terrain.
fn flight() -> Vec<(Mat3, Vec3)> {
    (0..7)
        .map(|i| {
            let f = i as f64;
            let c = Vec3::new(
                1000.0 + 30.0 * f,
                2000.0 + 12.0 * (f * 0.9).sin() + 4.0 * f,
                80.0,
            );
            (camera(0.3 + 0.05 * f, [0.03 * (f * 0.7).sin(), -0.02]), c)
        })
        .collect()
}

/// World = `S Q local + T` of the reconstruction.
fn similarity() -> (f64, Mat3, Vec3) {
    (
        2.7,
        SO3::exp(&Vec3::new(0.3, -0.2, 1.9)).matrix(),
        Vec3::new(1050.0, 2040.0, 15.0),
    )
}

/// A COLMAP-like reconstruction of the flight with dense ground points, the
/// rendered images saved as `NNNNNN.png`.
fn reconstruction(dir: &Path) -> Model {
    let (s, q, t) = similarity();
    let to_local = |p: &Vec3| q.transpose() * (p - t) / s;
    let poses = flight();
    let mut model = Model::default();
    model.cameras.insert(
        1,
        Camera {
            model: "PINHOLE".into(),
            width: W,
            height: H,
            params: vec![300.0, 300.0, 159.5, 119.5],
        },
    );
    for (i, (r, c)) in poses.iter().enumerate() {
        rlx_orthoslam::baselines::save_rgb(&render(r, c), &dir.join(format!("{i:06}.png")))
            .unwrap();
        let rl = q.transpose() * r;
        model.images.insert(
            i as u32 + 1,
            Image {
                name: format!("{i:06}.png"),
                camera_id: 1,
                r: rl.transpose(),
                t: -rl.transpose() * to_local(c),
                points2d: Vec::new(),
            },
        );
    }
    let mut id = 0u64;
    let step = 0.6;
    for ix in 0..(260.0 / step) as i64 {
        for iy in 0..(150.0 / step) as i64 {
            let (x, y) = (960.0 + ix as f64 * step, 1950.0 + iy as f64 * step);
            let p = Vec3::new(x, y, ground(x, y));
            let mut track = Vec::new();
            for (i, (r, c)) in poses.iter().enumerate() {
                if let Some(uv) = project(r, c, &p) {
                    let im = model.images.get_mut(&(i as u32 + 1)).unwrap();
                    track.push((i as u32 + 1, im.points2d.len() as u32));
                    im.points2d.push((uv, Some(id)));
                }
            }
            if track.len() >= 2 {
                model.points.insert(
                    id,
                    Point {
                        xyz: to_local(&p),
                        rgb: colour(x, y).map(|v| v as u8),
                        error: 0.0,
                        track,
                    },
                );
            }
            id += 1;
        }
    }
    // keep only observations of triangulated points
    for im in model.images.values_mut() {
        for (_, p) in im.points2d.iter_mut() {
            if p.is_some_and(|p| !model.points.contains_key(&p)) {
                *p = None;
            }
        }
    }
    model
}

#[test]
fn kume_registers_the_flight_with_sift() {
    let dir = tempfile::tempdir().unwrap();
    let model = reconstruction(dir.path());
    let poses = flight();
    let controls = Controls {
        frames: (0..poses.len() as i64).collect(),
        gps: poses
            .iter()
            .enumerate()
            .map(|(i, (_, c))| {
                c + Vec3::new(2.0 * (i as f64).sin(), -1.5 * (i as f64 * 1.3).cos(), 0.8)
            })
            .collect(),
        up_camera: poses
            .iter()
            .map(|(r, _)| r.transpose() * Vec3::z())
            .collect(),
    };
    let dop = orthophoto();
    if let Some(d) = rlx_ir::env::read_os("KUME_DUMP") {
        let d = std::path::PathBuf::from(d);
        std::fs::create_dir_all(&d).unwrap();
        rlx_orthoslam::baselines::save_rgb(&dop.rgb, &d.join("dop.png")).unwrap();
        for e in std::fs::read_dir(dir.path()).unwrap() {
            let p = e.unwrap().path();
            std::fs::copy(&p, d.join(p.file_name().unwrap())).unwrap();
        }
    }
    let data = prepare(&model, dir.path(), &dop, &controls, KumeMatcher::Sift).unwrap();
    let views = data
        .map_cam
        .iter()
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    eprintln!(
        "{} map controls over {views} views, {} image observations",
        data.map_ids.len(),
        data.cam.len()
    );
    assert!(views >= 4);
    // control error against the true position of each controlled point
    let (s, q, t) = similarity();
    let ids: Vec<u64> = {
        let mut counts = std::collections::HashMap::new();
        for im in model.images.values() {
            for (_, p) in &im.points2d {
                if let Some(p) = p {
                    *counts.entry(*p).or_insert(0) += 1;
                }
            }
        }
        let mut v: Vec<u64> = counts
            .into_iter()
            .filter(|(p, c)| *c >= 2 && model.points.contains_key(p))
            .map(|(p, _)| p)
            .collect();
        v.sort_unstable();
        v
    };
    let e: Vec<Vec2> = data
        .map_ids
        .iter()
        .zip(&data.map_xy)
        .map(|(i, xy)| xy - (s * q * model.points[&ids[*i]].xyz + t).xy())
        .collect();
    let mean = e.iter().sum::<Vec2>() / e.len() as f64;
    let mut norms: Vec<f64> = e.iter().map(|v| v.norm()).collect();
    norms.sort_by(f64::total_cmp);
    eprintln!(
        "control error: mean {mean:.3?} m, median {:.3} m, p90 {:.3} m",
        norms[norms.len() / 2],
        norms[norms.len() * 9 / 10]
    );
    let reg = optimize(&data, 100).unwrap().expect("registered");
    let res: Vec<Vec2> = data
        .map_ids
        .iter()
        .zip(&data.map_xy)
        .map(|(i, xy)| reg.x[*i].xy() - xy)
        .collect();
    // at the optimum a global horizontal shift cannot lower the cost: the
    // adjusted points sit on the controls on average
    let mean = res.iter().sum::<Vec2>() / res.len() as f64;
    assert!(mean.norm() < 0.01, "{mean:?}");
    let init: Vec<f64> = data
        .c
        .iter()
        .zip(&poses)
        .map(|(c, (_, t))| (c.xy() - t.xy()).norm())
        .collect();
    eprintln!("GPS-similarity start: horizontal errors {init:.3?} m");
    let errs: Vec<f64> = reg
        .c
        .iter()
        .zip(&poses)
        .map(|(c, (_, t))| (c.xy() - t.xy()).norm())
        .collect();
    let rot: Vec<f64> = reg
        .r
        .iter()
        .zip(&poses)
        .map(|(r, (t, _))| {
            SO3::from_matrix(&(r * t.transpose()))
                .log()
                .norm()
                .to_degrees()
        })
        .collect();
    eprintln!("horizontal errors {errs:.3?} m, rotation errors {rot:.3?} deg");
    // the angular and horizontal-control objective leaves a global tilt about
    // a horizontal axis nearly free over gentle relief; the tilt stays near
    // the GPS similarity's (2 m GPS noise: about 0.6 degrees, 0.9 m at 80 m)
    assert!(errs.iter().all(|e| *e < 1.5));
    assert!(rot.iter().all(|e| *e < 1.0));
}

#[test]
fn mao_fuses_vins_keyframes_with_the_orthophoto() {
    let dir = tempfile::tempdir().unwrap();
    let poses = flight();
    // the VINS world: metric, yawed and shifted against the map
    let vins = SO3::exp(&Vec3::new(0.0, 0.0, 0.8)).matrix();
    let off = Vec3::new(-1010.0, -1990.0, -5.0);
    let to_vins = |p: &Vec3| vins * (p + off);
    let first = 100;
    let mut images = Vec::new();
    let mut messages = String::new();
    for (i, (r, c)) in poses.iter().enumerate() {
        let path = dir.path().join(format!("{i:06}.png"));
        rlx_orthoslam::baselines::save_rgb(&render(r, c), &path).unwrap();
        images.push(path.to_string_lossy().into_owned());
        let rv = vins * r;
        let q = nalgebra::UnitQuaternion::from_matrix(&rv);
        let cv = to_vins(c);
        for kind in ["odometry", "keyframe_pose"] {
            messages += &json!({"kind": kind, "frame": i, "quaternion_xyzw": [q.i, q.j, q.k, q.w], "position": [cv.x, cv.y, cv.z]}).to_string();
            messages.push('\n');
        }
        let (mut pts, mut ch) = (Vec::new(), Vec::new());
        for j in 0..300 {
            let (u, v) = (8.0 + (j * 37 % 300) as f64, 8.0 + (j * 53 % 222) as f64);
            let d = r * (k().try_inverse().unwrap() * Vec3::new(u, v, 1.0));
            let p = to_vins(&intersect(c, &d));
            pts.extend([p.x, p.y, p.z]);
            ch.extend([j as f64, 0.0, u, v, 0.0]);
        }
        messages += &json!({"kind": "keyframe_points", "frame": i, "arrival_frame": i, "points": pts, "channels": ch}).to_string();
        messages.push('\n');
    }
    let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let kk = k();
    let manifest = json!({
        "first_frame": first,
        "K": [[kk[(0, 0)], 0.0, kk[(0, 2)]], [0.0, kk[(1, 1)], kk[(1, 2)]], [0.0, 0.0, 1.0]],
        "R_camera_to_imu": identity,
        "p_camera_in_imu": [0.0, 0.0, 0.0],
        "images": images,
    });
    std::fs::write(dir.path().join("manifest.json"), manifest.to_string()).unwrap();
    std::fs::write(dir.path().join("messages.jsonl"), messages).unwrap();
    let headings: BTreeMap<i64, f64> = poses
        .iter()
        .enumerate()
        .map(|(i, (r, _))| (first + i as i64, r[(1, 0)].atan2(r[(0, 0)])))
        .collect();
    let result = rlx_orthoslam::baselines::mao::map_fusion(&orthophoto(), dir.path(), &|f| {
        headings.get(&f).copied()
    })
    .unwrap();
    assert!(!result.frames.is_empty(), "no map fusion");
    // heights stay relative to the first VINS pose (geopose fixes only the
    // horizontal shift), so positions are compared horizontally and the
    // height relative to the first camera
    let truth = |f: i64| poses[(f - first) as usize].1;
    let errs: Vec<f64> = result
        .frames
        .iter()
        .zip(&result.c)
        .map(|(f, c)| (c.xy() - truth(*f).xy()).norm())
        .collect();
    let dz: Vec<f64> = result
        .frames
        .iter()
        .zip(&result.c)
        .map(|(f, c)| (c.z - result.c[0].z) - (truth(*f).z - truth(result.frames[0]).z))
        .collect();
    eprintln!(
        "frames {:?}, horizontal errors {errs:.3?} m, relative height errors {dz:.3?} m",
        result.frames
    );
    assert!(errs.iter().all(|e| *e < 1.0));
    assert!(dz.iter().all(|e| e.abs() < 0.5));
}

#[test]
fn registers_views_to_the_orthophoto_with_roma() {
    let Some(weights) = rlx_ir::env::read_os("ROMAV2_PT") else {
        eprintln!("skipped: set ROMAV2_PT");
        return;
    };
    let device = rlx_ir::env::read_os("ROMAV2_DEVICE").unwrap_or_else(|| "cpu".into());
    let device = rlx_cli::parse_standard_device("orthoslam", device.to_str().unwrap()).unwrap();
    let mut roma = rlx_orthoslam::baselines::Roma::load(Path::new(&weights), device).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let model = reconstruction(dir.path());
    let traj = cameras(&model, &stem_frame).unwrap();
    let poses = flight();
    let dop = orthophoto();
    let (s, q, _) = similarity();
    // prior: 5 degrees of yaw and 6 m off, the true height above ground
    let (r0, c0) = poses[0];
    let prior = (
        SO3::exp(&Vec3::new(0.0, 0.0, 5f64.to_radians())).matrix() * r0,
        c0.xy() + Vec2::new(4.0, -4.5),
        c0.z - ground(c0.x, c0.y),
    );
    for fixed_tilt in [true, false] {
        let (fit, matches) = align_images(
            &model,
            &traj,
            &dop,
            dir.path(),
            &prior,
            &mut roma,
            &ImageAlignment {
                dense: None,
                frame_id: &stem_frame,
                guide: None,
                fixed_tilt,
            },
        )
        .unwrap();
        let (fs, fr, ft) = fit.unwrap();
        let errs: Vec<f64> = traj
            .c
            .iter()
            .zip(&poses)
            .map(|(c, (_, t))| (fs * fr.fixed_view::<2, 3>(0, 0) * c + ft - t.xy()).norm())
            .collect();
        let angle = SO3::from_matrix(&(fr * q.transpose()))
            .log()
            .norm()
            .to_degrees();
        eprintln!(
            "fixed tilt {fixed_tilt}: scale {fs:.4} (true {s}), rotation error {angle:.3} deg, horizontal errors {errs:.3?} m, {} of {} matches inliers",
            matches.inliers.iter().filter(|v| **v).count(),
            matches.xy.len()
        );
        assert!((fs / s - 1.0).abs() < 0.01);
        assert!(errs.iter().all(|e| *e < 0.5));
        // Larsson et al. on the same rays (`colmap --registration larsson`)
        let n = matches.xy.len();
        let m = n.min(4096);
        let pick: Vec<usize> = (0..m)
            .map(|i| (i as f64 * (n - 1) as f64 / (m - 1) as f64) as usize)
            .collect();
        let (lm, mask, _) = rlx_orthoslam::baselines::larsson::register(
            &pick.iter().map(|i| matches.centers[*i]).collect::<Vec<_>>(),
            &pick
                .iter()
                .map(|i| matches.bearings[*i])
                .collect::<Vec<_>>(),
            &pick.iter().map(|i| matches.xy[*i]).collect::<Vec<_>>(),
            3.0,
            256,
            160,
        )
        .unwrap();
        {
            use rlx_orthoslam::baselines::larsson::{Similarity, ray_errors};
            let (ts, tq, tt) = similarity();
            let truth = Similarity {
                q: tq,
                scale: ts,
                t: Vec3::new(tt.x, tt.y, 0.0),
            };
            let c: Vec<Vec3> = pick.iter().map(|i| matches.centers[*i]).collect();
            let b: Vec<Vec3> = pick.iter().map(|i| matches.bearings[*i]).collect();
            let xy: Vec<Vec2> = pick.iter().map(|i| matches.xy[*i]).collect();
            let cost = |m: &Similarity| -> (f64, f64) {
                let e = ray_errors(m, &c, &b, &xy).0;
                let mut a: Vec<f64> = e.iter().map(|v| v.abs()).collect();
                let mean = e.iter().sum::<f64>() / e.len() as f64;
                a.sort_by(f64::total_cmp);
                (a[a.len() / 2], mean)
            };
            let (ct, ce) = (cost(&truth), cost(&lm));
            eprintln!(
                "  ray error (median |e|, mean e): truth {ct:.5?} m, estimate {ce:.5?} m, rotation error {:.3} deg",
                SO3::from_matrix(&(lm.q * tq.transpose()))
                    .log()
                    .norm()
                    .to_degrees()
            );
            // the estimate fits the rays as well as the truth: near-nadir rays
            // leave the tilt weakly observed
            assert!(ce.0 <= 1.01 * ct.0);
        }
        let lerr: Vec<f64> = traj
            .c
            .iter()
            .zip(&poses)
            .map(|(c, (_, t))| ((lm.scale * lm.q * c + lm.t).xy() - t.xy()).norm())
            .collect();
        eprintln!(
            "  larsson: scale {:.4}, {} of {m} rays inliers, horizontal errors {lerr:.3?} m",
            lm.scale,
            mask.iter().filter(|v| **v).count()
        );
        assert!((lm.scale / s - 1.0).abs() < 0.01);
        assert!(lerr.iter().all(|e| *e < 1.0));
    }
}

/// colmap-rs (`--engine colmap-rs`) on the rendered views with the true
/// intrinsics: every view registered and the cameras, after a similarity to
/// the true centres, close to the flown poses. The binary engine needs
/// `COLMAP_RS_BIN` (the colmap-rs `colmap` binary).
#[test]
fn colmap_rs_reconstructs_the_rendered_flight() {
    use rlx_orthoslam::baselines::colmap::{Colmap, Engine};
    let Some(bin) = rlx_ir::env::read_os("COLMAP_RS_BIN") else {
        eprintln!("skipped: set COLMAP_RS_BIN");
        return;
    };
    reconstructs_the_rendered_flight(Colmap {
        binary: bin.into(),
        engine: Engine::ColmapRs,
        ..Default::default()
    });
}

/// The same with colmap-rs linked in-process (feature `colmap-rs`).
#[cfg(feature = "colmap-rs")]
#[test]
fn colmap_rs_library_reconstructs_the_rendered_flight() {
    use rlx_orthoslam::baselines::colmap::{Colmap, Engine};
    reconstructs_the_rendered_flight(Colmap {
        engine: Engine::ColmapRsLibrary,
        ..Default::default()
    });
}

#[allow(dead_code)]
fn reconstructs_the_rendered_flight(cm: rlx_orthoslam::baselines::colmap::Colmap) {
    let dir = tempfile::tempdir().unwrap();
    let images = dir.path().join("images");
    std::fs::create_dir_all(&images).unwrap();
    let poses = flight();
    for (i, (r, c)) in poses.iter().enumerate() {
        rlx_orthoslam::baselines::save_rgb(&render(r, c), &images.join(format!("{i:06}.png")))
            .unwrap();
    }
    let db = dir.path().join("database.db");
    cm.features_and_matches(&db, &images, &k(), poses.len(), None)
        .unwrap();
    if let Some(keep) = rlx_ir::env::read_os("COLMAP_RS_KEEP") {
        let _ = std::fs::copy(&db, std::path::Path::new(&keep).join("database.db"));
        let kept = std::path::Path::new(&keep).join("images");
        let _ = std::fs::create_dir_all(&kept);
        for e in std::fs::read_dir(&images).unwrap() {
            let p = e.unwrap().path();
            let _ = std::fs::copy(&p, kept.join(p.file_name().unwrap()));
        }
    }
    let (model, _) = cm.reconstruct(&db, &images, dir.path()).unwrap();
    let local = cameras(&model, &stem_frame).unwrap();
    eprintln!("colmap-rs registered frames {:?}", local.frames);
    let truth: Vec<Vec3> = local.frames.iter().map(|f| poses[*f as usize].1).collect();
    let (s, q, t) = rlx_orthoslam::baselines::align::similarity(&local.c, &truth);
    let errs: Vec<f64> = local
        .c
        .iter()
        .zip(&truth)
        .map(|(c, w)| (s * q * c + t - w).norm())
        .collect();
    let rot: Vec<f64> = local
        .r
        .iter()
        .zip(&local.frames)
        .map(|(r, f)| {
            SO3::from_matrix(&(q * r * poses[*f as usize].0.transpose()))
                .log()
                .norm()
                .to_degrees()
        })
        .collect();
    eprintln!(
        "colmap-rs: {} points, camera errors {errs:.3?} m, rotation errors {rot:.3?} deg",
        model.points.len()
    );
    // every view has verified matches to its neighbours
    assert_eq!(local.frames, (0..poses.len() as i64).collect::<Vec<_>>());
    assert!(errs.iter().all(|e| *e < 0.5));
    assert!(rot.iter().all(|e| *e < 0.5));
}

/// Stage timings of colmap-rs in-process on a larger rendered survey (6x6
/// views at 640x480). Run with `COLMAP_RS_PROFILE=1` and `--features colmap-rs`.
#[cfg(feature = "colmap-rs")]
#[test]
fn colmap_rs_stage_timings() {
    use colmap_rs::controllers::feature::{
        FeatureMatchingOptions, ImageReaderOptions, exhaustive_matching, extract_features,
    };
    use colmap_rs::controllers::incremental_pipeline::{IncrementalPipelineOptions, reconstruct};
    use colmap_rs::feature::sift::SiftExtractionOptions;
    use colmap_rs::scene::{Database, DatabaseCache};
    if rlx_ir::env::read_os("COLMAP_RS_PROFILE").is_none() {
        eprintln!("skipped: set COLMAP_RS_PROFILE");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let images = dir.path().join("images");
    std::fs::create_dir_all(&images).unwrap();
    let k = Mat3::new(600.0, 0.0, 319.5, 0.0, 600.0, 239.5, 0.0, 0.0, 1.0);
    let kinv = k.try_inverse().unwrap();
    let t = std::time::Instant::now();
    let views: Vec<(Mat3, Vec3)> = (0..36)
        .map(|i| {
            let (a, b) = ((i % 6) as f64, (i / 6) as f64);
            (
                camera(0.1 * (a - b), [0.02 * a.sin(), -0.02]),
                Vec3::new(990.0 + 22.0 * a, 1970.0 + 18.0 * b, 80.0),
            )
        })
        .collect();
    for (i, (r, c)) in views.iter().enumerate() {
        let mut data = Vec::with_capacity(640 * 480 * 3);
        for v in 0..480 {
            for u in 0..640 {
                let p = intersect(c, &(r * (kinv * Vec3::new(u as f64, v as f64, 1.0))));
                data.extend(colour(p.x, p.y).map(|x| x.round() as u8));
            }
        }
        rlx_orthoslam::baselines::save_rgb(
            &Rgb {
                w: 640,
                h: 480,
                data,
            },
            &images.join(format!("{i:06}.png")),
        )
        .unwrap();
    }
    eprintln!("render {:.1} s", t.elapsed().as_secs_f64());
    let db = dir.path().join("database.db");
    let t = std::time::Instant::now();
    let reader = ImageReaderOptions {
        camera_model: "PINHOLE".into(),
        single_camera: true,
        camera_params: "600,600,319.5,239.5".into(),
        ..Default::default()
    };
    let rep = extract_features(
        &db,
        &images,
        None,
        &reader,
        &SiftExtractionOptions {
            max_num_features: 8192,
            ..Default::default()
        },
    )
    .unwrap();
    eprintln!(
        "extract {:.2} s ({} features)",
        t.elapsed().as_secs_f64(),
        rep.num_features
    );
    let t = std::time::Instant::now();
    let pairs = exhaustive_matching(&db, &FeatureMatchingOptions::default()).unwrap();
    eprintln!("match {:.2} s ({pairs} pairs)", t.elapsed().as_secs_f64());
    let t = std::time::Instant::now();
    let opts = IncrementalPipelineOptions {
        ba_refine_focal_length: false,
        ba_refine_principal_point: false,
        ba_refine_extra_params: false,
        ..Default::default()
    };
    let cache = DatabaseCache::load(
        &Database::open(&db).unwrap(),
        opts.min_num_matches,
        opts.ignore_watermarks,
    )
    .unwrap();
    eprintln!("load {:.2} s", t.elapsed().as_secs_f64());
    let t = std::time::Instant::now();
    let models = reconstruct(&cache, &opts);
    eprintln!(
        "map {:.2} s: {} images, {} points",
        t.elapsed().as_secs_f64(),
        models[0].num_reg_images(),
        models[0].num_points3d()
    );
}

/// colmap-rs descriptor matching at the benchmark's size (8192 x 8192 SIFT
/// descriptors): colmap-rs's CPU GEMM against the RLX backend on
/// `COLMAP_RS_DEVICE` (default `metal`), same nearest neighbours. Run with
/// `COLMAP_RS_PROFILE=1` and `--features colmap-rs,metal`.
#[cfg(feature = "colmap-rs")]
#[test]
fn colmap_rs_matcher_backends() {
    use colmap_rs::feature::matcher::{CpuSimilarity, SimilarityBackend};
    use rlx_orthoslam::baselines::rlx_matcher::RlxSimilarity;
    if rlx_ir::env::read_os("COLMAP_RS_PROFILE").is_none() {
        eprintln!("skipped: set COLMAP_RS_PROFILE");
        return;
    }
    let name = rlx_ir::env::read_os("COLMAP_RS_DEVICE").unwrap_or_else(|| "metal".into());
    let device = rlx_cli::parse_standard_device("orthoslam", name.to_str().unwrap()).unwrap();
    let (n, dim) = (8192usize, 128usize);
    let mut seed = 5u64;
    let mut descriptors = || -> Vec<f32> {
        let mut v: Vec<f32> = (0..n * dim)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((seed >> 40) % 256) as f32
            })
            .collect();
        for r in v.chunks_mut(dim) {
            let s = r.iter().map(|x| x * x).sum::<f32>().sqrt();
            r.iter_mut().for_each(|x| *x /= s);
        }
        v
    };
    let (a, b) = (descriptors(), descriptors());
    let t = std::time::Instant::now();
    let cpu = CpuSimilarity.nearest_neighbors(&a, n, &b, n, dim);
    let t_cpu = t.elapsed().as_secs_f64();
    // fused and unfused interleaved; the minimum of each is robust to other
    // GPU work on the machine
    let gpu = RlxSimilarity::new(device);
    let plain = RlxSimilarity::new(device).with_fused(false);
    let _ = (
        gpu.nearest_neighbors(&a, n, &b, n, dim),
        plain.nearest_neighbors(&a, n, &b, n, dim),
    );
    let (mut t_gpu, mut t_plain) = (f64::INFINITY, f64::INFINITY);
    let mut out = None;
    for _ in 0..10 {
        let t = std::time::Instant::now();
        out = Some(gpu.nearest_neighbors(&a, n, &b, n, dim));
        t_gpu = t_gpu.min(t.elapsed().as_secs_f64());
        let t = std::time::Instant::now();
        std::hint::black_box(plain.nearest_neighbors(&a, n, &b, n, dim));
        t_plain = t_plain.min(t.elapsed().as_secs_f64());
    }
    let out = out.unwrap();
    eprintln!("unfused graph: {t_plain:.4} s per pair (best of 10)");
    let rows = (0..n).filter(|&i| cpu.rows[i].0 == out.rows[i].0).count();
    let cols = (0..n).filter(|&j| cpu.cols[j] == out.cols[j]).count();
    eprintln!(
        "8192x8192: CPU {t_cpu:.3} s, {name:?} {t_gpu:.3} s per pair; same best row {rows}/{n}, column {cols}/{n}"
    );
    assert!(rows as f64 > 0.99 * n as f64 && cols as f64 > 0.99 * n as f64);
}

/// Where the time of GPU descriptor matching goes at 8192 x 8192 x 128:
/// the GEMM alone, the full per-pair graph, and one image against a batch of
/// `k` images in a single GEMM (top-k per image after a reshape). Run with
/// `COLMAP_RS_PROFILE=1` and `--features colmap-rs,metal`.
#[cfg(feature = "colmap-rs")]
#[test]
fn rlx_matching_cost_breakdown() {
    use rlx_ir::infer::GraphExt;
    use rlx_ir::{DType, Graph, Op, Shape};
    use rlx_runtime::Session;
    if rlx_ir::env::read_os("COLMAP_RS_PROFILE").is_none() {
        eprintln!("skipped: set COLMAP_RS_PROFILE");
        return;
    }
    let name = rlx_ir::env::read_os("COLMAP_RS_DEVICE").unwrap_or_else(|| "metal".into());
    let device = rlx_cli::parse_standard_device("orthoslam", name.to_str().unwrap()).unwrap();
    let (n, d) = (8192usize, 128usize);
    let mut seed = 9u64;
    let mut data = |rows: usize| -> Vec<f32> {
        (0..rows * d)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((seed >> 40) % 256) as f32 / 2896.0
            })
            .collect()
    };
    let a = data(n);
    let time =
        |g: &mut rlx_runtime::compiled::CompiledGraph, inputs: &[(&str, &[f32])], reps: usize| {
            let _ = g.run(inputs);
            let t = std::time::Instant::now();
            for _ in 0..reps {
                std::hint::black_box(g.run(inputs));
            }
            t.elapsed().as_secs_f64() / reps as f64
        };
    // GEMM only (A B^T with B given transposed)
    let bt = data(n);
    let mut g = Graph::new("mm");
    let ia = g.input("a", Shape::new(&[n, d], DType::F32));
    let ib = g.input("bt", Shape::new(&[d, n], DType::F32));
    let s = g.mm(ia, ib);
    g.set_outputs(vec![s]);
    let mut c = Session::new(device).compile(g);
    let t_mm = time(&mut c, &[("a", &a), ("bt", &bt)], 5);
    // GEMM + row top-2 only (no output of the full matrix)
    let mut g = Graph::new("mm_topk");
    let ia = g.input("a", Shape::new(&[n, d], DType::F32));
    let ib = g.input("bt", Shape::new(&[d, n], DType::F32));
    let s = g.mm(ia, ib);
    let rows = g.add_node(Op::TopK { k: 2 }, vec![s], Shape::new(&[n, 2], DType::F32));
    g.set_outputs(vec![rows]);
    let mut c = Session::new(device).compile(g);
    let t_topk = time(&mut c, &[("a", &a), ("bt", &bt)], 5);
    // the matcher's per-pair graph
    let b = data(n);
    let gpu = rlx_orthoslam::baselines::rlx_matcher::RlxSimilarity::new(device);
    use colmap_rs::feature::matcher::SimilarityBackend;
    let _ = gpu.nearest_neighbors(&a, n, &b, n, d);
    let t = std::time::Instant::now();
    for _ in 0..5 {
        std::hint::black_box(gpu.nearest_neighbors(&a, n, &b, n, d));
    }
    let t_pair = t.elapsed().as_secs_f64() / 5.0;
    eprintln!(
        "8192x8192x128: GEMM only {:.1} ms, GEMM+row top-2 {:.1} ms, full pair {:.1} ms",
        1e3 * t_mm,
        1e3 * t_topk,
        1e3 * t_pair
    );
    // row top-2 and a column argmax of the same product (no transpose)
    let mut g = Graph::new("mm_topk_argmax");
    let ia = g.input("a", Shape::new(&[n, d], DType::F32));
    let ib = g.input("b", Shape::new(&[n, d], DType::F32));
    let btn = g.transpose_(ib, vec![1, 0]);
    let s = g.mm(ia, btn);
    let rows = g.add_node(Op::TopK { k: 2 }, vec![s], Shape::new(&[n, 2], DType::F32));
    let cols = g.add_node(
        Op::ArgMax {
            axis: 0,
            keep_dim: false,
        },
        vec![s],
        Shape::new(&[n], DType::F32),
    );
    g.set_outputs(vec![rows, cols]);
    let mut c = Session::new(device).compile(g);
    let t_argmax = time(&mut c, &[("a", &a), ("b", &b)], 5);
    let out = c.run(&[("a", &a), ("b", &b)]);
    let cpu = colmap_rs::feature::matcher::CpuSimilarity.nearest_neighbors(&a, n, &b, n, d);
    let same_cols = (0..n).filter(|&j| out[1][j] as u32 == cpu.cols[j]).count();
    let same_rows = (0..n)
        .filter(|&i| out[0][2 * i] as u32 == cpu.rows[i].0)
        .count();
    eprintln!(
        "row top-2 + column argmax: {:.1} ms; same as CPU: rows {same_rows}/{n}, columns {same_cols}/{n}",
        1e3 * t_argmax
    );
    // the same in half precision: the GEMM on f16 operands
    let mut g = Graph::new("mm_f16");
    let ia = g.input("a", Shape::new(&[n, d], DType::F32));
    let ib = g.input("b", Shape::new(&[n, d], DType::F32));
    let ah = g.cast(ia, DType::F16);
    let bh = g.cast(ib, DType::F16);
    let bth = g.transpose_(bh, vec![1, 0]);
    let sh = g.mm(ah, bth);
    let s = g.cast(sh, DType::F32);
    let rows = g.add_node(Op::TopK { k: 2 }, vec![s], Shape::new(&[n, 2], DType::F32));
    let cols = g.add_node(
        Op::ArgMax {
            axis: 0,
            keep_dim: false,
        },
        vec![s],
        Shape::new(&[n], DType::F32),
    );
    g.set_outputs(vec![rows, cols]);
    let mut c = Session::new(device).compile(g);
    let t_f16 = time(&mut c, &[("a", &a), ("b", &b)], 5);
    let out = c.run(&[("a", &a), ("b", &b)]);
    let same_cols = (0..n).filter(|&j| out[1][j] as u32 == cpu.cols[j]).count();
    let same_rows = (0..n)
        .filter(|&i| out[0][2 * i] as u32 == cpu.rows[i].0)
        .count();
    eprintln!(
        "f16 GEMM: {:.1} ms; same as CPU: rows {same_rows}/{n}, columns {same_cols}/{n}",
        1e3 * t_f16
    );
    // batch: A against k images at once
    for k in [4usize, 8, 16] {
        let bs = data(n * k);
        let mut g = Graph::new("batch");
        let ia = g.input("a", Shape::new(&[n, d], DType::F32));
        let ib = g.input("b", Shape::new(&[k * n, d], DType::F32));
        let bt = g.transpose_(ib, vec![1, 0]);
        let s = g.mm(ia, bt); // [n, k*n]
        let sr = g.reshape_(s, vec![(n * k) as i64, n as i64]);
        let rows = g.add_node(
            Op::TopK { k: 2 },
            vec![sr],
            Shape::new(&[n * k, 2], DType::F32),
        );
        let at = g.transpose_(ia, vec![1, 0]);
        let st = g.mm(ib, at); // [k*n, n]
        let cols = g.add_node(
            Op::TopK { k: 1 },
            vec![st],
            Shape::new(&[k * n, 1], DType::F32),
        );
        g.set_outputs(vec![rows, cols]);
        let mut c = Session::new(device).compile(g);
        let tb = time(&mut c, &[("a", &a), ("b", &bs)], 3);
        eprintln!(
            "batch of {k}: {:.1} ms, {:.1} ms per pair",
            1e3 * tb,
            1e3 * tb / k as f64
        );
    }
}
