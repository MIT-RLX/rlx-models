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

//! The reconstruction baselines' map alignment (`align_render`) on a
//! synthetic reconstruction: a coloured terrain cloud in an arbitrary
//! similarity frame is rendered overhead, matched to the orthophoto with
//! RoMa v2 and placed back on the map. Needs `ROMAV2_PT`; `ROMAV2_DEVICE`
//! selects the backend (default `cpu`).

use rlx_orthoslam::baselines::dop::{LocalModel, align_render};
use rlx_orthoslam::baselines::{Cloud, Roma};
use rlx_orthoslam::flexglue::Rgb;
use rlx_orthoslam::lie::{Mat3, SO3, Vec2, Vec3};
use rlx_orthoslam::scene::Orthophoto;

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

/// Fields, paths and blocks: colour at map position `(x, y)`.
fn colour(x: f64, y: f64) -> [u8; 3] {
    let base =
        60.0 * noise(x, y, 25.0, 1) + 40.0 * noise(x, y, 6.0, 2) + 30.0 * noise(x, y, 1.5, 3);
    let road = ((x / 37.0).sin() + (y / 53.0).cos()).abs() < 0.08;
    let block = noise(x, y, 18.0, 4) > 0.72;
    let (r, g, b) = if road {
        (170.0, 165.0, 160.0)
    } else if block {
        (120.0 + base, 70.0 + 0.5 * base, 60.0)
    } else {
        (40.0 + 0.6 * base, 70.0 + base, 30.0 + 0.4 * base)
    };
    [r.min(255.0) as u8, g.min(255.0) as u8, b.min(255.0) as u8]
}

fn ground(x: f64, y: f64) -> f64 {
    2.0 * (x / 23.0).sin() + 1.5 * (y / 17.0).cos()
}

#[test]
fn places_a_reconstruction_on_the_orthophoto() {
    let Some(weights) = rlx_ir::env::read_os("ROMAV2_PT") else {
        eprintln!("skipped: set ROMAV2_PT");
        return;
    };
    let device = rlx_ir::env::read_os("ROMAV2_DEVICE").unwrap_or_else(|| "cpu".into());
    let device = rlx_cli::parse_standard_device("orthoslam", device.to_str().unwrap()).unwrap();
    // orthophoto: 240 m square at 0.25 m, origin (1000, 2000) bottom-left
    let (gsd, n) = (0.25, 960usize);
    let (left, top) = (1000.0, 2000.0 + n as f64 * gsd);
    let mut data = Vec::with_capacity(n * n * 3);
    for r in 0..n {
        for c in 0..n {
            data.extend(colour(
                left + (c as f64 + 0.5) * gsd,
                top - (r as f64 + 0.5) * gsd,
            ));
        }
    }
    let dop = Orthophoto {
        rgb: Rgb { w: n, h: n, data },
        left,
        top,
        gsd,
    };
    // world cloud: 140 m square of terrain at 0.3 m around the camera
    let cam_world = Vec3::new(1120.0, 2115.0, 90.0);
    let mut world = Vec::new();
    let mut rgb = Vec::new();
    let step = 0.3;
    let m = (140.0 / step) as i64;
    for i in 0..m {
        for j in 0..m {
            let (x, y) = (
                cam_world.x - 70.0 + i as f64 * step,
                cam_world.y - 70.0 + j as f64 * step,
            );
            world.push(Vec3::new(x, y, ground(x, y)));
            rgb.push(colour(x, y));
        }
    }
    // local frame: world = s Q local + t
    let (s, q, t) = (
        2.7,
        SO3::exp(&Vec3::new(0.3, -0.2, 1.9)).matrix(),
        Vec3::new(1050.0, 2040.0, 15.0),
    );
    let to_local = |p: &Vec3| q.transpose() * (p - t) / s;
    let down = SO3::exp(&Vec3::new(0.0, 0.0, 0.4)).matrix()
        * SO3::exp(&Vec3::new(std::f64::consts::PI + 0.03, -0.02, 0.0)).matrix();
    let k = Mat3::new(600.0, 0.0, 480.0, 0.0, 600.0, 360.0, 0.0, 0.0, 1.0);
    let model = LocalModel {
        frames: vec![0],
        c: vec![to_local(&cam_world)],
        r: vec![q.transpose() * down],
        k,
        image_size: (960, 720),
        sparse_xyz: Vec::new(),
    };
    let cloud = Cloud {
        xyz: world.iter().map(to_local).collect(),
        rgb,
    };
    // prior: 4 degrees of yaw and 5 m off, the true height above ground
    let prior_r = SO3::exp(&Vec3::new(0.0, 0.0, 4f64.to_radians())).matrix() * down;
    let prior = (
        prior_r,
        Vec2::new(cam_world.x + 4.0, cam_world.y - 3.0),
        cam_world.z - ground(cam_world.x, cam_world.y),
    );
    let mut roma = Roma::load(std::path::Path::new(&weights), device).unwrap();
    let ((fs, fr, ft), matches) =
        align_render(&model, &cloud, &dop, &prior, cam_world.z, &mut roma).unwrap();
    let c = fs * fr * model.c[0] + ft;
    let angle = SO3::from_matrix(&(fr * q.transpose()))
        .log()
        .norm()
        .to_degrees();
    eprintln!(
        "scale {fs:.4} (true {s}), camera error {:.3} m, rotation error {angle:.3} deg, {} of {} matches inliers",
        (c - cam_world).norm(),
        matches.inliers.iter().filter(|v| **v).count(),
        matches.xy.len()
    );
    assert!((fs / s - 1.0).abs() < 0.01);
    assert!((c - cam_world).norm() < 0.5);
    assert!(angle < 0.5);
}
