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

//! End-to-end estimator run on a rendered flight over textured terrain with
//! relief. The orthophoto matcher returns exact correspondences of the true
//! view, so the test exercises tracking, keyframing, map integration and the
//! window optimizer together without the network.

use std::sync::Arc;

use nalgebra::{Matrix3, Vector2, Vector3};
use rlx_orthoslam::image::Gray;
use rlx_orthoslam::lie::SO3;
use rlx_orthoslam::system::{FrameInput, MatchResult, System, SystemConfig};

type Mat3 = Matrix3<f64>;
type Vec3 = Vector3<f64>;
type Vec2 = Vector2<f64>;

const W: usize = 1280;
const H: usize = 720;

fn hash(ix: i64, iy: i64) -> f64 {
    let mut h = (ix.wrapping_mul(73_856_093) ^ iy.wrapping_mul(19_349_663)) as u64;
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    (h % 10_000) as f64 / 10_000.0
}

/// Value noise at cell size `s` (bilinear between random lattice values).
fn noise(x: f64, y: f64, s: f64, seed: i64) -> f64 {
    let (u, v) = (x / s, y / s);
    let (ix, iy) = (u.floor() as i64, v.floor() as i64);
    let (fx, fy) = (u - ix as f64, v - iy as f64);
    let g = |a: i64, b: i64| hash(a + seed * 7919, b - seed * 104_729);
    let top = g(ix, iy) * (1.0 - fx) + g(ix + 1, iy) * fx;
    let bot = g(ix, iy + 1) * (1.0 - fx) + g(ix + 1, iy + 1) * fx;
    top * (1.0 - fy) + bot * fy
}

fn texture(x: f64, y: f64) -> f64 {
    40.0 + 120.0 * noise(x, y, 1.3, 1) + 60.0 * noise(x, y, 4.0, 2) + 30.0 * noise(x, y, 0.8, 3)
}

/// Terrain height above the datum (the first camera is at 0, ground below).
fn height(x: f64, y: f64) -> f64 {
    -60.0 + 4.0 * (x / 23.0).sin() + 3.0 * (y / 17.0).cos()
}

/// Ray-terrain intersection by fixed-point iteration on the height.
fn intersect(c: &Vec3, d: &Vec3) -> Vec3 {
    let mut z = -60.0;
    let mut p = *c;
    for _ in 0..8 {
        let t = (z - c.z) / d.z;
        p = c + t * d;
        z = height(p.x, p.y);
    }
    p
}

fn k_full() -> Mat3 {
    Mat3::new(1000.0, 0.0, 639.5, 0.0, 1000.0, 359.5, 0.0, 0.0, 1.0)
}

fn true_pose(i: usize) -> (Mat3, Vec3) {
    pose_at(i as f64)
}

fn pose_at(t: f64) -> (Mat3, Vec3) {
    pose_at_p(t, false)
}

/// Pose at continuous frame time `t` (frames at 10 Hz): a constant-velocity
/// flight, or (`accel`) one that speeds up along the track and weaves.
fn pose_at_p(t: f64, accel: bool) -> (Mat3, Vec3) {
    let down = Mat3::new(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0);
    let r = SO3::exp(&Vec3::new(0.03 * (t * 0.1).sin(), 0.02, 0.4 + 0.004 * t)).matrix() * down;
    let c = if accel {
        Vec3::new(
            1000.0 + 1.0 * t + 0.01 * t * t,
            500.0 + 0.4 * t + 6.0 * (0.1 * t).sin(),
            0.15 * (t * 0.05).sin(),
        )
    } else {
        Vec3::new(1000.0 + 1.6 * t, 500.0 + 0.4 * t, 0.15 * (t * 0.05).sin())
    };
    (r, c)
}

fn imu_between(t0: f64, t1: f64) -> Vec<rlx_orthoslam::imu::ImuData> {
    imu_between_p(t0, t1, false)
}

/// Noise-free 200 Hz IMU (body = camera) in `(t0, t1]` seconds.
fn imu_between_p(t0: f64, t1: f64, accel: bool) -> Vec<rlx_orthoslam::imu::ImuData> {
    let g = Vec3::new(0.0, 0.0, -9.81);
    let h = 1e-4;
    let mut out = Vec::new();
    let mut k = (t0 * 200.0).floor() as i64 + 1;
    while k as f64 / 200.0 <= t1 + 1e-12 {
        let ts = k as f64 / 200.0;
        let f = |t: f64| pose_at_p(t * 10.0, accel);
        let (r0, c0) = f(ts - h);
        let (r1, c1) = f(ts);
        let (r2, c2) = f(ts + h);
        let w = 0.5
            * (SO3::from_matrix(&(r0.transpose() * r1)).log()
                + SO3::from_matrix(&(r1.transpose() * r2)).log())
            / h;
        let a = (c2 - 2.0 * c1 + c0) / (h * h);
        out.push(rlx_orthoslam::imu::ImuData {
            t_ns: (ts * 1e9).round() as i64,
            gyro: w,
            accel: r1.transpose() * (a - g),
        });
        k += 1;
    }
    out
}

fn render(i: usize) -> Gray {
    render_p(i, false)
}

/// Renders the view of pose `i` at tracking resolution (scale 0.5).
fn render_p(i: usize, accel: bool) -> Gray {
    let (r, c) = pose_at_p(i as f64, accel);
    let s = 0.5;
    let (w, h) = (W / 2, H / 2);
    let k = k_full();
    let mut ks = k;
    ks[(0, 0)] *= s;
    ks[(1, 1)] *= s;
    ks[(0, 2)] = (k[(0, 2)] + 0.5) * s - 0.5;
    ks[(1, 2)] = (k[(1, 2)] + 0.5) * s - 0.5;
    let kinv = ks.try_inverse().unwrap();
    let mut data = vec![0u8; w * h];
    // 3 x 3 supersampling against aliasing between views.
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for sy in 0..3 {
                for sx in 0..3 {
                    let (u, v) = (
                        x as f64 + (sx as f64 - 1.0) / 3.0,
                        y as f64 + (sy as f64 - 1.0) / 3.0,
                    );
                    let d = r * (kinv * Vec3::new(u, v, 1.0));
                    let p = intersect(&c, &d);
                    acc += texture(p.x, p.y);
                }
            }
            data[y * w + x] = (acc / 9.0).clamp(0.0, 255.0) as u8;
        }
    }
    Gray::new(w, h, data)
}

/// Exact orthophoto correspondences of the true view of `frame`: points of a
/// fixed world lattice (2 m) on the terrain, projected into the image.
fn true_matches(frame: i64) -> MatchResult {
    true_matches_p(frame, false)
}

fn true_matches_p(frame: i64, accel: bool) -> MatchResult {
    let (r, c) = pose_at_p(frame as f64, accel);
    let k = k_full();
    let mut x = Vec::new();
    let mut xy = Vec::new();
    let (x0, y0) = ((c.x / 2.0).round() as i64, (c.y / 2.0).round() as i64);
    for gy in -40..=40 {
        for gx in -40..=40 {
            let (px, py) = (2.0 * (x0 + gx) as f64, 2.0 * (y0 + gy) as f64);
            let p = Vec3::new(px, py, height(px, py));
            let pc = r.transpose() * (p - c);
            if pc.z <= 0.0 {
                continue;
            }
            let uv = k * pc;
            let u = Vec2::new(uv.x / uv.z, uv.y / uv.z);
            if u.x > 4.0 && u.y > 4.0 && u.x < W as f64 - 5.0 && u.y < H as f64 - 5.0 {
                x.push(u);
                xy.push(p.xy());
            }
        }
    }
    MatchResult {
        id: 0,
        ok: true,
        x,
        xy,
        ..Default::default()
    }
}

fn run_flight(inertial: bool) {
    let frames = 60;
    let images: Vec<Arc<Gray>> = (0..frames).map(|i| Arc::new(render(i))).collect();
    let mut cfg = SystemConfig {
        kf_min_map_tracks: 150,
        inertial,
        ..SystemConfig::default()
    };
    cfg.backend.gyro_noise = 1e-3;
    cfg.backend.accel_noise = 1e-2;
    let mut sys = System::new(k_full(), cfg);
    sys.set_matcher(Box::new(|req| {
        let mut m = true_matches(req.frame);
        m.id = req.id;
        m
    }));
    let input = |i: usize| FrameInput {
        frame: i as i64,
        timestamp: i as f64 / 10.0,
        gray: (*images[i]).clone(),
        attitude: None,
        gyro_attitude: None,
        altitude: None,
        imu: if inertial && i > 0 {
            imu_between((i - 1) as f64 / 10.0, i as f64 / 10.0)
        } else {
            Vec::new()
        },
    };
    assert!(sys.initialize(&input(0), &true_matches(0), None, 0.0));
    let mut n_kf = 0;
    for i in 1..frames {
        let out = sys.process(&input(i));
        n_kf += usize::from(out.keyframe);
        assert!(out.n_tracked > 40, "frame {i}: {} tracks", out.n_tracked);
    }
    sys.flush_matches();
    assert!(n_kf >= 2, "{n_kf} keyframes");
    let poses = sys.frame_poses();
    let mut worst: f64 = 0.0;
    for p in &poses {
        let (r, c) = true_pose(p.frame as usize);
        let e = (p.c_causal.xy() - c.xy()).norm();
        worst = worst.max(e);
        let rot = SO3::from_matrix(&(p.r_causal * r.transpose()))
            .log()
            .norm()
            .to_degrees();
        assert!(rot < 0.2, "frame {}: rotation error {rot} deg", p.frame);
        assert!(
            (p.c - c).norm() < 0.2,
            "frame {}: refined error {}",
            p.frame,
            (p.c - c).norm()
        );
    }
    assert!(worst < 0.2, "worst causal horizontal error {worst} m");
}

#[test]
fn tracks_a_rendered_flight() {
    run_flight(false);
}

#[test]
fn tracks_a_rendered_flight_inertial() {
    run_flight(true);
}

#[test]
fn tracker_on_rendered_views() {
    use rlx_orthoslam::tracker::{
        FlowConfig, FlowTrack, Mat2f, TrackingImage, Vec2f, track_patches,
    };
    let s = 0.5;
    let to_tr = |p: &Vec2| {
        Vec2f::new(
            ((p.x + 0.5) * s - 0.5) as f32,
            ((p.y + 0.5) * s - 0.5) as f32,
        )
    };
    let src = TrackingImage::new(render(0), 5);
    let m0 = true_matches(0);
    for k in [1usize, 3, 6] {
        let dst = TrackingImage::new(render(k), 5);
        let (r, c) = true_pose(k);
        let kk = k_full();
        let mut tracks = Vec::new();
        for (x, xy) in m0.x.iter().zip(&m0.xy) {
            let p = Vec3::new(xy.x, xy.y, height(xy.x, xy.y));
            let pc = r.transpose() * (p - c);
            let uv = kk * pc;
            let u = Vec2::new(uv.x / uv.z, uv.y / uv.z);
            if u.x < 20.0 || u.y < 20.0 || u.x > W as f64 - 20.0 || u.y > H as f64 - 20.0 {
                continue;
            }
            let q = to_tr(x);
            if !src.textured(&q, 0.5) {
                continue;
            }
            tracks.push(FlowTrack::new(q, to_tr(&u), Mat2f::identity()));
        }
        track_patches(&src, &dst, &mut tracks, FlowConfig::default());
        let ok = tracks.iter().filter(|t| t.ok).count();
        let good = tracks
            .iter()
            .filter(|t| t.ok && (t.dst - t.guess).norm() < 0.5 && t.zncc > 0.95)
            .count();
        // Views with large overlap track nearly every textured point.
        if k <= 6 {
            assert!(
                good * 10 >= tracks.len() * 8,
                "k {k}: {good} of {} ({ok} flow ok)",
                tracks.len()
            );
        }
    }
}

fn inertial_config() -> SystemConfig {
    let mut cfg = SystemConfig {
        kf_min_map_tracks: 150,
        inertial: true,
        ..SystemConfig::default()
    };
    cfg.backend.gyro_noise = 1e-3;
    cfg.backend.accel_noise = 1e-2;
    cfg
}

fn inertial_input(images: &[Arc<Gray>], i: usize, attitude: Option<Mat3>) -> FrameInput {
    FrameInput {
        frame: i as i64,
        timestamp: i as f64 / 10.0,
        gray: (*images[i]).clone(),
        attitude,
        gyro_attitude: None,
        altitude: None,
        imu: if i > 0 {
            imu_between((i - 1) as f64 / 10.0, i as f64 / 10.0)
        } else {
            Vec::new()
        },
    }
}

/// Keyframe map requests answered by a worker thread while the frames keep
/// coming, and the window solved on background snapshots (`--async`).
#[test]
fn tracks_a_rendered_flight_with_background_matching_and_ba() {
    let frames = 60;
    let images: Vec<Arc<Gray>> = (0..frames).map(|i| Arc::new(render(i))).collect();
    let cfg = SystemConfig {
        dop_latency_frames: 0,
        ..inertial_config()
    };
    let mut sys = System::new(k_full(), cfg);
    sys.set_matcher(Box::new(|req| {
        let mut m = true_matches(req.frame);
        m.id = req.id;
        m
    }));
    assert!(sys.initialize(
        &inertial_input(&images, 0, None),
        &true_matches(0),
        None,
        0.0
    ));
    let queue = sys.result_queue();
    let (tx, rx) = std::sync::mpsc::channel::<rlx_orthoslam::system::MatchRequest>();
    let worker = std::thread::spawn(move || {
        for req in rx {
            std::thread::sleep(std::time::Duration::from_millis(30));
            let mut m = true_matches(req.frame);
            m.id = req.id;
            queue.push(m);
        }
    });
    sys.set_match_submitter(Box::new(move |req| tx.send(req.clone()).unwrap()))
        .unwrap();
    sys.start_background_ba().unwrap();
    for i in 1..frames {
        let out = sys.process(&inertial_input(&images, i, None));
        assert!(out.n_tracked > 40, "frame {i}: {} tracks", out.n_tracked);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    sys.finish_background_ba();
    // the submitter owns the sender: dropping it ends the worker
    let mut done = false;
    for _ in 0..200 {
        if sys.finish_background_matching().is_ok() {
            done = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(done, "background matches did not come back");
    sys.finish_background_ba();
    assert!(
        sys.background_revision() > 0,
        "no background solve was committed"
    );
    let mut worst: f64 = 0.0;
    for p in sys.frame_poses() {
        let (r, c) = true_pose(p.frame as usize);
        worst = worst.max((p.c_causal.xy() - c.xy()).norm());
        let rot = SO3::from_matrix(&(p.r_causal * r.transpose()))
            .log()
            .norm()
            .to_degrees();
        assert!(rot < 0.3, "frame {}: rotation error {rot} deg", p.frame);
        assert!(
            (p.c - c).norm() < 0.3,
            "frame {}: refined error {}",
            p.frame,
            (p.c - c).norm()
        );
    }
    eprintln!(
        "background: {} solves committed, worst causal horizontal error {worst:.3} m",
        sys.background_revision()
    );
    assert!(worst < 0.3, "worst causal horizontal error {worst} m");
    drop(sys);
    worker.join().unwrap();
}

/// Prior-free start: VIO from the measured vertical with an arbitrary
/// heading, velocity bootstrap, then map candidates until two agree on the
/// alignment; afterwards the trajectory is in the map frame.
#[test]
fn delayed_start_aligns_a_rendered_flight() {
    let frames = 70;
    let images: Vec<Arc<Gray>> = (0..frames).map(|i| Arc::new(render_p(i, true))).collect();
    // VIO runs on free tracks alone until the alignment: a denser detector grid
    let mut cfg = inertial_config();
    cfg.baro_sig = 0.5;
    // a re-acquired, mismatched free track would bias the bootstrap solve
    cfg.zncc_min_free = 0.98;
    cfg.detect.grid_size = 20;
    cfg.free_max_new = 400;
    let mut sys = System::new(k_full(), cfg);
    sys.set_matcher(Box::new(|req| {
        let mut m = true_matches_p(req.frame, true);
        m.id = req.id;
        m
    }));
    // the measured vertical with a heading 50 degrees off
    let (r0, c0) = pose_at_p(0.0, true);
    let att = SO3::exp(&Vec3::new(0.0, 0.0, 50f64.to_radians())).matrix() * r0;
    let input = |i: usize, attitude| {
        let mut f = inertial_input(&images, i, attitude);
        f.imu = if i > 0 {
            imu_between_p((i - 1) as f64 / 10.0, i as f64 / 10.0, true)
        } else {
            Vec::new()
        };
        f.altitude = Some(pose_at_p(i as f64, true).1.z - c0.z);
        f
    };
    assert!(sys.initialize_vio(&input(0, Some(att))));
    for i in 1..frames {
        let out = sys.process(&input(i, None));
        assert!(out.n_tracked > 20, "frame {i}: {} tracks", out.n_tracked);
    }
    sys.flush_matches();
    assert!(sys.map_aligned(), "no alignment was accepted");
    let align = sys.align_frame();
    assert!(align > 0 && align < 50, "aligned at frame {align}");
    let mut worst: f64 = 0.0;
    for p in sys.frame_poses().iter().filter(|p| p.frame >= align) {
        let (r, c) = pose_at_p(p.frame as f64, true);
        worst = worst.max((p.c_causal.xy() - c.xy()).norm());
        let rot = SO3::from_matrix(&(p.r_causal * r.transpose()))
            .log()
            .norm()
            .to_degrees();
        assert!(rot < 0.5, "frame {}: rotation error {rot} deg", p.frame);
    }
    eprintln!("aligned at frame {align}; worst causal horizontal error since {worst:.3} m");
    assert!(
        worst < 0.5,
        "worst causal horizontal error after alignment {worst} m"
    );
}

/// The worker-thread mode (`startAsync`): frames pushed by the caller, map
/// requests served by the caller, outputs popped.
#[test]
fn tracks_a_rendered_flight_in_the_worker_thread() {
    use std::time::Duration;
    let frames = 60;
    let images: Vec<Arc<Gray>> = (0..frames).map(|i| Arc::new(render(i))).collect();
    let mut sys = System::new(k_full(), inertial_config());
    assert!(sys.initialize(
        &inertial_input(&images, 0, None),
        &true_matches(0),
        None,
        0.0
    ));
    let worker = sys.start_async(2);
    let mut outputs = Vec::new();
    let mut served = 0;
    let mut serve = |w: &rlx_orthoslam::system_async::AsyncSystem| {
        while let Some(req) = w.next_request(Duration::from_millis(1)) {
            let mut m = true_matches(req.frame);
            m.id = req.id;
            w.add_result(m);
            served += 1;
        }
    };
    for i in 1..frames {
        // the caller waits for every output, so no frame is dropped
        assert!(worker.push_frame(inertial_input(&images, i, None)));
        loop {
            serve(&worker);
            match worker.pop_output(Duration::from_millis(5)) {
                Some(o) => {
                    outputs.push(o);
                    break;
                }
                None => continue,
            }
        }
    }
    serve(&worker);
    assert_eq!(worker.dropped_frames(), 0);
    let mut sys = worker.finish();
    sys.flush_matches();
    assert_eq!(outputs.len(), frames - 1);
    assert!(served >= 2, "{served} map requests served");
    let mut worst: f64 = 0.0;
    for p in sys.frame_poses() {
        let (_, c) = true_pose(p.frame as usize);
        worst = worst.max((p.c_causal.xy() - c.xy()).norm());
    }
    eprintln!("worker thread: {served} map requests, worst causal horizontal error {worst:.3} m");
    assert!(worst < 0.3, "{worst}");
}
