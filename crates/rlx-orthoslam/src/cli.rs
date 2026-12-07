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

//! `rlx-orthoslam`: localize and map a calibrated drone video against an
//! orthophoto (`scripts/inference/run.py`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail, ensure};
use rand::SeedableRng;
use rlx_cli::{parse_standard_device, req};
use serde_json::Value;

use crate::dji::{ALTITUDE_TOPIC, IMU_TOPIC, RawImu, read_camera_times, sensor_stream};
use crate::flexglue::FlexGlue;
use crate::lie::{Mat3, SO3, Vec2, Vec3};
use crate::pipeline::{
    Frames, MapConstraints, MapMatcher, Mode, RunOptions, Start, check_interval,
    retrieved_with_surface, run, run_delayed,
};
use crate::rectify::Rectifier;
use crate::retrieval::{DopInitConfig, DopLocalizer};
use crate::romav2::{RomaV2, Setting};
use crate::scene::{FrameSource, Orthophoto, Scene, SensorStream, camera_matrix};
use crate::surface::{GridSurface, Surface};
use crate::video::video_info;
use crate::visualization::export_visualizations;

const HELP: &str = "\
rlx-orthoslam — localize and map a calibrated drone video against an orthophoto

USAGE:
  rlx-orthoslam SCENE_DIR --output DIR [START] [OPTIONS]
  rlx-orthoslam (--video FILE | --images DIR) --intrinsics camera.json --dop map.tif
                (--sensors sensors.npz | (--dji-bag FILE | --imu-csv FILE) --imu-calibration FILE
                 (--camera-times FILE | --video-start-time T) [--dji-srt FILE])
                --output DIR [START] [OPTIONS]

START (one of):
  --first-pose FILE          known first rotation R, camera center C and agl (JSON)
  --prior FILE               coarse start: R, xy, agl (JSON); [--prior-tilt] uses its tilt
  --xy X Y --heading DEG --agl M
                             coarse east/north, camera +x heading from east (ccw), height above ground
  --agl-range LO HI          no prior: orthophoto retrieval over this height range
    --retrieval-strategy S   first-frame (default) or delayed (VIO, then aligned keyframe searches)
    --index DIR              cache of the orthophoto index (default OUTPUT/dop_index)

VIDEO AND MAPS:
  --rectification FILE       lens rectification JSON (raw_K, raw_distortion, rectified_K)
  --dop-bounds L B R T --dop-gsd G   georeferencing of a non-GeoTIFF orthophoto
  --dsm FILE                 surface model (GeoTIFF or prepared NPZ) in --camera-elevation's reference
  --camera-elevation M       first camera elevation in the surface model's height reference

SENSORS:
  --imu-topic T --altitude-topic T   DJI bag topics (defaults /dji_osdk_ros/imu, /dji_osdk_ros/gps_position)
  --subtitle-offset S        seconds into the subtitle timeline where the video starts
  --altitude-sigma M         barometric altitude prior (default 0.5; 0 = off)

RUN:
  --async                    live replay at the camera rate (frame drops, background matching and BA)
  --start N --end N          frame interval (end exclusive)
  --weights FILE             FlexGlue checkpoint (alias --checkpoint; default ~/.cache/rlx-orthoslam/flexglue.pth)
  --dinov2 FILE --romav2 FILE   retrieval checkpoints (defaults in ~/.cache/rlx-orthoslam)
  --device NAME              cpu (default), metal, mlx, cuda, rocm, gpu, vulkan
  --size N                   FlexGlue descriptor input (default 640)
  --no-imu                   vision and attitude priors only
  --map-constraints K        joint (default), pose, landmarks or startup
  --seed N                   random seed (default 0)
  --quiet                    no per-frame progress
";

fn read_json(p: &Path) -> Result<Value> {
    Ok(serde_json::from_str(
        &std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?,
    )?)
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .into_iter()
        .flatten()
        .flat_map(|x| match x {
            Value::Array(a) => a.iter().filter_map(Value::as_f64).collect(),
            _ => x.as_f64().into_iter().collect::<Vec<_>>(),
        })
        .collect()
}

/// `pose_fields`: a proper rotation, a finite center and a positive agl.
fn pose_fields(r: &Value, center: &[f64], agl: Option<f64>) -> Result<(Mat3, Vec2, f64)> {
    let rv = floats(r);
    let agl = agl.unwrap_or(f64::NAN);
    let ok = rv.len() == 9
        && center.len() == 2
        && center.iter().all(|v| v.is_finite())
        && agl.is_finite()
        && agl > 0.0;
    ensure!(
        ok,
        "invalid camera rotation, horizontal position, or crop height"
    );
    let r = Mat3::from_row_slice(&rv);
    ensure!(
        (r.transpose() * r - Mat3::identity()).abs().max() <= 1e-6
            && (r.determinant() - 1.0).abs() < 1e-8,
        "invalid camera rotation, horizontal position, or crop height"
    );
    Ok((r, Vec2::new(center[0], center[1]), agl))
}

fn default_weight(name: &str) -> PathBuf {
    rlx_ir::env::read_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default()
        .join(".cache/rlx-orthoslam")
        .join(name)
}

#[derive(Default)]
struct Args {
    scene: Option<PathBuf>,
    video: Option<PathBuf>,
    images: Option<PathBuf>,
    intrinsics: Option<PathBuf>,
    rectification: Option<PathBuf>,
    dop: Option<PathBuf>,
    dop_bounds: Option<[f64; 4]>,
    dop_gsd: Option<f64>,
    dsm: Option<PathBuf>,
    camera_elevation: Option<f64>,
    sensors: Option<PathBuf>,
    dji_bag: Option<PathBuf>,
    imu_csv: Option<PathBuf>,
    imu_calibration: Option<PathBuf>,
    camera_times: Option<PathBuf>,
    video_start_time: Option<f64>,
    dji_srt: Option<PathBuf>,
    subtitle_offset: f64,
    imu_topic: Option<String>,
    altitude_topic: Option<String>,
    first_pose: Option<PathBuf>,
    prior: Option<PathBuf>,
    xy: Option<Vec2>,
    agl_range: Option<(f64, f64)>,
    heading: Option<f64>,
    agl: Option<f64>,
    prior_tilt: bool,
    delayed: bool,
    index: Option<PathBuf>,
    output: Option<PathBuf>,
    weights: Option<PathBuf>,
    dinov2: Option<PathBuf>,
    romav2: Option<PathBuf>,
    start: Option<i64>,
    end: Option<i64>,
    device: String,
    size: usize,
    quiet: bool,
}

pub fn run_cli(args: &[String]) -> Result<()> {
    if let Some(r) = crate::tools::dispatch(args) {
        return r;
    }
    let mut a = Args {
        device: "cpu".into(),
        size: 640,
        ..Default::default()
    };
    let mut opt = RunOptions::default();
    let num = |s: String, flag: &str| -> Result<f64> {
        s.parse::<f64>().with_context(|| format!("{flag}: number"))
    };
    let mut i = 0;
    while i < args.len() {
        let f = args[i].as_str();
        let two = |i: &mut usize| -> Result<(f64, f64)> {
            let x = num(req(args, i)?, f)?;
            *i -= 1;
            Ok((x, num(req(args, i)?, f)?))
        };
        match f {
            "--video" => a.video = Some(req(args, &mut i)?.into()),
            "--images" => a.images = Some(req(args, &mut i)?.into()),
            "--intrinsics" => a.intrinsics = Some(req(args, &mut i)?.into()),
            "--rectification" => a.rectification = Some(req(args, &mut i)?.into()),
            "--dop" => a.dop = Some(req(args, &mut i)?.into()),
            "--dop-bounds" => {
                let mut b = [0.0; 4];
                for v in &mut b {
                    *v = num(req(args, &mut i)?, f)?;
                    i -= 1;
                }
                i += 1;
                a.dop_bounds = Some(b);
            }
            "--dop-gsd" => a.dop_gsd = Some(num(req(args, &mut i)?, f)?),
            "--dsm" => a.dsm = Some(req(args, &mut i)?.into()),
            "--camera-elevation" => a.camera_elevation = Some(num(req(args, &mut i)?, f)?),
            "--sensors" => a.sensors = Some(req(args, &mut i)?.into()),
            "--dji-bag" => a.dji_bag = Some(req(args, &mut i)?.into()),
            "--imu-csv" => a.imu_csv = Some(req(args, &mut i)?.into()),
            "--imu-calibration" => a.imu_calibration = Some(req(args, &mut i)?.into()),
            "--camera-times" => a.camera_times = Some(req(args, &mut i)?.into()),
            "--video-start-time" => a.video_start_time = Some(num(req(args, &mut i)?, f)?),
            "--dji-srt" => a.dji_srt = Some(req(args, &mut i)?.into()),
            "--subtitle-offset" => a.subtitle_offset = num(req(args, &mut i)?, f)?,
            "--imu-topic" => a.imu_topic = Some(req(args, &mut i)?),
            "--altitude-topic" => a.altitude_topic = Some(req(args, &mut i)?),
            "--altitude-sigma" => opt.altitude_sigma = num(req(args, &mut i)?, f)?,
            "--first-pose" => a.first_pose = Some(req(args, &mut i)?.into()),
            "--prior" => a.prior = Some(req(args, &mut i)?.into()),
            "--xy" => a.xy = Some(two(&mut i).map(|(x, y)| Vec2::new(x, y))?),
            "--agl-range" => a.agl_range = Some(two(&mut i)?),
            "--heading" => a.heading = Some(num(req(args, &mut i)?, f)?),
            "--agl" => a.agl = Some(num(req(args, &mut i)?, f)?),
            "--retrieval-strategy" => {
                a.delayed = match req(args, &mut i)?.as_str() {
                    "first-frame" => false,
                    "delayed" => true,
                    o => bail!("--retrieval-strategy: first-frame|delayed (got {o})"),
                }
            }
            "--index" => a.index = Some(req(args, &mut i)?.into()),
            "--output" => a.output = Some(req(args, &mut i)?.into()),
            "--weights" | "--checkpoint" => a.weights = Some(req(args, &mut i)?.into()),
            "--dinov2" => a.dinov2 = Some(req(args, &mut i)?.into()),
            "--romav2" => a.romav2 = Some(req(args, &mut i)?.into()),
            "--start" => a.start = Some(req(args, &mut i)?.parse().context("--start")?),
            "--end" => a.end = Some(req(args, &mut i)?.parse().context("--end")?),
            "--device" => a.device = req(args, &mut i)?,
            "--size" => a.size = req(args, &mut i)?.parse().context("--size")?,
            "--map-constraints" => {
                opt.map_constraints = match req(args, &mut i)?.as_str() {
                    "joint" => MapConstraints::Joint,
                    "pose" => MapConstraints::Pose,
                    "landmarks" => MapConstraints::Landmarks,
                    "startup" => MapConstraints::Startup,
                    o => bail!("--map-constraints: joint|pose|landmarks|startup (got {o})"),
                }
            }
            "--seed" => opt.seed = req(args, &mut i)?.parse().context("--seed")?,
            "--prior-tilt" | "--async" | "--no-imu" | "--quiet" => {
                match f {
                    "--prior-tilt" => a.prior_tilt = true,
                    "--async" => opt.mode = Mode::Async,
                    "--no-imu" => opt.use_imu = false,
                    _ => a.quiet = true,
                }
                i += 1;
            }
            "--help" | "-h" => {
                print!("{HELP}\n{}", crate::tools::SUBCOMMANDS);
                return Ok(());
            }
            s if !s.starts_with("--") && a.scene.is_none() => {
                a.scene = Some(s.into());
                i += 1;
            }
            other => bail!("unknown argument: {other} (see --help)"),
        }
    }
    execute(a, opt)
}

fn execute(a: Args, mut opt: RunOptions) -> Result<()> {
    let output = a
        .output
        .clone()
        .ok_or_else(|| anyhow!("--output DIR is required"))?;
    let device = parse_standard_device("orthoslam", &a.device)?;
    // argument rules of run.py
    ensure!(
        !a.prior_tilt || a.prior.is_some(),
        "--prior-tilt requires --prior"
    );
    if a.xy.is_some() {
        ensure!(
            a.heading.is_some() && a.agl.is_some_and(|v| v.is_finite() && v > 0.0),
            "--xy requires both --heading and a positive --agl"
        );
    } else {
        ensure!(
            a.heading.is_none() && a.agl.is_none(),
            "--heading and --agl require --xy"
        );
    }
    let starts = [
        a.first_pose.is_some(),
        a.prior.is_some(),
        a.xy.is_some(),
        a.agl_range.is_some(),
    ];
    ensure!(
        starts.iter().any(|v| *v),
        "supply --first-pose, a coarse prior, or --agl-range for retrieval"
    );
    ensure!(
        starts.iter().filter(|v| **v).count() == 1,
        "the start options are mutually exclusive"
    );
    if let Some((lo, hi)) = a.agl_range {
        ensure!(
            lo.is_finite() && hi.is_finite() && 0.0 < lo && lo < hi,
            "supply an increasing, positive height range for retrieval"
        );
    }
    ensure!(
        !a.delayed || (a.agl_range.is_some() && a.dsm.is_none() && opt.mode == Mode::Sync),
        "delayed startup uses synchronous orthophoto-only retrieval with --agl-range"
    );
    ensure!(
        a.index.is_none() || a.agl_range.is_some(),
        "--index is for map retrieval"
    );
    ensure!(
        opt.altitude_sigma.is_finite() && opt.altitude_sigma >= 0.0,
        "altitude sigma must be nonnegative"
    );
    ensure!(
        a.dji_bag.is_none() || a.imu_csv.is_none(),
        "--dji-bag and --imu-csv are alternatives"
    );
    ensure!(
        a.camera_times.is_none() || a.video_start_time.is_none(),
        "--camera-times and --video-start-time are alternatives"
    );

    // ---- inputs (open_scene)
    let raw_sensors = a.dji_bag.is_some() || a.imu_csv.is_some();
    let retrieval = a.agl_range.is_some();
    let (k, cam_size, ortho, mut frames, stream, has_altitude) = if let Some(root) = &a.scene {
        ensure!(
            a.video.is_none()
                && a.images.is_none()
                && a.dop.is_none()
                && a.intrinsics.is_none()
                && !raw_sensors
                && a.dji_srt.is_none()
                && a.imu_calibration.is_none()
                && a.camera_times.is_none()
                && a.video_start_time.is_none(),
            "use a prepared scene folder or supply the individual video and map files"
        );
        let s = Scene::open(root)?;
        let stream = SensorStream::load(
            &a.sensors
                .clone()
                .unwrap_or_else(|| root.join("sensors.npz")),
        )?;
        let ortho = s.orthophoto_kind(if retrieval { "any" } else { "true" }, None)?;
        // numbered images, else the scene's video
        let frames = match s.frames() {
            Ok(f) => Frames::numbered(f),
            Err(_) if root.join("video.mp4").is_file() => Frames::video(&root.join("video.mp4"))?,
            Err(e) => return Err(e),
        };
        (s.k, s.size, ortho, frames, stream, true)
    } else {
        let (Some(intr), Some(dop)) = (&a.intrinsics, &a.dop) else {
            bail!("direct input requires --video (or --images), --intrinsics, and --dop");
        };
        ensure!(
            a.video.is_some() != a.images.is_some(),
            "direct input requires one of --video and --images"
        );
        let spec = read_json(intr)?;
        let (k, mut size) = camera_matrix(&spec)?;
        ensure!(
            k.iter().all(|v| v.is_finite()) && k[(0, 0)] > 0.0 && k[(1, 1)] > 0.0,
            "camera intrinsics must have positive focal lengths"
        );
        let frames = match (&a.video, &a.images) {
            (Some(v), _) => {
                let info = video_info(v)?;
                let s = (
                    if size.0 > 0 { size.0 } else { info.size.0 },
                    if size.1 > 0 { size.1 } else { info.size.1 },
                );
                ensure!(
                    s == info.size,
                    "video dimensions differ from the camera intrinsics"
                );
                size = s;
                Frames::video(v)?
            }
            (_, Some(dir)) => Frames::numbered(FrameSource::new(dir, None)?),
            _ => unreachable!(),
        };
        let ortho = match (a.dop_bounds, a.dop_gsd) {
            (Some(b), Some(g)) => Orthophoto::from_image(dop, b, g)?,
            (None, None) => Orthophoto::from_geotiff(dop)?,
            _ => bail!("--dop-bounds and --dop-gsd go together"),
        };
        let (stream, has_alt) = if let Some(p) = &a.sensors {
            ensure!(
                a.dji_srt.is_none()
                    && a.imu_calibration.is_none()
                    && a.camera_times.is_none()
                    && a.video_start_time.is_none(),
                "a prepared sensor file already supplies its camera clock and calibration"
            );
            (SensorStream::load(p)?, true)
        } else {
            let Some(calib) = &a.imu_calibration else {
                bail!("supply --sensors or DJI/CSV IMU data with --imu-calibration");
            };
            ensure!(
                raw_sensors,
                "supply --sensors or DJI/CSV IMU data with --imu-calibration"
            );
            let video = a
                .video
                .as_ref()
                .ok_or_else(|| anyhow!("raw sensor inputs need --video for the camera clock"))?;
            let info = video_info(video)?;
            let times: Vec<f64> = if let Some(ct) = &a.camera_times {
                let (fr, t) = read_camera_times(ct)?;
                ensure!(
                    fr.len() == info.count && fr.iter().enumerate().all(|(i, f)| *f == i as i64),
                    "camera times must have one timestamp for each video frame, starting at zero"
                );
                t
            } else if let Some(t0) = a.video_start_time {
                (0..info.count).map(|i| t0 + i as f64 / info.fps).collect()
            } else {
                bail!("supply synchronized --camera-times or --video-start-time");
            };
            let imu_topic = a.imu_topic.as_deref().unwrap_or(IMU_TOPIC);
            let altitude_topic = a.altitude_topic.as_deref().unwrap_or(ALTITUDE_TOPIC);
            let src = match (&a.dji_bag, &a.imu_csv) {
                (Some(b), _) => RawImu::Bag {
                    path: b,
                    imu_topic,
                    altitude_topic,
                },
                (_, Some(c)) => RawImu::Csv(c),
                _ => unreachable!(),
            };
            let (stream, source) =
                sensor_stream(&times, calib, src, a.dji_srt.as_deref(), a.subtitle_offset)?;
            (stream, source.is_some())
        };
        (k, size, ortho, frames, stream, has_alt)
    };
    if !has_altitude && opt.altitude_sigma > 0.0 {
        eprintln!("No synchronized altitude readings were available. Using camera and IMU.");
        opt.altitude_sigma = 0.0;
    }
    let rect = a.rectification.clone().or_else(|| {
        a.scene
            .as_ref()
            .map(|r| r.join("rectification.json"))
            .filter(|p| p.is_file())
    });
    let first = a.start.unwrap_or(stream.frames[0]);
    let last = a.end.unwrap_or(*stream.frames.last().unwrap() + 1);
    check_interval(&stream, first, last, frames.video_count())?;
    let cam_size = if cam_size.0 > 0 && cam_size.1 > 0 {
        cam_size
    } else {
        let f = frames.frame(first)?;
        (f.w, f.h)
    };
    if let Some(r) = rect {
        frames = frames.with_rectifier(Rectifier::load(&r, &k, cam_size)?);
    }

    // ---- start
    let mut elevation = a.camera_elevation;
    let mut initial_tilt = None;
    let start = if let Some(p) = &a.first_pose {
        let j = read_json(p)?;
        let c = floats(&j["C"]);
        ensure!(
            c.len() == 3 && c.iter().all(|v| v.is_finite()),
            "the known camera center C must have three finite coordinates"
        );
        let (r, xy, agl) = pose_fields(&j["R"], &c[..2], j["agl"].as_f64())?;
        if let Some(e) = elevation {
            ensure!(
                (e - c[2]).abs() <= 1e-8 * e.abs().max(1.0),
                "--camera-elevation and the known first-frame elevation disagree"
            );
        }
        elevation = Some(c[2]);
        initial_tilt = Some(r);
        Some(Start::Known {
            r,
            c: Vec3::new(xy.x, xy.y, 0.0),
            agl,
        })
    } else if let Some(p) = &a.prior {
        let j = read_json(p)?;
        let (r, xy, agl) = pose_fields(&j["R"], &floats(&j["xy"]), j["agl"].as_f64())?;
        if a.prior_tilt {
            initial_tilt = Some(r);
        }
        Some(Start::Prior { r, xy, agl })
    } else if let Some(xy) = a.xy {
        // heading is the angle of camera +x from world +x, counterclockwise
        let tilt = stream.gravity_attitude(first)?;
        let yaw = tilt[(1, 0)].atan2(tilt[(0, 0)]);
        Some(Start::Prior {
            r: SO3::exp(&Vec3::new(0.0, 0.0, a.heading.unwrap().to_radians() - yaw)).matrix()
                * tilt,
            xy,
            agl: a.agl.unwrap(),
        })
    } else {
        None
    };
    ensure!(
        a.dsm.is_none() || elevation.is_some_and(f64::is_finite),
        "a DSM needs --camera-elevation or a known first pose in its height reference"
    );
    ensure!(
        a.camera_elevation.is_none()
            || (a.camera_elevation.unwrap().is_finite()
                && (a.dsm.is_some() || a.first_pose.is_some())),
        "--camera-elevation requires a DSM or known first pose"
    );
    let surface = a
        .dsm
        .as_ref()
        .map(|p| GridSurface::load(p).map(|g| Arc::new(Surface::clean(g))))
        .transpose()?;

    // ---- models
    let weights = a
        .weights
        .clone()
        .unwrap_or_else(|| default_weight("flexglue.pth"));
    ensure!(
        weights.is_file(),
        "FlexGlue weights not found at {} (--weights)",
        weights.display()
    );
    eprintln!(
        "rlx-orthoslam: compiling FlexGlue ({0}x{0}) on {device:?}",
        a.size
    );
    let ortho = Arc::new(ortho);
    let matcher = std::sync::Arc::new(std::sync::Mutex::new(MapMatcher {
        model: FlexGlue::load(&weights, a.size, device)?,
        ortho: ortho.clone(),
        k,
        size: cam_size,
        options: opt.match_options,
        rng: rand::rngs::StdRng::seed_from_u64(opt.seed),
        surface: surface.clone().zip(elevation),
        durations_s: Vec::new(),
    }));
    let quiet = a.quiet;
    let progress = |f: i64, out: &crate::system::FrameOutput| {
        if !quiet {
            eprintln!(
                "frame {f:6}  tracks {:4} (map {:4})  {}{}{}  {:7.1} ms",
                out.n_tracked,
                out.n_map_tracked,
                if out.keyframe { "kf" } else { "  " },
                if out.relocalized {
                    if out.reloc_ok { " reloc" } else { " lost" }
                } else {
                    ""
                },
                if out.map_aligned { "" } else { " (unaligned)" },
                out.timing_ms.get("total").copied().unwrap_or(0.0)
            );
        }
    };

    let mut result = if let Some(range) = a.agl_range {
        let dinov2 = a
            .dinov2
            .clone()
            .unwrap_or_else(|| default_weight("dinov2_vitl14_pretrain.pth"));
        let romav2 = a
            .romav2
            .clone()
            .unwrap_or_else(|| default_weight("romav2.pt"));
        ensure!(
            dinov2.is_file(),
            "DINOv2 weights not found at {} (--dinov2)",
            dinov2.display()
        );
        ensure!(
            romav2.is_file(),
            "RoMa v2 weights not found at {} (--romav2)",
            romav2.display()
        );
        let cfg = DopInitConfig {
            agl_range_m: range,
            ..Default::default()
        };
        let index = a.index.clone().unwrap_or_else(|| output.join("dop_index"));
        eprintln!("rlx-orthoslam: compiling DINOv2 ViT-L/14 and RoMa v2 on {device:?}");
        let mut localizer =
            DopLocalizer::new(ortho.clone(), k, cam_size, cfg, &dinov2, &index, device)?;
        let mut log = |s: &str| eprintln!("rlx-orthoslam: {s}");
        localizer.build(&mut log)?;
        let mut roma = RomaV2::load(&romav2, Setting::Turbo, device)?;
        if a.delayed {
            run_delayed(
                &stream,
                &frames,
                matcher,
                localizer,
                roma,
                first..last,
                &opt,
                progress,
            )?
        } else {
            let image = frames.frame(first)?;
            let mut fp =
                crate::startup::estimate_first_pose(&mut localizer, &mut roma, &image, &mut log)?;
            if let (Some(s), Some(e)) = (&surface, elevation) {
                fp = retrieved_with_surface(fp, s, e)?;
            }
            eprintln!(
                "rlx-orthoslam: first pose from retrieval at ({:.1}, {:.1}) with {} matches",
                fp.cxy.x,
                fp.cxy.y,
                fp.x.len()
            );
            drop((localizer, roma));
            run(
                &stream,
                &frames,
                matcher,
                first..last,
                Start::Retrieved(fp),
                None,
                &opt,
                progress,
            )?
        }
    } else {
        run(
            &stream,
            &frames,
            matcher,
            first..last,
            start.unwrap(),
            initial_tilt,
            &opt,
            progress,
        )?
    };
    if let Some(e) = elevation {
        result.offset_heights(e);
    }
    result.save(&output)?;
    export_visualizations(&output, &ortho, &result, &k, cam_size)?;
    println!(
        "{}",
        serde_json::json!({"poses": result.timing["poses"], "output": output})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pose_fields_validate_rotations() {
        let r = serde_json::json!([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]);
        assert!(pose_fields(&r, &[1.0, 2.0], Some(50.0)).is_ok());
        assert!(pose_fields(&r, &[1.0, 2.0], Some(-1.0)).is_err());
        let bad = serde_json::json!([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]);
        assert!(pose_fields(&bad, &[1.0, 2.0], Some(50.0)).is_err());
    }
}
