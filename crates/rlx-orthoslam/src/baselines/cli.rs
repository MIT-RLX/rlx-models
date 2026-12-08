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

//! `rlx-orthoslam baseline METHOD ...`: the baseline adapters and their
//! shared outputs (`baselines/shared/baseline.py`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::{Value, json};

use super::colmap::{Colmap, Model, cameras, stem_frame};
use super::dop::{LocalModel, MapMatches, align_render};
use super::image_registration::{ImageAlignment, align_images};
use super::{Cloud, Glue, Matcher, Roma, SceneData};
use crate::evaluation::Trajectory;
use crate::lie::{Mat3, Vec2, Vec3};
use crate::npz::{self, Array};
use crate::tools::{Flags, default_weight};

pub const HELP: &str = "\
rlx-orthoslam baseline METHOD ...

Reconstruction baselines (map-aligned trajectory.npz, dop_matches.npz,
aligned_cloud.npz, registration.json):
  colmap SCENE --dataset D --output DIR [--registration dop|larsson|gcp] [--views JSON]
         [--sfm DIR] [--vocabulary FILE] [--cpu] [--gpu N] [--colmap BIN] [--engine colmap|colmap-rs]
  vggt SCENE --dataset D --output DIR --checkout DIR --checkpoint FILE [--python PY]
  vidmap SCENE --dataset D --output DIR --checkout DIR [--python PY] [--views JSON]
Map-registered estimators:
  kume SCENE SFM --output DIR [--controls NPZ] [--matcher sift|flexglue] [--trials N]
  mao --scene SCENE --output DIR (--prepare-vins --dataset D [--start N] [--end N]
                                   | --capture DIR [--heading-stream NPZ])
  orbslam3 SCENE --start N --end N --binary FILE --vocabulary FILE --output DIR [--dataset D]
           [--scale S] [--time-offset S] [--map]
  droid-slam | dpvo SCENE --checkout DIR --checkpoint FILE --start N --end N --output DIR
           [--python PY] [--anchors NPZ | --orthotrack DIR [--orthotrack-python PY] [--anchor-stride N]]
           [--buffer N]
  orthotrack SCENE --checkout DIR --output DIR --start N --end N [--prepared] [--python PY]
           [--fine-matcher precise|turbo] [--coarse-matcher base|turbo] [--stride N] [--min-agl M]
Studies:
  reconstruction SCENE --output DIR [--views JSON] [--vocabulary FILE] [--sfm DIR]
           [--trajectory NPZ [--offset X Y Z]] [--dense] [--cpu] [--gpu N] [--colmap BIN]
           [--engine colmap|colmap-rs]
  runtime resources|compare --data DIR --output DIR --orthotrack DIR [see `baseline runtime --help`]

SfM engines: `colmap` runs COLMAP's program; `colmap-rs` runs the Rust port
in-process when built with `--features colmap-rs`, or its binary given
--colmap (features, matching, mapper; sparse SfM only for now: no fixed-pose
triangulation, dense MVS or loop detection).
Matchers: --checkpoint (FlexGlue, default ~/.cache/rlx-orthoslam/flexglue.pth),
--romav2 (default ~/.cache/rlx-orthoslam/romav2.pt), --device cpu|metal|...
External programs (COLMAP, ORB-SLAM3, ROS VINS-Mono, Python checkouts) are run
as installed; scripts/baselines/ holds the adapters that stay in their
upstream environments.
";

const ARITY: &[(&str, usize)] = &[
    ("dataset", 1),
    ("output", 1),
    ("registration", 1),
    ("views", 1),
    ("sfm", 1),
    ("vocabulary", 1),
    ("checkout", 1),
    ("checkpoint", 1),
    ("romav2", 1),
    ("python", 1),
    ("gpu", 1),
    ("colmap", 1),
    ("engine", 1),
    ("device", 1),
    ("controls", 1),
    ("matcher", 1),
    ("trials", 1),
    ("scene", 1),
    ("start", 1),
    ("end", 1),
    ("capture", 1),
    ("heading-stream", 1),
    ("binary", 1),
    ("scale", 1),
    ("time-offset", 1),
    ("anchors", 1),
    ("orthotrack", 1),
    ("orthotrack-python", 1),
    ("anchor-stride", 1),
    ("buffer", 1),
    ("fine-matcher", 1),
    ("coarse-matcher", 1),
    ("stride", 1),
    ("min-agl", 1),
    ("trajectory", 1),
    ("offset", 3),
    ("data", 1),
    ("limit", 1),
    ("profile", 1),
    ("repeats", 1),
    ("droid-slam", 1),
    ("droid-slam-python", 1),
    ("droid-slam-checkpoint", 1),
    ("dpvo", 1),
    ("dpvo-python", 1),
    ("dpvo-checkpoint", 1),
    ("paper-table", 1),
];

pub fn run(args: &[String]) -> Result<()> {
    let Some((method, rest)) = args.split_first() else {
        print!("{HELP}");
        return Ok(());
    };
    if matches!(method.as_str(), "--help" | "-h") {
        print!("{HELP}");
        return Ok(());
    }
    let f = Flags::parse(rest, ARITY)?;
    match method.as_str() {
        "colmap" | "vggt" | "vidmap" => reconstruction_baseline(method, &f),
        "kume" => kume(&f),
        "mao" => mao(&f),
        "orbslam3" => orbslam3(&f),
        "droid-slam" | "dpvo" => odometry(if method == "dpvo" { "dpvo" } else { "droid" }, &f),
        "orthotrack" => orthotrack(&f),
        "reconstruction" => super::studies::reconstruction(&f),
        "runtime" => super::studies::runtime(&f),
        other => bail!("unknown baseline {other}\n\n{HELP}"),
    }
}

fn device(f: &Flags) -> Result<rlx_runtime::Device> {
    rlx_cli::parse_standard_device("orthoslam", f.str("device").unwrap_or("cpu"))
}

pub(crate) fn roma(f: &Flags) -> Result<Roma> {
    let path = f
        .path("romav2")
        .unwrap_or_else(|| default_weight("romav2.pt"));
    ensure!(
        path.is_file(),
        "RoMa v2 weights not found at {} (--romav2)",
        path.display()
    );
    let mut m = Roma::load(&path, device(f)?)?;
    m.seed(0);
    Ok(m)
}

pub(crate) fn glue(f: &Flags) -> Result<Glue> {
    let path = f
        .path("checkpoint")
        .unwrap_or_else(|| default_weight("flexglue.pth"));
    ensure!(
        path.is_file(),
        "FlexGlue weights not found at {} (--checkpoint)",
        path.display()
    );
    let mut m = Glue::load(&path, device(f)?)?;
    m.seed(0);
    Ok(m)
}

/// The SfM program of `--engine` (`colmap` or `colmap-rs`) at `--colmap`.
pub(crate) fn colmap(f: &Flags) -> Result<Colmap> {
    use super::colmap::Engine;
    let mut engine = Engine::parse(f.str("engine").unwrap_or("colmap"))?;
    if engine == Engine::ColmapRs && f.str("colmap").is_none() {
        // in-process with the `colmap-rs` feature; otherwise colmap-rs's
        // binary (also named `colmap`) must be named with --colmap
        ensure!(
            cfg!(feature = "colmap-rs"),
            "--engine colmap-rs needs the `colmap-rs` build feature or --colmap PATH (colmap-rs's target/release/colmap)"
        );
        engine = Engine::ColmapRsLibrary;
    }
    Ok(Colmap {
        binary: f.path("colmap").unwrap_or_else(|| PathBuf::from("colmap")),
        cpu: f.switch("cpu"),
        gpu_index: f.str("gpu").unwrap_or("0").to_string(),
        engine,
        device: device(f)?,
    })
}

fn i64s(v: &Value) -> Vec<i64> {
    v.as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_i64)
        .collect()
}

/// A similarity whose vertical shift may still follow from the elevation.
pub enum Shift {
    Xy(Vec2),
    Xyz(Vec3),
}

/// Writes the shared outputs of a reconstruction baseline (`main`).
#[allow(clippy::too_many_arguments)]
pub fn write_outputs(
    output: &Path,
    method: &str,
    t: &LocalModel,
    cloud: Option<&Cloud>,
    elevation: f64,
    scale: f64,
    rotation: &Mat3,
    shift: Shift,
    matches: &MapMatches,
) -> Result<()> {
    let shift = match shift {
        Shift::Xyz(s) => s,
        Shift::Xy(s) => Vec3::new(
            s.x,
            s.y,
            elevation - scale * rotation.row(2).transpose().dot(&t.c[0]),
        ),
    };
    let traj = Trajectory {
        frames: t.frames.clone(),
        c: t.c.iter().map(|c| scale * rotation * c + shift).collect(),
        r: t.r.iter().map(|r| rotation * r).collect(),
        timestamps: Vec::new(),
    };
    super::save_trajectory(&output.join("trajectory.npz"), &traj)?;
    let mut a = BTreeMap::new();
    a.insert("points".into(), super::vec3s(&matches.points));
    a.insert("xy".into(), super::vec2s(&matches.xy));
    a.insert("inliers".into(), Array::bool(matches.inliers.clone()));
    if !matches.centers.is_empty() {
        a.insert("centers".into(), super::vec3s(&matches.centers));
        a.insert("bearings".into(), super::vec3s(&matches.bearings));
    }
    npz::write_npz(&output.join("dop_matches.npz"), &a)?;
    if let Some(c) = cloud {
        Cloud {
            xyz: c.xyz.iter().map(|p| scale * rotation * p + shift).collect(),
            rgb: c.rgb.clone(),
        }
        .save(&output.join("aligned_cloud.npz"))?;
    }
    let reg = json!({
        "method": method,
        "poses": t.c.len(),
        "scale": scale,
        "rotation": super::matrix_json(rotation),
        "shift": [shift.x, shift.y, shift.z],
    });
    std::fs::write(
        output.join("registration.json"),
        serde_json::to_string_pretty(&reg)? + "\n",
    )?;
    Ok(())
}

/// `colmap`, `vggt` and `vidmap`: reconstruct, align to the map, write.
fn reconstruction_baseline(method: &str, f: &Flags) -> Result<()> {
    let scene_dir = f.pos(0, "SCENE")?;
    let dataset = f
        .str("dataset")
        .context("--dataset is required")?
        .to_string();
    ensure!(
        matches!(dataset.as_str(), "MovingDrone" | "UAVScenes" | "MultiFly"),
        "--dataset must be MovingDrone, UAVScenes or MultiFly"
    );
    std::fs::create_dir_all(f.req_path("output")?)?;
    let output = std::fs::canonicalize(f.req_path("output")?)?;
    let registration = f.str("registration").unwrap_or("dop");
    ensure!(
        matches!(registration, "dop" | "larsson" | "gcp"),
        "--registration must be dop, larsson or gcp"
    );
    let method_name = if method == "colmap" && registration != "dop" {
        format!("colmap-{registration}")
    } else {
        method.to_string()
    };
    if matches!(method, "vggt" | "vidmap") {
        ensure!(
            f.str("checkout").is_some(),
            "supply --checkout for the upstream method"
        );
    }
    if method == "vggt" {
        ensure!(
            f.str("checkpoint").is_some(),
            "supply the VGGT --checkpoint"
        );
    }
    let scene = SceneData::open(&scene_dir)?;
    let views_path = f
        .path("views")
        .unwrap_or_else(|| scene_dir.join("reconstruction.json"));
    let mut views: Value = if views_path.is_file() || method != "vidmap" {
        crate::experiments::read_json(&views_path)?
    } else {
        json!({})
    };
    if method == "vidmap" {
        if views.get("start").is_none() {
            views["start"] = json!(scene.stream.frames[0]);
        }
        if views.get("end").is_none() {
            views["end"] = json!(scene.stream.frames[scene.stream.frames.len() - 1] + 1);
        }
    }
    let python = f.str("python").unwrap_or("python3").to_string();
    let dop = scene.scene.orthophoto_kind("any", None)?;
    let (traj, cloud, elevation, scale, rotation, shift, matches) = match method {
        "colmap" => {
            let sfm = f.path("sfm").unwrap_or_else(|| output.join("sfm"));
            let cm = colmap(f)?;
            let (model, model_dir, image_dir) = if f.path("sfm").is_some() {
                (
                    Model::read(&sfm.join("model"))?,
                    sfm.join("model"),
                    sfm.join("images"),
                )
            } else {
                let (db, images) = cm.extract(
                    &scene,
                    &i64s(&views["requested"]),
                    &sfm,
                    f.path("vocabulary").as_deref(),
                )?;
                let (m, dir) = cm.reconstruct(&db, &images, &sfm)?;
                (m, dir, images)
            };
            let cloud_path = sfm.join("dense/fused.npz");
            let cloud = if cloud_path.is_file() {
                Cloud::load(&cloud_path)?
            } else {
                cm.densify(
                    &model,
                    &model_dir,
                    &image_dir,
                    &i64s(&views["mvs_views"]),
                    &sfm.join("dense"),
                )?
            };
            let traj = cameras(&model, &stem_frame)?;
            let (prior, elevation) =
                super::align::camera_reference(&scene, traj.frames[0], &dataset)?;
            let (fit, mut matches) = if dataset == "MultiFly" {
                let (fit, m) = align_images(
                    &model,
                    &traj,
                    &dop,
                    &image_dir,
                    &prior,
                    &mut glue(f)?,
                    &ImageAlignment {
                        dense: Some(&cloud.xyz),
                        frame_id: &stem_frame,
                        guide: None,
                        fixed_tilt: true,
                    },
                )?;
                let (s, r, t) = fit.ok_or_else(|| anyhow!("no image alignment"))?;
                ((s, r, Shift::Xy(t)), m)
            } else {
                let ((s, r, t), m) =
                    align_render(&traj, &cloud, &dop, &prior, elevation, &mut roma(f)?)?;
                ((s, r, Shift::Xyz(t)), m)
            };
            let (mut s, mut r, mut shift) = fit;
            if registration == "larsson" {
                if matches.bearings.is_empty() {
                    let t2 = match &shift {
                        Shift::Xy(t) => *t,
                        Shift::Xyz(t) => t.xy(),
                    };
                    matches = align_images(
                        &model,
                        &traj,
                        &dop,
                        &image_dir,
                        &prior,
                        &mut glue(f)?,
                        &ImageAlignment {
                            dense: None,
                            frame_id: &stem_frame,
                            guide: Some((s, r, t2)),
                            fixed_tilt: true,
                        },
                    )?
                    .1;
                }
                let n = matches.xy.len();
                let m = n.min(4096);
                let use_: Vec<usize> = (0..m)
                    .map(|i| {
                        if m > 1 {
                            (i as f64 * (n - 1) as f64 / (m - 1) as f64) as usize
                        } else {
                            0
                        }
                    })
                    .collect();
                let pick3 = |v: &[Vec3]| -> Vec<Vec3> { use_.iter().map(|i| v[*i]).collect() };
                let sub = MapMatches {
                    points: pick3(&matches.points),
                    xy: use_.iter().map(|i| matches.xy[*i]).collect(),
                    centers: pick3(&matches.centers),
                    bearings: pick3(&matches.bearings),
                    inliers: Vec::new(),
                };
                let (model, inliers, _) =
                    super::larsson::register(&sub.centers, &sub.bearings, &sub.xy, 3.0, 256, 160)?;
                matches = MapMatches { inliers, ..sub };
                (s, r, shift) = (model.scale, model.q, Shift::Xy(model.t.xy()));
            } else if registration == "gcp" {
                let surface = crate::surface::GridSurface::load(&scene_dir.join("dsm.npz"))?;
                let (gs, gr, gt) =
                    super::align::fit_gcp(&matches.points, &matches.xy, &surface, 0)?;
                (s, r, shift) = (gs, gr, Shift::Xyz(gt));
            }
            (traj, Some(cloud), elevation, s, r, shift, matches)
        }
        "vggt" => {
            let (traj, cloud) = super::upstream::vggt(
                &scene,
                &i64s(&views["requested"]),
                &f.req_path("checkout")?,
                &f.req_path("checkpoint")?,
                &python,
                &output,
            )?;
            let (prior, elevation) =
                super::align::camera_reference(&scene, traj.frames[0], &dataset)?;
            let ((s, r, t), m) =
                align_render(&traj, &cloud, &dop, &prior, elevation, &mut roma(f)?)?;
            (traj, Some(cloud), elevation, s, r, Shift::Xyz(t), m)
        }
        _ => {
            let (start, end) = (
                views["start"].as_i64().unwrap_or(0),
                views["end"].as_i64().unwrap_or(0),
            );
            let frames: Vec<i64> = (start..end).collect();
            let (model_dir, image_dir, names) = super::upstream::vidmap(
                &scene,
                &frames,
                &f.req_path("checkout")?,
                &python,
                &output,
            )?;
            let model = super::upstream::vidmap_model(&model_dir)?;
            let frame_id = |n: &str| super::upstream::vidmap_frame(&names, n);
            let traj = cameras(&model, &frame_id)?;
            let (prior, elevation) =
                super::align::camera_reference(&scene, traj.frames[0], &dataset)?;
            let (fit, m) = align_images(
                &model,
                &traj,
                &dop,
                &image_dir,
                &prior,
                &mut roma(f)?,
                &ImageAlignment {
                    dense: None,
                    frame_id: &frame_id,
                    guide: None,
                    fixed_tilt: dataset == "MultiFly",
                },
            )?;
            let (s, r, t) = fit.ok_or_else(|| anyhow!("no image alignment"))?;
            (traj, None, elevation, s, r, Shift::Xy(t), m)
        }
    };
    write_outputs(
        &output,
        &method_name,
        &traj,
        cloud.as_ref(),
        elevation,
        scale,
        &rotation,
        shift,
        &matches,
    )
}

fn kume(f: &Flags) -> Result<()> {
    let scene_dir = f.pos(0, "SCENE")?;
    let sfm = f.pos(1, "SFM")?;
    let output = f.req_path("output")?;
    let scene = SceneData::open(&scene_dir)?;
    let dop = scene.scene.orthophoto_kind("any", None)?;
    let controls = super::kume::Controls::load(
        &f.path("controls")
            .unwrap_or_else(|| scene_dir.join("kume_controls.npz")),
    )?;
    let model = Model::read(&sfm.join("model"))?;
    let mut learned;
    let matcher = match f.str("matcher").unwrap_or("sift") {
        "sift" => super::kume::KumeMatcher::Sift,
        "flexglue" => {
            learned = glue(f)?;
            super::kume::KumeMatcher::Learned(&mut learned)
        }
        m => bail!("--matcher must be sift or flexglue, not {m}"),
    };
    let data = super::kume::prepare(&model, &sfm.join("images"), &dop, &controls, matcher)?;
    std::fs::create_dir_all(&output)?;
    npz::write_npz(&output.join("problem.npz"), &data.arrays())?;
    let trials = f.i64("trials")?.unwrap_or(100) as usize;
    let (traj, status) = match super::kume::optimize(&data, trials)? {
        Ok(r) => (
            Trajectory {
                frames: r.frames,
                c: r.c,
                r: r.r,
                timestamps: Vec::new(),
            },
            json!({"registered": true}),
        ),
        Err(reason) => (
            Trajectory::default(),
            json!({"registered": false, "reason": reason}),
        ),
    };
    std::fs::write(
        output.join("registration.json"),
        serde_json::to_string_pretty(&status)? + "\n",
    )?;
    super::save_trajectory(&output.join("trajectory.npz"), &traj)
}

fn mao(f: &Flags) -> Result<()> {
    let scene_dir = f.req_path("scene")?;
    let output = f.req_path("output")?;
    let scene = SceneData::open(&scene_dir)?;
    if f.switch("prepare-vins") {
        let dataset = f
            .str("dataset")
            .context("VINS preparation requires --dataset")?;
        let s = &scene.stream.frames;
        let start = f.i64("start")?.unwrap_or(s[0]);
        let end = f.i64("end")?.unwrap_or(s[s.len() - 1] + 1);
        ensure!(
            s[0] <= start && start < end && end <= s[s.len() - 1] + 1,
            "the requested frames are outside the sensor stream"
        );
        return super::vins::prepare(&scene, dataset, &(start..end).collect::<Vec<_>>(), &output);
    }
    let capture = f
        .path("capture")
        .context("pass --prepare-vins or --capture")?;
    let heading = super::mao::load_heading(
        &f.path("heading-stream")
            .unwrap_or_else(|| scene_dir.join("mao_heading.npz")),
    )?;
    let dop = scene.scene.orthophoto_kind("any", None)?;
    let result = super::mao::map_fusion(&dop, &capture, &|fr| heading.get(&fr).copied())?;
    std::fs::create_dir_all(&output)?;
    super::save_trajectory(&output.join("trajectory.npz"), &result)
}

fn orbslam3(f: &Flags) -> Result<()> {
    let scene_dir = f.pos(0, "SCENE")?;
    let mut scene = SceneData::open(&scene_dir)?;
    let dataset = f
        .str("dataset")
        .map(String::from)
        .unwrap_or_else(|| scene.dataset());
    let scale =
        f.f64("scale")?
            .unwrap_or(if matches!(dataset.as_str(), "UAVScenes" | "MultiFly") {
                0.5
            } else {
                1.0
            });
    ensure!(scale > 0.0 && scale <= 1.0, "set an image scale in (0, 1]");
    let (start, end) = (
        f.i64("start")?.context("--start is required")?,
        f.i64("end")?.context("--end is required")?,
    );
    let (first, last) = (
        scene.stream.frames[0],
        scene.stream.frames[scene.stream.frames.len() - 1],
    );
    ensure!(
        first <= start && start < end && end <= last + 1,
        "set a nonempty frame interval within the sensor stream"
    );
    let mut offset = f.f64("time-offset")?;
    if offset.is_none() && dataset == "UAVScenes" {
        let table: Value = serde_json::from_str(super::orbslam3::CAMERA_OFFSETS)?;
        offset = Some(
            table[scene.name()]
                .as_f64()
                .context("set --time-offset for a UAVScenes flight outside the benchmark")?,
        );
    }
    if let Some(o) = offset.filter(|o| *o != 0.0) {
        scene.shift_camera_times(o)?;
    }
    let frame_rate = match dataset.as_str() {
        "MovingDrone" => 30,
        "UAVScenes" | "MultiFly" => 10,
        _ => {
            let mut d: Vec<f64> = scene
                .stream
                .camera_times
                .windows(2)
                .map(|w| w[1] - w[0])
                .collect();
            d.sort_by(f64::total_cmp);
            (1.0 / super::dop::median(&d)).round() as i64
        }
    };
    // MultiFly tracking starts at frame zero, before the scoring interval
    let tracking_start = if dataset == "MultiFly" { first } else { start };
    let output = f.req_path("output")?;
    let frames: Vec<i64> = (tracking_start..end).collect();
    let local = super::orbslam3::run_stream(
        &scene,
        &frames,
        &f.req_path("binary")?,
        &f.req_path("vocabulary")?,
        &output,
        scale,
        frame_rate,
        1000,
    )?;
    if f.switch("map") {
        let (traj, receipt) =
            super::orbslam3::register(&scene, &dataset, start, &local, &mut glue(f)?)?;
        super::save_trajectory(&output.join("trajectory.npz"), &traj)?;
        std::fs::write(
            output.join("registration.json"),
            serde_json::to_string_pretty(&receipt)? + "\n",
        )?;
        println!("{receipt}");
    }
    Ok(())
}

fn odometry(method: &str, f: &Flags) -> Result<()> {
    ensure!(
        !(f.str("anchors").is_some() && f.str("orthotrack").is_some()),
        "use either --anchors or --orthotrack"
    );
    super::odometry::run(&super::odometry::OdometryArgs {
        method: method.into(),
        scene: f.pos(0, "SCENE")?,
        checkout: f.req_path("checkout")?,
        checkpoint: f.req_path("checkpoint")?,
        python: f.str("python").unwrap_or("python3").into(),
        anchors: f.path("anchors"),
        orthotrack: f.path("orthotrack"),
        orthotrack_python: f.str("orthotrack-python").unwrap_or("python3").into(),
        anchor_stride: f.i64("anchor-stride")?.unwrap_or(1),
        start: f.i64("start")?.context("--start is required")?,
        end: f.i64("end")?.context("--end is required")?,
        output: f.req_path("output")?,
        buffer: f.i64("buffer")?.unwrap_or(1024) as usize,
    })
}

fn orthotrack(f: &Flags) -> Result<()> {
    let fine = f.str("fine-matcher").unwrap_or("precise");
    ensure!(
        matches!(fine, "precise" | "turbo"),
        "--fine-matcher must be precise or turbo"
    );
    let timing = super::orthotrack::run(&super::orthotrack::OrthoTrackArgs {
        scene: f.pos(0, "SCENE")?,
        checkout: f.req_path("checkout")?,
        output: f.req_path("output")?,
        fine_matcher: fine.into(),
        coarse_matcher: f.str("coarse-matcher").map(String::from),
        stride: f.i64("stride")?.unwrap_or(1),
        min_agl: f.f64("min-agl")?,
        python: f.str("python").unwrap_or("python3").into(),
        prepared: f.switch("prepared"),
        start: f.i64("start")?.context("--start is required")?,
        end: f.i64("end")?.context("--end is required")?,
    })?;
    println!("{timing}");
    Ok(())
}
