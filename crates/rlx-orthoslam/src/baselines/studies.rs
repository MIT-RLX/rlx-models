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

//! The baseline studies: calibrated SfM or fixed-pose MVS on the benchmark
//! views (`scripts/experiments/reconstruction.py`) and the supplementary
//! runtime comparisons on MovingDrone (`scripts/experiments/runtime.py`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, ensure};
use serde_json::{Value, json};

use super::SceneData;
use super::colmap::{cameras, save_local, stem_frame};
use crate::evaluation::Trajectory;
use crate::lie::Vec3;
use crate::tools::Flags;

/// `baseline reconstruction`: SfM (`local.npz`) or triangulation with fixed
/// poses, optionally densified.
pub fn reconstruction(f: &Flags) -> Result<()> {
    let scene_dir = f.pos(0, "SCENE")?;
    let output = f.req_path("output")?;
    let trajectory = f.path("trajectory");
    ensure!(
        trajectory.is_none() || f.switch("dense"),
        "use --dense with a fixed trajectory"
    );
    let scene = SceneData::open(&scene_dir)?;
    let views = crate::experiments::read_json(
        &f.path("views")
            .unwrap_or_else(|| scene_dir.join("reconstruction.json")),
    )?;
    let list = |k: &str| -> Vec<i64> {
        views[k]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_i64)
            .collect()
    };
    let cm = super::colmap::Colmap {
        binary: f.path("colmap").unwrap_or_else(|| PathBuf::from("colmap")),
        cpu: f.switch("cpu"),
        gpu_index: f.str("gpu").unwrap_or("0").into(),
    };
    let (database, images) = match f.path("sfm") {
        Some(sfm) => (sfm.join("database.db"), sfm.join("images")),
        None => cm.extract(
            &scene,
            &list("requested"),
            &output,
            f.path("vocabulary").as_deref(),
        )?,
    };
    let (model, model_dir) = if let Some(path) = trajectory {
        let mut t = Trajectory::load(&path, "")?;
        let o = f.f64s("offset")?;
        if o.len() == 3 {
            t.c.iter_mut()
                .for_each(|c| *c += Vec3::new(o[0], o[1], o[2]));
        }
        let (k, size) = scene.scaled_camera(0.5);
        cm.triangulate(&t, &database, &images, &k, size, &output.join("fixed"))?
    } else {
        std::fs::create_dir_all(&output)?;
        let (m, dir) = cm.reconstruct(&database, &images, &output)?;
        save_local(&output.join("local.npz"), &cameras(&m, &stem_frame)?)?;
        (m, dir)
    };
    if f.switch("dense") {
        cm.densify(
            &model,
            &model_dir,
            &images,
            &list("mvs_views"),
            &output.join("dense"),
        )?;
    }
    Ok(())
}

const PROFILES: [(&str, usize, u32); 4] = [
    ("4-100", 4, 100),
    ("4-25", 4, 25),
    ("4-10", 4, 10),
    ("2-100", 2, 100),
];
const PAPER_METHODS: [(&str, &str); 4] = [
    ("orthoslam-dsm", "OrthoSLAM (causal)"),
    ("orthotrack", "OrthoTrack"),
    ("droid-slam", "DROID-SLAM"),
    ("dpvo", "DPVO"),
];

/// One CPU per physical core in this process' affinity mask (Linux sysfs).
fn physical_cores(count: usize) -> Result<Vec<usize>> {
    let status = std::fs::read_to_string("/proc/self/status")
        .context("the runtime study needs Linux CPU affinity")?;
    let list = status
        .lines()
        .find_map(|l| l.strip_prefix("Cpus_allowed_list:"))
        .ok_or_else(|| anyhow!("no CPU affinity list"))?
        .trim()
        .to_string();
    let mut cpus = Vec::new();
    for part in list.split(',') {
        match part.split_once('-') {
            Some((a, b)) => cpus.extend(a.parse::<usize>()?..=b.parse::<usize>()?),
            None => cpus.push(part.parse()?),
        }
    }
    let mut cores: BTreeMap<(String, String), usize> = BTreeMap::new();
    let mut order = Vec::new();
    for cpu in cpus {
        let topo = PathBuf::from(format!("/sys/devices/system/cpu/cpu{cpu}/topology"));
        let key = (
            std::fs::read_to_string(topo.join("physical_package_id"))?,
            std::fs::read_to_string(topo.join("core_id"))?,
        );
        if let std::collections::btree_map::Entry::Vacant(e) = cores.entry(key) {
            e.insert(cpu);
            order.push(cpu);
        }
    }
    ensure!(
        order.len() >= count,
        "need {count} physical CPU cores in the current affinity mask"
    );
    Ok(order[..count].to_vec())
}

struct RuntimeArgs {
    data: PathBuf,
    orthotrack: PathBuf,
    orthotrack_python: String,
    droid: Option<(PathBuf, String, PathBuf)>,
    dpvo: Option<(PathBuf, String, PathBuf)>,
}

fn read_timing(path: &Path, count: i64, key: &str) -> Result<Value> {
    let data = crate::experiments::read_json(path)?;
    ensure!(
        data[key].as_i64() == Some(count),
        "{}: expected {count} frames, got {}",
        path.display(),
        data[key]
    );
    Ok(data)
}

/// One timed run pinned to `cpus` (`run_method`).
fn run_method(
    a: &RuntimeArgs,
    flight: &(String, i64, i64),
    method: &str,
    folder: &Path,
    cpus: &[usize],
    env: &[(String, String)],
    anchors: Option<&Path>,
) -> Result<Value> {
    let (name, start, end) = flight;
    let count = end - start;
    let scene = a.data.join("MovingDrone/scenes").join(name);
    let exe = std::env::current_exe()?;
    let s = |p: &Path| p.to_string_lossy().into_owned();
    let (program, command, trajectory): (String, Vec<String>, PathBuf) =
        if method.starts_with("orthoslam") {
            let mode = if method == "orthoslam-dsm" {
                "dsm"
            } else {
                "localization"
            };
            (
                s(&exe),
                vec![
                    "experiment".into(),
                    mode.into(),
                    "--data".into(),
                    s(&a.data),
                    "--dataset".into(),
                    "MovingDrone".into(),
                    "--scene".into(),
                    name.clone(),
                    "--output".into(),
                    s(folder),
                    "--limit".into(),
                    count.to_string(),
                    "--fresh-start".into(),
                    "--no-score".into(),
                ],
                folder.join("MovingDrone").join(name),
            )
        } else if matches!(method, "orthotrack" | "turbo-anchors") {
            let (fine, coarse) = if method == "orthotrack" {
                ("precise", "base")
            } else {
                ("turbo", "turbo")
            };
            (
                s(&exe),
                vec![
                    "baseline".into(),
                    "orthotrack".into(),
                    s(&scene),
                    "--prepared".into(),
                    "--checkout".into(),
                    s(&a.orthotrack),
                    "--python".into(),
                    a.orthotrack_python.clone(),
                    "--fine-matcher".into(),
                    fine.into(),
                    "--coarse-matcher".into(),
                    coarse.into(),
                    "--start".into(),
                    start.to_string(),
                    "--end".into(),
                    end.to_string(),
                    "--output".into(),
                    s(folder),
                ],
                folder.to_path_buf(),
            )
        } else {
            let (checkout, python, checkpoint) = if method == "droid-slam" {
                a.droid.as_ref()
            } else {
                a.dpvo.as_ref()
            }
            .ok_or_else(|| anyhow!("{method} needs its checkout and checkpoint"))?;
            (
                s(&exe),
                vec![
                    "baseline".into(),
                    method.into(),
                    s(&scene),
                    "--checkout".into(),
                    s(checkout),
                    "--python".into(),
                    python.clone(),
                    "--checkpoint".into(),
                    s(checkpoint),
                    "--anchors".into(),
                    s(&anchors
                        .context("odometry needs anchors")?
                        .join("anchors.npz")),
                    "--start".into(),
                    start.to_string(),
                    "--end".into(),
                    end.to_string(),
                    "--output".into(),
                    s(folder),
                ],
                folder.to_path_buf(),
            )
        };
    std::fs::create_dir_all(folder)?;
    let log = std::fs::File::create(folder.join("run.log"))?;
    let cpu_list = cpus
        .iter()
        .map(|c| c.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let started = Instant::now();
    let status = Command::new("taskset")
        .args(["-c", &cpu_list, &program])
        .args(&command)
        .envs(env.iter().map(|(k, v)| (k.as_str(), v.as_str())))
        .stdout(log.try_clone()?)
        .stderr(log)
        .status()
        .context("running taskset")?;
    let process_s = started.elapsed().as_secs_f64();
    ensure!(
        status.success(),
        "{method} on {name} exited with {status}; see {}",
        folder.join("run.log").display()
    );
    let path = trajectory.join("timing.json");
    if matches!(method, "orthotrack" | "turbo-anchors") {
        let t = read_timing(&path, count, "frames_processed")?;
        return Ok(
            json!({"wall_s": t["wall_s"], "keyframe_service_s": t["keyframe_service_s"], "successful_keyframes": t["successful_keyframes"]}),
        );
    }
    let t = read_timing(&path, count, "frames_requested")?;
    ensure!(
        trajectory.join("trajectory.npz").is_file() && t["poses"].as_i64().unwrap_or(0) > 0,
        "no poses exported by {method} on {name}"
    );
    if method.starts_with("orthoslam") {
        return Ok(json!({"wall_s": process_s}));
    }
    Ok(json!({"odometry_s": t["odometry_s"], "segment_alignment_s": t["segment_alignment_s"]}))
}

/// Effective GPU streaming multiprocessors under the current MPS share.
fn effective_sms(env: &[(String, String)]) -> Result<i64> {
    let out = Command::new("python3")
        .args([
            "-c",
            "import torch; assert torch.cuda.device_count() == 1; torch.ones(1, device='cuda'); torch.cuda.synchronize(); print(torch.cuda.get_device_properties(0).multi_processor_count)",
        ])
        .envs(env.iter().map(|(k, v)| (k.as_str(), v.as_str())))
        .output()
        .context("querying CUDA")?;
    ensure!(out.status.success(), "CUDA query failed");
    Ok(String::from_utf8_lossy(&out.stdout).trim().parse()?)
}

fn with(env: &[(String, String)], k: &str, v: &str) -> Vec<(String, String)> {
    let mut e: Vec<(String, String)> = env.iter().filter(|(key, _)| key != k).cloned().collect();
    e.push((k.into(), v.into()));
    e
}

fn median(v: &[f64]) -> f64 {
    super::dop::median(v)
}

fn resources(
    a: &RuntimeArgs,
    flight: &(String, i64, i64),
    profiles: &[String],
    repeats: usize,
    output: &Path,
    env: &[(String, String)],
) -> Result<Value> {
    ensure!(
        std::process::Command::new("sh")
            .args(["-c", "test -n \"$CUDA_MPS_PIPE_DIRECTORY\""])
            .status()?
            .success(),
        "start or connect to an MPS server and set CUDA_MPS_PIPE_DIRECTORY"
    );
    let full = effective_sms(&with(env, "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", "100"))?;
    let frames = flight.2 - flight.1;
    let mut results = Vec::new();
    for (profile, count, share) in PROFILES
        .iter()
        .filter(|p| profiles.is_empty() || profiles.iter().any(|x| x == p.0))
    {
        let cpus = physical_cores(*count)?;
        let limited = with(env, "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", &share.to_string());
        let sms = if *share == 100 {
            full
        } else {
            effective_sms(&limited)?
        };
        ensure!(
            *share == 100 || (0 < sms && sms < full),
            "MPS did not reduce the effective SM count at {share}%"
        );
        println!("{profile}: CPUs {cpus:?}, {sms}/{full} GPU SMs");
        for method in ["orthotrack", "orthoslam", "orthoslam-dsm"] {
            let folder = output.join(profile).join(method);
            run_method(
                a,
                flight,
                method,
                &folder.join("warmup"),
                &cpus,
                &limited,
                None,
            )?;
            let mut times = Vec::new();
            for i in 0..repeats {
                let t = run_method(
                    a,
                    flight,
                    method,
                    &folder.join(format!("run-{}", i + 1)),
                    &cpus,
                    &limited,
                    None,
                )?;
                times.push(t["wall_s"].as_f64().unwrap_or(f64::NAN));
            }
            let rates: Vec<f64> = times.iter().map(|t| frames as f64 / t).collect();
            results.push(json!({
                "profile": profile, "cpus": cpus, "mps_percent": share, "effective_sms": sms, "method": method,
                "frames": frames, "wall_s": times, "median_frames_s": median(&rates),
            }));
        }
    }
    Ok(json!({"scene": flight.0, "runs": results}))
}

fn compare(
    a: &RuntimeArgs,
    flights: &[(String, i64, i64)],
    output: &Path,
    env: &[(String, String)],
    paper: &Path,
) -> Result<Value> {
    let cpus = physical_cores(4)?;
    let mut runs = Vec::new();
    for flight in flights {
        let (name, start, end) = flight;
        println!("Timing {name}, frames {start}-{}", end - 1);
        let folder = output.join(name);
        let anchors = folder.join("turbo-anchors");
        let turbo = run_method(a, flight, "turbo-anchors", &anchors, &cpus, env, None)?;
        let service = turbo["keyframe_service_s"].as_f64().unwrap_or(f64::NAN);
        ensure!(
            turbo["successful_keyframes"].as_i64().unwrap_or(0) >= 2
                && service.is_finite()
                && service > 0.0,
            "{name}: expected at least two timed map keyframes"
        );
        for (method, _) in PAPER_METHODS {
            let mut t = run_method(
                a,
                flight,
                method,
                &folder.join(method),
                &cpus,
                env,
                Some(&anchors),
            )?;
            if matches!(method, "droid-slam" | "dpvo") {
                t["keyframe_service_s"] = json!(service);
                let wall = t["odometry_s"].as_f64().unwrap_or(f64::NAN)
                    + service
                    + t["segment_alignment_s"].as_f64().unwrap_or(0.0);
                t["wall_s"] = json!(wall);
            }
            let mut row = json!({"scene": name, "method": method, "frames": end - start,
                "frames_s": (end - start) as f64 / t["wall_s"].as_f64().unwrap_or(f64::NAN)});
            for (k, v) in t.as_object().unwrap() {
                row[k] = v.clone();
            }
            runs.push(row);
        }
    }
    let table =
        std::fs::read_to_string(paper).with_context(|| format!("reading {}", paper.display()))?;
    let mut lines = table.lines();
    let header: Vec<&str> = lines.next().unwrap_or_default().split(',').collect();
    let col = |n: &str| header.iter().position(|h| *h == n);
    let (cm, cd, cc, cr, cx) = (
        col("method"),
        col("dataset"),
        col("condition"),
        col("r_at_5_percent"),
        col("xy_m"),
    );
    let mut paper_rows: BTreeMap<String, (f64, f64)> = BTreeMap::new();
    for l in lines {
        let v: Vec<&str> = l.split(',').collect();
        let g = |c: Option<usize>| c.and_then(|i| v.get(i)).copied().unwrap_or_default();
        if g(cd) == "MovingDrone" && g(cc) == "With a DSM" {
            paper_rows.insert(
                g(cm).into(),
                (
                    g(cr).parse().unwrap_or(f64::NAN),
                    g(cx).parse().unwrap_or(f64::NAN),
                ),
            );
        }
    }
    let mut methods = serde_json::Map::new();
    for (method, label) in PAPER_METHODS {
        let rates: Vec<f64> = runs
            .iter()
            .filter(|r| r["method"] == method)
            .filter_map(|r| r["frames_s"].as_f64())
            .collect();
        let (r5, xy) = paper_rows
            .get(label)
            .copied()
            .ok_or_else(|| anyhow!("paper table without {label}"))?;
        methods.insert(
            method.into(),
            json!({
                "mean_frames_s": rates.iter().sum::<f64>() / rates.len().max(1) as f64,
                "table_3_r_at_5_percent": r5,
                "table_3_xy_m": xy,
            }),
        );
    }
    Ok(json!({"cpus": cpus, "flights": flights.len(), "methods": methods, "runs": runs}))
}

/// `baseline runtime resources|compare`.
pub fn runtime(f: &Flags) -> Result<()> {
    let study = f
        .positional
        .first()
        .map(String::as_str)
        .context("runtime needs resources or compare")?;
    ensure!(
        matches!(study, "resources" | "compare"),
        "runtime study must be resources or compare"
    );
    let repeats = f.i64("repeats")?.unwrap_or(3);
    let limit = f.i64("limit")?;
    ensure!(
        repeats >= 1 && limit.is_none_or(|l| l >= 1),
        "--repeats and --limit must be positive"
    );
    ensure!(
        !(study == "resources" && f.str("scene").is_some()),
        "the resource study uses estrel"
    );
    let tool = |name: &str| -> Option<(PathBuf, String, PathBuf)> {
        Some((
            f.path(name)?,
            f.str(&format!("{name}-python")).unwrap_or("python3").into(),
            f.path(&format!("{name}-checkpoint"))?,
        ))
    };
    let a = RuntimeArgs {
        data: f.req_path("data")?,
        orthotrack: f.req_path("orthotrack")?,
        orthotrack_python: f.str("orthotrack-python").unwrap_or("python3").into(),
        droid: tool("droid-slam"),
        dpvo: tool("dpvo"),
    };
    ensure!(
        study == "resources" || (a.droid.is_some() && a.dpvo.is_some()),
        "the method comparison requires DROID-SLAM and DPVO checkouts and checkpoints"
    );
    let scene = if study == "resources" {
        Some("estrel".to_string())
    } else {
        f.str("scene").map(String::from)
    };
    let flights: Vec<(String, i64, i64)> = crate::experiments::flights()?
        .into_iter()
        .filter(|c| c.dataset == "MovingDrone" && scene.as_ref().is_none_or(|s| *s == c.scene))
        .map(|c| {
            (
                c.scene.clone(),
                c.start,
                limit.map_or(c.end, |l| c.end.min(c.start + l)),
            )
        })
        .collect();
    ensure!(!flights.is_empty(), "no matching MovingDrone flights");
    let output = f.req_path("output")?;
    ensure!(
        !output.exists(),
        "use a new output directory: {}",
        output.display()
    );
    std::fs::create_dir_all(&output)?;
    let env: Vec<(String, String)> = ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]
        .iter()
        .map(|k| (k.to_string(), "1".to_string()))
        .collect();
    let result = if study == "resources" {
        resources(
            &a,
            &flights[0],
            &f.all("profile"),
            repeats as usize,
            &output,
            &env,
        )?
    } else {
        let paper = f
            .path("paper-table")
            .ok_or_else(|| anyhow!("--paper-table (outputs/paper/localization.csv) is required"))?;
        compare(&a, &flights, &output, &env, &paper)?
    };
    std::fs::write(
        output.join("summary.json"),
        serde_json::to_string_pretty(&result)? + "\n",
    )?;
    println!("{}", output.join("summary.json").display());
    Ok(())
}
