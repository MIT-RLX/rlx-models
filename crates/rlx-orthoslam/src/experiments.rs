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

//! The paper's experiments (`scripts/experiments/`): localization and
//! ablation configurations over the benchmark flights, the paired studies,
//! the startup experiment (first-frame retrieval and delayed VIO) and the
//! flat-scene geometry check.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, anyhow, bail, ensure};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Uniform};
use serde_json::{Value, json};

use crate::datasets::prepare_map::resample_dop;
use crate::evaluation::{Trajectory, aggregate, initialization_score, score};
use crate::flexglue::FlexGlue;
use crate::lie::{Mat3, Vec2, Vec3};
use crate::npz;
use crate::pipeline::{
    Frames, MapConstraints, MapMatcher, Mode, RunOptions, RunResult, SharedMatcher, Start, run,
    run_delayed,
};
use crate::retrieval::{DopInitConfig, DopLocalizer};
use crate::romav2::{RomaV2, Setting};
use crate::scene::{Orthophoto, Scene, SensorStream};
use crate::startup::FirstPose;
use crate::surface::{GridSurface, MapCondition, Surface};
use crate::visualization::export_visualizations;

/// The 36 paper flights with their intervals and published scores.
pub const FLIGHTS: &str = include_str!("../configs/flights.json");
/// The runtime and sensitivity study cohorts.
pub const STUDY_FLIGHTS: &str = include_str!("../configs/study_flights.json");

/// One benchmark flight (`configs/flights.json`).
#[derive(Debug, Clone)]
pub struct Flight {
    pub dataset: String,
    pub scene: String,
    pub start: i64,
    pub end: i64,
    pub altitude_sigma: f64,
    pub expected: Value,
}

pub fn flights() -> Result<Vec<Flight>> {
    let v: Value = serde_json::from_str(FLIGHTS)?;
    v.as_array()
        .ok_or_else(|| anyhow!("flights.json must be a list"))?
        .iter()
        .map(|f| {
            Ok(Flight {
                dataset: f["dataset"].as_str().context("dataset")?.into(),
                scene: f["scene"].as_str().context("scene")?.into(),
                start: f["start"].as_i64().context("start")?,
                end: f["end"].as_i64().context("end")?,
                altitude_sigma: f["altitude_sigma"].as_f64().context("altitude_sigma")?,
                expected: f["expected"].clone(),
            })
        })
        .collect()
}

/// The estimator variants of `run.py`.
pub const EXPERIMENTS: [&str; 10] = [
    "localization",
    "dsm",
    "no-altitude",
    "no-imu",
    "no-sensors",
    "landmarks-only",
    "pose-only",
    "map-at-start",
    "sync",
    "async",
];

fn apply_setting(experiment: &str, o: &mut RunOptions) -> Result<()> {
    match experiment {
        "localization" | "dsm" | "sync" => {}
        "no-altitude" => o.altitude_sigma = 0.0,
        "no-imu" => o.use_imu = false,
        "no-sensors" => {
            o.altitude_sigma = 0.0;
            o.use_imu = false;
        }
        "landmarks-only" => o.map_constraints = MapConstraints::Landmarks,
        "pose-only" => o.map_constraints = MapConstraints::Pose,
        "map-at-start" => o.map_constraints = MapConstraints::Startup,
        "async" => o.mode = Mode::Async,
        other => bail!("unknown experiment {other}"),
    }
    Ok(())
}

/// Options of one experiment run (`run.py` arguments).
#[derive(Debug, Clone)]
pub struct ExperimentArgs {
    pub experiment: String,
    pub data: PathBuf,
    pub output: PathBuf,
    pub dataset: Option<String>,
    pub scene: Option<String>,
    pub limit: Option<i64>,
    pub fresh_start: bool,
    pub no_score: bool,
    pub visualize: bool,
    pub dop_year: Option<i64>,
    pub dop_gsd: Option<f64>,
    /// `clean`, `shift`, `noise` or `patch`.
    pub dsm_condition: String,
    pub dsm_level: f64,
    pub initial_tilt: f64,
    pub imu_axes: f64,
}

pub(crate) fn read_json(p: &Path) -> Result<Value> {
    serde_json::from_str(
        &std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?,
    )
    .with_context(|| format!("parsing {}", p.display()))
}

pub(crate) fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .into_iter()
        .flatten()
        .flat_map(|x| match x {
            Value::Array(a) => a.iter().filter_map(Value::as_f64).collect(),
            _ => x.as_f64().into_iter().collect::<Vec<_>>(),
        })
        .collect()
}

pub(crate) fn mat3(v: &Value) -> Result<Mat3> {
    let f = floats(v);
    ensure!(f.len() == 9, "expected a 3x3 matrix");
    Ok(Mat3::from_row_slice(&f))
}

/// The shared first-frame map observations and pose (`initialization.npz`).
pub fn load_initialization(path: &Path) -> Result<FirstPose> {
    let a = npz::read_npz(path)?;
    let v2 = |k: &str| -> Result<Vec<Vec2>> {
        Ok(a.get(k)
            .with_context(|| format!("{}: missing {k}", path.display()))?
            .as_f64()?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| Vec2::new(p[0], p[1]))
            .collect())
    };
    let r = a.get("R").context("initialization without R")?.as_f64()?;
    let c = a.get("C").context("initialization without C")?.as_f64()?;
    Ok(FirstPose {
        x: v2("x")?,
        xy: v2("XY")?,
        z: a.get("Z")
            .map(|z| z.as_f64())
            .transpose()?
            .unwrap_or_default(),
        r: Mat3::from_row_slice(&r),
        cxy: Vec2::new(c[0], c[1]),
    })
}

/// `R`, `xy`, `agl` of `prior.json`.
pub fn load_prior(path: &Path) -> Result<(Mat3, Vec2, f64)> {
    let j = read_json(path)?;
    let xy = floats(&j["xy"]);
    ensure!(xy.len() == 2, "prior xy needs two values");
    Ok((
        mat3(&j["R"])?,
        Vec2::new(xy[0], xy[1]),
        j["agl"].as_f64().context("prior without agl")?,
    ))
}

/// The models of an experiment process, compiled once.
pub struct Models {
    pub matcher: SharedMatcher,
}

impl Models {
    pub fn new(weights: &Path, size: usize, device: rlx_runtime::Device) -> Result<Self> {
        let model = FlexGlue::load(weights, size, device)?;
        let ortho = Arc::new(Orthophoto {
            rgb: crate::flexglue::Rgb {
                w: 1,
                h: 1,
                data: vec![0; 3],
            },
            left: 0.0,
            top: 0.0,
            gsd: 1.0,
        });
        Ok(Self {
            matcher: Arc::new(Mutex::new(MapMatcher {
                model,
                ortho,
                k: Mat3::identity(),
                size: (0, 0),
                options: Default::default(),
                rng: StdRng::seed_from_u64(0),
                surface: None,
                durations_s: Vec::new(),
            })),
        })
    }

    /// Points the matcher at a flight's map, camera and surface.
    fn prepare(
        &self,
        ortho: Arc<Orthophoto>,
        k: Mat3,
        size: (usize, usize),
        surface: Option<(Arc<Surface>, f64)>,
        seed: u64,
    ) {
        let mut m = self.matcher.lock().unwrap();
        m.ortho = ortho;
        m.k = k;
        m.size = size;
        m.surface = surface;
        m.rng = StdRng::seed_from_u64(seed);
    }
}

pub(crate) fn scene_frames(s: &Scene) -> Result<Frames> {
    let mut frames = match s.frames() {
        Ok(f) => Frames::numbered(f),
        Err(_) if s.root.join("video.mp4").is_file() => Frames::video(&s.root.join("video.mp4"))?,
        Err(e) => return Err(e),
    };
    let rect = s.root.join("rectification.json");
    if rect.is_file() {
        frames = frames.with_rectifier(crate::rectify::Rectifier::load(&rect, &s.k, s.size)?);
    }
    Ok(frames)
}

/// One flight of an experiment (`run_flight`); returns the causal and final
/// scores unless `no_score`.
pub fn run_flight(
    args: &ExperimentArgs,
    case: &Flight,
    models: &Models,
    quiet: bool,
) -> Result<Option<Value>> {
    let root = args
        .data
        .join(&case.dataset)
        .join("scenes")
        .join(&case.scene);
    let spec = read_json(&root.join("benchmark.json"))?;
    let scene = Scene::open(&root)?;
    let stream = SensorStream::load(&root.join("sensors.npz"))?;
    let mut opt = RunOptions {
        altitude_sigma: case.altitude_sigma,
        initial_tilt_deg: args.initial_tilt,
        imu_axes_deg: args.imu_axes,
        ..Default::default()
    };
    apply_setting(&args.experiment, &mut opt)?;
    let (start, mut end) = (case.start, case.end);
    if let Some(l) = args.limit {
        end = end.min(start + l);
    }
    let images = scene.orthophoto()?;
    let mut match_map = match args.dop_year {
        Some(y) => scene.orthophoto_kind("any", Some(y))?,
        None => scene.orthophoto()?,
    };
    if let Some(g) = args.dop_gsd {
        let (rgb, gsd) = resample_dop(&match_map.rgb, match_map.gsd, g)?;
        match_map.rgb = rgb;
        match_map.gsd = gsd;
    }
    let offset = floats(&spec["offset"]);
    ensure!(
        offset.len() == 3,
        "benchmark.json offset needs three values"
    );
    let elevation = offset[2];
    let surface = if args.experiment == "dsm" {
        let grid = GridSurface::load(&root.join("dsm.npz"))?;
        let cond = match args.dsm_condition.as_str() {
            "clean" => MapCondition::Clean,
            "shift" => MapCondition::Shift {
                level: args.dsm_level,
            },
            "noise" => MapCondition::Noise {
                level: args.dsm_level,
                seed: 0,
                correlation_m: 20.0,
            },
            "patch" => MapCondition::Patch {
                level: args.dsm_level,
                seed: 0,
                block_m: 50.0,
            },
            other => bail!("unknown DSM condition {other}"),
        };
        Some(Arc::new(Surface::new(grid, cond)))
    } else {
        None
    };
    models.prepare(
        Arc::new(match_map),
        scene.k,
        scene.size,
        surface.clone().map(|s| (s, elevation)),
        opt.seed,
    );
    let start_spec = if args.fresh_start || args.experiment == "dsm" {
        let (r, xy, agl) = load_prior(&root.join("prior.json"))?;
        Start::Prior { r, xy, agl }
    } else {
        Start::Retrieved(load_initialization(&root.join("initialization.npz"))?)
    };
    let initial_tilt = (!spec["initial_tilt"].is_null())
        .then(|| mat3(&spec["initial_tilt"]))
        .transpose()?;
    let frames = scene_frames(&scene)?;
    let result = run(
        &stream,
        &frames,
        models.matcher.clone(),
        start..end,
        start_spec,
        initial_tilt,
        &opt,
        |f, out| {
            if !quiet {
                eprintln!(
                    "{}/{} frame {f}: tracks {} (map {})",
                    case.dataset, case.scene, out.n_tracked, out.n_map_tracked
                );
            }
        },
    )?;
    let output = args.output.join(&case.dataset).join(&case.scene);
    result.save(&output)?;
    if args.visualize {
        export_visualizations(&output, &images, &result, &scene.k, scene.size)?;
    }
    if args.no_score {
        return Ok(None);
    }
    let reference = Trajectory::load(&root.join("reference.npz"), "")?;
    let off = Vec3::new(offset[0], offset[1], offset[2]);
    let mut scores = json!({
        "causal": score(&result_trajectory(&result, true), &reference, start, end, off)?,
        "final": score(&result_trajectory(&result, false), &reference, start, end, off)?,
    });
    if args.limit.is_none() && matches!(args.experiment.as_str(), "localization" | "dsm") {
        for (stream_name, published) in case.expected[&args.experiment]
            .as_object()
            .into_iter()
            .flatten()
        {
            let row = &scores[stream_name];
            let diff: serde_json::Map<String, Value> = published
                .as_object()
                .into_iter()
                .flatten()
                .filter_map(|(k, v)| Some((k.clone(), json!(row[k].as_f64()? - v.as_f64()?))))
                .collect();
            scores[stream_name]["difference_from_paper"] = Value::Object(diff);
        }
    }
    std::fs::write(
        output.join("scores.json"),
        serde_json::to_string_pretty(&scores)? + "\n",
    )?;
    println!("{}/{}: {}", case.dataset, case.scene, scores["causal"]);
    Ok(Some(scores))
}

/// A run's poses as a scoring trajectory.
pub fn result_trajectory(res: &RunResult, causal: bool) -> Trajectory {
    Trajectory {
        frames: res.poses.iter().map(|p| p.frame).collect(),
        c: res
            .poses
            .iter()
            .map(|p| if causal { p.c_causal } else { p.c })
            .collect(),
        r: res
            .poses
            .iter()
            .map(|p| if causal { p.r_causal } else { p.r })
            .collect(),
        timestamps: Vec::new(),
    }
}

/// An experiment over the selected flights (`run.py main`) with the cohort
/// summary in `OUTPUT/summary.json`.
pub fn run_experiment(args: &ExperimentArgs, models: &Models, quiet: bool) -> Result<()> {
    ensure!(
        EXPERIMENTS.contains(&args.experiment.as_str()),
        "experiment: one of {EXPERIMENTS:?}"
    );
    ensure!(
        args.dsm_condition == "clean" || args.experiment == "dsm",
        "choose dsm to apply a DSM perturbation"
    );
    ensure!(
        !((args.dop_year.is_some() || args.dop_gsd.is_some())
            && (args.fresh_start || args.experiment == "dsm")),
        "use the shared first-frame initialization for DOP interventions"
    );
    let mut cohorts: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    for case in flights()? {
        if args.dataset.as_ref().is_some_and(|d| *d != case.dataset)
            || args.scene.as_ref().is_some_and(|s| *s != case.scene)
        {
            continue;
        }
        let scores = run_flight(args, &case, models, quiet)?;
        if let Some(s) = scores {
            cohorts.entry(case.dataset.clone()).or_default().push(s);
        } else {
            cohorts.entry(case.dataset.clone()).or_default();
        }
    }
    ensure!(!cohorts.is_empty(), "no matching flights");
    if args.no_score {
        return Ok(());
    }
    let mut report = serde_json::Map::new();
    for (dataset, rows) in cohorts {
        let mut d = serde_json::Map::new();
        for s in ["causal", "final"] {
            let v: Vec<Value> = rows.iter().map(|r| r[s].clone()).collect();
            d.insert(s.into(), aggregate(&v)?);
        }
        report.insert(dataset, Value::Object(d));
    }
    std::fs::create_dir_all(&args.output)?;
    std::fs::write(
        args.output.join("summary.json"),
        serde_json::to_string_pretty(&Value::Object(report))? + "\n",
    )?;
    Ok(())
}

/// The paired studies (`studies.py`): variants `(folder, experiment, edit)`.
pub fn study_variants(study: &str) -> Result<Vec<(String, String, ExperimentEdit)>> {
    let v = |folder: &str, exp: &str, e: ExperimentEdit| (folder.to_string(), exp.to_string(), e);
    Ok(match study {
        "sensors" => ["localization", "no-altitude", "no-imu", "no-sensors"]
            .iter()
            .map(|n| v(n, n, ExperimentEdit::None))
            .collect(),
        "map-constraints" => [
            "localization",
            "landmarks-only",
            "pose-only",
            "map-at-start",
        ]
        .iter()
        .map(|n| v(n, n, ExperimentEdit::None))
        .collect(),
        "map-quality" => vec![
            v("native", "localization", ExperimentEdit::None),
            v("year-2022", "localization", ExperimentEdit::DopYear(2022)),
            v("year-2016", "localization", ExperimentEdit::DopYear(2016)),
            v("gsd-0.5", "localization", ExperimentEdit::DopGsd(0.5)),
            v("gsd-1.5", "localization", ExperimentEdit::DopGsd(1.5)),
        ],
        "sensitivity" => {
            let mut out = vec![
                v("dop", "localization", ExperimentEdit::None),
                v("clean-dsm", "dsm", ExperimentEdit::None),
            ];
            for (kind, level) in [
                ("shift", 5.0),
                ("noise", 3.0),
                ("patch", 15.0),
                ("patch", -15.0),
            ] {
                out.push(v(
                    &format!("dsm-{kind}-{}", level as i64),
                    "dsm",
                    ExperimentEdit::Dsm(kind.into(), level),
                ));
            }
            for cue in ["initial-tilt", "imu-axes"] {
                for angle in [-3.0, -1.0, 1.0, 3.0] {
                    let e = if cue == "initial-tilt" {
                        ExperimentEdit::InitialTilt(angle)
                    } else {
                        ExperimentEdit::ImuAxes(angle)
                    };
                    out.push(v(&format!("{cue}-{}", angle as i64), "localization", e));
                }
            }
            out
        }
        "runtime" => vec![
            v("sync", "sync", ExperimentEdit::None),
            v("async", "async", ExperimentEdit::None),
        ],
        other => bail!(
            "study: sensors, map-constraints, map-quality, sensitivity or runtime (got {other})"
        ),
    })
}

/// A study variant's change to the experiment arguments.
#[derive(Debug, Clone)]
pub enum ExperimentEdit {
    None,
    DopYear(i64),
    DopGsd(f64),
    Dsm(String, f64),
    InitialTilt(f64),
    ImuAxes(f64),
}

/// Runs a study over its cohort and writes each variant's `summary.json`.
#[allow(clippy::too_many_arguments)]
pub fn run_study(
    study: &str,
    data: &Path,
    output: &Path,
    dataset: Option<&str>,
    scene: Option<&str>,
    limit: Option<i64>,
    models: &Models,
    quiet: bool,
) -> Result<()> {
    let cohorts: Value = serde_json::from_str(STUDY_FLIGHTS)?;
    let mut selected: Vec<Flight> = flights()?
        .into_iter()
        .filter(|f| dataset.is_none_or(|d| d == f.dataset) && scene.is_none_or(|s| s == f.scene))
        .collect();
    let in_cohort = |key: &str, f: &Flight| {
        cohorts[key][&f.dataset]
            .as_array()
            .is_some_and(|a| a.iter().any(|s| s.as_str() == Some(&f.scene)))
    };
    match study {
        "sensitivity" => selected.retain(|f| in_cohort("sensitivity", f)),
        "runtime" => selected.retain(|f| in_cohort("timing", f)),
        "map-quality" => selected.retain(|f| f.dataset == "MultiFly"),
        _ => {}
    }
    ensure!(
        !selected.is_empty(),
        "no flights selected for the requested study"
    );
    for (folder, experiment, edit) in study_variants(study)? {
        let mut args = ExperimentArgs {
            experiment,
            data: data.to_path_buf(),
            output: output.join(&folder),
            dataset: None,
            scene: None,
            limit,
            fresh_start: false,
            no_score: false,
            visualize: false,
            dop_year: None,
            dop_gsd: None,
            dsm_condition: "clean".into(),
            dsm_level: 0.0,
            initial_tilt: 0.0,
            imu_axes: 0.0,
        };
        match &edit {
            ExperimentEdit::None => {}
            ExperimentEdit::DopYear(y) => args.dop_year = Some(*y),
            ExperimentEdit::DopGsd(g) => args.dop_gsd = Some(*g),
            ExperimentEdit::Dsm(k, l) => {
                args.dsm_condition = k.clone();
                args.dsm_level = *l;
            }
            ExperimentEdit::InitialTilt(a) => args.initial_tilt = *a,
            ExperimentEdit::ImuAxes(a) => args.imu_axes = *a,
        }
        let mut by_dataset: BTreeMap<String, Vec<Value>> = BTreeMap::new();
        for case in &selected {
            if let Some(s) = run_flight(&args, case, models, quiet)? {
                by_dataset.entry(case.dataset.clone()).or_default().push(s);
            }
        }
        let mut summary = serde_json::Map::new();
        for (d, rows) in by_dataset {
            let mut m = serde_json::Map::new();
            for s in ["causal", "final"] {
                m.insert(
                    s.into(),
                    aggregate(&rows.iter().map(|r| r[s].clone()).collect::<Vec<_>>())?,
                );
            }
            summary.insert(d, Value::Object(m));
        }
        std::fs::create_dir_all(&args.output)?;
        std::fs::write(
            args.output.join("summary.json"),
            serde_json::to_string_pretty(&Value::Object(summary))? + "\n",
        )?;
    }
    Ok(())
}

/// Options of the startup experiment (`startup.py`).
#[derive(Debug, Clone)]
pub struct StartupArgs {
    pub scene: PathBuf,
    pub agl_range: Option<(f64, f64)>,
    pub delayed: bool,
    pub benchmark_inputs: bool,
    pub index: PathBuf,
    pub dop_year: Option<i64>,
    pub index_only: bool,
    pub output: Option<PathBuf>,
    pub score: bool,
    pub start: Option<i64>,
    pub end: Option<i64>,
    pub altitude_sigma: f64,
}

/// Retrieval startup on a prepared scene (`startup.py`), optionally scored
/// with the time to a first correct pose.
pub fn run_startup(
    a: &StartupArgs,
    models: &Models,
    dinov2: &Path,
    romav2: &Path,
    device: rlx_runtime::Device,
    quiet: bool,
) -> Result<()> {
    let spec = if a.benchmark_inputs {
        ensure!(
            a.delayed && a.dop_year.is_none(),
            "prepared delayed inputs select the map and startup strategy"
        );
        Some(read_json(&a.scene.join("startup.json"))?)
    } else {
        None
    };
    let range = match (a.agl_range, &spec) {
        (Some(r), _) => r,
        (None, Some(s)) => {
            let r = floats(&s["agl_range"]);
            ensure!(r.len() == 2, "startup.json agl_range needs two values");
            (r[0], r[1])
        }
        _ => bail!("supply an increasing, positive AGL range"),
    };
    ensure!(
        range.0 > 0.0 && range.1 > range.0,
        "supply an increasing, positive AGL range"
    );
    ensure!(
        a.index_only || a.output.is_some(),
        "provide an output folder to run the flight"
    );
    let scene = Scene::open(&a.scene)?;
    let stream = SensorStream::load(&a.scene.join(if spec.is_some() {
        "startup_sensors.npz"
    } else {
        "sensors.npz"
    }))?;
    let ortho = if let Some(s) = &spec {
        let b = floats(&s["bounds"]);
        ensure!(b.len() == 4, "startup.json bounds need four values");
        let file = a
            .scene
            .join(s["map"].as_str().context("startup.json without map")?);
        if let Some(sha) = s["map_sha256"].as_str() {
            ensure!(
                crate::datasets::sha256_file(&file)? == sha,
                "orthophoto does not match the prepared map: {}",
                file.display()
            );
        }
        Orthophoto::from_image(
            &file,
            [b[0], b[1], b[2], b[3]],
            s["gsd"].as_f64().context("gsd")?,
        )?
    } else {
        scene.orthophoto_kind("any", a.dop_year)?
    };
    let ortho = Arc::new(ortho);
    let start = a.start.unwrap_or_else(|| {
        spec.as_ref()
            .and_then(|s| s["start"].as_i64())
            .unwrap_or(stream.frames[0])
    });
    let end = a.end.unwrap_or_else(|| {
        spec.as_ref()
            .and_then(|s| s["end"].as_i64())
            .unwrap_or(*stream.frames.last().unwrap() + 1)
    });
    crate::pipeline::check_interval(&stream, start, end, None)?;
    let cfg = DopInitConfig {
        agl_range_m: range,
        ..Default::default()
    };
    let mut localizer = DopLocalizer::new(
        ortho.clone(),
        scene.k,
        scene.size,
        cfg,
        dinov2,
        &a.index,
        device,
    )?;
    let t = std::time::Instant::now();
    let mut log = |s: &str| {
        if !quiet {
            eprintln!("{s}")
        }
    };
    localizer.build(&mut log)?;
    println!("{}", json!({"index_s": t.elapsed().as_secs_f64()}));
    if a.index_only {
        return Ok(());
    }
    let output = a.output.clone().unwrap();
    let frames = scene_frames(&scene)?;
    models.prepare(ortho.clone(), scene.k, scene.size, None, 0);
    let opt = RunOptions {
        altitude_sigma: a.altitude_sigma,
        ..Default::default()
    };
    let roma = RomaV2::load(romav2, Setting::Turbo, device)?;
    let result = if a.delayed {
        run_delayed(
            &stream,
            &frames,
            models.matcher.clone(),
            localizer,
            roma,
            start..end,
            &opt,
            |_, _| {},
        )?
    } else {
        let mut roma = roma;
        let img = frames.frame(start)?;
        let fp = crate::startup::estimate_first_pose(&mut localizer, &mut roma, &img, &mut log)?;
        drop((localizer, roma));
        run(
            &stream,
            &frames,
            models.matcher.clone(),
            start..end,
            Start::Retrieved(fp),
            None,
            &opt,
            |_, _| {},
        )?
    };
    result.save(&output)?;
    if a.score {
        let bench = read_json(&a.scene.join("benchmark.json"))?;
        let mut off = floats(&bench["offset"]);
        ensure!(off.len() == 3, "benchmark.json offset needs three values");
        if let Some(s) = &spec {
            let xy = floats(&s["reference_xy_offset"]);
            ensure!(xy.len() == 2, "reference_xy_offset needs two values");
            off[0] = xy[0];
            off[1] = xy[1];
        }
        let off = Vec3::new(off[0], off[1], off[2]);
        let reference = Trajectory::load(&a.scene.join("reference.npz"), "")?;
        let pred = result_trajectory(&result, true);
        let mut m = score(&pred, &reference, start, end, off)?;
        let init = initialization_score(&pred, &reference, start, end, &|f| stream.time(f), off)?;
        for (k, v) in init.as_object().unwrap() {
            m[k] = v.clone();
        }
        std::fs::write(
            output.join("scores.json"),
            serde_json::to_string_pretty(&m)? + "\n",
        )?;
        println!("{m}");
    }
    if a.delayed {
        println!(
            "{}",
            json!({"aligned": result.timing["aligned"], "first_map_pose": result.timing["first_map_pose"], "poses": result.timing["poses"]})
        );
    }
    Ok(())
}

// ------------------------------------------------------------------ geometry check

const GK: [[f64; 3]; 3] = [[700.0, 0.0, 640.0], [0.0, 700.0, 480.0], [0.0, 0.0, 1.0]];

fn gk() -> Mat3 {
    Mat3::from_row_slice(&GK.concat())
}

fn grot() -> Mat3 {
    Mat3::from_diagonal(&Vec3::new(1.0, -1.0, -1.0))
}

fn project(c: &Vec3, p: &Vec3) -> Vec2 {
    let uv = gk() * (grot().transpose() * (p - c));
    Vec2::new(uv.x / uv.z, uv.y / uv.z)
}

fn rank(m: &nalgebra::DMatrix<f64>) -> usize {
    m.clone().svd(false, false).rank(1e-8)
}

/// The flat-scene tilt predictions of Supplement A (`check_geometry.py`):
/// a tilt of a flat scene changes neither images nor map positions, the
/// relative altitude constrains it by the path's shape (rank 0 hovering, 1
/// straight, 2 turning), gravity constrains both axes, and the shared
/// height parameterization equals the Cartesian residuals.
pub fn check_geometry() -> Result<Value> {
    let paths: [(&str, [[f64; 2]; 4]); 3] = [
        ("hover", [[0.0; 2]; 4]),
        (
            "straight",
            [[-15.0, 0.0], [-5.0, 0.0], [5.0, 0.0], [15.0, 0.0]],
        ),
        (
            "turn",
            [[-15.0, -10.0], [15.0, -10.0], [-15.0, 10.0], [15.0, 10.0]],
        ),
    ];
    let vertical = Vec3::z();
    let (k, r) = (gk(), grot());
    let mut cases = 0;
    let (mut max_image, mut max_alt, mut max_param) = (0f64, 0f64, 0f64);
    let mut ranks = serde_json::Map::new();
    let mut gravity_rank = 0;
    for seed in 0..20u64 {
        let mut rng = StdRng::seed_from_u64(seed);
        let u = Uniform::new(-25.0, 25.0);
        let points: Vec<Vec3> = (0..30)
            .map(|_| Vec3::new(u.sample(&mut rng), u.sample(&mut rng), 0.0))
            .collect();
        let mut rng2 = StdRng::seed_from_u64(seed + 100);
        let nd = Normal::new(0.0, 0.2).unwrap();
        let correction: Vec<Vec3> = (0..30)
            .map(|_| {
                Vec3::new(
                    nd.sample(&mut rng2),
                    nd.sample(&mut rng2),
                    nd.sample(&mut rng2),
                )
            })
            .collect();
        for (name, horizontal) in &paths {
            let centers: Vec<Vec3> = horizontal
                .iter()
                .map(|h| Vec3::new(h[0], h[1], 100.0))
                .collect();
            // tilt modes about the x and y axes
            let mut camera_modes = Vec::new();
            let mut point_modes = Vec::new();
            let mut gravity = nalgebra::DMatrix::<f64>::zeros(3, 2);
            for (ai, axis) in [Vec3::x(), Vec3::y()].iter().enumerate() {
                let datum = axis.cross(&centers[0]).z * vertical;
                camera_modes.push(
                    centers
                        .iter()
                        .map(|c| axis.cross(c) - datum)
                        .collect::<Vec<_>>(),
                );
                point_modes.push(
                    points
                        .iter()
                        .map(|p| axis.cross(p) - datum)
                        .collect::<Vec<_>>(),
                );
                gravity.set_column(ai, &(r.transpose() * vertical.cross(axis)));
            }
            gravity_rank = rank(&gravity);
            ensure!(gravity_rank == 2, "gravity tilt rank {gravity_rank}");
            for soft_xy in [false, true] {
                for (ai, axis) in [Vec3::x(), Vec3::y()].iter().enumerate() {
                    let mut changes = point_modes[ai].clone();
                    let map_derivative = changes
                        .iter()
                        .map(|c| (c.x / 0.5).abs().max((c.y / 0.5).abs()))
                        .fold(0.0, f64::max);
                    ensure!(map_derivative < 1e-8, "flat-scene tilt moves map positions");
                    if !soft_xy {
                        for c in &mut changes {
                            c.x = 0.0;
                            c.y = 0.0;
                        }
                    }
                    for (center, change) in centers.iter().zip(&camera_modes[ai]) {
                        for (p, pc) in points.iter().zip(&changes) {
                            let ray = p - center;
                            let image = k * (r.transpose() * ray);
                            let ray_change = pc - change - axis.cross(&ray);
                            let ch = k * (r.transpose() * ray_change);
                            for d in 0..2 {
                                let v = (ch[d] - image[d] * ch.z / image.z) / image.z;
                                max_image = max_image.max(v.abs());
                            }
                        }
                    }
                }
                let rel = |cs: &[Vec3]| -> Vec<f64> {
                    cs[1..].iter().map(|c| (c.z - cs[0].z) / 0.5).collect()
                };
                let mut measured = nalgebra::DMatrix::<f64>::zeros(3, 2);
                let step = 1e-5;
                for m in 0..2 {
                    let plus: Vec<Vec3> = centers
                        .iter()
                        .zip(&camera_modes[m])
                        .map(|(c, d)| c + step * d)
                        .collect();
                    let minus: Vec<Vec3> = centers
                        .iter()
                        .zip(&camera_modes[m])
                        .map(|(c, d)| c - step * d)
                        .collect();
                    let (a, b) = (rel(&plus), rel(&minus));
                    for i in 0..3 {
                        measured[(i, m)] = (a[i] - b[i]) / (2.0 * step);
                    }
                }
                for i in 0..3 {
                    let d = Vec2::new(
                        horizontal[i + 1][0] - horizontal[0][0],
                        horizontal[i + 1][1] - horizontal[0][1],
                    );
                    let expected = [d.y / 0.5, -d.x / 0.5];
                    for m in 0..2 {
                        max_alt = max_alt.max((measured[(i, m)] - expected[m]).abs());
                    }
                }
                let rk = rank(&measured);
                let want = match *name {
                    "hover" => 0,
                    "straight" => 1,
                    _ => 2,
                };
                ensure!(rk == want, "{name}: altitude tilt rank {rk}");
                ranks.insert(name.to_string(), json!(rk));
                if soft_xy {
                    // conventional Cartesian residuals vs the shared XY + height ones
                    let mut diff = 0f64;
                    for c in &centers {
                        for (p, d) in points.iter().zip(&correction) {
                            let obs = project(c, p);
                            let conv = project(c, &(p + d)) - obs;
                            let mapped = p.xy() + d.xy();
                            let cp = r.transpose()
                                * Vec3::new(mapped.x - c.x, mapped.y - c.y, d.z - c.z);
                            let h = k * cp;
                            let shared = Vec2::new(h.x / h.z, h.y / h.z) - obs;
                            diff = diff.max((conv - shared).abs().max());
                        }
                    }
                    max_param = max_param.max(diff);
                }
                cases += 1;
            }
        }
    }
    ensure!(
        max_image < 1e-8 && max_alt < 1e-7 && max_param < 1e-10,
        "geometry check failed: image {max_image}, altitude {max_alt}, parameterization {max_param}"
    );
    Ok(json!({
        "cases": cases,
        "flat_scene_map_and_image_derivative": max_image,
        "altitude_derivative_error": max_alt,
        "cartesian_residual_difference": max_param,
        "altitude_tilt_rank": ranks,
        "gravity_tilt_rank": gravity_rank,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_check_holds() {
        let v = check_geometry().unwrap();
        assert_eq!(v["cases"], 120);
        assert_eq!(v["altitude_tilt_rank"]["turn"], 2);
    }

    #[test]
    fn flights_and_studies_parse() {
        let f = flights().unwrap();
        assert_eq!(f.len(), 36);
        assert_eq!(study_variants("sensitivity").unwrap().len(), 14);
    }
}
