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

//! Subcommands of `rlx-orthoslam` around the localization run: scoring,
//! experiments, data preparation and the baselines.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::{Value, json};

use crate::evaluation::{self, Stream, Trajectory};
use crate::experiments::{self, ExperimentArgs, Models, StartupArgs};
use crate::lie::Vec3;

/// Flags of a subcommand: `--name value...` pairs, bare switches and
/// positional arguments.
pub struct Flags {
    pub positional: Vec<String>,
    values: HashMap<String, Vec<String>>,
    switches: Vec<String>,
}

impl Flags {
    /// `arity` gives the number of values of each valued flag; every other
    /// `--flag` is a switch.
    pub fn parse(args: &[String], arity: &[(&str, usize)]) -> Result<Self> {
        let mut f = Flags {
            positional: Vec::new(),
            values: HashMap::new(),
            switches: Vec::new(),
        };
        let mut i = 0;
        while i < args.len() {
            let a = &args[i];
            if let Some(name) = a.strip_prefix("--") {
                if let Some((_, n)) = arity.iter().find(|(k, _)| *k == name) {
                    ensure!(i + n < args.len(), "--{name} needs {n} value(s)");
                    f.values
                        .entry(name.to_string())
                        .or_default()
                        .extend(args[i + 1..=i + n].iter().cloned());
                    i += n + 1;
                } else {
                    f.switches.push(name.to_string());
                    i += 1;
                }
            } else {
                f.positional.push(a.clone());
                i += 1;
            }
        }
        Ok(f)
    }

    pub fn switch(&self, name: &str) -> bool {
        self.switches.iter().any(|s| s == name)
    }

    pub fn str(&self, name: &str) -> Option<&str> {
        self.values
            .get(name)
            .and_then(|v| v.last())
            .map(String::as_str)
    }

    pub fn all(&self, name: &str) -> Vec<String> {
        self.values.get(name).cloned().unwrap_or_default()
    }

    pub fn path(&self, name: &str) -> Option<PathBuf> {
        self.str(name).map(PathBuf::from)
    }

    pub fn req_path(&self, name: &str) -> Result<PathBuf> {
        self.path(name)
            .ok_or_else(|| anyhow!("--{name} is required"))
    }

    pub fn f64(&self, name: &str) -> Result<Option<f64>> {
        self.str(name)
            .map(|s| {
                s.parse::<f64>()
                    .with_context(|| format!("--{name}: number"))
            })
            .transpose()
    }

    pub fn i64(&self, name: &str) -> Result<Option<i64>> {
        self.str(name)
            .map(|s| {
                s.parse::<i64>()
                    .with_context(|| format!("--{name}: integer"))
            })
            .transpose()
    }

    pub fn f64s(&self, name: &str) -> Result<Vec<f64>> {
        self.values
            .get(name)
            .into_iter()
            .flatten()
            .map(|s| {
                s.parse::<f64>()
                    .with_context(|| format!("--{name}: number"))
            })
            .collect()
    }

    pub fn pos(&self, i: usize, what: &str) -> Result<PathBuf> {
        self.positional
            .get(i)
            .map(PathBuf::from)
            .ok_or_else(|| anyhow!("missing {what}"))
    }

    /// Rejects switches outside `allowed`.
    pub fn only(&self, allowed: &[&str]) -> Result<()> {
        for s in &self.switches {
            ensure!(allowed.contains(&s.as_str()), "unknown option --{s}");
        }
        Ok(())
    }
}

fn offset(f: &Flags) -> Result<Vec3> {
    let o = f.f64s("offset")?;
    Ok(match o.len() {
        0 => Vec3::zeros(),
        3 => Vec3::new(o[0], o[1], o[2]),
        _ => bail!("--offset needs three values"),
    })
}

fn print(v: &Value) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(v)?);
    Ok(())
}

pub(crate) fn default_weight(name: &str) -> PathBuf {
    rlx_ir::env::read_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default()
        .join(".cache/rlx-orthoslam")
        .join(name)
}

fn models(f: &Flags) -> Result<(Models, rlx_runtime::Device)> {
    let device = rlx_cli::parse_standard_device("orthoslam", f.str("device").unwrap_or("cpu"))?;
    let weights = f
        .path("weights")
        .or_else(|| f.path("checkpoint"))
        .unwrap_or_else(|| default_weight("flexglue.pth"));
    ensure!(
        weights.is_file(),
        "FlexGlue weights not found at {} (--weights)",
        weights.display()
    );
    let size = f.i64("size")?.unwrap_or(640) as usize;
    Ok((Models::new(&weights, size, device)?, device))
}

const MODEL_FLAGS: [(&str, usize); 5] = [
    ("weights", 1),
    ("checkpoint", 1),
    ("device", 1),
    ("size", 1),
    ("output", 1),
];

/// The subcommands; `None` when `args[0]` is not one (a localization run).
pub fn dispatch(args: &[String]) -> Option<Result<()>> {
    let (cmd, rest) = args.split_first()?;
    let r = match cmd.as_str() {
        "score" => score(rest),
        "height" => height(rest),
        "orientation" => orientation(rest),
        "runtime-summary" => runtime_summary(rest),
        "experiment" => experiment(rest),
        "study" => study(rest),
        "startup" => startup(rest),
        "check-geometry" => print(&match experiments::check_geometry() {
            Ok(v) => v,
            Err(e) => return Some(Err(e)),
        }),
        "prepare-map" => prepare_map(rest),
        "prepare-sensors" => prepare_sensors(rest),
        "assemble" => assemble(rest),
        "verify" => verify(rest),
        "multifly-prepare" => multifly_prepare(rest),
        "multifly-history" => multifly_history(rest),
        "baseline" => crate::baselines::cli::run(rest),
        _ => return None,
    };
    Some(r)
}

pub const SUBCOMMANDS: &str = "\
SUBCOMMANDS:
  score TRAJ REFERENCE --start N --end N [--offset X Y Z] [--stream causal|final] [--offline [--max-gap N]]
  height GEOMETRY DESCRIPTOR REFERENCE [--offset X Y Z]
  orientation TRAJ [--reference REFERENCE]
  runtime-summary DIR
  experiment NAME --data DIR --output DIR [--dataset D] [--scene S] [--limit N] [--fresh-start] [--no-score]
             [--visualize] [--dop-year Y] [--dop-gsd G] [--dsm-condition clean|shift|noise|patch --dsm-level L]
             [--initial-tilt DEG] [--imu-axes DEG]
  study sensors|map-constraints|map-quality|sensitivity|runtime --data DIR --output DIR [--dataset D] [--scene S] [--limit N]
  startup SCENE --index DIR [--agl-range LO HI] [--strategy first-frame|delayed] [--benchmark-inputs] [--dop-year Y]
          [--index-only] [--output DIR] [--score] [--start N] [--end N] [--altitude-sigma M]
  check-geometry
  prepare-map SOURCE.tif SCENE [--name N] [--origin X Y] [--year Y] [--true-dop] [--dsm]
  prepare-sensors CAMERA.csv IMU.csv CALIBRATION.json OUTPUT.npz
  assemble MovingDrone|UAVScenes|MultiFly SOURCE DATA [--scene S ...]
  verify DATA
  multifly-prepare SOURCE FLIGHT OUTPUT [--calibration FILE]
  multifly-history SCENE [--year 2016 --year 2022]
  baseline METHOD ...        (see `rlx-orthoslam baseline --help`)
  Model options of experiment/study/startup: --weights, --device, --size (and --dinov2, --romav2).
";

fn score(args: &[String]) -> Result<()> {
    let f = Flags::parse(
        args,
        &[
            ("start", 1),
            ("end", 1),
            ("offset", 3),
            ("stream", 1),
            ("max-gap", 1),
        ],
    )?;
    f.only(&["offline"])?;
    let stream = match f.str("stream").unwrap_or("causal") {
        "causal" => Stream::Causal,
        "final" => Stream::Final,
        o => bail!("--stream: causal|final (got {o})"),
    };
    let mut pred = evaluation::load_prediction(&f.pos(0, "TRAJECTORY")?, stream)?;
    let reference = Trajectory::load(&f.pos(1, "REFERENCE")?, "")?;
    let (start, end) = (
        f.i64("start")?.context("--start is required")?,
        f.i64("end")?.context("--end is required")?,
    );
    if f.switch("offline") {
        let ts = (!reference.timestamps.is_empty()).then_some(&reference.timestamps[..]);
        pred = evaluation::interpolate(&pred, start, end, f.i64("max-gap")?, ts)?;
    }
    print(&evaluation::score(
        &pred,
        &reference,
        start,
        end,
        offset(&f)?,
    )?)
}

fn height(args: &[String]) -> Result<()> {
    let f = Flags::parse(args, &[("offset", 3)])?;
    f.only(&[])?;
    let points = evaluation::geometry_points(&f.pos(0, "GEOMETRY")?, offset(&f)?)?;
    let support: Value = serde_json::from_str(&std::fs::read_to_string(f.pos(1, "DESCRIPTOR")?)?)?;
    let reference = crate::npz::read_npz(&f.pos(2, "REFERENCE")?)?;
    print(&evaluation::height_metrics(&points, &support, &reference)?)
}

fn orientation(args: &[String]) -> Result<()> {
    let f = Flags::parse(args, &[("reference", 1)])?;
    f.only(&[])?;
    print(&evaluation::orientation_and_tracking(
        &f.pos(0, "TRAJECTORY")?,
        f.path("reference").as_deref(),
    )?)
}

fn runtime_summary(args: &[String]) -> Result<()> {
    let f = Flags::parse(args, &[])?;
    print(&evaluation::runtime_summary(&f.pos(0, "DIRECTORY")?)?)
}

fn experiment_args(
    f: &Flags,
    experiment: &str,
    data: PathBuf,
    output: PathBuf,
) -> Result<ExperimentArgs> {
    Ok(ExperimentArgs {
        experiment: experiment.into(),
        data,
        output,
        dataset: f.str("dataset").map(Into::into),
        scene: f.str("scene").map(Into::into),
        limit: f.i64("limit")?,
        fresh_start: f.switch("fresh-start"),
        no_score: f.switch("no-score"),
        visualize: f.switch("visualize"),
        dop_year: f.i64("dop-year")?,
        dop_gsd: f.f64("dop-gsd")?,
        dsm_condition: f.str("dsm-condition").unwrap_or("clean").into(),
        dsm_level: f.f64("dsm-level")?.unwrap_or(0.0),
        initial_tilt: f.f64("initial-tilt")?.unwrap_or(0.0),
        imu_axes: f.f64("imu-axes")?.unwrap_or(0.0),
    })
}

const EXPERIMENT_FLAGS: [(&str, usize); 13] = [
    ("data", 1),
    ("dataset", 1),
    ("scene", 1),
    ("limit", 1),
    ("dop-year", 1),
    ("dop-gsd", 1),
    ("dsm-condition", 1),
    ("dsm-level", 1),
    ("initial-tilt", 1),
    ("imu-axes", 1),
    ("weights", 1),
    ("checkpoint", 1),
    ("device", 1),
];

fn flags_with(
    base: &[(&'static str, usize)],
    extra: &[(&'static str, usize)],
) -> Vec<(&'static str, usize)> {
    base.iter().chain(extra).copied().collect()
}

fn experiment(args: &[String]) -> Result<()> {
    let f = Flags::parse(
        args,
        &flags_with(&EXPERIMENT_FLAGS, &[("output", 1), ("size", 1)]),
    )?;
    f.only(&["fresh-start", "no-score", "visualize", "quiet"])?;
    let name = f
        .positional
        .first()
        .context("missing experiment name")?
        .clone();
    let a = experiment_args(&f, &name, f.req_path("data")?, f.req_path("output")?)?;
    let (m, _) = models(&f)?;
    experiments::run_experiment(&a, &m, f.switch("quiet"))
}

fn study(args: &[String]) -> Result<()> {
    let f = Flags::parse(
        args,
        &flags_with(
            &MODEL_FLAGS,
            &[("data", 1), ("dataset", 1), ("scene", 1), ("limit", 1)],
        ),
    )?;
    f.only(&["quiet"])?;
    let name = f.positional.first().context("missing study name")?;
    let (m, _) = models(&f)?;
    experiments::run_study(
        name,
        &f.req_path("data")?,
        &f.req_path("output")?,
        f.str("dataset"),
        f.str("scene"),
        f.i64("limit")?,
        &m,
        f.switch("quiet"),
    )
}

fn startup(args: &[String]) -> Result<()> {
    let f = Flags::parse(
        args,
        &flags_with(
            &MODEL_FLAGS,
            &[
                ("agl-range", 2),
                ("strategy", 1),
                ("index", 1),
                ("dop-year", 1),
                ("start", 1),
                ("end", 1),
                ("altitude-sigma", 1),
                ("dinov2", 1),
                ("romav2", 1),
            ],
        ),
    )?;
    f.only(&["benchmark-inputs", "index-only", "score", "quiet"])?;
    let r = f.f64s("agl-range")?;
    let a = StartupArgs {
        scene: f.pos(0, "SCENE")?,
        agl_range: (r.len() == 2).then(|| (r[0], r[1])),
        delayed: match f.str("strategy").unwrap_or("first-frame") {
            "first-frame" => false,
            "delayed" => true,
            o => bail!("--strategy: first-frame|delayed (got {o})"),
        },
        benchmark_inputs: f.switch("benchmark-inputs"),
        index: f.req_path("index")?,
        dop_year: f.i64("dop-year")?,
        index_only: f.switch("index-only"),
        output: f.path("output"),
        score: f.switch("score"),
        start: f.i64("start")?,
        end: f.i64("end")?,
        altitude_sigma: f.f64("altitude-sigma")?.unwrap_or(0.5),
    };
    let (m, device) = models(&f)?;
    let dinov2 = f
        .path("dinov2")
        .unwrap_or_else(|| default_weight("dinov2_vitl14_pretrain.pth"));
    let romav2 = f
        .path("romav2")
        .unwrap_or_else(|| default_weight("romav2.pt"));
    experiments::run_startup(&a, &m, &dinov2, &romav2, device, f.switch("quiet"))
}

fn prepare_map(args: &[String]) -> Result<()> {
    let f = Flags::parse(args, &[("name", 1), ("origin", 2), ("year", 1)])?;
    f.only(&["true-dop", "dsm"])?;
    let o = f.f64s("origin")?;
    crate::datasets::prepare_map::prepare(
        &f.pos(0, "SOURCE")?,
        &f.pos(1, "SCENE")?,
        f.str("name").unwrap_or("orthophoto"),
        if o.len() == 2 {
            [o[0], o[1]]
        } else {
            [0.0, 0.0]
        },
        f.i64("year")?.unwrap_or(0),
        f.switch("true-dop"),
        f.switch("dsm"),
    )
}

fn prepare_sensors(args: &[String]) -> Result<()> {
    let f = Flags::parse(args, &[])?;
    crate::datasets::prepare_sensors::prepare(
        &f.pos(0, "CAMERA")?,
        &f.pos(1, "IMU")?,
        &f.pos(2, "CALIBRATION")?,
        &f.pos(3, "OUTPUT")?,
    )
}

fn assemble(args: &[String]) -> Result<()> {
    let f = Flags::parse(args, &[("scene", 1)])?;
    let dataset = f.positional.first().context("missing dataset")?;
    crate::datasets::assemble(
        dataset,
        &f.pos(1, "SOURCE")?,
        &f.pos(2, "DATA")?,
        &f.all("scene"),
    )
}

fn verify(args: &[String]) -> Result<()> {
    let f = Flags::parse(args, &[])?;
    println!(
        "Verified {} prepared files",
        crate::datasets::verify(&f.pos(0, "DATA")?)?
    );
    Ok(())
}

fn multifly_prepare(args: &[String]) -> Result<()> {
    let f = Flags::parse(args, &[("calibration", 1)])?;
    let flight = f.positional.get(1).context("missing flight")?;
    ensure!(
        crate::datasets::multifly::FLIGHTS.contains(&flight.as_str()),
        "flight: one of {:?}",
        crate::datasets::multifly::FLIGHTS
    );
    let cal: Value = match f.path("calibration") {
        Some(p) => serde_json::from_str(&std::fs::read_to_string(p)?)?,
        None => serde_json::from_str(crate::datasets::multifly::ALIGNMENT)?,
    };
    crate::datasets::multifly::prepare(
        flight,
        &f.pos(0, "SOURCE")?,
        &f.pos(2, "OUTPUT")?,
        &cal,
        false,
    )?;
    print(&json!({"prepared": flight}))
}

fn multifly_history(args: &[String]) -> Result<()> {
    let f = Flags::parse(args, &[("year", 1)])?;
    let years: Vec<i64> = match f.all("year") {
        v if v.is_empty() => vec![2016, 2022],
        v => v
            .iter()
            .map(|y| y.parse().context("--year"))
            .collect::<Result<_>>()?,
    };
    for y in years {
        ensure!(y == 2016 || y == 2022, "--year: 2016 or 2022");
        crate::datasets::multifly::download_history(&f.pos(0, "SCENE")?, y)?;
    }
    Ok(())
}

/// Reads a JSON file.
pub fn read_json(p: &Path) -> Result<Value> {
    Ok(serde_json::from_str(
        &std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?,
    )?)
}
