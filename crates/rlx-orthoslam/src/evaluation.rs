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

//! Benchmark scoring (`evaluation.py`, `scripts/evaluation/`): pose errors
//! on the requested frame grid, cohort aggregates, time to a first correct
//! pose, interpolation of offline samples, height errors of reconstructed
//! points, orientation and map-track summaries, and runtime summaries.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, anyhow, ensure};
use serde_json::{Value, json};

use crate::lie::{Mat3, SO3, Vec3};
use crate::npz::{self, Array};

/// Poses on a frame grid: `C` camera centres, `R` camera-to-world.
#[derive(Debug, Clone, Default)]
pub struct Trajectory {
    pub frames: Vec<i64>,
    pub c: Vec<Vec3>,
    pub r: Vec<Mat3>,
    /// Optional per-frame timestamps (references).
    pub timestamps: Vec<f64>,
}

pub(crate) fn rows3(a: &Array) -> Result<Vec<Vec3>> {
    Ok(a.as_f64()?
        .as_chunks::<3>()
        .0
        .iter()
        .map(|v| Vec3::new(v[0], v[1], v[2]))
        .collect())
}

pub(crate) fn mats(a: &Array) -> Result<Vec<Mat3>> {
    Ok(a.as_f64()?
        .as_chunks::<9>()
        .0
        .iter()
        .map(|v| Mat3::from_row_slice(v))
        .collect())
}

impl Trajectory {
    /// The `prefix` stream (`""` or `"causal_"`) of a trajectory or reference
    /// archive; a reference without `frames` covers frames `0..n`.
    pub fn from_arrays(a: &BTreeMap<String, Array>, prefix: &str) -> Result<Self> {
        let key = |k: &str| -> Result<&Array> {
            a.get(&format!("{prefix}{k}"))
                .or_else(|| a.get(k))
                .with_context(|| format!("trajectory without {prefix}{k}"))
        };
        let c = rows3(key("C")?)?;
        let r = mats(key("R")?)?;
        let frames: Vec<i64> = match a.get("frames") {
            Some(f) => f.as_f64()?.iter().map(|v| *v as i64).collect(),
            None => (0..c.len() as i64).collect(),
        };
        ensure!(
            frames.len() == c.len() && c.len() == r.len(),
            "trajectory arrays must have one center and rotation per frame"
        );
        let timestamps = a
            .get("timestamps")
            .map(|t| t.as_f64())
            .transpose()?
            .unwrap_or_default();
        Ok(Self {
            frames,
            c,
            r,
            timestamps,
        })
    }

    pub fn load(path: &Path, prefix: &str) -> Result<Self> {
        Self::from_arrays(&npz::read_npz(path)?, prefix)
    }

    fn finite(&self, i: usize) -> bool {
        self.c[i].iter().all(|v| v.is_finite()) && self.r[i].iter().all(|v| v.is_finite())
    }
}

/// Pose stream to score.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stream {
    Causal,
    Final,
}

/// Loads a prediction archive's stream (`causal` falls back to the final
/// poses when no causal ones are stored).
pub fn load_prediction(path: &Path, stream: Stream) -> Result<Trajectory> {
    let a = npz::read_npz(path)?;
    let prefix = if stream == Stream::Causal && a.contains_key("causal_C") {
        "causal_"
    } else {
        ""
    };
    Trajectory::from_arrays(&a, prefix)
}

fn angle_deg(r: &Mat3, gt: &Mat3) -> f64 {
    SO3::from_matrix(&(r.transpose() * gt))
        .log()
        .norm()
        .to_degrees()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Pose metrics on `start..end` (`score`): coverage, median horizontal
/// error, ATE, recall at 5 m / 5°, AUC at 10 m and success.
pub fn score(
    pred: &Trajectory,
    reference: &Trajectory,
    start: i64,
    end: i64,
    offset: Vec3,
) -> Result<Value> {
    let mut seen = std::collections::HashSet::new();
    ensure!(
        pred.frames.iter().all(|f| seen.insert(*f)) && end > start,
        "expected unique frame IDs and a nonempty scoring interval"
    );
    ensure!(
        start >= 0 && end as usize <= reference.c.len(),
        "scoring interval outside reference trajectory"
    );
    let mut dist = Vec::new();
    let mut xy = Vec::new();
    let mut recall = 0usize;
    for i in 0..pred.frames.len() {
        let f = pred.frames[i];
        if f < start || f >= end || !pred.finite(i) {
            continue;
        }
        let d = pred.c[i] + offset - reference.c[f as usize];
        let a = angle_deg(&pred.r[i], &reference.r[f as usize]);
        dist.push(d.norm());
        xy.push(d.xy().norm());
        recall += usize::from(d.norm() < 5.0 && a < 5.0);
    }
    let n = (end - start) as f64;
    let placed = dist.len();
    let coverage = 100.0 * placed as f64 / n;
    let ate =
        (placed > 0).then(|| (dist.iter().map(|d| d * d).sum::<f64>() / placed as f64).sqrt());
    Ok(json!({
        "requested": end - start,
        "placed": placed,
        "coverage_percent": coverage,
        "xy_m": (placed > 0).then(|| median(xy.clone())),
        "ate_m": ate,
        "r_at_5_percent": 100.0 * recall as f64 / n,
        "auc_at_10_percent": 100.0 * dist.iter().map(|d| (1.0 - d / 10.0).max(0.0)).sum::<f64>() / n,
        "success": coverage >= 80.0 && ate.is_some_and(|a| a <= 100.0),
    }))
}

/// Cohort means (`aggregate`): XY and ATE over successful flights, the rest
/// over all.
pub fn aggregate(scores: &[Value]) -> Result<Value> {
    ensure!(!scores.is_empty(), "cannot aggregate an empty dataset");
    let ok: Vec<&Value> = scores
        .iter()
        .filter(|s| s["success"].as_bool() == Some(true))
        .collect();
    let mean = |rows: &[&Value], k: &str| -> Value {
        let v: Vec<f64> = rows.iter().filter_map(|r| r[k].as_f64()).collect();
        if v.is_empty() {
            Value::Null
        } else {
            json!(v.iter().sum::<f64>() / v.len() as f64)
        }
    };
    let all: Vec<&Value> = scores.iter().collect();
    Ok(json!({
        "flights": scores.len(),
        "successful": ok.len(),
        "xy_m": mean(&ok, "xy_m"),
        "ate_m": mean(&ok, "ate_m"),
        "coverage_percent": mean(&all, "coverage_percent"),
        "r_at_5_percent": mean(&all, "r_at_5_percent"),
        "auc_at_10_percent": mean(&all, "auc_at_10_percent"),
    }))
}

/// The first causal pose within 5 m horizontally and 5° (`initialization_score`).
pub fn initialization_score(
    pred: &Trajectory,
    reference: &Trajectory,
    start: i64,
    end: i64,
    video_time: &dyn Fn(i64) -> Result<f64>,
    offset: Vec3,
) -> Result<Value> {
    let mut first: Option<i64> = None;
    for i in 0..pred.frames.len() {
        let f = pred.frames[i];
        if f < start || f >= end || !pred.finite(i) {
            continue;
        }
        let xy = (pred.c[i].xy() + offset.xy() - reference.c[f as usize].xy()).norm();
        if xy < 5.0 && angle_deg(&pred.r[i], &reference.r[f as usize]) < 5.0 {
            first = Some(first.map_or(f, |g| g.min(f)));
        }
    }
    let elapsed = first
        .map(|f| -> Result<f64> { Ok(video_time(f)? - video_time(start)?) })
        .transpose()?;
    Ok(json!({
        "initialized_within_5s": elapsed.is_some_and(|e| e <= 5.0),
        "first_correct_frame": first,
        "first_correct_video_time_s": elapsed,
    }))
}

/// Slerp of two rotations at `w` in `[0, 1]`.
fn slerp(a: &Mat3, b: &Mat3, w: f64) -> Mat3 {
    let d = SO3::from_matrix(&(a.transpose() * b)).log();
    a * SO3::exp(&(d * w)).matrix()
}

/// Fills the valid intervals between offline pose samples (`interpolate`):
/// linear centres and slerped rotations on `timestamps` (frame numbers when
/// absent), skipping gaps longer than `max_gap` frames.
pub fn interpolate(
    pred: &Trajectory,
    start: i64,
    end: i64,
    max_gap: Option<i64>,
    timestamps: Option<&[f64]>,
) -> Result<Trajectory> {
    ensure!(
        pred.frames.windows(2).all(|w| w[1] > w[0]),
        "offline sample frames must increase"
    );
    if pred.frames.is_empty() {
        return Ok(pred.clone());
    }
    let clock = |f: i64| -> f64 { timestamps.map_or(f as f64, |t| t[f as usize]) };
    let mut out: BTreeMap<i64, (Vec3, Mat3)> = BTreeMap::new();
    for i in 0..pred.frames.len() {
        let f = pred.frames[i];
        if pred.finite(i) && f >= start && f < end {
            out.insert(f, (pred.c[i], pred.r[i]));
        }
    }
    for i in 0..pred.frames.len() - 1 {
        if !(pred.finite(i) && pred.finite(i + 1)) {
            continue;
        }
        let (a, b) = (pred.frames[i], pred.frames[i + 1]);
        if max_gap.is_some_and(|g| b - a > g) {
            continue;
        }
        for f in (a + 1).max(start)..b.min(end) {
            let w = (clock(f) - clock(a)) / (clock(b) - clock(a));
            out.insert(
                f,
                (
                    pred.c[i] + w * (pred.c[i + 1] - pred.c[i]),
                    slerp(&pred.r[i], &pred.r[i + 1], w),
                ),
            );
        }
    }
    Ok(Trajectory {
        frames: out.keys().copied().collect(),
        c: out.values().map(|v| v.0).collect(),
        r: out.values().map(|v| v.1).collect(),
        timestamps: Vec::new(),
    })
}

/// Height errors of points against the benchmark's 25 cm reference cells
/// (`height_metrics`): the highest point per cell.
pub fn height_metrics(
    points: &[Vec3],
    support: &Value,
    reference: &BTreeMap<String, Array>,
) -> Result<Value> {
    let mut errors = Vec::new();
    let mut cells = 0usize;
    for tile in support["tiles"]
        .as_array()
        .ok_or_else(|| anyhow!("descriptor without tiles"))?
    {
        let index = tile["index"]
            .as_i64()
            .ok_or_else(|| anyhow!("tile without index"))?;
        let size = tile["size"]
            .as_f64()
            .ok_or_else(|| anyhow!("tile without size"))?;
        let (x0, y0) = (
            tile["x0"].as_f64().unwrap_or(0.0),
            tile["y0"].as_f64().unwrap_or(0.0),
        );
        let mask = reference
            .get(&format!("t{index}_omega"))
            .with_context(|| format!("reference without t{index}_omega"))?;
        let height = reference
            .get(&format!("t{index}_zref"))
            .with_context(|| format!("reference without t{index}_zref"))?;
        let n = (size / 0.25).round() as usize;
        ensure!(
            mask.shape == [n, n] && height.shape == [n, n],
            "reference height and support shapes do not match the tile"
        );
        let (m, h) = (mask.as_f64()?, height.as_f64()?);
        let mut top = vec![f64::NEG_INFINITY; n * n];
        for p in points {
            if !p.z.is_finite() {
                continue;
            }
            let x = ((p.x - x0) / 0.25).floor() as i64;
            let y = n as i64 - 1 - ((p.y - y0) / 0.25).floor() as i64;
            if x >= 0 && y >= 0 && (x as usize) < n && (y as usize) < n {
                let k = y as usize * n + x as usize;
                top[k] = top[k].max(p.z);
            }
        }
        for k in 0..n * n {
            if m[k] != 0.0 && top[k].is_finite() {
                errors.push((top[k] - h[k]).abs());
            }
        }
        cells += m.iter().filter(|v| **v != 0.0).count();
    }
    ensure!(cells > 0, "no reference cells");
    let within = errors.iter().filter(|e| **e < 1.0).count();
    Ok(json!({
        "e_h_m": (!errors.is_empty()).then(|| median(errors.clone())),
        "c_1_percent": 100.0 * within as f64 / cells as f64,
        "coverage_percent": 100.0 * errors.len() as f64 / cells as f64,
    }))
}

/// Points of a geometry archive (`height.py`): the anchored cells of a
/// trajectory, or a dense cloud's `xyz`, finite and offset.
pub fn geometry_points(path: &Path, offset: Vec3) -> Result<Vec<Vec3>> {
    let a = npz::read_npz(path)?;
    let pts = if let Some(anch) = a.get("anchored") {
        let key = if a.contains_key("points") {
            "points"
        } else {
            "xyz"
        };
        let p = rows3(&a[key])?;
        let m = anch.as_f64()?;
        p.into_iter()
            .zip(m)
            .filter(|(_, m)| *m != 0.0)
            .map(|(p, _)| p)
            .collect()
    } else {
        rows3(a.get("xyz").context("geometry without xyz")?)?
    };
    Ok(pts
        .into_iter()
        .filter(|p| p.iter().all(|v| v.is_finite()))
        .map(|p| p + offset)
        .collect())
}

/// Orientation error and map-track summary (`orientation_and_tracking.py`).
pub fn orientation_and_tracking(trajectory: &Path, reference: Option<&Path>) -> Result<Value> {
    let a = npz::read_npz(trajectory)?;
    let get = |k: &str| a.get(k).with_context(|| format!("trajectory without {k}"));
    let frames: Vec<i64> = get("statistics_frames")?
        .as_f64()?
        .iter()
        .map(|v| *v as i64)
        .collect();
    let tracks = get("map_tracks")?.as_f64()?;
    let relief = get("matched_relief_m")?.as_f64()?;
    let zeros: Vec<i64> = frames
        .iter()
        .zip(&tracks)
        .filter(|(_, t)| **t == 0.0)
        .map(|(f, _)| *f)
        .collect();
    let mut segments: Vec<[i64; 2]> = Vec::new();
    for f in zeros {
        match segments.last_mut() {
            Some(s) if s[1] + 1 == f => s[1] = f,
            _ => segments.push([f, f]),
        }
    }
    let keyframes = get("is_keyframe")?
        .as_f64()?
        .iter()
        .filter(|v| **v != 0.0)
        .count()
        + 1;
    let mut out = json!({
        "matched_relief_m": (!relief.is_empty()).then(|| median(relief.clone())),
        "keyframes": keyframes,
        "intervals_without_map_tracks": segments,
    });
    if let Some(rp) = reference {
        let refr = mats(npz::read_npz(rp)?.get("R").context("reference without R")?)?;
        let pf: Vec<i64> = get("frames")?.as_f64()?.iter().map(|v| *v as i64).collect();
        let poses = mats(get("causal_R")?)?;
        let (mut tilt, mut yaw) = (Vec::new(), Vec::new());
        for (f, p) in pf.iter().zip(&poses) {
            let r = refr[*f as usize];
            if p.iter().chain(r.iter()).all(|v| v.is_finite()) {
                let v =
                    SO3::from_matrix(&(p * r.transpose())).log() * (180.0 / std::f64::consts::PI);
                tilt.push(v.xy().norm());
                yaw.push(v.z.abs());
            }
        }
        out["median_tilt_deg"] = json!((!tilt.is_empty()).then(|| median(tilt)));
        out["median_yaw_deg"] = json!((!yaw.is_empty()).then(|| median(yaw)));
    }
    Ok(out)
}

/// Throughput and per-component times of a timing study directory
/// (`runtime.py`): `DIR/<dataset>/<flight>/timing.json`.
pub fn runtime_summary(dir: &Path) -> Result<Value> {
    let mut groups: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    for d in std::fs::read_dir(dir)? {
        let d = d?.path();
        if !d.is_dir() {
            continue;
        }
        let mut flights: Vec<_> = std::fs::read_dir(&d)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .collect();
        flights.sort();
        for f in flights {
            let t = f.join("timing.json");
            if t.is_file() {
                let v: Value = serde_json::from_str(&std::fs::read_to_string(&t)?)?;
                groups
                    .entry(d.file_name().unwrap().to_string_lossy().into_owned())
                    .or_default()
                    .push(v);
            }
        }
    }
    ensure!(!groups.is_empty(), "no per-flight timing files found");
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let mut out = serde_json::Map::new();
    for (dataset, flights) in groups {
        let mut comp: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for f in &flights {
            for frame in f["per_frame_ms"].as_array().into_iter().flatten() {
                for (k, v) in frame.as_object().into_iter().flatten() {
                    if let Some(x) = v.as_f64().filter(|x| *x > 0.0) {
                        comp.entry(k.clone()).or_default().push(x);
                    }
                }
            }
        }
        let num = |k: &str| -> Vec<f64> { flights.iter().filter_map(|f| f[k].as_f64()).collect() };
        let fps = num("async_input_fps");
        out.insert(
            dataset,
            json!({
                "async_input_fps": (!fps.is_empty()).then(|| mean(&fps)),
                "flights": flights.len(),
                "throughput_poses_per_s": mean(&num("output_poses_per_s")),
                "dropped_percent": mean(&num("dropped_percent")),
                "mean_initialization_s": mean(&num("initialization_s")),
                "mean_component_ms": comp.iter().map(|(k, v)| (k.clone(), json!(mean(v)))).collect::<serde_json::Map<_, _>>(),
            }),
        );
    }
    Ok(Value::Object(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn traj(n: usize, f: impl Fn(usize) -> Vec3) -> Trajectory {
        Trajectory {
            frames: (0..n as i64).collect(),
            c: (0..n).map(f).collect(),
            r: vec![Mat3::identity(); n],
            timestamps: Vec::new(),
        }
    }

    #[test]
    fn scores_and_interpolation() {
        let reference = traj(10, |i| Vec3::new(i as f64, 0.0, 0.0));
        let mut p = traj(10, |i| Vec3::new(i as f64 + 3.0, 4.0, 0.0));
        p.c[9] = Vec3::from_element(f64::NAN);
        let s = score(&p, &reference, 0, 10, Vec3::zeros()).unwrap();
        assert_eq!(s["placed"], 9);
        assert!((s["xy_m"].as_f64().unwrap() - 5.0).abs() < 1e-12);
        assert!((s["auc_at_10_percent"].as_f64().unwrap() - 45.0).abs() < 1e-9);
        assert_eq!(s["r_at_5_percent"], 0.0);
        let agg = aggregate(&[s.clone(), s]).unwrap();
        assert_eq!(agg["successful"], 2);
        let sparse = Trajectory {
            frames: vec![0, 4],
            c: vec![Vec3::zeros(), Vec3::new(4.0, 0.0, 0.0)],
            r: vec![
                Mat3::identity(),
                SO3::exp(&Vec3::new(0.0, 0.0, 0.4)).matrix(),
            ],
            timestamps: Vec::new(),
        };
        let d = interpolate(&sparse, 0, 10, None, None).unwrap();
        assert_eq!(d.frames, vec![0, 1, 2, 3, 4]);
        assert!((d.c[1].x - 1.0).abs() < 1e-12);
        assert!((SO3::from_matrix(&d.r[2]).log().z - 0.2).abs() < 1e-12);
        assert_eq!(
            interpolate(&sparse, 0, 10, Some(2), None).unwrap().frames,
            vec![0, 4]
        );
    }
}
