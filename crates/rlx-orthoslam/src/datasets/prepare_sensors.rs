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

//! Packs synchronized camera times, IMU readings and an optional altitude
//! into `sensors.npz` (`datasets/prepare_sensors.py`).

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, anyhow};
use serde_json::{Value, json};

use crate::dji::read_csv_imu;
use crate::npz::{self, Array, Data};
use crate::scene::SensorStream;

/// Columns of a CSV with a header row.
fn columns(path: &Path) -> Result<BTreeMap<String, Vec<f64>>> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let head: Vec<String> = lines
        .next()
        .context("empty CSV")?
        .split(',')
        .map(|s| s.trim().into())
        .collect();
    let mut cols = vec![Vec::new(); head.len()];
    for l in lines {
        for (i, v) in l.split(',').enumerate().take(head.len()) {
            cols[i].push(
                v.trim()
                    .parse::<f64>()
                    .map_err(|e| anyhow!("{}: {e}", path.display()))?,
            );
        }
    }
    Ok(head.into_iter().zip(cols).collect())
}

/// `camera` CSV (`frame,time[,altitude]`), `imu` CSV
/// (`time,gx,gy,gz,ax,ay,az`) and the calibration JSON -> `output`.
pub fn prepare(camera: &Path, imu: &Path, calibration: &Path, output: &Path) -> Result<()> {
    let rows = columns(camera)?;
    let frame = rows.get("frame").context("camera CSV without frame")?;
    let frames: Vec<i64> = frame.iter().map(|f| *f as i64).collect();
    anyhow::ensure!(
        frames.iter().zip(frame).all(|(a, b)| *a as f64 == *b),
        "frame IDs must be integers"
    );
    let times = rows.get("time").context("camera CSV without time")?.clone();
    let (imu_t, imu_v) = read_csv_imu(imu)?;
    let mut meta: Value = serde_json::from_str(&std::fs::read_to_string(calibration)?)?;
    meta["schema"] = json!("orthostereo_sensors_v1");
    meta["admitted_to_estimator"] = json!(true);
    if meta.get("prefix_gyro_mean").is_none() {
        let prefix: Vec<&[f64; 6]> = imu_t
            .iter()
            .zip(&imu_v)
            .filter(|(t, _)| **t < times[0])
            .map(|(_, v)| v)
            .collect();
        let mean = if prefix.is_empty() {
            vec![0.0; 3]
        } else {
            (0..3)
                .map(|k| prefix.iter().map(|v| v[k]).sum::<f64>() / prefix.len() as f64)
                .collect()
        };
        meta["prefix_gyro_mean"] = json!(mean);
    }
    let altitude = rows
        .get("altitude")
        .cloned()
        .unwrap_or_else(|| vec![0.0; frames.len()]);
    // the checks of SensorStream
    SensorStream::from_parts(
        frames.clone(),
        times.clone(),
        imu_t.clone(),
        imu_v.clone(),
        altitude.clone(),
        meta.clone(),
    )?;
    if let Some(p) = output.parent() {
        std::fs::create_dir_all(p)?;
    }
    let n = imu_t.len();
    let mut a = BTreeMap::new();
    a.insert("frames".into(), Array::i64(frames));
    a.insert("camera_times".into(), Array::f64(&[times.len()], times));
    a.insert("imu_times".into(), Array::f64(&[n], imu_t));
    a.insert(
        "imu".into(),
        Array::f64(&[n, 6], imu_v.iter().flatten().copied().collect()),
    );
    a.insert("altitude".into(), Array::f64(&[altitude.len()], altitude));
    a.insert(
        "metadata".into(),
        Array {
            shape: vec![],
            data: Data::Str(serde_json::to_string(&meta)?),
        },
    );
    npz::write_npz(output, &a)
}
