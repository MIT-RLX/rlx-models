// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 RLX contributors.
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

//! Reads the dumps of `scripts/chronos_dump_reference.py`.

// each test file uses a part of this
#![allow(dead_code)]

use std::collections::HashMap;
use std::path::Path;

use rlx_chronos::{Chronos, ChronosConfig, KnownCovariate, LocScale, PredictOptions, Task};
use rlx_core::weight_map::WeightMap;
use rlx_runtime::Device;
use safetensors::SafeTensors;
use serde_json::Value;

pub type Tensors = HashMap<String, (Vec<f32>, Vec<usize>)>;

pub struct Dump {
    pub config: Option<String>,
    cases: Value,
    tensors: Tensors,
}

pub struct Case {
    pub name: String,
    pub tasks: Vec<Task>,
    pub horizon: usize,
    pub opts: PredictOptions,
    /// Levels asked for; `None`: those of the model.
    pub levels: Option<Vec<f64>>,
    /// `[targets, levels, horizon]` per task.
    pub want: Vec<(Vec<f32>, Vec<usize>)>,
    pub reference_seconds: f64,
}

impl Dump {
    pub fn read(path: &Path) -> Self {
        let bytes = std::fs::read(path).expect("dump");
        let (_, meta) = SafeTensors::read_metadata(&bytes).expect("header");
        let meta = meta.metadata().as_ref().expect("metadata");
        let raw = SafeTensors::deserialize(&bytes).expect("dump");
        let tensors = raw
            .iter()
            .map(|(k, t)| {
                let v = t.data().as_chunks::<4>().0;
                let v = v.iter().map(|b| f32::from_le_bytes(*b)).collect();
                (k.to_string(), (v, t.shape().to_vec()))
            })
            .collect();
        Self {
            config: meta.get("config").cloned(),
            cases: serde_json::from_str(&meta["cases"]).expect("cases"),
            tensors,
        }
    }

    pub fn cases(&self) -> Vec<Case> {
        let rows = |k: String| -> Vec<Vec<f32>> {
            let Some((v, shape)) = self.tensors.get(&k) else {
                return vec![];
            };
            v.chunks_exact(shape[1]).map(<[f32]>::to_vec).collect()
        };
        let cases = self.cases.as_object().expect("cases");
        cases
            .iter()
            .map(|(name, c)| {
                let n = c["tasks"].as_u64().expect("tasks") as usize;
                let size = |k: &str| c[k].as_u64().map(|v| v as usize);
                let key = |i: usize, k: &str| format!("case.{name}.{i}.{k}");
                Case {
                    name: name.clone(),
                    tasks: (0..n)
                        .map(|i| Task {
                            targets: rows(key(i, "target")),
                            past_covariates: rows(key(i, "past")),
                            known_covariates: rows(key(i, "known"))
                                .into_iter()
                                .zip(rows(key(i, "future")))
                                .map(|(past, future)| KnownCovariate { past, future })
                                .collect(),
                        })
                        .collect(),
                    horizon: size("horizon").expect("horizon"),
                    opts: PredictOptions {
                        context_length: size("context_length"),
                        cross_learning: c["cross_learning"] == true,
                    },
                    levels: c["levels"]
                        .as_array()
                        .map(|l| l.iter().map(|v| v.as_f64().expect("level")).collect()),
                    want: (0..n)
                        .map(|i| self.tensors[&key(i, "out")].clone())
                        .collect(),
                    reference_seconds: c["seconds"].as_f64().expect("seconds"),
                }
            })
            .collect()
    }

    pub fn weights(&self) -> Tensors {
        let model = self.tensors.iter();
        model
            .filter_map(|(k, t)| Some((k.strip_prefix("model.")?.to_string(), t.clone())))
            .collect()
    }

    pub fn model(&self) -> Chronos {
        let cfg = ChronosConfig::from_json(self.config.as_deref().expect("config"));
        let mut w = WeightMap::from_tensors(self.weights());
        Chronos::from_weights(cfg.expect("config"), &mut w, Device::Cpu).expect("model")
    }
}

/// Forecast of every task, flattened as `Case::want`.
pub fn forecast(m: &mut Chronos, c: &Case) -> Vec<Vec<f32>> {
    let out = m
        .predict(&c.tasks, c.horizon, &c.opts)
        .unwrap_or_else(|e| panic!("{}: {e:#}", c.name));
    out.iter()
        .map(|task| {
            task.iter()
                .flat_map(|f| match &c.levels {
                    None => f.values.clone(),
                    Some(l) => l
                        .iter()
                        .flat_map(|&l| f.quantile(l).expect("level"))
                        .collect(),
                })
                .collect()
        })
        .collect()
}

/// Largest difference of each target's forecast, relative to the largest of: the standard
/// deviation of its history, 1% of its mean (for nearly constant series), and how far the
/// forecast moves from that mean.
pub fn errors(c: &Case, got: &[Vec<f32>], want: &[Vec<f32>]) -> Vec<f32> {
    assert_eq!(got.len(), want.len(), "{}", c.name);
    let mut out = vec![];
    for ((g, w), task) in got.iter().zip(want).zip(&c.tasks) {
        assert_eq!(g.len(), w.len(), "{}", c.name);
        assert!(g.iter().all(|v| v.is_finite()), "{}", c.name);
        let per = g.len() / task.targets.len();
        let rows = g.chunks_exact(per).zip(w.chunks_exact(per));
        for ((g, w), target) in rows.zip(&task.targets) {
            let s = LocScale::of(target);
            let unit = s.scale.max(s.loc.abs() / 100.0);
            let unit = w.iter().fold(unit, |m, v| m.max((v - s.loc).abs()));
            let diff = g.iter().zip(w).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            out.push(diff / unit);
        }
    }
    out
}

pub fn error(c: &Case, got: &[Vec<f32>], want: &[Vec<f32>]) -> f32 {
    errors(c, got, want).into_iter().fold(0.0, f32::max)
}
