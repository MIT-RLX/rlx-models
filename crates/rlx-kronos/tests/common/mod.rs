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

//! Reads what `scripts/kronos_dump_reference.py` wrote.

// each test file uses a part of it
#![allow(dead_code)]

use std::path::Path;

use rlx_kronos::{
    Candles, Codes, ForecastOptions, KronosModel, KronosPredictor, KronosTokenizer, ModelConfig,
    TimeFeatures, Timestamp, TokenizerConfig,
};
use rlx_runtime::Device;
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;

pub struct Dump {
    bytes: Vec<u8>,
    meta: std::collections::HashMap<String, String>,
}

/// One `predict_batch` call of the published code.
pub struct Case {
    pub name: String,
    pub histories: Vec<Candles>,
    pub futures: Vec<Vec<Timestamp>>,
    pub options: ForecastOptions,
    pub max_context: usize,
    /// The normalised history, `[series, steps, 6]`, and its codes.
    pub x: Vec<f32>,
    pub codes: Codes,
    /// Codes chosen, `[series · samples, horizon]`.
    pub chosen: Codes,
    /// Steps whose logits `[series · samples, keep, vocab]` are stored.
    pub keep: Vec<usize>,
    pub s1_logits: Vec<f32>,
    pub s2_logits: Vec<f32>,
    /// The forecast, `[series, horizon, 6]`.
    pub out: Vec<f32>,
    pub reference_seconds: f64,
}

impl Case {
    pub fn horizon(&self) -> usize {
        self.futures[0].len()
    }

    pub fn rows(&self) -> usize {
        self.histories.len() * self.options.samples
    }

    /// Time features of every history, one after the other.
    pub fn time(&self) -> Vec<TimeFeatures> {
        let all = self.histories.iter().flat_map(|h| &h.timestamps);
        all.map(|t| t.features()).collect()
    }

    /// The candles chosen at step `t` and their time, one per row.
    pub fn chosen_at(&self, t: usize) -> (Codes, Vec<TimeFeatures>) {
        let h = self.horizon();
        let column = |x: &[u32]| x.iter().skip(t).step_by(h).copied().collect();
        let codes = Codes {
            s1: column(&self.chosen.s1),
            s2: column(&self.chosen.s2),
        };
        let time = |r: usize| self.futures[r / self.options.samples][t].features();
        (codes, (0..self.rows()).map(time).collect())
    }
}

impl Dump {
    pub fn read(path: &Path) -> Self {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let (_, header) = SafeTensors::read_metadata(&bytes).expect("header");
        let meta = header.metadata().clone().unwrap_or_default();
        Self { bytes, meta }
    }

    pub fn fixture(name: &str) -> Self {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        Self::read(&dir.join(format!("{name}.safetensors")))
    }

    pub fn meta(&self, key: &str) -> &str {
        &self.meta[key]
    }

    fn file(&self) -> SafeTensors<'_> {
        SafeTensors::deserialize(&self.bytes).expect("safetensors")
    }

    /// A tensor's shape and values as f64.
    fn tensor(&self, name: &str) -> (Vec<usize>, Vec<f64>) {
        let file = self.file();
        let t = file.tensor(name).expect(name);
        fn all<const N: usize>(b: &[u8], f: fn([u8; N]) -> f64) -> Vec<f64> {
            b.as_chunks().0.iter().map(|&c| f(c)).collect()
        }
        let data = match t.dtype() {
            Dtype::F32 => all(t.data(), |b| f64::from(f32::from_le_bytes(b))),
            Dtype::F64 => all(t.data(), f64::from_le_bytes),
            Dtype::I32 => all(t.data(), |b| f64::from(i32::from_le_bytes(b))),
            Dtype::I64 => all(t.data(), |b| i64::from_le_bytes(b) as f64),
            other => panic!("{name}: {other:?}"),
        };
        (t.shape().to_vec(), data)
    }

    /// The tensors below `part` as a checkpoint file, after `edit` of their names, shapes
    /// and bytes.
    pub fn checkpoint(
        &self,
        part: &str,
        edit: impl Fn(&mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>),
    ) -> Vec<u8> {
        let file = self.file();
        let mut all = vec![];
        for (name, t) in file.tensors() {
            if let Some(n) = name.strip_prefix(part).and_then(|n| n.strip_prefix('.')) {
                all.push((n.into(), t.dtype(), t.shape().to_vec(), t.data().to_vec()));
            }
        }
        all.sort_by(|a: &(String, _, _, _), b| a.0.cmp(&b.0));
        edit(&mut all);
        let views = all.iter().map(|(n, d, s, b)| {
            let view = safetensors::tensor::TensorView::new(*d, s.clone(), b);
            (n.clone(), view.expect("view"))
        });
        safetensors::serialize(views, None).expect("serialize")
    }

    pub fn tokenizer(&self) -> KronosTokenizer {
        let cfg = TokenizerConfig::from_json(self.meta("tokenizer")).expect("config");
        let file = self.checkpoint("tokenizer", |_| ());
        KronosTokenizer::from_bytes(cfg, file, Device::Cpu).expect("tokenizer")
    }

    pub fn model(&self) -> KronosModel {
        let cfg = ModelConfig::from_json(self.meta("model")).expect("config");
        let file = self.checkpoint("model", |_| ());
        KronosModel::from_bytes(cfg, file, Device::Cpu).expect("model")
    }

    pub fn predictor(&self) -> KronosPredictor {
        KronosPredictor::new(self.tokenizer(), self.model()).expect("predictor")
    }

    pub fn cases(&self) -> Vec<Case> {
        let cases: Value = serde_json::from_str(self.meta("cases")).expect("cases");
        let cases = cases.as_array().expect("cases");
        cases.iter().map(|c| self.case(c)).collect()
    }

    pub fn named(&self, name: &str) -> Case {
        let mut cases = self.cases().into_iter();
        cases.find(|c| c.name == name).expect(name)
    }

    fn case(&self, c: &Value) -> Case {
        let name = c["name"].as_str().expect("name").to_string();
        let get = |k: &str| self.tensor(&format!("case.{name}.{k}"));
        let f32s = |k: &str| get(k).1.iter().map(|&v| v as f32).collect::<Vec<_>>();
        let u32s = |k: &str| get(k).1.iter().map(|&v| v as u32).collect::<Vec<_>>();
        let times = |k: &str| -> Vec<Vec<Timestamp>> {
            let (shape, data) = get(k);
            let rows = data.chunks_exact(shape[1]);
            rows.map(|r| r.iter().map(|&t| Timestamp(t as i64)).collect())
                .collect()
        };
        let (shape, data) = get("candles");
        let columns = c["columns"].as_array().expect("columns");
        let histories = data
            .chunks_exact(shape[1] * shape[2])
            .zip(times("past"))
            .map(|(x, timestamps)| {
                let column = |name: &str| -> Option<Vec<f64>> {
                    let i = columns.iter().position(|c| c == name)?;
                    Some(x.iter().skip(i).step_by(shape[2]).copied().collect())
                };
                Candles {
                    timestamps,
                    open: column("open").expect("open"),
                    high: column("high").expect("high"),
                    low: column("low").expect("low"),
                    close: column("close").expect("close"),
                    volume: column("volume"),
                    amount: column("amount"),
                }
            })
            .collect();
        let size = |k: &str| c[k].as_u64().expect(k) as usize;
        Case {
            histories,
            futures: times("future"),
            options: ForecastOptions {
                temperature: c["T"].as_f64().expect("T") as f32,
                top_k: size("top_k"),
                top_p: c["top_p"].as_f64().expect("top_p") as f32,
                samples: size("sample_count"),
                seed: size("seed") as u64,
            },
            max_context: size("max_context"),
            x: f32s("x"),
            codes: Codes {
                s1: u32s("s1"),
                s2: u32s("s2"),
            },
            chosen: Codes {
                s1: u32s("new_s1"),
                s2: u32s("new_s2"),
            },
            keep: c["keep"]
                .as_array()
                .expect("keep")
                .iter()
                .map(|v| v.as_u64().expect("step") as usize)
                .collect(),
            s1_logits: f32s("s1_logits"),
            s2_logits: f32s("s2_logits"),
            out: f32s("out"),
            reference_seconds: c["seconds"].as_f64().expect("seconds"),
            name,
        }
    }
}

/// Largest difference relative to the largest value of `want`.
pub fn error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    assert!(got.iter().all(|v| v.is_finite()));
    let size = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let diff = got.iter().zip(want);
    diff.fold(0f32, |m, (a, b)| m.max((a - b).abs())) / size
}

/// Follow the reference's choices and compare the logits of every stored step; the largest
/// error of the s1 and of the s2 logits.
pub fn follow(m: &mut KronosModel, c: &Case) -> [f32; 2] {
    m.set_max_context(c.max_context).expect("context");
    let (rows, vocab) = (c.rows(), m.config().vocab());
    let (n, samples) = (c.histories.len(), c.options.samples);
    let mut s1 = m
        .start(&c.codes, &c.time(), n, samples, c.horizon())
        .expect("start");
    let mut worst = [0f32; 2];
    for t in 0..c.horizon() {
        let (codes, time) = c.chosen_at(t);
        let s2 = m.second(&codes.s1).expect("second");
        if let Some(k) = c.keep.iter().position(|&k| k == t) {
            for (i, (got, want)) in [(&s1, &c.s1_logits), (&s2, &c.s2_logits)]
                .into_iter()
                .enumerate()
            {
                assert_eq!(got.len(), rows * vocab);
                for r in 0..rows {
                    let want = &want[(r * c.keep.len() + k) * vocab..][..vocab];
                    worst[i] = worst[i].max(error(&got[r * vocab..][..vocab], want));
                }
            }
        }
        if t + 1 < c.horizon() {
            s1 = m.push(&codes, &time).expect("push");
        }
    }
    worst
}

/// Predict as the case does. Asserts the same choices, and returns the largest error of any
/// column relative to its largest deviation from the mean of the history, or to 1e-3 of that
/// mean if this is larger.
pub fn predict(p: &mut KronosPredictor, c: &Case) -> f32 {
    p.model.set_max_context(c.max_context).expect("context");
    let got = p
        .predict_batch(&c.histories, &c.futures, &c.options)
        .unwrap_or_else(|e| panic!("{}: {e:#}", c.name));
    let mut worst = 0f32;
    let per = c.horizon() * 6;
    for (i, (f, want)) in got.iter().zip(c.out.chunks_exact(per)).enumerate() {
        assert_eq!(f.timestamps, c.futures[i]);
        for (s, codes) in f.tokens.iter().enumerate() {
            let at = (i * c.options.samples + s) * c.horizon();
            let same = |got: &[u32], want: &[u32]| got == &want[at..at + c.horizon()];
            assert!(same(&codes.s1, &c.chosen.s1), "{} s1 {i} {s}", c.name);
            assert!(same(&codes.s2, &c.chosen.s2), "{} s2 {i} {s}", c.name);
        }
        let (_, scale) = c.histories[i].normalize().expect("history");
        for k in 0..6 {
            let mean = scale.mean[k];
            let mut unit = scale.std[k].max(mean.abs() * 1e-3);
            let mut diff = 0f32;
            for (g, w) in f.candles.iter().zip(want.as_chunks::<6>().0) {
                unit = unit.max((w[k] - mean).abs());
                // both end in an addition of the mean, rounded to single precision
                let rounding = f32::EPSILON * w[k].abs();
                diff = diff.max((g[k] - w[k]).abs() - rounding);
            }
            if unit > 0.0 {
                worst = worst.max(diff / unit);
            }
        }
    }
    worst
}
