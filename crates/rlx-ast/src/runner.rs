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

//! [`AudioClassifier`]: load, compile, classify.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use rlx_core::flow_util::compile_built;
use rlx_core::validate_standard_device;
use rlx_core::weight_map::WeightMap;
use rlx_runtime::{CompiledGraph, Device};
use rlx_torch_ckpt::PtModel;

use crate::config::{AstConfig, Scores};
use crate::features::FeatureExtractor;
use crate::graph;

#[derive(Debug, Clone)]
pub struct AudioClassifierBuilder {
    dir: Option<PathBuf>,
    device: Device,
    batch: usize,
    scores: Option<Scores>,
}

impl Default for AudioClassifierBuilder {
    fn default() -> Self {
        Self {
            dir: None,
            device: Device::Cpu,
            batch: 1,
            scores: None,
        }
    }
}

impl AudioClassifierBuilder {
    /// A folder with `config.json`, `preprocessor_config.json` and `model.safetensors`
    /// or `pytorch_model.bin`.
    pub fn model_dir(mut self, dir: impl AsRef<Path>) -> Self {
        self.dir = Some(dir.as_ref().to_path_buf());
        self
    }
    pub fn device(mut self, d: Device) -> Self {
        self.device = d;
        self
    }
    /// Clips per graph run (default 1); any number can be classified.
    pub fn batch(mut self, n: usize) -> Self {
        self.batch = n.max(1);
        self
    }
    /// How logits become scores (default: [`AstConfig::scores`]).
    pub fn scores(mut self, s: Scores) -> Self {
        self.scores = Some(s);
        self
    }

    pub fn build(self) -> Result<AudioClassifier> {
        let dir = self.dir.as_deref().context(".model_dir(...) is required")?;
        let cfg = AstConfig::from_file(dir.join("config.json"))?;
        let features = FeatureExtractor::from_file(dir.join("preprocessor_config.json"))?;
        let mut w = load_weights(dir)?;
        self.build_from(cfg, features, &mut w)
    }

    /// As [`Self::build`], from parts in memory. The weights are consumed.
    pub fn build_from(
        &self,
        cfg: AstConfig,
        features: FeatureExtractor,
        w: &mut WeightMap,
    ) -> Result<AudioClassifier> {
        validate_standard_device("ast", self.device)?;
        ensure!(
            (features.max_length, features.num_mel_bins) == (cfg.max_length, cfg.num_mel_bins),
            "the feature extractor makes {}x{} spectrograms, the model takes {}x{}",
            features.max_length,
            features.num_mel_bins,
            cfg.max_length,
            cfg.num_mel_bins
        );
        let built = graph::build(&cfg, w, self.batch)?;
        Ok(AudioClassifier {
            graph: compile_built(built, self.device)?,
            batch: self.batch,
            scores: self.scores.unwrap_or(cfg.scores),
            features,
            cfg,
        })
    }
}

fn load_weights(dir: &Path) -> Result<WeightMap> {
    let bin = dir.join("pytorch_model.bin");
    let has = |f: &str| dir.join(f).is_file();
    if has("model.safetensors") || has("model.safetensors.index.json") || !bin.is_file() {
        return WeightMap::from_resolved_safetensors_only(dir, "rlx-ast");
    }
    let pt = PtModel::open(&bin).with_context(|| format!("reading {}", bin.display()))?;
    let mut all = HashMap::new();
    for name in pt.names() {
        let t = pt.tensor(&name)?;
        all.insert(name, (t.data, t.shape));
    }
    Ok(WeightMap::from_tensors(all))
}

#[derive(Debug, Clone, PartialEq)]
pub struct Prediction {
    pub class: usize,
    pub label: String,
    pub score: f32,
}

/// A compiled audio classifier.
pub struct AudioClassifier {
    cfg: AstConfig,
    features: FeatureExtractor,
    batch: usize,
    scores: Scores,
    graph: CompiledGraph,
}

impl AudioClassifier {
    pub fn builder() -> AudioClassifierBuilder {
        AudioClassifierBuilder::default()
    }

    pub fn config(&self) -> &AstConfig {
        &self.cfg
    }

    pub fn feature_extractor(&self) -> &FeatureExtractor {
        &self.features
    }

    /// Hz of the samples that [`Self::classify`] takes.
    pub fn sampling_rate(&self) -> usize {
        self.features.sampling_rate
    }

    /// The `k` best classes of every clip, best first. Clips are mono samples in
    /// [-1, 1] at [`Self::sampling_rate`]; see [`crate::load_wav`].
    pub fn classify<S: AsRef<[f32]>>(
        &mut self,
        clips: &[S],
        k: usize,
    ) -> Result<Vec<Vec<Prediction>>> {
        let logits = self.logits(clips)?;
        Ok(logits.iter().map(|row| self.top_k(row, k)).collect())
    }

    /// One row of logits per clip.
    pub fn logits<S: AsRef<[f32]>>(&mut self, clips: &[S]) -> Result<Vec<Vec<f32>>> {
        let mut x = Vec::new();
        for c in clips {
            x.extend(self.features.extract(c.as_ref())?);
        }
        self.logits_from_features(&x)
    }

    /// Logits of extracted features `[n, max_length, num_mel_bins]`.
    pub fn logits_from_features(&mut self, x: &[f32]) -> Result<Vec<Vec<f32>>> {
        let (t, m) = (self.cfg.max_length, self.cfg.num_mel_bins);
        let (per, classes) = (t * m, self.cfg.labels.len());
        ensure!(
            x.len().is_multiple_of(per),
            "{} values are not [n, {t}, {m}]",
            x.len()
        );
        let mut out = Vec::with_capacity(x.len() / per);
        for chunk in x.chunks(self.batch * per) {
            let mut padded = chunk.to_vec();
            padded.resize(self.batch * per, 0.0);
            let y = self.graph.run(&[(graph::INPUT, &padded)]);
            let y = y.first().context("the graph returned nothing")?;
            ensure!(
                y.len() == self.batch * classes,
                "the graph returned {} values, expected {} x {classes}",
                y.len(),
                self.batch
            );
            let rows = y.chunks_exact(classes).take(chunk.len() / per);
            out.extend(rows.map(<[f32]>::to_vec));
        }
        Ok(out)
    }

    /// Scores and labels of the `k` largest logits.
    pub fn top_k(&self, logits: &[f32], k: usize) -> Vec<Prediction> {
        let scores = self.scores.apply(logits);
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        order
            .into_iter()
            .take(k)
            .map(|class| Prediction {
                class,
                label: self.cfg.labels[class].clone(),
                score: scores[class],
            })
            .collect()
    }
}
