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

//! [`ImageClassifier`]: load, compile, classify.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use image::DynamicImage;
use rlx_core::validate_standard_device;
use rlx_core::weight_map::WeightMap;
use rlx_runtime::{CompiledGraph, Device};

use crate::config::{Arch, ClassifierConfig, Scores};
use crate::preprocess::Resampler;

#[derive(Debug, Clone)]
pub struct ImageClassifierBuilder {
    dir: Option<PathBuf>,
    device: Device,
    batch: usize,
    test_size: bool,
    resampler: Resampler,
}

impl Default for ImageClassifierBuilder {
    fn default() -> Self {
        Self {
            dir: None,
            device: Device::Cpu,
            batch: 1,
            test_size: false,
            resampler: Resampler::Pillow,
        }
    }
}

impl ImageClassifierBuilder {
    /// A folder with `config.json` and `model.safetensors` (Hugging Face models
    /// also need their `preprocessor_config.json`).
    pub fn model_dir(mut self, dir: impl AsRef<Path>) -> Self {
        self.dir = Some(dir.as_ref().to_path_buf());
        self
    }
    pub fn device(mut self, d: Device) -> Self {
        self.device = d;
        self
    }
    /// Images per graph run (default 1); any number can be classified.
    pub fn batch(mut self, n: usize) -> Self {
        self.batch = n.max(1);
        self
    }
    /// Use timm's `test_input_size` and `test_crop_pct` instead of the training
    /// resolution.
    pub fn test_size(mut self, on: bool) -> Self {
        self.test_size = on;
        self
    }
    /// Resize arithmetic (default Pillow).
    pub fn resampler(mut self, r: Resampler) -> Self {
        self.resampler = r;
        self
    }

    pub fn build(self) -> Result<ImageClassifier> {
        let dir = self.dir.as_deref().context(".model_dir(...) is required")?;
        let mut cfg = ClassifierConfig::from_dir(dir, self.test_size)?;
        cfg.preprocess.resampler = self.resampler;
        let mut w = WeightMap::from_resolved_safetensors_only(dir, "rlx-timm")?;
        self.build_from(cfg, &mut w)
    }

    /// As [`Self::build`], from a config and tensors in memory (consumed). Of the
    /// builder's settings only the device and the batch apply.
    pub fn build_from(&self, cfg: ClassifierConfig, w: &mut WeightMap) -> Result<ImageClassifier> {
        validate_standard_device("timm", self.device)?;
        let built = crate::graph::build(&cfg, w, self.batch)?;
        Ok(ImageClassifier {
            graph: rlx_core::flow_util::compile_built(built, self.device)?,
            batch: self.batch,
            cfg,
        })
    }
}

/// Network outputs for `n` images, row by row.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Outputs {
    pub n: usize,
    /// `[n, feature_dim]`, the classifier's input: the class token after the final
    /// layer norm (ViT) or the spatial mean of the last feature map.
    pub features: Vec<f32>,
    /// `[n, num_classes]`; empty for a feature extractor.
    pub logits: Vec<f32>,
    /// `[n, pooler width]`, a `ViTModel`'s `pooler_output`; empty for others.
    pub pooled: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Prediction {
    pub class: usize,
    pub label: String,
    pub score: f32,
}

/// A compiled image classifier.
pub struct ImageClassifier {
    cfg: ClassifierConfig,
    batch: usize,
    graph: CompiledGraph,
}

impl ImageClassifier {
    pub fn builder() -> ImageClassifierBuilder {
        ImageClassifierBuilder::default()
    }

    pub fn config(&self) -> &ClassifierConfig {
        &self.cfg
    }

    /// The checkpoint's evaluation transform: `[3, height, width]`.
    pub fn preprocess(&self, image: &DynamicImage) -> Result<Vec<f32>> {
        let im = image.to_rgb8();
        let (w, h) = (im.width() as usize, im.height() as usize);
        self.cfg.preprocess.apply(im.as_raw(), w, h)
    }

    /// The `k` best classes of every image, best first.
    pub fn classify(&mut self, images: &[DynamicImage], k: usize) -> Result<Vec<Vec<Prediction>>> {
        ensure!(
            self.cfg.num_classes > 0,
            "this checkpoint has no classifier, only features"
        );
        let y = self.run(images)?;
        Ok(self.top_k(&y, k))
    }

    /// Penultimate features of every image, not normalised.
    pub fn features(&mut self, images: &[DynamicImage]) -> Result<Vec<Vec<f32>>> {
        let y = self.run(images)?;
        let d = self.cfg.feature_dim();
        Ok(y.features.chunks_exact(d).map(<[f32]>::to_vec).collect())
    }

    /// Preprocess and run images of any size.
    pub fn run(&mut self, images: &[DynamicImage]) -> Result<Outputs> {
        let mut px = Vec::new();
        for im in images {
            px.extend(self.preprocess(im)?);
        }
        self.run_pixels(&px)
    }

    /// Run normalised pixels `[n, 3, height, width]`.
    pub fn run_pixels(&mut self, pixels: &[f32]) -> Result<Outputs> {
        let [h, w] = self.cfg.input;
        let per = 3 * h * w;
        ensure!(
            pixels.len().is_multiple_of(per),
            "{} values are not [n, 3, {h}, {w}]",
            pixels.len()
        );
        let mut out = Outputs {
            n: pixels.len() / per,
            ..Default::default()
        };
        let pooler = matches!(&self.cfg.arch, Arch::Vit(v) if v.pooler.is_some());
        let mut padded;
        for chunk in pixels.chunks(self.batch * per) {
            let n = chunk.len() / per;
            let x = if n < self.batch {
                padded = chunk.to_vec();
                padded.resize(self.batch * per, 0.0);
                &padded
            } else {
                chunk
            };
            let mut got = self.graph.run(&[("pixels", x)]).into_iter();
            let mut rows = |to: &mut Vec<f32>| -> Result<()> {
                let y = got.next().context("the graph returned too few outputs")?;
                to.extend_from_slice(&y[..y.len() / self.batch * n]);
                Ok(())
            };
            rows(&mut out.features)?;
            if self.cfg.num_classes > 0 {
                rows(&mut out.logits)?;
            }
            if pooler {
                rows(&mut out.pooled)?;
            }
        }
        Ok(out)
    }

    /// Scores and labels of the `k` largest logits of every row.
    pub fn top_k(&self, y: &Outputs, k: usize) -> Vec<Vec<Prediction>> {
        let one = |row: &[f32]| {
            let scores = scores(row, self.cfg.scores);
            let mut order: Vec<usize> = (0..row.len()).collect();
            order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
            order
                .into_iter()
                .take(k)
                .map(|class| Prediction {
                    class,
                    label: self.cfg.label(class),
                    score: scores[class],
                })
                .collect()
        };
        y.logits
            .chunks_exact(self.cfg.num_classes.max(1))
            .map(one)
            .collect()
    }
}

fn scores(row: &[f32], how: Scores) -> Vec<f32> {
    match how {
        Scores::Sigmoid => row.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect(),
        Scores::Softmax => {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = row.iter().map(|v| (v - max).exp()).collect();
            let sum: f32 = e.iter().sum();
            e.into_iter().map(|v| v / sum).collect()
        }
    }
}
