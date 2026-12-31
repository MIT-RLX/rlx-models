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

//! Command line.
//! [`Segformer`]: load, compile, segment or classify.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use image::DynamicImage;
use rlx_core::validate_standard_device;
use rlx_core::weight_map::WeightMap;
use rlx_runtime::{CompiledGraph, Device};

use crate::config::{Head, SegformerConfig};
use crate::postprocess::Segmentation;
use crate::preprocess::{Preprocess, Resampler, Resize};
use crate::weights::{self, Params};

#[derive(Debug, Clone)]
pub struct SegformerBuilder {
    dir: Option<PathBuf>,
    device: Device,
    batch: usize,
    size: Option<[usize; 2]>,
    resampler: Resampler,
}

impl Default for SegformerBuilder {
    fn default() -> Self {
        Self {
            dir: None,
            device: Device::Cpu,
            batch: 1,
            size: None,
            resampler: Resampler::Torchvision,
        }
    }
}

impl SegformerBuilder {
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
    /// Images per graph run (default 1); any number can be given.
    pub fn batch(mut self, n: usize) -> Self {
        self.batch = n.max(1);
        self
    }
    /// Resize to this height and width instead of the preprocessor's `size`. The
    /// published Cityscapes checkpoints say 512 there, whatever they were trained at.
    pub fn size(mut self, size: [usize; 2]) -> Self {
        self.size = Some(size);
        self
    }
    /// Resize arithmetic (default torchvision).
    pub fn resampler(mut self, r: Resampler) -> Self {
        self.resampler = r;
        self
    }

    pub fn build(self) -> Result<Segformer> {
        let dir = self.dir.as_deref().context(".model_dir(...) is required")?;
        let cfg = SegformerConfig::from_dir(dir)?;
        let pre = Preprocess::from_dir(dir)?;
        self.build_from(cfg, pre, &mut weights::load(dir)?)
    }

    /// As [`Self::build`], from configs and tensors in memory (consumed).
    pub fn build_from(
        &self,
        cfg: SegformerConfig,
        mut preprocess: Preprocess,
        w: &mut WeightMap,
    ) -> Result<Segformer> {
        validate_standard_device("segformer", self.device)?;
        preprocess.resampler = self.resampler;
        if let Some(size) = self.size {
            preprocess.resize = Resize::Exact(size);
        }
        Ok(Segformer {
            params: weights::prepare(&cfg, w)?,
            cfg,
            preprocess,
            device: self.device,
            batch: self.batch,
            compiled: None,
        })
    }
}

/// Logits of `n` images: `[n, classes, grid height, grid width]`. The grid is a quarter of
/// the input per side for a segmentation model and 1x1 for a classifier.
#[derive(Debug, Clone, PartialEq)]
pub struct Logits {
    pub n: usize,
    pub classes: usize,
    pub grid: [usize; 2],
    pub data: Vec<f32>,
}

impl Logits {
    /// The logits of image `i`.
    pub fn image(&self, i: usize) -> &[f32] {
        let per = self.classes * self.grid[0] * self.grid[1];
        &self.data[i * per..][..per]
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Prediction {
    pub class: usize,
    pub label: String,
    pub score: f32,
}

/// A SegFormer. The graph is compiled for one input size at a time, on first use and
/// again when the size changes.
pub struct Segformer {
    cfg: SegformerConfig,
    preprocess: Preprocess,
    params: Params,
    device: Device,
    batch: usize,
    compiled: Option<([usize; 2], CompiledGraph)>,
}

impl Segformer {
    pub fn builder() -> SegformerBuilder {
        SegformerBuilder::default()
    }

    pub fn config(&self) -> &SegformerConfig {
        &self.cfg
    }

    pub fn preprocess(&self) -> &Preprocess {
        &self.preprocess
    }

    /// The class of every pixel of every image, at the image's own size.
    pub fn segment(&mut self, images: &[DynamicImage]) -> Result<Vec<Segmentation>> {
        ensure!(
            matches!(self.cfg.head, Head::Segmentation { .. }),
            "this checkpoint is an image classifier: it has no decode head"
        );
        let mut out = Vec::with_capacity(images.len());
        self.each(images, |im, y, i| {
            let size = [im.height() as usize, im.width() as usize];
            out.push(Segmentation::from_logits(
                y.image(i),
                y.classes,
                y.grid,
                size,
            )?);
            Ok(())
        })?;
        Ok(out)
    }

    /// The `k` best classes of every image, best first, with softmax scores.
    pub fn classify(&mut self, images: &[DynamicImage], k: usize) -> Result<Vec<Vec<Prediction>>> {
        ensure!(
            self.cfg.head == Head::Classification,
            "this checkpoint is a segmentation model: it has no image classifier"
        );
        let cfg = self.cfg.clone();
        let mut out = Vec::with_capacity(images.len());
        self.each(images, |_, y, i| {
            out.push(top_k(&cfg, y.image(i), k));
            Ok(())
        })?;
        Ok(out)
    }

    /// Preprocess and run the images, handing each to `f` with its place in the logits.
    /// Neighbours of the same network size share a run.
    fn each(
        &mut self,
        images: &[DynamicImage],
        mut f: impl FnMut(&DynamicImage, &Logits, usize) -> Result<()>,
    ) -> Result<()> {
        let mut rest = images;
        while let [first, ..] = rest {
            let size_of = |pre: &Preprocess, im: &DynamicImage| {
                pre.output_size([im.height() as usize, im.width() as usize])
            };
            let size = size_of(&self.preprocess, first)?;
            let n = rest
                .iter()
                .take(self.batch)
                .take_while(|im| size_of(&self.preprocess, im).is_ok_and(|s| s == size))
                .count();
            let (now, later) = rest.split_at(n);
            let mut px = Vec::with_capacity(n * 3 * size[0] * size[1]);
            for im in now {
                let rgb = im.to_rgb8();
                let (h, w) = (rgb.height() as usize, rgb.width() as usize);
                px.extend(self.preprocess.apply(rgb.as_raw(), h, w)?.0);
            }
            let y = self.run_pixels(&px, size)?;
            for (i, im) in now.iter().enumerate() {
                f(im, &y, i)?;
            }
            rest = later;
        }
        Ok(())
    }

    /// Run normalised pixels `[n, 3, height, width]` of any size the network can take.
    pub fn run_pixels(&mut self, pixels: &[f32], size: [usize; 2]) -> Result<Logits> {
        let per = 3 * size[0] * size[1];
        ensure!(
            per > 0 && pixels.len().is_multiple_of(per),
            "{} values are not [n, 3, {}, {}]",
            pixels.len(),
            size[0],
            size[1]
        );
        let grid = match self.cfg.head {
            Head::Segmentation { .. } => self.cfg.grids(size)?[0],
            Head::Classification => [1, 1],
        };
        let mut out = Logits {
            n: pixels.len() / per,
            classes: self.cfg.num_classes,
            grid,
            data: vec![],
        };
        let batch = self.batch;
        let graph = self.compile(size)?;
        let mut padded;
        for chunk in pixels.chunks(batch * per) {
            let n = chunk.len() / per;
            let x = if n < batch {
                padded = chunk.to_vec();
                padded.resize(batch * per, 0.0);
                &padded
            } else {
                chunk
            };
            let y = graph.run(&[("pixels", x)]);
            let y = y.first().context("the graph returned no output")?;
            out.data.extend_from_slice(&y[..y.len() / batch * n]);
        }
        Ok(out)
    }

    fn compile(&mut self, size: [usize; 2]) -> Result<&mut CompiledGraph> {
        if self.compiled.as_ref().is_none_or(|(s, _)| *s != size) {
            // free the old graph first
            self.compiled = None;
            let built = crate::graph::build(&self.cfg, self.params.clone(), self.batch, size)?;
            let graph = rlx_core::flow_util::compile_built(built, self.device)?;
            self.compiled = Some((size, graph));
        }
        let (_, graph) = self.compiled.as_mut().context("compiled above")?;
        Ok(graph)
    }
}

fn top_k(cfg: &SegformerConfig, row: &[f32], k: usize) -> Vec<Prediction> {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = row.iter().map(|v| (v - max).exp()).sum();
    let mut order: Vec<usize> = (0..row.len()).collect();
    order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
    let one = |class| Prediction {
        class,
        label: cfg.label(class),
        score: (row[class] - max).exp() / sum,
    };
    order.into_iter().take(k).map(one).collect()
}
