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

//! [`OpenClipVision`]: load, compile, encode.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use image::DynamicImage;
use rlx_core::validate_standard_device;
use rlx_core::weight_map::WeightMap;
use rlx_runtime::{CompiledGraph, Device};

use crate::config::OpenClipVisionConfig;
use crate::flow::{VisionOutputs, build_vision_flow};
use crate::preprocess::{preprocess_rgb, unfold_patches};

#[derive(Debug, Clone)]
pub struct OpenClipVisionBuilder {
    weights: Option<PathBuf>,
    config: Option<OpenClipVisionConfig>,
    device: Device,
    batch: usize,
    outputs: VisionOutputs,
}

impl Default for OpenClipVisionBuilder {
    fn default() -> Self {
        Self {
            weights: None,
            config: None,
            device: Device::Cpu,
            batch: 1,
            outputs: VisionOutputs {
                hidden_layers: vec![],
                projection: true,
            },
        }
    }
}

impl OpenClipVisionBuilder {
    /// A folder with `model.safetensors` and `config.json`, or the weights file.
    pub fn weights(mut self, p: impl Into<PathBuf>) -> Self {
        self.weights = Some(p.into());
        self
    }
    /// Default: `config.json` beside the weights.
    pub fn config(mut self, c: OpenClipVisionConfig) -> Self {
        self.config = Some(c);
        self
    }
    pub fn device(mut self, d: Device) -> Self {
        self.device = d;
        self
    }
    /// Images per graph run (default 1); any number can be encoded.
    pub fn batch(mut self, n: usize) -> Self {
        self.batch = n.max(1);
        self
    }
    /// Hidden states to return (see [`VisionOutputs::hidden_layers`]).
    pub fn hidden_layers(mut self, l: &[usize]) -> Self {
        self.outputs.hidden_layers = l.to_vec();
        self
    }
    /// Whether to compute the image embedding (default true).
    pub fn projection(mut self, on: bool) -> Self {
        self.outputs.projection = on;
        self
    }

    pub fn build(self) -> Result<OpenClipVision> {
        let p = self
            .weights
            .as_deref()
            .context(".weights(...) is required")?;
        let (dir, file) = if p.extension().is_some() && !p.is_dir() {
            (p.parent().unwrap_or(Path::new(".")), p.to_path_buf())
        } else {
            (p, p.join("model.safetensors"))
        };
        let cfg = match self.config.clone() {
            Some(c) => c,
            None => OpenClipVisionConfig::from_file(dir.join("config.json"))?,
        };
        let mut w = WeightMap::from_file(file.to_str().context("non-UTF-8 weights path")?)?;
        self.build_from(cfg, &mut w)
    }

    /// As [`Self::build`], from tensors in memory (consumed).
    pub fn build_from(
        self,
        cfg: OpenClipVisionConfig,
        w: &mut WeightMap,
    ) -> Result<OpenClipVision> {
        validate_standard_device("openclip", self.device)?;
        let built = build_vision_flow(&cfg, w, self.batch, &self.outputs)?;
        let graph = rlx_core::flow_util::compile_built(built, self.device)?;
        Ok(OpenClipVision {
            cfg,
            batch: self.batch,
            order: self.outputs.order(),
            graph,
        })
    }
}

/// Outputs for `n` images.
#[derive(Debug, Clone, Default)]
pub struct ImageEncoding {
    pub n: usize,
    /// `[n, projection_dim]`, not normalised; empty without the projection.
    pub image_embeds: Vec<f32>,
    /// `(l, [n, seq_len, hidden_size])`, by increasing `l`; row 0 is the class token.
    pub hidden: Vec<(usize, Vec<f32>)>,
    grid: usize,
    width: usize,
}

impl ImageEncoding {
    /// Patch tokens of hidden state `l` as a map `[n, side, side, hidden_size]`,
    /// averaged over `pool × pool` patches, with its `side`.
    pub fn patch_grid(&self, l: usize, pool: usize) -> Result<(usize, Vec<f32>)> {
        let (_, h) = self
            .hidden
            .iter()
            .find(|(k, _)| *k == l)
            .with_context(|| format!("hidden state {l} was not requested"))?;
        let (g, d) = (self.grid, self.width);
        ensure!(
            pool > 0 && g % pool == 0,
            "{pool}x{pool} pooling of a {g}x{g} grid"
        );
        let side = g / pool;
        let k = 1.0 / (pool * pool) as f32;
        let mut out = vec![0f32; self.n * side * side * d];
        for (img, o) in h
            .chunks_exact((1 + g * g) * d)
            .zip(out.chunks_exact_mut(side * side * d))
        {
            for (i, t) in img[d..].chunks_exact(d).enumerate() {
                let at = (i / g / pool * side + i % g / pool) * d;
                for (a, b) in o[at..at + d].iter_mut().zip(t) {
                    *a += b * k;
                }
            }
        }
        Ok((side, out))
    }
}

/// A compiled vision tower.
pub struct OpenClipVision {
    cfg: OpenClipVisionConfig,
    batch: usize,
    order: Vec<Option<usize>>,
    graph: CompiledGraph,
}

impl OpenClipVision {
    pub fn builder() -> OpenClipVisionBuilder {
        OpenClipVisionBuilder::default()
    }

    pub fn config(&self) -> &OpenClipVisionConfig {
        &self.cfg
    }

    /// Preprocess and encode images of any size.
    pub fn encode(&mut self, images: &[DynamicImage]) -> Result<ImageEncoding> {
        let mut px = Vec::new();
        for im in images {
            let im = im.to_rgb8();
            let (w, h) = (im.width() as usize, im.height() as usize);
            px.extend(preprocess_rgb(im.as_raw(), w, h, self.cfg.image_size)?);
        }
        self.encode_pixels(&px)
    }

    /// Encode normalised pixels `[n, 3, image_size, image_size]`.
    pub fn encode_pixels(&mut self, pixels: &[f32]) -> Result<ImageEncoding> {
        let s = self.cfg.image_size;
        let per = 3 * s * s;
        ensure!(
            !pixels.is_empty() && pixels.len().is_multiple_of(per),
            "{} values are not [n, 3, {s}, {s}]",
            pixels.len()
        );
        let mut out = ImageEncoding {
            n: pixels.len() / per,
            grid: self.cfg.grid(),
            width: self.cfg.hidden_size,
            hidden: self.order.iter().flatten().map(|&l| (l, vec![])).collect(),
            ..Default::default()
        };
        out.hidden.sort_unstable_by_key(|h| h.0);
        for chunk in pixels.chunks(self.batch * per) {
            let n = chunk.len() / per;
            let mut x: Vec<f32> = chunk
                .chunks_exact(per)
                .flat_map(|im| unfold_patches(im, s, self.cfg.patch_size))
                .collect();
            x.resize(x.len() / n * self.batch, 0.0);
            let got = self.graph.run(&[("patches", x.as_slice())]);
            ensure!(
                got.len() == self.order.len(),
                "the graph returned {} outputs, expected {}",
                got.len(),
                self.order.len()
            );
            for (o, y) in self.order.iter().zip(got) {
                let y = &y[..y.len() / self.batch * n];
                match o {
                    None => out.image_embeds.extend_from_slice(y),
                    Some(l) => {
                        let h = out.hidden.iter_mut().find(|h| h.0 == *l);
                        h.context("output order")?.1.extend_from_slice(y);
                    }
                }
            }
        }
        Ok(out)
    }
}
