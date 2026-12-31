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

//! [`DepthAnything`]: load, compile per input size, predict.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use image::{DynamicImage, ImageBuffer, Luma};
use rlx_core::flow_bridge::compile_options_for_profile;
use rlx_core::flow_util::attach_built_params;
use rlx_core::validate_standard_device;
use rlx_depth_pro2::weights::Weights;
use rlx_flow::CompileProfile;
use rlx_runtime::{CompiledGraph, Device, Session};

use crate::config::{DepthAnythingConfig, DepthKind};
use crate::graph;
use crate::preprocess::{Preprocess, Resampler};
use crate::resize::bicubic;

/// Compiled input sizes kept. Each holds its own copy of the weights.
pub const MAX_GRAPHS: usize = 3;

#[derive(Debug, Clone)]
pub struct DepthAnythingBuilder {
    dir: Option<PathBuf>,
    device: Device,
    resampler: Resampler,
}

impl DepthAnythingBuilder {
    /// A folder with `config.json`, `preprocessor_config.json` and `model.safetensors`.
    pub fn model_dir(mut self, dir: impl AsRef<Path>) -> Self {
        self.dir = Some(dir.as_ref().to_path_buf());
        self
    }

    pub fn device(mut self, d: Device) -> Self {
        self.device = d;
        self
    }

    /// Resize arithmetic (default torchvision).
    pub fn resampler(mut self, r: Resampler) -> Self {
        self.resampler = r;
        self
    }

    pub fn build(&self) -> Result<DepthAnything> {
        let dir = self.dir.as_deref().context(".model_dir(...) is required")?;
        self.build_from(
            DepthAnythingConfig::from_file(&dir.join("config.json"))?,
            Preprocess::from_file(&dir.join("preprocessor_config.json"))?,
            Weights::open(dir)?,
        )
    }

    /// As [`Self::build`], from parts in memory.
    pub fn build_from(
        &self,
        config: DepthAnythingConfig,
        mut preprocess: Preprocess,
        weights: Weights,
    ) -> Result<DepthAnything> {
        validate_standard_device("depth-anything", self.device)?;
        graph::check(&config, &weights)?;
        preprocess.resampler = self.resampler;
        Ok(DepthAnything {
            config,
            preprocess,
            weights,
            device: self.device,
            graphs: vec![],
        })
    }
}

/// A depth map, row by row. See [`DepthKind`] for the unit.
#[derive(Debug, Clone, PartialEq)]
pub struct Depth {
    pub height: usize,
    pub width: usize,
    pub data: Vec<f32>,
}

impl Depth {
    /// Smallest and largest value.
    pub fn range(&self) -> (f32, f32) {
        self.data
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| {
                (lo.min(v), hi.max(v))
            })
    }

    /// `post_process_depth_estimation`: bicubic resize to `height` x `width`.
    pub fn resized(&self, height: usize, width: usize) -> Self {
        Self {
            height,
            width,
            data: bicubic(&self.data, [self.height, self.width], [height, width], 1),
        }
    }

    /// 16-bit image of `(value - offset) * scale`, rounded and clamped.
    pub fn to_luma16(&self, offset: f32, scale: f32) -> ImageBuffer<Luma<u16>, Vec<u16>> {
        let px = self
            .data
            .iter()
            .map(|v| ((v - offset) * scale).round() as u16)
            .collect();
        ImageBuffer::from_raw(self.width as u32, self.height as u32, px)
            .expect("a depth map holds height * width values")
    }
}

struct Compiled {
    key: (usize, [usize; 2]),
    output: [usize; 2],
    graph: CompiledGraph,
}

/// A loaded Depth Anything checkpoint.
pub struct DepthAnything {
    config: DepthAnythingConfig,
    preprocess: Preprocess,
    weights: Weights,
    device: Device,
    /// Most recently used last.
    graphs: Vec<Compiled>,
}

impl DepthAnything {
    pub fn builder() -> DepthAnythingBuilder {
        DepthAnythingBuilder {
            dir: None,
            device: Device::Cpu,
            resampler: Resampler::Torchvision,
        }
    }

    pub fn config(&self) -> &DepthAnythingConfig {
        &self.config
    }

    pub fn preprocess(&self) -> &Preprocess {
        &self.preprocess
    }

    /// Whether the output is in metres.
    pub fn is_metric(&self) -> bool {
        self.config.kind == DepthKind::Metric
    }

    /// Depth of a photo, at the photo's size.
    pub fn predict(&mut self, image: &DynamicImage) -> Result<Depth> {
        let im = image.to_rgb8();
        self.predict_rgb(im.as_raw(), im.height() as usize, im.width() as usize)
    }

    /// Depth of an RGB8 image `[height, width, 3]`, at its size.
    pub fn predict_rgb(&mut self, rgb: &[u8], height: usize, width: usize) -> Result<Depth> {
        let (pixels, size) = self.preprocess.apply(rgb, height, width)?;
        let mut maps = self.run_pixels(&pixels, size)?;
        Ok(maps.remove(0).resized(height, width))
    }

    /// Run normalised pixels `[n, 3, height, width]` of any size: `n` depth maps, each
    /// of the input's size cut to whole patches.
    pub fn run_pixels(&mut self, pixels: &[f32], size: [usize; 2]) -> Result<Vec<Depth>> {
        let per = 3 * size[0] * size[1];
        ensure!(
            per > 0 && !pixels.is_empty() && pixels.len().is_multiple_of(per),
            "{} values are not [n, 3, {}, {}]",
            pixels.len(),
            size[0],
            size[1]
        );
        let key = (pixels.len() / per, size);
        let net = match self.graphs.iter().position(|g| g.key == key) {
            Some(i) => self.graphs.remove(i),
            None => {
                if self.graphs.len() == MAX_GRAPHS {
                    self.graphs.remove(0);
                }
                let built = graph::build(&self.config, &self.weights, key.0, size)?;
                let opts = compile_options_for_profile(&CompileProfile::encoder(), self.device);
                let mut graph = Session::new(self.device).compile_with(built.graph, &opts);
                attach_built_params(&mut graph, built.params, &[]);
                Compiled {
                    key,
                    output: built.output,
                    graph,
                }
            }
        };
        self.graphs.push(net);
        let net = self.graphs.last_mut().expect("pushed above");
        let out = net.graph.run(&[("pixels", pixels)]);
        let out = out.first().context("the graph returned no output")?;
        let [height, width] = net.output;
        ensure!(
            out.len() == key.0 * height * width,
            "the graph returned {} values for {} maps of {width}x{height}",
            out.len(),
            key.0
        );
        Ok(out
            .chunks_exact(height * width)
            .map(|d| Depth {
                height,
                width,
                data: d.to_vec(),
            })
            .collect())
    }
}
