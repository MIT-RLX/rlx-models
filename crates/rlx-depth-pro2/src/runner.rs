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

//! [`DepthPro2`]: photos and clips → inverse depth, metric depth, focal
//! length (`DepthPro2.infer`).
//!
//! Both graphs are shape-specialized, so each distinct (frame count, padded
//! size) compiles once and is cached; a video at one resolution compiles
//! once per clip length.

use anyhow::{Context, Result, bail, ensure};
use rlx_core::flow_bridge::compile_options_for_profile;
use rlx_core::flow_util::attach_built_params;
use rlx_flow::CompileProfile;
use rlx_runtime::{CompiledGraph, Device, Session};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::config::DepthPro2Config;
use crate::depth::{DepthModel, ring_names};
use crate::fov::{FovModel, median_focal_length_px};
use crate::preprocess::{crop, normalize_rgb, pad_replicate, padded_size};
use crate::stream::{DepthStream, FramePrediction, KvRing, VideoMode};
use crate::weights::Weights;

/// `DepthPro2.infer`'s result for `frames` frames of `height × width`.
#[derive(Debug, Clone)]
pub struct Prediction {
    /// Frame count.
    pub frames: usize,
    /// Frame height.
    pub height: usize,
    /// Frame width.
    pub width: usize,
    /// Focal-normalized inverse depth, `[frames, height, width]`.
    pub inverse_depth: Vec<f32>,
    /// Depth in meters along the optical axis, `[frames, height, width]`;
    /// infinite where the inverse depth is zero (sky). `None` without a focal
    /// length (none given, no estimator loaded).
    pub depth: Option<Vec<f32>>,
    /// The focal length used, in pixels.
    pub focal_px: Option<f32>,
}

/// A loaded Depth Pro 2 model, optionally with the focal estimator.
pub struct DepthPro2 {
    device: Device,
    weights: Weights,
    model: DepthModel,
    fov: Option<(Weights, FovModel)>,
    depth_graphs: HashMap<(usize, usize, usize, bool), CompiledGraph>,
    fov_graphs: HashMap<(usize, usize, usize), CompiledGraph>,
    /// Unbuffered-streaming graphs by (padded height, padded width, window).
    cached_graphs: HashMap<(usize, usize, usize), CompiledGraph>,
    resident_cache: bool,
}

impl DepthPro2 {
    /// Open an `apple/DepthPro2-{S,B,L,H}` directory (`config.json` +
    /// `model.safetensors`), or a `model.safetensors` with its `config.json`
    /// beside it.
    pub fn open(path: impl AsRef<Path>, device: Device) -> Result<Self> {
        rlx_core::validate_standard_device("depth-pro2", device)?;
        let path = path.as_ref();
        let config_path = config_beside(path)?;
        let config = DepthPro2Config::from_file(&config_path)?;
        let weights = Weights::open(path)?;
        let model = DepthModel::new(config, &weights)?;
        Ok(Self {
            device,
            weights,
            model,
            fov: None,
            depth_graphs: HashMap::new(),
            fov_graphs: HashMap::new(),
            cached_graphs: HashMap::new(),
            resident_cache: true,
        })
    }

    /// Load the focal estimator (`apple/DepthPro2-focal`), used when no focal
    /// length is given.
    pub fn with_fov(mut self, path: impl AsRef<Path>) -> Result<Self> {
        let weights = Weights::open(path)?;
        let model = FovModel::new(&weights)?;
        self.fov = Some((weights, model));
        Ok(self)
    }

    /// The depth network's description.
    pub fn model(&self) -> &DepthModel {
        &self.model
    }

    /// The backend.
    pub fn device(&self) -> Device {
        self.device
    }

    /// Whether the focal estimator is loaded.
    pub fn has_fov(&self) -> bool {
        self.fov.is_some()
    }

    /// `DepthPro2.infer` on RGB `u8` HWC frames, concatenated. Frames of one
    /// call attend to each other and share one focal length, so pass
    /// unrelated photos one at a time.
    pub fn infer_rgb(
        &mut self,
        rgb: &[u8],
        frames: usize,
        height: usize,
        width: usize,
        f_px: Option<f32>,
    ) -> Result<Prediction> {
        let per = height * width * 3;
        ensure!(
            rgb.len() == frames * per,
            "rgb is not {frames}×{height}×{width}×3"
        );
        let mut x = Vec::with_capacity(frames * per);
        for f in rgb.chunks_exact(per) {
            x.extend(normalize_rgb(f, height, width));
        }
        self.infer(&x, frames, height, width, f_px)
    }

    /// `DepthPro2.infer` on normalized CHW frames `[frames, 3, height, width]`.
    pub fn infer(
        &mut self,
        x: &[f32],
        frames: usize,
        height: usize,
        width: usize,
        f_px: Option<f32>,
    ) -> Result<Prediction> {
        let inverse_depth = self.predict_inverse_depth(x, frames, height, width)?;
        let focal_px = match f_px {
            Some(f) => Some(f),
            None if self.fov.is_some() => {
                let fov = self.fov_degrees(x, frames, height, width)?;
                Some(median_focal_length_px(&fov, height, width))
            }
            None => None,
        };
        let depth = focal_px.map(|f| {
            inverse_depth
                .iter()
                .map(|&inv| f / (width as f32 * inv))
                .collect()
        });
        Ok(Prediction {
            frames,
            height,
            width,
            inverse_depth,
            depth,
            focal_px,
        })
    }

    /// `predict_inverse_depth`: inverse depth `[frames, height, width]`.
    pub fn predict_inverse_depth(
        &mut self,
        x: &[f32],
        frames: usize,
        height: usize,
        width: usize,
    ) -> Result<Vec<f32>> {
        Ok(self.run_depth(x, frames, height, width, false)?.remove(0))
    }

    /// [`Self::predict_inverse_depth`] plus the four tapped patch-token sets
    /// `[frames, N, C]` (for locating a mismatch against the reference).
    pub fn predict_with_taps(
        &mut self,
        x: &[f32],
        frames: usize,
        height: usize,
        width: usize,
    ) -> Result<Vec<Vec<f32>>> {
        self.run_depth(x, frames, height, width, true)
    }

    fn run_depth(
        &mut self,
        x: &[f32],
        frames: usize,
        height: usize,
        width: usize,
        taps: bool,
    ) -> Result<Vec<Vec<f32>>> {
        ensure!(
            x.len() == frames * 3 * height * width,
            "input is not {frames}×3×{height}×{width}"
        );
        let (hp, wp) = padded_size(height, width);
        let key = (frames, hp, wp, taps);
        if !self.depth_graphs.contains_key(&key) {
            let built = self.model.build(&self.weights, frames, hp, wp, taps)?;
            if !built.unused.is_empty() {
                bail!(
                    "the depth graph does not read {} checkpoint tensors, e.g. {:?}",
                    built.unused.len(),
                    &built.unused[..built.unused.len().min(4)]
                );
            }
            let compiled = compile(self.device, built.graph, built.params);
            self.depth_graphs.insert(key, compiled);
        }
        let graph = self.depth_graphs.get_mut(&key).expect("compiled above");
        let padded = pad_replicate(x, frames, height, width, hp, wp);
        let mut out = graph.run(&[("image", padded.as_slice())]);
        ensure!(!out.is_empty(), "depth graph returned no output");
        out[0] = crop(&out[0], frames, hp, wp, height, width);
        Ok(out)
    }

    /// One frame through the unbuffered graph against `ring`, which then
    /// records the frame: inverse depth `[height, width]`.
    ///
    /// The cache lives in the compiled graph as device-resident handles the
    /// graph refreshes in place (`bind_gpu_handle` + `set_gpu_handle_feed`):
    /// per frame the host sends the image, the slot mask and a count, and
    /// reads back only the depth map. A backend that cannot hold handles, or
    /// [`Self::set_resident_cache`]`(false)`, round-trips the same buffers
    /// through the host instead.
    pub(crate) fn predict_cached(
        &mut self,
        x: &[f32],
        height: usize,
        width: usize,
        ring: &mut KvRing,
    ) -> Result<Vec<f32>> {
        ensure!(
            x.len() == 3 * height * width,
            "input is not 3×{height}×{width}"
        );
        let (hp, wp) = padded_size(height, width);
        let window = ring.window();
        let key = (hp, wp, window);
        if !self.cached_graphs.contains_key(&key) {
            let built = self.model.build_cached(&self.weights, hp, wp, window)?;
            if !built.unused.is_empty() {
                bail!(
                    "the cached graph does not read {} checkpoint tensors, e.g. {:?}",
                    built.unused.len(),
                    &built.unused[..built.unused.len().min(4)]
                );
            }
            let compiled = compile(self.device, built.graph, built.params);
            self.cached_graphs.insert(key, compiled);
        }
        let dims = self.model.trunk.dims();
        let (np, c, ps) = (dims.num_prefix(), dims.embed_dim, dims.patch_size);
        let n = (hp / ps) * (wp / ps);
        let names = ring_names(self.model.config.cross_frame_blocks.len(), window);
        let sizes: Vec<usize> = names
            .iter()
            .map(|name| {
                if name.starts_with("ring_p") {
                    (window - 1) * np * c
                } else {
                    (window - 1) * n * c
                }
            })
            .collect();
        let graph = self.cached_graphs.get_mut(&key).expect("compiled above");

        // A stream's first frame: zero the ring, on the device if it can.
        if ring.is_empty() {
            let resident = self.resident_cache
                && names
                    .iter()
                    .zip(&sizes)
                    .enumerate()
                    .all(|(i, (name, &len))| {
                        graph.bind_gpu_handle(name, &vec![0.0; len])
                            && graph.set_gpu_handle_feed(name, 1 + i)
                    });
            ring.host = (!resident).then(|| sizes.iter().map(|&len| vec![0.0; len]).collect());
        }

        let padded = pad_replicate(x, 1, height, width, hp, wp);
        let [mask, count] = ring.step_inputs(np, n);
        let mut feed: Vec<(&str, &[f32])> = vec![
            ("image", padded.as_slice()),
            (mask.0.as_str(), mask.1.as_slice()),
            (count.0.as_str(), count.1.as_slice()),
        ];
        let inverse_depth = match ring.host.as_mut() {
            None => graph.run_read_outputs(&feed, Some(&[0])).swap_remove(0),
            Some(host) => {
                feed.extend(
                    names
                        .iter()
                        .map(String::as_str)
                        .zip(host.iter().map(Vec::as_slice)),
                );
                let mut out = graph.run(&feed);
                ensure!(
                    out.len() == 1 + names.len(),
                    "cached graph returned {} outputs",
                    out.len()
                );
                let depth = std::mem::take(&mut out[0]);
                *host = out.split_off(1);
                depth
            }
        };
        ring.advance();
        Ok(crop(&inverse_depth, 1, hp, wp, height, width))
    }

    /// Keep the unbuffered cache on the device (the default) or round-trip
    /// it through the host every frame. Both run the same graph, so their
    /// results are identical; the host path is the fallback for backends
    /// without resident handles and a reference for checking them.
    pub fn set_resident_cache(&mut self, resident: bool) {
        self.resident_cache = resident;
    }

    /// Open a session over one video (`DepthPro2.stream`): feed frames with
    /// [`DepthStream::step`], end with [`DepthStream::flush`].
    ///
    /// `window` is the clip length (buffered) or the cache size, the current
    /// frame included (unbuffered); `overlap` the frames consecutive clips
    /// share (buffered only). Without `f_px` the focal length is the median
    /// estimate over the frames so far, kept once `window` are in.
    pub fn stream(
        &mut self,
        window: usize,
        overlap: usize,
        f_px: Option<f32>,
        mode: VideoMode,
    ) -> Result<DepthStream<'_>> {
        DepthStream::new(self, window, overlap, f_px, mode)
    }

    /// `DepthPro2.infer_video`: every frame of a video (normalized CHW
    /// frames of one size, concatenated), one prediction per frame, in order.
    /// Without `f_px`, the focal length is estimated once from the first
    /// `window` frames and used for all of them (a file can look ahead,
    /// unlike a live feed).
    pub fn infer_video(
        &mut self,
        x: &[f32],
        frames: usize,
        height: usize,
        width: usize,
        window: usize,
        overlap: usize,
        f_px: Option<f32>,
        mode: VideoMode,
    ) -> Result<Vec<FramePrediction>> {
        let per = 3 * height * width;
        ensure!(
            x.len() == frames * per,
            "input is not {frames}×3×{height}×{width}"
        );
        if frames == 0 {
            return Ok(Vec::new());
        }
        let f_px = match f_px {
            Some(f) => Some(f),
            None if self.fov.is_some() => {
                let head = frames.min(window.max(1));
                let fov = self.fov_degrees(&x[..head * per], head, height, width)?;
                Some(median_focal_length_px(&fov, height, width))
            }
            None => None,
        };
        let mut stream = self.stream(window, overlap, f_px, mode)?;
        let mut out = Vec::with_capacity(frames);
        for f in x.chunks_exact(per) {
            out.extend(stream.step(f, height, width)?);
        }
        out.extend(stream.flush()?);
        Ok(out)
    }

    /// The focal estimator's per-frame `(horizontal, vertical)` field of view
    /// in degrees, for normalized CHW frames.
    pub fn fov_degrees(
        &mut self,
        x: &[f32],
        frames: usize,
        height: usize,
        width: usize,
    ) -> Result<Vec<[f32; 2]>> {
        let Some((weights, model)) = &self.fov else {
            bail!("no focal estimator loaded (DepthPro2::with_fov)");
        };
        let key = (frames, height, width);
        if !self.fov_graphs.contains_key(&key) {
            let built = model.build(weights, frames, height, width)?;
            if !built.unused.is_empty() {
                bail!(
                    "the focal graph does not read {} checkpoint tensors, e.g. {:?}",
                    built.unused.len(),
                    &built.unused[..built.unused.len().min(4)]
                );
            }
            let compiled = compile(self.device, built.graph, built.params);
            self.fov_graphs.insert(key, compiled);
        }
        let graph = self.fov_graphs.get_mut(&key).expect("compiled above");
        let out = graph.run(&[("image", x)]);
        let logits = out.first().context("focal graph returned no output")?;
        Ok(model.fov_degrees(logits, height, width))
    }
}

fn compile(
    device: Device,
    graph: rlx_ir::Graph,
    params: HashMap<String, Vec<f32>>,
) -> CompiledGraph {
    let opts = compile_options_for_profile(&CompileProfile::encoder(), device);
    let mut compiled = Session::new(device).compile_with(graph, &opts);
    attach_built_params(&mut compiled, params, &[]);
    compiled
}

/// `config.json` in a model directory, or beside a weights file.
fn config_beside(path: &Path) -> Result<PathBuf> {
    let dir = if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or(Path::new("."))
    };
    let p = dir.join("config.json");
    ensure!(p.is_file(), "no config.json in {}", dir.display());
    Ok(p)
}
