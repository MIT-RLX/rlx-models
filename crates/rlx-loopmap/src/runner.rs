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

//! [`LoopMap`]: image sets → cameras and depth by iterating the aggregator
//! until its latent state settles.
//!
//! Four shape-specialized graphs per image-set geometry, compiled on first
//! use and cached:
//!
//! | graph    | inputs                      | outputs                          |
//! |----------|-----------------------------|----------------------------------|
//! | `encode` | images `[F, 3, H, W]`       | `x₀` `[F, T, C]`                 |
//! | `pass`   | `x₀`, `z`, gate `[F]`       | `z'`, latent change `δ` `[1]`    |
//! | `final`  | `x₀`, `z`, gate             | poses `[F, 9]`, 4 layers `[F, N, 2C]` |
//! | `dense`  | 4 layers of ≤ 8 views       | depth `[8, H, W]`                |
//!
//! Heads never run on passes that are not decoded: a decoded pass is run
//! again through `final` from the state before it (deterministic, so the
//! same numbers), which costs one aggregator pass per decode instead of
//! keeping every pass's cached layers. Dense decoding goes eight views at a
//! time, as the released head chunks it.

use anyhow::{Context, Result, bail, ensure};
use rlx_core::flow_bridge::compile_options_for_profile;
use rlx_core::flow_util::attach_built_params;
use rlx_depth_pro2::Weights;
use rlx_flow::CompileProfile;
use rlx_ir::{DType, HirGraphExt, Shape};
use rlx_runtime::{CompiledGraph, Device, Session};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use crate::camera::{Cameras, decode_cameras_and_points};
use crate::config::{IMAGE_MEAN, IMAGE_STD, LoopMapConfig, POSE_DIM};
use crate::graph::{Geometry, Model};
use crate::nn::{Built, Net};

/// Views decoded per dense-head run (`frames_chunk_size` of the release).
pub const DENSE_CHUNK: usize = 8;

/// The latent-change stopping rule (`AdaptiveStoppingConfig`).
#[derive(Debug, Clone, Copy)]
pub struct Stopping {
    /// Stop once the change is below this (`γ`, 0.2).
    pub cutoff: f32,
    /// Passes at most (`K_max`, 32).
    pub max_steps: usize,
    /// Consecutive transitions below the cutoff needed (1).
    pub patience: usize,
}

impl Default for Stopping {
    fn default() -> Self {
        Self {
            cutoff: 0.2,
            max_steps: 32,
            patience: 1,
        }
    }
}

impl Stopping {
    /// Exactly `k` passes (`cutoff = 0` never fires).
    pub fn fixed(k: usize) -> Self {
        Self {
            cutoff: 0.0,
            max_steps: k,
            patience: 1,
        }
    }
}

/// One decoded pass.
#[derive(Debug, Clone)]
pub struct Decoded {
    /// Camera-head pose encodings `[F, 9]`: translation, quaternion (x y z
    /// w) and vertical / horizontal FoV of the camera-from-world transform.
    pub pose_enc: Vec<f32>,
    /// Depth `[F, H, W]`.
    pub depth: Vec<f32>,
}

/// A refinement loop's result (`LoopMapOutput`).
#[derive(Debug, Clone)]
pub struct LoopOutput {
    /// Geometry of the image set.
    pub geometry: Geometry,
    /// The endpoint: the stop pass's decode.
    pub endpoint: Decoded,
    /// The pass the rule stopped at (`K_stop`), `max_steps` if it never fired.
    pub stop_step: usize,
    /// Whether the rule fired.
    pub stopped: bool,
    /// Latent change of every pass from the second on.
    pub signals: Vec<f32>,
    /// Further passes requested with `decode_steps`.
    pub decoded: BTreeMap<usize, Decoded>,
    /// Passes run (decodes not counted).
    pub executed_steps: usize,
}

impl LoopOutput {
    /// Camera-to-world poses, intrinsics and world points of the endpoint,
    /// relative to the first view.
    pub fn cameras(&self) -> Result<Cameras> {
        decode_cameras_and_points(
            &self.endpoint.pose_enc,
            &self.endpoint.depth,
            self.geometry.frames,
            self.geometry.height,
            self.geometry.width,
            true,
        )
    }
}

/// Everything a loop needs to continue (`LoopState`): the image encoding,
/// the latent state after `steps` passes and the one before it.
#[derive(Debug, Clone)]
pub struct LoopState {
    /// Geometry (frames grow when views are appended or states merged).
    pub geometry: Geometry,
    /// `x₀` `[F, T, C]`.
    pub x0: Vec<f32>,
    /// Latent state `[F, T, C]` (zeros before the first pass).
    pub z: Vec<f32>,
    /// Per-view gate of the next pass: 0 for a view's first pass, 1 after.
    pub gate: Vec<f32>,
    /// The state and gate the last pass started from (decoding re-runs it).
    prev: Option<(Vec<f32>, Vec<f32>)>,
    /// Passes run.
    pub steps: usize,
}

impl LoopState {
    /// Views.
    pub fn frames(&self) -> usize {
        self.geometry.frames
    }

    /// The latent state and gate the last pass started from (what a decode
    /// re-runs, and what training feeds its graph as the detached history).
    pub fn last_input(&self) -> Option<(&[f32], &[f32])> {
        self.prev
            .as_ref()
            .map(|(z, g)| (z.as_slice(), g.as_slice()))
    }
}

/// A loaded LoopMap checkpoint on one device.
pub struct LoopMap {
    device: Device,
    weights: Weights,
    model: Model,
    graphs: HashMap<(&'static str, Geometry), CompiledGraph>,
}

impl LoopMap {
    /// Open a directory with `model.safetensors` + `config.json` (the Hub
    /// layout), or a `.safetensors` file with `config.json` beside it (or none:
    /// the released architecture).
    pub fn open(path: impl AsRef<Path>, device: Device) -> Result<Self> {
        rlx_core::validate_standard_device("loopmap", device)?;
        let path = path.as_ref();
        let (file, config) = resolve(path)?;
        let config = match config {
            Some(c) => LoopMapConfig::from_file(&c)?,
            None => LoopMapConfig::default(),
        };
        let weights = Weights::open(&file)?;
        Self::from_weights(weights, config, device)
    }

    /// Wrap in-memory tensors.
    pub fn from_weights(weights: Weights, config: LoopMapConfig, device: Device) -> Result<Self> {
        let model = Model::new(config, &weights)?;
        Ok(Self {
            device,
            weights,
            model,
            graphs: HashMap::new(),
        })
    }

    /// The architecture.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// The checkpoint tensors.
    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    /// Replace parameters by name (e.g. after a training step); compiled
    /// graphs that hold them are updated in place.
    pub fn set_params(&mut self, params: &HashMap<String, Vec<f32>>) {
        for graph in self.graphs.values_mut() {
            for (name, data) in params {
                graph.set_param(name, data);
            }
        }
    }

    /// Images `[F, 3, H, W]` in `[0, 1]` → a fresh state (first view is the
    /// reference).
    pub fn encode(&mut self, images: &[f32], g: Geometry) -> Result<LoopState> {
        let x0 = self.encode_x0(images, g, true)?;
        let len = x0.len();
        Ok(LoopState {
            geometry: g,
            x0,
            z: vec![0.0; len],
            gate: vec![0.0; g.frames],
            prev: None,
            steps: 0,
        })
    }

    fn encode_x0(&mut self, images: &[f32], g: Geometry, reference: bool) -> Result<Vec<f32>> {
        self.model.check(g)?;
        ensure!(
            images.len() == g.frames * 3 * g.height * g.width,
            "images are not {}×3×{}×{}",
            g.frames,
            g.height,
            g.width
        );
        let x = normalize(images, g);
        let kind = if reference { "encode" } else { "encode_more" };
        let graph = self.graph(kind, g)?;
        let mut out = graph.run(&[("images", x.as_slice())]);
        ensure!(!out.is_empty(), "encode graph returned nothing");
        Ok(out.swap_remove(0))
    }

    /// Run one pass; returns the latent change when every view had a pass
    /// before (`None` on a state's first pass).
    pub fn step(&mut self, s: &mut LoopState) -> Result<Option<f32>> {
        let g = s.geometry;
        let graph = self.graph("pass", g)?;
        let out = graph.run(&[
            ("x0", s.x0.as_slice()),
            ("z", s.z.as_slice()),
            ("gate", s.gate.as_slice()),
        ]);
        ensure!(out.len() == 2, "pass graph returned {} outputs", out.len());
        let mut out = out.into_iter();
        let z = out.next().expect("z");
        let delta = out.next().expect("delta")[0];
        let all_seen = s.gate.iter().all(|&v| v == 1.0);
        let prev_z = std::mem::replace(&mut s.z, z);
        let prev_gate = std::mem::replace(&mut s.gate, vec![1.0; g.frames]);
        s.prev = Some((prev_z, prev_gate));
        s.steps += 1;
        Ok(all_seen.then_some(delta))
    }

    /// Decode the state's last pass: poses and depth.
    pub fn decode(&mut self, s: &LoopState) -> Result<Decoded> {
        let (z, gate) = s.prev.as_ref().context("decode needs at least one pass")?;
        let g = s.geometry;
        let fin = self.graph("final", g)?;
        let mut out = fin.run(&[
            ("x0", s.x0.as_slice()),
            ("z", z.as_slice()),
            ("gate", gate.as_slice()),
        ]);
        ensure!(out.len() == 5, "final graph returned {} outputs", out.len());
        let layers: Vec<Vec<f32>> = out.drain(1..).collect();
        let pose_enc = out.swap_remove(0);
        let depth = self.dense(&layers, g)?;
        Ok(Decoded { pose_enc, depth })
    }

    /// Depth `[F, H, W]` from the four cached layers' patch tokens.
    fn dense(&mut self, layers: &[Vec<f32>], g: Geometry) -> Result<Vec<f32>> {
        let chunk = g.frames.min(DENSE_CHUNK);
        let per_view = layers[0].len() / g.frames;
        let hw = g.height * g.width;
        let cg = Geometry { frames: chunk, ..g };
        let mut depth = Vec::with_capacity(g.frames * hw);
        let mut start = 0;
        while start < g.frames {
            let n = chunk.min(g.frames - start);
            let feeds: Vec<Vec<f32>> = layers
                .iter()
                .map(|l| {
                    let mut v = l[start * per_view..(start + n) * per_view].to_vec();
                    // Pad a short last chunk; padded views decode independently and are dropped.
                    v.resize(chunk * per_view, 0.0);
                    v
                })
                .collect();
            let graph = self.graph("dense", cg)?;
            let names = ["layer0", "layer1", "layer2", "layer3"];
            let inputs: Vec<(&str, &[f32])> = names
                .iter()
                .zip(&feeds)
                .map(|(n, v)| (*n, v.as_slice()))
                .collect();
            let out = graph.run(&inputs);
            ensure!(!out.is_empty(), "dense graph returned nothing");
            depth.extend_from_slice(&out[0][..n * hw]);
            start += n;
        }
        Ok(depth)
    }

    /// `LoopMap.forward`: encode, then pass until the stopping rule fires
    /// (or `stopping.max_steps`), decoding the stop pass and every pass in
    /// `decode_steps`.
    pub fn run(
        &mut self,
        images: &[f32],
        g: Geometry,
        stopping: Stopping,
        decode_steps: &[usize],
    ) -> Result<LoopOutput> {
        let mut state = self.encode(images, g)?;
        self.run_state(&mut state, stopping, decode_steps)
    }

    /// Continue `state` for up to `stopping.max_steps` passes in total
    /// (absolute pass indices), as [`Self::run`] does from a fresh state.
    pub fn run_state(
        &mut self,
        state: &mut LoopState,
        stopping: Stopping,
        decode_steps: &[usize],
    ) -> Result<LoopOutput> {
        ensure!(stopping.max_steps >= 1, "max_steps must be at least 1");
        ensure!(stopping.patience >= 1, "patience must be at least 1");
        ensure!(stopping.cutoff >= 0.0, "cutoff must be non-negative");
        let mut decode: Vec<usize> = decode_steps.to_vec();
        decode.sort_unstable();
        decode.dedup();
        if let (Some(&lo), Some(&hi)) = (decode.first(), decode.last()) {
            ensure!(
                lo >= 1 && hi <= stopping.max_steps,
                "decode_steps must lie in [1, {}]",
                stopping.max_steps
            );
        }
        let mut hits = 0usize;
        let mut stop: Option<usize> = None;
        let mut endpoint: Option<Decoded> = None;
        let mut signals = Vec::new();
        let mut decoded = BTreeMap::new();
        let mut executed = 0;
        while state.steps < stopping.max_steps {
            let delta = self.step(state)?;
            executed += 1;
            let k = state.steps;
            let mut is_endpoint = false;
            if stop.is_none() {
                if let Some(d) = delta {
                    signals.push(d);
                    hits = if d < stopping.cutoff { hits + 1 } else { 0 };
                    if hits >= stopping.patience {
                        stop = Some(k);
                        is_endpoint = true;
                    }
                }
                if k == stopping.max_steps && stop.is_none() {
                    is_endpoint = true;
                }
            }
            if is_endpoint || decode.contains(&k) {
                let d = self.decode(state)?;
                if decode.contains(&k) {
                    decoded.insert(k, d.clone());
                }
                if is_endpoint {
                    endpoint = Some(d);
                }
            }
            let done = stop.is_some() || k == stopping.max_steps;
            if done && decode.last().is_none_or(|&last| k >= last) {
                break;
            }
        }
        let Some(endpoint) = endpoint else {
            bail!("the loop ended without an endpoint (state already past max_steps?)");
        };
        Ok(LoopOutput {
            geometry: state.geometry,
            endpoint,
            stop_step: stop.unwrap_or(stopping.max_steps),
            stopped: stop.is_some(),
            signals,
            decoded,
            executed_steps: executed,
        })
    }

    /// Incremental reconstruction: encode `images` (same size) as further
    /// views of `state`. They take their first pass on the next step while
    /// the existing views refine.
    pub fn append_views(
        &mut self,
        state: &mut LoopState,
        images: &[f32],
        frames: usize,
    ) -> Result<()> {
        let g = Geometry {
            frames,
            ..state.geometry
        };
        let x0 = self.encode_x0(images, g, false)?;
        state.x0.extend_from_slice(&x0);
        state.z.resize(state.x0.len(), 0.0);
        state.gate.extend(std::iter::repeat_n(0.0, frames));
        state.geometry.frames += frames;
        state.prev = None;
        Ok(())
    }

    /// Hierarchical / multi-session reconstruction: one state of the views
    /// of `a` then `b`, each keeping its latent state. `b`'s first view
    /// stops being a reference (its camera and register tokens switch to
    /// the second variant), so the merged frame is `a`'s.
    pub fn merge(&self, a: &LoopState, b: &LoopState) -> Result<LoopState> {
        ensure!(
            a.geometry.height == b.geometry.height && a.geometry.width == b.geometry.width,
            "merged states must share the image size"
        );
        let t = self.model.tokens(a.geometry);
        let c = self.model.config.embed_dim;
        let pts = self.model.config.patch_token_start();
        let mut bx = b.x0.clone();
        let (cam, _) = self.weights.get("camera_token")?;
        let (reg, _) = self.weights.get("register_token")?;
        let r = self.model.config.num_register_tokens;
        // Second variant: camera_token[0, 1, 0], register_token[0, 1, :].
        bx[..c].copy_from_slice(&cam[c..2 * c]);
        bx[c..pts * c].copy_from_slice(&reg[r * c..2 * r * c]);
        debug_assert_eq!(bx.len() % (t * c), 0);
        let mut x0 = a.x0.clone();
        x0.extend_from_slice(&bx);
        let mut z = a.z.clone();
        z.extend_from_slice(&b.z);
        let mut gate = a.gate.clone();
        gate.extend_from_slice(&b.gate);
        Ok(LoopState {
            geometry: Geometry {
                frames: a.geometry.frames + b.geometry.frames,
                ..a.geometry
            },
            x0,
            z,
            gate,
            prev: None,
            steps: a.steps.min(b.steps),
        })
    }

    /// Build (if needed) and fetch the compiled `kind` graph for `g`.
    fn graph(&mut self, kind: &'static str, g: Geometry) -> Result<&mut CompiledGraph> {
        let key = (kind, g);
        if !self.graphs.contains_key(&key) {
            let built = build(kind, &self.model, &self.weights, g)?;
            let opts = compile_options_for_profile(&CompileProfile::encoder(), self.device);
            let mut compiled = Session::new(self.device).compile_with(built.graph, &opts);
            attach_built_params(&mut compiled, built.params, &[]);
            self.graphs.insert(key, compiled);
        }
        Ok(self.graphs.get_mut(&key).expect("inserted above"))
    }
}

/// Build graph `kind` for `g`.
pub fn build(kind: &str, model: &Model, w: &Weights, g: Geometry) -> Result<Built> {
    let c = model.config.embed_dim;
    let t = model.tokens(g);
    let f = g.frames;
    let mut n = Net::new(&format!("loopmap_{kind}"), w);
    let state_shape = Shape::new(&[f, t, c], DType::F32);
    let outputs = match kind {
        "encode" | "encode_more" => {
            let images = n.b.input("images", &[f, 3, g.height, g.width]);
            vec![model.encode(&mut n, images, g, kind == "encode")?]
        }
        "pass" | "final" => {
            let x0 = n.b.g().input("x0", state_shape.clone());
            let z = n.b.g().input("z", state_shape);
            let gate = n.b.input("gate", &[f]);
            let a = model.fuse(&mut n, x0, z, gate, g)?;
            let pass = model.aggregate(&mut n, a, g)?;
            if kind == "pass" {
                let delta = model.change(&mut n, z, pass.z, g);
                vec![pass.z, delta]
            } else {
                let last = *pass.cached.last().expect("final layer is cached");
                let pose = model.camera_head(&mut n, last, g)?;
                let pts = model.config.patch_token_start();
                let mut outs = vec![pose];
                for &l in &pass.cached {
                    outs.push(n.b.g().narrow_(l, 1, pts, t - pts));
                }
                outs
            }
        }
        "dense" => {
            let np = t - model.config.patch_token_start();
            let layers: Vec<_> = (0..4)
                .map(|i| n.b.input(&format!("layer{i}"), &[f, np, 2 * c]))
                .collect();
            vec![model.dense_head(&mut n, &layers, g)?]
        }
        other => bail!("unknown graph kind {other}"),
    };
    n.finish(outputs)
}

/// Names of `w` that no graph reads: building `encode`, `final` and `dense`
/// for `g` must cover the whole checkpoint.
pub fn unused_tensors(model: &Model, w: &Weights, g: Geometry) -> Result<Vec<String>> {
    let mut used = std::collections::HashSet::new();
    for kind in ["encode", "final", "dense"] {
        let gg = if kind == "dense" {
            Geometry {
                frames: g.frames.min(DENSE_CHUNK),
                ..g
            }
        } else {
            g
        };
        used.extend(build(kind, model, w, gg)?.used);
    }
    // Released buffers rlx recomputes or never needs.
    let ignored = |n: &str| n.starts_with("dense_head.proj_conf.");
    Ok(w.names()
        .into_iter()
        .filter(|n| !used.contains(*n) && !ignored(n))
        .map(str::to_string)
        .collect())
}

/// ImageNet normalization of `[F, 3, H, W]` frames in `[0, 1]`.
pub fn normalize(images: &[f32], g: Geometry) -> Vec<f32> {
    let hw = g.height * g.width;
    let mut x = images.to_vec();
    for (i, v) in x.iter_mut().enumerate() {
        let ch = (i / hw) % 3;
        *v = (*v - IMAGE_MEAN[ch]) / IMAGE_STD[ch];
    }
    x
}

/// The weights file and optional `config.json` of `path`.
fn resolve(path: &Path) -> Result<(PathBuf, Option<PathBuf>)> {
    if path.is_dir() {
        let mut file = path.join("model.safetensors");
        if !file.is_file() {
            let legacy = path.join("loopmap.safetensors");
            if legacy.is_file() {
                file = legacy;
            }
        }
        ensure!(file.is_file(), "no model.safetensors in {}", path.display());
        let cfg = path.join("config.json");
        Ok((file, cfg.is_file().then_some(cfg)))
    } else {
        ensure!(path.is_file(), "{} does not exist", path.display());
        let cfg = path.with_file_name("config.json");
        Ok((path.to_path_buf(), cfg.is_file().then_some(cfg)))
    }
}

/// Pose-encoding width, re-exported for callers sizing buffers.
pub const POSE_WIDTH: usize = POSE_DIM;
