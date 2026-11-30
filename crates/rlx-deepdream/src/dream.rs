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

//! The DeepDream loop: normalized gradient ascent on the image, over an
//! octave pyramid, with random jitter, in fixed-size tiles.
//!
//! This is Mordvintsev et al.'s original recipe (the 2015 Caffe notebook):
//!
//! ```text
//! for each octave, smallest first:
//!     img = resize(original, octave) + resize(detail, octave)
//!     repeat steps:
//!         roll img by a random (dy, dx) ∈ [−jitter, jitter]²
//!         g   = ∂ objective / ∂ img
//!         img = clip(img + step · g / mean|g|, 0, 1)
//!         roll back
//!     detail = img − resize(original, octave)
//! ```
//!
//! The gradient comes from [`rlx_autodiff::grad_with_loss_wrt`] on the
//! [`Backbone`]'s graph with respect to its `image` input, compiled once per
//! tile shape. Large octaves are cut into tiles of at most `tile × tile` — the
//! last tile in each row/column is shifted back to end on the border, so every
//! tile of an octave has the same shape and shares one compiled graph. The
//! jitter moves the tile seams every step, which is what hides them.

use crate::backbone::{Backbone, INPUT, Objective};
use crate::image::Planar;
use anyhow::{Context, Result, ensure};
use rlx_autodiff::{GradWithLossOptions, Wrt, grad_with_loss_wrt};
use rlx_runtime::{CompiledGraph, Device, Session, is_available};
use std::collections::HashMap;
use std::rc::Rc;

/// Settings of one dream.
#[derive(Clone, Debug)]
pub struct DreamConfig {
    /// Number of pyramid levels (1 = no pyramid).
    pub octaves: usize,
    /// Size ratio between consecutive octaves.
    pub octave_scale: f32,
    /// Gradient steps per octave.
    pub steps: usize,
    /// Step length in `[0, 1]` pixel units, after normalizing by `mean|g|`.
    pub step_size: f32,
    /// Maximum random roll, in pixels, before each step.
    pub jitter: usize,
    /// Tile side for the gradient; `0` = whole image at once.
    pub tile: usize,
    /// Seed of the jitter.
    pub seed: u64,
}

impl Default for DreamConfig {
    fn default() -> Self {
        // The 2015 notebook: 4 octaves × 10 steps at 1.4, step 1.5 on a
        // 0-255 image, jitter 32.
        Self {
            octaves: 4,
            octave_scale: 1.4,
            steps: 10,
            step_size: 1.5 / 255.0,
            jitter: 32,
            // Measured on 640×427: 384 costs the same CPU time as 512 and
            // less peak memory (CPU 228 → 164 MB RSS, MLX 1.0 → 0.66 GB);
            // 256 starts to cost time.
            tile: 384,
            seed: 0xd1ea,
        }
    }
}

/// Progress of one step, for logging.
#[derive(Clone, Copy, Debug)]
pub struct StepInfo {
    pub octave: usize,
    pub octaves: usize,
    pub step: usize,
    pub height: usize,
    pub width: usize,
    /// Objective before the step (summed over tiles).
    pub objective: f32,
}

/// Where a [`Dreamer`]'s time went (native only: `std::time` has no clock on
/// wasm32, so it stays zero there).
#[derive(Clone, Copy, Debug, Default)]
pub struct Timings {
    /// Graphs built + differentiated + compiled, and the seconds that took.
    pub graphs: usize,
    pub compile_s: f64,
    /// Gradient evaluations (one per tile per step), and their seconds.
    pub runs: usize,
    pub run_s: f64,
    /// Seconds of each graph's first run, included in `run_s`: backends
    /// finish compiling and allocate the arena lazily, so this is the real
    /// cost of a new shape on top of `compile_s`.
    pub first_run_s: f64,
}

#[cfg(not(target_family = "wasm"))]
fn clock() -> Option<std::time::Instant> {
    Some(std::time::Instant::now())
}
#[cfg(target_family = "wasm")]
fn clock() -> Option<()> {
    None
}
#[cfg(not(target_family = "wasm"))]
fn since(t: Option<std::time::Instant>) -> f64 {
    t.map_or(0.0, |t| t.elapsed().as_secs_f64())
}
#[cfg(target_family = "wasm")]
fn since(_: Option<()>) -> f64 {
    0.0
}

/// A backbone and a set of objectives, compiled lazily per tile shape.
pub struct Dreamer {
    net: Rc<dyn Backbone>,
    objectives: Vec<Objective>,
    device: Device,
    cache: HashMap<(usize, usize), CompiledGraph>,
    /// Shapes in `cache`, least recently used first.
    lru: Vec<(usize, usize)>,
    /// At most this many compiled graphs are kept (each holds its own arena
    /// and weights). Every octave is a new shape and an octave is never
    /// revisited within a dream, so the default keeps one.
    cache_limit: usize,
    /// Shapes whose first run has not happened yet.
    fresh: std::collections::HashSet<(usize, usize)>,
    timings: Timings,
}

impl Dreamer {
    pub fn new(
        net: impl Backbone + 'static,
        objectives: Vec<Objective>,
        device: Device,
    ) -> Result<Self> {
        Self::shared(Rc::new(net), objectives, device)
    }

    /// [`Self::new`] on a backbone shared with other dreamers (e.g. from
    /// [`crate::load`]): the weights are not copied.
    pub fn shared(
        net: Rc<dyn Backbone>,
        objectives: Vec<Objective>,
        device: Device,
    ) -> Result<Self> {
        ensure!(!objectives.is_empty(), "no objectives");
        if device != Device::Cpu {
            ensure!(
                is_available(device),
                "RLX backend {device:?} is not available in this build"
            );
        }
        Ok(Self {
            net,
            objectives,
            device,
            cache: HashMap::new(),
            lru: Vec::new(),
            cache_limit: 1,
            fresh: Default::default(),
            timings: Timings::default(),
        })
    }

    pub fn device(&self) -> Device {
        self.device
    }

    pub fn objectives(&self) -> &[Objective] {
        &self.objectives
    }

    /// Keep up to `n` compiled graphs (default 1). More only pays off when the
    /// same shapes come back, e.g. dreaming several images of one size in a
    /// row; each graph costs its arena plus a copy of the weights.
    pub fn with_cache_limit(mut self, n: usize) -> Self {
        self.cache_limit = n.max(1);
        self
    }

    /// Time spent so far (see [`Timings`]).
    pub fn timings(&self) -> Timings {
        self.timings
    }

    fn compiled(&mut self, h: usize, w: usize) -> Result<&mut CompiledGraph> {
        self.lru.retain(|&k| k != (h, w));
        self.lru.push((h, w));
        if !self.cache.contains_key(&(h, w)) {
            // Free the least recently used graphs before building the next.
            while self.cache.len() >= self.cache_limit && self.lru.len() > 1 {
                let old = self.lru.remove(0);
                self.cache.remove(&old);
                self.fresh.remove(&old);
            }
            let t0 = clock();
            let built = self.net.build(h, w, &self.objectives)?;
            let backward = grad_with_loss_wrt(
                &built.graph,
                &[Wrt::Leaf(INPUT.to_string())],
                GradWithLossOptions::STRICT,
            );
            let mut compiled = Session::new(self.device).compile(backward);
            for (name, values) in &built.params {
                compiled.set_param(name, values);
            }
            compiled.finalize_params();
            self.cache.insert((h, w), compiled);
            self.fresh.insert((h, w));
            self.timings.graphs += 1;
            self.timings.compile_s += since(t0);
        }
        Ok(self.cache.get_mut(&(h, w)).expect("inserted above"))
    }

    /// Objective and `∂ objective / ∂ image` for one CHW image in `[0, 1]`,
    /// evaluated whole (no tiling). Sides that are not a multiple of the
    /// backbone's patch are edge-padded up to one; the padding's gradient is
    /// dropped.
    pub fn gradient(&mut self, img: &Planar) -> Result<(f32, Vec<f32>)> {
        check_rgb(img)?;
        let padded = self.pad(img);
        let x = padded.as_ref().unwrap_or(img);
        let compiled = self.compiled(x.height, x.width)?;
        // The chain rule's seed, ∂loss/∂loss; unbound it would be zero.
        let seed = [1.0f32];
        let t0 = clock();
        let out = compiled.run(&[(INPUT, x.data.as_slice()), ("d_output", &seed)]);
        let dt = since(t0);
        self.timings.runs += 1;
        self.timings.run_s += dt;
        if self.fresh.remove(&(x.height, x.width)) {
            self.timings.first_run_s += dt;
        }
        let (loss, g) = split_outputs(out, x)?;
        Ok((loss, unpad(g, x, img)))
    }

    /// `img` edge-padded up to the backbone's multiple, if it is not one.
    fn pad(&self, img: &Planar) -> Option<Planar> {
        let m = self.net.multiple().max(1);
        let (h, w) = (img.height.div_ceil(m) * m, img.width.div_ceil(m) * m);
        ((h, w) != (img.height, img.width)).then(|| img.pad_edge(h, w))
    }

    /// The backbone this dreamer ascends through.
    pub fn backbone(&self) -> &Rc<dyn Backbone> {
        &self.net
    }

    /// [`Self::gradient`] as a future: required on WebGPU in a browser, where
    /// reading results back cannot block. Every other backend runs
    /// synchronously inside it.
    #[cfg(target_family = "wasm")]
    pub async fn gradient_async(&mut self, img: &Planar) -> Result<(f32, Vec<f32>)> {
        check_rgb(img)?;
        let padded = self.pad(img);
        let x = padded.as_ref().unwrap_or(img);
        let compiled = self.compiled(x.height, x.width)?;
        let seed = [1.0f32];
        let out = compiled
            .run_async(&[(INPUT, x.data.as_slice()), ("d_output", &seed)])
            .await
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let (loss, g) = split_outputs(out, x)?;
        Ok((loss, unpad(g, x, img)))
    }

    /// [`Self::gradient`] over tiles of at most `tile × tile` (`0` = whole).
    /// Returns the summed objective and the stitched gradient.
    pub fn tiled_gradient(&mut self, img: &Planar, tile: usize) -> Result<(f32, Vec<f32>)> {
        let mut stitch = Stitch::new(img, tile);
        if stitch.tiles.len() == 1 {
            return self.gradient(img);
        }
        for &(y0, x0) in &stitch.tiles.clone() {
            let (loss, g) = self.gradient(&stitch.crop(img, y0, x0))?;
            stitch.add(y0, x0, loss, &g);
        }
        Ok(stitch.finish())
    }

    /// [`Self::tiled_gradient`] as a future (see [`Self::gradient_async`]).
    #[cfg(target_family = "wasm")]
    pub async fn tiled_gradient_async(
        &mut self,
        img: &Planar,
        tile: usize,
    ) -> Result<(f32, Vec<f32>)> {
        let mut stitch = Stitch::new(img, tile);
        if stitch.tiles.len() == 1 {
            return self.gradient_async(img).await;
        }
        for &(y0, x0) in &stitch.tiles.clone() {
            let (loss, g) = self.gradient_async(&stitch.crop(img, y0, x0)).await?;
            stitch.add(y0, x0, loss, &g);
        }
        Ok(stitch.finish())
    }

    /// Dream on `img` (CHW, `[0, 1]`). `on_step` sees every step's progress.
    pub fn dream(
        &mut self,
        img: &Planar,
        cfg: &DreamConfig,
        mut on_step: impl FnMut(StepInfo),
    ) -> Result<Planar> {
        let mut run = DreamRun::new(img, cfg)?;
        while let Some(x) = run.input() {
            let (objective, g) = self.tiled_gradient(x, cfg.tile)?;
            on_step(run.apply(objective, &g)?);
        }
        Ok(run.finish())
    }
}

fn check_rgb(img: &Planar) -> Result<()> {
    ensure!(
        img.channels == 3,
        "expected an RGB image, got {} channels",
        img.channels
    );
    Ok(())
}

/// `[objective, ∂/∂image]` from the backward graph's outputs.
fn split_outputs(out: Vec<Vec<f32>>, img: &Planar) -> Result<(f32, Vec<f32>)> {
    ensure!(
        out.len() == 2,
        "backward graph returned {} outputs, expected 2",
        out.len()
    );
    let loss = *out[0].first().context("empty objective")?;
    let grad = out.into_iter().nth(1).expect("checked length");
    ensure!(
        grad.len() == img.data.len(),
        "gradient has {} values for a {}-value image",
        grad.len(),
        img.data.len()
    );
    Ok((loss, grad))
}

/// The top-left `img`-sized corner of a gradient over `padded` (CHW).
fn unpad(g: Vec<f32>, padded: &Planar, img: &Planar) -> Vec<f32> {
    if (padded.height, padded.width) == (img.height, img.width) {
        return g;
    }
    let mut out = Vec::with_capacity(img.data.len());
    for c in 0..img.channels {
        for y in 0..img.height {
            out.extend_from_slice(&g[(c * padded.height + y) * padded.width..][..img.width]);
        }
    }
    out
}

/// Tiles of one image, and the gradient they are stitched into.
struct Stitch {
    h: usize,
    w: usize,
    th: usize,
    tw: usize,
    tiles: Vec<(usize, usize)>,
    grad: Vec<f32>,
    total: f32,
}

impl Stitch {
    fn new(img: &Planar, tile: usize) -> Self {
        let (h, w) = (img.height, img.width);
        let (th, tw) = if tile == 0 {
            (h, w)
        } else {
            (tile_len(h, tile), tile_len(w, tile))
        };
        let tiles = tile_starts(h, th)
            .into_iter()
            .flat_map(|y| tile_starts(w, tw).into_iter().map(move |x| (y, x)))
            .collect();
        Self {
            h,
            w,
            th,
            tw,
            tiles,
            grad: vec![0.0; img.data.len()],
            total: 0.0,
        }
    }

    fn crop(&self, img: &Planar, y0: usize, x0: usize) -> Planar {
        img.crop(y0, x0, self.th, self.tw)
    }

    fn add(&mut self, y0: usize, x0: usize, loss: f32, g: &[f32]) {
        let (h, w, th, tw) = (self.h, self.w, self.th, self.tw);
        self.total += loss;
        for c in 0..3 {
            for y in 0..th {
                let src = &g[(c * th + y) * tw..][..tw];
                let dst = (c * h + y0 + y) * w + x0;
                self.grad[dst..dst + tw].copy_from_slice(src);
            }
        }
    }

    fn finish(self) -> (f32, Vec<f32>) {
        (self.total, self.grad)
    }
}

/// One dream, a step at a time: [`Self::input`] is the (jittered) image to
/// differentiate, [`Self::apply`] takes its gradient. [`Dreamer::dream`] is
/// this loop with a synchronous gradient; a browser drives it with
/// `Dreamer::tiled_gradient_async` (wasm only) and draws [`Self::current`] between
/// steps.
pub struct DreamRun {
    cfg: DreamConfig,
    original: Planar,
    sizes: Vec<(usize, usize)>,
    octave: usize,
    step: usize,
    rng: u64,
    base: Planar,
    /// The working image, rolled by `roll` while a step is in flight.
    x: Planar,
    roll: (i64, i64),
}

impl DreamRun {
    pub fn new(img: &Planar, cfg: &DreamConfig) -> Result<Self> {
        check_rgb(img)?;
        ensure!(cfg.octaves >= 1, "need at least one octave");
        ensure!(cfg.octave_scale >= 1.0, "octave scale must be ≥ 1");
        ensure!(cfg.steps >= 1, "need at least one step per octave");
        let sizes: Vec<(usize, usize)> = (0..cfg.octaves)
            .rev()
            .map(|i| {
                let f = cfg.octave_scale.powi(i as i32);
                (
                    ((img.height as f32 / f).round() as usize).max(16),
                    ((img.width as f32 / f).round() as usize).max(16),
                )
            })
            .collect();
        let (h, w) = sizes[0];
        let base = img.resize(h, w);
        let mut run = Self {
            cfg: cfg.clone(),
            original: img.clone(),
            sizes,
            octave: 0,
            step: 0,
            rng: cfg.seed.max(1),
            x: base.clone(),
            base,
            roll: (0, 0),
        };
        run.jitter();
        Ok(run)
    }

    /// Roll the working image for the next step.
    fn jitter(&mut self) {
        if self.is_done() || self.cfg.jitter == 0 {
            self.roll = (0, 0);
            return;
        }
        let j = self.cfg.jitter as i64;
        let span = 2 * j as u64 + 1;
        self.roll = (
            (next_u64(&mut self.rng) % span) as i64 - j,
            (next_u64(&mut self.rng) % span) as i64 - j,
        );
        self.x.roll(self.roll.0, self.roll.1);
    }

    pub fn is_done(&self) -> bool {
        self.octave >= self.sizes.len()
    }

    /// The image whose gradient the next step needs; `None` once done.
    pub fn input(&self) -> Option<&Planar> {
        (!self.is_done()).then_some(&self.x)
    }

    /// Take one step with `grad` (∂objective/∂[`Self::input`]).
    pub fn apply(&mut self, objective: f32, grad: &[f32]) -> Result<StepInfo> {
        ensure!(!self.is_done(), "the dream is finished");
        ensure!(
            grad.len() == self.x.data.len(),
            "gradient has {} values for a {}-value image",
            grad.len(),
            self.x.data.len()
        );
        let mean_abs = grad.iter().map(|v| v.abs()).sum::<f32>() / grad.len() as f32;
        let scale = self.cfg.step_size / (mean_abs + 1e-8);
        for (p, gv) in self.x.data.iter_mut().zip(grad) {
            *p = (*p + scale * gv).clamp(0.0, 1.0);
        }
        self.x.roll(-self.roll.0, -self.roll.1);
        let (h, w) = self.sizes[self.octave];
        let info = StepInfo {
            octave: self.octave,
            octaves: self.sizes.len(),
            step: self.step,
            height: h,
            width: w,
            objective,
        };
        self.step += 1;
        if self.step == self.cfg.steps {
            self.step = 0;
            self.octave += 1;
            if let Some(&(h, w)) = self.sizes.get(self.octave) {
                // Carry what the dream added up to the next, larger octave.
                let detail = self.x.sub(&self.base).resize(h, w);
                self.base = self.original.resize(h, w);
                self.x = self.base.add(&detail);
            }
        }
        self.jitter();
        Ok(info)
    }

    /// The image so far, unjittered, at the current octave's size.
    pub fn current(&self) -> Planar {
        let mut x = self.x.clone();
        x.roll(-self.roll.0, -self.roll.1);
        x
    }

    /// Total steps over all octaves, and how many are done.
    pub fn progress(&self) -> (usize, usize) {
        let total = self.sizes.len() * self.cfg.steps;
        (self.octave * self.cfg.steps + self.step, total)
    }

    pub fn finish(self) -> Planar {
        self.current()
    }
}

/// Tile length along an axis of `n` for tiles of at most `max`: the axis is
/// split into equal parts (640 at 512 → 2 × 320), not into `max`-long tiles
/// with the last one pushed back over its neighbour (512 + 512 overlapping by
/// 384 — 60% more pixels to differentiate than the image has).
fn tile_len(n: usize, max: usize) -> usize {
    if n <= max {
        return n;
    }
    n.div_ceil(n.div_ceil(max))
}

/// Tile origins covering `0..n` with tiles of `t`, the last one flush with the
/// end so every tile has the same size.
fn tile_starts(n: usize, t: usize) -> Vec<usize> {
    if n <= t {
        return vec![0];
    }
    let mut out: Vec<usize> = (0..n - t).step_by(t).collect();
    out.push(n - t);
    out
}

fn next_u64(s: &mut u64) -> u64 {
    // xorshift64*
    *s ^= *s >> 12;
    *s ^= *s << 25;
    *s ^= *s >> 27;
    s.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_split_evenly() {
        assert_eq!(tile_len(640, 512), 320);
        assert_eq!(tile_len(512, 512), 512);
        assert_eq!(tile_len(1100, 512), 367);
        assert_eq!(tile_starts(1100, tile_len(1100, 512)), vec![0, 367, 733]);
        assert_eq!(tile_starts(640, 320), vec![0, 320]);
    }

    #[test]
    fn tiles_cover_and_share_one_shape() {
        assert_eq!(tile_starts(100, 512), vec![0]);
        assert_eq!(tile_starts(512, 512), vec![0]);
        assert_eq!(tile_starts(1000, 512), vec![0, 488]);
        assert_eq!(tile_starts(1100, 512), vec![0, 512, 588]);
    }
}
