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

//! LoopMap's recipe on a small, generic set transformer: any task whose
//! input is a set of *views*, each a group of tokens, and whose output is a
//! class per view.
//!
//! The network embeds token features linearly, then alternates attention
//! within each view (*frame*) and across every token of every view
//! (*global*, with a key mask for padded views), VGGT-style. A linear head on
//! each view's first token classifies it. [`LoopedSet::loop_passes`](crate::looped::LoopedSet::loop_passes) adds the
//! recipe: `A = x₀ + g·(W [x₀ ‖ z] + b − x₀)` with `W = [I | 0]`, `b = 0` (so a
//! looped model starts as the single-pass one), then trains either fully
//! unrolled through `k` passes or random-depth detached (`k − 1` passes
//! forward, gradient through the last).
//!
//! The data side is a closure returning [`Batch`](crate::looped::Batch)es, so one trainer serves
//! the ring study ([`crate::study`]) and other tasks (EEG state tracking in
//! `eeg-loopmap`). Per-pass evaluation reports accuracy per *bucket* — any
//! integer a task attaches to a view (hop distance, sequence position).

use anyhow::{Result, ensure};
use rlx_depth_pro2::Weights;
use rlx_ir::HirGraphExt;
use rlx_ir::hir::HirNodeId;
use rlx_runtime::{CompiledGraph, Device};
use rlx_tune::{Checkpoint, DpConfig, ParamSlot, Trainer};
use std::collections::{BTreeMap, HashMap};

use crate::nn::{BlockSpec, Built, Net};
use crate::synthetic::Rng;
use crate::train::{compile_forward, is_trainable, param_nodes};

/// Model sizes and task shape.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SetConfig {
    /// Token width.
    pub width: usize,
    /// Attention heads.
    pub heads: usize,
    /// Frame + global layer pairs `L`.
    pub layers: usize,
    /// Tokens per view (the first is the one classified).
    pub tokens: usize,
    /// Input feature width per token.
    pub input: usize,
    /// Classes per view.
    pub classes: usize,
    /// Parameter-name prefix (`study`, `eeg`, …).
    pub prefix: String,
    /// Global attention window: `Some(w)` lets view `i` attend only to
    /// views `i − w ..= i` (in view order), so each global layer moves
    /// information at most `w` views forward; `None` attends to every view.
    pub window: Option<usize>,
    /// Looped models: feed each pass's class probabilities (broadcast to
    /// every token of the view) into the next pass's fusion, next to `x₀`
    /// and `z` — AlphaFold-style recycling of the prediction itself.
    pub recycle: bool,
    /// A learnable filter-bank front-end over each token's raw samples.
    pub frontend: Option<FrontEnd>,
    /// Residual dropout while training: each frame and global block's
    /// update `block(x) − x` is zeroed per token and channel with this
    /// probability (and the rest scaled by `1 / (1 − p)`). One mask per block
    /// per step, shared by every pass of a looped model (recurrent-style).
    pub dropout: f32,
}

/// Learned band power: each token's first `samples` features are cut into
/// windows of `window` samples every `stride`; `filters` learned FIR filters
/// are applied to every window, squared, averaged over the windows and
/// logged, and the `filters` values are appended to the token's features
/// before the embedding (ShallowConvNet's filter → square → pool → log).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrontEnd {
    /// Leading features of a token that are raw samples.
    pub samples: usize,
    /// Filter length (samples).
    pub window: usize,
    /// Step between windows (samples).
    pub stride: usize,
    /// Number of filters.
    pub filters: usize,
}

impl FrontEnd {
    /// Windows per token.
    pub fn count(&self) -> usize {
        (self.samples - self.window) / self.stride + 1
    }
}

impl SetConfig {
    /// Embedding input width: the token features plus any front-end
    /// filters.
    pub fn embed_input(&self) -> usize {
        self.input + self.frontend.map_or(0, |f| f.filters)
    }
}

/// One batch: `batch` sets of `views` views (padded), labels per view.
#[derive(Debug, Clone)]
pub struct Batch {
    /// Sets.
    pub batch: usize,
    /// Views per set (padded).
    pub views: usize,
    /// Token features `[B·V, T, input]`.
    pub tokens: Vec<f32>,
    /// Key mask `[B, V·T]` (padding 0).
    pub mask: Vec<f32>,
    /// One-hot targets `[B·V, classes]`.
    pub labels: Vec<f32>,
    /// Views that count in the loss `[B·V]`.
    pub supervised: Vec<f32>,
    /// Target class per view `[B·V]`.
    pub target: Vec<usize>,
    /// Evaluation bucket per view (`None` = not scored).
    pub bucket: Vec<Option<usize>>,
}

impl Batch {
    /// An empty batch of `batch × views` views (fill per view).
    pub fn zeros(cfg: &SetConfig, batch: usize, views: usize) -> Self {
        let bv = batch * views;
        Self {
            batch,
            views,
            tokens: vec![0.0; bv * cfg.tokens * cfg.input],
            mask: vec![0.0; bv * cfg.tokens],
            labels: vec![0.0; bv * cfg.classes],
            supervised: vec![0.0; bv],
            target: vec![0; bv],
            bucket: vec![None; bv],
        }
    }

    /// Mark view `slot` real with class `class` (supervised when `supervise`),
    /// scored in `bucket`.
    pub fn label(
        &mut self,
        cfg: &SetConfig,
        slot: usize,
        class: usize,
        supervise: bool,
        bucket: Option<usize>,
    ) {
        for k in 0..cfg.tokens {
            self.mask[slot * cfg.tokens + k] = 1.0;
        }
        self.labels[slot * cfg.classes + class] = 1.0;
        self.target[slot] = class;
        self.supervised[slot] = if supervise { 1.0 } else { 0.0 };
        self.bucket[slot] = bucket;
    }

    /// The global attention mask fed as graph input `mask`: the key mask
    /// `[B, V·T]`, or with [`SetConfig::window`] an additive bias
    /// `[B, 1, V·T, V·T]` that also blocks views outside the window.
    pub fn attention_mask(&self, cfg: &SetConfig) -> Vec<f32> {
        let Some(w) = cfg.window else {
            return self.mask.clone();
        };
        let (v, t) = (self.views, cfg.tokens);
        let l = v * t;
        let mut bias = vec![BLOCKED; self.batch * l * l];
        for b in 0..self.batch {
            let keys = &self.mask[b * l..(b + 1) * l];
            let rows = &mut bias[b * l * l..(b + 1) * l * l];
            for qi in 0..l {
                let i = qi / t;
                for kj in i.saturating_sub(w) * t..(i + 1) * t {
                    if keys[kj] >= 0.5 {
                        rows[qi * l + kj] = 0.0;
                    }
                }
            }
        }
        bias
    }

    /// The front-end's input `[B·V·T, windows, window]`: every token's
    /// leading samples cut into windows (empty without a front-end).
    pub fn frontend_windows(&self, cfg: &SetConfig) -> Vec<f32> {
        let Some(f) = cfg.frontend else {
            return Vec::new();
        };
        let n = self.tokens.len() / cfg.input;
        let mut out = Vec::with_capacity(n * f.count() * f.window);
        for tok in self.tokens.chunks_exact(cfg.input) {
            for j in 0..f.count() {
                let o = j * f.stride;
                out.extend_from_slice(&tok[o..o + f.window]);
            }
        }
        out
    }

    /// The feature row of token `k` of view `slot`.
    pub fn token_mut<'a>(&'a mut self, cfg: &SetConfig, slot: usize, k: usize) -> &'a mut [f32] {
        let o = (slot * cfg.tokens + k) * cfg.input;
        &mut self.tokens[o..o + cfg.input]
    }
}

/// Attention bias of a blocked query–key pair.
const BLOCKED: f32 = -1e4;

/// Random initial weights under `cfg.prefix`; with `looped`, the fusion too.
pub fn init_weights(cfg: &SetConfig, seed: u64, looped: bool) -> Weights {
    let mut rng = Rng::new(seed);
    let mut t: HashMap<String, (Vec<f32>, Vec<usize>)> = HashMap::new();
    let (w, p) = (cfg.width, &cfg.prefix);
    let mut linear =
        |t: &mut HashMap<String, (Vec<f32>, Vec<usize>)>, name: &str, out: usize, inp: usize| {
            let data = (0..out * inp).map(|_| 0.02 * rng.normal()).collect();
            t.insert(format!("{name}.weight"), (data, vec![out, inp]));
            t.insert(format!("{name}.bias"), (vec![0.0; out], vec![out]));
        };
    let norm = |t: &mut HashMap<String, (Vec<f32>, Vec<usize>)>, name: &str| {
        t.insert(format!("{name}.weight"), (vec![1.0; w], vec![w]));
        t.insert(format!("{name}.bias"), (vec![0.0; w], vec![w]));
    };
    linear(&mut t, &format!("{p}.embed"), w, cfg.embed_input());
    for l in 0..cfg.layers {
        for kind in ["frame", "global"] {
            let key = format!("{p}.{kind}.{l}");
            norm(&mut t, &format!("{key}.norm1"));
            linear(&mut t, &format!("{key}.attn.qkv"), 3 * w, w);
            linear(&mut t, &format!("{key}.attn.proj"), w, w);
            norm(&mut t, &format!("{key}.norm2"));
            linear(&mut t, &format!("{key}.mlp.fc1"), 4 * w, w);
            linear(&mut t, &format!("{key}.mlp.fc2"), w, 4 * w);
        }
    }
    norm(&mut t, &format!("{p}.norm"));
    linear(&mut t, &format!("{p}.head"), cfg.classes, w);
    if let Some(f) = cfg.frontend {
        let scale = 1.0 / (f.window as f32).sqrt();
        let data = (0..f.filters * f.window)
            .map(|_| scale * rng.normal())
            .collect();
        t.insert(
            format!("{p}.frontend.weight"),
            (data, vec![f.filters, f.window]),
        );
    }
    if looped {
        // A = W_X·X + W_Z·Z (+ W_P·P) + b with W_X = I, the rest 0.
        let inp = 2 * w + if cfg.recycle { cfg.classes } else { 0 };
        let data = (0..w * inp)
            .map(|i| if i % inp == i / inp { 1.0 } else { 0.0 })
            .collect();
        t.insert(format!("{p}.fusion.weight"), (data, vec![w, inp]));
        t.insert(format!("{p}.fusion.bias"), (vec![0.0; w], vec![w]));
    }
    Weights::from_tensors(t)
}

/// Graph pieces.
struct SetNet<'a> {
    cfg: &'a SetConfig,
    batch: usize,
    views: usize,
}

impl SetNet<'_> {
    fn name(&self, s: &str) -> String {
        format!("{}.{s}", self.cfg.prefix)
    }

    /// The trunk over `x` `[B·V, T, W]`.
    fn trunk(
        &self,
        n: &mut Net<'_>,
        mut x: HirNodeId,
        mask: HirNodeId,
        drop: Option<HirNodeId>,
    ) -> Result<HirNodeId> {
        let (b, v, t, w) = (self.batch, self.views, self.cfg.tokens, self.cfg.width);
        let spec = BlockSpec {
            heads: self.cfg.heads,
            qk_norm: false,
        };
        // `x + m ⊙ (y − x)` with site `i`'s mask `[B·V, T, W]`.
        let dropped = |n: &mut Net<'_>, x: HirNodeId, y: HirNodeId, i: usize| match drop {
            Some(d) => {
                let mut g = n.b.g();
                let m = g.narrow_(d, 0, i, 1);
                let m = g.reshape_(m, vec![(b * v) as i64, t as i64, w as i64]);
                let delta = g.sub(y, x);
                let delta = g.mul(delta, m);
                g.add(x, delta)
            }
            None => y,
        };
        for l in 0..self.cfg.layers {
            let y = n.block(x, &self.name(&format!("frame.{l}")), spec, None)?;
            x = dropped(n, x, y, 2 * l);
            let joined =
                n.b.g()
                    .reshape_(x, vec![b as i64, (v * t) as i64, w as i64]);
            let key = self.name(&format!("global.{l}"));
            let y = if self.cfg.window.is_some() {
                n.block_biased(joined, &key, spec, mask)?
            } else {
                n.block_masked(joined, &key, spec, None, Some(mask))?
            };
            let y =
                n.b.g()
                    .reshape_(y, vec![(b * v) as i64, t as i64, w as i64]);
            x = dropped(n, x, y, 2 * l + 1);
        }
        Ok(x)
    }

    /// Logits `[B·V, classes]` from each view's first token.
    fn head(&self, n: &mut Net<'_>, x: HirNodeId) -> Result<HirNodeId> {
        let (bv, w) = (self.batch * self.views, self.cfg.width);
        let first = n.b.g().narrow_(x, 1, 0, 1);
        let first = n.b.g().reshape_(first, vec![bv as i64, w as i64]);
        let first = n.ln(first, &self.name("norm"))?;
        n.b.linear(first, &self.name("head"), true)
    }

    /// `x₀ + g·(fusion([x₀ ‖ z]) − x₀)` with a scalar gate.
    fn fuse(
        &self,
        n: &mut Net<'_>,
        x0: HirNodeId,
        z: HirNodeId,
        gate: HirNodeId,
    ) -> Result<HirNodeId> {
        let d = n.b.dims(x0);
        let mut parts = vec![x0, z];
        if self.cfg.recycle {
            // The previous pass's class probabilities, on every token.
            let logits = self.head(n, z)?;
            let (bv, t, c) = (self.batch * self.views, self.cfg.tokens, self.cfg.classes);
            let mut g = n.b.g();
            let p = g.sm(logits, 1);
            let p = g.reshape_(p, vec![bv as i64, 1, c as i64]);
            parts.push(g.expand_(p, vec![bv as i64, t as i64, c as i64]));
        }
        let cat = n.b.g().concat_(parts, 2);
        let f = n.b.linear(cat, &self.name("fusion"), true)?;
        let mut g = n.b.g();
        let delta = g.sub(f, x0);
        let gate = g.reshape_(gate, vec![1, 1, 1]);
        let gate = g.expand_(gate, d.iter().map(|&v| v as i64).collect());
        let delta = g.mul(delta, gate);
        Ok(g.add(x0, delta))
    }

    /// Masked mean cross-entropy `[1]`.
    fn loss(&self, n: &mut Net<'_>, logits: HirNodeId) -> HirNodeId {
        let (bv, c) = (self.batch * self.views, self.cfg.classes);
        let labels = n.b.input("labels", &[bv, c]);
        let sup = n.b.input("supervised", &[bv]);
        let inv = n.b.input("supervised_inv", &[1]);
        let eps = n.constant(&self.name("eps"), vec![1e-12], &[1]);
        let mut g = n.b.g();
        let p = g.sm(logits, 1);
        let eps = g.reshape_(eps, vec![1, 1]);
        let eps = g.expand_(eps, vec![bv as i64, c as i64]);
        let p = g.add(p, eps);
        let s = g.shape(p).clone();
        let lp = g.activation(rlx_ir::op::Activation::Log, p, s);
        let picked = g.mul(lp, labels);
        let ce = g.sum(picked, vec![1], false);
        let ce = g.neg(ce);
        let ce = g.mul(ce, sup);
        let tot = g.sum(ce, vec![0], true);
        let tot = g.reshape_(tot, vec![1]);
        g.mul(tot, inv)
    }
}

/// One-hot rows of width `classes` smoothed by `eps`; rows that are all
/// zero (padding) stay zero.
fn smooth(labels: &[f32], classes: usize, eps: f32) -> Vec<f32> {
    if eps == 0.0 {
        return labels.to_vec();
    }
    labels
        .chunks(classes)
        .flat_map(|row| {
            let on = row.iter().sum::<f32>();
            row.iter()
                .map(move |&v| on * eps / classes as f32 + (1.0 - eps) * v)
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Which graph to build.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SetGraph {
    /// One pass (no fusion), loss.
    Single,
    /// `k` passes unrolled (gradient through all), loss after the last.
    Unrolled(usize),
    /// One pass from a detached state (`z`, `gate`), loss.
    Detached,
    /// One pass from `(z, gate)`: new state and logits (evaluation).
    Step,
    /// One pass, no fusion: state and logits (evaluating a single-pass model).
    Logits,
}

/// Build `kind` for `batch` sets of `views` views over weights `w`.
pub fn build(
    cfg: &SetConfig,
    w: &Weights,
    kind: SetGraph,
    batch: usize,
    views: usize,
) -> Result<Built> {
    let s = SetNet { cfg, batch, views };
    let (t, width) = (cfg.tokens, cfg.width);
    let bv = batch * views;
    let mut n = Net::new(&cfg.prefix, w);
    let tokens = n.b.input("tokens", &[bv, t, cfg.input]);
    let mask = match cfg.window {
        Some(_) => n.b.input("mask", &[batch, 1, views * t, views * t]),
        None => n.b.input("mask", &[batch, views * t]),
    };
    let tokens = match cfg.frontend {
        Some(f) => {
            let (nw, k) = (f.count(), f.filters);
            let windows = n.b.input("windows", &[bv * t, nw, f.window]);
            let y = n.b.linear(windows, &s.name("frontend"), false)?;
            // log Σ (not mean): the 1/count is a constant shift the
            // embedding absorbs.
            let eps = n.constant(&s.name("frontend_eps"), vec![1e-6 * nw as f32], &[1]);
            let mut g = n.b.g();
            let y = g.mul(y, y);
            let y = g.sum(y, vec![1], false);
            let eps = g.reshape_(eps, vec![1, 1]);
            let eps = g.expand_(eps, vec![(bv * t) as i64, k as i64]);
            let y = g.add(y, eps);
            let sh = g.shape(y).clone();
            let y = g.activation(rlx_ir::op::Activation::Log, y, sh);
            let y = g.reshape_(y, vec![bv as i64, t as i64, k as i64]);
            g.concat_(vec![tokens, y], 2)
        }
        None => tokens,
    };
    let x0 = n.b.linear(tokens, &s.name("embed"), true)?;
    let training = !matches!(kind, SetGraph::Step | SetGraph::Logits);
    let drop = (training && cfg.dropout > 0.0)
        .then(|| n.b.input("dropout", &[2 * cfg.layers, bv, t, width]));
    let outputs = match kind {
        SetGraph::Single | SetGraph::Logits => {
            let x = s.trunk(&mut n, x0, mask, drop)?;
            let logits = s.head(&mut n, x)?;
            if kind == SetGraph::Logits {
                vec![x, logits]
            } else {
                vec![s.loss(&mut n, logits)]
            }
        }
        SetGraph::Unrolled(k) => {
            ensure!(k >= 1, "at least one pass");
            let mut z = s.trunk(&mut n, x0, mask, drop)?;
            let one = n.constant(&s.name("one"), vec![1.0], &[1]);
            for _ in 1..k {
                let a = s.fuse(&mut n, x0, z, one)?;
                z = s.trunk(&mut n, a, mask, drop)?;
            }
            let logits = s.head(&mut n, z)?;
            vec![s.loss(&mut n, logits)]
        }
        SetGraph::Detached | SetGraph::Step => {
            let z = n.b.input("z", &[bv, t, width]);
            let gate = n.b.input("gate", &[1]);
            let a = s.fuse(&mut n, x0, z, gate)?;
            let z = s.trunk(&mut n, a, mask, drop)?;
            let logits = s.head(&mut n, z)?;
            if kind == SetGraph::Step {
                vec![z, logits]
            } else {
                vec![s.loss(&mut n, logits)]
            }
        }
    };
    n.finish(outputs)
}

/// Training settings (AdamW + cosine; App. H uses 5e-4 single pass, 1e-3
/// looped).
#[derive(Debug, Clone, Copy)]
pub struct LoopTrainOptions {
    /// Steps.
    pub steps: usize,
    /// Peak learning rate.
    pub lr: f32,
    /// Warmup steps.
    pub warmup: usize,
    /// Sets per step.
    pub batch: usize,
    /// Views per set (padding size).
    pub views: usize,
    /// Passes drawn from `1..=k_max` per step (looped models only).
    pub k_max: usize,
    /// Random-depth detached steps instead of full unrolling.
    pub detached: bool,
    /// Gradient-norm clip (`None` = off). Unrolling through many passes
    /// without it can blow up.
    pub clip: Option<f32>,
    /// AdamW weight decay (0.01 before this was a setting).
    pub weight_decay: f32,
    /// Label smoothing `ε`: targets `(1 − ε)·onehot + ε / classes`.
    pub label_smoothing: f32,
    /// Seed.
    pub seed: u64,
    /// Backend.
    pub device: Device,
}

/// A looped set transformer being trained or evaluated.
pub struct LoopedSet {
    /// Sizes.
    pub cfg: SetConfig,
    /// Initial tensors (the graphs' parameter names come from these).
    pub init: Weights,
    /// Current trainable parameters by builder name.
    pub params: BTreeMap<String, Vec<f32>>,
    /// Whether the model has the looped fusion.
    pub looped: bool,
}

impl LoopedSet {
    /// A fresh single-pass model.
    pub fn new(cfg: SetConfig, seed: u64) -> Self {
        let init = init_weights(&cfg, seed, false);
        Self {
            cfg,
            init,
            params: BTreeMap::new(),
            looped: false,
        }
    }

    /// LoopMap's recipe on this model: add the zero-initialized fusion,
    /// keeping every trained weight.
    pub fn loop_passes(&self, seed: u64) -> Self {
        Self {
            cfg: self.cfg.clone(),
            init: init_weights(&self.cfg, seed, true),
            params: self.params.clone(),
            looped: true,
        }
    }

    /// Write the trained parameters (builder names) as safetensors.
    pub fn save(&self, path: &std::path::Path) -> Result<()> {
        use safetensors::tensor::{Dtype, TensorView};
        let bytes: Vec<(String, Vec<u8>)> = self
            .params
            .iter()
            .map(|(n, v)| (n.clone(), v.iter().flat_map(|x| x.to_le_bytes()).collect()))
            .collect();
        let views: Vec<(String, TensorView<'_>)> = bytes
            .iter()
            .map(|(n, b)| {
                Ok((
                    n.clone(),
                    TensorView::new(Dtype::F32, vec![b.len() / 4], b)?,
                ))
            })
            .collect::<Result<_>>()?;
        safetensors::serialize_to_file(views, None, path)?;
        Ok(())
    }

    /// Load parameters written by [`Self::save`](crate::looped::LoopedSet::save).
    pub fn load_params(&mut self, path: &std::path::Path) -> Result<()> {
        let w = Weights::open(path)?;
        for name in w.names() {
            self.params.insert(name.to_string(), w.get(name)?.0.clone());
        }
        Ok(())
    }

    fn compile(
        &self,
        kind: SetGraph,
        batch: usize,
        views: usize,
        device: Device,
    ) -> Result<CompiledGraph> {
        let built = build(&self.cfg, &self.init, kind, batch, views)?;
        let mut c = compile_forward(built, device);
        for (name, v) in &self.params {
            c.set_param(name, v);
        }
        Ok(c)
    }

    fn trainer(&self, kind: SetGraph, o: &LoopTrainOptions) -> Result<Trainer<'static>> {
        let built = build(&self.cfg, &self.init, kind, o.batch, o.views)?;
        let mut wrt: Vec<ParamSlot> = param_nodes(&built.graph)
            .into_iter()
            .filter(|(n, _)| is_trainable(n))
            .map(|(name, node)| ParamSlot { name, node })
            .collect();
        wrt.sort_by(|a, b| a.name.cmp(&b.name));
        let mut params = built.params;
        for (n, v) in &self.params {
            if let Some(p) = params.get_mut(n) {
                p.clone_from(v);
            }
        }
        let mut cfg = DpConfig::new(o.lr)
            .device(o.device)
            .weight_decay(o.weight_decay)
            .warmup(o.warmup)
            .cosine(0.0);
        if let Some(c) = o.clip {
            cfg = cfg.clip(c);
        }
        Trainer::new(built.graph, &wrt, &params, o.steps.max(1), None, &cfg)
    }

    /// Train for `o.steps` steps on batches from `sample` (`o.batch` sets of
    /// `o.views` views); `log` sees `(step, k, loss)`.
    pub fn train(
        &mut self,
        o: &LoopTrainOptions,
        mut sample: impl FnMut(&mut Rng) -> Batch,
        mut log: impl FnMut(usize, usize, f32),
    ) -> Result<()> {
        let mut rng = Rng::new(o.seed);
        let mut banks: HashMap<SetGraph, Trainer<'static>> = HashMap::new();
        let mut active: Option<SetGraph> = None;
        let mut history: Option<CompiledGraph> = None;
        for step in 0..o.steps {
            let b = sample(&mut rng);
            ensure!(
                b.batch == o.batch && b.views == o.views,
                "sampler gave {}×{} sets, the trainer expects {}×{}",
                b.batch,
                b.views,
                o.batch,
                o.views
            );
            let k = if self.looped { rng.int(1, o.k_max) } else { 1 };
            let kind = match (self.looped, o.detached) {
                (false, _) => SetGraph::Single,
                (true, false) => SetGraph::Unrolled(k),
                (true, true) => SetGraph::Detached,
            };
            if active != Some(kind) {
                let carried: Option<Checkpoint> =
                    active.and_then(|a| banks.get(&a)).map(|t| t.checkpoint());
                if let std::collections::hash_map::Entry::Vacant(e) = banks.entry(kind) {
                    e.insert(self.trainer(kind, o)?);
                }
                if let Some(ck) = carried {
                    banks.get_mut(&kind).expect("inserted").restore(&ck);
                }
                active = Some(kind);
            }
            let sup: f32 = b.supervised.iter().sum();
            let mask = b.attention_mask(&self.cfg);
            let windows = b.frontend_windows(&self.cfg);
            let mut inputs: Vec<(String, Vec<f32>)> = vec![
                ("tokens".into(), b.tokens.clone()),
                ("mask".into(), mask.clone()),
                (
                    "labels".into(),
                    smooth(&b.labels, self.cfg.classes, o.label_smoothing),
                ),
                ("supervised".into(), b.supervised.clone()),
                ("supervised_inv".into(), vec![1.0 / sup.max(1.0)]),
            ];
            if !windows.is_empty() {
                inputs.push(("windows".into(), windows.clone()));
            }
            if self.cfg.dropout > 0.0 {
                let p = self.cfg.dropout;
                let len =
                    2 * self.cfg.layers * o.batch * o.views * self.cfg.tokens * self.cfg.width;
                let keep = 1.0 / (1.0 - p);
                let m = (0..len)
                    .map(|_| if rng.uniform() < p { 0.0 } else { keep })
                    .collect();
                inputs.push(("dropout".into(), m));
            }
            if kind == SetGraph::Detached {
                // k − 1 forward passes with the current weights.
                if history.is_none() {
                    history = Some(self.compile(SetGraph::Step, o.batch, o.views, o.device)?);
                }
                let h = history.as_mut().expect("compiled");
                for (n, v) in &self.params {
                    h.set_param(n, v);
                }
                let len = o.batch * o.views * self.cfg.tokens * self.cfg.width;
                let mut z = vec![0.0f32; len];
                for pass in 0..k - 1 {
                    let gate = [if pass == 0 { 0.0 } else { 1.0 }];
                    let mut feeds: Vec<(&str, &[f32])> = vec![
                        ("tokens", &b.tokens),
                        ("mask", &mask),
                        ("z", &z),
                        ("gate", &gate),
                    ];
                    if !windows.is_empty() {
                        feeds.push(("windows", &windows));
                    }
                    let out = h.run(&feeds);
                    z = out.into_iter().next().expect("state");
                }
                inputs.push(("z".into(), z));
                inputs.push(("gate".into(), vec![if k == 1 { 0.0 } else { 1.0 }]));
            }
            let trainer = banks.get_mut(&kind).expect("active");
            let m = trainer.step(&mut |_, _| inputs.clone())?;
            ensure!(m.loss.is_finite(), "non-finite loss at step {step}");
            for (n, v) in trainer.params() {
                self.params.insert(n, v);
            }
            log(step, k, m.loss);
        }
        Ok(())
    }

    /// Accuracy per bucket after each of `passes` passes (one for a
    /// single-pass model) over `count` batches from `sample`:
    /// `acc[pass][bucket]`, buckets `0..buckets`.
    pub fn evaluate(
        &self,
        mut sample: impl FnMut(&mut Rng) -> Batch,
        count: usize,
        buckets: usize,
        passes: usize,
        seed: u64,
        device: Device,
    ) -> Result<Vec<Vec<f32>>> {
        let passes = if self.looped { passes } else { 1 };
        let mut rng = Rng::new(seed);
        let mut graph: Option<(usize, usize, CompiledGraph)> = None;
        let mut hits = vec![vec![0usize; buckets]; passes];
        let mut total = vec![0usize; buckets];
        let classes = self.cfg.classes;
        for _ in 0..count {
            let b = sample(&mut rng);
            if graph
                .as_ref()
                .is_none_or(|(bb, vv, _)| (*bb, *vv) != (b.batch, b.views))
            {
                let kind = if self.looped {
                    SetGraph::Step
                } else {
                    SetGraph::Logits
                };
                graph = Some((
                    b.batch,
                    b.views,
                    self.compile(kind, b.batch, b.views, device)?,
                ));
            }
            let g = &mut graph.as_mut().expect("compiled").2;
            for bucket in b.bucket.iter().flatten() {
                if *bucket < buckets {
                    total[*bucket] += 1;
                }
            }
            let mask = b.attention_mask(&self.cfg);
            let windows = b.frontend_windows(&self.cfg);
            let len = b.batch * b.views * self.cfg.tokens * self.cfg.width;
            let mut z = vec![0.0f32; len];
            for (pass, row) in hits.iter_mut().enumerate() {
                let gate = [if pass == 0 { 0.0 } else { 1.0 }];
                let mut feeds: Vec<(&str, &[f32])> = vec![("tokens", &b.tokens), ("mask", &mask)];
                if self.looped {
                    feeds.push(("z", &z));
                    feeds.push(("gate", &gate));
                }
                if !windows.is_empty() {
                    feeds.push(("windows", &windows));
                }
                let out = g.run(&feeds);
                let mut out = out.into_iter();
                z = out.next().expect("state");
                let logits = out.next().expect("logits");
                for (slot, bucket) in b.bucket.iter().enumerate() {
                    let Some(h) = *bucket else { continue };
                    if h >= buckets {
                        continue;
                    }
                    let l = &logits[slot * classes..(slot + 1) * classes];
                    let arg = (0..classes)
                        .max_by(|&a, &c| l[a].total_cmp(&l[c]))
                        .expect("classes");
                    if arg == b.target[slot] {
                        row[h] += 1;
                    }
                }
            }
        }
        Ok(hits
            .iter()
            .map(|row| {
                row.iter()
                    .zip(&total)
                    .map(|(&h, &c)| if c == 0 { 0.0 } else { h as f32 / c as f32 })
                    .collect()
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(window: Option<usize>) -> SetConfig {
        SetConfig {
            width: 16,
            heads: 2,
            layers: 2,
            tokens: 2,
            input: 3,
            classes: 3,
            prefix: "t".into(),
            window,
            ..Default::default()
        }
    }

    fn batch(cfg: &SetConfig, views: usize, rng: &mut Rng) -> Batch {
        let mut b = Batch::zeros(cfg, 1, views);
        for v in 0..views {
            for k in 0..cfg.tokens {
                for x in b.token_mut(cfg, v, k) {
                    *x = rng.normal();
                }
            }
            b.label(cfg, v, rng.int(0, cfg.classes - 1), true, Some(v));
        }
        b
    }

    /// Views whose logits move when view 0's tokens change.
    fn reached(model: &LoopedSet, views: usize) -> Vec<bool> {
        let c = &model.cfg;
        let mut rng = Rng::new(3);
        let b = batch(c, views, &mut rng);
        let mut g = model
            .compile(SetGraph::Logits, 1, views, Device::Cpu)
            .unwrap();
        let mut run = |b: &Batch| {
            let mask = b.attention_mask(c);
            g.run(&[("tokens", &b.tokens), ("mask", &mask)])
                .into_iter()
                .nth(1)
                .unwrap()
        };
        let before = run(&b);
        let mut moved = b.clone();
        for x in moved.token_mut(c, 0, 1) {
            *x += 1.0;
        }
        let after = run(&moved);
        (0..views)
            .map(|v| {
                (v * c.classes..(v + 1) * c.classes).any(|i| (before[i] - after[i]).abs() > 1e-5)
            })
            .collect()
    }

    #[test]
    fn window_bounds_how_far_each_layer_reaches() {
        // Two global layers with window 1: view 0 reaches views 1 and 2 only.
        let model = LoopedSet::new(cfg(Some(1)), 1);
        assert_eq!(reached(&model, 4), [true, true, true, false]);
        // Without a window every view sees it.
        let model = LoopedSet::new(cfg(None), 1);
        assert_eq!(reached(&model, 4), [true, true, true, true]);
    }

    #[test]
    fn windowed_model_trains() {
        let c = cfg(Some(1));
        let mut model = LoopedSet::new(c.clone(), 2);
        let o = LoopTrainOptions {
            steps: 30,
            lr: 3e-3,
            warmup: 0,
            batch: 1,
            views: 4,
            k_max: 2,
            detached: false,
            clip: Some(1.0),
            weight_decay: 0.01,
            label_smoothing: 0.0,
            seed: 4,
            device: Device::Cpu,
        };
        // A fixed batch: the loss must fall.
        let fixed = batch(&c, 4, &mut Rng::new(5));
        let mut losses = Vec::new();
        model
            .train(&o, |_| fixed.clone(), |_, _, l| losses.push(l))
            .unwrap();
        assert!(losses[29] < 0.5 * losses[0], "{losses:?}");
        let mut looped = model.loop_passes(6);
        looped
            .train(&o, |_| fixed.clone(), |_, _, l| assert!(l.is_finite()))
            .unwrap();
    }

    #[test]
    fn dropout_and_smoothing_train() {
        let c = SetConfig {
            dropout: 0.1,
            ..cfg(Some(1))
        };
        let mut model = LoopedSet::new(c.clone(), 2);
        let o = LoopTrainOptions {
            steps: 30,
            lr: 3e-3,
            warmup: 0,
            batch: 1,
            views: 4,
            k_max: 2,
            detached: false,
            clip: Some(1.0),
            weight_decay: 0.05,
            label_smoothing: 0.1,
            seed: 4,
            device: Device::Cpu,
        };
        let fixed = batch(&c, 4, &mut Rng::new(5));
        let mut losses = Vec::new();
        model
            .train(&o, |_| fixed.clone(), |_, _, l| losses.push(l))
            .unwrap();
        assert!(losses[29] < 0.7 * losses[0], "{losses:?}");
        // Evaluation graphs take no dropout input.
        assert_eq!(logits(&model, &fixed, 1).len(), 4 * c.classes);
        let mut looped = model.loop_passes(6);
        looped
            .train(&o, |_| fixed.clone(), |_, _, l| assert!(l.is_finite()))
            .unwrap();
        assert_eq!(logits(&looped, &fixed, 2).len(), 4 * c.classes);
    }

    #[test]
    fn smoothing_keeps_padding_zero() {
        let s = smooth(&[0.0, 1.0, 0.0, 0.0, 0.0, 0.0], 3, 0.3);
        let want = [0.1, 0.8, 0.1, 0.0, 0.0, 0.0];
        for (a, b) in s.iter().zip(want) {
            assert!((a - b).abs() < 1e-6, "{s:?}");
        }
    }

    fn logits(model: &LoopedSet, b: &Batch, passes: usize) -> Vec<f32> {
        let c = &model.cfg;
        let kind = if model.looped {
            SetGraph::Step
        } else {
            SetGraph::Logits
        };
        let mut g = model.compile(kind, b.batch, b.views, Device::Cpu).unwrap();
        let mask = b.attention_mask(c);
        let windows = b.frontend_windows(c);
        let mut z = vec![0.0f32; b.batch * b.views * c.tokens * c.width];
        let mut out = Vec::new();
        for pass in 0..passes {
            let gate = [if pass == 0 { 0.0 } else { 1.0 }];
            let mut feeds: Vec<(&str, &[f32])> = vec![("tokens", &b.tokens), ("mask", &mask)];
            if model.looped {
                feeds.push(("z", &z));
                feeds.push(("gate", &gate));
            }
            if !windows.is_empty() {
                feeds.push(("windows", &windows));
            }
            let mut o = g.run(&feeds).into_iter();
            z = o.next().unwrap();
            out = o.next().unwrap();
        }
        out
    }

    #[test]
    fn recycling_starts_as_the_single_pass_model() {
        // W = [I | 0 | 0]: the probabilities enter through zero weights, so
        // every pass of a fresh recycling loop equals the single pass.
        let c = SetConfig {
            recycle: true,
            ..cfg(None)
        };
        let single = LoopedSet::new(c.clone(), 7);
        let looped = single.loop_passes(7);
        let b = batch(&c, 4, &mut Rng::new(8));
        let one = logits(&single, &b, 1);
        let three = logits(&looped, &b, 3);
        let diff = one
            .iter()
            .zip(&three)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 1e-5, "{diff}");
    }

    #[test]
    fn frontend_unfolds_and_trains() {
        let c = SetConfig {
            input: 12,
            frontend: Some(FrontEnd {
                samples: 10,
                window: 4,
                stride: 3,
                filters: 5,
            }),
            ..cfg(None)
        };
        let b = batch(&c, 4, &mut Rng::new(5));
        // Windows start at 0, 3, 6: token 0's second window is features 3..7.
        let w = b.frontend_windows(&c);
        assert_eq!(w.len(), 4 * c.tokens * 3 * 4);
        assert_eq!(&w[4..8], &b.tokens[3..7]);
        let o = LoopTrainOptions {
            steps: 30,
            lr: 3e-3,
            warmup: 0,
            batch: 1,
            views: 4,
            k_max: 2,
            weight_decay: 0.01,
            label_smoothing: 0.0,
            detached: false,
            clip: Some(1.0),
            seed: 4,
            device: Device::Cpu,
        };
        let mut model = LoopedSet::new(c.clone(), 2);
        let mut losses = Vec::new();
        model
            .train(&o, |_| b.clone(), |_, _, l| losses.push(l))
            .unwrap();
        assert!(losses[29] < 0.5 * losses[0], "{losses:?}");
        let mut looped = model.loop_passes(6);
        looped
            .train(&o, |_| b.clone(), |_, _, l| assert!(l.is_finite()))
            .unwrap();
    }
}
