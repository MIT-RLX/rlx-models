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
//!
//! The recipe itself is [`LoopMap`](crate::looped::LoopMap). Benches of other
//! loops (a different fusion, a prelude run once, pass-specific adapters)
//! implement [`LoopVariant`](crate::looped::LoopVariant) outside this crate and
//! pass it to [`LoopedSet::with_variant`](crate::looped::LoopedSet::with_variant);
//! every hook defaults to LoopMap.

use anyhow::{Result, ensure};
use rlx_depth_pro2::Weights;
use rlx_ir::HirGraphExt;
use rlx_ir::hir::HirNodeId;
use rlx_runtime::{CompiledGraph, Device};
use rlx_tune::{Checkpoint, DpConfig, ParamSlot, Trainer};
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::sync::Arc;

use crate::nn::{BlockSpec, Built, Mask, Net};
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

/// Named initial tensors `(data, shape)`.
pub type Tensors = HashMap<String, (Vec<f32>, Vec<usize>)>;

/// Random initial weights under `cfg.prefix`; with `looped`, the fusion too.
pub fn init_weights(cfg: &SetConfig, seed: u64, looped: bool) -> Weights {
    init_weights_with(cfg, &LoopMap, seed, looped)
}

/// [`init_weights`] with `variant`'s looped tensors.
pub fn init_weights_with(
    cfg: &SetConfig,
    variant: &dyn LoopVariant,
    seed: u64,
    looped: bool,
) -> Weights {
    let mut rng = Rng::new(seed);
    let mut t: Tensors = HashMap::new();
    let (w, p) = (cfg.width, &cfg.prefix);
    let mut linear = |t: &mut Tensors, name: &str, out: usize, inp: usize| {
        let data = (0..out * inp).map(|_| 0.02 * rng.normal()).collect();
        t.insert(format!("{name}.weight"), (data, vec![out, inp]));
        t.insert(format!("{name}.bias"), (vec![0.0; out], vec![out]));
    };
    let norm = |t: &mut Tensors, name: &str| {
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
        variant.init_looped(cfg, &mut rng, &mut t);
    }
    Weights::from_tensors(t)
}

/// LoopMap's fusion: `A = W_X·X + W_Z·Z (+ W_P·P) + b` with `W_X = I`, the
/// rest 0, so a fresh looped model is the single-pass one.
pub fn loopmap_fusion_init(cfg: &SetConfig, t: &mut Tensors) {
    let (w, p) = (cfg.width, &cfg.prefix);
    let inp = 2 * w + if cfg.recycle { cfg.classes } else { 0 };
    let data = (0..w * inp)
        .map(|i| if i % inp == i / inp { 1.0 } else { 0.0 })
        .collect();
    t.insert(format!("{p}.fusion.weight"), (data, vec![w, inp]));
    t.insert(format!("{p}.fusion.bias"), (vec![0.0; w], vec![w]));
}

/// What a [`LoopVariant`] hook knows about the graph being built.
#[derive(Debug, Clone, Copy)]
pub struct PassCtx {
    /// Sets in the batch.
    pub batch: usize,
    /// Views per set.
    pub views: usize,
    /// One-hot pass index `[1, K]` when the variant has a
    /// [`LoopVariant::pass_width`].
    pub pass: Option<HirNodeId>,
}

/// Extension points of the looped model. Every default is LoopMap as
/// published ([`LoopMap`]); a variant overrides only what it changes.
pub trait LoopVariant: std::fmt::Debug + Send + Sync {
    /// Leading trunk blocks (`frame.0`, `global.0`, `frame.1`, …) that a
    /// looped model runs once, before the loop; their output is the input
    /// re-injected every pass. The single-pass model runs every block.
    fn prelude(&self) -> usize {
        0
    }

    /// Trailing trunk blocks that a looped model runs once, after the last
    /// pass and before the head (the suffix of middle-stack looping); the
    /// loop carries the state from before them.
    fn coda(&self) -> usize {
        0
    }

    /// Width `K` of a one-hot pass-index input (pass `p` is fed as
    /// `min(p, K − 1)`); `None` = no such input.
    fn pass_width(&self) -> Option<usize> {
        None
    }

    /// Tensors the looped model adds to the single-pass one.
    fn init_looped(&self, cfg: &SetConfig, rng: &mut Rng, t: &mut Tensors) {
        let _ = rng;
        loopmap_fusion_init(cfg, t);
    }

    /// The next pass's input from the re-injected `x0` and the previous
    /// state `z` (both `[B·V, T, W]`) and the gate `[1]`, which is 0 on the
    /// first pass (the result must then be `x0`) and 1 after it.
    fn fuse(
        &self,
        s: &SetNet<'_>,
        n: &mut Net<'_>,
        x0: HirNodeId,
        z: HirNodeId,
        gate: HirNodeId,
        ctx: &PassCtx,
    ) -> Result<HirNodeId> {
        let _ = ctx;
        s.fuse(n, x0, z, gate)
    }

    /// One trunk block of a looped pass (`mask` is `None` for frame blocks).
    fn block(
        &self,
        n: &mut Net<'_>,
        x: HirNodeId,
        key: &str,
        spec: BlockSpec,
        mask: Option<Mask>,
        ctx: &PassCtx,
    ) -> Result<HirNodeId> {
        let _ = ctx;
        plain_block(n, x, key, spec, mask)
    }
}

/// LoopMap as published.
#[derive(Debug, Clone, Copy, Default)]
pub struct LoopMap;

impl LoopVariant for LoopMap {}

/// A block without adapters.
pub fn plain_block(
    n: &mut Net<'_>,
    x: HirNodeId,
    key: &str,
    spec: BlockSpec,
    mask: Option<Mask>,
) -> Result<HirNodeId> {
    match mask {
        None => n.block(x, key, spec, None),
        Some(Mask::Keys(m)) => n.block_masked(x, key, spec, None, Some(m)),
        Some(Mask::Bias(b)) => n.block_biased(x, key, spec, b),
    }
}

/// Graph pieces.
pub struct SetNet<'a> {
    /// Sizes.
    pub cfg: &'a SetConfig,
    /// Sets in the batch.
    pub batch: usize,
    /// Views per set.
    pub views: usize,
}

impl SetNet<'_> {
    /// `name` under the model's prefix.
    pub fn name(&self, s: &str) -> String {
        format!("{}.{s}", self.cfg.prefix)
    }

    /// Trunk blocks `blocks` (block `2l` is `frame.l`, `2l + 1` is
    /// `global.l`) over `x` `[B·V, T, W]`; `looped` routes each block
    /// through a variant.
    fn trunk(
        &self,
        n: &mut Net<'_>,
        mut x: HirNodeId,
        mask: HirNodeId,
        drop: Option<HirNodeId>,
        blocks: Range<usize>,
        looped: Option<(&dyn LoopVariant, &PassCtx)>,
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
        let block = |n: &mut Net<'_>, x, key: &str, m: Option<Mask>| match looped {
            Some((v, ctx)) => v.block(n, x, key, spec, m, ctx),
            None => plain_block(n, x, key, spec, m),
        };
        for i in blocks {
            let l = i / 2;
            if i % 2 == 0 {
                let y = block(n, x, &self.name(&format!("frame.{l}")), None)?;
                x = dropped(n, x, y, i);
                continue;
            }
            let joined =
                n.b.g()
                    .reshape_(x, vec![b as i64, (v * t) as i64, w as i64]);
            let key = self.name(&format!("global.{l}"));
            let m = if self.cfg.window.is_some() {
                Mask::Bias(mask)
            } else {
                Mask::Keys(mask)
            };
            let y = block(n, joined, &key, Some(m))?;
            let y =
                n.b.g()
                    .reshape_(y, vec![(b * v) as i64, t as i64, w as i64]);
            x = dropped(n, x, y, i);
        }
        Ok(x)
    }

    /// Logits `[B·V, classes]` from each view's first token.
    pub fn head(&self, n: &mut Net<'_>, x: HirNodeId) -> Result<HirNodeId> {
        let (bv, w) = (self.batch * self.views, self.cfg.width);
        let first = n.b.g().narrow_(x, 1, 0, 1);
        let first = n.b.g().reshape_(first, vec![bv as i64, w as i64]);
        let first = n.ln(first, &self.name("norm"))?;
        n.b.linear(first, &self.name("head"), true)
    }

    /// LoopMap's `x₀ + g·(fusion([x₀ ‖ z]) − x₀)` with a scalar gate.
    pub fn fuse(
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
    build_with(cfg, &LoopMap, w, kind, batch, views)
}

/// [`build`] with `variant`'s loop. The `Step` graph also outputs the
/// re-injected input `[B·V, T, W]` third, for diagnostics.
pub fn build_with(
    cfg: &SetConfig,
    variant: &dyn LoopVariant,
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
    let all = 0..2 * cfg.layers;
    let prelude = variant.prelude().min(all.end);
    let coda = variant.coda().min(all.end - prelude);
    let looped = all.start + prelude..all.end - coda;
    let tail = all.end - coda..all.end;
    // Looped graphs run the prelude once; it becomes the re-injected input.
    let x0 = match kind {
        SetGraph::Single | SetGraph::Logits => x0,
        _ => s.trunk(&mut n, x0, mask, drop, 0..prelude, None)?,
    };
    let ctx = |n: &mut Net<'_>, pass: Option<usize>| -> PassCtx {
        let node = variant.pass_width().map(|k| match pass {
            Some(p) => {
                let mut hot = vec![0.0; k];
                hot[p.min(k - 1)] = 1.0;
                n.constant(&s.name(&format!("pass.{p}")), hot, &[1, k])
            }
            None => n.b.input("pass", &[1, k]),
        });
        PassCtx {
            batch,
            views,
            pass: node,
        }
    };
    let outputs = match kind {
        SetGraph::Single | SetGraph::Logits => {
            let x = s.trunk(&mut n, x0, mask, drop, all, None)?;
            let logits = s.head(&mut n, x)?;
            if kind == SetGraph::Logits {
                vec![x, logits]
            } else {
                vec![s.loss(&mut n, logits)]
            }
        }
        SetGraph::Unrolled(k) => {
            ensure!(k >= 1, "at least one pass");
            let c = ctx(&mut n, Some(0));
            let mut z = s.trunk(&mut n, x0, mask, drop, looped.clone(), Some((variant, &c)))?;
            let one = n.constant(&s.name("one"), vec![1.0], &[1]);
            for pass in 1..k {
                let c = ctx(&mut n, Some(pass));
                let a = variant.fuse(&s, &mut n, x0, z, one, &c)?;
                z = s.trunk(&mut n, a, mask, drop, looped.clone(), Some((variant, &c)))?;
            }
            let out = s.trunk(&mut n, z, mask, drop, tail, None)?;
            let logits = s.head(&mut n, out)?;
            vec![s.loss(&mut n, logits)]
        }
        SetGraph::Detached | SetGraph::Step => {
            let z = n.b.input("z", &[bv, t, width]);
            let gate = n.b.input("gate", &[1]);
            let c = ctx(&mut n, None);
            let a = variant.fuse(&s, &mut n, x0, z, gate, &c)?;
            let z = s.trunk(&mut n, a, mask, drop, looped, Some((variant, &c)))?;
            let out = s.trunk(&mut n, z, mask, drop, tail, None)?;
            let logits = s.head(&mut n, out)?;
            if kind == SetGraph::Step {
                vec![z, logits, x0]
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
    /// Scale each unrolled step's loss by `1/k` (not in the paper; off by
    /// default), so deep unrolls don't take larger steps than shallow ones.
    pub loss_over_passes: bool,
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
    /// The loop ([`LoopMap`] unless [`Self::with_variant`]).
    pub variant: Arc<dyn LoopVariant>,
}

/// Per-pass results of [`LoopedSet::evaluate_stats`].
#[derive(Debug, Clone)]
pub struct EvalStats {
    /// Accuracy `[pass][bucket]`.
    pub acc: Vec<Vec<f32>>,
    /// Looped models: mean token RMS of each pass's output state over that
    /// of the re-injected input, over scored views (empty single pass).
    pub rms_ratio: Vec<f32>,
}

/// Multiply the loss built from `feeds` by `by` (through its
/// `supervised_inv` normalizer).
fn scale_loss(feeds: &mut [(String, Vec<f32>)], by: f32) {
    for (name, v) in feeds {
        if name == "supervised_inv" {
            v.iter_mut().for_each(|x| *x *= by);
        }
    }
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
            variant: Arc::new(LoopMap),
        }
    }

    /// Use `variant` for the loop (set before [`Self::loop_passes`]).
    pub fn with_variant(mut self, variant: Arc<dyn LoopVariant>) -> Self {
        assert!(!self.looped, "set the variant before loop_passes");
        self.variant = variant;
        self
    }

    /// The one-hot pass-index feed for pass `pass` (0-based), if the
    /// variant takes one.
    pub fn pass_feed(&self, pass: usize) -> Option<Vec<f32>> {
        self.variant.pass_width().map(|k| {
            let mut hot = vec![0.0; k];
            hot[pass.min(k - 1)] = 1.0;
            hot
        })
    }

    /// LoopMap's recipe on this model: add the zero-initialized fusion,
    /// keeping every trained weight.
    pub fn loop_passes(&self, seed: u64) -> Self {
        Self {
            cfg: self.cfg.clone(),
            init: init_weights_with(&self.cfg, &*self.variant, seed, true),
            params: self.params.clone(),
            looped: true,
            variant: self.variant.clone(),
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
        let built = build_with(&self.cfg, &*self.variant, &self.init, kind, batch, views)?;
        let mut c = compile_forward(built, device);
        for (name, v) in &self.params {
            c.set_param(name, v);
        }
        Ok(c)
    }

    fn trainer(&self, kind: SetGraph, o: &LoopTrainOptions) -> Result<Trainer<'static>> {
        let built = build_with(
            &self.cfg,
            &*self.variant,
            &self.init,
            kind,
            o.batch,
            o.views,
        )?;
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

    /// One training step's feeds for batch `b` (`mask` and `windows` from
    /// it); dropout masks come from `rng`.
    fn step_feeds(
        &self,
        b: &Batch,
        mask: &[f32],
        windows: &[f32],
        o: &LoopTrainOptions,
        rng: &mut Rng,
    ) -> Vec<(String, Vec<f32>)> {
        let sup: f32 = b.supervised.iter().sum();
        let mut inputs: Vec<(String, Vec<f32>)> = vec![
            ("tokens".into(), b.tokens.clone()),
            ("mask".into(), mask.to_vec()),
            (
                "labels".into(),
                smooth(&b.labels, self.cfg.classes, o.label_smoothing),
            ),
            ("supervised".into(), b.supervised.clone()),
            ("supervised_inv".into(), vec![1.0 / sup.max(1.0)]),
        ];
        if !windows.is_empty() {
            inputs.push(("windows".into(), windows.to_vec()));
        }
        if self.cfg.dropout > 0.0 {
            let p = self.cfg.dropout;
            let len = 2 * self.cfg.layers * o.batch * o.views * self.cfg.tokens * self.cfg.width;
            let keep = 1.0 / (1.0 - p);
            let m = (0..len)
                .map(|_| if rng.uniform() < p { 0.0 } else { keep })
                .collect();
            inputs.push(("dropout".into(), m));
        }
        inputs
    }

    /// A trainer of `members` copies of this model stacked into one graph
    /// ([`Self::train_stacked`]): every trainable param and every input
    /// gains a leading member axis, and the loss is the members' summed.
    fn stacked_trainer(
        &self,
        members: &[&LoopedSet],
        kind: SetGraph,
        o: &LoopTrainOptions,
    ) -> Result<Trainer<'static>> {
        let built = build_with(
            &self.cfg,
            &*self.variant,
            &self.init,
            kind,
            o.batch,
            o.views,
        )?;
        let r = members.len();
        let mut trainable: Vec<String> = param_nodes(&built.graph)
            .into_keys()
            .filter(|n| is_trainable(n))
            .collect();
        trainable.sort();
        let inputs: Vec<String> = built
            .graph
            .nodes()
            .iter()
            .filter_map(|n| match &n.op {
                rlx_ir::Op::Input { name } => Some(name.clone()),
                _ => None,
            })
            .collect();
        fn names(v: &[String]) -> Vec<&str> {
            v.iter().map(String::as_str).collect()
        }
        let mut g = rlx_autodiff::vmap_params(&built.graph, &names(&inputs), &names(&trainable), r);
        let f32s = |d: &[usize]| rlx_ir::Shape::new(d, rlx_ir::DType::F32);
        let losses = g.reshape(g.outputs[0], vec![r as i64], f32s(&[r]));
        let total = g.reduce(losses, rlx_ir::op::ReduceOp::Sum, vec![0], true, f32s(&[1]));
        g.set_outputs(vec![total, losses]);
        let nodes = param_nodes(&g);
        let wrt: Vec<ParamSlot> = trainable
            .iter()
            .map(|name| ParamSlot {
                name: name.clone(),
                node: nodes[name],
            })
            .collect();
        // Each member's values: trained ones, else its own initial tensors.
        let inits: Vec<HashMap<String, Vec<f32>>> = members
            .iter()
            .map(|m| Ok(build_with(&m.cfg, &*m.variant, &m.init, kind, o.batch, o.views)?.params))
            .collect::<Result<_>>()?;
        let mut params = built.params;
        for name in &trainable {
            let stacked = members
                .iter()
                .zip(&inits)
                .flat_map(|(m, init)| m.params.get(name).unwrap_or(&init[name]).clone())
                .collect();
            params.insert(name.clone(), stacked);
        }
        let mut cfg = DpConfig::new(o.lr)
            .device(o.device)
            .weight_decay(o.weight_decay)
            .warmup(o.warmup)
            .cosine(0.0);
        if let Some(c) = o.clip {
            cfg = cfg.clip(c);
        }
        let mut t = Trainer::new(g, &wrt, &params, o.steps.max(1), None, &cfg)?;
        t.stacked_members(r)?;
        Ok(t)
    }

    /// Train `models` — copies of one configuration (same config, variant and
    /// looped state; e.g. one per seed) — together as one stacked graph, so
    /// each step runs every op once for all of them. Model `m` draws its
    /// batches from `samples[m]` with its own `seeds[m]` stream, exactly as
    /// [`Self::train`] with that seed would; the pass count `k` of each step
    /// is model 0's draw. Gradients, AdamW and the gradient clip stay per
    /// model. `log` sees `(model, step, k, loss)`. Unrolled training only.
    pub fn train_stacked<'s>(
        models: &mut [LoopedSet],
        o: &LoopTrainOptions,
        seeds: &[u64],
        samples: &mut [Box<dyn FnMut(&mut Rng) -> Batch + 's>],
        mut log: impl FnMut(usize, usize, usize, f32),
    ) -> Result<()> {
        let r = models.len();
        ensure!(r > 0, "no models to train");
        ensure!(
            seeds.len() == r && samples.len() == r,
            "{r} models need {r} seeds and samplers"
        );
        ensure!(!o.detached, "stacked training is unrolled only");
        let looped = models[0].looped;
        ensure!(
            models
                .iter()
                .all(|m| m.looped == looped && m.cfg == models[0].cfg),
            "stacked models must share their configuration and looped state"
        );
        let mut rngs: Vec<Rng> = seeds.iter().map(|&s| Rng::new(s)).collect();
        let mut banks: HashMap<SetGraph, Trainer<'static>> = HashMap::new();
        let mut active: Option<SetGraph> = None;
        for step in 0..o.steps {
            let mut feeds: Vec<Vec<(String, Vec<f32>)>> = Vec::with_capacity(r);
            let mut k = 1;
            for (m, rng) in rngs.iter_mut().enumerate() {
                let b = samples[m](rng);
                ensure!(
                    b.batch == o.batch && b.views == o.views,
                    "sampler gave {}×{} sets, the trainer expects {}×{}",
                    b.batch,
                    b.views,
                    o.batch,
                    o.views
                );
                let km = if looped { rng.int(1, o.k_max) } else { 1 };
                if m == 0 {
                    k = km;
                }
                let model = &models[m];
                let mask = b.attention_mask(&model.cfg);
                let windows = b.frontend_windows(&model.cfg);
                feeds.push(model.step_feeds(&b, &mask, &windows, o, rng));
            }
            if looped && o.loss_over_passes {
                for f in &mut feeds {
                    scale_loss(f, 1.0 / k as f32);
                }
            }
            let kind = if looped {
                SetGraph::Unrolled(k)
            } else {
                SetGraph::Single
            };
            if active != Some(kind) {
                let carried: Option<Checkpoint> =
                    active.and_then(|a| banks.get(&a)).map(|t| t.checkpoint());
                if let std::collections::hash_map::Entry::Vacant(e) = banks.entry(kind) {
                    let refs: Vec<&LoopedSet> = models.iter().collect();
                    e.insert(models[0].stacked_trainer(&refs, kind, o)?);
                }
                if let Some(ck) = carried {
                    banks.get_mut(&kind).expect("inserted").restore(&ck);
                }
                active = Some(kind);
            }
            let inputs: Vec<(String, Vec<f32>)> = (0..feeds[0].len())
                .map(|i| {
                    let name = feeds[0][i].0.clone();
                    (
                        name,
                        feeds.iter().flat_map(|f| f[i].1.iter().copied()).collect(),
                    )
                })
                .collect();
            let trainer = banks.get_mut(&kind).expect("active");
            let metrics = trainer.step(&mut |_, _| inputs.clone())?;
            ensure!(metrics.loss.is_finite(), "non-finite loss at step {step}");
            let losses = trainer.aux().first().cloned().unwrap_or_default();
            for (n, v) in trainer.params() {
                let per = v.len() / r;
                for (m, model) in models.iter_mut().enumerate() {
                    model
                        .params
                        .insert(n.clone(), v[m * per..(m + 1) * per].to_vec());
                }
            }
            for (m, l) in losses.iter().enumerate() {
                // The unscaled loss, comparable across settings.
                let l = if looped && o.loss_over_passes {
                    *l * k as f32
                } else {
                    *l
                };
                log(m, step, k, l);
            }
        }
        Ok(())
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
            let mask = b.attention_mask(&self.cfg);
            let windows = b.frontend_windows(&self.cfg);
            let mut inputs = self.step_feeds(&b, &mask, &windows, o, &mut rng);
            if o.loss_over_passes {
                scale_loss(&mut inputs, 1.0 / k as f32);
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
                    let hot = self.pass_feed(pass);
                    let mut feeds: Vec<(&str, &[f32])> = vec![
                        ("tokens", &b.tokens),
                        ("mask", &mask),
                        ("z", &z),
                        ("gate", &gate),
                    ];
                    if !windows.is_empty() {
                        feeds.push(("windows", &windows));
                    }
                    if let Some(h) = &hot {
                        feeds.push(("pass", h));
                    }
                    let out = h.run(&feeds);
                    z = out.into_iter().next().expect("state");
                }
                inputs.push(("z".into(), z));
                inputs.push(("gate".into(), vec![if k == 1 { 0.0 } else { 1.0 }]));
                if let Some(h) = self.pass_feed(k - 1) {
                    inputs.push(("pass".into(), h));
                }
            }
            let trainer = banks.get_mut(&kind).expect("active");
            let m = trainer.step(&mut |_, _| inputs.clone())?;
            ensure!(m.loss.is_finite(), "non-finite loss at step {step}");
            for (n, v) in trainer.params() {
                self.params.insert(n, v);
            }
            let unscaled = if o.loss_over_passes { k as f32 } else { 1.0 };
            log(step, k, m.loss * unscaled);
        }
        Ok(())
    }

    /// Accuracy per bucket after each of `passes` passes (one for a
    /// single-pass model) over `count` batches from `sample`:
    /// `acc[pass][bucket]`, buckets `0..buckets`.
    pub fn evaluate(
        &self,
        sample: impl FnMut(&mut Rng) -> Batch,
        count: usize,
        buckets: usize,
        passes: usize,
        seed: u64,
        device: Device,
    ) -> Result<Vec<Vec<f32>>> {
        Ok(self
            .evaluate_stats(sample, count, buckets, passes, seed, device)?
            .acc)
    }

    /// [`Self::evaluate`] plus per-pass state statistics.
    pub fn evaluate_stats(
        &self,
        mut sample: impl FnMut(&mut Rng) -> Batch,
        count: usize,
        buckets: usize,
        passes: usize,
        seed: u64,
        device: Device,
    ) -> Result<EvalStats> {
        let passes = if self.looped { passes } else { 1 };
        let mut rng = Rng::new(seed);
        let mut graph: Option<(usize, usize, CompiledGraph)> = None;
        let mut hits = vec![vec![0usize; buckets]; passes];
        let mut total = vec![0usize; buckets];
        // Σ token RMS of the state and of the re-injected input, per pass.
        let mut rms = vec![(0.0f64, 0.0f64); passes];
        let classes = self.cfg.classes;
        let (t, width) = (self.cfg.tokens, self.cfg.width);
        let token_rms = |x: &[f32], slot: usize, k: usize| -> f64 {
            let o = (slot * t + k) * width;
            let s: f64 = x[o..o + width].iter().map(|&v| f64::from(v * v)).sum();
            (s / width as f64).sqrt()
        };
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
                let hot = if self.looped {
                    self.pass_feed(pass)
                } else {
                    None
                };
                let mut feeds: Vec<(&str, &[f32])> = vec![("tokens", &b.tokens), ("mask", &mask)];
                if self.looped {
                    feeds.push(("z", &z));
                    feeds.push(("gate", &gate));
                }
                if !windows.is_empty() {
                    feeds.push(("windows", &windows));
                }
                if let Some(h) = &hot {
                    feeds.push(("pass", h));
                }
                let out = g.run(&feeds);
                let mut out = out.into_iter();
                z = out.next().expect("state");
                let logits = out.next().expect("logits");
                if let Some(x0) = out.next() {
                    for (slot, bucket) in b.bucket.iter().enumerate() {
                        if bucket.is_none() {
                            continue;
                        }
                        for k in 0..t {
                            rms[pass].0 += token_rms(&z, slot, k);
                            rms[pass].1 += token_rms(&x0, slot, k);
                        }
                    }
                }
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
        let acc = hits
            .iter()
            .map(|row| {
                row.iter()
                    .zip(&total)
                    .map(|(&h, &c)| if c == 0 { 0.0 } else { h as f32 / c as f32 })
                    .collect()
            })
            .collect();
        let rms_ratio = if self.looped {
            rms.iter()
                .map(|&(z, x)| if x > 0.0 { (z / x) as f32 } else { 0.0 })
                .collect()
        } else {
            Vec::new()
        };
        Ok(EvalStats { acc, rms_ratio })
    }

    /// Logits `[B·V, classes]` after each of `passes` passes on `b` (one
    /// for a single-pass model).
    pub fn logits(&self, b: &Batch, passes: usize, device: Device) -> Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let kind = if self.looped {
            SetGraph::Step
        } else {
            SetGraph::Logits
        };
        let passes = if self.looped { passes } else { 1 };
        let mut g = self.compile(kind, b.batch, b.views, device)?;
        let mask = b.attention_mask(c);
        let windows = b.frontend_windows(c);
        let mut z = vec![0.0f32; b.batch * b.views * c.tokens * c.width];
        let mut out = Vec::new();
        for pass in 0..passes {
            let gate = [if pass == 0 { 0.0 } else { 1.0 }];
            let hot = if self.looped {
                self.pass_feed(pass)
            } else {
                None
            };
            let mut feeds: Vec<(&str, &[f32])> = vec![("tokens", &b.tokens), ("mask", &mask)];
            if self.looped {
                feeds.push(("z", &z));
                feeds.push(("gate", &gate));
            }
            if !windows.is_empty() {
                feeds.push(("windows", &windows));
            }
            if let Some(h) = &hot {
                feeds.push(("pass", h));
            }
            let mut o = g.run(&feeds).into_iter();
            z = o.next().expect("state");
            out.push(o.next().expect("logits"));
        }
        Ok(out)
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
    fn stacked_training_matches_training_each_model_alone() {
        let c = cfg(Some(1));
        let o = |k_max, seed| LoopTrainOptions {
            steps: 6,
            lr: 3e-3,
            warmup: 0,
            batch: 1,
            views: 4,
            k_max,
            detached: false,
            clip: Some(0.05),
            weight_decay: 0.01,
            loss_over_passes: false,
            label_smoothing: 0.0,
            seed,
            device: Device::Cpu,
        };
        let seeds = [7u64, 8, 9];
        // With k_max 1 every model matches its own run; with k_max 2 the pass
        // counts are model 0's, so model 0 matches.
        for (k_max, check) in [(1usize, 3usize), (2, 1)] {
            let fresh = || -> Vec<LoopedSet> {
                (0..3u64)
                    .map(|i| LoopedSet::new(c.clone(), 10 + i).loop_passes(20 + i))
                    .collect()
            };
            let mut alone = fresh();
            let mut alone_losses = vec![Vec::new(); 3];
            for (m, model) in alone.iter_mut().enumerate() {
                model
                    .train(
                        &o(k_max, seeds[m]),
                        |rng| batch(&c, 4, rng),
                        |_, _, l| alone_losses[m].push(l),
                    )
                    .unwrap();
            }
            let mut stacked = fresh();
            let mut samples: Vec<Box<dyn FnMut(&mut Rng) -> Batch>> = (0..3)
                .map(|_| Box::new(|rng: &mut Rng| batch(&c, 4, rng)) as _)
                .collect();
            let mut losses = vec![Vec::new(); 3];
            LoopedSet::train_stacked(
                &mut stacked,
                &o(k_max, 0),
                &seeds,
                &mut samples,
                |m, _, _, l| losses[m].push(l),
            )
            .unwrap();
            for m in 0..check {
                for (a, b) in losses[m].iter().zip(&alone_losses[m]) {
                    assert!(
                        (a - b).abs() < 1e-4,
                        "k_max {k_max} model {m} loss {a} vs {b}: {:?} vs {:?}",
                        losses[m],
                        alone_losses[m]
                    );
                }
                for (name, v) in &alone[m].params {
                    let w = &stacked[m].params[name];
                    let err = v
                        .iter()
                        .zip(w)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(err < 1e-4, "k_max {k_max} model {m} {name}: {err}");
                }
            }
        }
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
            loss_over_passes: false,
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
            loss_over_passes: false,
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
        model.logits(b, passes, Device::Cpu).unwrap().pop().unwrap()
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

    /// LoopMap with a prelude, a coda and an (unused) pass-index input:
    /// exercises the variant plumbing without changing the recipe.
    #[derive(Debug)]
    struct Plumbing;

    impl LoopVariant for Plumbing {
        fn prelude(&self) -> usize {
            1
        }
        fn coda(&self) -> usize {
            1
        }
        fn pass_width(&self) -> Option<usize> {
            Some(2)
        }
    }

    #[test]
    fn variant_hooks_start_as_the_single_pass_model_and_train() {
        let c = cfg(Some(1));
        let single = LoopedSet::new(c.clone(), 7).with_variant(Arc::new(Plumbing));
        let mut looped = single.loop_passes(7);
        let b = batch(&c, 4, &mut Rng::new(8));
        let one = logits(&single, &b, 1);
        let three = logits(&looped, &b, 3);
        let diff = one
            .iter()
            .zip(&three)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 1e-5, "{diff}");
        for detached in [false, true] {
            let o = LoopTrainOptions {
                steps: 6,
                lr: 3e-3,
                warmup: 0,
                batch: 1,
                views: 4,
                k_max: 3,
                detached,
                clip: Some(1.0),
                weight_decay: 0.01,
                loss_over_passes: false,
                label_smoothing: 0.0,
                seed: 4,
                device: Device::Cpu,
            };
            looped
                .train(&o, |_| b.clone(), |_, _, l| assert!(l.is_finite()))
                .unwrap();
        }
        let s = looped
            .evaluate_stats(|_| b.clone(), 1, 4, 3, 1, Device::Cpu)
            .unwrap();
        assert_eq!(s.rms_ratio.len(), 3);
        assert!(s.rms_ratio.iter().all(|r| r.is_finite() && *r > 0.0));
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
            loss_over_passes: false,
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
