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

//! The controlled study of Sec. 5.1 / App. H: how many global-attention
//! layers does posing a view graph of radius `r` take?
//!
//! A pixel-free miniature VGGT. Each view is one camera token and 12 patch
//! tokens. Views overlapping on a ring share one landmark patch — the same
//! random 32-d descriptor in both views, plus the relative rotation from the
//! view holding it to the other; every other patch is clutter (random
//! descriptor, random rotation). Rotations come from the 60-element
//! icosahedral group, so a prediction is exactly right or clearly wrong. A
//! linear head on each camera token classifies its rotation relative to the
//! reference view, whose camera token carries its own embedding; views have
//! no index or order. Posing view 3 needs `R₀ᵀR₃ = (R₀ᵀR₁)(R₁ᵀR₂)(R₂ᵀR₃)`: the
//! model must chain relative rotations hop by hop around the ring.
//!
//! The network alternates frame and global attention as VGGT does; only
//! global layers move information between views. [`Study::loop_passes`](crate::study::Study::loop_passes)
//! adds LoopMap's recipe: a zero-initialized linear fusion of the previous
//! pass's tokens with the re-injected input embedding, trained either fully
//! unrolled (the paper's choice at this size) or with random-depth detached
//! steps.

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

/// Elements of the icosahedral rotation group.
pub const GROUP: usize = 60;

/// The icosahedral group: matrices and multiplication table.
#[derive(Debug, Clone)]
pub struct Icosahedral {
    /// Rotation matrices.
    pub mats: Vec<[[f64; 3]; 3]>,
    /// `mul[a * 60 + b]` = index of `R_a R_b`.
    pub mul: Vec<usize>,
    /// Index of `R_aᵀ`.
    pub inv: Vec<usize>,
}

fn axis_angle(axis: [f64; 3], angle: f64) -> [[f64; 3]; 3] {
    let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let (x, y, z) = (axis[0] / n, axis[1] / n, axis[2] / n);
    let (s, c) = angle.sin_cos();
    let t = 1.0 - c;
    [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]
}

fn mat_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut o = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            o[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    o
}

impl Icosahedral {
    /// Generate the group from a 5-fold vertex axis and a 3-fold face axis.
    pub fn new() -> Self {
        let phi = (1.0 + 5f64.sqrt()) / 2.0;
        let gens = [
            axis_angle([0.0, 1.0, phi], 2.0 * std::f64::consts::PI / 5.0),
            axis_angle([1.0, 1.0, 1.0], 2.0 * std::f64::consts::PI / 3.0),
        ];
        let mut mats = vec![[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]];
        let mut frontier = mats.clone();
        while let Some(m) = frontier.pop() {
            for g in &gens {
                let p = mat_mul(&m, g);
                if Self::find_in(&mats, &p).is_none() {
                    mats.push(p);
                    frontier.push(p);
                }
            }
        }
        assert_eq!(mats.len(), GROUP, "icosahedral closure");
        let mut mul = vec![0; GROUP * GROUP];
        let mut inv = vec![0; GROUP];
        for a in 0..GROUP {
            for b in 0..GROUP {
                let p = mat_mul(&mats[a], &mats[b]);
                mul[a * GROUP + b] = Self::find_in(&mats, &p).expect("closed");
            }
            inv[a] = (0..GROUP)
                .find(|&b| mul[a * GROUP + b] == 0)
                .expect("inverse");
        }
        Self { mats, mul, inv }
    }

    fn find_in(mats: &[[[f64; 3]; 3]], m: &[[f64; 3]; 3]) -> Option<usize> {
        mats.iter()
            .position(|a| (0..3).all(|i| (0..3).all(|j| (a[i][j] - m[i][j]).abs() < 1e-6)))
    }

    /// `R_aᵀ R_b`.
    pub fn relative(&self, a: usize, b: usize) -> usize {
        self.mul[self.inv[a] * GROUP + b]
    }
}

impl Default for Icosahedral {
    fn default() -> Self {
        Self::new()
    }
}

/// Model and task sizes (App. H: width 256, 8 heads, 12 patches, 32-d
/// descriptors).
#[derive(Debug, Clone, Copy)]
pub struct StudyConfig {
    /// Token width.
    pub width: usize,
    /// Attention heads.
    pub heads: usize,
    /// Global-attention layers `L` (each after a frame layer).
    pub layers: usize,
    /// Patch tokens per view.
    pub patches: usize,
    /// Landmark descriptor width.
    pub desc: usize,
}

impl Default for StudyConfig {
    fn default() -> Self {
        Self {
            width: 256,
            heads: 8,
            layers: 4,
            patches: 12,
            desc: 32,
        }
    }
}

impl StudyConfig {
    /// Tokens per view (camera + patches).
    pub fn tokens(&self) -> usize {
        1 + self.patches
    }
    /// Input feature width: descriptor, rotation (9), two camera flags.
    pub fn input(&self) -> usize {
        self.desc + 9 + 2
    }
}

/// A batch of rings, padded to `views` per ring.
#[derive(Debug, Clone)]
pub struct Rings {
    /// Rings.
    pub batch: usize,
    /// Views per ring (padded).
    pub views: usize,
    /// Input features `[B, V, T, input]`.
    pub tokens: Vec<f32>,
    /// Key mask `[B, V·T]` (padding views 0).
    pub mask: Vec<f32>,
    /// One-hot targets `[B·V, 60]`.
    pub labels: Vec<f32>,
    /// Views supervised `[B·V]` (real, non-reference).
    pub supervised: Vec<f32>,
    /// Hop distance from the reference `[B·V]`, `None` for padding.
    pub hops: Vec<Option<usize>>,
    /// Target class `[B·V]`.
    pub target: Vec<usize>,
}

/// Sample `batch` rings, each with a view count from `counts` and an overlap
/// `w` from `overlaps`, padded to `views`.
pub fn sample_rings(
    rng: &mut Rng,
    group: &Icosahedral,
    cfg: &StudyConfig,
    batch: usize,
    views: usize,
    counts: (usize, usize),
    overlaps: &[usize],
) -> Rings {
    let t = cfg.tokens();
    let inp = cfg.input();
    let mut r = Rings {
        batch,
        views,
        tokens: vec![0.0; batch * views * t * inp],
        mask: vec![0.0; batch * views * t],
        labels: vec![0.0; batch * views * GROUP],
        supervised: vec![0.0; batch * views],
        hops: vec![None; batch * views],
        target: vec![0; batch * views],
    };
    for b in 0..batch {
        let n = rng.int(counts.0, counts.1.min(views));
        let w = overlaps[rng.int(0, overlaps.len() - 1)]
            .min((n - 1) / 2)
            .max(1);
        let rot: Vec<usize> = (0..n).map(|_| rng.int(0, GROUP - 1)).collect();
        // Landmarks per view: (descriptor, rotation index to the other view).
        let mut marks: Vec<Vec<(Vec<f32>, usize)>> = vec![Vec::new(); n];
        for i in 0..n {
            for d in 1..=w {
                let j = (i + d) % n;
                if j == i || (n <= 2 * w && d > n / 2) {
                    continue;
                }
                let desc: Vec<f32> = (0..cfg.desc).map(|_| rng.normal()).collect();
                marks[i].push((desc.clone(), group.relative(rot[i], rot[j])));
                marks[j].push((desc, group.relative(rot[j], rot[i])));
            }
        }
        for v in 0..n {
            let slot = b * views + v;
            let base = slot * t * inp;
            // Camera token: a flag for reference / other.
            r.tokens[base + cfg.desc + 9 + usize::from(v != 0)] = 1.0;
            let mut patches = marks[v].clone();
            patches.truncate(cfg.patches);
            while patches.len() < cfg.patches {
                let desc: Vec<f32> = (0..cfg.desc).map(|_| rng.normal()).collect();
                patches.push((desc, rng.int(0, GROUP - 1)));
            }
            for k in (1..patches.len()).rev() {
                let j = rng.int(0, k);
                patches.swap(k, j);
            }
            for (p, (desc, g)) in patches.iter().enumerate() {
                let o = base + (1 + p) * inp;
                r.tokens[o..o + cfg.desc].copy_from_slice(desc);
                for (e, m) in group.mats[*g].iter().flatten().enumerate() {
                    r.tokens[o + cfg.desc + e] = *m as f32;
                }
            }
            for k in 0..t {
                r.mask[slot * t + k] = 1.0;
            }
            let cls = group.relative(rot[0], rot[v]);
            r.target[slot] = cls;
            r.labels[slot * GROUP + cls] = 1.0;
            r.supervised[slot] = if v == 0 { 0.0 } else { 1.0 };
            let ring = v.min(n - v);
            r.hops[slot] = Some(ring.div_ceil(w));
        }
    }
    r
}

/// Random initial weights (`study.*`); with `looped`, the zero-initialized
/// fusion too.
pub fn init_weights(cfg: &StudyConfig, seed: u64, looped: bool) -> Weights {
    let mut rng = Rng::new(seed);
    let mut t: HashMap<String, (Vec<f32>, Vec<usize>)> = HashMap::new();
    let w = cfg.width;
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
    linear(&mut t, "study.embed", w, cfg.input());
    for l in 0..cfg.layers {
        for kind in ["frame", "global"] {
            let key = format!("study.{kind}.{l}");
            norm(&mut t, &format!("{key}.norm1"));
            linear(&mut t, &format!("{key}.attn.qkv"), 3 * w, w);
            linear(&mut t, &format!("{key}.attn.proj"), w, w);
            norm(&mut t, &format!("{key}.norm2"));
            linear(&mut t, &format!("{key}.mlp.fc1"), 4 * w, w);
            linear(&mut t, &format!("{key}.mlp.fc2"), w, 4 * w);
        }
    }
    norm(&mut t, "study.norm");
    linear(&mut t, "study.head", GROUP, w);
    if looped {
        // A = W_X·X + W_Z·Z + b with W_X = I, W_Z = 0, b = 0.
        let data = (0..w * 2 * w)
            .map(|i| if i % (2 * w) == i / (2 * w) { 1.0 } else { 0.0 })
            .collect();
        t.insert("study.fusion.weight".into(), (data, vec![w, 2 * w]));
        t.insert("study.fusion.bias".into(), (vec![0.0; w], vec![w]));
    }
    Weights::from_tensors(t)
}

/// Graph pieces of the study model.
struct StudyNet<'a> {
    cfg: &'a StudyConfig,
    batch: usize,
    views: usize,
}

impl StudyNet<'_> {
    fn embed(&self, n: &mut Net<'_>, tokens: HirNodeId) -> Result<HirNodeId> {
        n.b.linear(tokens, "study.embed", true)
    }

    /// The trunk over `x` `[B·V, T, W]`.
    fn trunk(&self, n: &mut Net<'_>, mut x: HirNodeId, mask: HirNodeId) -> Result<HirNodeId> {
        let (b, v, t, w) = (self.batch, self.views, self.cfg.tokens(), self.cfg.width);
        let spec = BlockSpec {
            heads: self.cfg.heads,
            qk_norm: false,
        };
        for l in 0..self.cfg.layers {
            x = n.block(x, &format!("study.frame.{l}"), spec, None)?;
            let joined =
                n.b.g()
                    .reshape_(x, vec![b as i64, (v * t) as i64, w as i64]);
            let y = n.block_masked(joined, &format!("study.global.{l}"), spec, None, Some(mask))?;
            x =
                n.b.g()
                    .reshape_(y, vec![(b * v) as i64, t as i64, w as i64]);
        }
        Ok(x)
    }

    /// Logits `[B·V, 60]` from the camera tokens of `x`.
    fn head(&self, n: &mut Net<'_>, x: HirNodeId) -> Result<HirNodeId> {
        let (bv, w) = (self.batch * self.views, self.cfg.width);
        let cam = n.b.g().narrow_(x, 1, 0, 1);
        let cam = n.b.g().reshape_(cam, vec![bv as i64, w as i64]);
        let cam = n.ln(cam, "study.norm")?;
        n.b.linear(cam, "study.head", true)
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
        let cat = n.b.g().concat_(vec![x0, z], 2);
        let f = n.b.linear(cat, "study.fusion", true)?;
        let mut g = n.b.g();
        let delta = g.sub(f, x0);
        let gate = g.reshape_(gate, vec![1, 1, 1]);
        let gate = g.expand_(gate, d.iter().map(|&v| v as i64).collect());
        let delta = g.mul(delta, gate);
        Ok(g.add(x0, delta))
    }

    /// Masked mean cross-entropy `[1]`.
    fn loss(&self, n: &mut Net<'_>, logits: HirNodeId) -> HirNodeId {
        let bv = self.batch * self.views;
        let labels = n.b.input("labels", &[bv, GROUP]);
        let sup = n.b.input("supervised", &[bv]);
        let inv = n.b.input("supervised_inv", &[1]);
        let eps = n.constant("study.eps", vec![1e-12], &[1]);
        let mut g = n.b.g();
        let p = g.sm(logits, 1);
        let eps = g.reshape_(eps, vec![1, 1]);
        let eps = g.expand_(eps, vec![bv as i64, GROUP as i64]);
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

/// Which graph to build.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StudyGraph {
    /// One pass (no fusion), loss.
    Single,
    /// `k` passes unrolled (gradient through all), loss after the last.
    Unrolled(usize),
    /// One pass from a detached state (`z`, `gate`), loss.
    Detached,
    /// One pass from `(z, gate)`: new state and logits (evaluation).
    Step,
    /// One pass, no fusion: logits (evaluating a single-pass model).
    Logits,
}

/// Build `kind` for `batch` rings of `views` views over weights `w`.
pub fn build(
    cfg: &StudyConfig,
    w: &Weights,
    kind: StudyGraph,
    batch: usize,
    views: usize,
) -> Result<Built> {
    let s = StudyNet { cfg, batch, views };
    let (t, width) = (cfg.tokens(), cfg.width);
    let bv = batch * views;
    let mut n = Net::new("study", w);
    let tokens = n.b.input("tokens", &[bv, t, cfg.input()]);
    let mask = n.b.input("mask", &[batch, views * t]);
    let x0 = s.embed(&mut n, tokens)?;
    let outputs = match kind {
        StudyGraph::Single | StudyGraph::Logits => {
            let x = s.trunk(&mut n, x0, mask)?;
            let logits = s.head(&mut n, x)?;
            if kind == StudyGraph::Logits {
                vec![x, logits]
            } else {
                vec![s.loss(&mut n, logits)]
            }
        }
        StudyGraph::Unrolled(k) => {
            ensure!(k >= 1, "at least one pass");
            let mut z = s.trunk(&mut n, x0, mask)?;
            let one = n.constant("study.one", vec![1.0], &[1]);
            for _ in 1..k {
                let a = s.fuse(&mut n, x0, z, one)?;
                z = s.trunk(&mut n, a, mask)?;
            }
            let logits = s.head(&mut n, z)?;
            vec![s.loss(&mut n, logits)]
        }
        StudyGraph::Detached | StudyGraph::Step => {
            let z = n.b.input("z", &[bv, t, width]);
            let gate = n.b.input("gate", &[1]);
            let a = s.fuse(&mut n, x0, z, gate)?;
            let z = s.trunk(&mut n, a, mask)?;
            let logits = s.head(&mut n, z)?;
            if kind == StudyGraph::Step {
                vec![z, logits]
            } else {
                vec![s.loss(&mut n, logits)]
            }
        }
    };
    n.finish(outputs)
}

/// Training settings for the study (App. H: AdamW, cosine, 5e-4 single pass,
/// 1e-3 looped).
#[derive(Debug, Clone, Copy)]
pub struct StudyTrainOptions {
    /// Steps.
    pub steps: usize,
    /// Peak learning rate.
    pub lr: f32,
    /// Warmup steps.
    pub warmup: usize,
    /// Rings per step.
    pub batch: usize,
    /// Views per ring at most (padding size).
    pub max_views: usize,
    /// Fewest views per ring.
    pub min_views: usize,
    /// Passes drawn from `1..=k_max` per step (looped models only).
    pub k_max: usize,
    /// Random-depth detached steps instead of full unrolling.
    pub detached: bool,
    /// Gradient-norm clip (`None` = off).
    pub clip: Option<f32>,
    /// Seed.
    pub seed: u64,
    /// Backend.
    pub device: Device,
}

impl Default for StudyTrainOptions {
    fn default() -> Self {
        Self {
            steps: 100_000,
            lr: 5e-4,
            warmup: 1000,
            batch: 16,
            max_views: 65,
            min_views: 3,
            k_max: 8,
            detached: false,
            clip: Some(1.0),
            seed: 0,
            device: Device::Cpu,
        }
    }
}

/// A study model being trained or evaluated.
pub struct Study {
    /// Sizes.
    pub cfg: StudyConfig,
    /// Initial tensors (names of the graphs' parameters come from these).
    pub init: Weights,
    /// Current trainable parameters by builder name.
    pub params: BTreeMap<String, Vec<f32>>,
    /// Whether the model has the looped fusion.
    pub looped: bool,
    group: Icosahedral,
}

impl Study {
    /// A fresh single-pass model.
    pub fn new(cfg: StudyConfig, seed: u64) -> Self {
        Self {
            cfg,
            init: init_weights(&cfg, seed, false),
            params: BTreeMap::new(),
            looped: false,
            group: Icosahedral::new(),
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

    /// Load parameters written by [`Self::save`](crate::study::Study::save).
    pub fn load_params(&mut self, path: &std::path::Path) -> Result<()> {
        let w = Weights::open(path)?;
        for name in w.names() {
            self.params.insert(name.to_string(), w.get(name)?.0.clone());
        }
        Ok(())
    }

    /// LoopMap's recipe on this model: add the zero-initialized fusion,
    /// keeping every trained weight.
    pub fn loop_passes(&self, seed: u64) -> Self {
        Self {
            cfg: self.cfg,
            init: init_weights(&self.cfg, seed, true),
            params: self.params.clone(),
            looped: true,
            group: self.group.clone(),
        }
    }

    fn compile(
        &self,
        kind: StudyGraph,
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

    fn trainer(&self, kind: StudyGraph, o: &StudyTrainOptions) -> Result<Trainer<'static>> {
        let built = build(&self.cfg, &self.init, kind, o.batch, o.max_views)?;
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
            .weight_decay(0.01)
            .warmup(o.warmup)
            .cosine(0.0);
        if let Some(c) = o.clip {
            cfg = cfg.clip(c);
        }
        Trainer::new(built.graph, &wrt, &params, o.steps.max(1), None, &cfg)
    }

    /// Train for `o.steps` steps on rings of `o.min_views..=o.max_views`
    /// views with overlaps 1–4; `log` sees `(step, k, loss)`.
    pub fn train(
        &mut self,
        o: &StudyTrainOptions,
        mut log: impl FnMut(usize, usize, f32),
    ) -> Result<()> {
        let mut rng = Rng::new(o.seed);
        let mut banks: HashMap<StudyGraph, Trainer<'static>> = HashMap::new();
        let mut active: Option<StudyGraph> = None;
        let mut history: Option<CompiledGraph> = None;
        let overlaps = [1, 2, 3, 4];
        for step in 0..o.steps {
            let rings = sample_rings(
                &mut rng,
                &self.group,
                &self.cfg,
                o.batch,
                o.max_views,
                (o.min_views, o.max_views),
                &overlaps,
            );
            let k = if self.looped { rng.int(1, o.k_max) } else { 1 };
            let kind = match (self.looped, o.detached) {
                (false, _) => StudyGraph::Single,
                (true, false) => StudyGraph::Unrolled(k),
                (true, true) => StudyGraph::Detached,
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
            let sup: f32 = rings.supervised.iter().sum();
            let mut inputs: Vec<(String, Vec<f32>)> = vec![
                ("tokens".into(), rings.tokens.clone()),
                ("mask".into(), rings.mask.clone()),
                ("labels".into(), rings.labels.clone()),
                ("supervised".into(), rings.supervised.clone()),
                ("supervised_inv".into(), vec![1.0 / sup.max(1.0)]),
            ];
            if kind == StudyGraph::Detached {
                // k − 1 forward passes with the current weights.
                if history.is_none() {
                    history =
                        Some(self.compile(StudyGraph::Step, o.batch, o.max_views, o.device)?);
                }
                let h = history.as_mut().expect("compiled");
                for (n, v) in &self.params {
                    h.set_param(n, v);
                }
                let len = o.batch * o.max_views * self.cfg.tokens() * self.cfg.width;
                let mut z = vec![0.0f32; len];
                for pass in 0..k - 1 {
                    let gate = [if pass == 0 { 0.0 } else { 1.0 }];
                    let out = h.run(&[
                        ("tokens", &rings.tokens),
                        ("mask", &rings.mask),
                        ("z", &z),
                        ("gate", &gate),
                    ]);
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

    /// Per-hop accuracy after each of `passes` passes on `rings` evaluation
    /// rings of `views` views and overlap `w`: `acc[pass][hop]`.
    pub fn evaluate(
        &self,
        views: usize,
        w: usize,
        rings: usize,
        passes: usize,
        seed: u64,
        device: Device,
    ) -> Result<Vec<Vec<f32>>> {
        let batch = 16.min(rings);
        let kind = if self.looped {
            StudyGraph::Step
        } else {
            StudyGraph::Logits
        };
        let mut graph = self.compile(kind, batch, views, device)?;
        let max_hop = (views / 2).div_ceil(w);
        let mut hits = vec![vec![0usize; max_hop + 1]; passes];
        let mut count = vec![0usize; max_hop + 1];
        let mut rng = Rng::new(seed);
        let mut done = 0;
        while done < rings {
            let r = sample_rings(
                &mut rng,
                &self.group,
                &self.cfg,
                batch,
                views,
                (views, views),
                &[w],
            );
            let len = batch * views * self.cfg.tokens() * self.cfg.width;
            let mut z = vec![0.0f32; len];
            for slot in 0..batch * views {
                if let Some(h) = r.hops[slot] {
                    count[h] += 1;
                }
            }
            for (pass, row) in hits.iter_mut().enumerate() {
                let gate = [if pass == 0 { 0.0 } else { 1.0 }];
                let out = if self.looped {
                    graph.run(&[
                        ("tokens", &r.tokens),
                        ("mask", &r.mask),
                        ("z", &z),
                        ("gate", &gate),
                    ])
                } else {
                    graph.run(&[("tokens", &r.tokens), ("mask", &r.mask)])
                };
                let mut out = out.into_iter();
                z = out.next().expect("state");
                let logits = out.next().expect("logits");
                for slot in 0..batch * views {
                    let Some(h) = r.hops[slot] else { continue };
                    let l = &logits[slot * GROUP..(slot + 1) * GROUP];
                    let arg = (0..GROUP)
                        .max_by(|&a, &b| l[a].total_cmp(&l[b]))
                        .expect("60 classes");
                    if arg == r.target[slot] {
                        row[h] += 1;
                    }
                }
                if !self.looped {
                    break;
                }
            }
            done += batch;
        }
        Ok(hits
            .iter()
            .map(|row| {
                row.iter()
                    .zip(&count)
                    .map(|(&h, &c)| if c == 0 { 0.0 } else { h as f32 / c as f32 })
                    .collect()
            })
            .collect())
    }

    /// The largest `r` with every hop `1..=r` posed correctly in at least
    /// `threshold` of the views at that hop.
    pub fn radius(acc: &[f32], threshold: f32) -> usize {
        acc.iter().skip(1).take_while(|&&a| a >= threshold).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn icosahedral_group_closes() {
        let g = Icosahedral::new();
        assert_eq!(g.mats.len(), 60);
        for a in 0..GROUP {
            assert_eq!(g.mul[a * GROUP + g.inv[a]], 0);
            assert_eq!(g.relative(a, a), 0);
        }
    }

    #[test]
    fn landmarks_chain_to_the_reference() {
        let g = Icosahedral::new();
        let cfg = StudyConfig::default();
        let mut rng = Rng::new(1);
        let r = sample_rings(&mut rng, &g, &cfg, 2, 9, (9, 9), &[1]);
        assert_eq!(r.hops[4], Some(4));
        assert_eq!(r.hops[5], Some(4));
        assert!(r.supervised[0] == 0.0 && r.supervised[1] == 1.0);
    }
}
