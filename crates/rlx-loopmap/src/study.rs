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

use anyhow::Result;
use rlx_runtime::Device;

use crate::looped::{Batch, LoopTrainOptions, LoopedSet, SetConfig};
use crate::synthetic::Rng;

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

    /// The generic looped set transformer of this study (`study.*` names).
    pub fn set_config(&self) -> SetConfig {
        SetConfig {
            width: self.width,
            heads: self.heads,
            layers: self.layers,
            tokens: self.tokens(),
            input: self.input(),
            classes: GROUP,
            prefix: "study".into(),
            ..Default::default()
        }
    }
}

/// Sample `batch` rings, each with a view count from `counts` and an overlap
/// `w` from `overlaps`, padded to `views`. A view's bucket is its hop
/// distance from the reference.
pub fn sample_rings(
    rng: &mut Rng,
    group: &Icosahedral,
    cfg: &StudyConfig,
    batch: usize,
    views: usize,
    counts: (usize, usize),
    overlaps: &[usize],
) -> Batch {
    let sc = cfg.set_config();
    let mut r = Batch::zeros(&sc, batch, views);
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
            // Camera token: a flag for reference / other.
            r.token_mut(&sc, slot, 0)[cfg.desc + 9 + usize::from(v != 0)] = 1.0;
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
                let tok = r.token_mut(&sc, slot, 1 + p);
                tok[..cfg.desc].copy_from_slice(desc);
                for (e, m) in group.mats[*g].iter().flatten().enumerate() {
                    tok[cfg.desc + e] = *m as f32;
                }
            }
            let ring = v.min(n - v);
            let cls = group.relative(rot[0], rot[v]);
            r.label(&sc, slot, cls, v != 0, Some(ring.div_ceil(w)));
        }
    }
    r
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

/// The study's model: a [`LoopedSet`] on rings.
pub struct Study {
    /// Sizes.
    pub cfg: StudyConfig,
    /// The looped set transformer.
    pub model: LoopedSet,
    group: Icosahedral,
}

impl Study {
    /// A fresh single-pass model.
    pub fn new(cfg: StudyConfig, seed: u64) -> Self {
        Self {
            cfg,
            model: LoopedSet::new(cfg.set_config(), seed),
            group: Icosahedral::new(),
        }
    }

    /// Write the trained parameters.
    pub fn save(&self, path: &std::path::Path) -> Result<()> {
        self.model.save(path)
    }

    /// Load parameters written by [`Self::save`](crate::study::Study::save).
    pub fn load_params(&mut self, path: &std::path::Path) -> Result<()> {
        self.model.load_params(path)
    }

    /// Whether the model has the looped fusion.
    pub fn looped(&self) -> bool {
        self.model.looped
    }

    /// LoopMap's recipe on this model: add the zero-initialized fusion,
    /// keeping every trained weight.
    pub fn loop_passes(&self, seed: u64) -> Self {
        Self {
            cfg: self.cfg,
            model: self.model.loop_passes(seed),
            group: self.group.clone(),
        }
    }

    /// Train for `o.steps` steps on rings of `o.min_views..=o.max_views`
    /// views with overlaps 1–4; `log` sees `(step, k, loss)`.
    pub fn train(
        &mut self,
        o: &StudyTrainOptions,
        log: impl FnMut(usize, usize, f32),
    ) -> Result<()> {
        let lo = LoopTrainOptions {
            steps: o.steps,
            lr: o.lr,
            warmup: o.warmup,
            batch: o.batch,
            views: o.max_views,
            k_max: o.k_max,
            detached: o.detached,
            clip: o.clip,
            weight_decay: 0.01,
            loss_over_passes: false,
            label_smoothing: 0.0,
            seed: o.seed,
            device: o.device,
        };
        let (group, cfg) = (&self.group, &self.cfg);
        self.model.train(
            &lo,
            |rng| {
                sample_rings(
                    rng,
                    group,
                    cfg,
                    o.batch,
                    o.max_views,
                    (o.min_views, o.max_views),
                    &[1, 2, 3, 4],
                )
            },
            log,
        )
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
        let max_hop = (views / 2).div_ceil(w);
        let (group, cfg) = (&self.group, &self.cfg);
        self.model.evaluate(
            |rng| sample_rings(rng, group, cfg, batch, views, (views, views), &[w]),
            rings.div_ceil(batch),
            max_hop + 1,
            passes,
            seed,
            device,
        )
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
        assert_eq!(r.bucket[4], Some(4));
        assert_eq!(r.bucket[5], Some(4));
        assert!(r.supervised[0] == 0.0 && r.supervised[1] == 1.0);
    }
}
