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

//! Meta-training: the outer loop.
//!
//! Each step samples a training-phase length, a batch of fresh episodes of
//! that length, runs the unrolled episode graph (the inner loop, where only
//! the Hebbian updates learn), and takes one Adam step on the fixed
//! parameters using the gradient through every update. As in the paper
//! (App. E), lengths vary across steps, gradients are clipped elementwise to
//! `[−clip, clip]`, and Adam uses `eps = 1e-6`.

use std::collections::BTreeMap;

use rlx_optim::{Adam, Optimizer};
use rlx_runtime::{CompiledGraph, Device, Session};

use crate::graph::{
    AutoHebbConfig, FEED_X, FEED_Y, GraphOutput, ParamSpec, build_episode_graph, init_params,
    param_specs,
};
use crate::task::{EpisodeBatch, Rng, TestPairs, TiTask};

/// Outer-loop settings.
#[derive(Debug, Clone)]
pub struct MetaTrainOptions {
    /// Episodes per outer step.
    pub batch: usize,
    pub lr: f32,
    /// Elementwise gradient clip.
    pub clip: f32,
    /// Training-phase lengths to sample from, one per step (the paper samples
    /// 20–100 trials).
    pub train_lengths: Vec<usize>,
    pub seed: u64,
}

impl Default for MetaTrainOptions {
    fn default() -> Self {
        Self {
            batch: 32,
            lr: 1e-3,
            clip: 2.0,
            train_lengths: vec![20, 40, 60, 80, 100],
            seed: 0,
        }
    }
}

/// Zero-shot accuracy from [`MetaTrainer::evaluate`].
#[derive(Debug, Clone, Copy)]
pub struct EvalReport {
    /// Accuracy on critical test pairs (non-adjacent, no end items).
    pub critical: f32,
    /// Accuracy on the last training trial (an adjacent pair, answered
    /// before that trial's own update).
    pub train: f32,
}

pub struct MetaTrainer {
    pub cfg: AutoHebbConfig,
    /// Task shape; `n_train` is overridden per step / per evaluation.
    pub task: TiTask,
    pub opts: MetaTrainOptions,
    device: Device,
    specs: Vec<ParamSpec>,
    params: Vec<Vec<f32>>,
    grad_graphs: BTreeMap<usize, CompiledGraph>,
    eval_graphs: BTreeMap<usize, CompiledGraph>,
    opt: Adam,
    rng: Rng,
}

impl MetaTrainer {
    pub fn new(cfg: AutoHebbConfig, task: TiTask, opts: MetaTrainOptions, device: Device) -> Self {
        assert!(!opts.train_lengths.is_empty());
        let mut rng = Rng::new(opts.seed);
        let specs = param_specs(&cfg, &task);
        let params = init_params(&cfg, &task, &mut rng);
        let opt = Adam::new(opts.lr).with_eps(1e-6);
        Self {
            cfg,
            task,
            opts,
            device,
            specs,
            params,
            grad_graphs: BTreeMap::new(),
            eval_graphs: BTreeMap::new(),
            opt,
            rng,
        }
    }

    pub fn params(&self) -> &[Vec<f32>] {
        &self.params
    }

    pub fn param_specs(&self) -> &[ParamSpec] {
        &self.specs
    }

    pub fn set_params(&mut self, params: Vec<Vec<f32>>) {
        assert_eq!(params.len(), self.specs.len());
        self.params = params;
    }

    fn task_with(&self, n_train: usize) -> TiTask {
        TiTask {
            n_train,
            ..self.task
        }
    }

    fn grad_graph_for(&mut self, specs: &[ParamSpec], n_train: usize) -> &mut CompiledGraph {
        let (cfg, task, bsz, device) = (
            self.cfg,
            self.task_with(n_train),
            self.opts.batch,
            self.device,
        );
        self.grad_graphs.entry(n_train).or_insert_with(|| {
            let fwd = build_episode_graph(&cfg, &task, bsz, GraphOutput::Loss);
            let wrt: Vec<_> = specs
                .iter()
                .map(|s| fwd.input_id(&s.name).expect("param input"))
                .collect();
            let bwd = rlx_autodiff::grad_with_loss(&fwd, &wrt);
            Session::new(device).compile(bwd)
        })
    }

    fn eval_graph(&mut self, n_train: usize) -> &mut CompiledGraph {
        let (cfg, task, bsz, device) = (
            self.cfg,
            self.task_with(n_train),
            self.opts.batch,
            self.device,
        );
        self.eval_graphs.entry(n_train).or_insert_with(|| {
            let g = build_episode_graph(&cfg, &task, bsz, GraphOutput::Logits);
            Session::new(device).compile(g)
        })
    }

    /// Loss and gradients for one episode batch (gradients in
    /// [`param_specs`] order). `ep` must come from a task with `n_train`.
    pub fn loss_and_grads(&mut self, n_train: usize, ep: &EpisodeBatch) -> (f32, Vec<Vec<f32>>) {
        let params = std::mem::take(&mut self.params);
        let specs = std::mem::take(&mut self.specs);
        let seed = [1.0f32];
        let mut outs = {
            let mut f = feeds(&specs, &params, ep);
            f.push(("d_output", &seed));
            self.grad_graph_for(&specs, n_train).run(&f)
        };
        self.specs = specs;
        self.params = params;
        let grads = outs.split_off(1);
        (outs[0][0], grads)
    }

    /// Per-trial logits `[n_trials, batch]` for one episode batch.
    pub fn logits(&mut self, n_train: usize, ep: &EpisodeBatch) -> Vec<f32> {
        let params = std::mem::take(&mut self.params);
        let specs = std::mem::take(&mut self.specs);
        let out = {
            let f = feeds(&specs, &params, ep);
            self.eval_graph(n_train).run(&f).remove(0)
        };
        self.specs = specs;
        self.params = params;
        out
    }

    /// Mean loss of one episode batch (no gradients).
    pub fn loss(&mut self, n_train: usize, ep: &EpisodeBatch) -> f32 {
        let logits = self.logits(n_train, ep);
        logits
            .iter()
            .zip(&ep.y)
            .map(|(&z, &y)| softplus(z) - y * z)
            .sum::<f32>()
            / logits.len() as f32
    }

    /// One outer step; returns the batch loss before the update.
    pub fn step(&mut self) -> f32 {
        let lens = &self.opts.train_lengths;
        let n_train = lens[self.rng.below(lens.len())];
        let ep = self
            .task_with(n_train)
            .sample(&mut self.rng, self.opts.batch, TestPairs::Mixed);
        let (loss, mut grads) = self.loss_and_grads(n_train, &ep);
        let clip = self.opts.clip;
        for ((s, p), g) in self.specs.iter().zip(&mut self.params).zip(&mut grads) {
            for v in g.iter_mut() {
                *v = v.clamp(-clip, clip);
            }
            self.opt.step(&s.name, &s.shape, p, g);
        }
        self.opt.end_iteration();
        loss
    }

    /// Zero-shot accuracy after `n_train` training trials, over `n_batches`
    /// fresh batches whose test trials are all critical pairs.
    pub fn evaluate(&mut self, n_train: usize, n_batches: usize, seed: u64) -> EvalReport {
        let mut rng = Rng::new(seed);
        let task = self.task_with(n_train);
        let bsz = self.opts.batch;
        let (mut crit, mut crit_n, mut train, mut train_n) = (0usize, 0usize, 0usize, 0usize);
        for _ in 0..n_batches {
            let ep = task.sample(&mut rng, bsz, TestPairs::Critical);
            let logits = self.logits(n_train, &ep);
            for trial in 0..task.n_trials() {
                for b in 0..bsz {
                    let i = trial * bsz + b;
                    let correct = (logits[i] > 0.0) == (ep.y[i] > 0.5);
                    if trial >= n_train {
                        crit += correct as usize;
                        crit_n += 1;
                    } else if trial == n_train - 1 {
                        train += correct as usize;
                        train_n += 1;
                    }
                }
            }
        }
        EvalReport {
            critical: crit as f32 / crit_n as f32,
            train: train as f32 / train_n as f32,
        }
    }
}

fn feeds<'a>(
    specs: &'a [ParamSpec],
    params: &'a [Vec<f32>],
    ep: &'a EpisodeBatch,
) -> Vec<(&'a str, &'a [f32])> {
    let mut feeds: Vec<(&str, &[f32])> = specs
        .iter()
        .zip(params)
        .map(|(s, v)| (s.name.as_str(), v.as_slice()))
        .collect();
    feeds.push((FEED_X, &ep.x));
    feeds.push((FEED_Y, &ep.y));
    feeds
}

fn softplus(z: f32) -> f32 {
    z.max(0.0) + (-z.abs()).exp().ln_1p()
}
