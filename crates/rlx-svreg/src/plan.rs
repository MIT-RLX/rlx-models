//! Cross-entropy-method model-predictive control in latent space
//! (Section 5.1, Appendix C.3): sample action sequences, roll the predictor,
//! score by latent distance to the goal, refit a Gaussian to the elites,
//! execute the first action, replan.

use rlx_tensor::Func;

use crate::model::{WorldModel, predictor_graph};
use crate::rng::Rng;

/// CEM settings.
#[derive(Clone, Copy, Debug)]
pub struct CemOptions {
    pub samples: usize,
    pub elites: usize,
    pub iters: usize,
    pub horizon: usize,
    /// Actions are clamped to `[-bound, bound]`.
    pub bound: f32,
    pub init_std: f32,
}

impl Default for CemOptions {
    /// Table 6's maze/Reacher setting.
    fn default() -> Self {
        Self {
            samples: 200,
            elites: 30,
            iters: 30,
            horizon: 10,
            bound: 1.0,
            init_std: 1.0,
        }
    }
}

/// A CEM planner holding a predictor compiled for `samples` rows.
pub struct Cem {
    opts: CemOptions,
    model: WorldModel,
    predictor: Func,
}

impl Cem {
    pub fn new(model: &WorldModel, opts: CemOptions) -> Self {
        assert!(model.cfg.act_dim > 0, "planning needs actions");
        assert!(opts.elites > 0 && opts.elites <= opts.samples);
        let mut predictor = predictor_graph(&model.cfg, opts.samples);
        let names = predictor.param_names();
        for (n, v) in &model.params {
            if names.iter().any(|x| x == n) {
                predictor = predictor.with_param(n.clone(), v.clone());
            }
        }
        Self {
            opts,
            model: model.clone(),
            predictor,
        }
    }

    /// Plan from latent `z` toward latent `goal`; returns the action sequence
    /// mean `[horizon, act_dim]` (execute its first row). With a history
    /// predictor, the history is `z` repeated and zero past actions — use
    /// [`Cem::plan_from`] inside a control loop.
    pub fn plan(&self, z: &[f32], goal: &[f32], rng: &mut Rng) -> Vec<f32> {
        let h = self.model.cfg.history;
        let zs: Vec<f32> = (0..h).flat_map(|_| z.iter().copied()).collect();
        let past = vec![0f32; (h - 1) * self.model.cfg.act_dim];
        self.plan_from(&zs, &past, goal, rng)
    }

    /// Plan from the last `history` latents `z_hist [history·latent]` and the
    /// `history − 1` actions between them `past [(history−1)·act_dim]`
    /// (oldest first).
    ///
    /// Cost: `Σ_t (t + 1) ‖ẑ_t − goal‖²` — later steps weigh more, so the
    /// plan prefers reaching the goal over passing near it.
    pub fn plan_from(&self, z_hist: &[f32], past: &[f32], goal: &[f32], rng: &mut Rng) -> Vec<f32> {
        let CemOptions {
            samples,
            elites,
            iters,
            horizon,
            bound,
            init_std,
        } = self.opts;
        let (r, m, h) = (
            self.model.cfg.latent,
            self.model.cfg.act_dim,
            self.model.cfg.history,
        );
        assert_eq!(z_hist.len(), h * r, "z_hist is not [history·latent]");
        assert_eq!(past.len(), (h - 1) * m, "past is not [(history−1)·act_dim]");
        let mut mean = vec![0f32; horizon * m];
        let mut std = vec![init_std; horizon * m];
        for _ in 0..iters {
            // seqs[s][t*m + j]
            let seqs: Vec<Vec<f32>> = (0..samples)
                .map(|_| {
                    (0..horizon * m)
                        .map(|i| (mean[i] + std[i] * rng.normal() as f32).clamp(-bound, bound))
                        .collect()
                })
                .collect();
            // Per-sample sliding windows of latents and actions.
            let mut zw: Vec<Vec<f32>> = vec![z_hist.to_vec(); samples];
            let mut aw: Vec<Vec<f32>> = vec![past.to_vec(); samples];
            let mut cost = vec![0f64; samples];
            for t in 0..horizon {
                let mut zin = Vec::with_capacity(samples * h * r);
                let mut ain = Vec::with_capacity(samples * h * m);
                for (s, seq) in seqs.iter().enumerate() {
                    zin.extend_from_slice(&zw[s]);
                    ain.extend_from_slice(&aw[s]);
                    ain.extend_from_slice(&seq[t * m..(t + 1) * m]);
                }
                let next = self
                    .predictor
                    .run_on(self.model.device, &[("z", &zin), ("act", &ain)])
                    .swap_remove(0);
                for (s, c) in cost.iter_mut().enumerate() {
                    let zn = &next[s * r..(s + 1) * r];
                    let d2: f64 = zn
                        .iter()
                        .zip(goal)
                        .map(|(a, b)| f64::from(a - b).powi(2))
                        .sum();
                    *c += (t + 1) as f64 * d2;
                    zw[s].drain(..r);
                    zw[s].extend_from_slice(zn);
                    if h > 1 {
                        aw[s].drain(..m);
                        aw[s].extend_from_slice(&seqs[s][t * m..(t + 1) * m]);
                    }
                }
            }
            let mut order: Vec<usize> = (0..samples).collect();
            order.sort_by(|&a, &b| cost[a].total_cmp(&cost[b]));
            for i in 0..horizon * m {
                let vals: Vec<f32> = order[..elites].iter().map(|&s| seqs[s][i]).collect();
                let mu = vals.iter().sum::<f32>() / elites as f32;
                let var = vals.iter().map(|v| (v - mu).powi(2)).sum::<f32>() / elites as f32;
                mean[i] = mu;
                std[i] = var.sqrt().max(1e-3);
            }
        }
        mean
    }
}
