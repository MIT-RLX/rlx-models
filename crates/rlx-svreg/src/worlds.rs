//! Vector worlds for the paper's experiments without a simulator.
//!
//! - [`CircleWorld`] — Section 4 / Appendix B, geometry: a 2-D state rotating
//!   at frequency `ω`, observed through a random orthonormal map
//!   `U ∈ ℝ^{d×2}` plus Gaussian noise.
//! - [`ArmObjectWorld`] — Appendix B, content: an action-driven arm and an
//!   object that jumps to a random place when the arm touches it, competing
//!   for a latent smaller than their joint 4-D state.
//! - [`PointNav`] — a point agent in the unit box seen through place-cell
//!   features (a fixed nonlinear observation), for training an MLP encoder
//!   and planning with CEM ([`crate::plan`]). Not in the paper; it stands in
//!   for the PointMaze renders.

use crate::rng::Rng;
use crate::train::Trajectory;

/// One generated episode: the trajectory and its true states `[len, k]`.
#[derive(Clone, Debug)]
pub struct Episode {
    pub traj: Trajectory,
    pub states: Vec<f32>,
    pub state_dim: usize,
    /// Per-frame binary factor where the world has one (arm near the object
    /// in [`ArmObjectWorld`]); empty otherwise.
    pub contact: Vec<bool>,
}

/// `o = U s + σ n` for each state row.
fn observe_linear(u: &[f64], d: usize, k: usize, s: &[f64], sigma: f64, rng: &mut Rng) -> Vec<f32> {
    (0..d)
        .map(|i| {
            let clean: f64 = (0..k).map(|j| u[i * k + j] * s[j]).sum();
            (clean + sigma * rng.normal()) as f32
        })
        .collect()
}

/// Section 4: `s_{t+1} = R_ω s_t`, `o_t = U s_t + σ n_t`.
#[derive(Clone, Debug)]
pub struct CircleWorld {
    pub obs_dim: usize,
    pub omega: f64,
    pub sigma: f64,
    /// `[obs_dim, 2]` orthonormal columns.
    pub map: Vec<f64>,
}

impl CircleWorld {
    /// The paper's setting: `d = 32`, `σ = 0.3`.
    pub fn new(omega: f64, seed: u64) -> Self {
        Self::with(32, omega, 0.3, seed)
    }

    pub fn with(obs_dim: usize, omega: f64, sigma: f64, seed: u64) -> Self {
        let map = Rng::new(seed).orthonormal_columns(obs_dim, 2);
        Self {
            obs_dim,
            omega,
            sigma,
            map,
        }
    }

    /// An episode of `len` frames from a random phase on the unit circle.
    pub fn episode(&self, len: usize, rng: &mut Rng) -> Episode {
        let theta0 = rng.range(0.0, std::f64::consts::TAU);
        let (mut obs, mut states) = (Vec::new(), Vec::new());
        for t in 0..len {
            let th = theta0 + self.omega * t as f64;
            let s = [th.cos(), th.sin()];
            obs.extend(observe_linear(
                &self.map,
                self.obs_dim,
                2,
                &s,
                self.sigma,
                rng,
            ));
            states.extend(s.iter().map(|v| *v as f32));
        }
        Episode {
            traj: Trajectory {
                obs,
                act: Vec::new(),
                obs_dim: self.obs_dim,
                act_dim: 0,
            },
            states,
            state_dim: 2,
            contact: Vec::new(),
        }
    }
}

/// Appendix B content experiment: arm `(x, y)` moved by the action, object
/// `(x, y)` that jumps to a uniform random position whenever the arm comes
/// within `contact_radius`, and `distractors` independent 2-D AR(1)
/// processes (persistence 0.95, unit-scale) that no action controls. State
/// `[arm, object, distractors…]`, observed linearly with noise.
#[derive(Clone, Debug)]
pub struct ArmObjectWorld {
    pub obs_dim: usize,
    pub sigma: f64,
    pub step: f64,
    pub contact_radius: f64,
    pub distractors: usize,
    /// `[obs_dim, 4 + 2·distractors]` orthonormal columns.
    pub map: Vec<f64>,
}

impl ArmObjectWorld {
    pub fn new(seed: u64) -> Self {
        Self::with_distractors(seed, 0)
    }

    pub fn with_distractors(seed: u64, distractors: usize) -> Self {
        let obs_dim = 32;
        Self {
            obs_dim,
            sigma: 0.1,
            step: 0.2,
            contact_radius: 0.3,
            distractors,
            map: Rng::new(seed).orthonormal_columns(obs_dim, 4 + 2 * distractors),
        }
    }

    pub fn state_dim(&self) -> usize {
        4 + 2 * self.distractors
    }

    /// `len` frames of uniform-random actions in `[-1, 1]²`. `contact[t]`
    /// marks frames with the arm within `1.5 · contact_radius` of the object
    /// (a touch itself makes the object jump at once, so it is never on a
    /// frame).
    pub fn episode(&self, len: usize, rng: &mut Rng) -> Episode {
        const PHI: f64 = 0.95;
        let k = self.state_dim();
        let mut arm = [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)];
        let mut obj = [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)];
        let mut dis: Vec<f64> = (0..2 * self.distractors)
            .map(|_| 0.6 * rng.normal())
            .collect();
        let (mut obs, mut act, mut states, mut contact) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for t in 0..len {
            let mut s = vec![arm[0], arm[1], obj[0], obj[1]];
            s.extend(&dis);
            obs.extend(observe_linear(
                &self.map,
                self.obs_dim,
                k,
                &s,
                self.sigma,
                rng,
            ));
            states.extend(s.iter().map(|v| *v as f32));
            let d = ((arm[0] - obj[0]).powi(2) + (arm[1] - obj[1]).powi(2)).sqrt();
            contact.push(d < 1.5 * self.contact_radius);
            if t + 1 == len {
                break;
            }
            let a = [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)];
            act.extend(a.iter().map(|v| *v as f32));
            for j in 0..2 {
                arm[j] = (arm[j] + self.step * a[j]).clamp(-1.0, 1.0);
            }
            if ((arm[0] - obj[0]).powi(2) + (arm[1] - obj[1]).powi(2)).sqrt() < self.contact_radius
            {
                obj = [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)];
            }
            for v in &mut dis {
                *v = PHI * *v + 0.6 * (1.0 - PHI * PHI).sqrt() * rng.normal();
            }
        }
        Episode {
            traj: Trajectory {
                obs,
                act,
                obs_dim: self.obs_dim,
                act_dim: 2,
            },
            states,
            state_dim: k,
            contact,
        }
    }
}

/// Content and geometry of a model on the arm/object world.
#[derive(Clone, Copy, Debug)]
pub struct ArmObjectScores {
    /// Held-out R² of a ridge readout of the object position.
    pub object_r2: f64,
    /// Spearman correlation of latent and arm distances.
    pub arm_rho: f64,
    /// Held-out AUC of a linear readout of arm-near-object.
    pub contact_auc: f64,
}

impl ArmObjectWorld {
    /// `episodes` short episodes of `len` frames concatenated (actions
    /// dropped) — readout sets in which the object position varies.
    pub fn held_out(&self, episodes: usize, len: usize, rng: &mut Rng) -> Episode {
        let mut out = Episode {
            traj: Trajectory {
                obs: Vec::new(),
                act: Vec::new(),
                obs_dim: self.obs_dim,
                act_dim: 0,
            },
            states: Vec::new(),
            state_dim: self.state_dim(),
            contact: Vec::new(),
        };
        for _ in 0..episodes {
            let ep = self.episode(len, rng);
            out.traj.obs.extend(ep.traj.obs);
            out.states.extend(ep.states);
            out.contact.extend(ep.contact);
        }
        out
    }

    /// Score `model`: readouts fit on `fit`, scored on `eval`.
    pub fn score(
        &self,
        model: &crate::WorldModel,
        fit: &Episode,
        eval: &Episode,
        seed: u64,
    ) -> ArmObjectScores {
        use crate::metrics::{Rows, distance_rank_correlation, readout_auc, ridge_r2};
        let r = model.cfg.latent;
        let k = self.state_dim();
        let cols = |e: &Episode, from: usize| -> Vec<f32> {
            e.states
                .chunks(k)
                .flat_map(|s| [s[from], s[from + 1]])
                .collect()
        };
        let (zf, ze) = (model.encode(&fit.traj.obs), model.encode(&eval.traj.obs));
        let object_r2 = ridge_r2(
            Rows::new(&zf, r),
            Rows::new(&cols(fit, 2), 2),
            Rows::new(&ze, r),
            Rows::new(&cols(eval, 2), 2),
            1.0,
        );
        let arm = cols(eval, 0);
        let arm_rho = distance_rank_correlation(
            Rows::new(&ze, r),
            Rows::new(&arm, 2),
            20_000,
            &mut Rng::new(seed.wrapping_add(77)),
        );
        let contact_auc = readout_auc(
            Rows::new(&zf, r),
            &fit.contact,
            Rows::new(&ze, r),
            &eval.contact,
            1.0,
        );
        ArmObjectScores {
            object_r2,
            arm_rho,
            contact_auc,
        }
    }
}

/// A point in `[-1, 1]²`, `p ← clamp(p + step · a)`, observed through
/// `cells` Gaussian place-cell responses `exp(−‖p − c_i‖² / 2w²)` plus noise.
#[derive(Clone, Debug)]
pub struct PointNav {
    pub centres: Vec<[f64; 2]>,
    pub width: f64,
    pub sigma: f64,
    pub step: f64,
}

impl PointNav {
    pub fn new(cells: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        Self {
            centres: (0..cells)
                .map(|_| [rng.range(-1.1, 1.1), rng.range(-1.1, 1.1)])
                .collect(),
            width: 0.35,
            sigma: 0.02,
            step: 0.08,
        }
    }

    pub fn obs_dim(&self) -> usize {
        self.centres.len()
    }

    /// Observation of position `p`.
    pub fn observe(&self, p: [f64; 2], rng: &mut Rng) -> Vec<f32> {
        let w2 = 2.0 * self.width * self.width;
        self.centres
            .iter()
            .map(|c| {
                let d2 = (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2);
                ((-d2 / w2).exp() + self.sigma * rng.normal()) as f32
            })
            .collect()
    }

    pub fn advance(&self, p: [f64; 2], a: [f64; 2]) -> [f64; 2] {
        let a = [a[0].clamp(-1.0, 1.0), a[1].clamp(-1.0, 1.0)];
        [
            (p[0] + self.step * a[0]).clamp(-1.0, 1.0),
            (p[1] + self.step * a[1]).clamp(-1.0, 1.0),
        ]
    }

    /// Exploration with uniform-random actions, each held for `hold` steps.
    pub fn episode(&self, len: usize, hold: usize, rng: &mut Rng) -> Episode {
        let mut p = [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)];
        let mut a = [0.0, 0.0];
        let (mut obs, mut act, mut states) = (Vec::new(), Vec::new(), Vec::new());
        for t in 0..len {
            obs.extend(self.observe(p, rng));
            states.extend([p[0] as f32, p[1] as f32]);
            if t + 1 == len {
                break;
            }
            if t.is_multiple_of(hold.max(1)) {
                a = [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)];
            }
            act.extend([a[0] as f32, a[1] as f32]);
            p = self.advance(p, a);
        }
        Episode {
            traj: Trajectory {
                obs,
                act,
                obs_dim: self.obs_dim(),
                act_dim: 2,
            },
            states,
            state_dim: 2,
            contact: Vec::new(),
        }
    }
}
