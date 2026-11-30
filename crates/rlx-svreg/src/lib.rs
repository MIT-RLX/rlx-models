//! SVReg and Slow SVReg — JEPA world models from Ren, Wang, Hoang, Kuang and
//! LeCun, *The Content–Geometry Tradeoff in World Models: When JEPA Learns
//! Latent Maps* (Agentic Learning AI Lab, AGL-TR-2026-04,
//! doi:10.5281/zenodo.24356797).
//!
//! A latent world model used for planning needs **geometry** (latent
//! distance tracks progress, smooth motion gives a smooth latent path) and
//! **content** (task factors stay decodable). Training with a stop-gradient
//! target keeps content but gives jagged paths; training without it under
//! **SVReg** — a one-sided floor on the latent's standard deviation along
//! random directions — gives smooth latent maps but can drop slow,
//! hard-to-predict factors. **Slow SVReg** adds slow channels (a
//! variance-normalized slowness term on a fixed slice of the latent) and a
//! gated residual predictor `ẑ_{t+1} = z_t + c ⊙ f(z_t, a_t)`, which keep
//! those factors.
//!
//! | Module | Contents |
//! |--------|----------|
//! | [`loss`] | SVReg (Eq. 1), element-wise floor, VICReg, slowness (Eq. 2), curvature (Eq. 6); f64 references |
//! | [`model`] | [`Objective`] (SG, SG + SVReg, SG + straightening, SVReg, Slow SVReg, VICReg, any ablation), graphs, [`WorldModel`] |
//! | [`train`](mod@train) | [`train()`](fn@train): window sampling, fresh slices per step, Adam (encoder) + AdamW (predictor), or Muon / Lion per part |
//! | [`metrics`] | ridge readout R², jaggedness (Eq. 4), participation ratio (Eq. 5), Spearman distance correlation, PCA |
//! | [`worlds`] | the circle (Sec. 4) and arm/object (App. B) linear worlds, a place-cell point-navigation world |
//! | [`maze`] | walled mazes, geodesic distance, place-cell / top-down image / first-person raycast views |
//! | [`plan`] | CEM model-predictive control in latent space |
//!
//! ```no_run
//! use rlx_svreg::{CircleWorld, Net, Objective, Rng, TrainOptions, WorldModelConfig, train};
//!
//! let world = CircleWorld::new(0.1, 7);
//! let ep = world.episode(500, &mut Rng::new(1));
//! let cfg = WorldModelConfig {
//!     obs_dim: 32,
//!     act_dim: 0,
//!     latent: 4,
//!     encoder: Net::Linear,
//!     predictor: Net::Linear,
//!     objective: Objective::slow_svreg(10.0, 1),
//!     head: None,
//!     history: 1,
//!     anchor: 0,
//!     anchor_residual: false,
//!     hard_whiten: false,
//! };
//! let trained = train(&cfg, &[ep.traj], &TrainOptions::default()).unwrap();
//! let z = trained.model.encode(&world.episode(200, &mut Rng::new(2)).traj.obs);
//! ```

pub mod loss;
pub mod maze;
pub mod metrics;
pub mod model;
pub mod plan;
pub mod rng;
pub mod train;
pub mod worlds;

pub use maze::{Agent, Geodesic, Maze, MazeWorld, Pose, View};
pub use model::{Net, Objective, Regularizer, Slowness, Target, WorldModel, WorldModelConfig};
pub use plan::{Cem, CemOptions};
pub use rng::Rng;
pub use train::{TrainOptions, Trained, Trajectory, par_map, train, train_with};
pub use worlds::{ArmObjectScores, ArmObjectWorld, CircleWorld, Episode, PointNav};
