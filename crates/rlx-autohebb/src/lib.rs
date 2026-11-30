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

//! AutoHebb on RLX — self-modifying networks that learn inside an episode
//! through a neuromodulated 3-factor Hebbian rule (Levine, van Dijk & Kay,
//! [arXiv:2610.40757](https://arxiv.org/abs/2610.40757)).
//!
//! - [`task`] — transitive-inference episodes (fresh random items each time).
//! - [`graph`] — the unrolled episode graph: plastic MLP + control network +
//!   Hebbian updates, one graph per episode batch.
//! - [`train`] — the outer meta-learning loop (gradient through the inner
//!   Hebbian updates, Adam on the fixed weights).
//!
//! Inside an episode nothing is optimized: the plastic weights change only by
//! `P ← λP + η·m·post·preᵀ`, with `m` produced by the control network from the
//! hidden state and correct/incorrect feedback. Meta-training finds the fixed
//! weights that make that rule learn.

pub mod graph;
pub mod task;
pub mod train;

pub use graph::{AutoHebbConfig, GraphOutput, build_episode_graph};
pub use task::{TestPairs, TiTask};
pub use train::{EvalReport, MetaTrainOptions, MetaTrainer};
