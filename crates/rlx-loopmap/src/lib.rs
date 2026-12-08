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

//! **LoopMap** — structure-from-motion by looping a feedforward transformer
//! (Pan et al., Meta Reality Labs / CMU, 2026;
//! [facebookresearch/loopmap](https://github.com/facebookresearch/loopmap)).
//!
//! A pretrained VGGT-Ω is turned into a looped latent optimizer: the images
//! are encoded once into `x₀`, and every pass fuses the previous latent
//! state with `x₀` and runs the whole frame / global aggregator again, until
//! the latent change falls below a cutoff.
//!
//! - [`LoopMap`] — inference: encode, pass, adaptive stopping, decode;
//!   incremental ([`LoopMap::append_views`]) and merged
//!   ([`LoopMap::merge`]) states;
//! - [`train`] — random-depth detached post-training (Sec. 3.4) with the
//!   paper's reconstruction loss (App. A);
//! - [`study`] — the controlled ring study of Sec. 5.1 / App. H.
//!
//! Weight names are the released checkpoint's own (`image_encoder.*`,
//! `aggregator.*`, `token_fusion.*`, `camera_head.*`, `dense_head.*`).

/// Pose encodings → cameras and points.
pub mod camera;
/// `rlx-loopmap` command line.
pub mod cli;
/// `config.json` and fixed architecture facts.
pub mod config;
/// Real multi-view datasets → training samples.
pub mod dataset;
/// The modules as graph fragments.
pub mod graph;
/// LoopMap's recipe on a generic looped set transformer.
pub mod looped;
/// Layers over the checkpoint-named builder.
pub mod nn;
/// Image loading and resizing.
pub mod preprocess;
/// Inference: the loop and its state.
pub mod runner;
/// The controlled ring study (Sec. 5.1).
pub mod study;
/// Procedural multi-view scenes with exact geometry.
pub mod synthetic;
/// Random checkpoints under the released names (tests, experiments).
pub mod tiny;
/// Random-depth detached training.
pub mod train;

pub use config::LoopMapConfig;
pub use graph::{Geometry, Model};
pub use runner::{Decoded, LoopMap, LoopOutput, LoopState, Stopping};
