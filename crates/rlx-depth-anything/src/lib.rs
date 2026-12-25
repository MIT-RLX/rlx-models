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

//! Depth Anything V1, V2 and V2 metric: monocular depth from one photo
//! (`DepthAnythingForDepthEstimation`, a DINOv2 encoder with a DPT decoder).
//!
//! Entry points: [`DepthAnything`] (load, predict), [`DepthAnythingConfig`] (what
//! `config.json` says), [`graph::build`] (the network), [`Preprocess`] (the image
//! processor).

pub mod cli;
pub mod config;
pub mod graph;
pub mod preprocess;
pub mod resize;
pub mod runner;

pub use config::{DepthAnythingConfig, DepthKind};
// the image type `predict` takes
pub use image;
pub use preprocess::{Preprocess, Resampler};
// what `build_from` takes
pub use rlx_depth_pro2::weights::Weights;
pub use runner::{Depth, DepthAnything, DepthAnythingBuilder};
