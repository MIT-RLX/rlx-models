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

//! Apple **Depth Pro 2** — metric monocular depth for photos and clips
//! ([apple/DepthPro2](https://huggingface.co/apple/DepthPro2)).
//!
//! - [`depth`] — the depth network: a timm DINOv3 trunk whose later blocks
//!   alternate per-frame and cross-frame attention, a reassemble stage, a DPT
//!   decoder and an inverse-depth head;
//! - [`fov`] — the shared focal-length estimator (`apple/DepthPro2-focal`);
//! - [`DepthPro2`] — both, behind `DepthPro2.infer`'s contract;
//! - [`stream`] — video, buffered (overlapping clips) or unbuffered (one
//!   frame at a time against a key–value cache).
//!
//! Weight names are the checkpoints' own (`encoder.blocks.*.attn.qkv`,
//! `decoder.fusions.*`, `trunk.*`, `head.*`); nothing is converted offline.

/// Command-line entry point (`rlx-depth-pro2`).
pub mod cli;
/// `config.json` and the backbone facts.
pub mod config;
/// The depth network graph.
pub mod depth;
/// The focal-length estimator graph and its host arithmetic.
pub mod fov;
/// Graph-building primitives over checkpoint names.
pub mod nn;
/// Normalization, replicate padding, cropping.
pub mod preprocess;
/// Photos / clips → depth.
pub mod runner;
/// Video: buffered and unbuffered streaming.
pub mod stream;
/// The timm DINOv3 trunk shared by both networks.
pub mod vit;
/// Host-resident checkpoint tensors.
pub mod weights;

pub use config::{DepthPro2Config, INPUT_MULTIPLE};
pub use runner::{DepthPro2, Prediction};
pub use stream::{DepthStream, FramePrediction, VideoMode};
pub use weights::Weights;
