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

//! OpenCLIP ViT-H/14 (LAION-2B) image encoder, in the `transformers`
//! `CLIPVisionModelWithProjection` layout: the image encoder of
//! [`h94/IP-Adapter`](https://huggingface.co/h94/IP-Adapter) (`models/image_encoder`).
//!
//! Besides the projected image embedding it returns the hidden states of any
//! layers, which IP-Adapter "plus" models and feature probes read. A tower built
//! without the projection stops after the deepest layer asked for.
//!
//! Any checkpoint of that layout with `gelu` activation loads; the text tower is
//! not part of these files. For OpenCLIP's own file layout see `rlx-bioclip2`.
//!
//! Entry points: [`OpenClipVision`] (load, compile, encode), [`build_vision_flow`]
//! (graph), [`preprocess_rgb`] (Pillow-exact `CLIPImageProcessor`).

pub mod cli;
pub mod config;
pub mod flow;
pub mod preprocess;
pub mod runner;

pub use config::OpenClipVisionConfig;
pub use flow::{VisionOutputs, build_vision_flow};
pub use preprocess::{CLIP_MEAN, CLIP_STD, preprocess_rgb};
// the image type `encode` takes
pub use image;
pub use runner::{ImageEncoding, OpenClipVision, OpenClipVisionBuilder};
