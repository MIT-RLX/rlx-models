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

//! Stable Diffusion XL: text to image and image to image.
//!
//! [`Sdxl`] runs the whole model from files in the diffusers layout or the single-file one.
//! The networks can also be used alone: [`text`], [`Unet`] and [`vae`].

mod checkpoint;
pub mod cli;
mod config;
mod graph;
mod lora;
mod model;
mod names;
mod pipeline;
mod scheduler;
pub mod text;
mod unet;
pub mod vae;
mod weights;

pub use checkpoint::Checkpoint;
pub use config::{UnetConfig, VaeConfig, clip_g, clip_l, text_config};
pub use model::{Encoder, Files, Model};
pub use names::{Naming, Stored, UnetShape};
pub use pipeline::{Guidance, Request, Sdxl, Sizes, condition, denoise, to_picture};
pub use rlx_clip::TextConfig;
pub use rlx_z_image::{Generator, Picture, picture_to_rgb};
pub use scheduler::{Prediction, Schedule, SchedulerConfig, Solver, Spacing};
pub use unet::{Condition, Unet, sinusoid};
pub use weights::{Hold, Part, Weights};
