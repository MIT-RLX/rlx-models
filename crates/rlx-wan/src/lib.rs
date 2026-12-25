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

//! Wan 2.1 and 2.2 text-to-video and image-to-video generation on RLX.
//!
//! ```no_run
//! use rlx_wan::{Options, Request, WanPaths, WanPipeline};
//! # fn main() -> anyhow::Result<()> {
//! let paths = WanPaths {
//!     transformer: "Wan2.1-T2V-1.3B-Q4_K_M.gguf".into(),
//!     text_encoder: "umt5-xxl-encoder-Q3_K_S.gguf".into(),
//!     vae: "wan_2.1_vae.safetensors".into(),
//!     ..WanPaths::default()
//! };
//! let pipe = WanPipeline::open(paths, Options::default())?;
//! let request = Request {
//!     prompt: "a red fox walking through snow".into(),
//!     frames: 33,
//!     ..Request::default()
//! };
//! let video = pipe.generate(&request, &mut |line| eprintln!("{line}"))?;
//! video.save_avi("fox.avi".as_ref())?;
//! # Ok(()) }
//! ```

pub mod cli;
pub mod config;
mod graph;
pub mod names;
pub mod output;
pub mod pipeline;
pub mod scheduler;
pub mod text;
pub mod transformer;
pub mod vae;
pub mod weights;

pub use config::{Preset, Task, TransformerConfig, VaeConfig};
pub use output::Video;
pub use pipeline::{Embeds, Latents, Options, Picture, Request, WanPaths, WanPipeline};
pub use scheduler::{Scheduler, Solver};
pub use transformer::{Geometry, WanTransformer};
pub use vae::WanVae;
