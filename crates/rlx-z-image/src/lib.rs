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

//! Z-Image-Turbo text-to-image generation (6B diffusion transformer, 8 steps) on RLX.
//!
//! ```no_run
//! use rlx_runtime::Device;
//! use rlx_z_image::{Files, Request, ZImage};
//!
//! # fn main() -> anyhow::Result<()> {
//! let model = ZImage::open(Files::in_dir("Z-Image-Turbo".as_ref()), Device::Cpu)?;
//! let request = Request {
//!     prompts: vec!["a red fox in the snow".into()],
//!     ..Request::default()
//! };
//! let pictures = model.generate(&request, &mut |line| eprintln!("{line}"))?;
//! assert_eq!(pictures[0].rgb.len(), 3 * 1024 * 1024);
//! # Ok(())
//! # }
//! ```

#[doc(hidden)]
pub mod checkpoint;
pub mod cli;
pub mod config;
#[doc(hidden)]
pub mod graph;
mod pipeline;
mod prompt;
mod rng;
#[doc(hidden)]
pub mod text_encoder;
mod transformer;
mod vae;

pub use checkpoint::Checkpoint;
pub use config::{Shift, TextConfig, TransformerConfig};
pub use pipeline::{Files, Guidance, PIXELS, Picture, Request, ZImage, denoise, picture_to_rgb};
pub use prompt::{MAX_TOKENS, PromptTokenizer};
pub use rng::Generator;
pub use text_encoder::{Caption, TextEncoder};
pub use transformer::Transformer;
pub use vae::Vae;
