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

//! MOSS-Image text-to-image generation on RLX.
//!
//! ```no_run
//! use rlx_moss_image::{Files, MossImage, Request};
//! use rlx_runtime::Device;
//!
//! # fn main() -> anyhow::Result<()> {
//! let model = MossImage::open(Files::in_dir("MOSS-Image-SFT".as_ref()), Device::Cpu)?;
//! let request = Request {
//!     prompts: vec!["a red fox in the snow".into()],
//!     ..Request::default()
//! };
//! let pictures = model.generate(&request, &mut |line| eprintln!("{line}"))?;
//! assert_eq!(pictures[0].rgb.len(), 3 * 1024 * 1024);
//! # Ok(())
//! # }
//! ```

pub mod cli;
mod config;
mod lora;
mod pipeline;
pub mod prompt;
mod text_encoder;
mod transformer;
mod vae;

pub use config::{Schedule, TransformerConfig};
pub use lora::Lora;
pub use pipeline::{
    Control, Files, Guidance, Maps, MossImage, PIXELS, Request, control_levels, denoise,
    reference_size,
};
pub use rlx_z_image::{Generator, Picture, PromptTokenizer, picture_to_rgb};
pub use text_encoder::{Caption, TextEncoder};
pub use transformer::{Denoiser, Latent, References, Step, Transformer};
pub use vae::Vae;
