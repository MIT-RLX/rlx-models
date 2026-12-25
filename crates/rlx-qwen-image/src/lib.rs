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
//! Qwen-Image 2.1: pictures from text and from other pictures, with transparency (7B diffusion
//! transformer), on RLX.
//!
//! ```no_run
//! use rlx_qwen_image::{Files, QwenImage, Request};
//! use rlx_runtime::Device;
//!
//! # fn main() -> anyhow::Result<()> {
//! let model = QwenImage::open(Files::in_dir("Qwen-Image-2.1-Turbo".as_ref()), Device::Cpu)?;
//! let request = Request {
//!     prompts: vec!["a red fox in the snow".into()],
//!     ..Request::default()
//! };
//! let pictures = model.generate(&request, &mut |line| eprintln!("{line}"))?;
//! assert_eq!(pictures[0].rgba.len(), 4 * 1024 * 1024);
//! # Ok(())
//! # }
//! ```

pub mod cli;
pub mod config;
mod pipeline;
mod prompt;
mod transformer;
mod vae;
mod vision;

pub use config::{Schedule, TransformerConfig, VaeConfig};
pub use pipeline::{Files, PIXELS, Picture, QwenImage, Request, denoise};
pub use prompt::PromptTokenizer;
pub use rlx_z_image::Generator;
pub use rlx_z_image::text_encoder::{Caption, Pictures, Prompt, TextEncoder};
pub use transformer::{Part, Prefix, Transformer};
pub use vae::Vae;
pub use vision::{Vision, VisionConfig};
