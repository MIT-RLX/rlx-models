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

//! Krea 2: pictures from text, and in the style of other pictures (12B diffusion transformer), on
//! RLX.
//!
//! ```no_run
//! use rlx_krea2::{Files, Krea2, Request};
//! use rlx_runtime::Device;
//!
//! # fn main() -> anyhow::Result<()> {
//! let model = Krea2::open(Files::in_dir("Krea-2-Turbo".as_ref())?, Device::Cpu)?;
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
pub mod config;
mod lora;
mod names;
mod net;
mod picture;
mod pipeline;
mod prompt;
mod text;
mod transformer;
mod vae;
mod vision;

pub use config::{Schedule, TAPS, TransformerConfig};
pub use picture::{PIXELS, Picture, Planes};
pub use pipeline::{Files, Krea2, LoraFile, Request, denoise, noise};
pub use prompt::PromptTokenizer;
pub use text::{Prompt, States, TextEncoder};
pub use transformer::{Context, References, Transformer};
pub use vae::Vae;
pub use vision::{Features, Vision, VisionConfig};
