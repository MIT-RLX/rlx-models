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

//! Muse Glimmer 1.0 and 1.5 (30B): conversations about text, pictures and videos on RLX.
//!
//! ```no_run
//! use rlx_muse_glimmer::{Chat, Files, Message, Options, Part, Picture};
//! use rlx_runtime::Device;
//!
//! # fn main() -> anyhow::Result<()> {
//! let files = Files {
//!     model: "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf".into(),
//!     vision: Some("mmproj-Muse-Glimmer-1.5-30B-INT4.gguf".into()),
//!     ..Files::default()
//! };
//! let mut chat = Chat::open(&files, Device::Cpu)?;
//! let question = Message::user(vec![
//!     Part::Picture(Picture::open("cat.jpg".as_ref())?),
//!     Part::Text("What is in this picture?".into()),
//! ]);
//! let answer = chat.answer(&[question], &Options::default(), &mut |_, _| true)?;
//! println!("{}", answer.text);
//! # Ok(())
//! # }
//! ```

mod chat;
pub mod cli;
pub mod config;
mod graph;
pub mod preprocess;
mod prompt;
mod sample;
mod template;
mod text;
mod vision;
mod weights;

pub use chat::{Chat, Files, Options, Usage};
pub use config::{Limits, TextConfig, VisionConfig};
pub use preprocess::{Patches, Picture, Video};
pub use prompt::{Answer, Call, Message, Part, Prompt, Setting, Slot, Special};
pub use rlx_core::ordered_json::Json;
pub use sample::Sampling;
pub use text::Text;
pub use vision::Vision;
