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

//! Meta's Muse models: Muse Glimmer 30B (1.0 and 1.5) and Muse Spark Open
//! 816B-A42B, with image, video and (Spark) audio input.
//!
//! One decoder graph serves both families ([`graph`]); weights come from the
//! released safetensors (BF16, INT4, NVFP4) or llama.cpp's GGUFs through one
//! set of names ([`source`]). Muse Spark's experts can stay on disk
//! ([`paged`]). See the crate README for commands and what was checked.

pub mod audio;
pub mod builder;
pub mod chat;
pub mod cli;
pub mod config;
pub mod draft;
pub mod graph;
pub mod media;
pub mod paged;
pub mod runner;
pub mod session;
pub mod source;
pub mod vision;

pub use config::{Family, MuseConfig};
pub use media::{Image, Media};
pub use runner::{Encoders, MuseRunner, RUNNER, register};
pub use session::{Experts, MuseModel, MuseOptions, Prompt, StepOut};
pub use source::MuseSource;
