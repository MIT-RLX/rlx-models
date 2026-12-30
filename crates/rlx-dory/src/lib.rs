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

//! NVIDIA Nemotron Labs Dory on RLX: looped language models, whose middle layers run several times
//! per token.
//!
//! Dory 2.0 mixes gated delta product linear attention with full attention and tells every layer
//! after the input block which loop it is in. Dory 1.0 is a normalized transformer. See the README
//! for where the architecture is published.

pub mod cli;
mod config;
mod generate;
mod graph;
mod model;
mod names;
mod text;

pub use config::{Config, Dory1, Dory2, Family, KvCache, Mixer};
pub use generate::{Generated, MAX_DRAFT, Request};
pub use model::{CHUNK, Dory, Options, Sequence};
pub use text::{Stream, Text};
