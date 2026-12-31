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

//! CLAP (Hugging Face `ClapModel`): an HTSAT Swin audio encoder and a RoBERTa text
//! encoder with a shared embedding space. `laion/clap-htsat-unfused`,
//! `laion/clap-htsat-fused` (feature fusion of long clips) and `laion/larger_clap_general`.
//!
//! Entry points: [`Clap`] (load, encode, [`Clap::zero_shot`]), [`FeatureExtractor`]
//! (`transformers`' `ClapFeatureExtractor`), [`load_wav`], [`graph`] (the two towers).

pub mod cli;
pub mod config;
pub mod features;
pub mod graph;
pub mod runner;
pub mod tokenizer;
pub mod weights;

pub use config::{Activation, AudioConfig, ClapConfig, TextConfig};
pub use features::{Crop, FeatureExtractor, Features, Padding, load_wav};
pub use runner::{Clap, ClapBuilder, Embeddings, Towers, ZeroShot};
pub use tokenizer::ClapTokenizer;
