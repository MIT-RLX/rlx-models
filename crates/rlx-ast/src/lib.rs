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

//! The Audio Spectrogram Transformer (Hugging Face `ASTForAudioClassification`):
//! `MIT/ast-finetuned-audioset-10-10-0.4593`, `MIT/ast-finetuned-speech-commands-v2`
//! and checkpoints fine-tuned from them.
//!
//! Entry points: [`AudioClassifier`] (load, classify), [`FeatureExtractor`]
//! (`transformers`' `ASTFeatureExtractor`), [`load_wav`], [`graph::build`].

pub mod cli;
pub mod config;
pub mod features;
pub mod graph;
pub mod runner;

pub use config::{Activation, AstConfig, Scores};
pub use features::{FeatureExtractor, load_wav};
pub use runner::{AudioClassifier, AudioClassifierBuilder, Prediction};
