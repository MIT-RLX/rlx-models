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

//! Image classifiers: ViT, ResNet and EfficientNetV2, from Hugging Face
//! (`ViTForImageClassification`, `ViTModel`, `ResNetForImageClassification`) and
//! timm checkpoints.
//!
//! Entry points: [`ImageClassifier`] (load, compile, classify), [`ClassifierConfig`]
//! (what `config.json` says), [`graph::build`] (the network), [`Preprocess`] (each
//! checkpoint's own evaluation transform).

pub mod cli;
pub mod config;
pub mod graph;
pub mod preprocess;
pub mod runner;

pub use config::{Arch, ClassifierConfig, Scores};
// the image type `classify` takes
pub use image;
pub use preprocess::{Preprocess, Resampler};
pub use runner::{ImageClassifier, ImageClassifierBuilder, Outputs, Prediction};
