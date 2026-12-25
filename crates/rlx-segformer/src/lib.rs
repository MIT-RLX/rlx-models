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

//! SegFormer: semantic segmentation (`SegformerForSemanticSegmentation`) and image
//! classification (`SegformerForImageClassification`) from Hugging Face checkpoints.
//!
//! Entry points: [`Segformer`] (load, compile, segment, classify), [`SegformerConfig`],
//! [`Preprocess`], [`Segmentation`] (label map, class shares, overlay), [`graph::build`]
//! (the network).
//!
//! ```no_run
//! use rlx_segformer::{Segformer, open_image};
//!
//! let mut m = Segformer::builder().model_dir("weights/ade").build()?;
//! let images = [open_image("street.jpg".as_ref())?];
//! let map = &m.segment(&images)?[0];
//! for (class, share) in map.shares() {
//!     println!("{:.1}% {}", share * 100.0, m.config().label(class));
//! }
//! map.overlay(&images[0].to_rgb8(), 0.5)?.save("overlay.png")?;
//! # anyhow::Ok(())
//! ```

pub mod cli;
pub mod config;
pub mod graph;
pub mod postprocess;
pub mod preprocess;
pub mod runner;
pub mod weights;

pub use config::{Head, SegformerConfig};
// the image type `segment` takes
pub use image;
pub use postprocess::Segmentation;
pub use preprocess::{Preprocess, Resampler, Resize, open_image};
pub use runner::{Logits, Prediction, Segformer, SegformerBuilder};
