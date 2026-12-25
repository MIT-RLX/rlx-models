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

//! CLIP in the Hugging Face `CLIPModel` layout: OpenAI's
//! `clip-vit-{base-patch32, base-patch16, large-patch14, large-patch14-336}` and
//! LAION's `CLIP-ViT-B-32-laion2B-s34B-b79K`.
//!
//! Both towers run as rlx graphs. A checkpoint may hold both, or be a
//! `CLIPTextModelWithProjection` / `CLIPVisionModelWithProjection` alone.
//!
//! Entry points: [`Clip`] (load, encode, [`Clip::zero_shot`]), [`ClipConfig`],
//! [`build_vision_flow`] / [`build_text_flow`] (graphs), [`ImageProcessor`]
//! (`transformers`' PIL-backed `CLIPImageProcessor`), [`ClipTokenizer`].
//!
//! OpenCLIP's own file layout is `rlx-bioclip2`; hidden states of a vision tower are
//! `rlx-openclip`.

pub mod cli;
pub mod config;
pub mod flow;
pub mod preprocess;
pub mod runner;
pub mod tokenizer;
pub mod weights;

pub use config::{Activation, ClipConfig, TextConfig, VisionConfig};
pub use flow::{build_text_flow, build_vision_flow};
// the image type `encode_images` takes
pub use image;
pub use preprocess::{ImageProcessor, unfold_patches};
pub use runner::{Clip, ClipBuilder, Embeddings, Towers, ZeroShot};
pub use tokenizer::ClipTokenizer;
