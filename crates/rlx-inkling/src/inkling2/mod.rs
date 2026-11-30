// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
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

//! Inkling 2 (`inkling2`, `inkling2_loop`) text model —
//! [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini).
//!
//! A different network from Inkling 1: attention residuals over 6-layer blocks
//! instead of a plain residual stream, value-normalized clipped attention with
//! per-query sinks and an output gate, input-dependent K/V convolution taps on
//! the full-attention layers, softcapped experts, and in Mini a looped core
//! (layers 6–17 run three times, later passes steered by messages from the
//! previous one). Reads the released safetensors and both GGUF layouts.

pub mod cli;
pub mod config;
pub mod flow;
pub mod runner;
pub mod session;
pub mod source;
pub mod vision;

pub use config::{Application, GgufDialect, Inkling2Config, LoopConfig};
pub use flow::{ChunkGraph, ChunkLayout, ChunkShape, Kind, build_chunk_graph};
pub use runner::{Inkling2Runner, RUNNER, register};
pub use session::{Inkling2Model, Inkling2Options};
pub use source::{
    Inkling2Source, Mxfp8Banks, expected_shapes, gguf_stored_name, hf_stored_name,
    nvfp4_modelopt_to_ggml,
};
pub use vision::{
    IMAGE_TOKEN, Image, VisionConfig, VisionSource, VisionTower, expand_image_tokens,
};
