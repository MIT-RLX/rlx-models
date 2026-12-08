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

//! [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) — redraws
//! an image as a structured, editable SVG. A DeepSeek-OCR derivative: a SAM-ViT-B
//! and CLIP-L/14 "DeepEncoder" compressing a 2048 × 2048 view into 1024 vision
//! tokens, a linear `2048 -> 1280` projector, and a 3B / ~0.5B-active DeepSeek-V2
//! MoE decoder (12 layers, 64 routed + 2 shared experts, top-6).
//!
//! ## Relationship to [`rlx_unlimited_ocr`]
//!
//! Same architecture under the same tensor names as `baidu/Unlimited-OCR`, so
//! the vision towers, projector, expert packing and compiled MoE decoder are
//! reused. What this crate pins:
//!
//! | | Unlimited-OCR | Unlimited-SVG |
//! |---|---|---|
//! | attention | rolling window, 128 | **full causal** (no `sliding_window`) |
//! | view | 1024 global + 640 tiles | **one 2048 global view**, 1057 tokens |
//! | prompt | `<image>document parsing.` | `<image> SVG:` (BOS, plain template) |
//! | decode | n-gram guard 35 / 128 | greedy, **no guard**, 30 000 tokens |
//! | input | RGB | alpha **composited onto white** |
//!
//! ## Components
//!
//! 1. [`config`] — card parsing, the full-causal pin
//! 2. [`preprocess`](mod@preprocess) — EXIF, alpha flattening, 2048 letterbox
//! 3. [`runner`] — prompt ids, streaming generation
//! 4. [`svg`] — extracting the document from the generated text
//! 5. [`cli`] — `rlx-unlimited-svg`

pub mod cli;
pub mod config;
pub mod preprocess;
pub mod runner;
pub mod svg;

pub use config::{IMAGE_SIZE, MAX_NEW_TOKENS, PROMPT, UnlimitedSvgConfig};
pub use preprocess::{flatten_alpha, preprocess, preprocess_path};
pub use runner::{SvgOutput, UnlimitedSvgRunner, default_sample_opts};
pub use svg::extract_svg;

// Re-exported so callers do not need a direct dependency on the shared crate.
pub use rlx_unlimited_ocr::device::{pick_auto_device, resolve_device};
pub use rlx_unlimited_ocr::generation::SampleOpts;
pub use rlx_unlimited_ocr::lm_precision::LmWeightPrecision;
pub use rlx_unlimited_ocr::preprocess::PreprocessedImage;
pub use rlx_unlimited_ocr::runner::RunnerOptions;
