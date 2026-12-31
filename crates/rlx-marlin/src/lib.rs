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

//! # rlx-marlin — Marlin and Dory 2.0 for RLX
//!
//! [Marlin](https://github.com/simeronAI/marlin) (SimeronAI,
//! [arXiv:2612.39723](https://arxiv.org/abs/2612.39723)) gives a looped
//! language model a working memory without new parameters: an intermediate
//! state is projected back onto the input embeddings and written into K/V
//! slots the next pass attends to.
//!
//! | checkpoint | runs on |
//! |---|---|
//! | `SimeronAI/Marlin-4B-Dory` | this crate: [`Dory2`], a looped hybrid of gated delta products, attention and MLPs |
//! | `SimeronAI/Marlin-4B`, `Marlin-9B` | `rlx-qwen35`: stock Qwen3.5 checkpoints (`--thinking-budget 512`) |
//!
//! | module | what |
//! |---|---|
//! | [`config`] | `config.json` → [`Dory2Config`], and the tensors it implies |
//! | [`model`] | [`Dory2`]: ids or embeddings in, logits out, carried state |
//! | [`ops`] | the `marlin-kv` operations: soft top-k projection, prefix slots, registers |
//! | [`marlin`] | [`Marlin`]: slots committed after BOS, bounded silent reasoning |
//!
//! ```no_run
//! use rlx_marlin::{Dory2, Marlin, SilentOptions};
//! use rlx_runtime::Device;
//!
//! let mut m = Marlin::new(Dory2::open("weights/lm/marlin-4b-dory", Device::Cpu)?);
//! let prompt = [10, 3263, 1010]; // chat template, ending in "<think>\n"
//! let out = m.generate_silent(&prompt, &SilentOptions::new(13), 256, &mut |_| true)?;
//! println!("{} silent slots, answer {:?}", out.reasoning.len(), out.answer);
//! # Ok::<(), anyhow::Error>(())
//! ```

pub mod config;
mod graph;
pub mod marlin;
pub mod model;
pub mod ops;
pub mod precision;

pub use config::{Dory2Config, LayerKind, expected_tensors};
pub use marlin::{
    CommitOptions, Dory2Runner, Marlin, Projection, SilentOptions, SilentOutput, Slots,
};
pub use model::{Dory2, is_dory2_dir};
pub use precision::Precision;
