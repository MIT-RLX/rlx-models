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

//! GPT-2, DistilGPT2 and OPT: causal language models with learned positions.
//!
//! ```no_run
//! use rlx_gpt2::{GenerateOptions, Gpt2Model, Gpt2Tokenizer};
//! # fn main() -> anyhow::Result<()> {
//! let dir = std::path::Path::new("weights/gpt2");
//! let mut model = Gpt2Model::open(dir, rlx_runtime::Device::Cpu)?;
//! let tokenizer = Gpt2Tokenizer::from_dir(dir, model.config().arch)?;
//! let prompt = tokenizer.encode("The capital of France is")?;
//! let opts = GenerateOptions::sampled(64, 0.8, 1).top_k(40).top_p(0.95);
//! let out = model.generate_with(&prompt, &opts, &mut |_| true)?;
//! println!("{}", tokenizer.decode(&out.tokens)?);
//! # Ok(())
//! # }
//! ```

pub mod cli;
mod config;
mod flow;
mod generate;
mod model;
mod tokenizer;
mod weights;

pub use config::{Arch, Gpt2Config};
pub use generate::{GenerateOptions, Generation, StopReason};
pub use model::{Gpt2Builder, Gpt2Model, RUNNER, register};
pub use tokenizer::Gpt2Tokenizer;
