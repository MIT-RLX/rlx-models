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

//! T5 encoder-decoder text-to-text models for RLX: T5, Flan-T5, mT5 and UMT5.
//!
//! [`T5Model`] is `T5ForConditionalGeneration` (greedy and beam search over a
//! KV-cached decoder); [`T5Encoder`] is `T5EncoderModel`, the text encoder
//! diffusion models use.
//!
//! ```no_run
//! use rlx_t5::{GenerateConfig, T5Model, T5Tokenizer, TokenBatch};
//! # fn main() -> anyhow::Result<()> {
//! let dir = std::path::Path::new("weights/t5-small");
//! let tokenizer = T5Tokenizer::load(dir)?;
//! let mut model = T5Model::load(dir, rlx_runtime::Device::Cpu)?;
//! let ids = tokenizer.encode("translate English to German: The house is wonderful.")?;
//! let batch = TokenBatch::pad(&[ids], model.config().pad_token_id)?;
//! let out = model.generate(&batch, &GenerateConfig { num_beams: 4, ..Default::default() })?;
//! println!("{}", tokenizer.decode(&out[0])?);
//! # Ok(())
//! # }
//! ```

mod batch;
pub mod bias;
pub mod cli;
mod config;
mod encoder;
mod generate;
mod graph;
mod model;
mod tokenizer;
mod weights;

pub use batch::TokenBatch;
pub use config::{Act, Family, T5Config};
pub use encoder::T5Encoder;
pub use generate::{EarlyStopping, GenerateConfig};
pub use model::{DecodeState, Encoded, T5Model};
pub use tokenizer::T5Tokenizer;
