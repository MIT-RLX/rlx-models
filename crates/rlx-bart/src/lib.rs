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

//! BART and mBART encoder-decoders for RLX, in the Hugging Face layouts.
//!
//! [`BartModel`] is `BartForConditionalGeneration` or
//! `MBartForConditionalGeneration` (greedy and beam search over a KV-cached
//! decoder); [`BartClassifier`] is `BartForSequenceClassification`, with
//! zero-shot classification on top for NLI checkpoints.
//!
//! ```no_run
//! use rlx_bart::{BartModel, BartTokenizer, GenerateConfig, TokenBatch};
//! # fn main() -> anyhow::Result<()> {
//! let dir = std::path::Path::new("weights/distilbart-cnn-6-6");
//! let mut model = BartModel::load(dir, rlx_runtime::Device::Cpu)?;
//! let tokenizer = BartTokenizer::load(dir, model.config())?;
//! let ids = tokenizer.encode("PG&E scheduled the blackouts in response to forecasts.")?;
//! let batch = TokenBatch::pad(&[ids], model.config().pad_token_id)?;
//! // Beams, length penalty, forced tokens, ... as the checkpoint sets them.
//! let out = model.generate(&batch, &GenerateConfig::from_dir(dir)?)?;
//! println!("{}", tokenizer.decode(&out[0])?);
//! # Ok(())
//! # }
//! ```

mod classify;
pub mod cli;
mod config;
mod generate;
mod graph;
mod model;
mod tokenizer;
mod weights;

pub use classify::{BartClassifier, DEFAULT_TEMPLATE};
pub use config::{Act, BartConfig, Family, Task};
pub use generate::GenerateConfig;
pub use model::{BartModel, DecodeState, Encoded};
pub use rlx_t5::{EarlyStopping, TokenBatch};
pub use tokenizer::BartTokenizer;
