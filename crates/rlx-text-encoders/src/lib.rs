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

//! MPNet, DistilBERT, ModernBERT and GTE text encoders for RLX.
//!
//! One graph builder covers the four architectures and their masked-LM and
//! classification heads; [`TextEncoder`] loads a checkpoint and runs token ids.
//! Tokenizing, pooling and labels are in `rlx-embed`, which dispatches here on
//! `model_type`.
//!
//! ```rust,ignore
//! use rlx_text_encoders::{TextEncoder, Tokens};
//!
//! let mut m = TextEncoder::builder().weights("all-mpnet-base-v2").build()?;
//! let hidden = m.run(Tokens { ids: &ids, mask: &mask, types: None, seq })?;
//! ```

mod config;
mod flow;
mod runner;
mod tensors;

pub use config::{Act, ClassifierPooling, Family, Rope, TextEncoderConfig};
pub use flow::{
    INPUT_IDS, INPUT_MASK, INPUT_POSITIONS, INPUT_TYPES, MPNET_BUCKETS, build_flow, mpnet_bucket,
};
pub use runner::{TextEncoder, TextEncoderBuilder, Tokens};
pub use tensors::{Names, Task};
