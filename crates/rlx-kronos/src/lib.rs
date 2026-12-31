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

//! Kronos (mini, small, base) candlestick forecasting on RLX. Forecasts are not financial
//! advice.
//!
//! ```no_run
//! use rlx_kronos::{ForecastOptions, KronosPredictor, csv};
//! use rlx_runtime::Device;
//!
//! let mut kronos = KronosPredictor::load("Kronos-small", "Kronos-Tokenizer-base", Device::Cpu)?;
//! let history = csv::read("history.csv")?.tail(400);
//! let future = csv::read_timestamps("future.csv")?;
//! let options = ForecastOptions { samples: 5, ..Default::default() };
//! let forecast = kronos.predict(&history, &future, &options)?;
//! print!("{}", csv::write(&forecast));
//! # Ok::<(), anyhow::Error>(())
//! ```

pub mod candles;
pub mod cli;
mod config;
pub mod csv;
mod graph;
mod model;
mod net;
mod predictor;
mod sampling;
mod tokenizer;
mod weights;

pub use candles::{Candles, TimeFeatures, Timestamp};
pub use config::{FEATURES, ModelConfig, TokenizerConfig};
pub use model::KronosModel;
pub use predictor::{Forecast, KronosPredictor, Values};
pub use sampling::ForecastOptions;
pub use tokenizer::{Codes, KronosTokenizer, MAX_HISTORY};
