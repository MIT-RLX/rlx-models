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

//! Amazon Chronos-Bolt and Chronos-2 time-series forecasting on RLX.
//!
//! ```no_run
//! use rlx_chronos::{Chronos, PredictOptions, Task};
//! use rlx_runtime::Device;
//!
//! let mut model = Chronos::load("weights/chronos-2", Device::Cpu)?;
//! let history: Vec<f32> = (0..200).map(|t| (t as f32 / 12.0).sin()).collect();
//! let out = model.predict(&[Task::univariate(history)], 48, &PredictOptions::default())?;
//! let (low, median) = (out[0][0].quantile(0.1)?, out[0][0].median());
//! # Ok::<(), anyhow::Error>(())
//! ```

mod bolt;
mod chronos2;
pub mod cli;
mod config;
mod net;
pub mod quantiles;
mod series;

use std::path::Path;

use anyhow::{Result, ensure};
use rlx_core::weight_map::WeightMap;
use rlx_runtime::Device;

pub use bolt::{ChronosBolt, unused_tensors as bolt_unused_tensors};
pub use chronos2::{Chronos2, KnownCovariate, PredictOptions, Task};
pub use config::{BoltConfig, Chronos2Config, ChronosConfig, CoreConfig};
pub use series::{Forecast, LocScale};

/// Either model, chosen by the checkpoint's `config.json`.
pub enum Chronos {
    Bolt(ChronosBolt),
    V2(Chronos2),
}

impl Chronos {
    /// A folder with `config.json` and `model.safetensors`.
    pub fn load(dir: impl AsRef<Path>, device: Device) -> Result<Self> {
        let dir = dir.as_ref();
        let cfg = ChronosConfig::from_file(dir.join("config.json"))?;
        Self::from_weights(cfg, &mut net::read_weights(dir)?, device)
    }

    /// From tensors in memory (consumed).
    pub fn from_weights(cfg: ChronosConfig, w: &mut WeightMap, device: Device) -> Result<Self> {
        Ok(match cfg {
            ChronosConfig::Bolt(c) => Self::Bolt(ChronosBolt::from_weights(c, w, device)?),
            ChronosConfig::V2(c) => Self::V2(Chronos2::from_weights(c, w, device)?),
        })
    }

    pub fn core(&self) -> &CoreConfig {
        match self {
            Self::Bolt(m) => &m.config().core,
            Self::V2(m) => &m.config().core,
        }
    }

    /// Steps forecast in one pass; longer horizons are rolled out.
    pub fn prediction_length(&self) -> usize {
        match self {
            Self::Bolt(m) => m.config().prediction_length,
            Self::V2(m) => m.config().prediction_length(),
        }
    }

    /// See [`ChronosBolt::bucketing`].
    pub fn set_bucketing(&mut self, on: bool) {
        match self {
            Self::Bolt(m) => m.bucketing = on,
            Self::V2(m) => m.bucketing = on,
        }
    }

    /// Forecast the targets of each task: one [`Forecast`] per target. Chronos-Bolt
    /// forecasts each target alone and rejects covariates and options it has no use for.
    pub fn predict(
        &mut self,
        tasks: &[Task],
        horizon: usize,
        opts: &PredictOptions,
    ) -> Result<Vec<Vec<Forecast>>> {
        let m = match self {
            Self::V2(m) => return m.predict(tasks, horizon, opts),
            Self::Bolt(m) => m,
        };
        ensure!(
            tasks
                .iter()
                .all(|t| t.past_covariates.is_empty() && t.known_covariates.is_empty()),
            "Chronos-Bolt takes no covariates"
        );
        ensure!(
            !opts.cross_learning,
            "Chronos-Bolt forecasts every series alone: no cross-learning"
        );
        ensure!(opts.context_length != Some(0), "context_length is 0");
        let keep = opts.context_length.unwrap_or(usize::MAX);
        let all: Vec<&[f32]> = tasks
            .iter()
            .flat_map(|t| &t.targets)
            .map(|x| series::tail(x, keep))
            .collect();
        let mut out = m.predict(&all, horizon)?.into_iter();
        Ok(tasks
            .iter()
            .map(|t| out.by_ref().take(t.targets.len()).collect())
            .collect())
    }
}
