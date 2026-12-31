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

//! Histories in, forecasts out: the published `KronosPredictor`.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use rlx_runtime::Device;

use crate::candles::{Candles, Timestamp, check_order};
use crate::config::FEATURES;
use crate::model::KronosModel;
use crate::sampling::{ForecastOptions, Sampler};
use crate::tokenizer::{Codes, KronosTokenizer, MAX_HISTORY};

/// Open, high, low, close, volume, amount.
pub type Values = [f32; FEATURES];

/// The forecast of one series.
#[derive(Debug, Clone, PartialEq)]
pub struct Forecast {
    pub timestamps: Vec<Timestamp>,
    /// The mean over the samples, one candle per timestamp.
    pub candles: Vec<Values>,
    /// The tokens of each sample.
    pub tokens: Vec<Codes>,
}

/// A tokenizer and the model that speaks its codes.
pub struct KronosPredictor {
    pub tokenizer: KronosTokenizer,
    pub model: KronosModel,
}

impl KronosPredictor {
    /// Folders with `config.json` and `model.safetensors` each.
    pub fn load(
        model: impl AsRef<Path>,
        tokenizer: impl AsRef<Path>,
        device: Device,
    ) -> Result<Self> {
        Self::new(
            KronosTokenizer::load(tokenizer, device)?,
            KronosModel::load(model, device)?,
        )
    }

    pub fn new(tokenizer: KronosTokenizer, model: KronosModel) -> Result<Self> {
        model.config().check_tokenizer(tokenizer.config())?;
        Ok(Self { tokenizer, model })
    }

    /// Continue one history at the `future` timestamps.
    pub fn predict(
        &mut self,
        history: &Candles,
        future: &[Timestamp],
        options: &ForecastOptions,
    ) -> Result<Forecast> {
        let one = std::slice::from_ref(history);
        let mut out = self.predict_batch(one, &[future.to_vec()], options)?;
        out.pop().context("no forecast")
    }

    /// Continue several histories side by side. They must have the same length, and so must
    /// their futures: at most the model's context.
    pub fn predict_batch(
        &mut self,
        histories: &[Candles],
        futures: &[Vec<Timestamp>],
        options: &ForecastOptions,
    ) -> Result<Vec<Forecast>> {
        let mut sampler = Sampler::new(options)?;
        ensure!(
            histories.len() == futures.len(),
            "{} histories and {} futures",
            histories.len(),
            futures.len()
        );
        let (Some(first), Some(future)) = (histories.first(), futures.first()) else {
            return Ok(vec![]);
        };
        let (n, horizon) = (first.len(), future.len());
        ensure!(
            histories.iter().all(|h| h.len() == n) && futures.iter().all(|f| f.len() == horizon),
            "the series of a batch must have histories of one length and futures of one length"
        );
        ensure!(n <= MAX_HISTORY, "{n} candles; at most {MAX_HISTORY}");
        // the decoder sees one window, and all of the forecast must be in it
        let context = self.model.max_context();
        ensure!(
            (1..=context).contains(&horizon),
            "{horizon} candles to forecast; this model does 1 to {context}"
        );

        let (mut x, mut scales, mut time) = (vec![], vec![], vec![]);
        for (i, (h, f)) in histories.iter().zip(futures).enumerate() {
            let one = || format!("series {}", i + 1);
            let (values, scale) = h.normalize().with_context(one)?;
            check_order(f).with_context(one)?;
            ensure!(
                f[0] >= h.timestamps[n - 1],
                "series {}: the forecast starts at {}, before the end of the history",
                i + 1,
                f[0]
            );
            x.extend(values);
            scales.push(scale);
            time.extend(h.time_features());
        }

        let samples = options.samples;
        let past = self.tokenizer.encode(&x, histories.len())?;
        let vocab = self.model.config().vocab();
        let start = |m: &mut KronosModel| m.start(&past, &time, histories.len(), samples, horizon);
        let mut logits = start(&mut self.model)?;
        // each row starts with the end of its history that the decoder sees
        let kept = context.saturating_sub(horizon).min(n);
        let mut rows: Vec<Codes> = (0..histories.len() * samples)
            .map(|r| {
                let end = (r / samples + 1) * n;
                Codes {
                    s1: past.s1[end - kept..end].to_vec(),
                    s2: past.s2[end - kept..end].to_vec(),
                }
            })
            .collect();
        for t in 0..horizon {
            let s1 = sampler.draw(&mut logits, vocab)?;
            let s2 = sampler.draw(&mut self.model.second(&s1)?, vocab)?;
            for (row, (&a, &b)) in rows.iter_mut().zip(s1.iter().zip(&s2)) {
                row.s1.push(a);
                row.s2.push(b);
            }
            if t + 1 < horizon {
                let time = |r: usize| futures[r / samples][t].features();
                let time: Vec<_> = (0..rows.len()).map(time).collect();
                logits = self.model.push(&Codes { s1, s2 }, &time)?;
            }
        }

        let all = Codes {
            s1: rows.iter().flat_map(|r| r.s1.clone()).collect(),
            s2: rows.iter().flat_map(|r| r.s2.clone()).collect(),
        };
        let y = self.tokenizer.decode(&all, rows.len())?;
        for row in &mut rows {
            row.s1.drain(..kept);
            row.s2.drain(..kept);
        }
        let per_series = y.chunks_exact(samples * (kept + horizon) * FEATURES);
        let mut tokens = rows.into_iter();
        let mut out = vec![];
        for ((y, scale), future) in per_series.zip(&scales).zip(futures) {
            let candle = |t: usize| {
                let mut mean = [0f32; FEATURES];
                for s in y.chunks_exact((kept + horizon) * FEATURES) {
                    for (m, v) in mean.iter_mut().zip(&s[(kept + t) * FEATURES..]) {
                        *m += v;
                    }
                }
                scale.restore(&mean.map(|m| m / samples as f32))
            };
            out.push(Forecast {
                timestamps: future.clone(),
                candles: (0..horizon).map(candle).collect(),
                tokens: tokens.by_ref().take(samples).collect(),
            });
        }
        Ok(out)
    }
}
