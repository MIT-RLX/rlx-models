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

//! The network's settings, from the header of the weight file.

use anyhow::{Result, ensure};
use serde_json::Value;

pub(crate) struct Config {
    pub vocab: usize,
    pub dim: usize,
    pub heads: usize,
    /// Width inside the feed-forward layers.
    pub hidden: usize,
    /// A second, half-weighted feed-forward layer at the start of a block.
    pub macaron: bool,
    pub kernel: usize,
    pub conv_causal: bool,
    pub stem: usize,
    /// Convolutions of stride two in the stem.
    pub halvings: usize,
    /// Blocks before, inside and after the loop.
    pub prelude: usize,
    pub core: usize,
    pub coda: usize,
    pub loops_max: usize,
    pub state_norm: bool,
    pub post_norm: bool,
    pub clean_loop0: bool,
    pub film: bool,
    pub feedback: bool,
    pub theta: f64,
    pub gated: bool,
    /// Widths of the prediction network's embeddings and of the joint network.
    pub pred: usize,
    pub joint: usize,
    /// Whether a language model is built into the transducer.
    pub factorized: bool,
    pub mels: usize,
    pub fft: usize,
    pub window: usize,
    pub hop: usize,
    pub preemph: f64,
    pub log_guard: f64,
    pub stft_causal: bool,
}

/// Reads settings, with the defaults of the authors' configuration class.
struct Get<'a>(&'a Value);

impl Get<'_> {
    fn int(&self, key: &str, default: usize, lo: usize, hi: usize) -> Result<usize> {
        let v = match &self.0[key] {
            Value::Null => default as u64,
            v => v.as_u64().unwrap_or(u64::MAX),
        };
        ensure!(
            (lo as u64..=hi as u64).contains(&v),
            "config: {key} is {}, expected {lo} to {hi}",
            self.0[key]
        );
        Ok(v as usize)
    }

    fn num(&self, key: &str, default: f64) -> Result<f64> {
        let v = match &self.0[key] {
            Value::Null => default,
            v => v.as_f64().unwrap_or(f64::NAN),
        };
        let given = &self.0[key];
        ensure!(v.is_finite() && v >= 0.0, "config: {key} is {given}");
        Ok(v)
    }

    fn on(&self, key: &str, default: bool) -> Result<bool> {
        let v = &self.0[key];
        ensure!(v.is_null() || v.is_boolean(), "config: {key} is {v}");
        Ok(v.as_bool().unwrap_or(default))
    }
}

impl Config {
    pub fn parse(v: &Value) -> Result<Config> {
        ensure!(v.is_object(), "config: missing");
        let g = Get(v);
        ensure!(
            g.on("rnnt", false)?,
            "config: a model without a transducer is not supported"
        );
        g.int("sample_rate", 16000, 16000, 16000)?;
        // variants the published models do not use
        g.int("prelude_down_after", 0, 0, 0)?;
        g.int("core_rate", 1, 1, 1)?;
        g.int("head_rank", 0, 0, 0)?;
        let dim = g.int("d_model", 320, 8, 4096)?;
        let hidden = g.num("ff_mult", 8.0 / 3.0)? * dim as f64 / 64.0;
        let c = Config {
            vocab: g.int("vocab_size", 2048, 1, 1 << 16)?,
            dim,
            heads: g.int("n_heads", 5, 1, 64)?,
            hidden: (hidden.round_ties_even() as usize * 64).max(64),
            macaron: g.on("macaron", true)?,
            kernel: g.int("conv_kernel", 15, 1, 63)?,
            conv_causal: g.on("conv_causal", false)?,
            stem: g.int("stem_channels", 128, 1, 1024)?,
            halvings: g.int("stem_downsample", 3, 2, 3)?,
            prelude: g.int("n_prelude", 2, 0, 32)?,
            core: g.int("n_core", 2, 1, 32)?,
            coda: g.int("n_coda", 1, 0, 32)?,
            loops_max: g.int("loops_max", 8, 1, 64)?,
            state_norm: g.on("state_norm", false)?,
            post_norm: g.on("post_norm", true)?,
            clean_loop0: g.on("clean_loop0", false)?,
            film: g.on("loop_film", false)?,
            feedback: g.on("ctc_feedback", false)?,
            theta: g.num("rope_theta", 10000.0)?,
            gated: g.on("gated_attn", true)?,
            pred: g.int("pred_dim", 256, 1, 4096)?,
            joint: g.int("joint_dim", 256, 1, 4096)?,
            factorized: g.on("factorized_lm", false)?,
            mels: g.int("n_mels", 80, 1, 256)?,
            fft: g.int("n_fft", 512, 16, 4096)?,
            window: g.int("win_length", 400, 2, 4096)?,
            hop: g.int("hop_length", 160, 1, 4096)?,
            preemph: g.num("preemph", 0.97)?,
            log_guard: g.num("log_zero_guard", 2f64.powi(-24))?,
            stft_causal: g.on("stft_causal", false)?,
        };
        ensure!(
            dim.is_multiple_of(2 * c.heads),
            "config: d_model {dim} over {} heads",
            c.heads
        );
        ensure!(c.hidden <= 1 << 14, "config: ff_mult is {}", v["ff_mult"]);
        ensure!(
            c.pred.is_multiple_of(4),
            "config: pred_dim is {}, not a multiple of 4",
            c.pred
        );
        ensure!(c.theta > 0.0, "config: rope_theta is 0");
        ensure!(c.log_guard > 0.0, "config: log_zero_guard is 0");
        ensure!(
            c.fft.is_power_of_two() && c.window <= c.fft && c.hop <= c.fft,
            "config: windows of {} samples every {}, transform of {}",
            c.window,
            c.hop,
            c.fft
        );
        Ok(c)
    }

    pub fn head(&self) -> usize {
        self.dim / self.heads
    }

    /// Frequency bins after the stem's convolutions.
    pub fn bins(&self) -> usize {
        (0..self.halvings).fold(self.mels, |f, _| f.div_ceil(2))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn defaults_and_checks() {
        let c = Config::parse(&json!({"rnnt": true})).unwrap();
        // 320 · 8/3 / 64 = 13.33, bins 80 → 40 → 20 → 10
        assert_eq!((c.hidden, c.bins(), c.halvings), (832, 10, 3));
        let c = Config::parse(&json!({"rnnt": true, "d_model": 80, "ff_mult": 2.0})).unwrap();
        assert_eq!(c.hidden, 128, "2.5 rounds to even");
        for (bad, says) in [
            (json!({}), "transducer"),
            (json!({"rnnt": true, "core_rate": 2}), "core_rate"),
            (json!({"rnnt": true, "head_rank": 64}), "head_rank"),
            (
                json!({"rnnt": true, "prelude_down_after": 1}),
                "prelude_down",
            ),
            (json!({"rnnt": true, "d_model": 321}), "d_model"),
            (json!({"rnnt": true, "n_core": "2"}), "n_core"),
            (json!({"rnnt": true, "n_fft": 500}), "transform"),
            (json!({"rnnt": true, "sample_rate": 8000}), "sample_rate"),
            (json!(null), "missing"),
        ] {
            let e = Config::parse(&bad).err().expect("an error").to_string();
            assert!(e.contains(says), "{bad}: {e}");
        }
    }
}
