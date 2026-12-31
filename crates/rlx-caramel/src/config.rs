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

//! `config.json`, checked.

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

/// One of the model's four transformers.
#[derive(Debug, Clone, PartialEq)]
pub struct Stack {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Rope {
    pub theta: f32,
    /// Divides each frequency.
    pub factors: Vec<f32>,
    /// Multiplies the cosine and sine.
    pub scale: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub sample_rate: usize,
    /// Latent frames per step.
    pub patch: usize,
    /// Values in a latent frame.
    pub feat: usize,
    /// The most rows a cache may have.
    pub max_length: usize,
    pub vocab: usize,
    pub fsq_dim: usize,
    pub fsq_scale: f32,
    pub base: Stack,
    pub residual: Stack,
    pub residual_rope: bool,
    pub encoder: Stack,
    pub flow: Stack,
    pub rope: Rope,
    pub vocoder_rates: Vec<usize>,
}

/// Latent frames per step at most; the published model has 4. No tensor's shape tells.
const MOST_FRAMES: usize = 64;

const TOP: [&str; 11] = [
    "model",
    "sample_rate",
    "patch_size",
    "feat_dim",
    "max_length",
    "fsq_dim",
    "fsq_scale",
    "backbone",
    "encoder",
    "flow",
    "vocoder_rates",
];
const BACKBONE: [&str; 15] = [
    "vocab_size",
    "hidden_size",
    "intermediate_size",
    "num_layers",
    "num_heads",
    "num_kv_heads",
    "head_dim",
    "rms_eps",
    "rope_theta",
    "max_pos",
    "rope_orig_max_pos",
    "rope_short_factor",
    "rope_long_factor",
    "residual_layers",
    "residual_no_rope",
];
const LOCAL: [&str; 5] = [
    "hidden_size",
    "intermediate_size",
    "num_layers",
    "num_heads",
    "head_dim",
];

impl Config {
    pub fn parse(json: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(json).context("config.json")?;
        known(&v, &TOP)?;
        ensure!(
            v["model"] == "caramel-2",
            "config.json is for {}, not caramel-2",
            v["model"]
        );
        let b = &v["backbone"];
        known(b, &BACKBONE)?;
        let kv_heads = size(b, "num_kv_heads")?;
        let eps = number(b, "rms_eps")? as f32;
        let stack = |s: &Value, layers: &str| -> Result<Stack> {
            let s = Stack {
                hidden: size(s, "hidden_size")?,
                intermediate: size(s, "intermediate_size")?,
                layers: size(s, layers)?,
                heads: size(s, "num_heads")?,
                kv_heads,
                head_dim: size(s, "head_dim")?,
                eps,
            };
            ensure!(
                s.heads.is_multiple_of(kv_heads) && s.head_dim.is_multiple_of(2),
                "{} heads of {} do not go with {kv_heads} key heads",
                s.heads,
                s.head_dim
            );
            Ok(s)
        };
        let base = stack(b, "num_layers")?;
        let residual = stack(b, "residual_layers")?;
        for part in ["encoder", "flow"] {
            known(&v[part], &LOCAL)?;
        }
        let encoder = stack(&v["encoder"], "num_layers").context("encoder")?;
        let flow = stack(&v["flow"], "num_layers").context("flow")?;
        // One table of rotations serves all.
        ensure!(
            encoder.head_dim == base.head_dim && flow.head_dim == base.head_dim,
            "the transformers have different head sizes"
        );
        ensure!(
            flow.hidden >= 4 && flow.hidden.is_multiple_of(2),
            "flow is too narrow"
        );

        let (max_pos, orig) = (size(b, "max_pos")?, size(b, "rope_orig_max_pos")?);
        ensure!(
            max_pos >= orig && orig > 1,
            "max_pos is below rope_orig_max_pos"
        );
        let factors = match max_pos > orig {
            true => "rope_long_factor",
            false => "rope_short_factor",
        };
        let factors: Vec<f32> = list(b, factors)?.iter().map(|x| *x as f32).collect();
        ensure!(
            factors.len() == base.head_dim / 2 && factors.iter().all(|f| *f > 0.0),
            "a rope factor list has {} values for heads of {}",
            factors.len(),
            base.head_dim
        );
        let grown = (max_pos as f64 / orig as f64).ln();
        let rope = Rope {
            theta: number(b, "rope_theta")? as f32,
            factors,
            scale: (1.0 + grown / (orig as f64).ln()).sqrt() as f32,
        };
        ensure!(rope.theta > 1.0, "rope_theta is {}", rope.theta);

        let Some(residual_no_rope) = b["residual_no_rope"].as_bool() else {
            bail!("config.json: residual_no_rope is not true or false");
        };
        let mut vocoder_rates = Vec::new();
        for r in list(&v, "vocoder_rates")? {
            ensure!(
                (1.0..=64.0).contains(&r) && r.fract() == 0.0,
                "vocoder rate {r}"
            );
            vocoder_rates.push(r as usize);
        }
        ensure!(!vocoder_rates.is_empty(), "no vocoder rates");
        let cfg = Self {
            sample_rate: size(&v, "sample_rate")?,
            patch: size(&v, "patch_size")?,
            feat: size(&v, "feat_dim")?,
            max_length: size(&v, "max_length")?,
            vocab: size(b, "vocab_size")?,
            fsq_dim: size(&v, "fsq_dim")?,
            fsq_scale: size(&v, "fsq_scale")? as f32,
            base,
            residual,
            residual_rope: !residual_no_rope,
            encoder,
            flow,
            rope,
            vocoder_rates,
        };
        // The filters of the published mastering and choice of takes are for this rate.
        ensure!(
            cfg.sample_rate == 48_000,
            "sample rate {}, not 48000",
            cfg.sample_rate
        );
        ensure!(
            cfg.patch <= MOST_FRAMES,
            "patch_size {} is over {MOST_FRAMES}",
            cfg.patch
        );
        ensure!(
            cfg.max_length >= 256,
            "max_length {} is too short",
            cfg.max_length
        );
        Ok(cfg)
    }

    /// Samples per latent frame.
    pub fn hop(&self) -> usize {
        self.vocoder_rates.iter().product()
    }
}

/// An option this crate does not know could change the result, so it is an error.
fn known(v: &Value, keys: &[&str]) -> Result<()> {
    let Some(map) = v.as_object() else {
        bail!("config.json lacks a section");
    };
    for k in map.keys() {
        ensure!(
            keys.contains(&k.as_str()),
            "config.json has an unknown option {k:?}"
        );
    }
    Ok(())
}

fn number(v: &Value, key: &str) -> Result<f64> {
    v[key]
        .as_f64()
        .with_context(|| format!("config.json: {key} is missing or not a number"))
}

fn size(v: &Value, key: &str) -> Result<usize> {
    match v[key].as_u64() {
        Some(n) if (1..=1 << 24).contains(&n) => Ok(n as usize),
        _ => bail!("config.json: {key} is missing or not a size"),
    }
}

fn list(v: &Value, key: &str) -> Result<Vec<f64>> {
    let items = v[key]
        .as_array()
        .map(|a| a.iter().map(Value::as_f64).collect());
    items
        .flatten()
        .with_context(|| format!("config.json: {key} is not a list of numbers"))
}
