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

//! `config.json` of Chronos-Bolt and Chronos-2.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;

/// Which network a checkpoint holds.
#[derive(Debug, Clone, PartialEq)]
pub enum ChronosConfig {
    Bolt(BoltConfig),
    V2(Chronos2Config),
}

/// The transformer sizes both models share.
#[derive(Debug, Clone, PartialEq)]
pub struct CoreConfig {
    pub d_model: usize,
    /// Width of one attention head; `num_heads * d_kv` need not equal `d_model`.
    pub d_kv: usize,
    pub d_ff: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub layer_norm_epsilon: f32,
    /// Steps per patch, input and output.
    pub patch_size: usize,
    /// Longest history the model reads; longer ones lose their oldest steps.
    pub context_length: usize,
    /// Quantile levels the head predicts, increasing.
    pub quantiles: Vec<f64>,
}

impl CoreConfig {
    /// Patches of a full context.
    pub fn max_context_patches(&self) -> usize {
        self.context_length.div_ceil(self.patch_size)
    }

    pub(crate) fn inner_dim(&self) -> usize {
        self.num_heads * self.d_kv
    }
}

/// Chronos-Bolt: T5 encoder, one decoder token, a direct multi-step quantile head.
#[derive(Debug, Clone, PartialEq)]
pub struct BoltConfig {
    pub core: CoreConfig,
    pub num_decoder_layers: usize,
    /// Steps the head predicts at once; longer horizons are rolled out.
    pub prediction_length: usize,
    /// Whether a learned [REG] token follows the context patches.
    pub use_reg_token: bool,
    pub relative_attention_num_buckets: usize,
    pub relative_attention_max_distance: usize,
    /// Row of `shared.weight` the decoder starts from.
    pub decoder_start_token_id: usize,
}

/// Chronos-2: encoder over context and future patches, time and group attention.
#[derive(Debug, Clone, PartialEq)]
pub struct Chronos2Config {
    pub core: CoreConfig,
    /// Future patches predicted at once; longer horizons are rolled out.
    pub max_output_patches: usize,
    /// Divisor of the time index each step carries.
    pub time_encoding_scale: usize,
    /// Whether the normalised series goes through arcsinh.
    pub use_arcsinh: bool,
    pub rope_theta: f32,
}

impl Chronos2Config {
    /// Steps predicted at once.
    pub fn prediction_length(&self) -> usize {
        self.max_output_patches * self.core.patch_size
    }
}

#[derive(Deserialize)]
struct Raw {
    #[serde(default)]
    architectures: Vec<String>,
    chronos_config: serde_json::Value,
    d_model: usize,
    d_kv: usize,
    d_ff: usize,
    num_layers: usize,
    num_decoder_layers: Option<usize>,
    num_heads: usize,
    #[serde(default = "default_eps")]
    layer_norm_epsilon: f32,
    #[serde(default = "relu")]
    feed_forward_proj: String,
    #[serde(default = "relu")]
    dense_act_fn: String,
    #[serde(default = "default_buckets")]
    relative_attention_num_buckets: usize,
    #[serde(default = "default_distance")]
    relative_attention_max_distance: usize,
    #[serde(default)]
    decoder_start_token_id: usize,
    #[serde(default = "default_theta")]
    rope_theta: f32,
}

fn default_eps() -> f32 {
    1e-6
}
fn relu() -> String {
    "relu".into()
}
fn default_buckets() -> usize {
    32
}
fn default_distance() -> usize {
    128
}
fn default_theta() -> f32 {
    10_000.0
}

// The reference builds dataclasses from these, so an unknown key is an error there too.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawBolt {
    context_length: usize,
    prediction_length: usize,
    input_patch_size: usize,
    input_patch_stride: usize,
    quantiles: Vec<f64>,
    #[serde(default)]
    use_reg_token: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawV2 {
    context_length: usize,
    output_patch_size: usize,
    input_patch_size: usize,
    input_patch_stride: usize,
    quantiles: Vec<f64>,
    #[serde(default)]
    use_reg_token: bool,
    #[serde(default)]
    use_arcsinh: bool,
    #[serde(default = "one")]
    max_output_patches: usize,
    time_encoding_scale: Option<usize>,
}

fn one() -> usize {
    1
}

impl ChronosConfig {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_json(&text).with_context(|| format!("in {}", path.display()))
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let raw: Raw = serde_json::from_str(text).context("not a Chronos config.json")?;
        ensure!(
            raw.feed_forward_proj == "relu" && raw.dense_act_fn == "relu",
            "unsupported feed-forward {:?} / {:?}: only \"relu\" is implemented",
            raw.feed_forward_proj,
            raw.dense_act_fn
        );
        let core = |patch: usize, stride: usize, context: usize, quantiles: Vec<f64>| {
            ensure!(
                patch > 0 && stride == patch,
                "input_patch_stride {stride} != input_patch_size {patch} is not supported"
            );
            ensure!(context > 0, "context_length is 0");
            ensure!(
                !quantiles.is_empty()
                    && quantiles.iter().all(|q| *q > 0.0 && *q < 1.0)
                    && quantiles.windows(2).all(|w| w[0] < w[1]),
                "quantiles must be increasing and inside (0, 1): {quantiles:?}"
            );
            for (name, v) in [
                ("d_model", raw.d_model),
                ("d_kv", raw.d_kv),
                ("d_ff", raw.d_ff),
                ("num_layers", raw.num_layers),
                ("num_heads", raw.num_heads),
            ] {
                ensure!(v > 0, "{name} is 0");
            }
            Ok(CoreConfig {
                d_model: raw.d_model,
                d_kv: raw.d_kv,
                d_ff: raw.d_ff,
                num_layers: raw.num_layers,
                num_heads: raw.num_heads,
                layer_norm_epsilon: raw.layer_norm_epsilon,
                patch_size: patch,
                context_length: context,
                quantiles,
            })
        };
        let value = raw.chronos_config.clone();
        match raw.architectures.first().map(String::as_str) {
            Some("ChronosBoltModelForForecasting") => {
                let c: RawBolt = serde_json::from_value(value).context("chronos_config")?;
                let (b, m) = (
                    raw.relative_attention_num_buckets,
                    raw.relative_attention_max_distance,
                );
                ensure!(
                    b >= 4 && b.is_multiple_of(4) && m > b / 4,
                    "relative attention with {b} buckets and max distance {m}"
                );
                ensure!(c.prediction_length > 0, "prediction_length is 0");
                let rows = 1 + usize::from(c.use_reg_token);
                ensure!(
                    raw.decoder_start_token_id < rows,
                    "decoder_start_token_id {} of {rows} embeddings",
                    raw.decoder_start_token_id
                );
                Ok(Self::Bolt(BoltConfig {
                    core: core(
                        c.input_patch_size,
                        c.input_patch_stride,
                        c.context_length,
                        c.quantiles,
                    )?,
                    num_decoder_layers: raw.num_decoder_layers.unwrap_or(raw.num_layers),
                    prediction_length: c.prediction_length,
                    use_reg_token: c.use_reg_token,
                    relative_attention_num_buckets: b,
                    relative_attention_max_distance: m,
                    decoder_start_token_id: raw.decoder_start_token_id,
                }))
            }
            Some("Chronos2Model") => {
                let c: RawV2 = serde_json::from_value(value).context("chronos_config")?;
                ensure!(
                    c.output_patch_size == c.input_patch_size,
                    "output_patch_size {} != input_patch_size {}",
                    c.output_patch_size,
                    c.input_patch_size
                );
                // The reference's forward pass asserts the token is there.
                ensure!(c.use_reg_token, "Chronos-2 without use_reg_token");
                ensure!(raw.d_kv.is_multiple_of(2), "RoPE needs an even d_kv");
                ensure!(c.max_output_patches > 0, "max_output_patches is 0");
                let scale = c.time_encoding_scale.unwrap_or(c.context_length);
                ensure!(scale > 0, "time_encoding_scale is 0");
                Ok(Self::V2(Chronos2Config {
                    core: core(
                        c.input_patch_size,
                        c.input_patch_stride,
                        c.context_length,
                        c.quantiles,
                    )?,
                    max_output_patches: c.max_output_patches,
                    time_encoding_scale: scale,
                    use_arcsinh: c.use_arcsinh,
                    rope_theta: raw.rope_theta,
                }))
            }
            other => bail!(
                "architecture {other:?} is not supported \
                 (ChronosBoltModelForForecasting, Chronos2Model)"
            ),
        }
    }
}
