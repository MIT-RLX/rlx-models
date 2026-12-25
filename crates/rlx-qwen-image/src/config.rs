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

//! Z-Image-Turbo text-to-image generation (6B diffusion transformer, 8 steps) on RLX.
//! Settings of the model's parts, from the JSON files of the published repositories or from the
//! tensors of a single-file checkpoint.

use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};
use rlx_z_image::checkpoint::Checkpoint;
use rlx_z_image::config::{Fields, read_json};
use serde_json::Value;

/// The diffusion transformer (`transformer/config.json`).
#[derive(Clone, Debug, PartialEq)]
pub struct TransformerConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub context_dim: usize,
    pub mlp_ratio: usize,
    pub axes_dims: [usize; 3],
    pub eps: f32,
}

impl TransformerConfig {
    pub fn from_file(path: &Path) -> Result<Self> {
        Self::from_json(&read_json(path)?).with_context(|| path.display().to_string())
    }

    pub fn from_json(json: &Value) -> Result<Self> {
        let f = Fields(json);
        f.only("_class_name", &Value::from("QwenImage21Transformer2DModel"))?;
        f.only("patch_size", &Value::from(1))?;
        f.only("causal_condition", &Value::from(true))?;
        let axes = f.list("axes_dims_rope")?;
        let in_channels = f.usize("in_channels")?;
        let c = Self {
            in_channels,
            out_channels: match f.get("out_channels") {
                Some(_) => f.usize("out_channels")?,
                None => in_channels,
            },
            n_layers: f.usize("num_layers")?,
            n_heads: f.usize("num_attention_heads")?,
            head_dim: f.usize("attention_head_dim")?,
            context_dim: f.usize("context_in_dim")?,
            mlp_ratio: f.usize("mlp_ratio")?,
            axes_dims: axes
                .try_into()
                .map_err(|a| anyhow!("config: axes_dims_rope = {a:?}, expected three"))?,
            eps: f.f64("eps", 1e-6)? as f32,
        };
        c.validate()?;
        Ok(c)
    }

    /// The settings of a single-file checkpoint: the sizes its tensors show, and the published
    /// ones for the rest.
    pub fn infer(ck: &Checkpoint) -> Result<Self> {
        let size = |name: &str, axis: usize| -> Result<usize> {
            let s = ck.shape(name)?;
            let d = s.get(axis).copied();
            d.with_context(|| format!("{name} has shape {s:?}"))
        };
        let dim = size("img_in.weight", 0)?;
        let head_dim = size("transformer_blocks.0.attn.norm_q.weight", 0)?;
        ensure!(dim > 0 && head_dim > 0, "a tensor without values");
        let c = Self {
            in_channels: size("img_in.weight", 1)?,
            out_channels: size("proj_out.weight", 0)?,
            n_layers: ck.count("transformer_blocks"),
            n_heads: dim / head_dim,
            head_dim,
            context_dim: size("txt_in.in_layer.weight", 1)?,
            mlp_ratio: size("transformer_blocks.0.img_mlp.out.weight", 1)? / dim,
            axes_dims: [16, 56, 56],
            eps: 1e-6,
        };
        c.validate().context("not a Qwen-Image 2.1 transformer")?;
        Ok(c)
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.axes_dims.iter().sum::<usize>() == self.head_dim
                && self.axes_dims.iter().all(|d| d.is_multiple_of(2)),
            "config: axes_dims_rope {:?} do not make up the head size {}",
            self.axes_dims,
            self.head_dim
        );
        ensure!(
            self.n_layers > 0 && self.n_heads > 0 && self.mlp_ratio > 0,
            "config: no layers, no heads or no feed-forward"
        );
        ensure!(self.eps > 0.0, "config: eps must be positive");
        Ok(())
    }

    pub fn dim(&self) -> usize {
        self.n_heads * self.head_dim
    }
}

/// The noise levels: `scheduler/scheduler_config.json` and `sample_sigmas` of
/// `model_index.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct Schedule {
    /// The levels the checkpoint was distilled for.
    pub fixed: Option<Vec<f32>>,
    pub shift: Shift,
    /// Stretch the levels so that the last one is this.
    pub terminal: Option<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Shift {
    Fixed(f32),
    /// By the number of image tokens, linearly from `base` to `max`.
    Dynamic {
        base_len: f64,
        max_len: f64,
        base: f64,
        max: f64,
    },
}

impl Schedule {
    /// That of Qwen-Image-2.1, for 40 steps or so.
    pub fn base() -> Self {
        Self {
            fixed: None,
            shift: Shift::Dynamic {
                base_len: 256.0,
                max_len: 8192.0,
                base: 0.5,
                max: 0.9,
            },
            terminal: Some(0.02),
        }
    }

    /// That of Qwen-Image-2.1-Turbo, in 8 steps.
    pub fn turbo() -> Self {
        Self {
            fixed: Some(vec![
                1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568,
            ]),
            shift: Shift::Fixed(1.0),
            terminal: None,
        }
    }

    /// Of a repository: `scheduler` is its scheduler_config.json, `index` its model_index.json.
    pub fn from_json(scheduler: &Value, index: Option<&Value>) -> Result<Self> {
        let f = Fields(scheduler);
        f.only(
            "_class_name",
            &Value::from("FlowMatchEulerDiscreteScheduler"),
        )?;
        f.only("num_train_timesteps", &Value::from(1000))?;
        for key in [
            "invert_sigmas",
            "use_karras_sigmas",
            "use_exponential_sigmas",
            "use_beta_sigmas",
            "stochastic_sampling",
        ] {
            f.only(key, &Value::from(false))?;
        }
        let shift = if f.get("use_dynamic_shifting") == Some(&Value::from(true)) {
            f.only("time_shift_type", &Value::from("exponential"))?;
            Shift::Dynamic {
                base_len: f.f64("base_image_seq_len", 256.0)?,
                max_len: f.f64("max_image_seq_len", 4096.0)?,
                base: f.f64("base_shift", 0.5)?,
                max: f.f64("max_shift", 1.15)?,
            }
        } else {
            let shift = f.f64("shift", 1.0)? as f32;
            ensure!(shift > 0.0, "config: shift is {shift}");
            Shift::Fixed(shift)
        };
        let terminal = f.f64("shift_terminal", 0.0)? as f32;
        ensure!(
            (0.0..1.0).contains(&terminal),
            "config: shift_terminal is {terminal}"
        );
        let fixed = match index.and_then(|i| Fields(i).get("sample_sigmas").cloned()) {
            None => None,
            Some(v) => {
                let list: Option<Vec<f32>> = v
                    .as_array()
                    .and_then(|l| l.iter().map(|v| Some(v.as_f64()? as f32)).collect());
                let list =
                    list.filter(|l| !l.is_empty() && l.iter().all(|s| *s > 0.0 && *s <= 1.0));
                Some(list.with_context(|| format!("config: sample_sigmas = {v}"))?)
            }
        };
        Ok(Self {
            fixed,
            shift,
            terminal: (terminal > 0.0).then_some(terminal),
        })
    }

    /// Steps when none are asked for.
    pub fn default_steps(&self) -> usize {
        self.fixed.as_ref().map_or(40, Vec::len)
    }

    /// The noise levels of `steps` steps for `tokens` image tokens, and the final 0. A number of
    /// steps other than that of the checkpoint's own levels takes evenly spaced ones.
    pub fn sigmas(&self, steps: usize, tokens: usize) -> Vec<f32> {
        let mut out: Vec<f32> = match &self.fixed {
            Some(s) if s.len() == steps => s.clone(),
            _ => {
                // np.linspace(1, 1 / steps, steps)
                let gap = (1.0 / steps as f64 - 1.0) / steps.saturating_sub(1).max(1) as f64;
                (0..steps).map(|i| (1.0 + gap * i as f64) as f32).collect()
            }
        };
        for s in &mut out {
            *s = match self.shift {
                Shift::Fixed(k) => k * *s / (1.0 + (k - 1.0) * *s),
                Shift::Dynamic {
                    base_len,
                    max_len,
                    base,
                    max,
                } => {
                    let slope = (max - base) / (max_len - base_len);
                    let mu = tokens as f64 * slope + (base - slope * base_len);
                    let mu = mu.exp() as f32;
                    mu / (mu + (1.0 / *s - 1.0))
                }
            };
        }
        if let (Some(end), Some(&last)) = (self.terminal, out.last())
            && last < 1.0
        {
            let scale = (1.0 - last) / (1.0 - end);
            out.iter_mut().for_each(|s| *s = 1.0 - (1.0 - *s) / scale);
        }
        out.push(0.0);
        out
    }
}

/// The autoencoder (`vae/config.json`).
#[derive(Clone, Debug, PartialEq)]
pub struct VaeConfig {
    pub encoder_dim: usize,
    pub decoder_dim: usize,
    pub z_dim: usize,
    /// Channels of every level, in units of the dimensions above.
    pub dim_mult: Vec<usize>,
    pub num_res_blocks: usize,
    /// Levels that halved the number of frames when the model was one of video.
    pub temporal: Vec<bool>,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
}

/// Channels of a picture: red, green, blue and opacity.
pub const CHANNELS: usize = 4;

/// Pixels per latent pixel, in each direction.
pub const SCALE: usize = 16;

impl VaeConfig {
    /// The settings of Qwen-Image-2.1 and its Turbo.
    #[allow(clippy::approx_constant)] // One of the means happens to be close to one.
    pub fn published() -> Self {
        Self {
            encoder_dim: 96,
            decoder_dim: 144,
            z_dim: 64,
            dim_mult: vec![1, 2, 4, 8, 8],
            num_res_blocks: 2,
            temporal: vec![false, true, true, true],
            mean: vec![
                0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722, 1.8873,
                -1.7177, -0.651, 0.2732, 0.7562, -0.6163, -1.0277, 3.8363, 2.021, 0.0472, 0.932,
                2.0087, 2.4954, -0.1391, -1.4249, 1.8464, -0.5236, 1.2826, 3.7046, -1.3035, 2.7286,
                -1.4518, -1.9036, -1.9955, -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751,
                -0.1076, 1.7376, -1.0914, -1.9435, -0.2784, -1.368, 0.4809, -0.4433, 0.3764,
                0.5729, -2.0595, 1.096, -1.326, -2.0211, -5.0179, 0.5275, 4.0162, 1.8505, 0.3026,
                1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
            ],
            std: vec![
                3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.791, 3.0785, 3.65,
                3.9308, 3.0904, 2.8778, 3.7675, 3.732, 5.0756, 3.2864, 4.0397, 3.1317, 4.0443,
                2.9249, 3.9454, 3.0988, 4.2489, 3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.283,
                3.5694, 4.2467, 3.9037, 3.2947, 5.077, 3.5075, 3.27, 3.4767, 2.8063, 5.1125,
                3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875, 3.9624, 4.0168,
                3.5643, 4.055, 5.5614, 4.2963, 4.408, 3.4959, 3.8747, 3.7608, 3.5735, 3.149,
                3.7662, 3.6746, 3.4563, 3.8161,
            ],
        }
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        Self::from_json(&read_json(path)?).with_context(|| path.display().to_string())
    }

    pub fn from_json(json: &Value) -> Result<Self> {
        let f = Fields(json);
        f.only("_class_name", &Value::from("AutoencoderKLQwenImage21"))?;
        f.only("is_residual", &Value::from(true))?;
        f.only("in_channels", &Value::from(CHANNELS))?;
        f.only("out_channels", &Value::from(CHANNELS))?;
        f.only("scale_factor_spatial", &Value::from(SCALE))?;
        f.only("attn_scales", &Value::Array(Vec::new()))?;
        f.only("patch_size", &Value::from(1))?;
        let floats = |key: &str| -> Result<Vec<f32>> {
            let list = f.get(key).and_then(Value::as_array);
            list.and_then(|l| l.iter().map(|v| Some(v.as_f64()? as f32)).collect())
                .with_context(|| format!("config: {key} is missing or not a list of numbers"))
        };
        let encoder_dim = f.usize("base_dim")?;
        let temporal = f.get("temperal_downsample").and_then(Value::as_array);
        let c = Self {
            encoder_dim,
            decoder_dim: match f.get("decoder_base_dim") {
                Some(_) => f.usize("decoder_base_dim")?,
                None => encoder_dim,
            },
            z_dim: f.usize("z_dim")?,
            dim_mult: f.list("dim_mult")?,
            num_res_blocks: f.usize("num_res_blocks")?,
            temporal: temporal
                .and_then(|l| l.iter().map(Value::as_bool).collect())
                .context(
                    "config: temperal_downsample is missing or not a list of true and false",
                )?,
            mean: floats("latents_mean")?,
            std: floats("latents_std")?,
        };
        c.validate()?;
        Ok(c)
    }

    fn validate(&self) -> Result<()> {
        let levels = self.dim_mult.len();
        if levels == 0 || 1 << (levels - 1) != SCALE || self.temporal.len() != levels - 1 {
            bail!(
                "config: {levels} levels and {} between them, expected 5 and 4",
                self.temporal.len()
            );
        }
        ensure!(
            self.dim_mult.iter().all(|&m| (1..=64).contains(&m)),
            "config: dim_mult is {:?}",
            self.dim_mult
        );
        ensure!(
            self.mean.len() == self.z_dim && self.std.len() == self.z_dim,
            "config: {} means and {} deviations for {} channels",
            self.mean.len(),
            self.std.len(),
            self.z_dim
        );
        ensure!(
            self.std.iter().all(|s| *s > 0.0),
            "config: latents_std must be positive"
        );
        // The shortcuts around the levels repeat or average whole channels.
        let widths = |dim: usize, order: &[usize]| -> Vec<usize> {
            let first = order.first().copied().unwrap_or(1);
            let all = std::iter::once(first).chain(order.iter().copied());
            all.map(|m| m * dim).collect()
        };
        let up: Vec<usize> = self.dim_mult.iter().rev().copied().collect();
        let up = widths(self.decoder_dim, &up);
        let mut down = widths(self.encoder_dim, &self.dim_mult);
        down[0] = self.encoder_dim;
        for i in 0..levels - 1 {
            let t = |on: bool| if on { 2 } else { 1 };
            let (u, d) = (t(self.temporal[levels - 2 - i]), t(self.temporal[i]));
            ensure!(
                (up[i + 1] * 4 * u).is_multiple_of(up[i])
                    && (down[i] * 4 * d).is_multiple_of(down[i + 1]),
                "config: the widths of level {i} do not divide each other"
            );
        }
        ensure!(
            down[levels - 1].is_multiple_of(down[levels]),
            "config: the widths of the last level differ"
        );
        Ok(())
    }

    /// Channels before the first level and after each, from the latent image up.
    pub fn decoder_dims(&self) -> Vec<usize> {
        let last = self.dim_mult.last().copied().unwrap_or(1);
        let up = self.dim_mult.iter().rev().copied();
        std::iter::once(last)
            .chain(up)
            .map(|m| m * self.decoder_dim)
            .collect()
    }

    /// The same from the picture down.
    pub fn encoder_dims(&self) -> Vec<usize> {
        std::iter::once(1)
            .chain(self.dim_mult.iter().copied())
            .map(|m| m * self.encoder_dim)
            .collect()
    }
}
