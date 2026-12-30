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

//! The settings of the networks, from their `config.json` or, for a single file, as published.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rlx_clip::{Activation, TextConfig};
use serde_json::{Map, Value};

use crate::names::UnetShape;

/// Read a JSON object.
pub(crate) fn object(path: &Path) -> Result<Map<String, Value>> {
    let context = || format!("reading {}", path.display());
    let text = std::fs::read_to_string(path).with_context(context)?;
    match serde_json::from_str(&text).with_context(context)? {
        Value::Object(o) => Ok(o),
        _ => bail!("{}: not a JSON object", path.display()),
    }
}

/// The value of a key that is there and not null.
pub(crate) fn get<'a>(json: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
    json.get(key).filter(|v| !v.is_null())
}

fn size(json: &Map<String, Value>, key: &str) -> Result<usize> {
    let v = get(json, key).and_then(Value::as_u64);
    let v = v.with_context(|| format!("{key} is missing or not a number"))?;
    ensure!((1..=1 << 20).contains(&v), "{key} is {v}");
    Ok(v as usize)
}

/// One number per level, or one for all of them.
fn sizes(json: &Map<String, Value>, key: &str, levels: usize) -> Result<Vec<usize>> {
    let v = get(json, key).with_context(|| format!("{key} is missing"))?;
    let one = |v: &Value| {
        let n = v.as_u64().filter(|n| (1..=1 << 20).contains(n));
        n.map(|n| n as usize)
            .with_context(|| format!("{key} is {v}, expected a number per level"))
    };
    let all = match v {
        Value::Array(a) => a.iter().map(one).collect::<Result<Vec<_>>>()?,
        v => vec![one(v)?; levels],
    };
    ensure!(
        all.len() == levels,
        "{key} has {} numbers for {levels} levels",
        all.len()
    );
    Ok(all)
}

/// Keys that must have this value if they are there: other values change the network.
fn only(json: &Map<String, Value>, fixed: &[(&str, Value)]) -> Result<()> {
    for (key, want) in fixed {
        if let Some(v) = get(json, key) {
            let same = match (v.as_f64(), want.as_f64()) {
                (Some(a), Some(b)) => a == b,
                _ => v == want,
            };
            ensure!(same, "{key} {v} is not supported, only {want}");
        }
    }
    Ok(())
}

/// Keys that must be missing, null or false.
fn off(json: &Map<String, Value>, keys: &[&str]) -> Result<()> {
    for key in keys {
        if let Some(v) = get(json, key) {
            ensure!(v == &Value::Bool(false), "{key} {v} is not supported");
        }
    }
    Ok(())
}

/// Which levels have attention, from the names of their blocks.
fn blocks(json: &Map<String, Value>, key: &str, plain: &str, cross: &str) -> Result<Vec<bool>> {
    let list = get(json, key).and_then(Value::as_array);
    let list = list.with_context(|| format!("{key} is missing"))?;
    list.iter()
        .map(|v| match v.as_str() {
            Some(s) if s == plain => Ok(false),
            Some(s) if s == cross => Ok(true),
            _ => bail!("{key} {v} is not supported"),
        })
        .collect()
}

/// The UNet.
#[derive(Clone, Debug, PartialEq)]
pub struct UnetConfig {
    pub channels: Vec<usize>,
    /// Which levels have attention, on the way down and on the way up.
    pub down_attention: Vec<bool>,
    pub up_attention: Vec<bool>,
    /// Transformer blocks of each attention, per level on the way down.
    pub depth: Vec<usize>,
    pub heads: Vec<usize>,
    pub layers: usize,
    pub latent_channels: usize,
    /// Width of the text.
    pub context: usize,
    /// Width of the pooled text and the six (or five) sizes.
    pub added: usize,
    /// Width of each size.
    pub size_embed: usize,
    pub groups: usize,
    pub eps: f32,
}

impl UnetConfig {
    /// Stable Diffusion XL.
    pub fn base() -> Self {
        Self {
            channels: vec![320, 640, 1280],
            down_attention: vec![false, true, true],
            up_attention: vec![true, true, false],
            depth: vec![1, 2, 10],
            heads: vec![5, 10, 20],
            layers: 2,
            latent_channels: 4,
            context: 2048,
            added: 2816,
            size_embed: 256,
            groups: 32,
            eps: 1e-5,
        }
    }

    /// The refiner.
    pub fn refiner() -> Self {
        Self {
            channels: vec![384, 768, 1536, 1536],
            down_attention: vec![false, true, true, false],
            up_attention: vec![false, true, true, false],
            depth: vec![4; 4],
            heads: vec![6, 12, 24, 24],
            context: 1280,
            added: 2560,
            ..Self::base()
        }
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        Self::from_json(&object(path)?).with_context(|| path.display().to_string())
    }

    pub fn from_json(j: &Map<String, Value>) -> Result<Self> {
        only(
            j,
            &[
                ("_class_name", "UNet2DConditionModel".into()),
                ("act_fn", "silu".into()),
                ("addition_embed_type", "text_time".into()),
                ("attention_type", "default".into()),
                ("conv_in_kernel", 3.into()),
                ("conv_out_kernel", 3.into()),
                ("downsample_padding", 1.into()),
                ("dropout", 0.0.into()),
                ("flip_sin_to_cos", true.into()),
                ("freq_shift", 0.into()),
                ("mid_block_scale_factor", 1.into()),
                ("mid_block_type", "UNetMidBlock2DCrossAttn".into()),
                ("resnet_out_scale_factor", 1.into()),
                ("resnet_time_scale_shift", "default".into()),
                ("time_embedding_type", "positional".into()),
                ("use_linear_projection", true.into()),
            ],
        )?;
        for key in ["addition_embed_type", "use_linear_projection"] {
            ensure!(get(j, key).is_some(), "{key} is missing: not an SDXL UNet");
        }
        off(
            j,
            &[
                "center_input_sample",
                "class_embed_type",
                "class_embeddings_concat",
                "cross_attention_norm",
                "dual_cross_attention",
                "encoder_hid_dim",
                "encoder_hid_dim_type",
                "mid_block_only_cross_attention",
                "num_attention_heads",
                "num_class_embeds",
                "only_cross_attention",
                "resnet_skip_time_act",
                "reverse_transformer_layers_per_block",
                "time_cond_proj_dim",
                "time_embedding_act_fn",
                "time_embedding_dim",
                "timestep_post_act",
            ],
        )?;
        let channels = get(j, "block_out_channels").and_then(Value::as_array);
        let levels = channels.map_or(0, Vec::len);
        ensure!((1..=8).contains(&levels), "block_out_channels");
        let latent_channels = size(j, "in_channels")?;
        ensure!(
            size(j, "out_channels")? == latent_channels,
            "in_channels {latent_channels} with out_channels {}: inpainting and editing models \
             are not supported",
            size(j, "out_channels")?
        );
        let c = Self {
            channels: sizes(j, "block_out_channels", levels)?,
            down_attention: blocks(j, "down_block_types", "DownBlock2D", "CrossAttnDownBlock2D")?,
            up_attention: blocks(j, "up_block_types", "UpBlock2D", "CrossAttnUpBlock2D")?,
            depth: sizes(j, "transformer_layers_per_block", levels)?,
            // In diffusers' files this is the number of heads, whatever its name says.
            heads: sizes(j, "attention_head_dim", levels)?,
            layers: size(j, "layers_per_block")?,
            latent_channels,
            context: size(j, "cross_attention_dim")?,
            added: size(j, "projection_class_embeddings_input_dim")?,
            size_embed: size(j, "addition_time_embed_dim")?,
            groups: get(j, "norm_num_groups").map_or(Ok(32), |_| size(j, "norm_num_groups"))?,
            eps: match get(j, "norm_eps") {
                None => 1e-5,
                Some(v) => {
                    let eps = v.as_f64().filter(|&e| e > 0.0 && e < 1.0);
                    eps.with_context(|| format!("norm_eps {v}"))? as f32
                }
            },
        };
        c.validate()?;
        Ok(c)
    }

    pub fn validate(&self) -> Result<()> {
        let n = self.channels.len();
        ensure!(
            n > 0
                && [&self.down_attention, &self.up_attention]
                    .iter()
                    .all(|a| a.len() == n)
                && [&self.depth, &self.heads].iter().all(|a| a.len() == n),
            "the levels of the UNet do not agree"
        );
        for (&c, &h) in self.channels.iter().zip(&self.heads) {
            ensure!(
                c.is_multiple_of(self.groups) && c.is_multiple_of(h),
                "{c} channels in {} groups and {h} heads",
                self.groups
            );
        }
        ensure!(
            self.size_embed.is_multiple_of(2) && self.channels[0].is_multiple_of(2),
            "odd width of a time embedding"
        );
        Ok(())
    }

    pub fn shape(&self) -> UnetShape {
        UnetShape {
            layers: self.layers,
            up_attention: self.up_attention.clone(),
        }
    }
}

/// The autoencoder.
#[derive(Clone, Debug, PartialEq)]
pub struct VaeConfig {
    pub channels: Vec<usize>,
    pub layers: usize,
    pub latent_channels: usize,
    pub groups: usize,
    pub scaling: f32,
}

impl VaeConfig {
    pub fn published() -> Self {
        Self {
            channels: vec![128, 256, 512, 512],
            layers: 2,
            latent_channels: 4,
            groups: 32,
            scaling: 0.13025,
        }
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        Self::from_json(&object(path)?).with_context(|| path.display().to_string())
    }

    pub fn from_json(j: &Map<String, Value>) -> Result<Self> {
        only(
            j,
            &[
                ("_class_name", "AutoencoderKL".into()),
                ("act_fn", "silu".into()),
                ("in_channels", 3.into()),
                ("out_channels", 3.into()),
                ("mid_block_add_attention", true.into()),
                ("use_quant_conv", true.into()),
                ("use_post_quant_conv", true.into()),
                ("shift_factor", 0.into()),
            ],
        )?;
        off(j, &["latents_mean", "latents_std"])?;
        let channels = get(j, "block_out_channels").and_then(Value::as_array);
        let levels = channels.map_or(0, Vec::len);
        for (key, plain) in [
            ("down_block_types", "DownEncoderBlock2D"),
            ("up_block_types", "UpDecoderBlock2D"),
        ] {
            ensure!(
                blocks(j, key, plain, "")?.len() == levels,
                "{key} for {levels} levels"
            );
        }
        let scaling = get(j, "scaling_factor").and_then(Value::as_f64);
        let c = Self {
            channels: sizes(j, "block_out_channels", levels)?,
            layers: size(j, "layers_per_block")?,
            latent_channels: size(j, "latent_channels")?,
            groups: get(j, "norm_num_groups").map_or(Ok(32), |_| size(j, "norm_num_groups"))?,
            scaling: scaling.context("scaling_factor is missing")? as f32,
        };
        ensure!(
            c.scaling.is_finite() && c.scaling > 0.0,
            "scaling_factor {}",
            c.scaling
        );
        ensure!(
            c.channels.iter().all(|n| n.is_multiple_of(c.groups)),
            "{:?} channels in {} groups",
            c.channels,
            c.groups
        );
        ensure!(
            c.channels.len() == 4,
            "{} levels: SDXL's autoencoder has 4, for 8 pixels per latent pixel",
            c.channels.len()
        );
        Ok(c)
    }
}

/// The published settings of the first text encoder, CLIP ViT-L.
pub fn clip_l() -> TextConfig {
    TextConfig {
        hidden_size: 768,
        intermediate_size: 3072,
        num_hidden_layers: 12,
        num_attention_heads: 12,
        hidden_act: Activation::QuickGelu,
        projection_dim: 768,
        eos_token_id: 2,
        ..TextConfig::default()
    }
}

/// The published settings of the second text encoder, OpenCLIP bigG.
pub fn clip_g() -> TextConfig {
    TextConfig {
        hidden_size: 1280,
        intermediate_size: 5120,
        num_hidden_layers: 32,
        num_attention_heads: 20,
        hidden_act: Activation::Gelu,
        projection_dim: 1280,
        eos_token_id: 2,
        ..TextConfig::default()
    }
}

/// The `config.json` of a text encoder.
pub fn text_config(path: &Path) -> Result<TextConfig> {
    let j = object(path)?;
    let context = || path.display().to_string();
    let kind = get(&j, "model_type").and_then(Value::as_str);
    ensure!(
        kind.is_none_or(|k| k == "clip_text_model"),
        "{}: model_type {kind:?}, expected clip_text_model",
        path.display()
    );
    off(&j, &["quantization_config"]).with_context(context)?;
    let c: TextConfig = serde_json::from_value(Value::Object(j)).with_context(context)?;
    c.validate().with_context(context)?;
    Ok(c)
}
