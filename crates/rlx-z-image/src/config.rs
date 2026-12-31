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

//! Settings of the published `config.json` files.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

use crate::checkpoint::Checkpoint;

#[doc(hidden)]
pub fn read_json(path: &Path) -> Result<Value> {
    let context = || format!("reading {}", path.display());
    let text = std::fs::read_to_string(path).with_context(context)?;
    serde_json::from_str(&text).with_context(context)
}

/// A JSON object whose missing and null entries have defaults.
#[doc(hidden)]
pub struct Fields<'a>(pub &'a Value);

impl Fields<'_> {
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.0.get(key).filter(|v| !v.is_null())
    }

    pub fn usize(&self, key: &str) -> Result<usize> {
        let v = self.get(key).and_then(Value::as_u64);
        let v = v.with_context(|| format!("config: {key} is missing or not a whole number"))?;
        // Keeps products of two sizes far from overflow.
        ensure!((1..=1 << 24).contains(&v), "config: {key} is {v}");
        Ok(v as usize)
    }

    pub fn f64(&self, key: &str, default: f64) -> Result<f64> {
        let Some(v) = self.get(key) else {
            return Ok(default);
        };
        let v = v
            .as_f64()
            .with_context(|| format!("config: {key} is not a number"))?;
        ensure!(v.is_finite(), "config: {key} is {v}");
        Ok(v)
    }

    pub fn list(&self, key: &str) -> Result<Vec<usize>> {
        let list = self.get(key).and_then(Value::as_array);
        let one = |v: &Value| usize::try_from(v.as_u64()?).ok().filter(|&n| n <= 1 << 24);
        list.and_then(|l| l.iter().map(one).collect())
            .with_context(|| format!("config: {key} is missing or not a list of whole numbers"))
    }

    /// Refuse a setting other than `value`; a missing one is fine.
    pub fn only(&self, key: &str, value: &Value) -> Result<()> {
        match self.get(key) {
            Some(v) if v != value => bail!("config: {key} = {v} is not supported, only {value}"),
            _ => Ok(()),
        }
    }
}

/// The diffusion transformer (`transformer/config.json`).
#[derive(Clone, Debug, PartialEq)]
pub struct TransformerConfig {
    pub in_channels: usize,
    pub dim: usize,
    pub n_layers: usize,
    pub n_refiner_layers: usize,
    pub n_heads: usize,
    pub norm_eps: f32,
    pub cap_feat_dim: usize,
    pub rope_theta: f64,
    pub t_scale: f32,
    pub axes_dims: [usize; 3],
    pub axes_lens: [usize; 3],
}

/// Pixels of the latent image per token, in each direction.
pub const PATCH: usize = 2;

impl TransformerConfig {
    pub fn from_file(path: &Path) -> Result<Self> {
        Self::from_json(&read_json(path)?).with_context(|| path.display().to_string())
    }

    pub fn from_json(json: &Value) -> Result<Self> {
        let f = Fields(json);
        for key in ["siglip_feat_dim", "control_layers_places"] {
            if f.get(key).is_some() {
                bail!("config: {key} is set: Z-Image Omni and ControlNet are not supported");
            }
        }
        f.only("all_patch_size", &Value::from(vec![PATCH]))?;
        f.only("all_f_patch_size", &Value::from(vec![1]))?;
        f.only("qk_norm", &Value::from(true))?;
        let n_heads = f.usize("n_heads")?;
        f.only("n_kv_heads", &Value::from(n_heads))?;
        let three = |key| -> Result<[usize; 3]> {
            let list = f.list(key)?;
            list.try_into()
                .map_err(|l| anyhow::anyhow!("config: {key} = {l:?}, expected three"))
        };
        let c = Self {
            in_channels: f.usize("in_channels")?,
            dim: f.usize("dim")?,
            n_layers: f.usize("n_layers")?,
            n_refiner_layers: f.usize("n_refiner_layers")?,
            n_heads,
            norm_eps: f.f64("norm_eps", 1e-5)? as f32,
            cap_feat_dim: f.usize("cap_feat_dim")?,
            rope_theta: f.f64("rope_theta", 256.0)?,
            t_scale: f.f64("t_scale", 1000.0)? as f32,
            axes_dims: three("axes_dims")?,
            axes_lens: three("axes_lens")?,
        };
        c.validate()?;
        Ok(c)
    }

    /// The settings of a single-file checkpoint: the sizes its tensors show, and Z-Image's
    /// published values for the rest.
    pub fn infer(ck: &Checkpoint) -> Result<Self> {
        let shape = |name: &str| -> Result<[usize; 2]> {
            let s = ck.shape(name)?;
            s.try_into()
                .with_context(|| format!("{name} has shape {s:?}, expected a matrix"))
        };
        let [dim, patch] = shape("x_embedder.weight")?;
        let [_, cap_feat_dim] = shape("cap_embedder.1.weight")?;
        let c = Self {
            in_channels: patch / (PATCH * PATCH),
            dim,
            n_layers: ck.count("layers"),
            n_refiner_layers: ck.count("noise_refiner"),
            n_heads: dim / 128,
            norm_eps: 1e-5,
            cap_feat_dim,
            rope_theta: 256.0,
            t_scale: 1000.0,
            axes_dims: [32, 48, 48],
            axes_lens: [1536, 512, 512],
        };
        c.validate().context("not a Z-Image transformer")?;
        Ok(c)
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.n_heads > 0 && self.dim.is_multiple_of(self.n_heads),
            "config: dim {} is not a multiple of n_heads {}",
            self.dim,
            self.n_heads
        );
        ensure!(
            self.axes_dims.iter().sum::<usize>() == self.head_dim()
                && self.axes_dims.iter().all(|d| d.is_multiple_of(2)),
            "config: axes_dims {:?} do not make up the head size {}",
            self.axes_dims,
            self.head_dim()
        );
        ensure!(
            self.in_channels > 0 && self.n_layers > 0 && self.n_refiner_layers > 0,
            "config: no channels or no layers"
        );
        ensure!(
            self.norm_eps > 0.0 && self.rope_theta > 0.0 && self.t_scale > 0.0,
            "config: norm_eps, rope_theta and t_scale must be positive"
        );
        Ok(())
    }

    pub fn head_dim(&self) -> usize {
        self.dim / self.n_heads
    }

    /// Hidden size of the feed-forward layers.
    pub fn ff_dim(&self) -> usize {
        // int(dim / 3 * 8)
        (self.dim as f64 / 3.0 * 8.0) as usize
    }

    /// Size of the vector that modulates the blocks.
    pub fn cond_dim(&self) -> usize {
        self.dim.min(256)
    }
}

/// The Qwen3 text encoder (`text_encoder/config.json`).
#[derive(Clone, Debug, PartialEq)]
pub struct TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub norm_eps: f32,
    pub rope_theta: f64,
}

impl TextConfig {
    pub fn from_file(path: &Path) -> Result<Self> {
        Self::from_json(&read_json(path)?).with_context(|| path.display().to_string())
    }

    /// Qwen3's settings, or those of the language model in Qwen3-VL's.
    pub fn from_json(json: &Value) -> Result<Self> {
        let top = Fields(json);
        let vl = top.get("text_config");
        let f = Fields(vl.unwrap_or(json));
        let kind = if vl.is_some() {
            "qwen3_vl_text"
        } else {
            "qwen3"
        };
        f.only("model_type", &Value::from(kind))?;
        f.only("hidden_act", &Value::from("silu"))?;
        f.only("attention_bias", &Value::from(false))?;
        f.only("use_sliding_window", &Value::from(false))?;
        // transformers 5 writes rope_theta inside rope_parameters.
        let mut rope_theta = f.f64("rope_theta", 10_000.0)?;
        for key in ["rope_scaling", "rope_parameters"] {
            if let Some(r) = f.get(key) {
                let r = Fields(r);
                r.only("rope_type", &Value::from("default"))?;
                r.only("type", &Value::from("default"))?;
                rope_theta = r.f64("rope_theta", rope_theta)?;
            }
        }
        let c = Self {
            vocab_size: f.usize("vocab_size")?,
            hidden_size: f.usize("hidden_size")?,
            intermediate_size: f.usize("intermediate_size")?,
            n_layers: f.usize("num_hidden_layers")?,
            n_heads: f.usize("num_attention_heads")?,
            n_kv_heads: f.usize("num_key_value_heads")?,
            head_dim: f.usize("head_dim")?,
            norm_eps: f.f64("rms_norm_eps", 1e-6)? as f32,
            rope_theta,
        };
        c.validate()?;
        Ok(c)
    }

    /// The settings of a single-file checkpoint: the sizes its tensors show, and those all
    /// published Qwen3 models share for the rest.
    pub fn infer(ck: &Checkpoint) -> Result<Self> {
        let size = |name: &str, axis: usize| -> Result<usize> {
            let s = ck.shape(name)?;
            let d = s.get(axis).copied();
            d.with_context(|| format!("{name} has shape {s:?}"))
        };
        let head_dim = 128;
        let c = Self {
            vocab_size: size("embed_tokens.weight", 0)?,
            hidden_size: size("embed_tokens.weight", 1)?,
            intermediate_size: size("layers.0.mlp.gate_proj.weight", 0)?,
            n_layers: ck.count("layers"),
            n_heads: size("layers.0.self_attn.q_proj.weight", 0)? / head_dim,
            n_kv_heads: size("layers.0.self_attn.k_proj.weight", 0)? / head_dim,
            head_dim,
            norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
        };
        c.validate().context("not a Qwen3 text encoder")?;
        Ok(c)
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.n_kv_heads > 0 && self.n_heads.is_multiple_of(self.n_kv_heads),
            "config: {} attention heads for {} key-value heads",
            self.n_heads,
            self.n_kv_heads
        );
        ensure!(
            self.n_heads > 0 && self.head_dim.is_multiple_of(2),
            "config: {} heads of size {}",
            self.n_heads,
            self.head_dim
        );
        ensure!(self.n_layers >= 2, "config: {} layers", self.n_layers);
        ensure!(
            self.norm_eps > 0.0 && self.rope_theta > 0.0,
            "config: rms_norm_eps and rope_theta must be positive"
        );
        Ok(())
    }
}

/// The noise schedule (`scheduler/scheduler_config.json`).
#[derive(Clone, Debug, PartialEq)]
pub enum Shift {
    Fixed(f32),
    /// By the number of image tokens, linearly from `base` to `max`.
    Dynamic {
        base_len: f64,
        max_len: f64,
        base: f64,
        max: f64,
        exponential: bool,
    },
}

impl Default for Shift {
    /// Z-Image-Turbo's.
    fn default() -> Self {
        Self::Fixed(3.0)
    }
}

impl Shift {
    pub fn from_file(path: &Path) -> Result<Self> {
        Self::from_json(&read_json(path)?).with_context(|| path.display().to_string())
    }

    pub fn from_json(json: &Value) -> Result<Self> {
        let f = Fields(json);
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
        if f.f64("shift_terminal", 0.0)? != 0.0 {
            bail!("config: shift_terminal is not supported");
        }
        if f.get("use_dynamic_shifting") != Some(&Value::from(true)) {
            let shift = f.f64("shift", 1.0)? as f32;
            ensure!(shift > 0.0, "config: shift is {shift}");
            return Ok(Self::Fixed(shift));
        }
        let exponential = match f.get("time_shift_type").and_then(Value::as_str) {
            None | Some("exponential") => true,
            Some("linear") => false,
            Some(other) => bail!("config: time_shift_type {other} is not supported"),
        };
        Ok(Self::Dynamic {
            base_len: f.f64("base_image_seq_len", 256.0)?,
            max_len: f.f64("max_image_seq_len", 4096.0)?,
            base: f.f64("base_shift", 0.5)?,
            max: f.f64("max_shift", 1.15)?,
            exponential,
        })
    }

    /// The noise levels of `steps` steps for `tokens` image tokens, and the final 0.
    pub fn sigmas(&self, steps: usize, tokens: usize) -> Vec<f32> {
        // torch.linspace(1, 1 / steps, steps)
        let (start, end) = (1.0f32, (1.0 / steps as f64) as f32);
        let step = (end - start) / steps.saturating_sub(1).max(1) as f32;
        let even = |i: usize| {
            if i < steps / 2 || steps == 1 {
                start + step * i as f32
            } else {
                end - step * (steps - i - 1) as f32
            }
        };
        let shifted = |s: f32| match *self {
            Self::Fixed(k) => k * s / (1.0 + (k - 1.0) * s),
            Self::Dynamic {
                base_len,
                max_len,
                base,
                max,
                exponential,
            } => {
                let slope = (max - base) / (max_len - base_len);
                let mu = tokens as f64 * slope + (base - slope * base_len);
                let mu = if exponential { mu.exp() } else { mu } as f32;
                mu / (mu + (1.0 / s - 1.0))
            }
        };
        (0..steps).map(|i| shifted(even(i))).chain([0.0]).collect()
    }
}

/// The autoencoder (`vae/config.json`), as rlx-flux2 describes it.
pub fn vae_config(path: &Path) -> Result<rlx_flux2::vae::Flux2VaeConfig> {
    let json = read_json(path)?;
    vae_config_from_json(&json).with_context(|| path.display().to_string())
}

pub fn vae_config_from_json(json: &Value) -> Result<rlx_flux2::vae::Flux2VaeConfig> {
    let f = Fields(json);
    f.only("_class_name", &Value::from("AutoencoderKL"))?;
    f.only("act_fn", &Value::from("silu"))?;
    f.only("in_channels", &Value::from(3))?;
    f.only("out_channels", &Value::from(3))?;
    for key in ["latents_mean", "latents_std"] {
        ensure!(f.get(key).is_none(), "config: {key} is not supported");
    }
    let blocks = f.list("block_out_channels")?;
    ensure!(
        blocks.len() == 4,
        "config: {} levels, the pipeline needs 4 (8 pixels per latent)",
        blocks.len()
    );
    f.only(
        "down_block_types",
        &Value::from(vec!["DownEncoderBlock2D"; 4]),
    )?;
    f.only("up_block_types", &Value::from(vec!["UpDecoderBlock2D"; 4]))?;
    let flag = |key: &str| f.get(key).and_then(Value::as_bool).unwrap_or(true);
    let c = rlx_flux2::vae::Flux2VaeConfig {
        in_channels: 3,
        out_channels: 3,
        latent_channels: f.usize("latent_channels")?,
        layers_per_block: f.usize("layers_per_block")?,
        norm_num_groups: f.usize("norm_num_groups")?,
        block_out_channels: blocks,
        act_fn: "silu".into(),
        batch_norm_eps: 1e-4,
        mid_block_add_attention: flag("mid_block_add_attention"),
        use_post_quant_conv: flag("use_post_quant_conv"),
        scaling_factor: f.f64("scaling_factor", 0.18215)? as f32,
        shift_factor: f.f64("shift_factor", 0.0)? as f32,
    };
    ensure!(c.scaling_factor > 0.0, "config: scaling_factor");
    let groups = c.norm_num_groups;
    ensure!(
        c.block_out_channels
            .iter()
            .all(|&b| b > 0 && b.is_multiple_of(groups)),
        "config: block_out_channels are not multiples of {groups}"
    );
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TURBO: &str = r#"{"_class_name": "ZImageTransformer2DModel", "all_f_patch_size": [1],
        "all_patch_size": [2], "axes_dims": [32, 48, 48], "axes_lens": [1536, 512, 512],
        "cap_feat_dim": 2560, "dim": 3840, "in_channels": 16, "n_heads": 30, "n_kv_heads": 30,
        "n_layers": 30, "n_refiner_layers": 2, "norm_eps": 1e-05, "qk_norm": true,
        "rope_theta": 256.0, "t_scale": 1000.0}"#;

    fn with(key: &str, value: Value) -> Value {
        let mut json: Value = serde_json::from_str(TURBO).unwrap();
        json[key] = value;
        json
    }

    #[test]
    fn published_transformer() {
        let c = TransformerConfig::from_json(&serde_json::from_str(TURBO).unwrap()).unwrap();
        assert_eq!((c.head_dim(), c.ff_dim(), c.cond_dim()), (128, 10240, 256));
    }

    #[test]
    fn unsupported_settings_are_errors() {
        for (key, value) in [
            ("siglip_feat_dim", Value::from(1152)),
            ("all_patch_size", Value::from(vec![2, 4])),
            ("qk_norm", Value::from(false)),
            ("n_kv_heads", Value::from(15)),
            ("n_heads", Value::from(7)),
            ("axes_dims", Value::from(vec![32, 48])),
            ("axes_dims", Value::from(vec![32, 48, 50])),
            ("dim", Value::from(-1)),
            ("n_layers", Value::from(0)),
            ("norm_eps", Value::from("small")),
        ] {
            let e = TransformerConfig::from_json(&with(key, value)).unwrap_err();
            assert!(!format!("{e:#}").is_empty(), "{key}");
        }
        for text in [
            r#"{"shift": 0}"#,
            r#"{"use_karras_sigmas": true}"#,
            r#"{"shift_terminal": 0.02}"#,
            r#"{"_class_name": "DDIMScheduler"}"#,
            r#"{"use_dynamic_shifting": true, "time_shift_type": "cubic"}"#,
        ] {
            assert!(Shift::from_json(&serde_json::from_str(text).unwrap()).is_err());
        }
    }
}
