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

//! Settings of the published `config.json` files, and those of files that have none.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rlx_z_image::Shift;
use rlx_z_image::checkpoint::Checkpoint;
use rlx_z_image::config::{Fields, read_json};
use serde_json::Value;

/// Pixels of the picture per latent pixel, in each direction.
pub const SCALE: usize = 8;
/// Latent pixels per token, in each direction.
pub const PATCH: usize = 2;

/// The layers of the text encoder after which its states are read.
pub const TAPS: [usize; 12] = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35];

/// The diffusion transformer (`transformer/config.json`).
#[derive(Clone, Debug, PartialEq)]
pub struct TransformerConfig {
    /// Values per token of the picture.
    pub in_channels: usize,
    pub n_layers: usize,
    pub head_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub ff_dim: usize,
    /// Size of the sinusoidal embedding of the time.
    pub time_dim: usize,
    pub text_dim: usize,
    /// Layers of the text encoder it reads.
    pub text_taps: usize,
    pub text_heads: usize,
    pub text_kv_heads: usize,
    pub text_ff_dim: usize,
    pub n_layerwise: usize,
    pub n_refiner: usize,
    pub axes_dims: [usize; 3],
    pub rope_theta: f64,
    pub eps: f32,
}

impl TransformerConfig {
    pub fn from_file(path: &Path) -> Result<Self> {
        Self::from_json(&read_json(path)?).with_context(|| path.display().to_string())
    }

    pub fn from_json(json: &Value) -> Result<Self> {
        let f = Fields(json);
        f.only("_class_name", &Value::from("Krea2Transformer2DModel"))?;
        let axes = f.list("axes_dims_rope")?;
        let axes_dims = axes
            .try_into()
            .map_err(|l| anyhow::anyhow!("config: axes_dims_rope = {l:?}, expected three"))?;
        let c = Self {
            in_channels: f.usize("in_channels")?,
            n_layers: f.usize("num_layers")?,
            head_dim: f.usize("attention_head_dim")?,
            n_heads: f.usize("num_attention_heads")?,
            n_kv_heads: f.usize("num_key_value_heads")?,
            ff_dim: f.usize("intermediate_size")?,
            time_dim: f.usize("timestep_embed_dim")?,
            text_dim: f.usize("text_hidden_dim")?,
            text_taps: f.usize("num_text_layers")?,
            text_heads: f.usize("text_num_attention_heads")?,
            text_kv_heads: f.usize("text_num_key_value_heads")?,
            text_ff_dim: f.usize("text_intermediate_size")?,
            n_layerwise: f.usize("num_layerwise_text_blocks")?,
            n_refiner: f.usize("num_refiner_text_blocks")?,
            axes_dims,
            rope_theta: f.f64("rope_theta", 1000.0)?,
            eps: f.f64("norm_eps", 1e-5)? as f32,
        };
        c.validate()?;
        Ok(c)
    }

    /// The settings of a single file: the sizes its tensors show, and the published ones for the
    /// rest.
    pub(crate) fn infer(ck: &Checkpoint) -> Result<Self> {
        let shape = |name: &str| -> Result<[usize; 2]> {
            let s = ck.shape(name)?;
            s.try_into()
                .with_context(|| format!("{name} has shape {s:?}, expected a matrix"))
        };
        let read = || -> Result<Self> {
            let [dim, in_channels] = shape("img_in.weight")?;
            let [ff_dim, _] = shape("transformer_blocks.0.ff.gate.weight")?;
            let [kv, _] = shape("transformer_blocks.0.attn.to_k.weight")?;
            let [_, time_dim] = shape("time_embed.linear_1.weight")?;
            let [_, text_taps] = shape("text_fusion.projector.weight")?;
            let [_, text_dim] = shape("txt_in.linear_1.weight")?;
            let text = "text_fusion.layerwise_blocks.0";
            let [text_ff_dim, _] = shape(&format!("{text}.ff.gate.weight"))?;
            let [text_kv, _] = shape(&format!("{text}.attn.to_k.weight"))?;
            let head_dim = 128;
            let c = Self {
                in_channels,
                n_layers: ck.count("transformer_blocks"),
                head_dim,
                n_heads: dim / head_dim,
                n_kv_heads: kv / head_dim,
                ff_dim,
                time_dim,
                text_dim,
                text_taps,
                text_heads: text_dim / head_dim,
                text_kv_heads: text_kv / head_dim,
                text_ff_dim,
                n_layerwise: ck.count("text_fusion.layerwise_blocks"),
                n_refiner: ck.count("text_fusion.refiner_blocks"),
                axes_dims: [32, 48, 48],
                rope_theta: 1000.0,
                eps: 1e-5,
            };
            c.validate()?;
            Ok(c)
        };
        read().context("not a Krea 2 transformer")
    }

    fn validate(&self) -> Result<()> {
        for (heads, kv, what) in [
            (self.n_heads, self.n_kv_heads, "picture"),
            (self.text_heads, self.text_kv_heads, "text"),
        ] {
            ensure!(
                kv > 0 && heads > 0 && heads.is_multiple_of(kv),
                "config: {heads} {what} heads for {kv} key-value heads"
            );
        }
        ensure!(
            self.text_dim.is_multiple_of(self.text_heads),
            "config: text_hidden_dim {} is not a multiple of {} heads",
            self.text_dim,
            self.text_heads
        );
        ensure!(
            self.axes_dims.iter().sum::<usize>() == self.head_dim
                && self.axes_dims.iter().all(|d| d.is_multiple_of(2)),
            "config: axes_dims_rope {:?} do not make up the head size {}",
            self.axes_dims,
            self.head_dim
        );
        ensure!(
            self.in_channels.is_multiple_of(PATCH * PATCH) && self.in_channels > 0,
            "config: in_channels {} is not a multiple of {}",
            self.in_channels,
            PATCH * PATCH
        );
        ensure!(
            self.n_layers > 0 && self.time_dim.is_multiple_of(2),
            "config: {} layers, timestep_embed_dim {}",
            self.n_layers,
            self.time_dim
        );
        ensure!(
            self.eps > 0.0 && self.rope_theta > 0.0,
            "config: norm_eps and rope_theta must be positive"
        );
        Ok(())
    }

    pub fn dim(&self) -> usize {
        self.head_dim * self.n_heads
    }

    /// Channels of a latent pixel.
    pub fn latent_channels(&self) -> usize {
        self.in_channels / (PATCH * PATCH)
    }
}

/// The noise levels, and the settings a model is made for.
#[derive(Clone, Debug, PartialEq)]
pub struct Schedule {
    shift: Shift,
    turbo: bool,
}

impl Schedule {
    /// Krea 2 Raw: 28 steps, guidance 4.5, noise levels by the size of the picture.
    pub fn raw() -> Self {
        Self {
            shift: Shift::Dynamic {
                base_len: 256.0,
                max_len: 6400.0,
                base: 0.5,
                max: 1.15,
                exponential: true,
            },
            turbo: false,
        }
    }

    /// Krea 2 Turbo: 8 steps without guidance.
    pub fn turbo() -> Self {
        Self {
            // The shift for pictures of any size.
            shift: Shift::Dynamic {
                base_len: 256.0,
                max_len: 6400.0,
                base: 1.15,
                max: 1.15,
                exponential: true,
            },
            turbo: true,
        }
    }

    /// From `scheduler_config.json` and `model_index.json`.
    pub fn from_json(scheduler: &Value, index: &Value) -> Result<Self> {
        let distilled = match Fields(index).get("is_distilled") {
            None => false,
            Some(v) => v
                .as_bool()
                .context("model_index.json: is_distilled is neither true nor false")?,
        };
        let shift = Shift::from_json(scheduler)?;
        let Shift::Dynamic {
            base,
            max,
            exponential,
            ..
        } = shift
        else {
            bail!("config: use_dynamic_shifting must be true");
        };
        if distilled {
            // The pipeline fixes mu; the kind of the shift is the scheduler's.
            let mut turbo = Self::turbo();
            if let Shift::Dynamic { exponential: e, .. } = &mut turbo.shift {
                *e = exponential;
            }
            return Ok(turbo);
        }
        // The pipeline's defaults, which are not those of the scheduler.
        let f = Fields(scheduler);
        let max_len = f.f64("max_image_seq_len", 6400.0)?;
        let base_len = f.f64("base_image_seq_len", 256.0)?;
        ensure!(
            max_len > base_len,
            "config: max_image_seq_len {max_len} is not above base_image_seq_len {base_len}"
        );
        Ok(Self {
            shift: Shift::Dynamic {
                base_len,
                max_len,
                base,
                max,
                exponential,
            },
            turbo: false,
        })
    }

    pub fn name(&self) -> &'static str {
        if self.turbo { "Turbo" } else { "Raw" }
    }

    pub fn default_steps(&self) -> usize {
        if self.turbo { 8 } else { 28 }
    }

    /// Krea's scale: 0 is off.
    pub fn default_guidance(&self) -> f32 {
        if self.turbo { 0.0 } else { 4.5 }
    }

    /// The noise levels of `steps` steps for a picture of `tokens` tokens, and the final 0.
    pub fn sigmas(&self, steps: usize, tokens: usize) -> Vec<f32> {
        self.shift.sigmas(steps, tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn published() -> Value {
        json!({"_class_name": "Krea2Transformer2DModel", "in_channels": 64, "num_layers": 28,
            "attention_head_dim": 128, "num_attention_heads": 48, "num_key_value_heads": 12,
            "intermediate_size": 16384, "timestep_embed_dim": 256, "text_hidden_dim": 2560,
            "num_text_layers": 12, "text_num_attention_heads": 20,
            "text_num_key_value_heads": 20, "text_intermediate_size": 6912,
            "num_layerwise_text_blocks": 2, "num_refiner_text_blocks": 2,
            "axes_dims_rope": [32, 48, 48], "rope_theta": 1000.0, "norm_eps": 1e-5})
    }

    #[test]
    fn unsupported_settings_are_errors() {
        let c = TransformerConfig::from_json(&published()).unwrap();
        assert_eq!((c.dim(), c.latent_channels()), (6144, 16));
        for (key, value) in [
            ("_class_name", json!("Krea1Transformer2DModel")),
            ("num_key_value_heads", json!(7)),
            ("num_key_value_heads", json!(0)),
            ("text_num_attention_heads", json!(24)),
            ("axes_dims_rope", json!([32, 48])),
            ("axes_dims_rope", json!([32, 48, 50])),
            ("in_channels", json!(63)),
            ("num_layers", json!(-1)),
            ("timestep_embed_dim", json!(255)),
            ("norm_eps", json!(0)),
        ] {
            let mut json = published();
            json[key] = value;
            assert!(TransformerConfig::from_json(&json).is_err(), "{key}");
        }
    }

    #[test]
    fn schedules_of_repositories() {
        let scheduler = json!({"_class_name": "FlowMatchEulerDiscreteScheduler",
            "use_dynamic_shifting": true, "time_shift_type": "exponential"});
        let of = |index: Value| Schedule::from_json(&scheduler, &index);
        assert_eq!(
            of(json!({"is_distilled": true})).unwrap(),
            Schedule::turbo()
        );
        assert_eq!(of(json!({"is_distilled": false})).unwrap(), Schedule::raw());
        assert!(of(json!({"is_distilled": "yes"})).is_err());
        // A linear shift stays linear, whatever the model.
        let mut linear = scheduler.clone();
        linear["time_shift_type"] = json!("linear");
        for (distilled, mu) in [(true, 1.15f32), (false, 0.5)] {
            let index = json!({"is_distilled": distilled});
            let s = Schedule::from_json(&linear, &index).unwrap().sigmas(2, 256);
            let want = mu / (mu + 1.0);
            assert!((s[1] - want).abs() < 1e-6, "{distilled}: {} {want}", s[1]);
        }
        let fixed = json!({"_class_name": "FlowMatchEulerDiscreteScheduler", "shift": 3.0});
        assert!(Schedule::from_json(&fixed, &json!({})).is_err());
    }
}
