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

//! Model configurations: read from `config.json`, or worked out from the
//! tensor shapes of a single-file checkpoint.

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

use crate::weights::Index;

/// Text tokens the transformer attends to; shorter prompts are zero-padded.
pub const TEXT_LEN: usize = 512;
/// Position limit of each rotary axis.
pub const MAX_POSITIONS: usize = 1024;

pub(crate) fn read_json(path: &Path) -> Result<Value> {
    let text = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_slice(&text).with_context(|| format!("parsing {}", path.display()))
}

/// Largest number a configuration may hold, so that products of sizes fit.
const MAX_SIZE: u64 = 1 << 20;

fn whole(v: &Value) -> Option<usize> {
    v.as_u64().filter(|n| *n <= MAX_SIZE).map(|n| n as usize)
}

fn int(v: &Value, key: &str) -> Result<usize> {
    whole(&v[key])
        .with_context(|| format!("config: `{key}` is not a whole number up to {MAX_SIZE}"))
}

fn is_absent(v: &Value, key: &str) -> bool {
    v.get(key).is_none_or(Value::is_null)
}

/// `WanTransformer3DModel`.
#[derive(Debug, Clone, PartialEq)]
pub struct TransformerConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub layers: usize,
    pub ffn_dim: usize,
    pub text_dim: usize,
    pub freq_dim: usize,
    pub eps: f32,
}

/// Height and width of a transformer patch, in latent pixels.
pub const PATCH: usize = 2;

impl TransformerConfig {
    pub fn dim(&self) -> usize {
        self.heads * self.head_dim
    }

    pub fn from_json(v: &Value) -> Result<Self> {
        let class = v["_class_name"].as_str().unwrap_or("WanTransformer3DModel");
        ensure!(
            class == "WanTransformer3DModel",
            "config: `{class}` is not supported (WanTransformer3DModel is)"
        );
        for key in ["image_dim", "added_kv_proj_dim", "pos_embed_seq_len"] {
            ensure!(
                is_absent(v, key),
                "config: `{key}` is set, which is the Wan 2.1 image-to-video model with a \
                 CLIP image encoder; it is not supported"
            );
        }
        ensure!(
            v["patch_size"] == serde_json::json!([1, PATCH, PATCH]),
            "config: patch_size {} is not [1, 2, 2]",
            v["patch_size"]
        );
        ensure!(
            v["qk_norm"] == "rms_norm_across_heads" && v["cross_attn_norm"] == true,
            "config: qk_norm {} / cross_attn_norm {} is not a published Wan model",
            v["qk_norm"],
            v["cross_attn_norm"]
        );
        let cfg = Self {
            in_channels: int(v, "in_channels")?,
            out_channels: int(v, "out_channels")?,
            heads: int(v, "num_attention_heads")?,
            head_dim: int(v, "attention_head_dim")?,
            layers: int(v, "num_layers")?,
            ffn_dim: int(v, "ffn_dim")?,
            text_dim: int(v, "text_dim")?,
            freq_dim: int(v, "freq_dim")?,
            eps: v["eps"].as_f64().unwrap_or(1e-6) as f32,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// From tensor shapes. Every published Wan model has 128-wide heads.
    pub fn from_index(index: &Index) -> Result<Self> {
        let patch = index.shape("patch_embedding.weight")?;
        ensure!(
            patch.len() == 5 && patch[2..] == [1, PATCH, PATCH],
            "patch_embedding.weight has shape {patch:?}, expected [dim, channels, 1, 2, 2]"
        );
        let (dim, in_channels) = (patch[0], patch[1]);
        let matrix = |name: &str| -> Result<(usize, usize)> {
            match *index.shape(name)? {
                [a, b] => Ok((a, b)),
                ref s => bail!("`{name}` has shape {s:?}, expected a matrix"),
            }
        };
        let layers = index.layers("blocks.")?;
        ensure!(
            dim.is_multiple_of(128),
            "transformer width {dim} is not a multiple of the 128-wide Wan heads"
        );
        let cfg = Self {
            in_channels,
            out_channels: matrix("proj_out.weight")?.0 / (PATCH * PATCH),
            heads: dim / 128,
            head_dim: 128,
            layers,
            ffn_dim: matrix("blocks.0.ffn.net.0.proj.weight")?.0,
            text_dim: matrix("condition_embedder.text_embedder.linear_1.weight")?.1,
            freq_dim: matrix("condition_embedder.time_embedder.linear_1.weight")?.1,
            eps: 1e-6,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<()> {
        for (name, v) in [
            ("in_channels", self.in_channels),
            ("out_channels", self.out_channels),
            ("num_attention_heads", self.heads),
            ("num_layers", self.layers),
            ("ffn_dim", self.ffn_dim),
            ("text_dim", self.text_dim),
        ] {
            ensure!(v > 0, "config: {name} must be positive");
        }
        ensure!(
            self.head_dim >= 6 && self.head_dim.is_multiple_of(2),
            "config: attention_head_dim {} does not split into three rotary axes",
            self.head_dim
        );
        ensure!(
            self.freq_dim > 0 && self.freq_dim.is_multiple_of(2),
            "config: freq_dim {} must be even",
            self.freq_dim
        );
        ensure!(self.eps > 0.0, "config: eps must be positive");
        let (i, o) = (self.in_channels, self.out_channels);
        ensure!(
            i == o || i == 2 * o + VAE_TIME_STRIDE,
            "a transformer with {i} input and {o} output channels is neither text-to-video, \
             Wan 2.2 image-to-video nor TI2V (Fun control and inpaint checkpoints are not supported)"
        );
        Ok(())
    }

    /// Whether the input carries a mask and conditioning latents (I2V-A14B).
    pub fn concat_condition(&self) -> bool {
        self.in_channels != self.out_channels
    }

    /// Every tensor of the model with its shape.
    pub fn tensors(&self) -> BTreeMap<String, Vec<usize>> {
        let d = self.dim();
        let mut t = BTreeMap::new();
        let mut linear = |name: String, out: usize, inp: usize| {
            t.insert(format!("{name}.weight"), vec![out, inp]);
            t.insert(format!("{name}.bias"), vec![out]);
        };
        let c = "condition_embedder";
        linear(format!("{c}.time_embedder.linear_1"), d, self.freq_dim);
        linear(format!("{c}.time_embedder.linear_2"), d, d);
        linear(format!("{c}.time_proj"), 6 * d, d);
        linear(format!("{c}.text_embedder.linear_1"), d, self.text_dim);
        linear(format!("{c}.text_embedder.linear_2"), d, d);
        linear("proj_out".into(), self.out_channels * PATCH * PATCH, d);
        for i in 0..self.layers {
            for a in ["attn1", "attn2"] {
                for p in ["to_q", "to_k", "to_v", "to_out.0"] {
                    linear(format!("blocks.{i}.{a}.{p}"), d, d);
                }
            }
            linear(format!("blocks.{i}.ffn.net.0.proj"), self.ffn_dim, d);
            linear(format!("blocks.{i}.ffn.net.2"), d, self.ffn_dim);
        }
        for i in 0..self.layers {
            for a in ["attn1", "attn2"] {
                for p in ["norm_q", "norm_k"] {
                    t.insert(format!("blocks.{i}.{a}.{p}.weight"), vec![d]);
                }
            }
            t.insert(format!("blocks.{i}.norm2.weight"), vec![d]);
            t.insert(format!("blocks.{i}.norm2.bias"), vec![d]);
            t.insert(format!("blocks.{i}.scale_shift_table"), vec![1, 6, d]);
        }
        t.insert("scale_shift_table".into(), vec![1, 2, d]);
        t.insert(
            "patch_embedding.weight".into(),
            vec![d, self.in_channels, 1, PATCH, PATCH],
        );
        t.insert("patch_embedding.bias".into(), vec![d]);
        t
    }
}

/// Frames per latent frame after the first, for both autoencoders.
pub const VAE_TIME_STRIDE: usize = 4;

/// `AutoencoderKLWan`, or `AutoencoderKLQwenImage`, which has the same layout.
#[derive(Debug, Clone, PartialEq)]
pub struct VaeConfig {
    pub base_dim: usize,
    pub decoder_base_dim: usize,
    pub z_dim: usize,
    pub dim_mult: Vec<usize>,
    pub num_res_blocks: usize,
    pub temporal_downsample: Vec<bool>,
    /// Wan 2.2: levels carry an averaging / duplicating shortcut.
    pub residual: bool,
    /// Pixels folded into channels before the encoder, per side.
    pub patch: usize,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

const MEAN_21: [f32; 16] = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517,
    -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
];
const STD_21: [f32; 16] = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579,
    1.6382, 1.1253, 2.8251, 1.916,
];
const MEAN_22: [f32; 48] = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557, -0.1382, 0.0542, 0.2813,
    0.0891, 0.157, -0.0098, 0.0375, -0.1825, -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108,
    -0.2158, 0.2502, -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.123, -0.0313,
    -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.052, 0.3748, 0.0152, 0.1957, 0.1433, -0.2944,
    0.3573, -0.0548, -0.1681, -0.0667,
];
const STD_22: [f32; 48] = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.499, 0.4818, 0.5013, 0.8158, 1.0344, 0.5894, 1.0901,
    0.6885, 0.6165, 0.8454, 0.4978, 0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093, 0.5709, 0.6065, 0.6415, 0.4944,
    0.5726, 1.2042, 0.5458, 1.6887, 0.3971, 1.06, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
];

impl VaeConfig {
    /// The Wan 2.1 autoencoder: 16 channels, stride 4 x 8 x 8.
    pub fn wan21() -> Self {
        Self {
            base_dim: 96,
            decoder_base_dim: 96,
            z_dim: 16,
            dim_mult: vec![1, 2, 4, 4],
            num_res_blocks: 2,
            temporal_downsample: vec![false, true, true],
            residual: false,
            patch: 1,
            latents_mean: MEAN_21.to_vec(),
            latents_std: STD_21.to_vec(),
        }
    }

    /// The Wan 2.2 autoencoder: 48 channels, stride 4 x 16 x 16.
    pub fn wan22() -> Self {
        Self {
            base_dim: 160,
            decoder_base_dim: 256,
            z_dim: 48,
            residual: true,
            patch: 2,
            latents_mean: MEAN_22.to_vec(),
            latents_std: STD_22.to_vec(),
            ..Self::wan21()
        }
    }

    pub fn from_json(v: &Value) -> Result<Self> {
        let class = v["_class_name"].as_str().unwrap_or("AutoencoderKLWan");
        ensure!(
            matches!(class, "AutoencoderKLWan" | "AutoencoderKLQwenImage"),
            "config: `{class}` is not supported (AutoencoderKLWan and AutoencoderKLQwenImage are)"
        );
        let list = |key: &str| -> Result<Vec<Value>> {
            Ok(v[key]
                .as_array()
                .with_context(|| format!("config: `{key}` is not a list"))?
                .clone())
        };
        let floats = |key: &str| -> Result<Vec<f32>> {
            list(key)?
                .iter()
                .map(|x| x.as_f64().map(|x| x as f32))
                .collect::<Option<_>>()
                .with_context(|| format!("config: `{key}` holds a non-number"))
        };
        ensure!(
            v["attn_scales"].as_array().is_none_or(Vec::is_empty),
            "config: attn_scales is not supported"
        );
        let base_dim = int(v, "base_dim")?;
        let or = |key: &str, default: usize| -> Result<usize> {
            if is_absent(v, key) {
                Ok(default)
            } else {
                int(v, key)
            }
        };
        let cfg = Self {
            base_dim,
            decoder_base_dim: or("decoder_base_dim", base_dim)?,
            z_dim: int(v, "z_dim")?,
            dim_mult: list("dim_mult")?
                .iter()
                .map(whole)
                .collect::<Option<_>>()
                .context("config: dim_mult holds something else than whole numbers")?,
            num_res_blocks: int(v, "num_res_blocks")?,
            temporal_downsample: list("temperal_downsample")?
                .iter()
                .map(Value::as_bool)
                .collect::<Option<_>>()
                .context("config: temperal_downsample holds a non-boolean")?,
            residual: v["is_residual"].as_bool().unwrap_or(false),
            patch: or("patch_size", 1)?,
            latents_mean: floats("latents_mean")?,
            latents_std: floats("latents_std")?,
        };
        cfg.validate()?;
        for (key, want) in [
            ("in_channels", cfg.pixel_channels()),
            ("out_channels", cfg.pixel_channels()),
            ("scale_factor_spatial", cfg.spatial_stride()),
            ("scale_factor_temporal", cfg.temporal_stride()),
        ] {
            ensure!(
                or(key, want)? == want,
                "config: {key} {} does not follow from the other fields ({want})",
                v[key]
            );
        }
        Ok(cfg)
    }

    /// The published autoencoder a single file holds, told by its latent width.
    pub fn from_index(index: &Index) -> Result<Self> {
        match index.shape("post_quant_conv.weight")? {
            [16, ..] => Ok(Self::wan21()),
            [48, ..] => Ok(Self::wan22()),
            s => bail!("no published Wan autoencoder has a post_quant_conv of shape {s:?}"),
        }
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.base_dim > 0
                && self.decoder_base_dim > 0
                && self.z_dim > 0
                && self.num_res_blocks > 0
                && self.patch > 0
                && !self.dim_mult.is_empty()
                && self.dim_mult.iter().all(|&m| m > 0),
            "config: autoencoder sizes must be positive"
        );
        ensure!(
            self.dim_mult.len() <= 8,
            "config: {} autoencoder levels",
            self.dim_mult.len()
        );
        ensure!(
            self.temporal_downsample.len() + 1 == self.dim_mult.len(),
            "config: {} temperal_downsample entries for {} levels",
            self.temporal_downsample.len(),
            self.dim_mult.len()
        );
        ensure!(
            self.temporal_stride() == VAE_TIME_STRIDE,
            "config: temporal stride {} is not 4",
            self.temporal_stride()
        );
        ensure!(
            self.latents_mean.len() == self.z_dim && self.latents_std.len() == self.z_dim,
            "config: latents_mean / latents_std do not have z_dim entries"
        );
        ensure!(
            self.latents_std.iter().all(|s| *s > 0.0),
            "config: latents_std must be positive"
        );
        Ok(())
    }

    /// Channels of a frame after its pixels are folded.
    pub fn pixel_channels(&self) -> usize {
        3 * self.patch * self.patch
    }

    pub fn spatial_stride(&self) -> usize {
        self.patch << (self.dim_mult.len() - 1)
    }

    pub fn temporal_stride(&self) -> usize {
        1 << self.temporal_downsample.iter().filter(|t| **t).count()
    }

    /// Encoder widths: the first convolution's, then each level's.
    pub fn encoder_dims(&self) -> Vec<usize> {
        std::iter::once(1)
            .chain(self.dim_mult.iter().copied())
            .map(|m| m * self.base_dim)
            .collect()
    }

    /// Decoder widths: the first convolution's, then each level's.
    pub fn decoder_dims(&self) -> Vec<usize> {
        let top = self.dim_mult[self.dim_mult.len() - 1];
        std::iter::once(top)
            .chain(self.dim_mult.iter().rev().copied())
            .map(|m| m * self.decoder_base_dim)
            .collect()
    }

    /// Whether decoder level `i` doubles the frame count.
    pub fn temporal_upsample(&self, i: usize) -> bool {
        let n = self.temporal_downsample.len();
        i < n && self.temporal_downsample[n - 1 - i]
    }

    /// Input width of decoder level `i`. The Wan 2.1 upsampler halves the
    /// width, the Wan 2.2 one keeps it.
    pub fn decoder_input(&self, i: usize) -> usize {
        let d = self.decoder_dims()[i];
        if i > 0 && !self.residual { d / 2 } else { d }
    }

    /// Every tensor of the model with its shape.
    pub fn tensors(&self) -> BTreeMap<String, Vec<usize>> {
        let mut t = BTreeMap::new();
        fn put(
            t: &mut BTreeMap<String, Vec<usize>>,
            name: String,
            out: usize,
            inp: usize,
            k: &[usize],
        ) {
            let mut w = vec![out, inp];
            w.extend(k);
            t.insert(format!("{name}.weight"), w);
            t.insert(format!("{name}.bias"), vec![out]);
        }
        fn res(t: &mut BTreeMap<String, Vec<usize>>, name: String, inp: usize, out: usize) {
            t.insert(format!("{name}.norm1.gamma"), vec![inp, 1, 1, 1]);
            put(t, format!("{name}.conv1"), out, inp, &[3, 3, 3]);
            t.insert(format!("{name}.norm2.gamma"), vec![out, 1, 1, 1]);
            put(t, format!("{name}.conv2"), out, out, &[3, 3, 3]);
            if inp != out {
                put(t, format!("{name}.conv_shortcut"), out, inp, &[1, 1, 1]);
            }
        }
        fn mid(t: &mut BTreeMap<String, Vec<usize>>, side: &str, d: usize) {
            res(t, format!("{side}.mid_block.resnets.0"), d, d);
            res(t, format!("{side}.mid_block.resnets.1"), d, d);
            let a = format!("{side}.mid_block.attentions.0");
            t.insert(format!("{a}.norm.gamma"), vec![d, 1, 1]);
            put(t, format!("{a}.to_qkv"), 3 * d, d, &[1, 1]);
            put(t, format!("{a}.proj"), d, d, &[1, 1]);
        }
        let k3 = [3, 3, 3];
        let last = self.dim_mult.len() - 1;
        let z = self.z_dim;
        put(&mut t, "quant_conv".into(), 2 * z, 2 * z, &[1, 1, 1]);
        put(&mut t, "post_quant_conv".into(), z, z, &[1, 1, 1]);

        let dims = self.encoder_dims();
        put(
            &mut t,
            "encoder.conv_in".into(),
            dims[0],
            self.pixel_channels(),
            &k3,
        );
        let mut flat = 0;
        for i in 0..=last {
            let mut inp = dims[i];
            let out = dims[i + 1];
            for j in 0..self.num_res_blocks {
                let name = if self.residual {
                    format!("encoder.down_blocks.{i}.resnets.{j}")
                } else {
                    format!("encoder.down_blocks.{}", flat + j)
                };
                res(&mut t, name, inp, out);
                inp = out;
            }
            flat += self.num_res_blocks;
            if i < last {
                let name = if self.residual {
                    format!("encoder.down_blocks.{i}.downsampler")
                } else {
                    format!("encoder.down_blocks.{flat}")
                };
                flat += 1;
                put(&mut t, format!("{name}.resample.1"), out, out, &[3, 3]);
                if self.temporal_downsample[i] {
                    put(&mut t, format!("{name}.time_conv"), out, out, &[3, 1, 1]);
                }
            }
        }
        let d = dims[last + 1];
        mid(&mut t, "encoder", d);
        t.insert("encoder.norm_out.gamma".into(), vec![d, 1, 1, 1]);
        put(&mut t, "encoder.conv_out".into(), 2 * self.z_dim, d, &k3);

        let dims = self.decoder_dims();
        put(&mut t, "decoder.conv_in".into(), dims[0], self.z_dim, &k3);
        mid(&mut t, "decoder", dims[0]);
        for i in 0..=last {
            let mut inp = self.decoder_input(i);
            let out = dims[i + 1];
            for j in 0..=self.num_res_blocks {
                res(
                    &mut t,
                    format!("decoder.up_blocks.{i}.resnets.{j}"),
                    inp,
                    out,
                );
                inp = out;
            }
            if i < last {
                let name = self.upsampler(i);
                let to = if self.residual { out } else { out / 2 };
                put(&mut t, format!("{name}.resample.1"), to, out, &[3, 3]);
                if self.temporal_upsample(i) {
                    put(
                        &mut t,
                        format!("{name}.time_conv"),
                        2 * out,
                        out,
                        &[3, 1, 1],
                    );
                }
            }
        }
        let d = dims[last + 1];
        t.insert("decoder.norm_out.gamma".into(), vec![d, 1, 1, 1]);
        put(
            &mut t,
            "decoder.conv_out".into(),
            self.pixel_channels(),
            d,
            &k3,
        );
        t
    }

    pub(crate) fn upsampler(&self, level: usize) -> String {
        if self.residual {
            format!("decoder.up_blocks.{level}.upsampler")
        } else {
            format!("decoder.up_blocks.{level}.upsamplers.0")
        }
    }
}

/// Sampling settings of a published model, for whatever a request leaves open.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Preset {
    pub steps: usize,
    pub shift: f32,
    /// Guidance of the only transformer, or of the high-noise expert.
    pub guidance: f32,
    /// Guidance of the low-noise expert.
    pub guidance_low: f32,
    /// Share of the schedule above which the high-noise expert runs.
    pub boundary: f32,
    pub fps: u32,
}

/// What a set of files generates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Task {
    /// Wan 2.1 text-to-video, one transformer.
    T2v21,
    /// Wan 2.2 text-to-video, two experts.
    T2vA14b,
    /// Wan 2.2 image-to-video, two experts, mask and image as extra channels.
    I2vA14b,
    /// Wan 2.2 TI2V-5B: text, or text and a first frame.
    Ti2v5b,
}

impl Task {
    pub fn new(cfg: &TransformerConfig, vae: &VaeConfig, experts: usize) -> Result<Self> {
        ensure!(
            cfg.out_channels == vae.z_dim,
            "the transformer predicts {} latent channels, the autoencoder has {}",
            cfg.out_channels,
            vae.z_dim
        );
        Ok(match (cfg.concat_condition(), vae.residual, experts) {
            (false, true, 1) => Self::Ti2v5b,
            (false, false, 1) => Self::T2v21,
            (false, false, 2) => Self::T2vA14b,
            (true, false, 2) => Self::I2vA14b,
            (true, false, 1) => {
                bail!("Wan 2.2 image-to-video needs both its high-noise and low-noise transformer")
            }
            _ => bail!(
                "no published Wan model has {} input channels, {} latent channels and \
                 {experts} transformers",
                cfg.in_channels,
                vae.z_dim
            ),
        })
    }

    /// The settings of the original repository's `wan/configs` and README.
    pub fn preset(self, width: usize, height: usize) -> Preset {
        match self {
            Self::T2v21 => Preset {
                steps: 50,
                // "for 480P, sample_shift 3.0 is recommended", else 5.0.
                shift: if width * height <= 480 * 832 {
                    3.0
                } else {
                    5.0
                },
                guidance: 5.0,
                guidance_low: 5.0,
                boundary: 0.0,
                fps: 16,
            },
            Self::T2vA14b => Preset {
                steps: 40,
                shift: 12.0,
                guidance: 4.0,
                guidance_low: 3.0,
                boundary: 0.875,
                fps: 16,
            },
            Self::I2vA14b => Preset {
                steps: 40,
                shift: 5.0,
                guidance: 3.5,
                guidance_low: 3.5,
                boundary: 0.9,
                fps: 16,
            },
            Self::Ti2v5b => Preset {
                steps: 50,
                shift: 5.0,
                guidance: 5.0,
                guidance_low: 5.0,
                boundary: 0.0,
                fps: 24,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn transformer() -> Value {
        json!({
            "_class_name": "WanTransformer3DModel", "added_kv_proj_dim": null,
            "attention_head_dim": 128, "cross_attn_norm": true, "eps": 1e-6, "ffn_dim": 8960,
            "freq_dim": 256, "image_dim": null, "in_channels": 16, "num_attention_heads": 12,
            "num_layers": 30, "out_channels": 16, "patch_size": [1, 2, 2],
            "qk_norm": "rms_norm_across_heads", "rope_max_seq_len": 1024, "text_dim": 4096
        })
    }

    #[test]
    fn transformer_config_is_checked() {
        let c = TransformerConfig::from_json(&transformer()).unwrap();
        assert_eq!((c.dim(), c.layers, c.concat_condition()), (1536, 30, false));
        for (key, value, want) in [
            ("image_dim", json!(1280), "CLIP"),
            ("patch_size", json!([1, 1, 1]), "patch_size"),
            ("qk_norm", json!("layer_norm"), "qk_norm"),
            ("num_layers", json!("30"), "num_layers"),
            ("num_layers", json!(0), "num_layers"),
            ("num_layers", json!(4_000_000_000u64), "num_layers"),
            ("in_channels", json!(52), "Fun"),
            ("_class_name", json!("WanVACETransformer3DModel"), "VACE"),
        ] {
            let mut v = transformer();
            v[key] = value;
            let e = TransformerConfig::from_json(&v).unwrap_err().to_string();
            assert!(e.contains(want), "{key}: {e}");
        }
    }

    #[test]
    fn autoencoder_config_is_checked() {
        let good = json!({
            "base_dim": 96, "z_dim": 16, "dim_mult": [1, 2, 4, 4], "num_res_blocks": 2,
            "temperal_downsample": [false, true, true],
            "latents_mean": MEAN_21, "latents_std": STD_21, "scale_factor_spatial": 8
        });
        assert_eq!(VaeConfig::from_json(&good).unwrap(), VaeConfig::wan21());
        for (class, known) in [
            ("AutoencoderKLWan", true),
            ("AutoencoderKLQwenImage", true),
            ("AutoencoderKL", false),
        ] {
            let mut v = good.clone();
            v["_class_name"] = json!(class);
            assert_eq!(VaeConfig::from_json(&v).is_ok(), known, "{class}");
        }
        let mut deep = vec![json!(false); 98];
        deep.extend([json!(true), json!(true)]);
        for (key, value, want) in [
            ("dim_mult", json!([]), "positive"),
            ("dim_mult", json!([1, u64::MAX, 4, 4]), "dim_mult"),
            ("dim_mult", json!(vec![1; 101]), "101 autoencoder levels"),
            ("num_res_blocks", json!(4_000_000_000u64), "num_res_blocks"),
            ("patch_size", json!(u32::MAX), "patch_size"),
            ("scale_factor_spatial", json!(16), "scale_factor_spatial"),
        ] {
            let mut v = good.clone();
            v["temperal_downsample"] = match value.as_array().map(Vec::len) {
                Some(101) => json!(deep),
                _ => good["temperal_downsample"].clone(),
            };
            v[key] = value;
            let e = VaeConfig::from_json(&v).unwrap_err().to_string();
            assert!(e.contains(want), "{key}: {e}");
        }
    }

    #[test]
    fn strides_follow_from_the_levels() {
        let (a, b) = (VaeConfig::wan21(), VaeConfig::wan22());
        a.validate().unwrap();
        b.validate().unwrap();
        assert_eq!((a.spatial_stride(), a.temporal_stride()), (8, 4));
        assert_eq!((b.spatial_stride(), b.temporal_stride()), (16, 4));
        assert_eq!(a.decoder_dims(), [384, 384, 384, 192, 96]);
        assert_eq!(
            (0..4).map(|i| a.decoder_input(i)).collect::<Vec<_>>(),
            [384, 192, 192, 96]
        );
        assert_eq!(
            (0..4).map(|i| a.temporal_upsample(i)).collect::<Vec<_>>(),
            [true, true, false, false]
        );
    }
}
