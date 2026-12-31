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

//! `config.json` → [`ClapConfig`].

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rlx_core::config::BertConfig;
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    Gelu,
    Relu,
    Silu,
}

/// The RoBERTa text encoder.
#[derive(Debug, Clone)]
pub struct TextConfig {
    pub bert: BertConfig,
    /// The first token's position is `pad_token_id + 1`; padding is at `pad_token_id`.
    pub pad_token_id: usize,
}

impl TextConfig {
    /// Longest sequence, with its special tokens: 512 in the published models.
    pub fn max_tokens(&self) -> usize {
        self.bert.max_position_embeddings - self.pad_token_id - 1
    }
}

/// The HTSAT audio encoder.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioConfig {
    /// Side of the square the spectrogram is folded into.
    pub spec_size: usize,
    pub num_mel_bins: usize,
    pub patch_size: usize,
    pub patch_stride: usize,
    /// Channels of the first stage; each later stage doubles them.
    pub patch_embeds_hidden_size: usize,
    pub patch_layer_norm: bool,
    pub depths: Vec<usize>,
    pub num_attention_heads: Vec<usize>,
    pub window_size: usize,
    pub mlp_ratio: f64,
    pub qkv_bias: bool,
    pub hidden_act: Activation,
    pub layer_norm_eps: f32,
    /// Reads four spectrograms per clip: the whole clip shrunk, and three crops.
    pub enable_fusion: bool,
    /// Width reduction inside the fusion block.
    pub aff_block_r: usize,
}

impl AudioConfig {
    /// Channels of stage `i`.
    pub fn width(&self, i: usize) -> usize {
        self.patch_embeds_hidden_size << i
    }

    /// Channels of the last stage.
    pub fn hidden_size(&self) -> usize {
        self.width(self.depths.len() - 1)
    }

    /// Side of the token grid of stage `i`.
    pub fn grid(&self, i: usize) -> usize {
        (self.spec_size / self.patch_stride) >> i
    }

    /// Pieces of time stacked along frequency to make the square.
    pub fn freq_ratio(&self) -> usize {
        self.spec_size / self.num_mel_bins
    }

    /// Frames the spectrogram is stretched to.
    pub fn frames(&self) -> usize {
        self.spec_size * self.freq_ratio()
    }

    /// Spectrograms per clip.
    pub fn channels(&self) -> usize {
        if self.enable_fusion { 4 } else { 1 }
    }

    pub fn mlp(&self, width: usize) -> usize {
        (self.mlp_ratio * width as f64) as usize
    }
}

#[derive(Debug, Clone)]
pub struct ClapConfig {
    pub text: TextConfig,
    pub audio: AudioConfig,
    pub projection_dim: usize,
    pub projection_act: Activation,
}

/// `key` as a non-negative integer, or `default` when absent.
pub(crate) fn uint(v: &Value, key: &str, default: usize) -> Result<usize> {
    match v.get(key) {
        None => Ok(default),
        Some(x) => {
            let n = x.as_u64();
            Ok(n.with_context(|| format!("{key}: {x} is not a whole number"))? as usize)
        }
    }
}

pub(crate) fn float(v: &Value, key: &str, default: f64) -> Result<f64> {
    match v.get(key) {
        None => Ok(default),
        Some(x) => x
            .as_f64()
            .with_context(|| format!("{key}: {x} is not a number")),
    }
}

fn boolean(v: &Value, key: &str, default: bool) -> Result<bool> {
    match v.get(key) {
        None => Ok(default),
        Some(x) => x
            .as_bool()
            .with_context(|| format!("{key}: {x} is not a boolean")),
    }
}

fn list(v: &Value, key: &str, default: &[usize]) -> Result<Vec<usize>> {
    match v.get(key) {
        None => Ok(default.to_vec()),
        Some(x) => {
            let items = x.as_array().map(|a| a.iter().map(Value::as_u64));
            items
                .and_then(|a| a.map(|n| n.map(|n| n as usize)).collect())
                .with_context(|| format!("{key}: {x} is not a list of whole numbers"))
        }
    }
}

/// One number, or a list of two equal ones.
fn square(v: &Value, key: &str, default: usize) -> Result<usize> {
    if v.get(key).is_some_and(Value::is_array) {
        let l = list(v, key, &[])?;
        ensure!(
            l.len() == 2 && l[0] == l[1],
            "{key} {l:?}: only squares are supported"
        );
        return Ok(l[0]);
    }
    uint(v, key, default)
}

fn activation(v: &Value, key: &str, default: Activation) -> Result<Activation> {
    Ok(match v.get(key).map(|a| a.as_str().unwrap_or("")) {
        None => default,
        Some("gelu") => Activation::Gelu,
        Some("relu") => Activation::Relu,
        Some("silu" | "swish") => Activation::Silu,
        Some(_) => bail!("{key} {} is not supported", v[key]),
    })
}

fn text(v: &Value) -> Result<TextConfig> {
    ensure!(
        activation(v, "hidden_act", Activation::Gelu)? == Activation::Gelu,
        "a text encoder with hidden_act {} is not supported",
        v["hidden_act"]
    );
    let kind = v.get("position_embedding_type").and_then(Value::as_str);
    ensure!(
        matches!(kind, None | Some("absolute")),
        "position_embedding_type {kind:?} is not supported"
    );
    Ok(TextConfig {
        bert: BertConfig {
            vocab_size: uint(v, "vocab_size", 50265)?,
            hidden_size: uint(v, "hidden_size", 768)?,
            num_hidden_layers: uint(v, "num_hidden_layers", 12)?,
            num_attention_heads: uint(v, "num_attention_heads", 12)?,
            intermediate_size: uint(v, "intermediate_size", 3072)?,
            max_position_embeddings: uint(v, "max_position_embeddings", 514)?,
            type_vocab_size: uint(v, "type_vocab_size", 1)?,
            layer_norm_eps: float(v, "layer_norm_eps", 1e-12)?,
            hidden_act: "gelu".into(),
        },
        pad_token_id: uint(v, "pad_token_id", 1)?,
    })
}

fn audio(v: &Value) -> Result<AudioConfig> {
    let c = AudioConfig {
        spec_size: uint(v, "spec_size", 256)?,
        num_mel_bins: uint(v, "num_mel_bins", 64)?,
        patch_size: square(v, "patch_size", 4)?,
        patch_stride: square(v, "patch_stride", 4)?,
        patch_embeds_hidden_size: uint(v, "patch_embeds_hidden_size", 96)?,
        patch_layer_norm: boolean(v, "enable_patch_layer_norm", true)?,
        depths: list(v, "depths", &[2, 2, 6, 2])?,
        num_attention_heads: list(v, "num_attention_heads", &[4, 8, 16, 32])?,
        window_size: uint(v, "window_size", 8)?,
        mlp_ratio: float(v, "mlp_ratio", 4.0)?,
        qkv_bias: boolean(v, "qkv_bias", true)?,
        hidden_act: activation(v, "hidden_act", Activation::Gelu)?,
        layer_norm_eps: float(v, "layer_norm_eps", 1e-5)? as f32,
        enable_fusion: boolean(v, "enable_fusion", false)?,
        aff_block_r: uint(v, "aff_block_r", 4)?,
    };
    ensure!(
        uint(v, "patch_embed_input_channels", 1)? == 1,
        "patch_embed_input_channels other than 1 is not supported"
    );
    ensure!(
        boolean(v, "flatten_patch_embeds", true)?,
        "flatten_patch_embeds false is not supported"
    );
    let fusion = v.get("fusion_type").and_then(Value::as_str);
    ensure!(
        !c.enable_fusion || matches!(fusion, None | Some("None" | "aff_2d")),
        "fusion_type {fusion:?} is not supported"
    );
    c.validate()?;
    let last = uint(v, "hidden_size", 768)?;
    ensure!(
        last == c.hidden_size(),
        "hidden_size {last}, but the last of {} stages has {} channels",
        c.depths.len(),
        c.hidden_size()
    );
    Ok(c)
}

impl AudioConfig {
    fn validate(&self) -> Result<()> {
        let (n, w) = (self.depths.len(), self.window_size);
        ensure!(
            n > 0 && n < 16 && self.num_attention_heads.len() == n,
            "depths {:?} and num_attention_heads {:?} do not match",
            self.depths,
            self.num_attention_heads
        );
        let (s, m) = (self.spec_size, self.num_mel_bins);
        ensure!(
            m > 0 && s > 0 && s.is_multiple_of(m),
            "spec_size {s} is not a multiple of {m} mel bins"
        );
        let (p, q) = (self.patch_size, self.patch_stride);
        ensure!(
            q > 0 && p >= q && (p - q).is_multiple_of(2) && s.is_multiple_of(q),
            "patch_size {p} with patch_stride {q} does not tile {s}"
        );
        // the reference pads such grids or fails on them
        ensure!(
            w > 0 && (0..n).all(|i| self.grid(i) << i == s / q && self.grid(i).is_multiple_of(w)),
            "windows of {w} do not tile the {n} stages of a {0}x{0} grid",
            s / q
        );
        for i in 0..n {
            let (d, h) = (self.width(i), self.num_attention_heads[i]);
            ensure!(
                d > 0 && h > 0 && d.is_multiple_of(h),
                "stage {i}: {d} channels are not a multiple of {h} heads"
            );
        }
        ensure!(self.mlp(self.width(0)) > 0, "mlp_ratio {}", self.mlp_ratio);
        ensure!(
            !self.enable_fusion || (1..=self.width(0)).contains(&self.aff_block_r),
            "aff_block_r {}",
            self.aff_block_r
        );
        Ok(())
    }
}

impl ClapConfig {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let s =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_json(&s).with_context(|| format!("in {}", path.display()))
    }

    /// Absent keys take `transformers`' defaults.
    pub fn from_json(s: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(s)?;
        let model = v["model_type"].as_str().unwrap_or("(none)");
        ensure!(model == "clap", "model_type {model:?} is not clap");
        let arch = v["architectures"][0].as_str();
        ensure!(
            matches!(arch, None | Some("ClapModel")),
            "architecture {arch:?}: only ClapModel is supported"
        );
        ensure!(
            v["quantization_config"].is_null(),
            "quantized checkpoints are not supported"
        );
        let c = Self {
            text: text(&v["text_config"]).context("text_config")?,
            audio: audio(&v["audio_config"]).context("audio_config")?,
            // the top-level values override the towers'
            projection_dim: uint(&v, "projection_dim", 512)?,
            projection_act: activation(&v, "projection_hidden_act", Activation::Relu)?,
        };
        let b = &c.text.bert;
        ensure!(
            b.num_attention_heads > 0 && b.hidden_size.is_multiple_of(b.num_attention_heads),
            "text_config: hidden_size {} is not a multiple of {} heads",
            b.hidden_size,
            b.num_attention_heads
        );
        ensure!(
            b.max_position_embeddings > c.text.pad_token_id + 3,
            "text_config: {} positions",
            b.max_position_embeddings
        );
        ensure!(b.type_vocab_size > 0, "text_config: type_vocab_size is 0");
        ensure!(c.projection_dim > 0, "projection_dim is 0");
        Ok(c)
    }
}
