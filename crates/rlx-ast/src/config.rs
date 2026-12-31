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

//! `config.json` → [`AstConfig`].

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    Gelu,
    GeluTanh,
    Relu,
    Silu,
}

/// How logits become scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scores {
    /// Probabilities of exclusive labels, adding up to 1.
    Softmax,
    /// An independent probability per label.
    Sigmoid,
    /// The logits.
    Raw,
}

impl Scores {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "softmax" => Self::Softmax,
            "sigmoid" => Self::Sigmoid,
            "none" => Self::Raw,
            _ => bail!("scores {s:?}: expected softmax, sigmoid or none"),
        })
    }

    pub fn apply(self, logits: &[f32]) -> Vec<f32> {
        match self {
            Self::Raw => logits.to_vec(),
            Self::Sigmoid => logits.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect(),
            Self::Softmax => {
                let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = logits.iter().map(|v| (v - top).exp()).collect();
                let sum: f32 = e.iter().sum();
                e.into_iter().map(|v| v / sum).collect()
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct AstConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub hidden_act: Activation,
    pub layer_norm_eps: f32,
    pub qkv_bias: bool,
    pub patch_size: usize,
    pub frequency_stride: usize,
    pub time_stride: usize,
    /// Frames of the spectrogram.
    pub max_length: usize,
    pub num_mel_bins: usize,
    /// One name per class.
    pub labels: Vec<String>,
    /// What `transformers`' pipeline applies: softmax, unless `problem_type` says otherwise.
    pub scores: Scores,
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

pub(crate) fn boolean(v: &Value, key: &str, default: bool) -> Result<bool> {
    match v.get(key) {
        None => Ok(default),
        Some(x) => x
            .as_bool()
            .with_context(|| format!("{key}: {x} is not a boolean")),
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

impl AstConfig {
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
        ensure!(
            model == "audio-spectrogram-transformer",
            "model_type {model:?} is not audio-spectrogram-transformer"
        );
        let arch = v["architectures"][0].as_str();
        ensure!(
            matches!(arch, None | Some("ASTForAudioClassification")),
            "architecture {arch:?}: only ASTForAudioClassification is supported"
        );
        ensure!(
            v["quantization_config"].is_null(),
            "quantized checkpoints are not supported"
        );
        let hidden_act = match v.get("hidden_act").map(|a| a.as_str().unwrap_or("")) {
            None | Some("gelu") => Activation::Gelu,
            Some("gelu_new" | "gelu_pytorch_tanh") => Activation::GeluTanh,
            Some("relu") => Activation::Relu,
            Some("silu" | "swish") => Activation::Silu,
            Some(_) => bail!("hidden_act {} is not supported", v["hidden_act"]),
        };
        let scores = match v.get("problem_type").and_then(Value::as_str) {
            Some("regression") => Scores::Raw,
            Some("multi_label_classification") => Scores::Sigmoid,
            None | Some("single_label_classification") => Scores::Softmax,
            Some(p) => bail!("problem_type {p:?} is not known"),
        };
        let c = Self {
            hidden_size: uint(&v, "hidden_size", 768)?,
            num_hidden_layers: uint(&v, "num_hidden_layers", 12)?,
            num_attention_heads: uint(&v, "num_attention_heads", 12)?,
            intermediate_size: uint(&v, "intermediate_size", 3072)?,
            hidden_act,
            layer_norm_eps: float(&v, "layer_norm_eps", 1e-12)? as f32,
            qkv_bias: boolean(&v, "qkv_bias", true)?,
            patch_size: uint(&v, "patch_size", 16)?,
            frequency_stride: uint(&v, "frequency_stride", 10)?,
            time_stride: uint(&v, "time_stride", 10)?,
            max_length: uint(&v, "max_length", 1024)?,
            num_mel_bins: uint(&v, "num_mel_bins", 128)?,
            labels: labels(&v)?,
            scores,
        };
        if let Some(d) = v.get("head_dim").filter(|d| !d.is_null()) {
            ensure!(
                d.as_u64() == Some((c.hidden_size / c.num_attention_heads.max(1)) as u64),
                "head_dim {d} other than hidden_size / num_attention_heads is not supported"
            );
        }
        c.validate()?;
        Ok(c)
    }

    pub fn validate(&self) -> Result<()> {
        let (d, h, p) = (self.hidden_size, self.num_attention_heads, self.patch_size);
        ensure!(
            d > 0 && h > 0 && d.is_multiple_of(h),
            "hidden_size {d} is not a multiple of {h} heads"
        );
        ensure!(
            p > 0 && self.frequency_stride > 0 && self.time_stride > 0,
            "patch size and strides must be positive"
        );
        ensure!(
            p <= self.num_mel_bins && p <= self.max_length,
            "a {p}x{p} patch is larger than the {}x{} spectrogram",
            self.num_mel_bins,
            self.max_length
        );
        ensure!(!self.labels.is_empty(), "the model has no labels");
        ensure!(self.intermediate_size > 0, "intermediate_size is 0");
        Ok(())
    }

    /// Patches along frequency and along time. They overlap when the stride is
    /// smaller than the patch.
    pub fn grid(&self) -> [usize; 2] {
        [
            (self.num_mel_bins - self.patch_size) / self.frequency_stride + 1,
            (self.max_length - self.patch_size) / self.time_stride + 1,
        ]
    }

    /// Tokens: class, distillation, patches.
    pub fn seq_len(&self) -> usize {
        let [f, t] = self.grid();
        f * t + 2
    }
}

fn labels(v: &Value) -> Result<Vec<String>> {
    let Some(map) = v.get("id2label").filter(|m| !m.is_null()) else {
        // transformers does not write the names it makes up
        let n = uint(v, "num_labels", 2)?;
        return Ok((0..n).map(|i| format!("LABEL_{i}")).collect());
    };
    let map = map.as_object().context("id2label is not an object")?;
    (0..map.len())
        .map(|i| {
            let name = map.get(&i.to_string()).and_then(Value::as_str);
            Ok(name
                .with_context(|| format!("id2label has {} entries but no {i}", map.len()))?
                .to_string())
        })
        .collect()
}
