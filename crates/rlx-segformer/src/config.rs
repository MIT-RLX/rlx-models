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

//! Command line.
//! `config.json` → [`SegformerConfig`].

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

/// Epsilon of every layer norm. transformers builds them with PyTorch's default and never
/// reads `layer_norm_eps`, which says 1e-6 in the published configs.
pub const LAYER_NORM_EPS: f32 = 1e-5;

/// Epsilon of the decode head's batch norm, PyTorch's default.
pub const BATCH_NORM_EPS: f64 = 1e-5;

/// What sits on top of the encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Head {
    /// `SegformerForSemanticSegmentation`: the all-MLP decode head of this width.
    Segmentation { width: usize },
    /// `SegformerForImageClassification`: mean over the last stage, then a linear layer.
    Classification,
}

/// One encoder stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stage {
    /// Kernel of the overlapping patch embedding, padded by half of it.
    pub patch: usize,
    pub stride: usize,
    pub width: usize,
    pub depth: usize,
    pub heads: usize,
    /// Keys and values are pooled by this factor per side.
    pub reduction: usize,
    /// Hidden width of the feed-forward layers.
    pub mlp: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegformerConfig {
    pub stages: Vec<Stage>,
    pub head: Head,
    pub num_classes: usize,
    pub labels: Option<Vec<String>>,
}

fn int(v: &Value, key: &str, default: usize) -> Result<usize> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(x) => Ok(x
            .as_u64()
            .with_context(|| format!("{key}: expected an integer, got {x}"))?
            as usize),
    }
}

fn list(v: &Value, key: &str, n: usize, default: [usize; 4]) -> Result<Vec<usize>> {
    let l = match v.get(key) {
        None | Some(Value::Null) => default.to_vec(),
        Some(x) => x
            .as_array()
            .and_then(|a| a.iter().map(|n| Some(n.as_u64()? as usize)).collect())
            .with_context(|| format!("{key}: expected a list of integers, got {x}"))?,
    };
    ensure!(
        l.len() == n,
        "{key} has {} entries for {n} encoder stages",
        l.len()
    );
    ensure!(!l.contains(&0), "{key} {l:?} has a zero");
    Ok(l)
}

fn id2label(c: &Value) -> Result<Option<Vec<String>>> {
    let Some(m) = c.get("id2label").filter(|m| !m.is_null()) else {
        return Ok(None);
    };
    let m = m.as_object().context("id2label is not a map")?;
    let mut out = vec![None; m.len()];
    for (k, v) in m {
        let slot = k.parse::<usize>().ok().and_then(|i| out.get_mut(i));
        *slot.with_context(|| format!("id2label: key {k:?} of {} labels", m.len()))? =
            Some(v.as_str().context("id2label: not a string")?.to_string());
    }
    let out: Option<Vec<String>> = out.into_iter().collect();
    Ok(Some(out.context("id2label: missing ids")?))
}

pub(crate) fn read_json(path: &Path) -> Result<Value> {
    let text = rlx_core::weight_map::read_file_to_string(path)
        .with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
}

impl SegformerConfig {
    /// Read `config.json` of a checkpoint folder.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        Self::from_json(&read_json(&dir.join("config.json"))?)
    }

    pub fn from_json(c: &Value) -> Result<Self> {
        let model_type = c.get("model_type").and_then(Value::as_str);
        ensure!(
            model_type == Some("segformer"),
            "model_type {model_type:?} is not segformer"
        );
        let class = match c.get("architectures").and_then(Value::as_array) {
            Some(a) if a.len() == 1 => a[0].as_str().unwrap_or_default(),
            other => bail!("architectures: expected one class name, got {other:?}"),
        };
        let head = match class {
            "SegformerForSemanticSegmentation" => {
                let width = int(c, "decoder_hidden_size", 256)?;
                ensure!(width > 0, "decoder_hidden_size is 0");
                Head::Segmentation { width }
            }
            "SegformerForImageClassification" => Head::Classification,
            other => bail!("class {other:?} is not supported"),
        };
        let channels = int(c, "num_channels", 3)?;
        ensure!(channels == 3, "num_channels {channels}: only RGB models");
        let act = match c.get("hidden_act") {
            None | Some(Value::Null) => "gelu",
            Some(a) => a.as_str().unwrap_or_default(),
        };
        ensure!(act == "gelu", "hidden_act {act:?} is not supported");
        // num_hidden_layers is transformers' other name for it
        let n = int(c, "num_encoder_blocks", int(c, "num_hidden_layers", 4)?)?;
        ensure!(n > 0, "num_encoder_blocks is 0");
        let patch = list(c, "patch_sizes", n, [7, 3, 3, 3])?;
        let stride = list(c, "strides", n, [4, 2, 2, 2])?;
        let width = list(c, "hidden_sizes", n, [32, 64, 160, 256])?;
        let depth = list(c, "depths", n, [2, 2, 2, 2])?;
        let heads = list(c, "num_attention_heads", n, [1, 2, 5, 8])?;
        let reduction = list(c, "sr_ratios", n, [8, 4, 2, 1])?;
        let ratio = list(c, "mlp_ratios", n, [4, 4, 4, 4])?;
        let mut stages = vec![];
        for i in 0..n {
            ensure!(
                width[i].is_multiple_of(heads[i]),
                "stage {i}: width {} does not divide into {} heads",
                width[i],
                heads[i]
            );
            stages.push(Stage {
                patch: patch[i],
                stride: stride[i],
                width: width[i],
                depth: depth[i],
                heads: heads[i],
                reduction: reduction[i],
                mlp: width[i] * ratio[i],
            });
        }
        let labels = id2label(c)?;
        let num_classes = match &labels {
            Some(l) => l.len(),
            // PretrainedConfig's default
            None => int(c, "num_labels", 2)?,
        };
        ensure!(num_classes > 0, "the checkpoint has no classes");
        Ok(Self {
            stages,
            head,
            num_classes,
            labels,
        })
    }

    /// Height and width of every stage's feature map, or why an image of this size is
    /// too small.
    pub fn grids(&self, input: [usize; 2]) -> Result<Vec<[usize; 2]>> {
        let mut at = input;
        let mut out = vec![];
        for (i, s) in self.stages.iter().enumerate() {
            let padded = at.map(|n| n + s.patch / 2 * 2);
            ensure!(
                at[0] > 0 && at[1] > 0 && padded.iter().all(|&n| n >= s.patch),
                "a {}x{} input is too small for stage {i}",
                input[0],
                input[1]
            );
            at = padded.map(|n| (n - s.patch) / s.stride + 1);
            ensure!(
                at.iter().all(|&n| n >= s.reduction),
                "a {}x{} input is too small: stage {i} has {}x{} tokens and pools {}x{}",
                input[0],
                input[1],
                at[0],
                at[1],
                s.reduction,
                s.reduction
            );
            out.push(at);
        }
        Ok(out)
    }

    /// The class's name in the config, or `class 7`.
    pub fn label(&self, class: usize) -> String {
        match self.labels.as_ref().and_then(|l| l.get(class)) {
            Some(l) => l.clone(),
            None => format!("class {class}"),
        }
    }
}
