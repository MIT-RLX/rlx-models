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

//! `config.json` of `CLIPModel` and its single-tower variants.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Activation {
    /// `x · σ(1.702 x)`: OpenAI's checkpoints.
    QuickGelu,
    /// Exact (erf) GELU: LAION's checkpoints.
    Gelu,
}

/// Text tower. Absent keys take `CLIPTextConfig`'s defaults.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default)]
pub struct TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub max_position_embeddings: usize,
    pub layer_norm_eps: f32,
    pub hidden_act: Activation,
    /// Width of the shared space. In a `CLIPModel` the top-level value replaces it.
    pub projection_dim: usize,
    /// Which token is pooled: see [`Self::pool_index`].
    pub eos_token_id: u32,
}

impl Default for TextConfig {
    fn default() -> Self {
        Self {
            vocab_size: 49408,
            hidden_size: 512,
            intermediate_size: 2048,
            num_hidden_layers: 12,
            num_attention_heads: 8,
            max_position_embeddings: 77,
            layer_norm_eps: 1e-5,
            hidden_act: Activation::QuickGelu,
            projection_dim: 512,
            eos_token_id: 49407,
        }
    }
}

impl TextConfig {
    /// Position whose hidden state is the text embedding, as `transformers` picks it.
    ///
    /// With the legacy `eos_token_id` 2, which every OpenAI and LAION config has, it
    /// is the first occurrence of the highest id; otherwise the first `eos_token_id`.
    /// `transformers` falls back to position 0 when that id is absent; here it is an
    /// error.
    pub fn pool_index(&self, ids: &[u32]) -> Result<usize> {
        if self.eos_token_id == 2 {
            let top = ids.iter().max().context("empty token sequence")?;
            return Ok(ids.iter().position(|i| i == top).unwrap_or(0));
        }
        ids.iter()
            .position(|&i| i == self.eos_token_id)
            .with_context(|| format!("no end token {} in the sequence", self.eos_token_id))
    }

    pub fn validate(&self) -> Result<()> {
        check_tower(
            "text_config",
            self.hidden_size,
            self.num_attention_heads,
            self.projection_dim,
        )?;
        ensure!(
            self.max_position_embeddings >= 2 && self.vocab_size > 0,
            "text_config: max_position_embeddings {} / vocab_size {}",
            self.max_position_embeddings,
            self.vocab_size
        );
        Ok(())
    }
}

/// Vision tower. Absent keys take `CLIPVisionConfig`'s defaults.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default)]
pub struct VisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_channels: usize,
    pub image_size: usize,
    pub patch_size: usize,
    pub layer_norm_eps: f32,
    pub hidden_act: Activation,
    /// Width of the shared space. In a `CLIPModel` the top-level value replaces it.
    pub projection_dim: usize,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            hidden_size: 768,
            intermediate_size: 3072,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            num_channels: 3,
            image_size: 224,
            patch_size: 32,
            layer_norm_eps: 1e-5,
            hidden_act: Activation::QuickGelu,
            projection_dim: 512,
        }
    }
}

impl VisionConfig {
    /// Patches along one side; pixels beyond the last whole patch are not read.
    pub fn grid(&self) -> usize {
        self.image_size / self.patch_size
    }

    /// Class token + patches.
    pub fn seq_len(&self) -> usize {
        1 + self.grid() * self.grid()
    }

    /// Values in one RGB patch.
    pub fn patch_dim(&self) -> usize {
        3 * self.patch_size * self.patch_size
    }

    pub fn validate(&self) -> Result<()> {
        check_tower(
            "vision_config",
            self.hidden_size,
            self.num_attention_heads,
            self.projection_dim,
        )?;
        ensure!(
            self.num_channels == 3,
            "vision_config: num_channels {} is not supported, only RGB",
            self.num_channels
        );
        ensure!(
            self.patch_size > 0 && self.image_size >= self.patch_size,
            "vision_config: image_size {} / patch_size {}",
            self.image_size,
            self.patch_size
        );
        Ok(())
    }
}

fn check_tower(what: &str, width: usize, heads: usize, projection: usize) -> Result<()> {
    ensure!(
        heads > 0 && width > 0 && width.is_multiple_of(heads),
        "{what}: hidden_size {width} is not divisible by {heads} heads"
    );
    ensure!(projection > 0, "{what}: projection_dim is 0");
    Ok(())
}

/// The towers a checkpoint has.
#[derive(Debug, Clone, PartialEq)]
pub struct ClipConfig {
    pub text: Option<TextConfig>,
    pub vision: Option<VisionConfig>,
}

impl ClipConfig {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let text = rlx_core::weight_map::read_file_to_string(p)
            .with_context(|| format!("reading {}", p.display()))?;
        Self::from_json(&text).with_context(|| format!("parsing {}", p.display()))
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(text)?;
        if let Some(q) = v.get("quantization_config").filter(|q| !q.is_null()) {
            bail!("quantized checkpoints are not supported: {q}");
        }
        let arch = match v.get("architectures").and_then(Value::as_array) {
            Some(a) if !a.is_empty() => {
                ensure!(a.len() == 1, "several architectures: {a:?}");
                a[0].as_str()
            }
            _ => None,
        };
        let model_type = v.get("model_type").and_then(Value::as_str);
        let (text, vision) = match (arch, model_type) {
            (Some("CLIPModel"), _) | (None, Some("clip")) => (true, true),
            (Some("CLIPTextModelWithProjection"), _) | (None, Some("clip_text_model")) => {
                (true, false)
            }
            (Some("CLIPVisionModelWithProjection"), _) | (None, Some("clip_vision_model")) => {
                (false, true)
            }
            _ => bail!(
                "architecture {arch:?} (model_type {model_type:?}) is not supported: expected \
                 CLIPModel, CLIPTextModelWithProjection or CLIPVisionModelWithProjection"
            ),
        };
        // a single tower may also be described by the config of the whole model
        let nested = model_type == Some("clip");
        ensure!(
            nested || !(text && vision),
            "CLIPModel with model_type {model_type:?}"
        );
        let section = |name: &str| {
            if nested {
                sub_config(&v, name)
            } else {
                v.clone()
            }
        };
        let mut out = Self {
            text: text
                .then(|| parse(section("text_config"), "text_config"))
                .transpose()?,
            vision: vision
                .then(|| parse(section("vision_config"), "vision_config"))
                .transpose()?,
        };
        if let (Some(t), Some(i)) = (&mut out.text, &mut out.vision) {
            let e = match v.get("projection_dim") {
                None => 512,
                Some(e) => e.as_u64().context("projection_dim")? as usize,
            };
            (t.projection_dim, i.projection_dim) = (e, e);
        }
        out.validate()?;
        Ok(out)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.text.is_some() || self.vision.is_some(),
            "a CLIP model needs a tower"
        );
        self.text.iter().try_for_each(TextConfig::validate)?;
        self.vision.iter().try_for_each(VisionConfig::validate)?;
        if let (Some(t), Some(v)) = (&self.text, &self.vision) {
            ensure!(
                t.projection_dim == v.projection_dim,
                "the towers project to {} and {} dimensions",
                t.projection_dim,
                v.projection_dim
            );
        }
        Ok(())
    }

    /// Width of the shared space.
    pub fn projection_dim(&self) -> usize {
        let t = self.text.as_ref().map(|t| t.projection_dim);
        t.or(self.vision.as_ref().map(|v| v.projection_dim))
            .unwrap_or(0)
    }
}

/// `{name}_dict`, when set, describes the tower completely: `transformers` fills its
/// gaps with class defaults and lets the result replace every key of `{name}`.
fn sub_config(v: &Value, name: &str) -> Value {
    let set = |k: &str| v.get(k).filter(|c| !c.is_null()).cloned();
    set(&format!("{name}_dict"))
        .or_else(|| set(name))
        .unwrap_or_else(|| Value::Object(Default::default()))
}

fn parse<T: serde::de::DeserializeOwned>(mut v: Value, what: &str) -> Result<T> {
    // sizes may be written [n, n]
    for k in ["image_size", "patch_size"] {
        if let Some(Value::Array(a)) = v.get(k) {
            ensure!(
                a.len() == 2 && a[0] == a[1],
                "{what}: only square {k} is supported, got {a:?}"
            );
            v[k] = a[0].clone();
        }
    }
    serde_json::from_value(v).with_context(|| what.to_string())
}
