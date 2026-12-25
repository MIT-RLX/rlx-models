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

//! `config.json` of a `CLIPVisionModelWithProjection`.

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::path::Path;

/// Vision tower dimensions. Absent keys take `CLIPVisionConfig`'s defaults,
/// as `transformers` leaves defaults out of some files.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default)]
pub struct OpenClipVisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub image_size: usize,
    pub patch_size: usize,
    pub projection_dim: usize,
    pub layer_norm_eps: f32,
    pub hidden_act: String,
}

impl Default for OpenClipVisionConfig {
    fn default() -> Self {
        Self {
            hidden_size: 768,
            intermediate_size: 3072,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            image_size: 224,
            patch_size: 32,
            projection_dim: 512,
            layer_norm_eps: 1e-5,
            hidden_act: "quick_gelu".into(),
        }
    }
}

impl OpenClipVisionConfig {
    /// `laion/CLIP-ViT-H-14-laion2B-s32B-b79K`, vision tower.
    pub fn vit_h_14() -> Self {
        Self {
            hidden_size: 1280,
            intermediate_size: 5120,
            num_hidden_layers: 32,
            num_attention_heads: 16,
            image_size: 224,
            patch_size: 14,
            projection_dim: 1024,
            layer_norm_eps: 1e-5,
            hidden_act: "gelu".into(),
        }
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let text = rlx_core::weight_map::read_file_to_string(p)
            .with_context(|| format!("reading {}", p.display()))?;
        let c: Self =
            serde_json::from_str(&text).with_context(|| format!("parsing {}", p.display()))?;
        c.validate()?;
        Ok(c)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.hidden_act == "gelu",
            "hidden_act {:?} is not supported: OpenCLIP LAION towers use \"gelu\"",
            self.hidden_act
        );
        ensure!(
            self.num_attention_heads > 0
                && self.hidden_size.is_multiple_of(self.num_attention_heads),
            "hidden_size {} is not divisible by {} heads",
            self.hidden_size,
            self.num_attention_heads
        );
        ensure!(
            self.patch_size > 0 && self.image_size >= self.patch_size,
            "image_size {} / patch_size {}",
            self.image_size,
            self.patch_size
        );
        Ok(())
    }

    /// Patches along one side.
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
}
