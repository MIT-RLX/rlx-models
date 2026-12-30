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

//! Settings of the transformer and the noise schedule.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use rlx_z_image::Checkpoint;
use rlx_z_image::config::{Fields, read_json};
use serde_json::Value;

/// Blocks of the text embedder.
pub const TEXT_BLOCKS: usize = 2;

/// Steps of the training schedule.
const TRAIN_STEPS: usize = 1000;

/// Shape of the transformer (`transformer/config.json`).
#[derive(Clone, Debug, PartialEq)]
pub struct TransformerConfig {
    pub dim: usize,
    pub ffn_dim: usize,
    pub freq_dim: usize,
    pub latent_channels: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub rope_base: f64,
    pub text_dim: usize,
}

impl TransformerConfig {
    pub fn from_file(path: &Path) -> Result<Self> {
        Self::from_json(&read_json(path)?).with_context(|| path.display().to_string())
    }

    pub fn from_json(json: &Value) -> Result<Self> {
        let f = Fields(json);
        Self {
            dim: f.usize("dim")?,
            ffn_dim: f.usize("ffn_dim")?,
            freq_dim: f.usize("freq_dim")?,
            latent_channels: f.usize("latent_channels")?,
            num_heads: f.usize("num_heads")?,
            num_layers: f.usize("num_layers")?,
            rope_base: f.f64("rope_base", 10_000.0)?,
            text_dim: f.usize("text_dim")?,
        }
        .checked()
    }

    /// The settings of a single file, from the shapes of its tensors.
    pub fn infer(ck: &Checkpoint) -> Result<Self> {
        let side = |name: &str, i: usize| -> Result<usize> {
            let shape = ck.shape(name)?;
            let n = shape.get(i).copied().filter(|&n| n > 0);
            n.with_context(|| format!("{name} has shape {shape:?}"))
        };
        let dim = side("final_norm_video.weight", 0)?;
        let head = side("layers.0.q_norm.weight", 0)?;
        Self {
            dim,
            ffn_dim: side("layers.0.proj.ffn_down.weight", 1)?,
            freq_dim: side("time_embedding.0.weight", 1)?,
            latent_channels: side("final_linear_video.weight", 0)?,
            num_heads: dim / head,
            num_layers: ck.count("layers"),
            rope_base: 10_000.0,
            text_dim: side("text_embedder.proj.weight", 1)?,
        }
        .checked()
    }

    fn checked(self) -> Result<Self> {
        // The rotary positions have four axes of the same size, each of cosines and sines.
        ensure!(
            self.num_heads > 0
                && self.dim.is_multiple_of(self.num_heads)
                && self.head_dim() > 0
                && self.head_dim().is_multiple_of(8),
            "config: {} channels in {} heads",
            self.dim,
            self.num_heads
        );
        ensure!(
            self.freq_dim.is_multiple_of(2),
            "config: freq_dim is {}",
            self.freq_dim
        );
        ensure!(
            self.latent_channels.is_multiple_of(4),
            "config: latent_channels is {}",
            self.latent_channels
        );
        ensure!(
            (1..=1000).contains(&self.num_layers),
            "config: num_layers is {}",
            self.num_layers
        );
        ensure!(
            self.rope_base > 1.0,
            "config: rope_base is {}",
            self.rope_base
        );
        Ok(self)
    }

    pub fn head_dim(&self) -> usize {
        self.dim / self.num_heads
    }
}

/// The published noise schedule (`scheduler/scheduler_config.json`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Schedule {
    pub shift: f32,
    /// Shift of the schedule the model was trained on, whose levels the steps are moved to.
    pub training_shift: f32,
}

impl Default for Schedule {
    fn default() -> Self {
        Self {
            shift: 5.0,
            training_shift: 1.0,
        }
    }
}

impl Schedule {
    pub fn from_file(path: &Path) -> Result<Self> {
        Self::from_json(&read_json(path)?).with_context(|| path.display().to_string())
    }

    pub fn from_json(json: &Value) -> Result<Self> {
        let f = Fields(json);
        f.only("num_train_timesteps", &Value::from(TRAIN_STEPS))?;
        let d = Self::default();
        let s = Self {
            shift: f.f64("shift", d.shift.into())? as f32,
            training_shift: f.f64("training_shift", d.training_shift.into())? as f32,
        };
        s.check()?;
        Ok(s)
    }

    pub fn check(&self) -> Result<()> {
        for s in [self.shift, self.training_shift] {
            ensure!(s.is_finite() && s > 0.0, "a schedule shift of {s}");
        }
        Ok(())
    }

    /// Noise levels from 1 down to 0, one more than there are steps. Steps that fall on the same
    /// training level are merged, so there can be fewer than asked for.
    pub fn sigmas(&self, steps: usize) -> Vec<f32> {
        let mut train = grid(TRAIN_STEPS, self.training_shift);
        train.reverse();
        let mut out: Vec<f32> = Vec::with_capacity(steps + 1);
        for s in grid(steps, self.shift) {
            let upper = train.partition_point(|&t| t < s).min(TRAIN_STEPS - 1);
            let (lower, upper) = (train[upper.saturating_sub(1)], train[upper]);
            let near = if (s - lower).abs() <= (upper - s).abs() {
                lower
            } else {
                upper
            };
            if out.last() != Some(&near) {
                out.push(near);
            }
        }
        out.push(0.0);
        out
    }
}

/// `count` shifted noise levels, falling from 1, as the published scheduler computes them in f32.
fn grid(count: usize, shift: f32) -> Vec<f32> {
    let lower = f64::from(shift) / (TRAIN_STEPS as f64 + f64::from(shift) - 1.0);
    linspace(1.0, lower as f32, count)
        .into_iter()
        .map(|v| shift * v / (1.0 + (shift - 1.0) * v))
        .collect()
}

/// `torch.linspace` in f32, which counts from the nearer end and rounds once.
fn linspace(from: f32, to: f32, count: usize) -> Vec<f32> {
    if count < 2 {
        return vec![from; count];
    }
    let step = (to - from) / (count - 1) as f32;
    (0..count)
        .map(|i| {
            if i < count / 2 {
                step.mul_add(i as f32, from)
            } else {
                step.mul_add(-((count - 1 - i) as f32), to)
            }
        })
        .collect()
}
