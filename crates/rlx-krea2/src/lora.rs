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

//! LoRA files. They are added to the outputs of the layers they change, not to the weights, so
//! that a quantized transformer stays as it is.

use std::cell::RefCell;
use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rlx_z_image::checkpoint::Checkpoint;
use serde_json::Value;

use crate::names::rename_lora;

/// The change of one layer: `up · down · x`, and an addition to its bias.
pub(crate) struct Change {
    pub rank: usize,
    /// `[inputs, rank]`, with all factors in it.
    pub down: Vec<f32>,
    /// `[rank, outputs]`.
    pub up: Vec<f32>,
}

/// An open LoRA file.
pub struct Lora {
    ck: Checkpoint,
    strength: f32,
    /// Alpha over rank for the layers that state none.
    factor: f32,
    label: String,
}

impl Lora {
    /// Open a file, whose change counts `strength` times. `of` is the transformer: a file that
    /// changes anything it does not have is an error.
    pub(crate) fn open(path: &Path, strength: f32, of: &Checkpoint) -> Result<Self> {
        ensure!(strength.is_finite(), "LoRA strength {strength}");
        let label = path.display().to_string();
        let ck = Checkpoint::open(path, &[], rename_lora)?;
        let factor = saved_factor(path).with_context(|| label.clone())?;
        let lora = Self {
            ck,
            strength,
            factor,
            label,
        };
        lora.check(of)?;
        Ok(lora)
    }

    fn check(&self, of: &Checkpoint) -> Result<()> {
        let names = RefCell::new(Vec::new());
        self.ck.unused(|name| {
            names.borrow_mut().push(name.to_string());
            Some("")
        })?;
        let names = names.into_inner();
        ensure!(!names.is_empty(), "{}: no tensors", self.label);
        for name in names {
            let (module, part) = name.rsplit_once('.').unwrap_or((&name, ""));
            let label = &self.label;
            let other = match part {
                "A" => "B",
                "B" | "alpha" => "A",
                "diff_b" => {
                    ensure!(
                        of.has(&format!("{module}.bias")),
                        "{label}: {name} is for a bias the transformer does not have"
                    );
                    continue;
                }
                _ => bail!("{label}: {name} is not of a LoRA this crate reads"),
            };
            ensure!(
                of.has(&format!("{module}.weight")),
                "{label}: {name} is for a layer the transformer does not have"
            );
            ensure!(
                self.ck.has(&format!("{module}.{other}")),
                "{label}: {name} without {module}.{other}"
            );
            // Of the packed 4-bit formats a byte holds two inputs; [`Self::change`] is exact.
            let stored = of.shape(&format!("{module}.weight"))?;
            let shape = self.ck.shape(&name)?;
            let fits = match (part, shape, stored) {
                ("A", &[_, cols], &[_, inputs]) => cols == inputs || cols == 2 * inputs,
                ("B", &[rows, _], &[outputs, _]) => rows == outputs,
                ("alpha", ..) => true,
                _ => false,
            };
            ensure!(
                fits,
                "{label}: {name} of shape {shape:?} is for another layer than one of {stored:?}"
            );
        }
        Ok(())
    }

    /// The change of a layer with `rows` outputs and `cols` inputs.
    pub(crate) fn change(&self, layer: &str, rows: usize, cols: usize) -> Result<Option<Change>> {
        let (a, b) = (format!("{layer}.A"), format!("{layer}.B"));
        if !self.ck.has(&a) {
            return Ok(None);
        }
        let shape = self.ck.shape(&a)?;
        ensure!(
            shape.len() == 2 && shape[0] > 0 && shape[1] == cols,
            "{}: {a} has shape {shape:?}, expected [rank, {cols}]",
            self.label
        );
        let rank = shape[0];
        let shape = self.ck.shape(&b)?;
        ensure!(
            shape == [rows, rank],
            "{}: {b} has shape {shape:?}, expected [{rows}, {rank}]",
            self.label
        );
        let alpha = format!("{layer}.alpha");
        let factor = match self.ck.has(&alpha) {
            true => self.ck.floats(&alpha, &[1])?[0] / rank as f32,
            false => self.factor,
        } * self.strength;
        let finite = |v: &[f32], name: &str| {
            ensure!(
                factor.is_finite() && v.iter().all(|v| v.is_finite()),
                "{}: {name} has numbers that are not finite",
                self.label
            );
            Ok(())
        };
        let mut down = turned(&self.ck.floats(&a, &[rank, cols])?, cols);
        let up = turned(&self.ck.floats(&b, &[rows, rank])?, rank);
        finite(&down, &a)?;
        finite(&up, &b)?;
        down.iter_mut().for_each(|v| *v *= factor);
        Ok(Some(Change { rank, down, up }))
    }

    /// The addition to the bias of a layer with `rows` outputs.
    pub(crate) fn bias(&self, layer: &str, rows: usize) -> Result<Option<Vec<f32>>> {
        let name = format!("{layer}.diff_b");
        if !self.ck.has(&name) {
            return Ok(None);
        }
        let mut v = self.ck.floats(&name, &[rows])?;
        v.iter_mut().for_each(|v| *v *= self.strength);
        ensure!(
            v.iter().all(|v| v.is_finite()),
            "{}: {name} has numbers that are not finite",
            self.label
        );
        Ok(Some(v))
    }
}

/// The transpose of a matrix with `cols` columns.
fn turned(m: &[f32], cols: usize) -> Vec<f32> {
    (0..cols)
        .flat_map(|c| m[c..].iter().step_by(cols).copied())
        .collect()
}

/// Alpha over rank as diffusers saves it, in the header of the file.
fn saved_factor(path: &Path) -> Result<f32> {
    let mut file = std::fs::File::open(path)?;
    let mut len = [0u8; 8];
    file.read_exact(&mut len)?;
    // The checkpoint has been opened: the header is there and is JSON.
    let mut header = Vec::new();
    file.take(u64::from_le_bytes(len))
        .read_to_end(&mut header)?;
    let header: Value = serde_json::from_slice(&header).unwrap_or_default();
    let Some(text) = header["__metadata__"]["lora_adapter_metadata"].as_str() else {
        return Ok(1.0);
    };
    let all: Value = serde_json::from_str(text).context("lora_adapter_metadata")?;
    let get = |key: &str| {
        let v = all
            .get(format!("transformer.{key}"))
            .or_else(|| all.get(key));
        v.filter(|v| !v.is_null()).cloned().unwrap_or_default()
    };
    for key in ["rank_pattern", "alpha_pattern"] {
        ensure!(
            get(key).as_object().is_none_or(|o| o.is_empty()),
            "a LoRA with its own {key} is not supported"
        );
    }
    for key in ["use_dora", "use_rslora", "lora_bias"] {
        ensure!(
            get(key).as_bool() != Some(true),
            "a LoRA with {key} is not supported"
        );
    }
    match (get("lora_alpha").as_f64(), get("r").as_f64()) {
        (Some(alpha), Some(r)) if r > 0.0 => Ok((alpha / r) as f32),
        _ => Ok(1.0),
    }
}
