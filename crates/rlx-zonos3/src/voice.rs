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

//! The release's voices: codec codes of a recording, a speaker embedding, or prompt rows.

use anyhow::{Context, Result, bail};
use rlx_core::AssetSource;
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;

use crate::graph::{Table, read_f32};
use crate::weights::Weights;

/// The voice used when none is asked for.
pub const DEFAULT: &str = "Savannah";

/// What a text is read after.
#[derive(Debug, Clone, PartialEq)]
pub enum Speaker {
    /// Nothing: a voice the model makes up.
    Nobody,
    /// Codec codes of a recording, `[frames, codebooks]`.
    Codes(Vec<i32>),
    /// The speaker encoder's embedding of a recording.
    Embedding(Vec<f32>),
}

pub struct Voice {
    pub name: String,
    /// Codes as in [`Speaker::Codes`].
    pub codes: Option<Vec<i32>>,
    pub embedding: Option<Vec<f32>>,
    /// The codes' prompt rows, already embedded.
    pub rows: Option<Table>,
}

/// The voices of `voices.safetensors`, if there is one, and those among the weights.
pub fn list(files: &AssetSource, w: &Weights, codebooks: usize, dim: usize) -> Result<Vec<Voice>> {
    let mut out = Vec::new();
    if files.exists("voices.safetensors") {
        out = read(&files.read("voices.safetensors")?, codebooks).context("voices.safetensors")?;
    }
    for full in w.names().filter(|n| n.starts_with("voice.")) {
        // `voice.Savannah_en-American_F_1`
        let name = full["voice.".len()..].split('_').next().unwrap_or(full);
        if out.iter().any(|v| v.name == name) {
            continue;
        }
        let rows = w.shape(full).and_then(|s| s.first()).copied().unwrap_or(0);
        out.push(Voice {
            name: name.to_string(),
            codes: None,
            embedding: None,
            rows: Some(Table::new(w.get(full, &[rows, dim])?)?),
        });
    }
    out.sort_by(|a, b| (a.name != DEFAULT, &a.name).cmp(&(b.name != DEFAULT, &b.name)));
    Ok(out)
}

fn read(bytes: &[u8], codebooks: usize) -> Result<Vec<Voice>> {
    let file = SafeTensors::deserialize(bytes)?;
    let mut out = Vec::new();
    for name in file.names() {
        let Some(voice) = name.strip_suffix(".codes") else {
            continue;
        };
        let codes = file.tensor(name)?;
        let embedding = (file.tensor(&format!("{voice}.embedding")).ok())
            .filter(|t| t.dtype() == Dtype::F32)
            .map(|t| read_f32(t.data()));
        if codes.dtype() != Dtype::I32 || codes.shape().get(1) != Some(&codebooks) {
            bail!("{name} is {:?} {:?}", codes.dtype(), codes.shape());
        }
        let codes = (codes.data().chunks_exact(4))
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        out.push(Voice {
            name: voice.to_string(),
            codes: Some(codes),
            embedding,
            rows: None,
        });
    }
    Ok(out)
}

/// A line on each voice from `voices.json`: language, style and gender.
pub fn describe(files: &AssetSource) -> Vec<(String, String)> {
    let index = (files.read_to_string("voices.json").ok())
        .and_then(|s| serde_json::from_str::<Value>(&s).ok());
    let about = |v: &Value| {
        let part = |key: &str| v.get(key).and_then(Value::as_str).unwrap_or("");
        format!(
            "{}, {}, {}",
            part("language"),
            part("style"),
            part("gender")
        )
    };
    (index
        .as_ref()
        .and_then(Value::as_object)
        .into_iter()
        .flatten())
    .map(|(name, v)| (name.clone(), about(v)))
    .collect()
}
