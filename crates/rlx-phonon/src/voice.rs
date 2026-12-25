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

//! Voices: speaker latents in safetensors files next to the model.

use std::collections::HashMap;

use anyhow::{Context, Result, anyhow, bail};
use rlx_core::AssetSource;
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;

use crate::weights::read_f32;

const DEFAULT_FILE: &str = "default-voice.safetensors";
const CATALOG: &str = "voices.jsonl";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub name: String,
    /// The file's stem, also accepted as a name.
    pub id: String,
    pub file: String,
}

/// The voices of a model: `default-voice.safetensors` as "default" first, then the files of
/// `voices/` and `embeddings/`, named by `voices.jsonl` when there is one.
pub fn list(files: &AssetSource) -> Result<Vec<Entry>> {
    let mut all = files.names()?;
    all.sort();
    let catalog = [CATALOG, "voices/voices.jsonl"]
        .iter()
        .find(|f| all.iter().any(|n| n == *f));
    let titles = match catalog {
        Some(f) => read_catalog(&files.read_to_string(f)?).with_context(|| f.to_string())?,
        None => HashMap::new(),
    };
    let mut out: Vec<Entry> = Vec::new();
    if all.iter().any(|n| n == DEFAULT_FILE) {
        out.push(Entry {
            name: "default".into(),
            id: "default".into(),
            file: DEFAULT_FILE.into(),
        });
    }
    for dir in ["voices/", "embeddings/"] {
        for file in &all {
            let id = file
                .strip_prefix(dir)
                .and_then(|f| f.strip_suffix(".safetensors"))
                .filter(|id| !id.contains('/'));
            let Some(id) = id else { continue };
            let mut name = titles.get(id).map_or(id, String::as_str);
            if out.iter().any(|e| e.name == name) {
                name = id;
            }
            if out.iter().any(|e| e.name == name) {
                continue;
            }
            out.push(Entry {
                name: name.into(),
                id: id.into(),
                file: file.clone(),
            });
        }
    }
    Ok(out)
}

/// File stem to voice name.
fn read_catalog(text: &str) -> Result<HashMap<String, String>> {
    let mut out = HashMap::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let entry: Value = serde_json::from_str(line).with_context(|| format!("line {}", i + 1))?;
        let (Some(name), Some(file)) = (entry["name"].as_str(), entry["filename"].as_str()) else {
            bail!("line {} has no name or no filename", i + 1);
        };
        let stem = file.rsplit('/').next().unwrap_or(file);
        let stem = stem.strip_suffix(".safetensors").unwrap_or(stem);
        out.insert(stem.to_string(), name.to_string());
    }
    Ok(out)
}

/// A voice file's content, row by row.
#[derive(Debug, Clone, PartialEq)]
pub enum Voice {
    /// Prompt rows, `[rows, d_model]`.
    Rows(Vec<f32>),
    /// Speaker latents, `[rows, voice_dim]`, to go through the model's projection.
    Latents(Vec<f32>),
}

/// Read a voice made by one of `exts` (`sig@epoch`; empty takes any).
pub fn read(bytes: &[u8], exts: &[String], d_model: usize, voice_dim: usize) -> Result<Voice> {
    let file = SafeTensors::deserialize(bytes).context("not a safetensors file")?;
    let (_, header) = SafeTensors::read_metadata(bytes)?;
    let meta = header.metadata().clone().unwrap_or_default();
    let ext = match (meta.get("model_ext"), meta.get("sig"), meta.get("epoch")) {
        (Some(ext), _, _) => Some(ext.clone()),
        (None, Some(sig), Some(epoch)) => Some(format!("{sig}@{epoch}")),
        _ => None,
    };
    if let Some(ext) = ext
        && !exts.is_empty()
        && !exts.contains(&ext)
    {
        bail!("made for another model: encoded by {ext:?}, this model takes {exts:?}");
    }
    let names = file.names();
    let (name, latents) = if names.contains(&"emb") {
        ("emb", false)
    } else if names.contains(&"speaker_wavs") {
        ("speaker_wavs", true)
    } else {
        let first = names.first().ok_or_else(|| anyhow!("no tensor in it"))?;
        (*first, false)
    };
    let view = file.tensor(name)?;
    let (a, b) = match view.shape() {
        [a, b] | [1, a, b] => (*a, *b),
        other => bail!("{name} is {other:?}, expected two dimensions"),
    };
    let data = match view.dtype() {
        Dtype::F32 => read_f32(view.data()),
        other => bail!("{name} is {other:?}, expected F32"),
    };
    let (width, wanted) = if latents {
        (a, voice_dim)
    } else {
        (b, d_model)
    };
    if width != wanted || data.is_empty() {
        bail!("{name} is [{a}, {b}], this model takes a width of {wanted}");
    }
    if !latents {
        return Ok(Voice::Rows(data));
    }
    // Stored as channels by frames.
    let frames = |t: usize| (0..a).map(move |c| (c, t));
    let rows = (0..b).flat_map(frames).map(|(c, t)| data[c * b + t]);
    Ok(Voice::Latents(rows.collect()))
}
