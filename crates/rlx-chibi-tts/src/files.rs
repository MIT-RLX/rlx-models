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
//! Finding and reading the files of the two models.

use anyhow::{Context, Result, ensure};
use rlx_core::AssetSource;
use rlx_gguf::GgufFile;
use serde_json::Value;

use crate::weights::{Weights, settings};

/// How the weights are stored. All give nearly the same speech; int4 is the smallest download.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Int4,
    Int8,
    Float,
}

impl Precision {
    pub const ALL: [Self; 3] = [Self::Int4, Self::Int8, Self::Float];

    pub fn name(self) -> &'static str {
        match self {
            Self::Int4 => "int4",
            Self::Int8 => "int8",
            Self::Float => "float",
        }
    }
}

/// Settings and tensors of one model.
pub struct Checkpoint {
    /// Name of the file with the weights.
    pub file: String,
    pub settings: Value,
    pub weights: Weights,
}

/// The weight file of `model` and the folder it is in: beside the source's root, in a folder of
/// the model's name, or where the published repositories have it.
fn find(files: &AssetSource, model: &str, precision: Precision) -> Option<(String, String)> {
    let name = precision.name();
    let folders = [String::new(), format!("{model}/")];
    folders.into_iter().find_map(|folder| {
        if precision == Precision::Float {
            let file = format!("{folder}model.safetensors");
            let json = files.read_json::<Value>(&format!("{folder}config.json"));
            // in the root, it may be the other model's
            let ours = files.exists(&file) && json.is_ok_and(|j| j["model"] == model);
            return ours.then_some((folder, file));
        }
        let names = ["", "chibi-runtime/"].map(|f| format!("{folder}{f}{model}-{name}.gguf"));
        let file = names.into_iter().find(|n| files.exists(n));
        file.map(|file| (folder, file))
    })
}

impl Checkpoint {
    /// The checkpoint of `model` in the precision asked for, or the first there is.
    pub fn open(files: &AssetSource, model: &str, precision: Option<Precision>) -> Result<Self> {
        let wanted: Vec<Precision> = match precision {
            Some(p) => vec![p],
            None => Precision::ALL.to_vec(),
        };
        let found = wanted.iter().find_map(|&p| find(files, model, p));
        let (folder, file) = found.with_context(|| {
            let names = wanted.iter().map(|p| match p {
                Precision::Float => "model.safetensors with its config.json".into(),
                p => format!("{model}-{}.gguf", p.name()),
            });
            let names: Vec<String> = names.collect();
            format!(
                "no {model} weights: looked for {} here, in {model}/ and in chibi-runtime/",
                names.join(", ")
            )
        })?;
        let open = || -> Result<(Value, Weights)> {
            if file.ends_with(".gguf") {
                let gguf = GgufFile::from_bytes(files.read_vec(&file)?)?;
                Ok((settings(&gguf, model)?, Weights::gguf(&gguf)?))
            } else {
                let json = files.read_json(&format!("{folder}config.json"))?;
                Ok((json, Weights::safetensors(&files.read(&file)?)?))
            }
        };
        let (settings, weights) = open().with_context(|| format!("reading {file}"))?;
        Ok(Self {
            file,
            settings,
            weights,
        })
    }
}

/// chibi-yomi's English word dictionary.
pub fn dictionary(files: &AssetSource) -> Result<String> {
    let names = ["words.tsv", "chibi-yomi/words.tsv"];
    let name = names.into_iter().find(|n| files.exists(n));
    ensure!(
        name.is_some(),
        "no words.tsv, the English word dictionary of chibi-yomi, here or in chibi-yomi/"
    );
    files.read_to_string(name.unwrap_or_default())
}
