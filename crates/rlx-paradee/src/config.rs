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

//! What the checkpoint says about itself.

use std::collections::HashMap;

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

/// The language a voice speaks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Language {
    American,
    British,
    Hindi,
    French,
    Spanish,
}

impl Language {
    fn read(code: &str) -> Result<Self> {
        Ok(match code {
            "en-us" => Self::American,
            "en-gb" => Self::British,
            "hi" => Self::Hindi,
            "fr" | "fr-fr" => Self::French,
            "es" => Self::Spanish,
            _ => bail!("the language {code:?} is not supported"),
        })
    }

    pub fn code(self) -> &'static str {
        match self {
            Self::American => "en-us",
            Self::British => "en-gb",
            Self::Hindi => "hi",
            Self::French => "fr",
            Self::Spanish => "es",
        }
    }

    pub fn is_english(self) -> bool {
        matches!(self, Self::American | Self::British)
    }
}

/// `config.json`.
#[derive(Clone, Debug)]
pub struct Config {
    pub sample_rate: u32,
    /// Ids the network has, used or not.
    pub symbols: usize,
    /// Voices in the order of the style tables, the default one first.
    pub voices: Vec<String>,
    pub languages: Vec<Language>,
    /// Ids of the phonemes; other characters are left out.
    pub vocab: HashMap<char, usize>,
}

impl Config {
    pub fn read(json: &Value) -> Result<Self> {
        let kind = json["model_type"].as_str().unwrap_or("nothing");
        ensure!(
            kind == "paradee",
            "config.json describes {kind}, not paradee"
        );
        let rate = json["sample_rate"]
            .as_u64()
            .context("config.json: sample_rate")?;
        ensure!(
            rate == 24_000,
            "a sample rate of {rate} is not supported: the pitch frames and windows are for 24000"
        );
        let symbols = json["n_token"].as_u64().context("config.json: n_token")? as usize;
        let voices = json["voices"].as_array().context("config.json: voices")?;
        let voices: Vec<String> = voices
            .iter()
            .map(|v| Ok(v.as_str().context("config.json: voices")?.to_string()))
            .collect::<Result<_>>()?;
        ensure!(!voices.is_empty(), "config.json lists no voices");
        let languages = voices
            .iter()
            .map(|voice| {
                let code = json["languages"][voice].as_str();
                Language::read(code.with_context(|| format!("no language for the voice {voice}"))?)
            })
            .collect::<Result<_>>()?;
        let vocab = json["vocab"].as_object().context("config.json: vocab")?;
        let vocab = vocab
            .iter()
            .map(|(key, id)| {
                let mut chars = key.chars();
                let (Some(c), None) = (chars.next(), chars.next()) else {
                    bail!("config.json: the phoneme {key:?} is not one character");
                };
                let id = id.as_u64().context("config.json: vocab")? as usize;
                ensure!(
                    id < symbols,
                    "config.json: the id {id} of {key:?} is too large"
                );
                Ok((c, id))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            sample_rate: rate as u32,
            symbols,
            voices,
            languages,
            vocab,
        })
    }
}
