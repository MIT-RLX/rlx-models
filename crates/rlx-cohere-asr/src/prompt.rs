// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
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

//! The decoder prompt: `▁ <|startofcontext|> <|startoftranscript|> <|pnc|>
//! <|{verbatim,clean}|> <|{language or unklang}|>` (`processor_config.json`'s
//! `prompt_template`), with ids read from `tokenizer.json`'s added tokens.

use std::collections::HashMap;

use anyhow::{Result, anyhow, bail};

/// Languages the model was trained on.
pub const LANGUAGES: [&str; 14] = [
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
];

/// Languages whose chunk transcripts are joined without a space.
pub const NO_SPACE_LANGUAGES: [&str; 2] = ["ja", "zh"];

/// Transcript modes.
pub const MODES: [&str; 2] = ["verbatim", "clean"];

/// Prompt token ids.
#[derive(Debug, Clone)]
pub struct Prompt {
    start: u32,
    special: HashMap<String, u32>,
}

impl Prompt {
    /// Read the added (special) tokens of a `tokenizer.json`.
    pub fn from_tokenizer_json(raw: &str, decoder_start_token_id: u32) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_str(raw)?;
        let special = v["added_tokens"]
            .as_array()
            .ok_or_else(|| anyhow!("cohere-asr: tokenizer.json has no added_tokens"))?
            .iter()
            .filter_map(|t| Some((t["content"].as_str()?.to_string(), t["id"].as_u64()? as u32)))
            .collect();
        Ok(Self {
            start: decoder_start_token_id,
            special,
        })
    }

    fn id(&self, token: &str) -> Result<u32> {
        self.special
            .get(token)
            .copied()
            .ok_or_else(|| anyhow!("cohere-asr: token {token} not in the tokenizer"))
    }

    /// Prompt ids for `language` (`None` detects it) and `mode`.
    pub fn ids(&self, language: Option<&str>, mode: &str) -> Result<Vec<u32>> {
        if !MODES.contains(&mode) {
            bail!("cohere-asr: transcript mode {mode:?}, expected one of {MODES:?}");
        }
        let lang = match language {
            Some(l) if LANGUAGES.contains(&l) => format!("<|{l}|>"),
            Some(l) => bail!(
                "cohere-asr: unsupported language {l:?}; one of {LANGUAGES:?} or none to detect"
            ),
            None => "<|unklang|>".to_string(),
        };
        Ok(vec![
            self.start,
            self.id("<|startofcontext|>")?,
            self.id("<|startoftranscript|>")?,
            self.id("<|pnc|>")?,
            self.id(&format!("<|{mode}|>"))?,
            self.id(&lang)?,
        ])
    }
}

/// Chinese characters or kana (the processor's `_is_chinese_or_japanese_char`).
fn is_chinese_or_japanese_char(c: char) -> bool {
    matches!(c as u32,
        0x4E00..=0x9FFF
        | 0x3400..=0x4DBF
        | 0x20000..=0x2A6DF
        | 0x2A700..=0x2B73F
        | 0x2B740..=0x2B81F
        | 0x2B820..=0x2CEAF
        | 0xF900..=0xFAFF
        | 0x2F800..=0x2FA1F
        | 0x3040..=0x30FF
        | 0x31F0..=0x31FF
        | 0xFF66..=0xFF9F)
}

/// Whether most letters of `text` are Chinese characters or kana: how the
/// chunks of an audio transcribed without a language are joined.
pub fn is_chinese_or_japanese_script(text: &str) -> bool {
    let letters: Vec<char> = text.chars().filter(|c| c.is_alphabetic()).collect();
    2 * letters
        .iter()
        .filter(|&&c| is_chinese_or_japanese_char(c))
        .count()
        > letters.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn script_guess() {
        assert!(is_chinese_or_japanese_script("今日は良い天気です"));
        assert!(!is_chinese_or_japanese_script("Hello there, 你"));
    }
}
