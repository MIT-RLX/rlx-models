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

//! RoBERTa's tokenizer from `tokenizer.json`: `<s> … </s>`, truncated with the end token
//! kept.

use std::path::Path;

use anyhow::{Context, Result, anyhow, ensure};
use tokenizers::Tokenizer;

pub struct ClapTokenizer {
    tk: Tokenizer,
    start: u32,
    end: u32,
    max_len: usize,
}

impl ClapTokenizer {
    /// From a folder with `tokenizer.json`.
    pub fn from_dir(dir: &Path, max_len: usize) -> Result<Self> {
        let path = dir.join("tokenizer.json");
        let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_json(&bytes, max_len).with_context(|| format!("in {}", path.display()))
    }

    /// From the contents of a `tokenizer.json`.
    pub fn from_json(bytes: &[u8], max_len: usize) -> Result<Self> {
        ensure!(max_len >= 2, "a context of {max_len} tokens");
        let err = |e: tokenizers::Error| anyhow!("{e}");
        let mut tk = Tokenizer::from_bytes(bytes).map_err(err)?;
        // truncation and the special tokens are applied in `encode`
        tk.with_padding(None);
        tk.with_truncation(None).map_err(err)?;
        let id = |t: &str| {
            tk.token_to_id(t)
                .with_context(|| format!("the tokenizer has no {t}"))
        };
        let (start, end) = (id("<s>")?, id("</s>")?);
        Ok(Self {
            tk,
            start,
            end,
            max_len,
        })
    }

    /// Token ids, not padded.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .tk
            .encode(text, false)
            .map_err(|e| anyhow!("tokenizing {text:?}: {e}"))?;
        let body = enc.get_ids();
        let body = &body[..body.len().min(self.max_len - 2)];
        Ok([&[self.start], body, &[self.end]].concat())
    }
}
