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

//! CLIP's byte-level BPE: NFC, whitespace runs to one space, lower case, words ending
//! in `</w>`; `<|startoftext|> … <|endoftext|>`, truncated to the context length with
//! the end token kept.

use std::path::Path;

use anyhow::{Context, Result, anyhow, ensure};
use rlx_core::weight_map::{read_file, read_file_to_string};
use serde_json::{Value, json};
use tokenizers::Tokenizer;

const SOT: &str = "<|startoftext|>";
const EOT: &str = "<|endoftext|>";

pub struct ClipTokenizer {
    tk: Tokenizer,
    sot: u32,
    eot: u32,
    max_len: usize,
}

impl ClipTokenizer {
    /// From a folder with `tokenizer.json`, or with `vocab.json` and `merges.txt`.
    pub fn from_dir(dir: &Path, max_len: usize) -> Result<Self> {
        let json = dir.join("tokenizer.json");
        let bytes = if json.is_file() {
            read_file(&json)?
        } else {
            let read = |f: &str| {
                read_file_to_string(&dir.join(f))
                    .with_context(|| format!("no tokenizer.json, and no {f} in {}", dir.display()))
            };
            from_vocab(&read("vocab.json")?, &read("merges.txt")?)?
        };
        Self::from_json(&bytes, max_len)
    }

    /// Whether [`Self::from_dir`] would find its files.
    pub fn exists(dir: &Path) -> bool {
        let has = |f: &str| dir.join(f).is_file();
        has("tokenizer.json") || (has("vocab.json") && has("merges.txt"))
    }

    /// From the contents of a `tokenizer.json`.
    pub fn from_json(bytes: &[u8], max_len: usize) -> Result<Self> {
        ensure!(max_len >= 2, "a context of {max_len} tokens");
        let mut tk = Tokenizer::from_bytes(bytes).map_err(|e| anyhow!("CLIP tokenizer: {e}"))?;
        // truncation and the special tokens are applied in `encode`
        tk.with_padding(None);
        tk.with_truncation(None)
            .map_err(|e| anyhow!("CLIP tokenizer: {e}"))?;
        let id = |t: &str| {
            tk.token_to_id(t)
                .with_context(|| format!("the tokenizer has no {t}"))
        };
        let (sot, eot) = (id(SOT)?, id(EOT)?);
        Ok(Self {
            tk,
            sot,
            eot,
            max_len,
        })
    }

    /// `[start] text [end]`, at most `max_len` ids, not padded.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .tk
            .encode(text, false)
            .map_err(|e| anyhow!("tokenizing {text:?}: {e}"))?;
        let body = enc.get_ids();
        let body = &body[..body.len().min(self.max_len - 2)];
        Ok([&[self.sot], body, &[self.eot]].concat())
    }
}

/// The `tokenizer.json` that `transformers`' `CLIPTokenizer` builds from the original files.
fn from_vocab(vocab: &str, merges: &str) -> Result<Vec<u8>> {
    let vocab: Value = serde_json::from_str(vocab).context("vocab.json")?;
    let merges: Vec<&str> = merges
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with("#version"))
        .collect();
    let id = |t: &str| {
        vocab[t]
            .as_u64()
            .with_context(|| format!("vocab.json has no {t}"))
    };
    let (sot, eot) = (id(SOT)?, id(EOT)?);
    let special = |id: u64, t: &str, normalized: bool| {
        json!({"id": id, "content": t, "single_word": false, "lstrip": false,
               "rstrip": false, "normalized": normalized, "special": true})
    };
    let words = r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+";
    Ok(serde_json::to_vec(&json!({
        "version": "1.0",
        "added_tokens": [special(sot, SOT, true), special(eot, EOT, false)],
        "normalizer": {"type": "Sequence", "normalizers": [
            {"type": "NFC"},
            {"type": "Replace", "pattern": {"Regex": r"\s+"}, "content": " "},
            {"type": "Lowercase"},
        ]},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": words}, "behavior": "Removed", "invert": true},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true},
        ]},
        "model": {"type": "BPE", "unk_token": EOT, "continuing_subword_prefix": "",
                  "end_of_word_suffix": "</w>", "fuse_unk": false,
                  "vocab": vocab, "merges": merges},
    }))?)
}
