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

//! The checkpoint's byte-level BPE, from `tokenizer.json` or
//! `vocab.json` + `merges.txt`.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, ensure};
use rlx_core::tokenizer::cached_tokenizer;
use serde_json::Value;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::{AddedToken, Tokenizer};

use crate::config::Arch;

pub struct Gpt2Tokenizer {
    inner: Arc<Tokenizer>,
    /// Put before every text (OPT).
    bos: Option<u32>,
}

fn json(path: &Path) -> Result<Value> {
    if !path.is_file() {
        return Ok(Value::Null);
    }
    let text = std::fs::read_to_string(path)?;
    serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
}

/// A special token of a tokenizer config: a string or an `AddedToken` object.
fn special(v: &Value, key: &str) -> Option<String> {
    let t = v.get(key)?;
    let s = t.as_str().or_else(|| t.get("content")?.as_str())?;
    Some(s.to_string())
}

fn from_vocab(dir: &Path, specials: &[String]) -> Result<Tokenizer> {
    let (vocab, merges) = (dir.join("vocab.json"), dir.join("merges.txt"));
    ensure!(
        vocab.is_file() && merges.is_file(),
        "{}: no tokenizer.json, and no vocab.json with merges.txt",
        dir.display()
    );
    let name = |p: &Path| p.to_str().map(str::to_string).context("non-UTF-8 path");
    let bpe = BPE::from_file(&name(&vocab)?, &name(&merges)?)
        .build()
        .map_err(|e| anyhow!("{}: {e}", vocab.display()))?;
    let mut t = Tokenizer::new(bpe);
    t.with_pre_tokenizer(Some(ByteLevel::default().add_prefix_space(false)));
    t.with_decoder(Some(ByteLevel::default()));
    for s in specials {
        ensure!(
            t.token_to_id(s).is_some(),
            "special token {s:?} is not in {}",
            vocab.display()
        );
        t.add_special_tokens(&[AddedToken::from(s.clone(), true)]);
    }
    Ok(t)
}

impl Gpt2Tokenizer {
    /// The tokenizer in a checkpoint directory.
    pub fn from_dir(dir: &Path, arch: Arch) -> Result<Self> {
        let cfg = json(&dir.join("tokenizer_config.json"))?;
        let map = json(&dir.join("special_tokens_map.json"))?;
        let find = |key: &str| special(&cfg, key).or_else(|| special(&map, key));
        let default = match arch {
            Arch::Gpt2 => "<|endoftext|>",
            Arch::Opt => "</s>",
        };
        let bos = find("bos_token").unwrap_or_else(|| default.to_string());
        let mut specials = vec![bos.clone()];
        for key in ["eos_token", "unk_token", "pad_token"] {
            specials.extend(find(key).filter(|s| !specials.contains(s)));
        }
        let file = dir.join("tokenizer.json");
        let inner = if file.is_file() {
            cached_tokenizer(&file, || {
                Tokenizer::from_file(&file).map_err(|e| anyhow!("{}: {e}", file.display()))
            })?
        } else {
            cached_tokenizer(&dir.join("vocab.json"), || from_vocab(dir, &specials))?
        };
        let add_bos = cfg.get("add_bos_token").and_then(Value::as_bool);
        let bos = if add_bos.unwrap_or(arch == Arch::Opt) {
            let id = inner.token_to_id(&bos);
            Some(id.with_context(|| format!("{bos:?} is not in the vocabulary"))?)
        } else {
            None
        };
        Ok(Self { inner, bos })
    }

    /// Token ids of `text`, after the start token where the model has one.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let run = |special: bool| -> Result<Vec<u32>> {
            let e = self.inner.encode(text, special);
            Ok(e.map_err(|e| anyhow!("tokenize: {e}"))?.get_ids().to_vec())
        };
        let mut ids = run(true)?;
        if let Some(bos) = self.bos
            && ids == run(false)?
        {
            // the file's own post-processor did not add it
            ids.insert(0, bos);
        }
        Ok(ids)
    }

    /// Text of `ids`, without special tokens.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let text = self.inner.decode(ids, true);
        text.map_err(|e| anyhow!("detokenize: {e}"))
    }
}
