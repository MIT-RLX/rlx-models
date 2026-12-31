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

//! T5 tokenizer: `tokenizer.json`, or `spiece.model` when that is all the
//! checkpoint has (mT5).

use anyhow::{Context, Result, anyhow, bail};
use rlx_core::sentencepiece::SentencePiece;
use std::path::Path;
use tokenizers::Tokenizer;
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::pre_tokenizers::metaspace::{Metaspace, PrependScheme};
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::whitespace::WhitespaceSplit;

const EOS: &str = "</s>";

enum Backend {
    Hf(Box<Tokenizer>),
    Spm {
        sp: Box<SentencePiece>,
        /// `<extra_id_0>` … placed after the SentencePiece vocabulary, in
        /// reverse order.
        extra_ids: u32,
    },
}

pub struct T5Tokenizer {
    backend: Backend,
    eos: u32,
    /// `clean_up_tokenization_spaces`: undo the space before punctuation.
    clean_up: bool,
}

impl T5Tokenizer {
    /// Load from a model directory.
    pub fn load(dir: &Path) -> Result<Self> {
        let config = dir.join("tokenizer_config.json");
        let config: serde_json::Value = if config.is_file() {
            serde_json::from_str(&std::fs::read_to_string(&config)?)
                .with_context(|| format!("t5: parsing {}", config.display()))?
        } else {
            serde_json::Value::Null
        };
        let clean_up = config["clean_up_tokenization_spaces"] == true;
        let json = dir.join("tokenizer.json");
        if json.is_file() {
            let mut tk = Tokenizer::from_file(&json)
                .map_err(|e| anyhow!("t5: loading {}: {e}", json.display()))?;
            let eos = tk
                .token_to_id(EOS)
                .context("t5: tokenizer.json has no </s>")?;
            // As transformers' T5Tokenizer does whatever the file says:
            // Flan-T5's file would put a lone "▁" before each sentinel.
            let metaspace = Metaspace::new('▁', PrependScheme::Always, true);
            let steps: Vec<PreTokenizerWrapper> = vec![WhitespaceSplit.into(), metaspace.into()];
            tk.with_pre_tokenizer(Some(Sequence::new(steps)));
            return Ok(Self {
                backend: Backend::Hf(Box::new(tk)),
                eos,
                clean_up,
            });
        }
        let spm = dir.join("spiece.model");
        if !spm.is_file() {
            bail!("t5: no tokenizer.json or spiece.model in {}", dir.display());
        }
        let extra_ids = config["extra_ids"].as_u64().unwrap_or(100) as u32;
        Ok(Self {
            clean_up,
            ..Self::from_spiece(&spm, extra_ids)?
        })
    }

    /// Load `spiece.model` with `extra_ids` sentinels appended (100 for T5, 0
    /// for mT5, whose vocabulary already has them).
    pub fn from_spiece(path: &Path, extra_ids: u32) -> Result<Self> {
        let sp = SentencePiece::open(path)?;
        let eos = sp.eos_id().context("t5: spiece.model has no </s>")?;
        Ok(Self {
            backend: Backend::Spm {
                sp: Box::new(sp),
                extra_ids,
            },
            eos,
            clean_up: false,
        })
    }

    /// Token ids of `text` followed by `</s>`.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = match &self.backend {
            Backend::Hf(tk) => tk
                .encode(text, false)
                .map_err(|e| anyhow!("t5: tokenizing: {e}"))?
                .get_ids()
                .to_vec(),
            Backend::Spm { sp, extra_ids } => {
                // T5Tokenizer splits on whitespace first; UMT5's model would
                // keep repeated spaces.
                let words = |t: &str| t.split_whitespace().collect::<Vec<_>>().join(" ");
                let mut ids = Vec::new();
                let mut rest = text;
                while let Some((before, n, after)) = next_sentinel(rest, *extra_ids) {
                    ids.extend(sp.encode(&words(before)));
                    ids.push(sp.len() as u32 + extra_ids - 1 - n);
                    rest = after;
                }
                ids.extend(sp.encode(&words(rest)));
                ids
            }
        };
        ids.push(self.eos);
        Ok(ids)
    }

    /// Text of `ids`, special tokens dropped.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let text = self.decode_raw(ids)?;
        if !self.clean_up {
            return Ok(text);
        }
        // `clean_up_tokenization`, in its order.
        Ok([
            (" .", "."),
            (" ?", "?"),
            (" !", "!"),
            (" ,", ","),
            (" ' ", "'"),
            (" n't", "n't"),
            (" 'm", "'m"),
            (" 's", "'s"),
            (" 've", "'ve"),
            (" 're", "'re"),
        ]
        .iter()
        .fold(text, |t, (from, to)| t.replace(from, to)))
    }

    fn decode_raw(&self, ids: &[u32]) -> Result<String> {
        match &self.backend {
            Backend::Hf(tk) => tk
                .decode(ids, true)
                .map_err(|e| anyhow!("t5: decoding: {e}")),
            Backend::Spm { sp, .. } => {
                let text: Vec<u32> = ids
                    .iter()
                    .copied()
                    .filter(|&i| (i as usize) < sp.len() && !sp.is_control(i) && !sp.is_unknown(i))
                    .collect();
                sp.decode(&text)
            }
        }
    }
}

/// Split `text` at the first `<extra_id_N>` with `N < count`.
fn next_sentinel(text: &str, count: u32) -> Option<(&str, u32, &str)> {
    const OPEN: &str = "<extra_id_";
    let mut from = 0;
    while let Some(at) = text[from..].find(OPEN).map(|i| from + i) {
        let tail = &text[at + OPEN.len()..];
        if let Some((digits, after)) = tail.split_once('>')
            && let Ok(n) = digits.parse::<u32>()
            && n < count
            && n.to_string() == digits
        {
            return Some((&text[..at], n, after));
        }
        from = at + OPEN.len();
    }
    None
}

#[cfg(test)]
mod tests {
    use super::next_sentinel;

    #[test]
    fn sentinels_split_the_text() {
        assert_eq!(
            next_sentinel("a <extra_id_7> b", 100),
            Some(("a ", 7, " b"))
        );
        assert_eq!(
            next_sentinel(
                "<extra_id_x> <extra_id_100> <extra_id_01> <extra_id_1>!",
                100
            ),
            Some(("<extra_id_x> <extra_id_100> <extra_id_01> ", 1, "!"))
        );
        assert_eq!(next_sentinel("a <extra_id_0> b", 0), None);
    }
}
