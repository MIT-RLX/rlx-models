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

//! The published `tokenizer.json`: byte-pair merges over characters, with bytes for the
//! characters the vocabulary lacks, and the pause marks of the model.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};

const BOS: u32 = 1;
/// Ends the text; the audio follows.
pub const AUDIO_START: u32 = 101;
pub const PAUSES: [(&str, u32); 3] = [("<p:200>", 73442), ("<p:500>", 73443), ("<p:900>", 73444)];
/// Stands for a space, and starts every piece of text.
const SPACE: char = '▁';

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    /// A pair to its rank and what it becomes.
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Tokens written out in the text, longest first.
    special: Vec<(String, u32)>,
    /// The token of each byte.
    bytes: Vec<u32>,
}

impl Tokenizer {
    pub fn from_json(json: &[u8]) -> Result<Self> {
        let v: Value = serde_json::from_slice(json)?;
        let model = &v["model"];
        let space = SPACE.to_string();
        let normalizer = json!({"type": "Sequence", "normalizers": [
            {"type": "Prepend", "prepend": space},
            {"type": "Replace", "pattern": {"String": " "}, "content": space},
        ]});
        ensure!(
            model["type"] == "BPE"
                && model["byte_fallback"] == true
                && model["dropout"].is_null()
                && model["continuing_subword_prefix"]
                    .as_str()
                    .unwrap_or("")
                    .is_empty()
                && model["end_of_word_suffix"]
                    .as_str()
                    .unwrap_or("")
                    .is_empty()
                && model["ignore_merges"].as_bool() != Some(true)
                && v["pre_tokenizer"].is_null()
                && v["normalizer"] == normalizer,
            "not the kind of tokenizer the model has"
        );
        let id = |v: &Value| v.as_u64().and_then(|n| u32::try_from(n).ok());
        let mut vocab = HashMap::new();
        for (token, i) in model["vocab"].as_object().context("no vocabulary")? {
            vocab.insert(token.clone(), id(i).context("a token has no number")?);
        }
        let mut merges = HashMap::new();
        for (rank, m) in model["merges"]
            .as_array()
            .context("no merges")?
            .iter()
            .enumerate()
        {
            let pair = match m {
                Value::String(s) => s.split_once(' '),
                m => m[0].as_str().zip(m[1].as_str()),
            };
            let (a, b) = pair.context("a merge is not a pair")?;
            let find = |t: &str| vocab.get(t).copied();
            let (Some(x), Some(y), Some(z)) = (find(a), find(b), find(&format!("{a}{b}"))) else {
                bail!("the merge of {a:?} and {b:?} is not in the vocabulary");
            };
            merges.entry((x, y)).or_insert((rank as u32, z));
        }
        let mut special = Vec::new();
        for t in v["added_tokens"].as_array().context("no added tokens")? {
            let plain = ["single_word", "lstrip", "rstrip", "normalized"]
                .iter()
                .all(|k| t[k] == false);
            let text = t["content"].as_str().unwrap_or("");
            ensure!(
                plain && !text.is_empty(),
                "added token {text:?} has options"
            );
            special.push((
                text.to_string(),
                id(&t["id"]).context("a token has no number")?,
            ));
        }
        special.sort_by_key(|(t, _)| Reverse(t.len()));
        let bytes: Option<Vec<u32>> = (0..=255)
            .map(|b: u8| vocab.get(&format!("<0x{b:02X}>")).copied())
            .collect();
        Ok(Self {
            bytes: bytes.context("the vocabulary lacks bytes")?,
            vocab,
            merges,
            special,
        })
    }

    /// The largest token number, pause marks aside.
    pub fn max_id(&self) -> u32 {
        let special = self.special.iter().map(|(_, id)| id);
        self.vocab
            .values()
            .chain(special)
            .copied()
            .max()
            .unwrap_or(0)
    }

    /// A line of text with its pause marks, after the token that starts every text.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let text = squeeze(text);
        let mut ids = vec![BOS];
        for part in split_pauses(&text) {
            match PAUSES.iter().find(|(mark, _)| *mark == part) {
                Some((_, id)) => ids.push(*id),
                None => self.plain(part.trim_matches(is_space), &mut ids),
            }
        }
        ids
    }

    /// Text between pause marks. Special tokens written out in it count as such.
    fn plain(&self, text: &str, ids: &mut Vec<u32>) {
        let mut start = 0;
        let mut at = 0;
        while let Some(c) = text[at..].chars().next() {
            match self
                .special
                .iter()
                .find(|(t, _)| text[at..].starts_with(t.as_str()))
            {
                Some((t, id)) => {
                    self.merge(&text[start..at], ids);
                    ids.push(*id);
                    at += t.len();
                    start = at;
                }
                None => at += c.len_utf8(),
            }
        }
        self.merge(&text[start..], ids);
    }

    /// Characters or their bytes, merged pair by pair, the lowest rank first and then the
    /// leftmost.
    fn merge(&self, text: &str, ids: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let mut pieces: Vec<u32> = Vec::new();
        let mut buffer = [0; 4];
        for c in std::iter::once(SPACE).chain(text.chars()) {
            let c = if c == ' ' { SPACE } else { c };
            let c = &*c.encode_utf8(&mut buffer);
            match self.vocab.get(c) {
                Some(id) => pieces.push(*id),
                None => pieces.extend(c.bytes().map(|b| self.bytes[b as usize])),
            }
        }
        const NONE: usize = usize::MAX;
        const GONE: u32 = u32::MAX;
        let n = pieces.len();
        let mut next: Vec<usize> = (1..=n).map(|i| if i < n { i } else { NONE }).collect();
        let mut before: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut heap = BinaryHeap::new();
        let look = |pieces: &[u32], heap: &mut BinaryHeap<_>, i: usize, j: usize| {
            if let Some((rank, to)) = self.merges.get(&(pieces[i], pieces[j])) {
                heap.push(Reverse((*rank, i, *to)));
            }
        };
        for i in 1..n {
            look(&pieces, &mut heap, i - 1, i);
        }
        while let Some(Reverse((rank, i, to))) = heap.pop() {
            // An entry whose pieces have changed since is stale.
            let j = next[i];
            if pieces[i] == GONE || j == NONE {
                continue;
            }
            if self.merges.get(&(pieces[i], pieces[j])) != Some(&(rank, to)) {
                continue;
            }
            pieces[i] = to;
            pieces[j] = GONE;
            next[i] = next[j];
            if next[i] != NONE {
                before[next[i]] = i;
                look(&pieces, &mut heap, i, next[i]);
            }
            if before[i] != NONE {
                look(&pieces, &mut heap, before[i], i);
            }
        }
        ids.extend(pieces.into_iter().filter(|p| *p != GONE));
    }
}

/// Python's `str.isspace`, which knows four more than Rust.
pub fn is_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\x1c'..='\x1f')
}

/// One space for each run of white space, none at the ends.
pub fn squeeze(text: &str) -> String {
    let words: Vec<&str> = text.split(is_space).filter(|w| !w.is_empty()).collect();
    words.join(" ")
}

/// The text cut before and after each pause mark.
pub fn split_pauses(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some((at, len)) = PAUSES
        .iter()
        .filter_map(|(mark, _)| Some((rest.find(mark)?, mark.len())))
        .min()
    {
        out.push(&rest[..at]);
        out.push(&rest[at..at + len]);
        rest = &rest[at + len..];
    }
    out.push(rest);
    out.retain(|s| !s.is_empty());
    out
}
