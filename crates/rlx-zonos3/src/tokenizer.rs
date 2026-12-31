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

//! The SuperBPE tokenizer: byte-pair merges that may run across spaces.
//!
//! Text is cut only around digits, runs of punctuation and extra spaces, so a piece can be a
//! whole sentence; merging therefore keeps the candidates in a heap.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use anyhow::{Context, Result, anyhow, bail};
use rlx_gguf::{GgufFile, MetaValue};
use serde_json::Value;
use unicode_general_category::{GeneralCategory, get_general_category};

/// The one split pattern this module implements.
const PATTERN: &str = r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]{2,}[\r\n/]*| +(?!\S)";

#[derive(Debug, Clone)]
pub struct Tokenizer {
    /// Token of each byte.
    bytes: Vec<Option<u32>>,
    /// Rank and result of merging two tokens.
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Tokens written out in a text, longest first.
    special: Vec<(String, u32)>,
    bos: u32,
    eos: u32,
    size: usize,
}

impl Tokenizer {
    /// From `tokenizer.json`. Its ids are raised by `offset`; `ends` are the tokens around a
    /// text, or none to read them from the file.
    pub fn from_json(json: &str, offset: u32, ends: Option<(u32, u32)>) -> Result<Self> {
        let v: Value = serde_json::from_str(json).context("tokenizer.json")?;
        let model = &v["model"];
        if model["type"] != "BPE" || !v["normalizer"].is_null() {
            bail!("the tokenizer is not plain BPE");
        }
        let split = &v["pre_tokenizer"]["pretokenizers"];
        if split[0]["pattern"]["Regex"] != PATTERN || split[1]["type"] != "ByteLevel" {
            bail!("the tokenizer splits texts in a way this crate does not know");
        }
        let id =
            |v: &Value| -> Option<u32> { u32::try_from(v.as_u64()?).ok()?.checked_add(offset) };
        let vocab = (model["vocab"]
            .as_object()
            .context("tokenizer: no vocab")?
            .iter())
        .map(|(k, v)| Some((k.clone(), id(v)?)))
        .collect::<Option<HashMap<_, _>>>()
        .context("tokenizer: vocab")?;
        let merges = (model["merges"]
            .as_array()
            .context("tokenizer: no merges")?
            .iter())
        .map(|m| match m {
            Value::String(s) => s.split_once(' '),
            _ => Some((m[0].as_str()?, m[1].as_str()?)),
        })
        .collect::<Option<Vec<_>>>()
        .context("tokenizer: merges")?;
        let special = (v["added_tokens"].as_array().into_iter().flatten())
            .map(|t| Some((t["content"].as_str()?.to_string(), id(&t["id"])?)))
            .collect::<Option<Vec<_>>>()
            .context("tokenizer: added_tokens")?;
        let ends = match ends {
            Some(ends) => ends,
            None => {
                let post = &v["post_processor"]["single"];
                let end = |i: usize| -> Option<u32> {
                    let name = post[i]["SpecialToken"]["id"].as_str()?;
                    special.iter().find(|s| s.0 == name).map(|s| s.1)
                };
                (end(0).zip(end(2))).context("tokenizer: no tokens around a text")?
            }
        };
        Self::new(vocab, merges, special, ends)
    }

    /// From the header of a GGUF file, in either of the forms the published ones have.
    pub fn from_gguf(file: &GgufFile) -> Result<Self> {
        let number = |key: &str| -> Result<u32> {
            (file.metadata.get(key).and_then(MetaValue::as_u32))
                .with_context(|| format!("the file has no {key}"))
        };
        if let Some(json) = (file.metadata.get("zonos3.tokenizer.json")).and_then(MetaValue::as_str)
        {
            let ends = (
                number("zonos3.tokenizer.bos")?,
                number("zonos3.tokenizer.eos")?,
            );
            return Self::from_json(json, number("zonos3.tokenizer.offset")?, Some(ends));
        }
        let pre = (file.metadata.get("tokenizer.ggml.pre")).and_then(MetaValue::as_str);
        if pre != Some("zonos3") {
            bail!("the tokenizer is {pre:?}, not zonos3");
        }
        let strings = |key: &str| -> Result<Vec<&str>> {
            (file.metadata.get(key).and_then(MetaValue::as_array))
                .and_then(|a| a.iter().map(MetaValue::as_str).collect())
                .with_context(|| format!("the file has no {key}"))
        };
        let mut tokens = strings("tokenizer.ggml.tokens")?;
        let is_special = |t: &str| t.starts_with("<|") && t.ends_with("|>");
        // The rows after the text's have names too: padding and the conditions.
        while tokens.last().is_some_and(|t| is_special(t)) {
            tokens.pop();
        }
        let vocab = (tokens.iter().zip(0..))
            .map(|(t, i)| (t.to_string(), i))
            .collect();
        let merges = (strings("tokenizer.ggml.merges")?.iter())
            .map(|m| m.split_once(' '))
            .collect::<Option<Vec<_>>>()
            .context("tokenizer: merges")?;
        let special = (tokens.iter().zip(0..))
            .take_while(|(t, _)| is_special(t))
            .map(|(t, i)| (t.to_string(), i))
            .collect();
        let ends = (
            number("tokenizer.ggml.bos_token_id")?,
            number("tokenizer.ggml.eos_token_id")?,
        );
        Self::new(vocab, merges, special, ends)
    }

    fn new(
        vocab: HashMap<String, u32>,
        merges: Vec<(&str, &str)>,
        mut special: Vec<(String, u32)>,
        (bos, eos): (u32, u32),
    ) -> Result<Self> {
        let find = |s: &str| {
            (vocab.get(s).copied()).ok_or_else(|| anyhow!("tokenizer: a merge of unknown {s:?}"))
        };
        let merges = (merges.iter().zip(0..))
            .map(|((a, b), rank)| Ok(((find(a)?, find(b)?), (rank, find(&format!("{a}{b}"))?))))
            .collect::<Result<_>>()?;
        // An empty one would be found again and again at the same place.
        special.retain(|(s, _)| !s.is_empty());
        special.sort_by_key(|(s, _)| Reverse(s.len()));
        let mut size = special
            .iter()
            .map(|s| s.1)
            .max()
            .unwrap_or(0)
            .max(bos)
            .max(eos);
        size = size.max(vocab.values().copied().max().unwrap_or(0));
        Ok(Self {
            bytes: byte_names()
                .map(|c| vocab.get(&c.to_string()).copied())
                .collect(),
            merges,
            special,
            bos,
            eos,
            size: size as usize + 1,
        })
    }

    /// One more than the largest id.
    pub fn size(&self) -> usize {
        self.size
    }

    /// The ids of a text with the tokens around it.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = vec![self.bos];
        let mut rest = text;
        while !rest.is_empty() {
            // The next special token that is written out.
            let next = (rest.match_indices("<|")).find_map(|(at, _)| {
                (self.special.iter())
                    .find(|(s, _)| rest[at..].starts_with(s.as_str()))
                    .map(|(s, id)| (at, s.len(), *id))
            });
            let plain = &rest[..next.map_or(rest.len(), |n| n.0)];
            for piece in split(plain) {
                self.merge(piece, &mut out);
            }
            let Some((at, len, id)) = next else { break };
            out.push(id);
            rest = &rest[at + len..];
        }
        out.push(self.eos);
        out
    }

    /// Merge the bytes of `piece`, the lowest rank first and the leftmost of equal ones.
    fn merge(&self, piece: &str, out: &mut Vec<u32>) {
        const NONE: usize = usize::MAX;
        // A byte without a token is left out, as the reference does without an unknown token.
        let mut ids: Vec<Option<u32>> = (piece.bytes())
            .filter_map(|b| self.bytes[b as usize])
            .map(Some)
            .collect();
        let n = ids.len();
        let mut next: Vec<usize> = (1..=n).map(|i| if i < n { i } else { NONE }).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let pair = |ids: &[Option<u32>], a: usize, b: usize| {
            let (left, right) = (ids[a]?, ids[b]?);
            let (rank, id) = self.merges.get(&(left, right))?;
            Some(Reverse((*rank, a, b, left, right, *id)))
        };
        let mut heap: BinaryHeap<_> = (1..n).filter_map(|i| pair(&ids, i - 1, i)).collect();
        while let Some(Reverse((_, a, b, left, right, id))) = heap.pop() {
            if ids[a] != Some(left) || ids[b] != Some(right) || next[a] != b {
                continue;
            }
            (ids[a], ids[b]) = (Some(id), None);
            next[a] = next[b];
            if next[a] != NONE {
                prev[next[a]] = a;
                heap.extend(pair(&ids, a, next[a]));
            }
            if prev[a] != NONE {
                heap.extend(pair(&ids, prev[a], a));
            }
        }
        out.extend(ids.into_iter().flatten());
    }
}

/// The printable character that stands for each byte.
fn byte_names() -> impl Iterator<Item = char> {
    let plain = |b: u32| matches!(b, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff);
    (0..256).map(move |b| {
        let code = match plain(b) {
            true => b,
            false => 256 + (0..b).filter(|&c| !plain(c)).count() as u32,
        };
        char::from_u32(code).unwrap_or('\0')
    })
}

fn is_letter(c: char) -> bool {
    use GeneralCategory::*;
    match c.is_ascii() {
        true => c.is_ascii_alphabetic(),
        false => matches!(
            get_general_category(c),
            UppercaseLetter | LowercaseLetter | TitlecaseLetter | ModifierLetter | OtherLetter
        ),
    }
}

/// The bytes that [`PATTERN`] matches at the start of `s`.
fn matched(s: &str) -> Option<usize> {
    let run = |s: &str, max: usize, is: &dyn Fn(char) -> bool| -> (usize, usize) {
        let mut count = (0, 0);
        for c in s.chars().take(max).take_while(|&c| is(c)) {
            count = (count.0 + 1, count.1 + c.len_utf8());
        }
        count
    };
    let (digits, len) = run(s, 3, &char::is_numeric);
    if digits > 0 {
        return Some(len);
    }
    let after = s.strip_prefix(' ').unwrap_or(s);
    let sign = |c: char| !c.is_whitespace() && !c.is_numeric() && !is_letter(c);
    let (signs, len) = run(after, usize::MAX, &sign);
    if signs >= 2 {
        let tail = run(&after[len..], usize::MAX, &|c| {
            matches!(c, '\r' | '\n' | '/')
        })
        .1;
        return Some(s.len() - after.len() + len + tail);
    }
    let (spaces, _) = run(s, usize::MAX, &|c| c == ' ');
    match s[spaces..].chars().next() {
        // The last space belongs to the word.
        Some(c) if !c.is_whitespace() => (spaces > 1).then(|| spaces - 1),
        _ => (spaces > 0).then_some(spaces),
    }
}

/// Cut out the matches of [`PATTERN`]; what is between them stays whole.
fn split(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let (mut start, mut at) = (0, 0);
    while let Some(c) = text[at..].chars().next() {
        match matched(&text[at..]) {
            Some(len) => {
                out.extend([&text[start..at], &text[at..at + len]]);
                at += len;
                start = at;
            }
            None => at += c.len_utf8(),
        }
    }
    out.push(&text[start..]);
    out.retain(|p| !p.is_empty());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_as_the_pattern() {
        assert_eq!(
            split("I am 12345 years,  old!!! /ok... \n x"),
            [
                "I am ", "123", "45", " years,", " ", " old", "!!!", " /ok", "...", " ", "\n x"
            ]
        );
        assert_eq!(split("a  "), ["a", "  "]);
        assert!(split("").is_empty());
    }

    /// The reference's tokenizer leaves such a token out as well.
    #[test]
    fn an_empty_special_token_is_not_found_in_a_text() {
        let vocab = ["x", "<", "|"].map(String::from).into_iter().zip(5..);
        let special = vec![(String::new(), 4), ("<|bos|>".to_string(), 2)];
        let t = Tokenizer::new(vocab.collect(), Vec::new(), special, (2, 3));
        assert_eq!(t.expect("a tokenizer").encode("x<|x"), [2, 5, 6, 7, 5, 3]);
    }

    #[test]
    fn a_long_word_is_merged_in_little_time() {
        let start = std::time::Instant::now();
        let vocab = ["a", "aa", "aaaa"];
        let vocab: HashMap<String, u32> = vocab.map(String::from).into_iter().zip(5..).collect();
        let t = Tokenizer::new(vocab, vec![("a", "a"), ("aa", "aa")], Vec::new(), (2, 3));
        let ids = t.expect("a tokenizer").encode(&"a".repeat(200_003));
        assert_eq!(ids.len(), 2 + 50_000 + 2);
        assert_eq!(ids[50_000..], [7, 6, 5, 3]);
        let took = start.elapsed();
        assert!(took.as_secs() < 5, "{took:.2?}");
    }
}
