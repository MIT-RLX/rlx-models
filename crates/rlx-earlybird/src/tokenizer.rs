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

//! Token ids to text, from the vocabulary in `tokenizer.json` (SentencePiece-style BPE
//! with `▁` for a space and `<0xNN>` byte pieces). Recognition never encodes text.

use anyhow::{Result, anyhow, bail, ensure};
use serde_json::Value;

pub struct Tokenizer {
    pieces: Vec<Piece>,
}

enum Piece {
    /// Left out of the text.
    Special,
    Byte(u8),
    /// Text with `▁` already a space; whether it starts a word.
    Text(String, bool),
}

impl Tokenizer {
    pub fn from_json(raw: &str, vocab: usize) -> Result<Self> {
        let v: Value = serde_json::from_str(raw)?;
        let model = &v["model"];
        ensure!(
            model["type"] == "BPE",
            "earlybird: tokenizer model {} is not BPE",
            model["type"]
        );
        let steps: Vec<_> = v["decoder"]["decoders"]
            .as_array()
            .map(|d| d.iter().filter_map(|s| s["type"].as_str()).collect())
            .unwrap_or_default();
        if steps != ["Replace", "ByteFallback", "Fuse", "Strip"] {
            bail!("earlybird: tokenizer decoder {steps:?} is not supported");
        }
        let mut pieces: Vec<Option<Piece>> = (0..vocab).map(|_| None).collect();
        let table = model["vocab"]
            .as_object()
            .ok_or_else(|| anyhow!("earlybird: tokenizer.json has no vocabulary"))?;
        let mut put = |id: &Value, p: Piece| -> Result<()> {
            let slot = id
                .as_u64()
                .and_then(|i| pieces.get_mut(i as usize))
                .ok_or_else(|| anyhow!("earlybird: token id {id} outside {vocab}"))?;
            *slot = Some(p);
            Ok(())
        };
        for (s, id) in table {
            let byte = s
                .strip_prefix("<0x")
                .and_then(|s| s.strip_suffix('>'))
                .and_then(|h| u8::from_str_radix(h, 16).ok());
            put(
                id,
                match byte {
                    Some(b) => Piece::Byte(b),
                    None => Piece::Text(s.replace('▁', " "), s.starts_with('▁')),
                },
            )?;
        }
        for t in v["added_tokens"].as_array().into_iter().flatten() {
            if t["special"] == true {
                put(&t["id"], Piece::Special)?;
            }
        }
        let pieces = pieces
            .into_iter()
            .enumerate()
            .map(|(i, p)| p.ok_or_else(|| anyhow!("earlybird: no token has id {i}")))
            .collect::<Result<_>>()?;
        Ok(Self { pieces })
    }

    /// Whether this token starts a new word.
    pub fn starts_word(&self, id: u32) -> bool {
        matches!(self.pieces[id as usize], Piece::Text(_, true))
    }

    /// The tokens' text, spaces at the ends kept. A run of byte pieces that is not
    /// UTF-8 gives one replacement character per byte.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut out = String::new();
        let mut bytes = Vec::new();
        let flush = |out: &mut String, bytes: &mut Vec<u8>| {
            match std::str::from_utf8(bytes) {
                Ok(s) => out.push_str(s),
                Err(_) => out.extend(bytes.iter().map(|_| '\u{fffd}')),
            }
            bytes.clear();
        };
        for &id in ids {
            match &self.pieces[id as usize] {
                Piece::Special => {}
                Piece::Byte(b) => bytes.push(*b),
                Piece::Text(s, _) => {
                    flush(&mut out, &mut bytes);
                    out.push_str(s);
                }
            }
        }
        flush(&mut out, &mut bytes);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_words_bytes_and_specials() {
        let raw = r#"{"model": {"type": "BPE", "vocab": {"<unk>": 0, "<s>": 1, "▁so": 2, "me": 3,
            "<0xC3>": 4, "<0xA9>": 5, "▁": 6}},
            "added_tokens": [{"id": 0, "special": true}, {"id": 1, "special": true}],
            "decoder": {"decoders": [{"type": "Replace"}, {"type": "ByteFallback"},
                {"type": "Fuse"}, {"type": "Strip"}]}}"#;
        let t = Tokenizer::from_json(raw, 7).unwrap();
        assert_eq!(t.decode(&[1, 2, 3, 2, 4, 5]), " some so\u{e9}");
        assert_eq!(t.decode(&[4, 3]), "\u{fffd}me");
        assert!(t.starts_word(2) && t.starts_word(6) && !t.starts_word(3) && !t.starts_word(1));
        assert!(Tokenizer::from_json(raw, 8).is_err());
    }
}
