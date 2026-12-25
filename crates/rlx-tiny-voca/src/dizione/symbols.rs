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

//! The phone inventory and the token sequence built from it.

use anyhow::{Result, bail};

pub const PAD: &str = "<pad>";
pub const BOS: &str = "<bos>";
pub const EOS: &str = "<eos>";
pub const SP: &str = "<sp>";
pub const UNK: &str = "<unk>";

/// Every token in id order: 5 special ones, 12 marks, 26 consonants, 33 vowels.
pub const SYMBOLS: [&str; 76] = [
    PAD, BOS, EOS, SP, UNK, ",", ".", "?", "!", ";", ":", "\"", "'", "(", ")", "—", "…", "p", "b",
    "t", "d", "k", "ɡ", "f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "h", "m", "n", "ŋ", "l", "ɹ", "j",
    "w", "tʃ", "dʒ", "ɾ", "ʔ", "ə", "ɐ", "ɚ", "ᵻ", "ɪ", "i", "iː", "ɛ", "æ", "ʌ", "ɑː", "ɔ", "ɔː",
    "ʊ", "uː", "ɜː", "eɪ", "aɪ", "ɔɪ", "oʊ", "aʊ", "iə", "oː", "ɑːɹ", "ɔːɹ", "oːɹ", "ɪɹ", "ɛɹ",
    "ʊɹ", "aɪɚ", "aɪə", "əl", "n̩",
];
const FIRST_MARK: usize = 5;
pub const FIRST_PHONE: usize = 17;
const FIRST_VOWEL: usize = 43;

/// A phone and its stress: 0 none, 1 primary, 2 secondary.
pub type Phone = (&'static str, u8);
pub type Phones = Vec<Phone>;

fn id(symbol: &str) -> Option<usize> {
    SYMBOLS.iter().position(|s| *s == symbol)
}

/// The inventory's own copy of a phone.
pub fn phone(symbol: &str) -> Option<&'static str> {
    id(symbol).filter(|&i| i >= FIRST_PHONE).map(|i| SYMBOLS[i])
}

pub fn is_vowel(phone: &str) -> bool {
    id(phone).is_some_and(|i| i >= FIRST_VOWEL)
}

pub fn is_mark(c: char) -> bool {
    let mut buffer = [0; 4];
    id(c.encode_utf8(&mut buffer)).is_some_and(|i| (FIRST_MARK..FIRST_PHONE).contains(&i))
}

pub fn is_vowel_id(id: u32) -> bool {
    id as usize >= FIRST_VOWEL
}

/// Tokens that always last at least a frame: phones and the unknown one.
pub fn is_spoken_id(id: u32) -> bool {
    id as usize >= FIRST_PHONE || SYMBOLS[id as usize] == UNK
}

/// One utterance as the network reads it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tokens {
    pub ids: Vec<u32>,
    pub stress: Vec<u8>,
}

impl Tokens {
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    fn push(&mut self, symbol: &str, stress: u8) {
        self.ids.push(id(symbol).unwrap_or(4) as u32);
        self.stress.push(stress);
    }

    fn last(&self) -> &'static str {
        SYMBOLS[self.ids[self.ids.len() - 1] as usize]
    }
}

impl std::fmt::Display for Tokens {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (i, (&id, stress)) in self.ids.iter().zip(&self.stress).enumerate() {
            let space = if i == 0 { "" } else { " " };
            let mark = ["", "ˈ", "ˌ"][*stress as usize];
            write!(f, "{space}{mark}{}", SYMBOLS[id as usize])?;
        }
        Ok(())
    }
}

/// A mark, or a run of words.
#[derive(Clone, Debug)]
pub enum Piece {
    Mark(char),
    Words(Vec<Phones>),
}

/// The token sequence of `pieces`: `<sp>` between words, repeated marks once.
/// `None` when nothing in them is pronounced.
pub fn tokenize(pieces: &[Piece]) -> Option<Tokens> {
    let mut out = Tokens::default();
    out.push(BOS, 0);
    for piece in pieces {
        match piece {
            Piece::Mark(mark) => {
                let mark = mark.to_string();
                if out.last() != mark {
                    out.push(&mark, 0);
                }
            }
            Piece::Words(words) => {
                for word in words {
                    if phone(out.last()).is_some() {
                        out.push(SP, 0);
                    }
                    for (symbol, stress) in word {
                        out.push(symbol, *stress);
                    }
                }
            }
        }
    }
    out.push(EOS, 0);
    out.ids.iter().any(|&i| is_spoken_id(i)).then_some(out)
}

/// `h ə l ˈoʊ` as phones.
pub fn from_text(text: &str) -> Result<Phones> {
    text.split_whitespace()
        .map(|unit| {
            let (stress, name) = match unit.chars().next() {
                Some('ˈ') => (1, &unit['ˈ'.len_utf8()..]),
                Some('ˌ') => (2, &unit['ˌ'.len_utf8()..]),
                _ => (0, unit),
            };
            match phone(name) {
                None => bail!("{name:?} is not a phone of the inventory"),
                Some(p) if stress > 0 && !is_vowel(p) => {
                    bail!("stress mark on the consonant {p:?}")
                }
                Some(p) => Ok((p, stress)),
            }
        })
        .collect()
}
