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
//! What the voice model reads, and cutting a text into utterances.
//!
//! The model reads "layer 1", phoneme symbols with a pitch each: 0 for what is not a phoneme, 1
//! low, 2 high, 3 high with a fall after it. Accent phrases are parted by `<sp>`; pauses, final
//! marks and the edges have symbols of their own.

use std::fmt;

use anyhow::{Context, Result, ensure};
use unicode_normalization::char::is_combining_mark;

pub const LAYOUT: &str = "ja-l1-1";
pub const DEVOICE: &str = "devoice-v2";
pub const PITCH_VALUES: usize = 4;
pub const FALL: u8 = 3;

/// In the order of the ids. The first five are special, then three marks, vowels, devoiced
/// vowels and consonants.
#[rustfmt::skip]
pub const SYMBOLS: [&str; 53] = [
    "<pad>", "<bos>", "<eos>", "<sp>", "<unk>", "_", "?", "!",
    "a", "i", "u", "e", "o", "A", "I", "U", "E", "O",
    "k", "g", "s", "z", "t", "d", "n", "h", "b", "p", "m", "y", "r", "w", "f", "j", "v",
    "N", "cl", "sh", "ch", "ts", "ky", "gy", "hy", "by", "py", "my", "ny", "ry", "fy", "ty", "dy",
    "kw", "gw",
];
const VOICELESS: [&str; 15] = [
    "k", "s", "t", "h", "p", "f", "sh", "ch", "ts", "ky", "hy", "py", "fy", "ty", "kw",
];
const FRICATIVES: [&str; 6] = ["s", "sh", "h", "f", "hy", "fy"];

pub fn is_vowel(symbol: &str) -> bool {
    matches!(symbol, "a" | "i" | "u" | "e" | "o")
}

fn is_mark(symbol: &str) -> bool {
    matches!(symbol, "_" | "?" | "!")
}

fn is_phone(symbol: &str) -> bool {
    !is_mark(symbol) && !symbol.starts_with('<')
}

pub(crate) fn is_vowel_id(id: u32) -> bool {
    is_vowel(SYMBOLS[id as usize])
}

pub(crate) fn is_edge_id(id: u32) -> bool {
    matches!(SYMBOLS[id as usize], "<bos>" | "<eos>")
}

/// Whether a token always has a sound; the others are heard only where the model says so.
pub(crate) fn is_spoken_id(id: u32) -> bool {
    let symbol = SYMBOLS[id as usize];
    is_phone(symbol) || symbol == "<unk>" || is_edge_id(id)
}

/// The reading of one utterance, before vowels are devoiced.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Layer1 {
    pub symbols: Vec<String>,
    pub pitch: Vec<u8>,
}

/// What the voice model reads.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tokens {
    pub ids: Vec<u32>,
    pub pitch: Vec<u8>,
}

impl Tokens {
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

/// Symbols with `L`, `H` or `F` for the pitch, such as `k:H o:H`.
impl fmt::Display for Tokens {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, (&id, &pitch)) in self.ids.iter().zip(&self.pitch).enumerate() {
            let symbol = SYMBOLS.get(id as usize).unwrap_or(&"<unk>");
            let pitch = ["", ":L", ":H", ":F"].get(pitch as usize).unwrap_or(&"");
            write!(f, "{}{symbol}{pitch}", if i > 0 { " " } else { "" })?;
        }
        Ok(())
    }
}

struct Mora<'a> {
    onset: Vec<&'a str>,
    /// Index of the symbol that ends it.
    end: usize,
    pitch: u8,
    /// The boundary after it.
    after: &'a str,
}

/// Whether each symbol is an `i` or `u` that is whispered: rule devoice-v2 of the reference.
fn devoiced(layer: &Layer1) -> Vec<bool> {
    let symbols: Vec<&str> = layer.symbols.iter().map(String::as_str).collect();
    let mut moras: Vec<Mora<'_>> = vec![];
    let mut onset = vec![];
    for (end, &symbol) in symbols.iter().enumerate() {
        if is_mark(symbol) || matches!(symbol, "<sp>" | "<eos>") {
            if let Some(last) = moras.last_mut().filter(|m| matches!(m.after, "" | "<sp>")) {
                last.after = symbol;
            }
        } else if is_vowel(symbol) || matches!(symbol, "N" | "cl") {
            moras.push(Mora {
                onset: std::mem::take(&mut onset),
                end,
                pitch: layer.pitch[end],
                after: "",
            });
        } else if is_phone(symbol) {
            onset.push(symbol);
        }
    }
    let last = |m: &Mora<'_>| is_mark(m.after) || m.after == "<eos>";
    let candidate = |m: &Mora<'_>| {
        matches!(symbols[m.end], "i" | "u") && m.onset.last().is_some_and(|o| VOICELESS.contains(o))
    };
    let may = |k: usize| {
        let m = &moras[k];
        match moras.get(k + 1).filter(|_| !last(m)) {
            // before a pause or the end, only the u of です and ます
            None => m.onset.last() == Some(&"s") && symbols[m.end] == "u",
            Some(next) => {
                m.pitch != FALL
                    && symbols[next.end] != "cl"
                    && next.onset.first().is_some_and(|o| VOICELESS.contains(o))
            }
        }
    };
    let mut out = vec![false; symbols.len()];
    let mut k = 0;
    while k < moras.len() {
        let before = k > 0 && out[moras[k - 1].end];
        if candidate(&moras[k]) && !before && may(k) {
            // of two in a row before a fricative, the second
            let second = !last(&moras[k])
                && moras.get(k + 1).is_some_and(|next| {
                    next.onset.first().is_some_and(|o| FRICATIVES.contains(o))
                        && candidate(next)
                        && may(k + 1)
                });
            k += second as usize;
            out[moras[k].end] = true;
        }
        k += 1;
    }
    out
}

impl Layer1 {
    /// The ids the voice model reads, with vowels devoiced.
    pub fn tokens(&self) -> Result<Tokens> {
        ensure!(
            self.symbols.len() == self.pitch.len(),
            "{} symbols and {} pitch values",
            self.symbols.len(),
            self.pitch.len()
        );
        ensure!(
            self.symbols.first().is_some_and(|s| s == "<bos>")
                && self.symbols.last().is_some_and(|s| s == "<eos>")
                && self.symbols.iter().any(|s| is_phone(s)),
            "a reading runs from <bos> to <eos> with phonemes between"
        );
        for (symbol, &pitch) in self.symbols.iter().zip(&self.pitch) {
            ensure!(
                (pitch as usize) < PITCH_VALUES && (pitch > 0) == is_phone(symbol),
                "{symbol} has the pitch {pitch}: phonemes have 1 to 3, other symbols 0"
            );
        }
        let whispered = devoiced(self);
        let ids = self
            .symbols
            .iter()
            .zip(whispered)
            .map(|(symbol, whispered)| {
                let id = SYMBOLS.iter().position(|s| s == symbol);
                let id = id.filter(|id| !matches!(id, 0 | 4 | 13..=17));
                let id = id.with_context(|| format!("{symbol} is not a symbol of {LAYOUT}"))?;
                // A I U E O follow a i u e o
                Ok((id + if whispered { 5 } else { 0 }) as u32)
            });
        Ok(Tokens {
            ids: ids.collect::<Result<_>>()?,
            pitch: self.pitch.clone(),
        })
    }
}

/// The zeros of Unicode's decimal digits, which come in runs of ten.
#[rustfmt::skip]
const ZEROS: [u32; 68] = [
    0x30, 0x660, 0x6F0, 0x7C0, 0x966, 0x9E6, 0xA66, 0xAE6, 0xB66, 0xBE6, 0xC66, 0xCE6, 0xD66,
    0xDE6, 0xE50, 0xED0, 0xF20, 0x1040, 0x1090, 0x17E0, 0x1810, 0x1946, 0x19D0, 0x1A80, 0x1A90,
    0x1B50, 0x1BB0, 0x1C40, 0x1C50, 0xA620, 0xA8D0, 0xA900, 0xA9D0, 0xA9F0, 0xAA50, 0xABF0,
    0xFF10, 0x104A0, 0x10D30, 0x11066, 0x110F0, 0x11136, 0x111D0, 0x112F0, 0x11450, 0x114D0,
    0x11650, 0x116C0, 0x11730, 0x118E0, 0x11950, 0x11C50, 0x11D50, 0x11DA0, 0x11F50, 0x16A60,
    0x16AC0, 0x16B50, 0x1D7CE, 0x1D7D8, 0x1D7E2, 0x1D7EC, 0x1D7F6, 0x1E140, 0x1E2F0, 0x1E4F0,
    0x1E950, 0x1FBF0,
];

fn is_decimal(c: char) -> bool {
    let c = c as u32;
    let at = ZEROS.partition_point(|&zero| zero <= c);
    at > 0 && c < ZEROS[at - 1] + 10
}

/// Letters and numbers, as Python's `isalnum`: without combining marks and circled letters.
pub(crate) fn is_alnum(c: char) -> bool {
    c.is_ascii_alphanumeric()
        || !c.is_ascii()
            && c.is_alphanumeric()
            && !is_combining_mark(c)
            && !matches!(c, 'Ⓐ'..='ⓩ' | '\u{1f130}'..='\u{1f149}' | '\u{1f150}'..='\u{1f169}'
                | '\u{1f170}'..='\u{1f189}')
}

/// JavaScript's idea of a space, which the reference follows.
fn is_space(c: char) -> bool {
    c.is_whitespace() && c != '\u{85}' || c == '\u{feff}'
}

const ENDS: &str = "。．！？!?…";
const OPENING: &str = "「『（(【〈《“‘";
const CLOSING: &str = "」』）)】〉》\"'”’";

/// The sentences of `text`. One ends after a final mark outside brackets, with the closing
/// brackets and marks right after it, and at a line break. A part without a letter or a digit
/// joins the sentence before it.
pub fn sentences(text: &str) -> Vec<String> {
    let mut parts: Vec<String> = vec![];
    for line in text.split(['\r', '\n']) {
        let words: Vec<&str> = line.split(is_space).filter(|w| !w.is_empty()).collect();
        let line: Vec<char> = words.join(" ").chars().collect();
        let (mut current, mut depth, mut ended) = (String::new(), 0, false);
        for (i, &c) in line.iter().enumerate() {
            if ended
                && (CLOSING.contains(c) || ENDS.contains(c))
                && let Some(last) = parts.last_mut()
            {
                last.push(c);
                continue;
            }
            ended = false;
            current.push(c);
            let digit = |at: Option<usize>| {
                let c = at.and_then(|at| line.get(at));
                c.is_some_and(|&c| is_decimal(c))
            };
            let point = c == '．' && digit(i.checked_sub(1)) && digit(Some(i + 1));
            if OPENING.contains(c) {
                depth += 1;
            } else if CLOSING.contains(c) && depth > 0 {
                depth -= 1;
            } else if ENDS.contains(c) && depth == 0 && !point {
                parts.push(std::mem::take(&mut current));
                ended = true;
            }
        }
        if !current.trim_matches(' ').is_empty() {
            parts.push(current);
        }
    }
    let mut merged: Vec<String> = vec![];
    for part in parts {
        match merged.last_mut() {
            Some(last) if !part.chars().any(is_alnum) => last.push_str(&part),
            _ => merged.push(part),
        }
    }
    merged.retain(|part| part.chars().any(is_alnum));
    let trim = |part: String| part.trim_matches(' ').to_string();
    merged.into_iter().map(trim).collect()
}

/// `text` with a 。 when it ends without a mark: without one the voice breaks off.
pub fn finished(text: &str) -> String {
    let body = text.trim_end_matches(is_space);
    let last = body.trim_end_matches(|c| CLOSING.contains(c));
    let marked = last.ends_with(|c| ENDS.contains(c) || "、，,".contains(c));
    if body.is_empty() || marked {
        text.into()
    } else {
        format!("{body}。")
    }
}

/// `text` in smaller pieces: cut after commas and the like if it has any inside, else in two
/// halves, with a separate voiced or other mark left at its character. Nothing for a single
/// character.
pub fn shorter(text: &str) -> Vec<String> {
    let commas = ['、', '，', ',', '；', ';', '：', ':'];
    let pieces: Vec<String> = text.split_inclusive(commas).map(str::to_string).collect();
    if pieces.len() > 1 {
        return pieces;
    }
    let count = text.chars().count();
    if count < 2 {
        return vec![];
    }
    let mark = |c| is_combining_mark(c) || matches!(c, 'ﾞ' | 'ﾟ');
    let mut rest = text.char_indices().skip(count.div_ceil(2));
    let half = rest.clone().find(|(_, c)| !mark(*c)).or(rest.next());
    let (first, second) = text.split_at(half.map_or(text.len(), |(at, _)| at));
    vec![first.into(), second.into()]
}
