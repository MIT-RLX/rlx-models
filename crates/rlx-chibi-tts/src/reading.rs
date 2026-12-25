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
//! Text and kana around the reading model: normalisation, units and the English word dictionary
//! before it, kana to phonemes and pitch after it.

use std::collections::HashMap;

use anyhow::{Context, Result, bail, ensure};
use unicode_normalization::UnicodeNormalization;

use crate::text::{FALL, Layer1, is_alnum, is_vowel};

/// First line of a dictionary file.
const DICTIONARY: &str = "chibi-yomi-words 2";

/// The two columns of a table file.
fn table(text: &'static str) -> impl Iterator<Item = (&'static str, &'static str)> {
    text.lines().filter_map(|line| line.split_once('\t'))
}

fn is_small(c: char) -> bool {
    "ァィゥェォャュョヮ".contains(c)
}

/// Phonemes of the kana. A pair is a kana with a small one after it.
pub struct Kana(HashMap<&'static str, Vec<&'static str>>);

impl Default for Kana {
    fn default() -> Self {
        let rows = table(include_str!("data/kana.txt"));
        Self(rows.map(|(k, p)| (k, p.split(' ').collect())).collect())
    }
}

impl Kana {
    /// The moras of `kana`; ー, ッ and ン are moras of their own.
    pub fn moras(&self, kana: &str) -> Vec<String> {
        let chars: Vec<char> = kana.chars().collect();
        let (mut out, mut i) = (vec![], 0);
        while i < chars.len() {
            let pair: String = chars[i..].iter().take(2).collect();
            let small = chars.get(i + 1).is_some_and(|&c| is_small(c));
            let paired = small && self.0.contains_key(pair.as_str());
            out.push(if paired { pair } else { chars[i].into() });
            i += 1 + paired as usize;
        }
        out
    }

    /// Phonemes of a mora after those of `before` in its phrase; nothing for a ー with no vowel
    /// before it and for what is not a kana.
    fn phones(&self, mora: &str, before: &[Vec<&'static str>]) -> Option<Vec<&'static str>> {
        if mora != "ー" {
            return self.0.get(mora).cloned();
        }
        if before.last().is_some_and(|m| m == &["N"]) {
            return Some(vec!["N"]);
        }
        let mut phones = before.iter().rev().flat_map(|m| m.iter().rev());
        phones.find(|p| is_vowel(p)).map(|p| vec![*p])
    }

    fn readable(&self, kana: &str) -> bool {
        let mut said = vec![];
        self.moras(kana).iter().all(|mora| {
            let phones = self.phones(mora, &said);
            let known = phones.is_some();
            said.extend(phones);
            known
        })
    }
}

/// What the reading model says about a mora.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Mora {
    pub kana: String,
    /// The pitch falls after it.
    pub fall: bool,
    /// What follows it: 1 is the end of an accent phrase, 2 a pause.
    pub boundary: usize,
    /// Said as the vowel before it, if it is a ウ after an o or an イ after an e.
    pub long: bool,
}

/// The reading with its marks: `'` where the pitch falls, `/` between phrases, `_` for a pause.
pub fn marked(moras: &[Mora]) -> String {
    let mut out = String::new();
    for (j, mora) in moras.iter().enumerate() {
        out.push_str(&mora.kana);
        if mora.fall {
            out.push('\'');
        }
        if j + 1 < moras.len() {
            out.push_str(["", "/", "_"][mora.boundary]);
        }
    }
    out
}

/// Phonemes and pitch of a reading; `None` when it has none. `text` is what was read: its end
/// gives the final mark. A kana without a sound of its own is left out, where the reference
/// gives an error.
pub fn layer1(kana: &Kana, text: &str, moras: &[Mora]) -> Option<Layer1> {
    let mut symbols = vec!["<bos>".to_string()];
    let mut pitch = vec![0];
    let mut previous: Option<&'static str> = None;
    let mut boundary = 0;
    let mut start = 0;
    while start < moras.len() {
        let length = moras[start..].iter().position(|m| m.boundary > 0);
        let end = length.map_or(moras.len(), |n| start + n + 1);
        let mut phrase: Vec<Vec<&'static str>> = vec![];
        let (mut falls, mut longs) = (vec![], vec![]);
        for mora in &moras[start..end] {
            match kana.phones(&mora.kana, &phrase) {
                Some(phones) => {
                    phrase.push(phones);
                    falls.push(mora.fall);
                    longs.push(mora.long);
                }
                // its fall stays with the mora before it
                None if mora.fall => falls.iter_mut().last().into_iter().for_each(|f| *f = true),
                None => {}
            }
        }
        let after = moras[end - 1].boundary;
        start = end;
        if phrase.is_empty() {
            boundary = boundary.max(after);
            continue;
        }
        if symbols.len() > 1 {
            symbols.push(if boundary == 2 { "_" } else { "<sp>" }.into());
            pitch.push(0);
        }
        boundary = after;
        let count = phrase.len();
        // the mora with the fall, counted from 1; none in a flat phrase or at its end
        let nucleus = falls.iter().position(|&f| f).map_or(0, |at| at + 1);
        let nucleus = if nucleus >= count { 0 } else { nucleus };
        let high = |j: usize| match nucleus {
            0 => j > 0,
            1 => j == 0,
            n => 0 < j && j < n,
        };
        for (j, phones) in phrase.iter().enumerate() {
            let falling = high(j) && j + 1 < count && !high(j + 1);
            let value = if falling || j + 1 == count && falls[j] {
                FALL
            } else {
                1 + high(j) as u8
            };
            let mut phones = phones.clone();
            if let (Some(before), true) = (previous, longs[j])
                && matches!((before, &phones[..]), ("o", ["u"]) | ("e", ["i"]))
            {
                phones = vec![before];
            }
            previous = phones.iter().rev().copied().find(|p| is_vowel(p));
            for phone in phones {
                symbols.push(phone.into());
                pitch.push(value);
            }
        }
    }
    if symbols.len() == 1 {
        return None;
    }
    // Python's strip, which also takes U+001C to U+001F
    let space = |c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c);
    let end = text.trim_matches(space);
    let end = &end[end.trim_end_matches(|c| !(is_alnum(c) || c == '_')).len()..];
    let mark = if end.contains('?') {
        Some("?")
    } else if end.contains('!') {
        Some("!")
    } else {
        (!end.trim_matches(space).is_empty()).then_some("_")
    };
    for symbol in mark.into_iter().chain(["<eos>"]) {
        symbols.push(symbol.into());
        pitch.push(0);
    }
    Some(Layer1 { symbols, pitch })
}

/// Latin letters and the combining marks that may follow them.
fn is_latin(c: char) -> bool {
    c.is_ascii_alphabetic()
        || matches!(c, 'À'..='Ö' | 'Ø'..='ö' | 'ø'..='ɏ' | 'Ḁ'..='ỿ' | '\u{300}'..='\u{36f}')
}

/// Readings of English words and phrases, by their lower case.
pub struct Words {
    readings: HashMap<String, String>,
    /// Words of the longest phrase.
    longest: usize,
    units: HashMap<&'static str, &'static str>,
}

impl Default for Words {
    fn default() -> Self {
        Self {
            readings: HashMap::new(),
            longest: 1,
            units: table(include_str!("data/units.txt")).collect(),
        }
    }
}

impl Words {
    /// A dictionary file: a line that names the format, then a word, a tab and its kana a line.
    pub fn read(kana: &Kana, text: &str) -> Result<Self> {
        let mut lines = text.lines();
        ensure!(
            lines.next() == Some(DICTIONARY),
            "the dictionary does not start with the line {DICTIONARY}"
        );
        let mut out = Self::default();
        for (i, line) in lines.enumerate() {
            let parts = line.split_once('\t');
            let (word, reading) = parts.with_context(|| format!("line {}: no tab", i + 2))?;
            out.add(kana, word, reading)
                .with_context(|| format!("line {}", i + 2))?;
        }
        Ok(out)
    }

    /// Add or replace a word of four or more letters, or a phrase of words joined by single
    /// spaces, with its reading in katakana.
    pub fn add(&mut self, kana: &Kana, word: &str, reading: &str) -> Result<()> {
        let count = word.split(' ').count();
        let letters = |w: &str| !w.is_empty() && w.bytes().all(|b| b.is_ascii_alphabetic());
        if !word.split(' ').all(letters) || count == 1 && word.len() < 4 {
            bail!("{word:?} is not a word of four or more letters or a phrase of words");
        }
        ensure!(
            !reading.is_empty() && kana.readable(reading),
            "{word}: {reading:?} is not a reading in katakana"
        );
        self.longest = self.longest.max(count);
        self.readings
            .insert(word.to_ascii_lowercase(), reading.into());
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.readings.len()
    }

    pub fn is_empty(&self) -> bool {
        self.readings.is_empty()
    }

    /// `text` in NFKC, with units right after a number and the words of the dictionary in kana.
    pub fn prepare(&self, text: &str) -> String {
        let text: String = text.nfkc().collect();
        // runs of ASCII letters that are not a piece of a word with other Latin letters
        let mut runs: Vec<(usize, usize)> = vec![];
        let mut start = None;
        for (at, c) in text.char_indices().chain([(text.len(), ' ')]) {
            if is_latin(c) {
                start.get_or_insert(at);
            } else if let Some(from) = start.take()
                && text[from..at].is_ascii()
            {
                runs.push((from, at));
            }
        }
        let bytes = text.as_bytes();
        let digit =
            |at: Option<usize>| at.is_some_and(|at| bytes.get(at).is_some_and(u8::is_ascii_digit));
        let (mut out, mut position, mut i) = (String::new(), 0, 0);
        while i < runs.len() {
            let (start, end) = runs[i];
            let unit = self
                .units
                .get(&text[start..end])
                .filter(|_| !digit(Some(end)));
            let spaced = start > 0 && bytes[start - 1] == b' ' && digit(start.checked_sub(2));
            let unit = unit.filter(|_| spaced || digit(start.checked_sub(1)));
            if let Some(reading) = unit {
                out.push_str(&text[position..start - spaced as usize]);
                out.push_str(reading);
                (position, i) = (end, i + 1);
            } else if let Some((count, reading)) = self.find(&text, &runs[i..]) {
                out.push_str(&text[position..start]);
                out.push_str(reading);
                position = runs[i + count - 1].1;
                i += count;
            } else {
                i += 1;
            }
        }
        out + &text[position..]
    }

    /// The longest phrase or word that starts at the first run: how many runs, and its reading.
    fn find(&self, text: &str, runs: &[(usize, usize)]) -> Option<(usize, &str)> {
        let gaps = runs.windows(2).take(self.longest - 1);
        let joined = gaps.take_while(|w| text[w[0].1..w[1].0].bytes().all(|b| b == b' '));
        (1..=1 + joined.count()).rev().find_map(|count| {
            let words: Vec<&str> = runs[..count].iter().map(|r| &text[r.0..r.1]).collect();
            let reading = self.readings.get(&words.join(" ").to_ascii_lowercase())?;
            Some((count, reading.as_str()))
        })
    }
}
