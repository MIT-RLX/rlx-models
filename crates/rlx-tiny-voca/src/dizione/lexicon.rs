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

//! The pronouncing dictionary: 130 thousand words in a few flat arrays, looked up by bisection.

use anyhow::{Context, Result, bail, ensure};

use super::symbols::{FIRST_PHONE, Phones, SYMBOLS, from_text};

const PHONES: usize = SYMBOLS.len() - FIRST_PHONE;

/// Byte strings one after the other.
#[derive(Default)]
struct Strings {
    bytes: Vec<u8>,
    ends: Vec<u32>,
}

impl Strings {
    fn push(&mut self, item: &[u8]) {
        self.bytes.extend_from_slice(item);
        self.ends.push(self.bytes.len() as u32);
    }

    fn get(&self, i: usize) -> &[u8] {
        let start = if i == 0 { 0 } else { self.ends[i - 1] };
        &self.bytes[start as usize..self.ends[i] as usize]
    }
}

pub struct Lexicon {
    words: Strings,
    /// One byte a phone: 1 + its number + 59 times its stress.
    said: Strings,
}

impl Lexicon {
    /// From `lexicon.tsv`: a word, a tab, its phones.
    pub fn from_tsv(text: &str) -> Result<Self> {
        let (mut words, mut said) = (Strings::default(), Strings::default());
        for line in text.lines().filter(|l| !l.is_empty()) {
            let (word, phones) = line
                .split_once('\t')
                .with_context(|| format!("line {line:?}"))?;
            words.push(word.as_bytes());
            let phones = from_text(phones).with_context(|| format!("the word {word:?}"))?;
            let packed: Vec<u8> = phones
                .iter()
                .map(|(phone, stress)| {
                    let id = SYMBOLS
                        .iter()
                        .position(|s| s == phone)
                        .unwrap_or(FIRST_PHONE);
                    (1 + id - FIRST_PHONE + PHONES * *stress as usize) as u8
                })
                .collect();
            said.push(&packed);
        }
        Self { words, said }.checked()
    }

    /// From the packed form of tiny-voca's GGUF files: a count, every word, then every
    /// pronunciation. Each item is the length of the start it shares with the one before, the
    /// rest of its bytes and a zero.
    pub fn from_packed(data: &[u8]) -> Result<Self> {
        let (count, mut rest) = data.split_first_chunk().context("the file is empty")?;
        let count = u32::from_le_bytes(*count) as usize;
        let mut read = || -> Result<Strings> {
            let (mut out, mut item) = (Strings::default(), Vec::new());
            for _ in 0..count {
                let (&shared, tail) = rest.split_first().context("the file is cut short")?;
                let end = tail
                    .iter()
                    .position(|&b| b == 0)
                    .context("the file is cut short")?;
                ensure!(shared as usize <= item.len(), "a shared start is too long");
                item.truncate(shared as usize);
                item.extend_from_slice(&tail[..end]);
                out.push(&item);
                rest = &tail[end + 1..];
            }
            Ok(out)
        };
        let (words, said) = (read()?, read()?);
        ensure!(rest.is_empty(), "{} bytes too many", rest.len());
        Self { words, said }.checked()
    }

    fn checked(self) -> Result<Self> {
        for i in 1..self.len() {
            if self.words.get(i - 1) >= self.words.get(i) {
                let word = String::from_utf8_lossy(self.words.get(i));
                bail!("the words are not in order at {word:?}");
            }
        }
        let most = 3 * PHONES as u8;
        ensure!(
            self.said.bytes.iter().all(|b| (1..=most).contains(b)),
            "a phone outside the inventory"
        );
        Ok(self)
    }

    pub fn len(&self) -> usize {
        self.words.ends.len()
    }

    fn find(&self, word: &str) -> Option<usize> {
        let (mut low, mut high) = (0, self.len());
        while low < high {
            let middle = (low + high) / 2;
            match self.words.get(middle).cmp(word.as_bytes()) {
                std::cmp::Ordering::Less => low = middle + 1,
                std::cmp::Ordering::Greater => high = middle,
                std::cmp::Ordering::Equal => return Some(middle),
            }
        }
        None
    }

    pub fn contains(&self, word: &str) -> bool {
        self.find(word).is_some()
    }

    pub fn get(&self, word: &str) -> Option<Phones> {
        let packed = self.said.get(self.find(word)?);
        let phone = |&b: &u8| {
            let n = b as usize - 1;
            (SYMBOLS[FIRST_PHONE + n % PHONES], (n / PHONES) as u8)
        };
        Some(packed.iter().map(phone).collect())
    }
}
