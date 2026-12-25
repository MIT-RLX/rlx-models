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

//! English text to phones: a Rust port of dizione (github.com/n4ze3m/dizione, commit 8cd889e).
//!
//! One word is looked up in this order: written in the text (`{HH AH0 L OW1}`), the exception
//! list, function words and their groups, the dictionary, regular endings, prefixes and
//! compounds of dictionary words, and last the unknown-word model.

mod align;
mod convert;
pub mod g2p;
mod homographs;
mod lexicon;
mod morphology;
mod normalize;
mod numbers;
mod sentence;
pub mod symbols;
mod tables;

use std::collections::HashMap;

use anyhow::{Context, Result};
use rlx_runtime::Device;

use crate::files::Files;
use crate::pattern::rx;
use align::Aligner;
use convert::{convert, settle_stress};
use g2p::G2p;
use homographs::Homographs;
use lexicon::Lexicon;
use morphology::Lookup;
use normalize::{Normalizer, Token, UnitPatterns, Word};
use sentence::Unit;
use symbols::{Phones, Piece, Tokens};
use tables::{Class, Said, Tables};

/// Everything that is only looked up.
struct Dictionary {
    lexicon: Lexicon,
    aligner: Aligner,
    tables: Tables,
    units: UnitPatterns,
    homographs: Homographs,
}

impl Dictionary {
    fn said(&self, word: &str, entry: &Said) -> Phones {
        match entry {
            Said::Phones(phones) => phones.clone(),
            Said::Arpabet(symbols) => {
                convert(word, symbols, self.aligner.align(word, symbols).as_deref())
            }
        }
    }

    /// From the exceptions or the dictionary.
    fn known(&self, word: &str) -> Option<Phones> {
        match self.tables.exceptions.get(word) {
            Some(entry) => Some(self.said(word, entry)),
            None => self.lexicon.get(word),
        }
    }

    /// A word that may be half of a compound. CMUdict is full of surnames; a word that is also
    /// listed with a regular ending ("webs", "screens") is an ordinary one.
    fn ordinary(&self, word: &str) -> Option<Phones> {
        let mut endings = ["s", "es", "ed", "ing"].iter();
        let ordinary =
            word.len() >= 3 && endings.any(|e| self.lexicon.contains(&format!("{word}{e}")));
        ordinary.then(|| self.known(word)).flatten()
    }

    fn is_word(&self, word: &str) -> bool {
        self.lexicon.contains(word)
            || self.tables.functions.contains_key(word)
            || self.tables.exceptions.contains_key(word)
    }

    /// Letter names, joined: the last letter carries the main stress.
    fn spell(&self, letters: &str) -> Phones {
        let lower = letters.to_lowercase();
        let (stem, possessive) = match lower.strip_suffix("'s") {
            Some(stem) => (stem, true),
            None => (lower.as_str(), false),
        };
        let names = stem.chars().filter_map(|c| self.tables.letters.get(&c));
        let names: Vec<&Phones> = names.collect();
        let mut out = vec![];
        for (i, name) in names.iter().enumerate() {
            let last = i + 1 == names.len();
            out.extend(
                name.iter()
                    .map(|&(phone, stress)| (phone, if stress > 0 && !last { 2 } else { stress })),
            );
        }
        if possessive && !out.is_empty() {
            out = morphology::plural(&out);
        }
        out
    }

    /// Words of the taught name at `index`, 0 when there is none.
    fn name(&self, words: &[Word], index: usize) -> Option<(Vec<String>, &Vec<Said>)> {
        self.longest(words, index, &self.tables.names, |w| w.attach)
    }

    /// The longest entry of `table` made of the plain words from `index` on.
    fn longest<'t, T>(
        &self,
        words: &[Word],
        index: usize,
        table: &'t HashMap<Vec<String>, T>,
        parted: impl Fn(&Word) -> bool,
    ) -> Option<(Vec<String>, &'t T)> {
        let plain = |w: &&Word| w.phones.is_none() && !w.spell;
        let mut span = words[index..].iter().take_while(plain).enumerate();
        let mut key: Vec<String> = vec![];
        let longest = table.keys().map(Vec::len).max().unwrap_or(0);
        let mut found = None;
        while let Some((i, word)) = span.next().filter(|(i, w)| *i == 0 || !parted(w)) {
            if i == longest {
                break;
            }
            key.push(word.text.clone());
            if i > 0
                && let Some(entry) = table.get(&key)
            {
                found = Some((key.clone(), entry));
            }
        }
        found
    }
}

/// Text to phones.
pub struct Phonemizer {
    dictionary: Dictionary,
    model: G2p,
    /// Words already worked out.
    cache: HashMap<String, Phones>,
}

impl Phonemizer {
    /// Read `phonemizer/` of a checkpoint.
    pub fn new(files: &Files, device: Device) -> Result<Self> {
        let json = |name: &str| files.json(&format!("phonemizer/{name}"));
        let tables = Tables::read(|name| {
            let path = format!("phonemizer/{name}.txt");
            if files.has(&path) {
                files.text(&path)
            } else {
                Ok(tables::built_in(name).into())
            }
        })?;
        let lexicon = match files.bytes("phonemizer/lexicon.packed.gz") {
            Ok(packed) => Lexicon::from_packed(&crate::files::gunzip(&packed)?),
            Err(_) => Lexicon::from_tsv(&files.text("phonemizer/lexicon.tsv")?),
        };
        let homographs = Homographs::read(&json("homographs.json")?, &tables);
        Ok(Self {
            model: G2p::new(&json("g2p.json")?, files.g2p()?, device)?,
            dictionary: Dictionary {
                lexicon: lexicon.context("the lexicon")?,
                aligner: Aligner::read(&json("align.json")?).context("align.json")?,
                units: UnitPatterns::new(&tables),
                homographs: homographs.context("homographs.json")?,
                tables,
            },
            cache: HashMap::new(),
        })
    }

    /// Words of the dictionary.
    pub fn words(&self) -> usize {
        self.dictionary.lexicon.len()
    }

    /// The unknown-word model.
    pub fn model(&mut self) -> &mut G2p {
        &mut self.model
    }

    /// The unknown-word model, then the conversion rules, on one spelling.
    fn guess(&mut self, word: &str) -> Result<Phones> {
        let spelling = self.model.spellable(word);
        let mut symbols = self.model.predict(&spelling)?;
        let vowel = |s: &String| s.ends_with(['0', '1', '2']);
        for k in 0..symbols.len() {
            // the model can leave out the vowel before an r: an r with none beside it is one
            let beside = [k.wrapping_sub(1), k + 1];
            if symbols[k] == "R" && !beside.iter().any(|&j| symbols.get(j).is_some_and(vowel)) {
                symbols[k] = "ER0".into();
            }
        }
        if !symbols.iter().any(vowel) {
            return Ok(self.dictionary.spell(word));
        }
        let runs = self.dictionary.aligner.align(&spelling, &symbols);
        Ok(sentence::promote(&convert(
            &spelling,
            &symbols,
            runs.as_deref(),
        )))
    }

    /// Two kinds of new word the model reads badly: a name in "-leigh" is said like the same
    /// one in "-ley", a word in "-virus" is its first part and then "virus".
    fn from_parts(&mut self, word: &str) -> Result<Option<Phones>> {
        if let Some(stem) = word.strip_suffix("'s").filter(|s| s.len() > 1) {
            let stem = self.from_parts(stem)?;
            return Ok(stem.map(|phones| morphology::plural(&phones)));
        }
        let chars: Vec<char> = word.chars().collect();
        let leigh = rx!(r"(?<=[a-z]{2})leigh(?=s?$)");
        if leigh.is_in(&chars) {
            let ley: String = leigh.sub(&chars, |_| "ley".into()).into_iter().collect();
            return self.word(&ley).map(Some);
        }
        for tail in ["viruses", "virus"] {
            let first = word.strip_suffix(tail).filter(|f| f.len() > 2);
            if let (Some(first), Some(second)) = (first, self.dictionary.known(tail)) {
                let mut phones = morphology::compound(&self.word(first)?, &second);
                settle_stress(&mut phones);
                return Ok(Some(sentence::promote(&phones)));
            }
        }
        Ok(None)
    }

    /// Phones of one spelling in lower case, said alone.
    pub fn word(&mut self, word: &str) -> Result<Phones> {
        if let Some(phones) = self.cache.get(word) {
            return Ok(phones.clone());
        }
        let dictionary = &self.dictionary;
        let mut phones = dictionary.known(word);
        if phones.is_none() && word.is_ascii() {
            let lookup = Lookup {
                known: &|w| dictionary.known(w),
                part: &|w| dictionary.ordinary(w),
            };
            phones = lookup.derive(word, 0);
            if let Some(phones) = &mut phones {
                settle_stress(phones);
            }
        }
        let phones = match phones {
            Some(phones) => phones,
            None => match self.from_parts(word)? {
                Some(phones) => phones,
                None => match word.strip_suffix("'s").filter(|s| s.len() > 1) {
                    Some(stem) => morphology::plural(&self.guess(stem)?),
                    None => self.guess(word)?,
                },
            },
        };
        self.cache.insert(word.into(), phones.clone());
        Ok(phones)
    }

    /// Units of one clause. `written` is the whole text as tokens and `places` where each word
    /// sits in it, for the homograph rules.
    fn units(&mut self, words: &[Word], places: &[usize], written: &[String]) -> Result<Vec<Unit>> {
        let mut units: Vec<Unit> = vec![];
        let mut index = 0;
        while index < words.len() {
            let token = &words[index];
            let unit = |word: &str, phones: Phones, class: Class| Unit {
                word: word.into(),
                phones,
                class,
                last: None,
                attach: token.attach,
            };
            index += 1;
            if let Some(phones) = &token.phones {
                units.push(unit(&token.text, phones.clone(), Class::Fixed));
                continue;
            }
            let d = &self.dictionary;
            if token.spell {
                units.push(unit(&token.text, d.spell(&token.text), Class::Fixed));
                continue;
            }
            if let Some((key, said)) = d.name(words, index - 1) {
                for (i, (word, entry)) in key.iter().zip(said).enumerate() {
                    units.push(Unit {
                        attach: token.attach && i == 0,
                        ..unit(word, d.said(word, entry), Class::Fixed)
                    });
                }
                index += key.len() - 1;
                continue;
            }
            let phrases = &d.tables.phrases;
            if let Some((key, form)) = d.longest(words, index - 1, phrases, |w| w.attach) {
                index += key.len() - 1;
                if let [phones] = &form.phones[..] {
                    units.push(Unit {
                        last: form.last.clone(),
                        ..unit(&key.join(" "), phones.clone(), form.class)
                    });
                    continue;
                }
                // the boundaries stay, only the stress is fixed
                for (i, (word, phones)) in key.iter().zip(&form.phones).enumerate() {
                    units.push(Unit {
                        attach: token.attach && i == 0,
                        ..unit(word, phones.clone(), form.class)
                    });
                }
                continue;
            }
            let text = &token.text;
            if d.homographs.covers(text) && !d.tables.exceptions.contains_key(text) {
                let place = places[index - 1];
                let said = d
                    .homographs
                    .pronounce(text, written, place, token.attach, &d.tables);
                if let Some((mut phones, ending)) = said {
                    if ending {
                        phones = morphology::plural(&phones);
                    }
                    units.push(unit(text, phones, Class::Fixed));
                    continue;
                }
            }
            if let Some(form) = d.tables.functions.get(text) {
                units.push(Unit {
                    last: form.last.clone(),
                    ..unit(text, form.phones[0].clone(), form.class)
                });
                continue;
            }
            units.push(unit(text, self.word(text)?, Class::Fixed));
        }
        Ok(units)
    }

    fn clause(&mut self, words: &[(usize, Word)], written: &[String]) -> Result<Piece> {
        let (places, words): (Vec<usize>, Vec<Word>) = words.iter().cloned().unzip();
        let mut units = self.units(&words, &places, written)?;
        sentence::stress_clause(&mut units);
        sentence::join_clause(&mut units);
        Ok(Piece::Words(sentence::groups(&units)))
    }

    /// Tokens of `text`, `None` when nothing in it is pronounced.
    pub fn phonemize(&mut self, text: &str) -> Result<Option<Tokens>> {
        let d = &self.dictionary;
        let normalizer = Normalizer {
            tables: &d.tables,
            units: &d.units,
            is_word: &|word| d.is_word(word),
        };
        let stream = normalizer.tokens(text);
        // the text as the homograph rules see it
        let written: Vec<String> = stream
            .iter()
            .map(|token| match token {
                Token::Mark(mark) => mark.to_string(),
                Token::Word(w) if !w.raw.is_empty() => w.raw.clone(),
                Token::Word(w) if !w.text.is_empty() => w.text.clone(),
                Token::Word(_) => "x".into(),
            })
            .collect();
        let mut pieces = vec![];
        let mut words = vec![];
        for (place, token) in stream.into_iter().enumerate() {
            match token {
                Token::Word(word) => words.push((place, word)),
                Token::Mark(mark) => {
                    if !words.is_empty() {
                        pieces.push(self.clause(&std::mem::take(&mut words), &written)?);
                    }
                    pieces.push(Piece::Mark(mark));
                }
            }
        }
        if !words.is_empty() {
            pieces.push(self.clause(&words, &written)?);
        }
        Ok(symbols::tokenize(&pieces))
    }
}
