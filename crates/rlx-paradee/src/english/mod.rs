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

//! English text to phonemes, after misaki's `en.G2P`: spaCy's tokens and parts of speech, two
//! dictionaries with rules around them, and a network for the words they do not have.

mod lexicon;
mod numbers;
mod tagger;
mod tokenizer;

use anyhow::{Context, Result};
use rlx_runtime::Device;

use crate::config::Language;
use crate::pattern::{is_space, rx};
use crate::speller::Speller;
use crate::text::{is_letter, is_word_letter, pieces, runs, trimmed};
use lexicon::{CONSONANTS, CURRENCIES, Entry, Following, Lexicon, PRIMARY, VOWELS, stressed};
use tagger::Tagger;
use tokenizer::Tokenizer;

/// Marks inside a word that are not read.
const JUNK: &str = "',-._‘’/";
const MARKS: &str = ";:,.!?—…\"“”";
/// The marks that make a pause.
const PAUSES: &str = ";:,.!?—…";
/// Tags of punctuation, and what some of them are read as.
const MARK_TAGS: [(&str, Option<&str>); 11] = [
    (".", None),
    (",", None),
    ("-LRB-", Some("(")),
    ("-RRB-", Some(")")),
    ("``", Some("“")),
    ("\"\"", Some("”")),
    ("''", Some("”")),
    (":", None),
    ("$", None),
    ("#", None),
    ("NFP", None),
];

/// A token on its way to phonemes.
#[derive(Clone, Debug)]
struct Word {
    text: String,
    tag: String,
    space: bool,
    phonemes: Option<String>,
    /// The first of its word.
    is_head: bool,
    /// Read as "to": the 2 in B2B.
    to: bool,
    stress: Option<f32>,
    currency: Option<&'static str>,
    number_flags: String,
    /// Said with a space before it.
    apart: bool,
}

impl Word {
    /// Several as one; its phonemes are put together when `said`.
    fn joined(words: &[Word], said: bool) -> Word {
        let last = &words[words.len() - 1];
        let mut text = String::new();
        let mut phonemes = String::new();
        let mut flags: Vec<char> = vec![];
        for (i, word) in words.iter().enumerate() {
            text.push_str(&word.text);
            if word.space && i + 1 < words.len() {
                text.push(' ');
            }
            let own = word.phonemes.as_deref().unwrap_or_default();
            if word.apart
                && !own.is_empty()
                && !phonemes.is_empty()
                && !phonemes.ends_with(is_space)
            {
                phonemes.push(' ');
            }
            phonemes.push_str(own);
            flags.extend(word.number_flags.chars());
        }
        flags.sort_unstable();
        flags.dedup();
        let mut stresses = words.iter().filter_map(|w| w.stress);
        let stress = stresses.next().filter(|s| stresses.all(|t| t == *s));
        // the tag of the longest, where a capital counts twice
        let weight = |word: &Word| -> usize {
            let one = |c: char| if c.to_lowercase().eq([c]) { 1 } else { 2 };
            word.text.chars().map(one).sum()
        };
        let longest = words
            .iter()
            .rev()
            .max_by_key(|word| weight(word))
            .unwrap_or(last);
        Word {
            text,
            tag: longest.tag.clone(),
            space: last.space,
            phonemes: said.then_some(phonemes),
            is_head: words[0].is_head,
            to: false,
            stress,
            currency: words.iter().filter_map(|w| w.currency).max(),
            number_flags: flags.into_iter().collect(),
            apart: words[0].apart,
        }
    }

    fn entry(&self) -> Entry<'_> {
        Entry {
            text: if self.to { "to" } else { &self.text },
            tag: &self.tag,
            stress: self.stress,
            currency: self.currency,
            is_head: self.is_head,
            number_flags: &self.number_flags,
        }
    }

    fn is_junk(&self) -> bool {
        self.text.chars().all(|c| JUNK.contains(c))
    }
}

/// What a link gives a word: `[word](/phonemes/)`, `[word](-1)`, `[2024](#a#)`.
enum Feature {
    Phonemes(String),
    Stress(f32),
    NumberFlags(String),
}

impl Feature {
    fn read(text: &str) -> Option<Self> {
        let inside = |mark: char| {
            let rest = text.strip_prefix(mark).filter(|r| r.ends_with(mark));
            rest.map(|r| r.trim_matches(mark).to_string())
        };
        if let Some(phonemes) = inside('/') {
            return Some(Self::Phonemes(phonemes));
        }
        if let Some(flags) = inside('#') {
            return Some(Self::NumberFlags(flags));
        }
        let digits = text.strip_prefix(['-', '+']).unwrap_or(text);
        let known = crate::text::all_digits(digits) || digits == "0.5";
        let stress = text.parse().ok().filter(|_| known)?;
        Some(Self::Stress(stress))
    }
}

/// The text without its links, and what they give, by the numbers of the letters they cover;
/// spaces do not count.
fn unlinked(text: &str) -> (String, Vec<(std::ops::Range<usize>, Feature)>) {
    let chars: Vec<char> = text.trim_start_matches(is_space).chars().collect();
    let mut out = String::new();
    let mut features = vec![];
    let (mut from, mut count) = (0, 0);
    let mut add = |part: &[char], out: &mut String| {
        out.extend(part);
        let start = count;
        count += part.iter().filter(|&&c| !is_space(c)).count();
        start..count
    };
    for link in rx!(r"\[([^\]]+)\]\(([^\)]*)\)").all(&chars) {
        add(&chars[from..link.start()], &mut out);
        let word: Vec<char> = link.get(1).chars().collect();
        let covered = add(&word, &mut out);
        features.extend(Feature::read(&link.get(2)).map(|f| (covered, f)));
        from = link.end();
    }
    add(&chars[from..], &mut out);
    (out, features)
}

/// Tokens cut where the kind of letter changes.
fn parts(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let rule = rx!(concat!(
        r"^['‘’]+|\p{Lu}(?=\p{Lu}\p{Ll})|(?:^-)?(?:\d?[,.]?\d)+|[-_]+|['‘’]{2,}",
        r"|\p{L}*?(?:['‘’]\p{L})*?\p{Ll}(?=\p{Lu})|\p{L}+(?:['‘’]\p{L})*",
        r"|[^-_\p{L}'‘’\d]|['‘’]+$"
    ));
    rule.all(&chars).map(|m| m.get(0)).collect()
}

/// Words as lists of parts with no space between them.
fn grouped(tokens: Vec<Word>) -> Vec<Vec<Word>> {
    let mut out: Vec<Vec<Word>> = vec![];
    // whether the last list takes more
    let mut open = false;
    let mut currency = None;
    for (i, token) in tokens.iter().enumerate() {
        let mut split = vec![token.clone()];
        if token.phonemes.is_none() {
            let part = |text| Word {
                text,
                space: false,
                is_head: true,
                apart: false,
                ..token.clone()
            };
            split = parts(&token.text).into_iter().map(part).collect();
        }
        if let Some(last) = split.last_mut() {
            last.space = token.space;
        }
        for j in 0..split.len() {
            let last = j + 1 == split.len();
            let two = j > 0 && !last && split[j].text == "2" && {
                let before = split[j - 1].text.chars().last();
                let after = split[j + 1].text.chars().next();
                before.is_some_and(is_letter) && after.is_some_and(is_letter)
            };
            let word = &mut split[j];
            let (tag, text) = (word.tag.as_str(), word.text.as_str());
            let mark = MARK_TAGS.iter().find(|(name, _)| *name == tag);
            let latin = text.chars().all(|c| c.is_ascii_alphabetic());
            if word.phonemes.is_some() {
            } else if let Some((sign, _)) =
                CURRENCIES.iter().find(|(s, _)| tag == "$" && *s == text)
            {
                currency = Some(*sign);
                word.phonemes = Some(String::new());
            } else if tag == ":" && ["-", "–"].contains(&text) {
                word.phonemes = Some("—".into());
            } else if let Some((_, said)) = mark.filter(|_| !latin) {
                let own = || text.chars().filter(|&c| MARKS.contains(c)).collect();
                word.phonemes = Some(said.map_or_else(own, String::from));
            } else if currency.is_some() {
                if tag != "CD" {
                    currency = None;
                } else if last && tokens.get(i + 1).is_none_or(|next| next.tag != "CD") {
                    word.currency = currency;
                }
            } else if two {
                word.to = true;
            }
            let alone = word.phonemes.is_some() || word.to;
            let mut word = word.clone();
            let joins = open
                && out
                    .last()
                    .and_then(|list| list.last())
                    .is_some_and(|w| !w.space);
            if alone {
                out.push(vec![word]);
                open = false;
            } else if joins && let Some(list) = out.last_mut() {
                word.is_head = false;
                list.push(word);
            } else {
                open = !word.space;
                out.push(vec![word]);
            }
        }
    }
    out
}

/// What the word before gets to know.
fn following(next: Following, said: &str, word: &Word) -> Following {
    let sound = said
        .chars()
        .find(|&c| [VOWELS, CONSONANTS, PAUSES].iter().any(|s| s.contains(c)));
    Following {
        vowel: match sound {
            Some(c) if PAUSES.contains(c) => None,
            Some(c) => Some(VOWELS.contains(c)),
            None => next.vowel,
        },
        to: ["to", "To"].contains(&word.text.as_str())
            || word.text == "TO" && ["TO", "IN"].contains(&word.tag.as_str()),
    }
}

/// Marks inside a word fall silent, and of many stresses in it the weakest are lowered.
fn resolved(words: &mut [Word]) {
    let count = words.len();
    let text = Word::joined(words, false).text;
    let kind = |c: char| {
        if is_letter(c) {
            0
        } else {
            1 + !c.is_ascii_digit() as usize
        }
    };
    let mut kinds: Vec<usize> = text
        .chars()
        .filter(|&c| !JUNK.contains(c))
        .map(kind)
        .collect();
    kinds.sort_unstable();
    kinds.dedup();
    let apart = text.contains([' ', '/']) || kinds.len() > 1;
    for (i, word) in words.iter_mut().enumerate() {
        if word.phonemes.is_some() {
            word.apart = apart && i > 0;
        } else if i + 1 == count && word.text.chars().count() == 1 && PAUSES.contains(&word.text) {
            word.phonemes = Some(word.text.clone());
        } else if word.is_junk() {
            word.phonemes = Some(String::new());
        }
    }
    if apart {
        return;
    }
    let weight = |said: &str| -> usize {
        let one = |c| 1 + "AIOQWYʤʧ".contains(c) as usize;
        said.chars().map(one).sum()
    };
    let mut said: Vec<(bool, usize, usize)> = vec![];
    for (i, word) in words.iter().enumerate() {
        if let Some(own) = word.phonemes.as_deref().filter(|p| !p.is_empty()) {
            said.push((own.contains(PRIMARY), weight(own), i));
        }
    }
    let lowered = if said.len() == 2 && words[said[0].2].text.chars().count() == 1 {
        vec![said[1].2]
    } else {
        let strong = said.iter().filter(|(strong, ..)| *strong).count();
        if said.len() < 2 || strong <= said.len().div_ceil(2) {
            return;
        }
        said.sort_unstable();
        said.truncate(said.len() / 2);
        said.into_iter().map(|(.., i)| i).collect()
    };
    for i in lowered {
        words[i].phonemes = words[i]
            .phonemes
            .as_deref()
            .map(|p| stressed(p, Some(-0.5)));
    }
}

pub struct English {
    language: Language,
    tokenizer: Tokenizer,
    tagger: Tagger,
    lexicon: Lexicon,
}

impl English {
    /// Files of `en_core_web_sm` that are read.
    pub const PIPELINE: [&str; 5] = [
        "en_core_web_sm/tokenizer",
        "en_core_web_sm/tok2vec/model",
        "en_core_web_sm/tagger/model",
        "en_core_web_sm/tagger/cfg",
        "en_core_web_sm/vocab/lookups.bin",
    ];

    /// The two dictionaries of an accent.
    pub fn dictionaries(language: Language) -> [&'static str; 2] {
        match language {
            Language::British => ["gb_gold.json", "gb_silver.json"],
            _ => ["us_gold.json", "us_silver.json"],
        }
    }

    pub fn new(
        language: Language,
        read: impl Fn(&str) -> Result<Vec<u8>>,
        device: Device,
    ) -> Result<Self> {
        let [tokens, tok2vec, tagger, cfg, lookups] = Self::PIPELINE;
        let [gold, silver] = Self::dictionaries(language);
        Ok(Self {
            language,
            tokenizer: Tokenizer::read(&read(tokens)?).context(tokens)?,
            tagger: Tagger::read(
                &read(tok2vec)?,
                &read(tagger)?,
                &read(cfg)?,
                &read(lookups)?,
                device,
            )?,
            lexicon: Lexicon::new(&read(gold)?, &read(silver)?, language == Language::British)?,
        })
    }

    fn tagged(&mut self, text: &str) -> Result<Vec<Word>> {
        let tokens = self.tokenizer.tokens(text);
        let tags = self.tagger.tags(&tokens)?;
        let word = |(token, tag): (tokenizer::Token, String)| Word {
            text: token.text,
            tag,
            space: token.space,
            phonemes: None,
            is_head: true,
            to: false,
            stress: None,
            currency: None,
            number_flags: String::new(),
            apart: false,
        };
        Ok(tokens.into_iter().zip(tags).map(word).collect())
    }

    /// A word the dictionaries do not have, with the marks around it. Digits in it are read as
    /// numbers.
    fn unknown(&mut self, text: &str, speller: &mut Speller) -> Result<String> {
        let mut out = vec![];
        for piece in pieces(text) {
            let Some([lead, core, trail]) = trimmed(piece) else {
                continue;
            };
            let mut said = vec![];
            for (digits, part) in runs(core) {
                if digits {
                    said.push(self.phonemes(&part, None)?);
                    continue;
                }
                let part = part.trim_matches(['-', '.', ',', '/', ':', '\'']);
                if part.chars().any(is_word_letter) {
                    said.push(speller.english(self.language, part)?);
                }
            }
            out.push(format!("{lead}{}{trail}", said.join(" ")));
        }
        Ok(out.join(" "))
    }

    /// Phonemes of the parts of a word, the longest runs of them that are known first.
    fn say(
        &mut self,
        words: &mut [Word],
        next: &mut Following,
        speller: &mut Option<&mut Speller>,
    ) -> Result<()> {
        let (mut left, mut right) = (0, words.len());
        while left < right {
            let run = &words[left..right];
            let open = run.iter().all(|w| w.phonemes.is_none());
            let word = open.then(|| Word::joined(run, false));
            let said = word.and_then(|w| Some((self.lexicon.say(&w.entry(), *next)?, w)));
            if let Some((said, word)) = said {
                *next = following(*next, &said, &word);
                words[left + 1..right]
                    .iter_mut()
                    .for_each(|w| w.phonemes = Some(String::new()));
                words[left].phonemes = Some(said);
                right = left;
                left = 0;
            } else if left + 1 < right {
                left += 1;
            } else {
                right -= 1;
                left = 0;
                if words[right].phonemes.is_some() {
                } else if words[right].is_junk() {
                    words[right].phonemes = Some(String::new());
                } else if let Some(speller) = speller {
                    let said = self.unknown(&Word::joined(words, false).text, speller)?;
                    words
                        .iter_mut()
                        .for_each(|w| w.phonemes = Some(String::new()));
                    words[0].phonemes = Some(said);
                    return Ok(());
                }
            }
        }
        resolved(words);
        Ok(())
    }

    /// Phonemes of a sentence. Without a speller, a word the dictionaries do not have is left
    /// out.
    pub fn phonemes(&mut self, text: &str, mut speller: Option<&mut Speller>) -> Result<String> {
        let (text, features) = unlinked(text);
        let mut tokens = self.tagged(&text)?;
        let mut at = 0;
        let mut seen = vec![false; features.len()];
        for token in &mut tokens {
            let from = at;
            at += token.text.chars().filter(|&c| !is_space(c)).count();
            for ((covered, feature), seen) in features.iter().zip(&mut seen) {
                if covered.start >= at || covered.end <= from {
                    continue;
                }
                match feature {
                    Feature::Stress(stress) => token.stress = Some(*stress),
                    Feature::NumberFlags(flags) => token.number_flags = flags.clone(),
                    Feature::Phonemes(said) => {
                        // the first token says it all
                        token.is_head = !*seen;
                        token.phonemes = Some(if *seen { String::new() } else { said.clone() });
                    }
                }
                *seen = true;
            }
        }
        let mut whole: Vec<Word> = Vec::with_capacity(tokens.len());
        for token in tokens {
            match whole.last_mut() {
                Some(last) if !token.is_head => *last = Word::joined(&[last.clone(), token], true),
                _ => whole.push(token),
            }
        }
        let mut words = grouped(whole);
        let mut next = Following::default();
        for list in words.iter_mut().rev() {
            let [word] = &mut list[..] else {
                self.say(list, &mut next, &mut speller)?;
                continue;
            };
            if word.phonemes.is_none() {
                word.phonemes = self.lexicon.say(&word.entry(), next);
            }
            if word.phonemes.is_none()
                && let Some(speller) = &mut speller
            {
                word.phonemes = Some(self.unknown(&word.text, speller)?);
            }
            next = following(next, word.phonemes.as_deref().unwrap_or_default(), word);
        }
        let mut out = String::new();
        for list in &words {
            let word = Word::joined(list, true);
            for c in word.phonemes.iter().flat_map(|p| p.chars()) {
                out.push(match c {
                    'ɾ' => 'T',
                    'ʔ' => 't',
                    c => c,
                });
            }
            if word.space {
                out.push(' ');
            }
        }
        Ok(out)
    }
}

/// Whether the files of an accent are all there.
pub fn missing(language: Language, has: impl Fn(&str) -> bool) -> Vec<&'static str> {
    let files = English::PIPELINE
        .into_iter()
        .chain(English::dictionaries(language));
    files.filter(|name| !has(name)).collect()
}
