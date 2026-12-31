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

//! misaki's dictionaries and its rules for endings, capitals, symbols and numbers.

use std::collections::HashMap;

use anyhow::{Context, Result};
use serde_json::Value;
use unicode_normalization::UnicodeNormalization;

use super::numbers;
use crate::pattern::{digit_value, rx};
use crate::text::{all_digits, all_letters, capitalized};

pub const PRIMARY: char = 'ˈ';
pub const SECONDARY: char = 'ˌ';
pub const VOWELS: &str = "AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ";
pub const CONSONANTS: &str = "bdfhjklmnpstvwzðŋɡɹɾʃʒʤʧθ";
/// Vowels an American t is tapped after.
const TAPPED: &str = "AIOWYiuæɑəɛɪɹʊʌ";
pub const CURRENCIES: [(&str, [&str; 2]); 3] = [
    ("$", ["dollar", "cent"]),
    ("£", ["pound", "pence"]),
    ("€", ["euro", "cent"]),
];
const SYMBOLS: [(&str, &str); 4] = [("%", "percent"), ("&", "and"), ("+", "plus"), ("@", "at")];

/// What is known about the words that follow.
#[derive(Clone, Copy, Debug, Default)]
pub struct Following {
    /// Whether the next sound is a vowel; `None` before a pause.
    pub vowel: Option<bool>,
    pub to: bool,
}

/// Moves, adds or removes the stress marks of `said`.
pub fn stressed(said: &str, stress: Option<f32>) -> String {
    let Some(stress) = stress else {
        return said.into();
    };
    let (first, second) = (said.contains(PRIMARY), said.contains(SECONDARY));
    let vowel = said.chars().any(|c| VOWELS.contains(c));
    let light = [0.0, 0.5, 1.0].contains(&stress);
    if stress < -1.0 {
        said.replace([PRIMARY, SECONDARY], "")
    } else if stress == -1.0 || ([0.0, -0.5].contains(&stress) && first) {
        said.replace(SECONDARY, "")
            .replace(PRIMARY, SECONDARY.encode_utf8(&mut [0; 4]))
    } else if light && !first && !second {
        if vowel {
            marked(SECONDARY, said)
        } else {
            said.into()
        }
    } else if stress >= 1.0 && !first && second {
        said.replace(SECONDARY, PRIMARY.encode_utf8(&mut [0; 4]))
    } else if stress > 1.0 && !first && !second {
        if vowel {
            marked(PRIMARY, said)
        } else {
            said.into()
        }
    } else {
        said.into()
    }
}

/// `mark` before the first vowel.
fn marked(mark: char, said: &str) -> String {
    let at = said.find(|c| VOWELS.contains(c)).unwrap_or(0);
    format!("{}{mark}{}", &said[..at], &said[at..])
}

type Words = HashMap<String, String>;

/// Splits the pronunciations of a word that has several, by the kind of word.
const BETWEEN: char = '\n';

/// Pronunciations; one that has several keeps them as lines of a kind and, unless it is spelled
/// out letter by letter, a tab and its phonemes.
fn dictionary(json: &[u8]) -> Result<Words> {
    let words: HashMap<String, Value> = serde_json::from_slice(json)?;
    let mut out = Words::with_capacity(words.len());
    for (word, said) in words {
        let said = match said {
            Value::String(said) => said,
            Value::Object(kinds) => {
                let line = |(kind, said): (&String, &Value)| match said.as_str() {
                    Some(said) => format!("{kind}\t{said}"),
                    None => kind.clone(),
                };
                let lines: Vec<String> = kinds.iter().map(line).collect();
                format!("{BETWEEN}{}", lines.join("\n"))
            }
            _ => anyhow::bail!("{word:?} has no pronunciation"),
        };
        out.insert(word, said);
    }
    Ok(out)
}

/// Found under the word itself, or the word with a capital where it has none and the other way
/// round.
fn find<'w>(words: &'w Words, word: &str) -> Option<&'w str> {
    if let Some(said) = words.get(word) {
        return Some(said);
    }
    let lower = word.to_lowercase();
    let capital = capitalized(word);
    let other = if word == lower {
        capital
    } else if word == capital {
        lower
    } else {
        return None;
    };
    if other == word || word.chars().count() < 2 {
        return None;
    }
    words.get(&other).map(String::as_str)
}

fn upper(word: &str) -> bool {
    word == word.to_uppercase()
}

/// The word class a tag of the Penn Treebank belongs to, under the dictionaries' names.
fn class(tag: &str) -> &str {
    if tag.starts_with("VB") {
        "VERB"
    } else if tag.starts_with("NN") {
        "NOUN"
    } else if tag.starts_with("ADV") || tag.starts_with("RB") {
        "ADV"
    } else if tag.starts_with("ADJ") || tag.starts_with("JJ") {
        "ADJ"
    } else {
        tag
    }
}

/// A word as the sentence has it.
pub struct Entry<'t> {
    pub text: &'t str,
    pub tag: &'t str,
    pub stress: Option<f32>,
    pub currency: Option<&'t str>,
    /// The first of its word.
    pub is_head: bool,
    pub number_flags: &'t str,
}

pub struct Lexicon {
    british: bool,
    gold: Words,
    silver: Words,
}

impl Lexicon {
    pub fn new(gold: &[u8], silver: &[u8], british: bool) -> Result<Self> {
        Ok(Self {
            british,
            gold: dictionary(gold).context("the gold dictionary")?,
            silver: dictionary(silver).context("the silver dictionary")?,
        })
    }

    /// The pronunciation in the first dictionary for a tag, of a word that may have several.
    fn gold(&self, word: &str, tag: &str) -> Option<String> {
        let said = find(&self.gold, word)?;
        let Some(lines) = said.strip_prefix(BETWEEN) else {
            return Some(said.into());
        };
        let kinds = lines.lines().map(|line| match line.split_once('\t') {
            Some((kind, said)) => (kind, Some(said)),
            None => (line, None),
        });
        let of = |tag: &str| kinds.clone().find(|(kind, _)| *kind == tag);
        let found = of(tag).or_else(|| of(class(tag))).or_else(|| of("DEFAULT"));
        found.and_then(|(_, said)| said.map(String::from))
    }

    /// Whether the word has a pronunciation of its own before a pause.
    fn has_last_form(&self, word: &str) -> bool {
        let said = find(&self.gold, word).and_then(|s| s.strip_prefix(BETWEEN));
        said.is_some_and(|lines| lines.lines().any(|l| l.split('\t').next() == Some("None")))
    }

    fn in_gold(&self, word: &str) -> bool {
        find(&self.gold, word).is_some()
    }

    fn listed(&self, word: &str) -> bool {
        self.in_gold(word) || find(&self.silver, word).is_some()
    }

    /// Letter by letter, the last one stressed.
    fn spelled(&self, word: &str) -> Option<String> {
        let letters = word.chars().filter(|&c| crate::text::is_letter(c));
        let said: Option<String> = letters
            .map(|c| self.gold(&c.to_uppercase().to_string(), "DEFAULT"))
            .collect();
        let said = stressed(&said?, Some(0.0));
        Some(match said.rsplit_once(SECONDARY) {
            Some((before, after)) => format!("{before}{PRIMARY}{after}"),
            None => said,
        })
    }

    fn special(
        &self,
        word: &str,
        tag: &str,
        stress: Option<f32>,
        next: Following,
    ) -> Option<String> {
        if tag == "ADD" {
            let name = match word {
                "." => Some("dot"),
                "/" => Some("slash"),
                _ => None,
            };
            if let Some(name) = name {
                return self.lookup(name, "", Some(-0.5), Some(next));
            }
        }
        if let Some((_, name)) = SYMBOLS.iter().find(|(symbol, _)| *symbol == word) {
            return self.lookup(name, "", None, Some(next));
        }
        let longest = word.split('.').map(|part| part.chars().count()).max();
        if word.trim_matches('.').contains('.')
            && all_letters(&word.replace('.', ""))
            && longest < Some(3)
        {
            return self.spelled(word);
        }
        let noun = tag.starts_with("NN");
        let said = match word {
            "a" | "A" if tag == "DT" => "ɐ",
            "a" | "A" => "ˈA",
            "am" | "Am" | "AM" if noun => return self.spelled(word),
            "am" | "Am" | "AM" => {
                if next.vowel.is_none() || word != "am" || stress.is_some_and(|s| s > 0.0) {
                    return self.gold("am", tag);
                }
                "ɐm"
            }
            "AN" if noun => return self.spelled(word),
            "an" | "An" | "AN" => "ɐn",
            "I" if tag == "PRP" => "ˌI",
            "by" | "By" | "BY" if class(tag) == "ADV" => "bˈI",
            "to" | "To" | "TO" if word != "TO" || ["TO", "IN"].contains(&tag) => match next.vowel {
                None => return self.gold("to", tag),
                Some(false) => "tə",
                Some(true) => "tʊ",
            },
            "in" | "In" | "IN" if word != "IN" || tag != "NNP" => {
                if next.vowel.is_none() || tag != "IN" {
                    "ˈɪn"
                } else {
                    "ɪn"
                }
            }
            "the" | "The" | "THE" if word != "THE" || tag == "DT" => {
                if next.vowel == Some(true) {
                    "ði"
                } else {
                    "ðə"
                }
            }
            "used" | "Used" | "USED" => {
                let past = ["VBD", "JJ"].contains(&tag) && next.to;
                return self.gold("used", if past { "VBD" } else { "DEFAULT" });
            }
            _ if tag == "IN" && ["vs", "vs."].contains(&word.to_lowercase().as_str()) => {
                return self.lookup("versus", "", None, Some(next));
            }
            _ => return None,
        };
        Some(said.into())
    }

    fn known(&self, word: &str) -> bool {
        if self.listed(word) || SYMBOLS.iter().any(|(symbol, _)| *symbol == word) {
            return true;
        }
        if !all_letters(word) || !word.is_ascii() {
            return false;
        }
        word.len() == 1 || upper(word) && self.in_gold(&word.to_lowercase()) || upper(&word[1..])
    }

    fn lookup(
        &self,
        word: &str,
        tag: &str,
        stress: Option<f32>,
        next: Option<Following>,
    ) -> Option<String> {
        let mut word = word.to_string();
        let mut name = false;
        if upper(&word) && !self.in_gold(&word) {
            word = word.to_lowercase();
            name = tag == "NNP";
        }
        let said = if self.in_gold(&word) {
            let last = next.is_some_and(|n| n.vowel.is_none()) && self.has_last_form(&word);
            self.gold(&word, if last { "None" } else { tag })
        } else if !name {
            find(&self.silver, &word).map(String::from)
        } else {
            None
        };
        match said {
            Some(said) if !name || said.contains(PRIMARY) => Some(stressed(&said, stress)),
            said => self
                .spelled(&word)
                .or_else(|| said.map(|said| stressed(&said, stress))),
        }
    }

    fn weak_i(&self) -> char {
        if self.british { 'ɪ' } else { 'ᵻ' }
    }

    fn with_s(&self, stem: &str) -> Option<String> {
        let last = stem.chars().last()?;
        Some(if "ptkfθ".contains(last) {
            format!("{stem}s")
        } else if "szʃʒʧʤ".contains(last) {
            format!("{stem}{}z", self.weak_i())
        } else {
            format!("{stem}z")
        })
    }

    /// The stem without its t where an American taps it before an ending.
    fn tapped(&self, stem: &str) -> Option<String> {
        let rest = stem.strip_suffix('t')?;
        let taps = !self.british && rest.chars().last().is_some_and(|c| TAPPED.contains(c));
        taps.then(|| format!("{rest}ɾ"))
    }

    fn with_ed(&self, stem: &str) -> Option<String> {
        let last = stem.chars().last()?;
        Some(if "pkfθʃsʧ".contains(last) {
            format!("{stem}t")
        } else if last == 'd' {
            format!("{stem}{}d", self.weak_i())
        } else if last != 't' {
            format!("{stem}d")
        } else if self.british || stem.chars().count() < 2 {
            format!("{stem}ɪd")
        } else {
            format!("{}ᵻd", self.tapped(stem).unwrap_or(stem.into()))
        })
    }

    fn with_ing(&self, stem: &str) -> Option<String> {
        let last = stem.chars().last()?;
        if self.british && "əː".contains(last) {
            return None;
        }
        Some(format!("{}ɪŋ", self.tapped(stem).unwrap_or(stem.into())))
    }

    fn plural(
        &self,
        word: &str,
        tag: &str,
        stress: Option<f32>,
        next: Option<Following>,
    ) -> Option<String> {
        let long = word.chars().count() > 4;
        let stem = word
            .strip_suffix('s')
            .filter(|_| word.chars().count() > 2)?;
        let stem = if !word.ends_with("ss") && self.known(stem) {
            stem.to_string()
        } else if let Some(stem) = word
            .strip_suffix("'s")
            .or_else(|| {
                word.strip_suffix("es")
                    .filter(|_| long && !word.ends_with("ies"))
            })
            .filter(|stem| self.known(stem))
        {
            stem.to_string()
        } else {
            let stem = word.strip_suffix("ies").filter(|_| long)?;
            Some(format!("{stem}y")).filter(|stem| self.known(stem))?
        };
        self.with_s(&self.lookup(&stem, tag, stress, next)?)
    }

    fn past(&self, word: &str, tag: &str, stress: Option<f32>, next: Following) -> Option<String> {
        let size = word.chars().count();
        let stem = word.strip_suffix('d').filter(|_| size > 3)?;
        let stem = if !word.ends_with("dd") && self.known(stem) {
            stem
        } else {
            let stem = word.strip_suffix("ed").filter(|_| size > 4)?;
            Some(stem).filter(|stem| !word.ends_with("eed") && self.known(stem))?
        };
        self.with_ed(&self.lookup(stem, tag, stress, Some(next))?)
    }

    fn progressive(
        &self,
        word: &str,
        tag: &str,
        stress: Option<f32>,
        next: Following,
    ) -> Option<String> {
        let size = word.chars().count();
        let stem = word.strip_suffix("ing").filter(|_| size > 4)?;
        let stem = if size > 5 && self.known(stem) {
            stem.to_string()
        } else if self.known(&format!("{stem}e")) {
            format!("{stem}e")
        } else {
            // a doubled consonant, or ck for c
            let mut last = stem.chars().rev();
            let (z, y) = (last.next()?, last.next()?);
            let doubled = z == y && "bcdgklmnprstvxz".contains(z) || (y, z) == ('c', 'k');
            let stem = &stem[..stem.len() - z.len_utf8()];
            Some(stem.to_string()).filter(|stem| size > 5 && doubled && self.known(stem))?
        };
        self.with_ing(&self.lookup(&stem, tag, stress, Some(next))?)
    }

    fn word(&self, word: &str, tag: &str, stress: Option<f32>, next: Following) -> Option<String> {
        if let Some(said) = self.special(word, tag, stress, next) {
            return Some(said);
        }
        let lower = word.to_lowercase();
        let size = word.chars().count();
        let after_first = || word.chars().skip(1).collect::<String>();
        let endings = |word: &str| {
            self.plural(word, tag, stress, Some(next)).is_some()
                || self.past(word, tag, stress, next).is_some()
                || self.progressive(word, tag, stress, next).is_some()
        };
        // a capital that is only there for the sentence or for emphasis
        let plain = size > 1
            && all_letters(&word.replace('\'', ""))
            && word != lower
            && (tag != "NNP" || size > 7)
            && !self.listed(word)
            && (upper(word) || after_first() == after_first().to_lowercase())
            && (self.listed(&lower) || endings(&lower));
        let word = if plain { lower.as_str() } else { word };
        if self.known(word) {
            return self.lookup(word, tag, stress, Some(next));
        }
        if let Some(stem) = word.strip_suffix("s'") {
            let singular = format!("{stem}'s");
            if self.known(&singular) {
                return self.lookup(&singular, tag, stress, Some(next));
            }
        }
        if let Some(stem) = word.strip_suffix('\'')
            && self.known(stem)
        {
            return self.lookup(stem, tag, stress, Some(next));
        }
        self.plural(word, tag, stress, Some(next))
            .or_else(|| self.past(word, tag, stress, next))
            .or_else(|| self.progressive(word, tag, Some(stress.unwrap_or(0.5)), next))
    }

    fn number(&self, entry: &Entry<'_>, word: &str) -> Option<String> {
        let chars: Vec<char> = word.chars().collect();
        let suffix = rx!(r"[a-z']+$").search(&chars).map(|m| m.get(0));
        let suffix = suffix.unwrap_or_default();
        let mut word = &word[..word.len() - suffix.len()];
        let ordinal = ["st", "nd", "rd", "th"].contains(&suffix.as_str());
        let mut out: Vec<String> = vec![];
        let look = |word: &str, stress| self.lookup(word, "", stress, None);
        if let Some(rest) = word.strip_prefix('-') {
            out.extend(look("minus", None));
            word = rest;
        }
        let negative = !out.is_empty();
        let mut say = |out: &mut Vec<String>, words: &[&str], first: bool| {
            for (i, &w) in words.iter().enumerate() {
                if w != "and" || entry.number_flags.contains('&') {
                    let article = first && i == 0 && words.len() > 1 && w == "one";
                    if article && entry.number_flags.contains('a') {
                        out.push("ə".into());
                    } else {
                        out.extend(look(w, (w == "point").then_some(-2.0)));
                    }
                } else if entry.number_flags.contains('n')
                    && let Some(last) = out.last_mut()
                {
                    last.push_str("ən");
                }
            }
        };
        // larger than any name: digit by digit
        let parsed = |digits: &str| digits.parse::<u128>().ok();
        let cardinal = |digits: &str| match parsed(digits) {
            Some(n) => numbers::cardinal(n),
            None => {
                let digits = digits.bytes().filter(u8::is_ascii_digit);
                digits
                    .flat_map(|d| numbers::cardinal((d - b'0') as u128))
                    .collect()
            }
        };
        let words = |list: Vec<String>,
                     out: &mut Vec<String>,
                     say: &mut dyn FnMut(&mut Vec<String>, &[&str], bool)| {
            say(
                out,
                &list.iter().map(String::as_str).collect::<Vec<_>>(),
                true,
            )
        };
        let bare = word.replace(',', "");
        let units = CURRENCIES
            .iter()
            .find(|(sign, _)| Some(*sign) == entry.currency);
        let dots = word.matches('.').count();
        if all_digits(word) && ordinal {
            words(numbers::ordinal(parsed(word)?), &mut out, &mut say);
        } else if !negative && word.len() == 4 && units.is_none() && all_digits(word) {
            say(&mut out, &numbers::year(parsed(word)?), true);
        } else if !entry.is_head && dots == 0 {
            let digit = |i: usize| bare.get(i..i + 1).unwrap_or_default();
            if bare.starts_with('0') || bare.len() > 3 {
                for i in 0..bare.len() {
                    say(&mut out, &cardinal(digit(i)), false);
                }
            } else if bare.len() == 3 && !bare.ends_with("00") {
                say(&mut out, &cardinal(digit(0)), true);
                if digit(1) == "0" {
                    out.extend(look("O", Some(-2.0)));
                    say(&mut out, &cardinal(digit(2)), false);
                } else {
                    say(&mut out, &cardinal(&bare[1..]), false);
                }
            } else {
                say(&mut out, &cardinal(&bare), true);
            }
        } else if dots > 1 || !entry.is_head {
            let mut first = true;
            for part in bare.split('.') {
                let zeros = part.bytes().skip(1).all(|d| d == b'0');
                if part.starts_with('0') || (part.len() != 2 && !zeros) {
                    for i in 0..part.len() {
                        say(&mut out, &cardinal(&part[i..i + 1]), false);
                    }
                } else if !part.is_empty() {
                    say(&mut out, &cardinal(part), first);
                }
                first = false;
            }
        } else if let Some((_, units)) = units.filter(|_| {
            let cents = word.split_once('.').map(|(_, cents)| cents.len());
            cents.is_none_or(|size| size < 3)
        }) {
            let mut pairs: Vec<(&str, &str)> = bare.split('.').zip(*units).collect();
            let zero = |digits: &str| digits.bytes().all(|d| d == b'0');
            if pairs.len() > 1 {
                if zero(pairs[1].0) {
                    pairs.truncate(1);
                } else if zero(pairs[0].0) {
                    pairs.remove(0);
                }
            }
            for (i, (count, unit)) in pairs.into_iter().enumerate() {
                if i > 0 {
                    out.extend(look("and", None));
                }
                let count = if count.is_empty() { "0" } else { count };
                say(&mut out, &cardinal(count), i == 0);
                out.extend(if parsed(count) != Some(1) && unit != "pence" {
                    self.plural(&format!("{unit}s"), "", None, None)
                } else {
                    look(unit, None)
                });
            }
        } else if dots == 0 {
            if ordinal {
                words(numbers::ordinal(parsed(&bare)?), &mut out, &mut say);
            } else {
                say(&mut out, &cardinal(&bare), true);
            }
        } else if let Some(digits) = bare.strip_prefix('.') {
            let mut list = vec!["point"];
            list.extend((0..digits.len()).flat_map(|i| cardinal(&digits[i..i + 1])));
            say(&mut out, &list, true);
        } else {
            say(&mut out, &numbers::decimal(bare.parse().ok()?), true);
        }
        if out.is_empty() {
            return None;
        }
        let said = out.join(" ");
        match suffix.as_str() {
            "s" | "'s" => self.with_s(&said),
            "ed" | "'d" => self.with_ed(&said),
            "ing" => self.with_ing(&said),
            _ => Some(said),
        }
    }

    /// The pronunciation of a word, if the dictionaries and rules have one.
    pub fn say(&self, entry: &Entry<'_>, next: Following) -> Option<String> {
        let word: String = entry.text.replace(['‘', '’'], "'").nfkc().collect();
        let digit = |c: char| match digit_value(c) {
            Some(n) => char::from(b'0' + n as u8),
            None => c,
        };
        let word: String = word.chars().map(digit).collect();
        let stress = match () {
            _ if word == word.to_lowercase() => None,
            _ if upper(&word) => Some(2.0),
            _ => Some(0.5),
        };
        if let Some(said) = self.word(&word, entry.tag, stress, next) {
            let unit = CURRENCIES
                .iter()
                .find(|(sign, _)| Some(*sign) == entry.currency);
            let unit =
                unit.and_then(|(_, [unit, _])| self.plural(&format!("{unit}s"), "", None, None));
            let said = match unit {
                Some(unit) => format!("{said} {unit}"),
                None => said,
            };
            return Some(stressed(&said, entry.stress));
        }
        if is_number(&word, entry.is_head) {
            let said = self.number(entry, &word)?;
            return Some(stressed(&said, entry.stress));
        }
        None
    }
}

/// Digits with commas and points, a minus at the start of a word, and an ending.
fn is_number(word: &str, is_head: bool) -> bool {
    if !word.bytes().any(|b| b.is_ascii_digit()) {
        return false;
    }
    let endings = ["ing", "'d", "ed", "'s", "st", "nd", "rd", "th", "s"];
    let stem = endings.iter().find_map(|end| word.strip_suffix(end));
    let mut chars = stem.unwrap_or(word).chars().enumerate();
    chars.all(|(i, c)| c.is_ascii_digit() || ",.".contains(c) || is_head && i == 0 && c == '-')
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lexicon(british: bool) -> Lexicon {
        let gold = r#"{
            "cat": "kˈæt", "bead": "bˈid", "wait": "wˈAt", "stop": "stˈɑp", "fizz": "fˈɪz",
            "live": {"DEFAULT": "lˈɪv", "ADJ": "lˈIv"},
            "that": {"DEFAULT": "ðæt", "None": "ðˈæt"},
            "X": "ˈɛks", "Y": "wˈI", "minus": "mˈInəs", "two": "tˈu", "three": "θɹˈi",
            "point": "pˈYnt", "five": "fˈIv", "hundred": "hˈʌndɹəd", "and": "ænd",
            "dollar": "dˈɑləɹ", "cent": "sˈɛnt", "twenty": "twˈɛnti", "to": "tˈu"
        }"#;
        Lexicon::new(gold.as_bytes(), r#"{"Oslo": "ˈɑzlO"}"#.as_bytes(), british).unwrap()
    }

    fn say(text: &str, tag: &str, currency: Option<&str>) -> Option<String> {
        let entry = Entry {
            text,
            tag,
            stress: None,
            currency,
            is_head: true,
            number_flags: "",
        };
        let next = Following {
            vowel: Some(false),
            to: false,
        };
        lexicon(false).say(&entry, next)
    }

    #[test]
    fn words_are_found_with_their_endings() {
        for (word, tag, want) in [
            ("cat", "NN", "kˈæt"),
            ("cats", "NNS", "kˈæts"),
            ("beads", "NNS", "bˈidz"),
            ("fizzes", "VBZ", "fˈɪzᵻz"),
            ("waited", "VBD", "wˈAɾᵻd"),
            ("stopping", "VBG", "stˈɑpɪŋ"),
            ("live", "VB", "lˈɪv"),
            ("live", "JJ", "lˈIv"),
            ("oslo", "NNP", "ˈɑzlO"),
            ("XY", "NNP", "ˌɛkswˈI"),
            ("the", "DT", "ðə"),
            ("blorp", "NN", ""),
        ] {
            assert_eq!(
                say(word, tag, None).unwrap_or_default(),
                want,
                "{word} {tag}"
            );
        }
        let last = lexicon(false).word("that", "DT", None, Following::default());
        assert_eq!(last.unwrap(), "ðˈæt");
        assert_eq!(lexicon(true).with_ed("wˈAt").unwrap(), "wˈAtɪd");
    }

    #[test]
    fn numbers_and_money_are_read() {
        for (text, currency, want) in [
            ("-23", None, "mˈInəs twˈɛnti θɹˈi"),
            ("2.5", None, "tˈu pYnt fˈIv"),
            ("$", None, ""),
            ("2.25", Some("$"), "tˈu dˈɑləɹz ænd twˈɛnti fˈIv sˈɛnts"),
            ("202", None, "tˈu hˈʌndɹəd tˈu"),
        ] {
            assert_eq!(
                say(text, "CD", currency).unwrap_or_default(),
                want,
                "{text}"
            );
        }
    }

    #[test]
    fn stress_is_moved() {
        assert_eq!(stressed("kæt", Some(0.0)), "kˌæt");
        assert_eq!(stressed("kˈæt", Some(-0.5)), "kˌæt");
        assert_eq!(stressed("kˈæt", Some(-2.0)), "kæt");
        assert_eq!(stressed("kˌæt", Some(1.0)), "kˈæt");
        assert_eq!(stressed("kæt", Some(2.0)), "kˈæt");
        assert_eq!(stressed("ks", Some(2.0)), "ks");
    }
}
