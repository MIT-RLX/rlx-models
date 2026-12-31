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

//! One word: a CMUdict pronunciation as phones of the inventory.
//!
//! CMUdict writes a broad transcription (39 phonemes, stress digits on the vowels); the voice
//! was trained on a narrower one with flaps, reduced vowels and r-coloured vowels. Many of the
//! rules depend on how a vowel is written, so they use the letters aligned to each phoneme.

use super::align::base;
use super::symbols::{Phone, Phones, is_vowel, phone};

const CONSONANTS: [(&str, &str); 24] = [
    ("B", "b"),
    ("CH", "tʃ"),
    ("D", "d"),
    ("DH", "ð"),
    ("F", "f"),
    ("G", "ɡ"),
    ("HH", "h"),
    ("JH", "dʒ"),
    ("K", "k"),
    ("L", "l"),
    ("M", "m"),
    ("N", "n"),
    ("NG", "ŋ"),
    ("P", "p"),
    ("R", "ɹ"),
    ("S", "s"),
    ("SH", "ʃ"),
    ("T", "t"),
    ("TH", "θ"),
    ("V", "v"),
    ("W", "w"),
    ("Y", "j"),
    ("Z", "z"),
    ("ZH", "ʒ"),
];
const FULL_VOWELS: [(&str, &str); 15] = [
    ("AA", "ɑː"),
    ("AE", "æ"),
    ("AH", "ʌ"),
    ("AO", "ɔː"),
    ("AW", "aʊ"),
    ("AY", "aɪ"),
    ("EH", "ɛ"),
    ("ER", "ɜː"),
    ("EY", "eɪ"),
    ("IH", "ɪ"),
    ("IY", "iː"),
    ("OW", "oʊ"),
    ("OY", "ɔɪ"),
    ("UH", "ʊ"),
    ("UW", "uː"),
];

fn consonant(name: &str) -> Option<&'static str> {
    CONSONANTS.iter().find(|(n, _)| *n == name).map(|c| c.1)
}

fn full_vowel(name: &str) -> Option<&'static str> {
    FULL_VOWELS.iter().find(|(n, _)| *n == name).map(|c| c.1)
}

/// Whether every symbol is CMUdict notation, vowels with their stress digit.
pub fn is_arpabet(symbols: &[String]) -> bool {
    let known = |s: &String| {
        consonant(s).is_some()
            || s.ends_with(['0', '1', '2'])
                && s.is_char_boundary(s.len() - 1)
                && full_vowel(&s[..s.len() - 1]).is_some()
    };
    !symbols.is_empty() && symbols.iter().all(known)
}

fn vowel_letter(c: char) -> bool {
    "aeiouy".contains(c)
}

fn starts(text: &str, any: &[&str]) -> bool {
    any.iter().any(|p| text.starts_with(p))
}

/// The aligned pronunciation of one word and the questions the rules ask of it.
struct Word<'a> {
    word: &'a str,
    bases: Vec<&'a str>,
    stress: Vec<Option<u8>>,
    aligned: bool,
    runs: Vec<&'a str>,
    starts: Vec<usize>,
}

impl<'a> Word<'a> {
    fn new(word: &'a str, arpabet: &'a [String], runs: Option<&'a [String]>) -> Self {
        let written: Vec<&str> = match runs {
            Some(runs) => runs.iter().map(String::as_str).collect(),
            None => vec![""; arpabet.len()],
        };
        let mut starts = vec![];
        let mut position = 0;
        for run in &written {
            starts.push(position);
            position += run.len();
        }
        let stress = |s: &String| {
            s.bytes()
                .last()
                .filter(u8::is_ascii_digit)
                .map(|d| d - b'0')
        };
        Self {
            word,
            bases: arpabet.iter().map(|s| base(s)).collect(),
            stress: arpabet.iter().map(stress).collect(),
            aligned: runs.is_some(),
            runs: written,
            starts,
        }
    }

    fn count(&self) -> usize {
        self.bases.len()
    }

    /// Phoneme `i + offset`, empty outside the word.
    fn at(&self, i: usize, offset: isize) -> &'a str {
        let place = i.checked_add_signed(offset);
        place
            .and_then(|p| self.bases.get(p))
            .copied()
            .unwrap_or_default()
    }

    fn vowel(&self, i: usize) -> bool {
        self.bases.get(i).is_some_and(|b| full_vowel(b).is_some())
    }

    fn unstressed(&self, i: usize) -> bool {
        self.vowel(i) && self.stress[i].unwrap_or(0) == 0
    }

    fn stressed(&self, i: usize) -> bool {
        self.vowel(i) && !self.unstressed(i)
    }

    /// Vowel letters of segment `i`.
    fn letters(&self, i: usize) -> String {
        self.runs[i].chars().filter(|&c| vowel_letter(c)).collect()
    }

    fn before(&self, i: usize) -> &'a str {
        if self.aligned {
            &self.word[..self.starts[i]]
        } else {
            ""
        }
    }

    fn after(&self, i: usize) -> &'a str {
        if self.aligned {
            &self.word[self.starts[i] + self.runs[i].len()..]
        } else {
            ""
        }
    }

    /// Whether exactly `symbols` follow segment `i` to the end of the word.
    fn ends_with(&self, i: usize, symbols: &[&str]) -> bool {
        self.bases[i + 1..] == *symbols
    }

    fn first_vowel(&self, i: usize) -> bool {
        (0..i).all(|j| !self.vowel(j))
    }

    /// Stress of the next vowel, 0 when there is none.
    fn next_stress(&self, i: usize) -> u8 {
        let next = (i + 1..self.count()).find(|&j| self.vowel(j));
        next.and_then(|j| self.stress[j]).unwrap_or(0)
    }

    /// Segment `i` is the "e" of an unstressed be-, de-, re- or pre-.
    fn weak_prefix(&self, i: usize) -> bool {
        self.aligned
            && self.first_vowel(i)
            && self.letters(i) == "e"
            && starts(self.word, &["be", "de", "re", "pre"])
            && matches!(self.before(i), "b" | "d" | "r" | "pr")
    }
}

/// AO + R: "oː" for more, four, door, port and story, "ɔː" for for, short and war.
fn north_or_force(w: &Word, i: usize, before_vowel: bool) -> &'static str {
    if !w.aligned {
        return "ɔː";
    }
    let spelled = w.letters(i);
    if matches!(spelled.as_str(), "oa" | "oo" | "ou") {
        return "oː";
    }
    if spelled != "o" {
        return "ɔː";
    }
    let run = w.runs[i];
    let from = run.find('o').map_or(0, |o| o + 1);
    let tail = format!("{}{}", &run[from..], w.after(i));
    let rest = tail.get(1..).unwrap_or_default();
    let close = if before_vowel {
        // story, flora, memorial, boring, storage; but horror, torrent
        matches!(rest, "y" | "ies" | "ied" | "a" | "as" | "ah" | "er" | "ers")
            || starts(rest, &["ia", "io", "iu", "ing", "age"])
    } else {
        // Wells's FORCE words written "or" before a consonant
        const FORCE: [&str; 10] = [
            "forc", "ford", "sword", "worn", "torn", "sworn", "borne", "shorn", "pork", "divorc",
        ];
        rest.starts_with('e')
            || w.before(i).ends_with('p') && rest.starts_with('t')
            || FORCE.iter().any(|s| w.word.contains(s))
    };
    if close { "oː" } else { "ɔː" }
}

/// A reduced vowel written "i".
fn weak_i(w: &Word, i: usize) -> &'static str {
    let (nxt, nxt2) = (w.at(i, 1), w.at(i, 2));
    if nxt == "F" && nxt2 == "AH" && w.at(i, 3) == "L" {
        return "i"; // beautiful
    }
    let barred = nxt == "T" && nxt2 == "IY"
        || nxt == "B" && matches!(nxt2, "AH" | "L")
        || nxt == "F" && nxt2 == "AY"
        || nxt == "T"
            && w.ends_with(i, &["T"])
            && matches!(w.at(i, -1), "R" | "ER")
            && w.word.ends_with("ite");
    if barred { "ᵻ" } else { "ɪ" }
}

/// A reduced vowel written "e" outside a weak prefix.
fn weak_e(w: &Word, i: usize) -> &'static str {
    let (nxt, prev) = (w.at(i, 1), w.at(i, -1));
    if w.ends_with(i, &["T"]) || w.ends_with(i, &["T", "S"]) {
        return match prev {
            "L" => "ə", // bracelet
            "R" => "ᵻ", // secret
            _ => "ɪ",   // pocket
        };
    }
    if w.ends_with(i, &["S", "T"]) || w.ends_with(i, &["S", "T", "L", "IY"]) || nxt == "JH" {
        return "ɪ"; // nearest, honestly, college
    }
    if nxt == "K" && w.at(i, 2) == "T" {
        return "ɛ"; // perfect
    }
    if w.ends_with(i, &["D"]) {
        return "ɪ"; // naked
    }
    "ə"
}

/// The vowel of "-ed" after t or d and of "-es" after a sibilant.
fn inflection(w: &Word, i: usize) -> bool {
    if i + 1 >= w.count() || w.aligned && !w.runs[i].contains('e') && !w.runs[i + 1].contains('e') {
        return false;
    }
    let prev = w.at(i, -1);
    matches!(prev, "T" | "D") && (w.ends_with(i, &["D"]) || w.ends_with(i, &["D", "L", "IY"]))
        || matches!(prev, "S" | "Z" | "SH" | "ZH" | "CH" | "JH") && w.ends_with(i, &["Z"])
}

/// An unstressed first vowel right before the stressed syllable.
fn first_syllable(w: &Word, i: usize) -> Option<&'static str> {
    if !w.aligned || !w.first_vowel(i) || w.next_stress(i) == 0 {
        return None;
    }
    let word = w.word;
    let letter = |k: usize| word.as_bytes().get(k).map(|&b| b as char);
    if i == 0 && word.starts_with('e') {
        if word.starts_with("ex") {
            return Some("ɛ");
        }
        let closed = letter(1).is_some_and(|c| "nms".contains(c))
            && letter(2).is_some_and(|c| !vowel_letter(c) && Some(c) != letter(1));
        return Some(if closed { "ɛ" } else { "ɪ" }); // enjoy; eleven
    }
    if w.weak_prefix(i) {
        let plain = word.starts_with("pre")
            || word.starts_with("be") && letter(2).is_some_and(|c| "cg".contains(c));
        return Some(if plain { "ɪ" } else { "ᵻ" }); // prevent, because; before
    }
    let divide = w.letters(i) == "i"
        && word.starts_with("di")
        && letter(2).is_some_and(|c| !vowel_letter(c) && c != 's')
        && letter(3).is_some_and(vowel_letter);
    divide.then_some("ᵻ")
}

/// Quality of an unstressed AH or IH.
fn reduced(w: &Word, i: usize) -> &'static str {
    const PREFIXES: [&str; 8] = ["dis", "mis", "un", "in", "re", "non", "over", "pre"];
    let (name, spelled) = (w.bases[i], w.letters(i));
    let (nxt, prev) = (w.at(i, 1), w.at(i, -1));
    if name == "IH" && nxt == "NG" {
        return "ɪ";
    }
    if inflection(w, i) {
        return "ᵻ";
    }
    if name == "AH" {
        if prev == "Y" && (w.runs[i - 1].contains('u') || w.runs[i].contains('u')) {
            return "ʊ"; // popular
        }
        if i == 0 && w.word.starts_with('a') {
            return "ɐ"; // about
        }
        if i == 0 && nxt == "N" && w.word.starts_with("un") {
            return "ʌ"; // until
        }
        if spelled == "a" && PREFIXES.contains(&w.before(i)) && w.runs[i].starts_with('a') {
            return "ɐ"; // disappoint
        }
    }
    if let Some(prefix) = first_syllable(w, i) {
        return prefix;
    }
    if spelled == "e"
        && matches!(nxt, "K" | "G")
        && w.runs[i + 1].starts_with('x')
        && w.next_stress(i) > 0
    {
        return "ɛ"; // unexpected
    }
    match spelled.as_str() {
        "i" | "ai" | "ui" | "y" => return weak_i(w, i),
        "e" => return weak_e(w, i),
        "a" => {
            let front = nxt == "JH"
                || nxt == "N" && w.at(i, 2) == "JH" // orange
                || w.ends_with(i, &["S"]) && w.word.ends_with("ace") // palace
                || name == "IH" && !w.ends_with(i, &["T"]); // character; but private
            return if front { "ɪ" } else { "ə" };
        }
        _ => {}
    }
    if name == "AH" && w.ends_with(i, &["M"]) && w.word.ends_with("ome") {
        return "ʌ"; // handsome
    }
    if name == "IH" && !matches!(spelled.as_str(), "o" | "u" | "ou") {
        "ɪ"
    } else {
        "ə"
    }
}

fn unstressed_iy(w: &Word, i: usize) -> Phone {
    if i + 1 == w.count() || w.ends_with(i, &["Z"]) || w.ends_with(i, &["D"]) {
        return ("i", 0); // happy, stories
    }
    if w.vowel(i + 1) {
        let carrying = w.at(i, 1) == "IH" && w.at(i, 2) == "NG";
        return (if carrying { "i" } else { "ɪ" }, 0);
    }
    if w.weak_prefix(i) {
        return if w.next_stress(i) == 1 {
            ("ᵻ", 0) // remind
        } else {
            ("iː", 2) // reconsider
        };
    }
    ("ɪ", 0)
}

/// Citation form of `word`. `arpabet` is known to be CMUdict notation and `runs` holds the
/// letters aligned to each symbol, if any.
pub fn convert(word: &str, arpabet: &[String], runs: Option<&[String]>) -> Phones {
    const IRE_ENDINGS: [&str; 8] = ["ing", "ings", "ingly", "able", "y", "er", "ers", "est"];
    let w = Word::new(word, arpabet, runs);
    let mut out: Phones = vec![];
    let mut i = 0;
    while i < w.count() {
        let (name, stress) = (w.bases[i], w.stress[i].unwrap_or(0));
        let nxt = w.at(i, 1);
        if let Some(plain) = consonant(name) {
            if name == "Y"
                && nxt == "AH"
                && w.unstressed(i + 1)
                && matches!(w.at(i, -1), "N" | "L")
                && w.at(i, 2) != "L"
                && (!w.aligned || w.runs[i].contains('i') || w.runs[i + 1].contains('i'))
            {
                out.push(("iə", 0)); // opinion
                i += 2;
                continue;
            }
            out.push((plain, 0));
            i += 1;
            continue;
        }
        let before_vowel = w.vowel(i + 2); // meaningful only when the next segment is R
        let has_u = |i: usize| w.runs[i].contains('u') || w.runs[i + 1].contains('u');
        if name == "ER" {
            out.push((if stress > 0 { "ɜː" } else { "ɚ" }, stress));
            if nxt == "R" {
                i += 1;
            }
            if w.vowel(i + 1) {
                out.push(("ɹ", 0)); // around
            }
        } else if nxt == "R" && name == "AW" {
            out.extend([("aʊ", stress), ("ɚ", 0)]); // hour
            if before_vowel {
                out.push(("ɹ", 0));
            }
            i += 1;
        } else if nxt == "R"
            && matches!(name, "AA" | "AO" | "IH" | "IY" | "EH" | "UH" | "UW" | "AY")
        {
            let (quality, single) = match name {
                "AA" => ("ɑː", "ɑːɹ"),
                "AO" => match north_or_force(&w, i, before_vowel) {
                    "oː" => ("oː", "oːɹ"),
                    _ => ("ɔː", "ɔːɹ"),
                },
                "IH" | "IY" => {
                    let long = stress > 0 && matches!(w.letters(i).as_str(), "e" | "eo");
                    (if long { "iə" } else { "ɪ" }, "ɪɹ") // zero; spirit
                }
                "EH" => {
                    let next = w.runs[i + 1];
                    let doubled = format!("{next}{}", w.after(i + 1)).starts_with("rr")
                        || w.runs[i].ends_with('r') && next.starts_with('r');
                    let marry = w.letters(i) == "a" && doubled;
                    (if marry { "æ" } else { "ɛ" }, "ɛɹ")
                }
                "UH" | "UW" => ("ʊɹ", "ʊɹ"),
                _ => {
                    let hiring = !w.aligned || IRE_ENDINGS.contains(&w.after(i + 1));
                    (if hiring { "aɪɚ" } else { "aɪ" }, "aɪɚ")
                }
            };
            if before_vowel {
                out.extend([(quality, stress), ("ɹ", 0)]);
            } else {
                out.push((single, stress));
            }
            i += 1;
        } else if name == "AY" && nxt == "ER" && w.unstressed(i + 1) {
            if w.runs[i + 1] == "er" && w.runs[i] != "i" {
                out.push(("aɪ", stress)); // higher, buyer: a word plus "-er"
            } else {
                out.push(("aɪɚ", stress)); // fire
                i += 1;
                if w.vowel(i + 1) {
                    out.push(("ɹ", 0));
                }
            }
        } else if name == "AY" && nxt == "AH" && w.unstressed(i + 1) {
            out.push(("aɪə", stress)); // quiet
            i += 1;
        } else if name == "IY" && nxt == "AH" && w.unstressed(i + 1) && !w.weak_prefix(i) {
            let after = w.at(i, 2);
            if stress != 1
                && (matches!(after, "L" | "D" | "T") || after == "N" && w.at(i, 3) == "S")
            {
                out.push(("ɪ", 0)); // material
            } else {
                out.push(("iə", stress)); // idea
                i += 1;
            }
        } else if stress == 0
            && name == "AH"
            && nxt == "N"
            && w.at(i, -1) == "T"
            && w.at(i, 2) != "T"
            && matches!(out[..], [.., (v, s), ("t", _)] if is_vowel(v) && s > 0)
        {
            let last = out.len() - 1;
            out[last].0 = "ʔ"; // button
            out.push(("n̩", 0));
            i += 1;
        } else if stress == 0
            && name == "AH"
            && nxt == "W"
            && w.at(i, 2) == "AH"
            && w.unstressed(i + 2)
            && has_u(i)
        {
            out.push(("uː", 0)); // usual
            i += 1;
        } else if stress == 0 && name == "AH" && nxt == "L" && i > 0 && !w.stressed(i + 2) {
            if w.letters(i) == "i" && w.vowel(i + 2) {
                out.push(("ɪ", 0)); // family
            } else if w.at(i, -1) == "Y" && has_u(i - 1) {
                out.push(("ʊ", 0)); // popular
            } else {
                out.push(("əl", 0)); // little
                i += 1;
            }
        } else if stress == 0 && matches!(name, "AH" | "IH") {
            out.push((reduced(&w, i), 0));
        } else if name == "IY" && (stress == 0 || stress == 2 && nxt.is_empty()) {
            out.push(unstressed_iy(&w, i));
        } else if stress == 0
            && name == "AE"
            && i == 0
            && starts(w.word, &["ad", "acc"])
            && matches!(nxt, "D" | "K")
        {
            out.push(("ɐ", 0)); // advice
        } else if matches!(name, "AA" | "AO")
            && w.letters(i) == "a"
            && (w.before(i).ends_with('w') || w.before(i).ends_with("qu"))
            && nxt == "N"
            || name == "AO" && w.letters(i) == "o"
        {
            out.push(("ɔ", stress)); // want; long
        } else if let Some(vowel) = full_vowel(name) {
            out.push((vowel, stress));
        }
        i += 1;
    }
    flap(&mut out);
    for k in 1..out.len() {
        if out[k - 1].0 == "n" && matches!(out[k].0, "k" | "ɡ") {
            out[k - 1].0 = "ŋ"; // income
        }
    }
    settle_stress(&mut out);
    debug_assert!(out.iter().all(|p| phone(p.0).is_some()));
    out
}

/// t between a vowel (or r) and an unstressed vowel: water, city, party.
fn flap(out: &mut [Phone]) {
    let count = out.len();
    for k in 1..count.saturating_sub(1) {
        let (before, (after, stress)) = (out[k - 1].0, out[k + 1]);
        if out[k].0 != "t"
            || !is_vowel(before) && before != "ɹ"
            || matches!(before, "n̩" | "əl")
            || !is_vowel(after)
            || after == "n̩"
        {
            continue;
        }
        // a final "o" is weak whatever stress digit CMUdict gives it: potato
        let ends = k + 2 == count || k + 3 == count && out[k + 2].0 == "z";
        let skeleton = matches!(after, "ə" | "ɚ") && k + 2 < count && out[k + 2].0 == "n";
        if stress > 0 && !(after == "oʊ" && ends) || skeleton {
            continue;
        }
        out[k].0 = "ɾ";
    }
}

/// One primary stress a word, and no secondary stress next to it.
pub fn settle_stress(out: &mut [Phone]) {
    let vowels: Vec<usize> = (0..out.len()).filter(|&k| is_vowel(out[k].0)).collect();
    let primaries: Vec<usize> = vowels.iter().copied().filter(|&k| out[k].1 == 1).collect();
    for &k in primaries.iter().rev().skip(1) {
        out[k].1 = 2;
    }
    for (place, &k) in vowels.iter().enumerate() {
        let primary = |p: Option<usize>| {
            p.and_then(|p| vowels.get(p))
                .is_some_and(|&n| out[n].1 == 1)
        };
        if out[k].1 == 2 && (primary(place.checked_sub(1)) || primary(Some(place + 1))) {
            out[k].1 = 0;
        }
    }
}
