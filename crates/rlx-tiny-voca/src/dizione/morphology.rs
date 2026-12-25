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

//! Words the dictionary lacks but can be built from words it has: regular endings, a few
//! prefixes, compounds of two dictionary words and British spellings.

use super::sentence::split_r;
use super::symbols::{Phone, Phones, is_vowel};
use crate::pattern::rx;

/// Endings that leave the stem's stress alone.
const ENDINGS: [(&str, &[Phone]); 21] = [
    ("fully", &[("f", 0), ("əl", 0), ("i", 0)]),
    (
        "lessly",
        &[("l", 0), ("ə", 0), ("s", 0), ("l", 0), ("i", 0)],
    ),
    ("ness", &[("n", 0), ("ə", 0), ("s", 0)]),
    ("less", &[("l", 0), ("ə", 0), ("s", 0)]),
    ("ments", &[("m", 0), ("ə", 0), ("n", 0), ("t", 0), ("s", 0)]),
    ("ment", &[("m", 0), ("ə", 0), ("n", 0), ("t", 0)]),
    ("ful", &[("f", 0), ("əl", 0)]),
    ("ship", &[("ʃ", 0), ("ɪ", 2), ("p", 0)]),
    ("hood", &[("h", 0), ("ʊ", 2), ("d", 0)]),
    ("like", &[("l", 0), ("aɪ", 2), ("k", 0)]),
    ("dom", &[("d", 0), ("ə", 0), ("m", 0)]),
    ("ish", &[("ɪ", 0), ("ʃ", 0)]),
    ("able", &[("ə", 0), ("b", 0), ("əl", 0)]),
    ("ism", &[("ɪ", 0), ("z", 0), ("ə", 0), ("m", 0)]),
    ("ist", &[("ɪ", 0), ("s", 0), ("t", 0)]),
    ("wards", &[("w", 0), ("ɚ", 0), ("d", 0), ("z", 0)]),
    ("ward", &[("w", 0), ("ɚ", 0), ("d", 0)]),
    ("age", &[("ɪ", 0), ("dʒ", 0)]),
    ("ers", &[("ɚ", 0), ("z", 0)]),
    ("er", &[("ɚ", 0)]),
    ("est", &[("ɪ", 0), ("s", 0), ("t", 0)]),
];
/// Tried after the others, and only after a consonant.
const FINAL_Y: (&str, &[Phone]) = ("y", &[("i", 0)]);
/// Prefix, its form before a stem stressed on the first syllable, its form otherwise.
type Prefix = (&'static str, &'static [Phone], &'static [Phone]);
const PREFIXES: [Prefix; 12] = [
    ("under", UNDER, UNDER),
    ("over", OVER, OVER),
    ("anti", ANTI, ANTI),
    ("semi", SEMI, SEMI),
    ("non", NON, NON),
    ("out", OUT, OUT),
    (
        "dis",
        &[("d", 0), ("ɪ", 0), ("s", 0)],
        &[("d", 0), ("ɪ", 2), ("s", 0)],
    ),
    (
        "mis",
        &[("m", 0), ("ɪ", 0), ("s", 0)],
        &[("m", 0), ("ɪ", 2), ("s", 0)],
    ),
    ("un", &[("ʌ", 0), ("n", 0)], &[("ʌ", 2), ("n", 0)]),
    ("in", &[("ɪ", 0), ("n", 0)], &[("ɪ", 2), ("n", 0)]),
    ("re", &[("ɹ", 0), ("ᵻ", 0)], &[("ɹ", 0), ("iː", 2)]),
    ("pre", PRE, PRE),
];
const UNDER: &[Phone] = &[("ʌ", 2), ("n", 0), ("d", 0), ("ɚ", 0)];
const OVER: &[Phone] = &[("oʊ", 2), ("v", 0), ("ɚ", 0)];
const ANTI: &[Phone] = &[("æ", 2), ("n", 0), ("t", 0), ("i", 0)];
const SEMI: &[Phone] = &[("s", 0), ("ɛ", 2), ("m", 0), ("i", 0)];
const NON: &[Phone] = &[("n", 0), ("ɑː", 2), ("n", 0)];
const OUT: &[Phone] = &[("aʊ", 2), ("t", 0)];
const PRE: &[Phone] = &[("p", 0), ("ɹ", 0), ("iː", 2)];
const BRITISH: [(&str, &str); 21] = [
    ("isation", "ization"),
    ("ising", "izing"),
    ("ised", "ized"),
    ("ises", "izes"),
    ("ise", "ize"),
    ("yse", "yze"),
    ("our", "or"),
    ("ourable", "orable"),
    ("ours", "ors"),
    ("oured", "ored"),
    ("ouring", "oring"),
    ("tre", "ter"),
    ("tres", "ters"),
    ("bre", "ber"),
    ("ence", "ense"),
    ("ogue", "og"),
    ("mme", "m"),
    ("lled", "led"),
    ("lling", "ling"),
    ("ller", "ler"),
    ("oul", "ol"),
];
const BRITISH_LAST: [(&str, &str); 2] = [("ae", "e"), ("enqui", "inqui")];

fn consonant_letter(c: char) -> bool {
    "bcdfghjklmnpqrstvwxz".contains(c)
}

/// Stem and ending, adjusted at the seam.
fn join(stem: &[Phone], ending: &[Phone]) -> Phones {
    let mut out = stem.to_vec();
    let (Some(&(last, stress)), Some(&(first, first_stress))) = (stem.last(), ending.first())
    else {
        out.extend(ending);
        return out;
    };
    let end = out.len() - 1;
    if is_vowel(first) {
        if let Some(vowel) = split_r(last).filter(|_| last != "ʊɹ") {
            out[end] = (vowel, stress); // star + ing
            out.push(("ɹ", 0));
        } else if matches!(last, "ɚ" | "ɜː" | "aɪɚ" | "ʊɹ") {
            out.push(("ɹ", 0)); // wander + ing
        } else if last == "t"
            && end > 0
            && (is_vowel(out[end - 1].0) || out[end - 1].0 == "ɹ")
            && first_stress == 0
            && !(first == "ə" && ending.get(1).is_some_and(|p| p.0 == "n"))
        {
            out[end] = ("ɾ", 0); // wait + ed
        } else if last == "i" {
            out[end].0 = if first == "ɪ" { "i" } else { "ɪ" }; // carry + ing; stormy + er
        }
    } else if last == "i" && matches!(first, "n" | "l" | "f" | "m") {
        out[end].0 = "ɪ"; // happy + ness
    } else if last == "n" && matches!(first, "k" | "ɡ") {
        out[end] = ("ŋ", 0);
    }
    out.extend(ending);
    out
}

fn last(stem: &[Phone]) -> &'static str {
    stem.last().map_or("", |p| p.0)
}

fn voiceless(phone: &str) -> bool {
    matches!(phone, "p" | "t" | "k" | "f" | "θ" | "ʔ")
}

pub fn plural(stem: &[Phone]) -> Phones {
    match last(stem) {
        "s" | "z" | "ʃ" | "ʒ" | "tʃ" | "dʒ" => join(stem, &[("ᵻ", 0), ("z", 0)]),
        p if voiceless(p) => join(stem, &[("s", 0)]),
        _ => join(stem, &[("z", 0)]),
    }
}

fn past(stem: &[Phone]) -> Phones {
    match last(stem) {
        "t" | "d" | "ɾ" => join(stem, &[("ᵻ", 0), ("d", 0)]),
        "s" | "ʃ" | "tʃ" => join(stem, &[("t", 0)]),
        p if voiceless(p) => join(stem, &[("t", 0)]),
        _ => join(stem, &[("d", 0)]),
    }
}

fn adverb(stem: &[Phone]) -> Phones {
    match last(stem) {
        "əl" | "l" => join(stem, &[("i", 0)]),
        _ => join(stem, &[("l", 0), ("i", 0)]),
    }
}

/// Spellings the stem may have had before an ending that starts with a vowel.
fn stems(body: &str) -> Vec<String> {
    let mut out = vec![body.to_string()];
    let mut letters = body.chars().rev();
    let (end, before) = (letters.next(), letters.next());
    if body.len() > 2 && end == before && end.is_some_and(consonant_letter) {
        out.push(body[..body.len() - 1].to_string()); // stopp-ed
    }
    if end.is_some_and(|c| consonant_letter(c) || c == 'u') {
        // a short vowel before a single consonant would have doubled it, so "hoped" is "hope"
        let chars: Vec<char> = body.chars().collect();
        let single = rx!(r"(?:^|[^aeiou])[aeiou](?:[bcdfgklmnprstvz]|th)$").is_in(&chars);
        let place = if single { 0 } else { out.len() };
        out.insert(place, format!("{body}e"));
    }
    if body.len() > 2 && body.ends_with('i') {
        out.push(format!("{}y", &body[..body.len() - 1])); // stormi-er
    }
    out
}

/// Two words said as one: the second keeps only a lesser stress.
pub fn compound(first: &[Phone], second: &[Phone]) -> Phones {
    let second: Phones = second
        .iter()
        .map(|&(p, stress)| (p, if stress == 1 { 2 } else { stress }))
        .collect();
    join(first, &second)
}

/// Where the stems come from.
pub struct Lookup<'a> {
    /// Pronunciation of a dictionary word.
    pub known: &'a dyn Fn(&str) -> Option<Phones>,
    /// The same for a word that may be half of a compound.
    pub part: &'a dyn Fn(&str) -> Option<Phones>,
}

impl Lookup<'_> {
    fn stem(&self, spelling: &str, depth: usize) -> Option<Phones> {
        if spelling.len() < 2 {
            return None;
        }
        (self.known)(spelling).or_else(|| {
            (depth < 2)
                .then(|| self.derive(spelling, depth + 1))
                .flatten()
        })
    }

    /// Pronunciation of `word` (ASCII) from a shorter dictionary word.
    pub fn derive(&self, word: &str, depth: usize) -> Option<Phones> {
        let first = |stems: &[String]| stems.iter().find_map(|s| self.stem(s, depth));
        let one = |stem: String| first(&[stem]);
        let size = word.len();
        // the word without its last n letters
        let cut = |n: usize| &word[..size - n];
        if word.ends_with("'s") {
            return one(cut(2).into()).map(|f| plural(&f));
        }
        if word.ends_with("s'") {
            return one(cut(1).into());
        }
        let mut found = None;
        if word.ends_with("ies") && size > 4 {
            found = one(format!("{}y", cut(3))).map(|f| plural(&f));
        }
        if found.is_none() && word.ends_with("ves") && size > 4 {
            let stem = first(&[format!("{}f", cut(3)), format!("{}fe", cut(3))]);
            found = stem.filter(|f| last(f) == "f").map(|mut f| {
                f.pop();
                f.push(("v", 0));
                join(&f, &[("z", 0)])
            });
        }
        if found.is_none()
            && word.ends_with("es")
            && size > 3
            && cut(2).ends_with(['s', 'x', 'z', 'h'])
        {
            found = one(cut(2).into()).map(|f| plural(&f));
        }
        if found.is_none()
            && word.ends_with('s')
            && size > 3
            && !["ss", "us", "is"].iter().any(|e| word.ends_with(e))
        {
            found = one(cut(1).into()).map(|f| plural(&f));
        }
        if found.is_none() && word.ends_with("ied") && size > 4 {
            found = one(format!("{}y", cut(3))).map(|f| past(&f));
        }
        if found.is_none() && word.ends_with("ed") && size > 3 {
            found = first(&stems(cut(2))).map(|f| past(&f));
        }
        if found.is_none() && word.ends_with("ing") && size > 4 {
            found = first(&stems(cut(3))).map(|f| join(&f, &[("ɪ", 0), ("ŋ", 0)]));
        }
        if found.is_none() && word.ends_with("ily") && size > 4 {
            found = one(format!("{}y", cut(3))).map(|f| adverb(&f));
        }
        if found.is_none() && word.ends_with("ly") && size > 3 {
            let mut stems = vec![cut(2).to_string()];
            if word.ends_with("bly") || word.ends_with("ply") {
                stems.extend([format!("{}le", cut(2)), format!("{}e", cut(1))]);
            }
            found = first(&stems).map(|f| adverb(&f));
        }
        found
            .or_else(|| self.with_ending(word, depth))
            .or_else(|| self.with_prefix(word, depth))
            .or_else(|| {
                let spellings = BRITISH.iter().chain(&BRITISH_LAST);
                let mut there = spellings.filter(|(old, _)| word.contains(old));
                there.find_map(|(old, new)| self.stem(&word.replacen(old, new, 1), depth))
            })
            .or_else(|| (depth == 0).then(|| self.halves(word)).flatten())
    }

    fn with_ending(&self, word: &str, depth: usize) -> Option<Phones> {
        ENDINGS
            .iter()
            .chain([&FINAL_Y])
            .find_map(|(spelling, phones)| {
                let body = word.strip_suffix(spelling).filter(|b| b.len() > 2)?;
                if *spelling == "y" && !body.ends_with(consonant_letter) {
                    return None; // "copay" is not "copa" + y
                }
                let candidates = if is_vowel(phones[0].0) {
                    stems(body)
                } else if let Some(start) = body.strip_suffix('i') {
                    vec![format!("{start}y"), body.to_string()]
                } else {
                    vec![body.to_string()]
                };
                let stem = candidates.iter().find_map(|s| self.stem(s, depth))?;
                Some(join(&stem, phones))
            })
    }

    fn with_prefix(&self, word: &str, depth: usize) -> Option<Phones> {
        PREFIXES.iter().find_map(|(spelling, plain, stressed)| {
            let rest = word.strip_prefix(spelling).filter(|r| r.len() > 2)?;
            let stem = self.stem(rest, depth)?;
            let vowel = stem.iter().find(|p| is_vowel(p.0));
            let head = if vowel.is_some_and(|v| v.1 == 1) {
                plain
            } else {
                stressed
            };
            Some(join(head, &stem))
        })
    }

    /// Two dictionary words of four letters or more; shorter halves turn up by chance.
    fn halves(&self, word: &str) -> Option<Phones> {
        let mut best: Option<(usize, Phones, Phones)> = None;
        for cut in 4..word.len().saturating_sub(3) {
            let (Some(left), Some(right)) = ((self.part)(&word[..cut]), (self.part)(&word[cut..]))
            else {
                continue;
            };
            let score = cut.min(word.len() - cut);
            if best.as_ref().is_none_or(|b| score > b.0) {
                best = Some((score, left, right));
            }
        }
        best.map(|(_, left, right)| compound(&left, &right))
    }
}
