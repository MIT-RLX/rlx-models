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

//! What a word's pronunciation owes to its neighbours: sentence stress, "the" and "to" before
//! a vowel, the linking r, the flap at the end of "it" and "at".

use super::symbols::{Phone, Phones, is_vowel};
use super::tables::Class;

/// A word (or a group of function words) of a clause.
#[derive(Clone, Debug)]
pub struct Unit {
    /// Spelling in lower case.
    pub word: String,
    pub phones: Phones,
    pub class: Class,
    /// Form to use when the word is promoted.
    pub last: Option<Phones>,
    /// No word boundary before this unit.
    pub attach: bool,
}

/// An r-coloured vowel as the plain vowel before a linking r.
pub fn split_r(phone: &str) -> Option<&'static str> {
    Some(match phone {
        "ɑːɹ" => "ɑː",
        "ɔːɹ" => "ɔː",
        "oːɹ" => "oː",
        "ɪɹ" => "ɪ",
        "ɛɹ" => "ɛ",
        "ʊɹ" => "ʊ",
        _ => return None,
    })
}

fn unstress(phones: &[Phone]) -> Phones {
    phones.iter().map(|&(p, _)| (p, 0)).collect()
}

/// A primary stress for the word: on its marked vowel, else on the first vowel.
pub fn promote(phones: &[Phone]) -> Phones {
    let mut out = phones.to_vec();
    if !out.iter().any(|p| p.1 == 1) {
        let marked = out.iter().rposition(|p| p.1 == 2);
        if let Some(i) = marked.or_else(|| out.iter().position(|p| is_vowel(p.0))) {
            out[i].1 = 1;
        }
    }
    out
}

/// Resolve the stress class of every unit of a clause, right to left.
pub fn stress_clause(units: &mut [Unit]) {
    let count = units.len();
    let mut follows = false;
    for (index, unit) in units.iter_mut().enumerate().rev() {
        let is_last = index + 1 == count;
        let promoted = || unit.last.clone().unwrap_or_else(|| promote(&unit.phones));
        let written = || unit.phones.clone();
        let phones = match unit.class {
            Class::Unstressed => unstress(&unit.phones),
            Class::StressedLast if is_last => promoted(),
            Class::StressedLast => unstress(&unit.phones),
            Class::StressedIfNoneFollows if follows => unstress(&unit.phones),
            Class::StressedIfNoneFollows => promoted(),
            Class::Secondary | Class::SecondaryFirst if !follows => promoted(),
            Class::SecondaryFirst if index > 0 => unstress(&unit.phones),
            Class::PrimaryLast if is_last => promoted(),
            _ => written(),
        };
        unit.phones = phones;
        follows |= unit.phones.iter().any(|p| p.1 == 1);
    }
    // a clause is never without any stress
    if !units.iter().flat_map(|u| &u.phones).any(|p| p.1 > 0) {
        let mut voiced = units.iter_mut().rev();
        if let Some(unit) = voiced.find(|u| u.phones.iter().any(|p| is_vowel(p.0))) {
            unit.phones = promote(&unit.phones);
        }
    }
}

/// Fit the end of each word to the beginning of the next.
pub fn join_clause(units: &mut [Unit]) {
    for i in 1..units.len() {
        let (left, right) = units.split_at_mut(i);
        let (unit, following) = (&mut left[i - 1], &right[0]);
        let Some(&(last, stress)) = unit.phones.last() else {
            continue;
        };
        if !following.phones.first().is_some_and(|p| is_vowel(p.0)) {
            continue;
        }
        let end = unit.phones.len() - 1;
        let last_word = unit.word.rsplit(' ').next().unwrap_or_default();
        let next_word = following.word.split(' ').next().unwrap_or_default();
        if last_word == "the" && last == "ə" {
            unit.phones[end].0 = "ɪ";
        } else if last_word == "to" && last == "ə" {
            unit.phones[end].0 = "ʊ";
        } else if matches!(next_word, "and" | "or" | "if") {
            // a slight break precedes these
        } else if let Some(vowel) = split_r(last) {
            unit.phones[end] = (vowel, stress);
            unit.phones.push(("ɹ", 0));
        } else if matches!(last, "ɚ" | "ɜː" | "aɪɚ") {
            unit.phones.push(("ɹ", 0));
        } else if last == "t"
            && matches!(unit.word.as_str(), "it" | "at")
            && end > 0
            && is_vowel(unit.phones[end - 1].0)
        {
            unit.phones[end] = ("ɾ", 0);
        }
    }
}

/// The clause as spoken words: an attached unit continues the one before.
pub fn groups(units: &[Unit]) -> Vec<Phones> {
    let mut out: Vec<Phones> = vec![];
    for unit in units {
        match out.last_mut() {
            Some(word) if unit.attach => word.extend(&unit.phones),
            _ => out.push(unit.phones.clone()),
        }
    }
    out.retain(|word| !word.is_empty());
    out
}
