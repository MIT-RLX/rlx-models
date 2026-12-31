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

//! Characters and words the way the reference's Python sees them.

use unicode_general_category::{GeneralCategory as Category, get_general_category};

/// `str.isalpha` of a character.
pub fn is_letter(c: char) -> bool {
    use Category::*;
    if c.is_ascii() {
        return c.is_ascii_alphabetic();
    }
    let kind = get_general_category(c);
    matches!(
        kind,
        UppercaseLetter | LowercaseLetter | TitlecaseLetter | ModifierLetter | OtherLetter
    )
}

/// `str.isalnum` of a character.
pub fn is_word_letter(c: char) -> bool {
    use Category::*;
    is_letter(c)
        || matches!(
            get_general_category(c),
            DecimalNumber | LetterNumber | OtherNumber
        )
}

/// Punctuation, symbols, spaces and characters without width, which are trimmed off words.
fn is_edge(c: char) -> bool {
    use Category::*;
    matches!(c, '\u{200b}'..='\u{200d}' | '\u{feff}')
        || matches!(
            get_general_category(c),
            ConnectorPunctuation
                | DashPunctuation
                | OpenPunctuation
                | ClosePunctuation
                | InitialPunctuation
                | FinalPunctuation
                | OtherPunctuation
                | MathSymbol
                | CurrencySymbol
                | ModifierSymbol
                | OtherSymbol
                | SpaceSeparator
                | LineSeparator
                | ParagraphSeparator
        )
}

/// `word` in three: what is trimmed off its start, the word itself, what is trimmed off its end.
/// `None` when there is no letter or digit.
pub fn trimmed(word: &str) -> Option<[&str; 3]> {
    let core = word.trim_matches(is_edge);
    if !core.chars().any(is_word_letter) {
        return None;
    }
    let from = word.find(core)?;
    let to = from + core.len();
    Some([&word[..from], core, &word[to..]])
}

/// `str.split()`.
pub fn pieces(text: &str) -> impl Iterator<Item = &str> {
    text.split(crate::pattern::is_space)
        .filter(|p| !p.is_empty())
}

/// `word` in runs of digits and runs of anything else, each with whether it is digits.
pub fn runs(word: &str) -> Vec<(bool, String)> {
    let mut out: Vec<(bool, String)> = vec![];
    for c in word.chars() {
        let digit = crate::pattern::is_digit(c);
        match out.last_mut() {
            Some((kind, run)) if *kind == digit => run.push(c),
            _ => out.push((digit, c.into())),
        }
    }
    out
}

/// `str.isalpha()`.
pub fn all_letters(word: &str) -> bool {
    !word.is_empty() && word.chars().all(is_letter)
}

/// Only 0 to 9, and at least one.
pub fn all_digits(word: &str) -> bool {
    !word.is_empty() && word.bytes().all(|b| b.is_ascii_digit())
}

/// `str.capitalize()`.
pub fn capitalized(word: &str) -> String {
    let mut chars = word.chars();
    let first = chars.next().into_iter().flat_map(char::to_uppercase);
    first.chain(chars.as_str().to_lowercase().chars()).collect()
}
