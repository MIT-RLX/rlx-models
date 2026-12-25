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

//! Cutting a text into utterances, as the reference does.

use crate::pattern::{is_space, rx};

type Text = Vec<char>;

fn string(text: &[char]) -> String {
    text.iter().collect()
}

/// JavaScript's idea of a space, which the reference follows, takes U+FEFF too.
fn space(c: char) -> bool {
    is_space(c) || c == '\u{feff}'
}

/// The sentences of `text`, without a break after a title or an initial or inside a number.
pub fn sentences(text: &str) -> Vec<String> {
    let words: Vec<&str> = text.split(space).filter(|w| !w.is_empty()).collect();
    let text: Text = words.join(" ").chars().collect();
    let ends = rx!("(?:(?<=[.!?…])|(?<=[.!?…][\"')\\]]))\\s+(?=[\"'(\\[]?[A-Z0-9])");
    let title = rx!(i r"(?:\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|no|inc|ltd|co|e\.g|i\.e|a\.m|p\.m)|\b[A-Z])\.$");
    let (mut parts, mut current) = (vec![], Text::new());
    for piece in ends.split(&text) {
        if !current.is_empty() {
            current.push(' ');
        }
        current.extend(piece);
        // the reference looks at ASCII letters only
        let ascii: Text = current
            .iter()
            .map(|&c| if c.is_ascii() { c } else { '·' })
            .collect();
        if !title.is_in(&ascii) {
            parts.push(string(&std::mem::take(&mut current)));
        }
    }
    if !current.is_empty() {
        parts.push(string(&current));
    }
    parts.retain(|p| p.chars().any(char::is_alphanumeric));
    parts
}

/// `text` with a full stop when it ends without a mark: without one the sound breaks off.
pub fn finished(text: &str) -> String {
    let body = text.trim_end_matches(space);
    let last = body.rsplit(space).next().unwrap_or_default();
    let marked = if last.chars().any(char::is_alphanumeric) {
        let last = last.trim_end_matches(['"', '\'', '”', '’', ')', ']', '»']);
        last.ends_with(['.', '!', '?', '…', ',', ';', ':'])
    } else {
        last.contains(['.', '!', '?', '…']) || matches!(last, "," | ";" | ":")
    };
    if body.is_empty() || marked {
        text.into()
    } else {
        format!("{body}.")
    }
}

/// `text` in smaller pieces: cut after commas and the like if it has any, else in two between
/// words. Nothing for a single word.
pub fn shorter(text: &str) -> Vec<String> {
    let chars: Text = text.chars().collect();
    let pieces = rx!(r"(?<=[,;:—])\s+").split(&chars);
    if pieces.len() > 1 {
        return pieces.iter().map(|p| string(p)).collect();
    }
    let words: Vec<&str> = text.split(' ').collect();
    if words.len() < 2 {
        return vec![];
    }
    let (first, second) = words.split_at(words.len().div_ceil(2));
    vec![first.join(" "), second.join(" ")]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentences_break_where_a_new_one_starts() {
        let text = "Dr. Smith paid $3.50.  He left at 5 p.m. \"Go!\" she said. ok. :)";
        let want = [
            "Dr. Smith paid $3.50.",
            "He left at 5 p.m. \"Go!\" she said. ok. :)",
        ];
        assert_eq!(sentences(text), want);
        assert!(sentences(" :) ").is_empty());
    }

    #[test]
    fn a_full_stop_closes_an_open_end() {
        for (text, want) in [
            ("hello", "hello."),
            ("hello! ", "hello! "),
            ("see you :)", "see you :)."),
            ("she said \"go!\"", "she said \"go!\""),
            ("one,", "one,"),
        ] {
            assert_eq!(finished(text), want);
        }
    }

    #[test]
    fn long_text_is_cut_at_commas_then_in_halves() {
        assert_eq!(shorter("a b, c; d"), ["a b,", "c;", "d"]);
        assert_eq!(shorter("a b c"), ["a b", "c"]);
        assert!(shorter("word").is_empty());
    }
}
