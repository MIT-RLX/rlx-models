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

//! Cutting a long text into pieces that are spoken one after the other.
//!
//! The published code speaks any text in one go, and its card says that long ones cause most
//! of the mistakes and to split them. A text within the budget is left as it is.

use crate::tokenizer::{PAUSES, Tokenizer, split_pauses, squeeze};

/// Pieces of at most `max` tokens: whole sentences while they fit, else clauses, else words.
/// Pauses that would be a piece of their own may put their neighbour over it.
pub fn pieces(tok: &Tokenizer, text: &str, max: usize) -> Vec<String> {
    let text = squeeze(text);
    let fits = |s: &str| tok.encode(s).len() <= max;
    if text.is_empty() || fits(&text) {
        return vec![text];
    }
    // Pauses as words of their own, which gives the same tokens.
    let text = squeeze(&split_pauses(&text).join(" "));
    let mut out = Vec::new();
    for sentence in group(&text, &fits, &['.', '!', '?', '…']) {
        if fits(&sentence) {
            out.push(sentence);
            continue;
        }
        for clause in group(&sentence, &fits, &[',', ';', ':', '—', '–']) {
            if fits(&clause) {
                out.push(clause);
                continue;
            }
            let mut words = Vec::new();
            for word in clause.split(' ') {
                break_up(word, &fits, &mut words);
            }
            out.extend(join(words, &fits));
        }
    }
    with_speech(out, &|s| tok.encode(s).len() <= 2 * max)
}

fn is_pause(part: &str) -> bool {
    PAUSES.iter().any(|(mark, _)| *mark == part)
}

/// The model makes noise of pauses without words, so they go to the piece before them, or at
/// the start to the one after. Marks that would make a piece too long even for `fits` are left
/// out.
fn with_speech(parts: Vec<String>, fits: &impl Fn(&str) -> bool) -> Vec<String> {
    let silent = |s: &str| s.split(' ').all(is_pause);
    let mut out: Vec<String> = Vec::new();
    for part in parts {
        match out.last_mut() {
            Some(last) if silent(last) || silent(&part) => {
                let both = format!("{last} {part}");
                if fits(&both) {
                    *last = both;
                } else if silent(last) {
                    *last = part;
                }
            }
            _ => out.push(part),
        }
    }
    out
}

/// Runs of words that end in one of `marks`, joined while they fit.
fn group(text: &str, fits: &impl Fn(&str) -> bool, marks: &[char]) -> Vec<String> {
    let closers = ['"', '\'', ')', ']', '”', '’'];
    let words: Vec<&str> = text.split(' ').collect();
    // A pause belongs to what is before it.
    let spoken = |w: &str| (!is_pause(w)).then(|| w.trim_end_matches(closers).ends_with(marks));
    let mut runs: Vec<String> = Vec::new();
    let mut ended = true;
    for w in words {
        let end = spoken(w);
        match runs.last_mut() {
            Some(run) if !ended || end.is_none() => {
                run.push(' ');
                run.push_str(w);
            }
            _ => runs.push(w.to_string()),
        }
        ended = end.unwrap_or(ended);
    }
    join(runs, fits)
}

/// Neighbours put together while they fit.
fn join(parts: Vec<String>, fits: &impl Fn(&str) -> bool) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for part in parts {
        if let Some(last) = out.last_mut() {
            let both = format!("{last} {part}");
            if fits(&both) {
                *last = both;
                continue;
            }
        }
        out.push(part);
    }
    out
}

/// A word too long by itself, halved until it fits. Pause marks stay whole.
fn break_up(word: &str, fits: &impl Fn(&str) -> bool, out: &mut Vec<String>) {
    let mut atoms: Vec<&str> = Vec::new();
    for part in split_pauses(word) {
        match is_pause(part) {
            true => atoms.push(part),
            false => atoms.extend(part.split("").filter(|s| !s.is_empty())),
        }
    }
    let mut todo = vec![&atoms[..]];
    while let Some(part) = todo.pop() {
        let s = part.concat();
        if part.len() < 2 || fits(&s) {
            out.push(s);
        } else {
            let (a, b) = part.split_at(part.len() / 2);
            todo.push(b);
            todo.push(a);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(s: &str) -> bool {
        s.chars().count() <= 24
    }

    #[test]
    fn sentences_stay_whole_and_pauses_stay_behind_them() {
        let runs = group(
            "One two. <p:500> Three \"four.\" Five six seven",
            &words,
            &['.'],
        );
        assert_eq!(
            runs,
            ["One two. <p:500>", "Three \"four.\"", "Five six seven"]
        );
    }

    #[test]
    fn a_long_word_is_cut_between_marks() {
        let word = format!("{}<p:200><p:900>é", "é".repeat(40));
        let mut out = Vec::new();
        break_up(&word, &words, &mut out);
        assert_eq!(out.concat(), word);
        assert!(out.len() > 1 && out.iter().all(|s| words(s)));
        assert!(out.iter().any(|s| s.contains("<p:200>")));
    }
}
