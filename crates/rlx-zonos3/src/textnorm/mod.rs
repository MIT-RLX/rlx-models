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

//! Text normalization: written text as it is said ("$5.32" is "five dollars thirty two cents").
//!
//! English is a port of zyphra-textnorm, which the transformers package uses; [`zyphra`] says what
//! was taken and under which licences.

// Kept in the original's style, so that the two can be compared.
#[rustfmt::skip]
mod zyphra;

/// One plain space for every run of white space that holds a line break, a tab or anything else
/// but spaces.
pub fn collapse_line_breaks(text: &str) -> String {
    zyphra::collapse_line_breaks(text).into_owned()
}

/// `text` with its numbers, dates, prices, symbols and abbreviations spelled out in English. The
/// markup of the names `markup`, such as `<laugh/>`, stays.
pub fn english(text: &str, markup: &[String]) -> String {
    let markup: Vec<Box<str>> = markup.iter().map(|t| t.as_str().into()).collect();
    zyphra::normalize(text, &markup)
}
