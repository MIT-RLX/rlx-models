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

//! Numbers as words.

use crate::pattern::digit_value;

const ONES: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];
const TENS: [&str; 8] = [
    "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];
const SCALES: [&str; 6] = [
    "thousand",
    "million",
    "billion",
    "trillion",
    "quadrillion",
    "quintillion",
];
/// From here on a number is read digit by digit.
const LARGEST: u128 = 1000u128.pow(SCALES.len() as u32 + 1);

/// Value of a string of digits, the largest `u128` when it does not fit.
pub fn int(text: &str) -> u128 {
    text.chars().filter_map(digit_value).fold(0, |n: u128, d| {
        n.saturating_mul(10).saturating_add(d.into())
    })
}

pub fn digits_as(text: &str, zero: &str) -> String {
    let word = |d: u32| if d == 0 { zero } else { ONES[d as usize] };
    let words: Vec<&str> = text.chars().filter_map(digit_value).map(word).collect();
    words.join(" ")
}

pub fn digits(text: &str) -> String {
    digits_as(text, "zero")
}

/// 1234 as "one thousand two hundred thirty four".
pub fn cardinal(number: u128) -> String {
    let and = |head: String, rest: u128| {
        if rest == 0 {
            head
        } else {
            format!("{head} {}", cardinal(rest))
        }
    };
    match number {
        0..20 => ONES[number as usize].into(),
        20..100 => and(TENS[number as usize / 10 - 2].into(), number % 10),
        100..1000 => and(
            format!("{} hundred", ONES[number as usize / 100]),
            number % 100,
        ),
        LARGEST.. => digits(&number.to_string()),
        _ => {
            let power = (1..=SCALES.len()).rev().find(|&p| number >= scale(p));
            let power = power.unwrap_or(1);
            let count = cardinal(number / scale(power));
            and(
                format!("{count} {}", SCALES[power - 1]),
                number % scale(power),
            )
        }
    }
}

fn scale(power: usize) -> u128 {
    1000u128.pow(power as u32)
}

/// `cardinal` of a string of digits of any length.
pub fn cardinal_of(text: &str) -> String {
    let significant = text.trim_start_matches(|c| digit_value(c) == Some(0));
    if significant.chars().count() > 21 {
        digits(significant)
    } else {
        cardinal(int(text))
    }
}

/// The ordinal of a number given as words.
fn ordinal_words(words: &str) -> String {
    let (head, last) = match words.rsplit_once(' ') {
        Some((head, last)) => (format!("{head} "), last),
        None => (String::new(), words),
    };
    let last = match last {
        "one" => "first".into(),
        "two" => "second".into(),
        "three" => "third".into(),
        "five" => "fifth".into(),
        "eight" => "eighth".into(),
        "nine" => "ninth".into(),
        "twelve" => "twelfth".into(),
        _ => match last.strip_suffix('y') {
            Some(stem) => format!("{stem}ieth"),
            None => format!("{last}th"),
        },
    };
    head + &last
}

pub fn ordinal(number: u128) -> String {
    ordinal_words(&cardinal(number))
}

pub fn ordinal_of(text: &str) -> String {
    ordinal_words(&cardinal_of(text))
}

fn last_two(high: u128, low: u128) -> String {
    let oh = if low < 10 { "oh " } else { "" };
    format!("{} {oh}{}", cardinal(high), cardinal(low))
}

/// The way a year is said: 1984, 1905, 1900, 2005, 2026.
pub fn year(number: u128) -> String {
    let (high, low) = (number / 100, number % 100);
    if !(1000..=2999).contains(&number) || low == 0 && high % 10 == 0 {
        cardinal(number)
    } else if low == 0 {
        format!("{} hundred", cardinal(high))
    } else if high == 20 && low < 10 {
        format!("two thousand {}", cardinal(low))
    } else {
        last_two(high, low)
    }
}

/// Two digits at a time, as model numbers are read: 4070 "forty seventy", 720 "seven twenty".
pub fn pairs(number: u128) -> String {
    let (high, low) = (number / 100, number % 100);
    if !(100..=9999).contains(&number) || low == 0 && (high < 10 || high % 10 == 0) {
        cardinal(number)
    } else if low == 0 {
        format!("{} hundred", cardinal(high))
    } else {
        last_two(high, low)
    }
}

/// An unsigned number as written: `1,234`, `3.14`, `007`.
pub fn number_words(text: &str) -> String {
    let plain = text.replace(',', "");
    let (whole, fraction) = plain.split_once('.').unwrap_or((&plain, ""));
    let size = whole.chars().count();
    if !fraction.is_empty() {
        let head = if whole.is_empty() {
            String::new()
        } else {
            cardinal_of(whole)
        };
        format!("{head} point {}", digits(fraction))
    } else if size > 1 && whole.starts_with('0') || size > 18 {
        digits(whole)
    } else {
        cardinal(int(whole))
    }
}

/// A length of time: "two hours, three minutes and forty five seconds".
pub fn duration(hours: u128, minutes: u128, seconds: u128) -> String {
    let counts = [(hours, "hour"), (minutes, "minute"), (seconds, "second")];
    let mut parts: Vec<String> = counts
        .iter()
        .filter(|c| c.0 > 0)
        .map(|&(n, name)| format!("{} {name}{}", cardinal(n), if n == 1 { "" } else { "s" }))
        .collect();
    match parts.pop() {
        None => "zero seconds".into(),
        Some(only) if parts.is_empty() => only,
        Some(last) => format!("{} and {last}", parts.join(", ")),
    }
}

/// Plural of a number in words, for decades: "nineteen nineties".
pub fn plural_of(words: &str) -> String {
    match words.strip_suffix('y') {
        Some(stem) => format!("{stem}ies"),
        None => format!("{words}s"),
    }
}

/// "three quarters", "one half"; with `article` "a half", "an eighth".
pub fn fraction_words(top: u128, bottom: u128, article: bool) -> String {
    let (one, many) = match bottom {
        2 => ("half".into(), "halves".into()),
        4 => ("quarter".into(), "quarters".into()),
        _ => (ordinal(bottom), format!("{}s", ordinal(bottom))),
    };
    if top != 1 {
        return format!("{} {many}", cardinal(top));
    }
    let first = match article {
        false => "one",
        true if one.starts_with(['a', 'e', 'i', 'o', 'u']) => "an",
        true => "a",
    };
    format!("{first} {one}")
}

/// One part of a version number: "4" four, "12" twelve, "03" zero three, "129" one two nine.
pub fn version_part(part: &str) -> String {
    if part.chars().count() > 2 {
        digits(part)
    } else {
        number_words(part)
    }
}

/// The part after the point of a version: "12" twelve, "04" oh four.
pub fn minor(part: &str) -> String {
    if part.starts_with('0') {
        digits_as(part, "oh")
    } else {
        cardinal_of(part)
    }
}

/// Whether a number in a code is said as a number: one or two digits, or a round one.
pub fn is_short(text: &str) -> bool {
    !text.starts_with('0') && (text.chars().count() <= 2 || text.chars().skip(1).all(|c| c == '0'))
}

/// Digits inside a file name or an address: 3, 2026, 0412.
pub fn address_digits(text: &str) -> String {
    let size = text.chars().count();
    if size == 1 || size == 2 && !text.starts_with('0') {
        cardinal(int(text))
    } else if size == 4 && (1900..=2099).contains(&int(text)) {
        year(int(text))
    } else {
        digits(text)
    }
}
