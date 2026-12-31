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

//! Word rewrites: numbers, amounts of money, dates, times, codes, addresses and
//! abbreviations. Rules run in a fixed order, the first that claims a word wins.
//!
//! The English rules of the reference runtime, adapted from ptts 0.10.1
//! (gradium-ai/xn-ptts, MIT; see LICENSE-ptts).

use std::borrow::Cow;

use super::tlds::is_tld;

/// Rewrite one word, or None when no rule claims it.
pub fn rewrite_word(word: &str) -> Option<String> {
    numbers(word)
        .or_else(|| currency(word))
        .or_else(|| dashed_digits(word))
        .or_else(|| english_letters(word))
        .or_else(|| emails(word))
        .or_else(|| urls(word))
        .or_else(|| abbreviations(word))
        .or_else(|| elongations(word))
        .or_else(|| date_or_hour(word))
}

/// Rewrite a text word by word; `unclaimed` reads the words no rule claims.
pub fn rewrite_text(text: &str, unclaimed: impl Fn(&str) -> String) -> String {
    let words: Vec<&str> = text.split(' ').collect();
    let mut out: Vec<String> = Vec::with_capacity(words.len());
    let mut i = 0;
    while i < words.len() {
        let prev = out.last().map(String::as_str);
        let rest = &words[i..];
        // "3136 mm2": the unit's power as a digit.
        if prev.is_some_and(|p| p.ends_with(|c: char| c.is_ascii_digit())) {
            let lead = rest[0]
                .bytes()
                .take_while(u8::is_ascii_alphanumeric)
                .count();
            let (body, end) = match rest[0][lead..].starts_with(|c: char| !c.is_ascii()) {
                true => rest[0].split_at(lead),
                false => split_suffix(rest[0]),
            };
            let split = body.len().saturating_sub(1);
            if body.is_ascii()
                && body.len() >= 2
                && let Some(area) = super::area_unit(&body[..split], &body[split..])
            {
                out.push(format!("{area}{end}"));
                i += 1;
                continue;
            }
        }
        if let Some(read) = after(prev, rest[0]) {
            out.push(read);
            i += 1;
            continue;
        }
        let span = scaled(rest)
            .or_else(|| digit_run(rest))
            .or_else(|| ending_in(prev, rest))
            .or_else(|| ranks(rest))
            .or_else(|| english(prev, rest))
            .or_else(|| hour_before_meridiem(rest))
            .or_else(|| time(prev, rest))
            .or_else(|| date_range(rest));
        if let Some((read, used)) = span {
            out.push(read);
            i += used;
            continue;
        }
        out.push(rewrite_word(rest[0]).unwrap_or_else(|| unclaimed(rest[0])));
        i += 1;
    }
    out.join(" ")
}

/// The sentence punctuation a rule carries through at the end of a word, the other scripts'
/// marks included: the Hindi danda, the Arabic comma and question mark, the Japanese stops.
const PUNCTUATION: &str = "!?.:,;…।॥،؟؛。、！？，";

/// The trailing punctuation a rule carries through, or `None` when `rest` is anything else --
/// which means the rule did not account for the whole word and must not fire.
fn suffix(rest: &str) -> Option<&str> {
    rest.chars()
        .all(|c| PUNCTUATION.contains(c))
        .then_some(rest)
}

/// `word` without its trailing punctuation, and that punctuation.
fn split_suffix(word: &str) -> (&str, &str) {
    let body = word.trim_end_matches(|c| PUNCTUATION.contains(c));
    (body, &word[body.len()..])
}

/// Whether `s` is a run of ASCII digits.
fn all_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

/// A two-letter part of an address spelled out, as an abbreviation reads: "fr" becomes "F-R",
/// and "www" "W-W-W". Anything else is read as a word.
fn spell_short(word: &str) -> std::borrow::Cow<'_, str> {
    match word.as_bytes() {
        b"www" | b"WWW" => "W-W-W".into(),
        [a, b] if a.is_ascii() && b.is_ascii() => format!(
            "{}-{}",
            a.to_ascii_uppercase() as char,
            b.to_ascii_uppercase() as char
        )
        .into(),
        _ => word.into(),
    }
}

// ---- numbers ----

/// "1,234.56" as "1 thousand 234 point 56". Values under a thousand and years stay digits,
/// and a leading zero marks a code, not a quantity.
fn numbers(word: &str) -> Option<String> {
    let (body, end) = split_suffix(word);
    if (body.len() >= 2 && body.starts_with('0') && all_digits(body)) || is_identifier(body) {
        return Some(format!("{}{end}", spell(body)));
    }
    if let Some(read) = range(body)
        .or_else(|| ratio(body))
        .or_else(|| version(body))
    {
        return Some(format!("{read}{end}"));
    }
    if let Some((words, suffix)) = number_words(word) {
        return Some(format!("{words}{suffix}"));
    }
    let (head, tail) = word.split_at(word.find('-')?);
    if !tail[1..].starts_with(|c: char| c.is_alphabetic()) {
        return None;
    }
    match number_words(head)? {
        (words, "") => Some(format!("{words}{tail}")),
        _ => None,
    }
}

/// An ungrouped run of seven digits or more is a code, unless it is round.
fn is_identifier(body: &str) -> bool {
    body.len() >= 7 && all_digits(body) && !body.ends_with("000")
}

/// "3-5", "1999-2004", "2024-25" and decimal ranges, read with "to".
fn range(body: &str) -> Option<String> {
    let (from, to) = body.split_once('-')?;
    if let Some(range) = decimal_range(from, to) {
        return Some(range);
    }
    let small = |s: &str| {
        (1..=3).contains(&s.len()) && all_digits(s) && (s.len() == 1 || !s.starts_with('0'))
    };
    let year =
        |s: &str| s.len() == 4 && all_digits(s) && (s.starts_with('1') || s.starts_with("20"));
    let ok = match (from.len(), to.len()) {
        _ if small(from) && small(to) => from.parse::<u32>().ok()? < to.parse::<u32>().ok()?,
        (4, 4) => year(from) && year(to) && from < to,
        (4, 2) => year(from) && all_digits(to) && &from[2..] < to,
        _ => false,
    };
    ok.then(|| format!("{from} to {to}"))
}

/// A range with a decimal at either end, "4.2-3.9"; it may run downwards.
fn decimal_range(from: &str, to: &str) -> Option<String> {
    let number = |s: &str| {
        let (int, decimals) = s.split_once('.').unwrap_or((s, "0"));
        (1..=3).contains(&int.len())
            && all_digits(int)
            && (int.len() == 1 || !int.starts_with('0'))
            && decimals.len() <= 3
            && all_digits(decimals)
    };
    if !(from.contains('.') || to.contains('.')) || !number(from) || !number(to) {
        return None;
    }
    let read = |s: &str| number_words(s).map_or_else(|| s.to_string(), |(words, _)| words);
    Some(format!("{} to {}", read(from), read(to)))
}

/// English readings that need the word before: opening hours, "open 9-5" read "open 9 to 5"
/// though the range runs down, and a unit after a number, "180 hp" read "180 horsepower", "2 m"
/// "2 meters" and "5,000 mAh" "5 thousand milliamp hours".
fn after(prev: Option<&str>, word: &str) -> Option<String> {
    let prev = prev?;
    let (body, end) = split_suffix(word);
    let hour =
        |s: &str| s.len() <= 2 && all_digits(s) && (1..=12).contains(&s.parse().unwrap_or(0));
    let open = ["open", "opens", "hours"].contains(&split_suffix(prev).0.to_lowercase().as_str());
    if open && let Some((from, to)) = body.split_once('-').filter(|(f, t)| hour(f) && hour(t)) {
        return Some(format!("{from} to {to}{end}"));
    }
    let scale = ["thousand", "million", "billion"]
        .iter()
        .any(|s| prev.ends_with(&format!(" {s}")));
    if !prev.ends_with(|c: char| c.is_ascii_digit()) && !scale {
        return None;
    }
    let one = prev == "1";
    let unit = match body {
        "hp" => "horsepower",
        "m" if one => "meter",
        "m" => "meters",
        "mAh" => "milliamp hours",
        "kWh" => "kilowatt hours",
        "ml" | "mL" if one => "milliliter",
        "ml" | "mL" => "milliliters",
        "L" if one => "liter",
        "L" => "liters",
        _ => return None,
    };
    Some(format!("{unit}{end}"))
}

/// A ratio, "16:9", "1:25,000": a colon before a single digit or a grouped number, which no time
/// has, read "16 to 9".
fn ratio(body: &str) -> Option<String> {
    let (from, to) = body.split_once(':')?;
    let grouped = to.contains(',') && number_words(to)?.1.is_empty();
    let fits = (1..=3).contains(&from.len()) && all_digits(from) && (to.len() == 1 || grouped);
    fits.then(|| format!("{from} to {}", number_words(to).map_or(to.into(), |r| r.0)))
}

/// A version with one point after a "v", "v2.4", read "V 2 point 4": the model otherwise runs
/// the digits together. A part after the point with a leading zero is read digit by digit,
/// "v10.04" as "V 10 point oh 4".
fn version(body: &str) -> Option<String> {
    let rest = body.strip_prefix(['v', 'V'])?;
    let (major, minor) = rest.split_once('.')?;
    if !(all_digits(major) && all_digits(minor)) {
        return None;
    }
    let minor = match minor.len() > 1 && minor.starts_with('0') {
        true => minor
            .chars()
            .map(|c| if c == '0' { "oh".into() } else { c.to_string() }),
        false => return Some(format!("V {major} point {minor}")),
    };
    Some(format!(
        "V {major} point {}",
        minor.collect::<Vec<_>>().join(" ")
    ))
}

/// Digits one by one: "007" as "zero zero seven".
fn spell(s: &str) -> String {
    const DIGITS: [&str; 10] = [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    ];
    let spoken = s
        .chars()
        .filter(|&c| c != '-')
        .map(|c| match c.to_digit(10) {
            Some(d) => DIGITS[d as usize].to_string(),
            None => c.to_string(),
        });
    spoken.collect::<Vec<_>>().join(" ")
}

fn digit_run(words: &[&str]) -> Option<(String, usize)> {
    let group = |s: &str| {
        (1..=8).contains(&s.len())
            && s.bytes()
                .all(|b| b.is_ascii_digit() || b.is_ascii_uppercase())
            && s.bytes().any(|b| b.is_ascii_digit())
    };
    let plus = words.first()?.starts_with('+');
    let mut bodies = vec![];
    let mut end = "";
    for word in words {
        let (body, suffix) = split_suffix(word);
        let body = if bodies.is_empty() && plus {
            &body[1..]
        } else {
            body
        };
        if !group(body) {
            break;
        }
        bodies.push(body);
        if !suffix.is_empty() {
            end = suffix;
            break;
        }
    }
    let years = bodies
        .iter()
        .all(|b| b.len() == 4 && matches!(&b[..2], "19" | "20"));
    let long = bodies.len() >= 3 && !years;
    if !long && !(bodies.len() == 2 && (plus || bodies.iter().any(|b| b.starts_with('0')))) {
        return None;
    }
    let spelled = bodies
        .iter()
        .map(|b| spell(b))
        .collect::<Vec<_>>()
        .join(", ");
    let spelled = if plus {
        format!("plus {spelled}")
    } else {
        spelled
    };
    Some((format!("{spelled}{end}"), bodies.len()))
}

fn ending_in(prev: Option<&str>, words: &[&str]) -> Option<(String, usize)> {
    let prev = prev?.to_lowercase();
    if !matches!(prev.as_str(), "ending" | "ends" | "ended") || *words.first()? != "in" {
        return None;
    }
    let (body, end) = split_suffix(words.get(1)?);
    let code = body.strip_prefix('-')?;
    let ok = |b: u8| b.is_ascii_digit() || b.is_ascii_uppercase() || b == b'-';
    if !code.bytes().any(|b| b.is_ascii_digit()) || !code.bytes().all(ok) {
        return None;
    }
    Some((format!("in {}{end}", spell(code)), 2))
}

/// What `word` reads as, and the punctuation after it, kept apart so that an amount of money
/// can put its currency in between.
fn number_words(word: &str) -> Option<(String, &str)> {
    let mut lead = word.chars();
    if lead.next() == Some('0') && lead.next().is_some_and(|c| c.is_ascii_digit()) {
        return None;
    }
    let (negative, rest) = match word.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, word),
    };
    let end = rest
        .find(|c: char| !c.is_ascii_digit() && c != ',')
        .unwrap_or(rest.len());
    let int = rest[..end].trim_end_matches(',');
    if int.is_empty() {
        return None;
    }
    let rest = &rest[int.len()..];
    let (decimal, rest) = match rest.strip_prefix('.') {
        Some(after) => match after
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(after.len())
        {
            0 => (None, rest),
            end => (Some(&after[..end]), &after[end..]),
        },
        None => (None, rest),
    };
    let suffix = suffix(rest)?;
    let digits: String = int.chars().filter(char::is_ascii_digit).collect();
    let value: i64 = digits.parse().ok()?;
    if value >= 1_000_000_000_000 {
        return None;
    }
    let mut words = if value < 1000 || (1900..2100).contains(&value) {
        value.to_string()
    } else {
        thousands(value)
    };
    if let Some(decimal) = decimal {
        words = format!("{words} point {decimal}");
    }
    if negative {
        words = format!("minus {words}");
    }
    Some((words, suffix))
}

/// "1 thousand 234": the digits stay, the scale words go in between.
fn thousands(value: i64) -> String {
    let mut parts = Vec::new();
    for (div, name) in [
        (1_000_000_000, "billion"),
        (1_000_000, "million"),
        (1000, "thousand"),
    ] {
        match (value / div) % 1000 {
            0 => {}
            n => parts.push(format!("{n} {name}")),
        }
    }
    if value % 1000 != 0 {
        parts.push((value % 1000).to_string());
    }
    parts.join(" ")
}

// ---- money ----

const SYMBOLS: [char; 7] = ['$', '€', '£', '¥', '¢', '₹', '₩'];

/// Whether `c` is a currency symbol the rules read.
pub fn is_currency_symbol(c: char) -> bool {
    SYMBOLS.contains(&c)
}

/// The currency's name, singular and plural.
fn currency_name(symbol: char) -> Option<(&'static str, &'static str)> {
    Some(match symbol {
        '$' => ("dollar", "dollars"),
        '€' => ("euro", "euros"),
        '£' => ("pound", "pounds"),
        '¥' => ("yen", "yen"),
        '¢' => ("cent", "cents"),
        '₹' => ("rupee", "rupees"),
        '₩' => ("won", "won"),
        _ => return None,
    })
}

/// The name after a whole amount: plural even for 1 ("$1" is "1 dollars"), as the reference
/// reads it, except for a cent.
fn name_for(symbol: char, amount: &str) -> Option<&'static str> {
    let (one, many) = currency_name(symbol)?;
    Some(if symbol == '¢' && amount == "1" {
        one
    } else {
        many
    })
}

/// A number with a symbol before or after it: "$4.59" as "4 dollars and 59 cents".
fn currency(word: &str) -> Option<String> {
    let (body, suffix) = split_suffix(word);
    // "-$500" reads as "$-500" does.
    if let Some(body) = body.strip_prefix('-')
        && let Some(amount) = body.strip_prefix(SYMBOLS)
    {
        let symbol = &body[..body.len() - amount.len()];
        return currency(&format!("{symbol}-{amount}{suffix}"));
    }
    let (symbol, amount) = split_symbol(body)?;
    if let Some((amount, scale)) = split_scale(amount) {
        return with_scale(amount, scale, symbol).map(|spoken| format!("{spoken}{suffix}"));
    }
    if symbol != '¢'
        && let Some(spoken) = with_cents(amount, symbol)
    {
        return Some(format!("{spoken}{suffix}"));
    }
    let (spoken, _) = number_words(amount)?;
    Some(format!("{spoken} {}{suffix}", name_for(symbol, amount)?))
}

/// The symbol and the amount; the symbol leads or trails.
fn split_symbol(word: &str) -> Option<(char, &str)> {
    match word.strip_prefix(SYMBOLS) {
        Some(amount) => Some((word.chars().next()?, amount)),
        None => Some((word.chars().next_back()?, word.strip_suffix(SYMBOLS)?)),
    }
}

/// A scale joined to the amount: "5bn", "2.5M", "10k".
fn split_scale(amount: &str) -> Option<(&str, &'static str)> {
    const SCALES: [(&str, &str); 14] = [
        ("thousand", "thousand"),
        ("million", "million"),
        ("billion", "billion"),
        ("trillion", "trillion"),
        ("bn", "billion"),
        ("BN", "billion"),
        ("mn", "million"),
        ("tn", "trillion"),
        ("k", "thousand"),
        ("K", "thousand"),
        ("m", "million"),
        ("M", "million"),
        ("b", "billion"),
        ("B", "billion"),
    ];
    SCALES.iter().find_map(|&(suffix, scale)| {
        let number = amount.strip_suffix(suffix)?;
        number
            .ends_with(|c: char| c.is_ascii_digit())
            .then_some((number, scale))
    })
}

fn with_scale(amount: &str, scale: &str, symbol: char) -> Option<String> {
    let (amount, rest) = number_words(amount)?;
    if !rest.is_empty() {
        return None;
    }
    Some(format!("{amount} {scale} {}", currency_name(symbol)?.1))
}

/// "$2 million" as "2 million dollars".
fn scaled(words: &[&str]) -> Option<(String, usize)> {
    let [word, next, ..] = words else { return None };
    let (scale, suffix) = split_suffix(next);
    let (symbol, amount) = split_symbol(word)?;
    if !["thousand", "million", "billion", "trillion"].contains(&scale) {
        return None;
    }
    let spoken = with_scale(amount, scale, symbol)?;
    Some((format!("{spoken}{suffix}"), 2))
}

/// An amount with exactly two decimals, read in cents (for every currency, as the reference).
fn with_cents(amount: &str, symbol: char) -> Option<String> {
    let grouped = |whole: &str| {
        whole.split(',').enumerate().all(|(i, part)| {
            all_digits(part)
                && if i == 0 {
                    part.len() <= 3
                } else {
                    part.len() == 3
                }
        })
    };
    let (whole, cents) = amount.rsplit_once('.')?;
    if !grouped(whole) {
        return None;
    }
    if cents.len() != 2 || !all_digits(cents) {
        return None;
    }
    let digits: String = whole.chars().filter(char::is_ascii_digit).collect();
    let (whole, _) = number_words(whole)?;
    let name = if digits == "1" {
        currency_name(symbol)?.0
    } else {
        name_for(symbol, &digits)?
    };
    let units = format!("{whole} {name}");
    if cents == "00" {
        return Some(units);
    }
    let cents = cents.strip_prefix('0').unwrap_or(cents);
    Some(if whole == "0" {
        format!("{cents} cents")
    } else {
        format!("{units} and {cents} cents")
    })
}

// ---- groups of digits, codes ----

/// Digit sequences with at least two `-` or `_` separators, such as phone numbers, ISBNs, card
/// numbers or identifiers: dashes become spaces, underscores are spoken, groups of up to 3 digits
/// are kept as numbers and longer ones are spelled out digit by digit ("555 123 4 5 6 7", "978 3
/// 16 1 4 8 4 1 0 0", "555 underscore 123 underscore 4 5 6 7").
///
/// Dates written with dashes ("2024-05-12", "12-05-24") and sequences with a single separator
/// ("10-15", "2024-2025") are left alone.
fn dashed_digits(word: &str) -> Option<String> {
    let (body, suffix) = split_suffix(word);
    if !body.chars().all(|c| c.is_ascii_digit() || is_separator(c))
        || body.matches(is_separator).count() < 2
    {
        return None;
    }
    let groups = groups(body)?;
    // Only a dashed sequence can be a date: the underscores of "2024_05_12" should be heard.
    if !body.contains('_') && looks_like_date(&groups) {
        return None;
    }
    let mut words = vec![];
    for (group, separator) in groups {
        if group.len() >= 4 {
            words.extend((0..group.len()).map(|i| &group[i..=i]));
        } else {
            words.push(group);
        }
        if separator == Some('_') {
            words.push("underscore");
        }
    }
    Some(format!("{}{suffix}", words.join(" ")))
}

fn is_separator(c: char) -> bool {
    c == '-' || c == '_'
}

/// `body` cut at its separators, each group with the separator after it; `None` when a separator
/// is leading, trailing or doubled ("-5", "12-", "1--2").
fn groups(body: &str) -> Option<Vec<(&str, Option<char>)>> {
    let mut groups = vec![];
    let mut start = 0;
    for (i, c) in body.char_indices().filter(|&(_, c)| is_separator(c)) {
        if i == start {
            return None;
        }
        groups.push((&body[start..i], Some(c)));
        start = i + 1;
    }
    if start == body.len() {
        return None;
    }
    groups.push((&body[start..], None));
    Some(groups)
}

/// Whether three groups read as a date: `YYYY-MM-DD`, or `DD-MM-YYYY` / `MM-DD-YYYY` with a 2- or
/// 4-digit year, with a plausible day and month in either order.
fn looks_like_date(groups: &[(&str, Option<char>)]) -> bool {
    fn day_month(x: &str, y: &str) -> bool {
        if x.len() > 2 || y.len() > 2 {
            return false;
        }
        match (x.parse::<u32>(), y.parse::<u32>()) {
            (Ok(x), Ok(y)) => {
                ((1..=31).contains(&x) && (1..=12).contains(&y))
                    || ((1..=12).contains(&x) && (1..=31).contains(&y))
            }
            _ => false,
        }
    }
    match groups {
        [(a, _), (b, _), (c, _)] => {
            (a.len() == 4 && day_month(b, c)) || ((c.len() == 4 || c.len() == 2) && day_month(a, b))
        }
        _ => false,
    }
}

/// The letters of an English dash code spelled one by one, so the model reads them as letters
/// and not as a word: "INV-00928" becomes "I N V-00928". A part of two or three capitals is
/// spelled, and one of four without a vowel; "SAVE-20" stays.
fn english_letters(word: &str) -> Option<String> {
    let (body, end) = split_suffix(word);
    let mut parts = body.split('-');
    let first = parts.next()?;
    let code = first
        .bytes()
        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
        && parts.clone().count() > 0
        && parts.all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_alphanumeric()))
        && body.bytes().any(|b| b.is_ascii_digit());
    if !code {
        return None;
    }
    let spell = |p: &str| {
        let caps = p.bytes().all(|b| b.is_ascii_uppercase());
        let vowel = p.contains(['A', 'E', 'I', 'O', 'U']);
        match p.len() {
            2 | 3 if caps => p.chars().map(String::from).collect::<Vec<_>>().join(" "),
            4 if caps && !vowel => p.chars().map(String::from).collect::<Vec<_>>().join(" "),
            _ => p.to_string(),
        }
    };
    let read = body.split('-').map(spell).collect::<Vec<_>>().join("-");
    (read != body).then(|| format!("{read}{end}"))
}

// ---- addresses ----

/// An email address with its separators spoken and a two-letter top-level domain
/// spelled out: "a.b@gra-dium.fr" becomes "a dot b at gra dash dium dot F-R".
fn emails(word: &str) -> Option<String> {
    let (user, rest) = word.split_once('@')?;
    if user.is_empty()
        || !user
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_.+".contains(c))
    {
        return None;
    }
    // The domain: labels of letters, digits and dashes, separated by dots, at least two of them.
    let (label, mut rest) = label_of(rest)?;
    let mut labels = vec![label];
    while let Some((label, after)) = rest.strip_prefix('.').and_then(label_of) {
        labels.push(label);
        rest = after;
    }
    let suffix = suffix(rest)?;
    let (tld, domain) = labels
        .split_last()
        .filter(|(_, domain)| !domain.is_empty())?;
    let mut words = vec![];
    speak_part(user, &mut words, |c| match c {
        '-' => Some("dash"),
        '.' => Some("dot"),
        '+' => Some("plus"),
        '_' => Some("underscore"),
        _ => None,
    });
    words.push("at");
    for (i, label) in domain.iter().enumerate() {
        if i > 0 {
            words.push("dot");
        }
        speak_part(label, &mut words, |c| (c == '-').then_some("dash"));
    }
    words.push("dot");
    Some(format!("{} {}{suffix}", words.join(" "), spell_short(tld)))
}

/// The domain label `s` starts with, and the rest of `s`.
fn label_of(s: &str) -> Option<(&str, &str)> {
    let n = s
        .bytes()
        .take_while(|&b| b.is_ascii_alphanumeric() || b == b'-')
        .count();
    (n > 0).then(|| s.split_at(n))
}

/// Push the words of `part` onto `words`, with each separator for which `spoken` has a word
/// replaced by that word.
fn speak_part<'a>(
    part: &'a str,
    words: &mut Vec<&'a str>,
    spoken: impl Fn(char) -> Option<&'a str>,
) {
    let mut start = 0;
    for (i, c) in part.char_indices() {
        if let Some(word) = spoken(c) {
            if start < i {
                words.push(&part[start..i]);
            }
            words.push(word);
            start = i + c.len_utf8();
        }
    }
    if start < part.len() {
        words.push(&part[start..]);
    }
}

/// A web address, with an optional `http://` or `https://` in front and an optional path of
/// letters, digits, dashes and slashes after it, read with its separators spoken. Its
/// last label must be a top-level domain, which is what tells "kyutai.fr" from a sentence that
/// lost the space after its period. So must its case: "it.Now" is such a sentence, unless a
/// scheme or `www.` says it is an address.
fn urls(word: &str) -> Option<String> {
    let mut words: Vec<Cow<str>> = vec![];
    let rest = if let Some(rest) = word.strip_prefix("https://") {
        words.push("H-T-T-P-S".into());
        rest
    } else if let Some(rest) = word.strip_prefix("http://") {
        words.push("H-T-T-P".into());
        rest
    } else {
        word
    };
    if !words.is_empty() {
        words.extend(["colon", "slash", "slash"].map(Cow::from));
    }

    let (label, mut rest) = run(rest, |c| c.is_alphanumeric() || c == '-')?;
    let mut labels = vec![label];
    while let Some((label, after)) = rest
        .strip_prefix('.')
        .and_then(|r| run(r, |c| c.is_alphanumeric() || c == '-'))
    {
        labels.push(label);
        rest = after;
    }
    let (path, rest) = match run(rest, |c| c.is_alphanumeric() || c == '-' || c == '/') {
        Some((path, rest)) => (Some(path), rest),
        None => (None, rest),
    };
    let suffix = suffix(rest)?;
    let tld = labels[labels.len() - 1];
    if labels.len() < 2 || !is_tld(tld) {
        return None;
    }
    let capitalized = tld.chars().any(char::is_uppercase) && tld.chars().any(char::is_lowercase);
    if capitalized && words.is_empty() && !labels[0].eq_ignore_ascii_case("www") {
        return None;
    }
    for (i, label) in labels.into_iter().enumerate() {
        if i > 0 {
            words.push("dot".into());
        }
        speak(label, &mut words);
    }
    if let Some(path) = path {
        speak(path, &mut words);
    }
    Some(format!("{}{suffix}", words.join(" ")))
}

/// The run of characters `s` starts with that `keep` accepts, and the rest of `s`; `None` when it
/// is empty.
fn run(s: &str, keep: impl Fn(char) -> bool) -> Option<(&str, &str)> {
    let n = s.find(|c| !keep(c)).unwrap_or(s.len());
    (n > 0).then(|| s.split_at(n))
}

/// Push the words of a label or a path onto `words`: dashes and slashes spoken, each ASCII digit
/// a word of its own, and two-letter words spelled out.
fn speak<'a>(part: &'a str, words: &mut Vec<Cow<'a, str>>) {
    let mut start = 0;
    for (i, c) in part.char_indices() {
        let word = match c {
            '-' => "dash",
            '/' => "slash",
            '0'..='9' => &part[i..=i],
            _ => continue,
        };
        if start < i {
            words.push(spell_short(&part[start..i]));
        }
        words.push(word.into());
        start = i + 1;
    }
    if start < part.len() {
        words.push(spell_short(&part[start..]));
    }
}

// ---- abbreviations ----

/// The days of the week in [`EN`].
const DAYS: &[(&str, &str)] = &[
    ("Mon.", "Monday"),
    ("Tue.", "Tuesday"),
    ("Wed.", "Wednesday"),
    ("Thu.", "Thursday"),
    ("Fri.", "Friday"),
    ("Sat.", "Saturday"),
    ("Sun.", "Sunday"),
];

const EN: &[(&str, &str)] = &[
    ("Lt", "Lieutenant"),
    ("Lt.", "Lieutenant"),
    ("Col.", "Colonel"),
    ("Sgt.", "Sergeant"),
    ("Sgt", "Sergeant"),
    ("Capt.", "Captain"),
    ("Cpl.", "Corporal"),
    ("Gen.", "General"),
    ("Adm.", "Admiral"),
    ("Sen.", "Senator"),
    ("Sens.", "Senators"),
    ("Rep.", "Representative"),
    ("Reps.", "Representatives"),
    ("Gov.", "Governor"),
    ("Pres.", "President"),
    ("Det.", "Detective"),
    ("Insp.", "Inspector"),
    ("Supt.", "Superintendent"),
    ("Ft.", "Fort"),
    ("Mt.", "Mount"),
    ("Jan.", "January"),
    ("Feb.", "February"),
    ("Mar.", "March"),
    ("Apr.", "April"),
    ("Jun.", "June"),
    ("Jul.", "July"),
    ("Aug.", "August"),
    ("Sep.", "September"),
    ("Sept.", "September"),
    ("Oct.", "October"),
    ("Nov.", "November"),
    ("Dec.", "December"),
    ("Mon.", "Monday"),
    ("Tue.", "Tuesday"),
    ("Tues.", "Tuesday"),
    ("Wed.", "Wednesday"),
    ("Thu.", "Thursday"),
    ("Thur.", "Thursday"),
    ("Thurs.", "Thursday"),
    ("Fri.", "Friday"),
    ("Sat.", "Saturday"),
    ("Sun.", "Sunday"),
    ("vol.", "volume"),
    ("Vol.", "Volume"),
    ("ed.", "edition"),
    ("approx.", "approximately"),
    ("Approx.", "Approximately"),
    ("dept.", "department"),
    ("Dept.", "Department"),
    ("vs.", "versus"),
    ("Est.", "Estimated"),
    ("w/", "with"),
    ("W/", "With"),
    ("w/o", "without"),
    ("W/o", "Without"),
];

fn abbreviations(word: &str) -> Option<String> {
    let (body, suffix) = split_suffix(word);
    // A range of days, "Mon.-Fri.", read "Monday to Friday".
    if let Some((from, to)) = body.split_once('-') {
        let day = |s: &str| {
            let s = s.strip_suffix('.').unwrap_or(s);
            DAYS.iter()
                .find(|(short, _)| short.strip_suffix('.') == Some(s))
                .map(|(_, day)| *day)
        };
        let suffix = suffix.strip_prefix('.').unwrap_or(suffix);
        return Some(format!("{} to {}{suffix}", day(from)?, day(to)?));
    }
    let (abbreviation, suffix) = match suffix.strip_prefix('.') {
        Some(rest) => (&word[..body.len() + 1], rest),
        None => (body, suffix),
    };
    let (_, expansion) = EN.iter().find(|(short, _)| *short == abbreviation)?;
    Some(format!("{expansion}{suffix}"))
}

/// English abbreviations read by the words around them: "fl. oz." is "fluid ounces", "fl." after
/// a floor's number "floor", "Est." before a year "Established", and "St." after a name and not
/// before one "Street" ("Main St.", but "St. Louis"). A Roman numeral after "Chapter", "Part",
/// "War" and the like is read as a number, "Chapter IV" as "Chapter 4".
fn english(prev: Option<&str>, words: &[&str]) -> Option<(String, usize)> {
    let first = *words.first()?;
    let next = words.get(1).map(|w| split_suffix(w));
    let capitalized = |w: &str| w.chars().next().is_some_and(|c| c.is_ascii_uppercase());
    if let Some(prev) = prev
        && ROMAN_AFTER.contains(&split_suffix(prev).0)
        && let (body, end) = split_suffix(first)
        && let Some(n) = roman(body)
    {
        return Some((format!("{n}{end}"), 1));
    }
    match split_suffix(first) {
        ("St", end)
            if end.starts_with('.')
                && prev.is_some_and(capitalized)
                && next.is_none_or(|(body, _)| !capitalized(body)) =>
        {
            let end = if next.is_some() { &end[1..] } else { end };
            Some((format!("Street{end}"), 1))
        }
        ("fl", ".") if next.is_some_and(|(body, _)| body == "oz") => {
            let end = next?.1;
            Some((
                format!("fluid ounces{}", end.strip_prefix('.').unwrap_or(end)),
                2,
            ))
        }
        ("fl", end) if prev.is_some_and(floor_number) => {
            Some((format!("floor{}", end.strip_prefix('.').unwrap_or(end)), 1))
        }
        ("Est", ".")
            if next.is_some_and(|(b, _)| b.len() == 4 && b.bytes().all(|c| c.is_ascii_digit())) =>
        {
            Some(("Established".into(), 1))
        }
        _ => None,
    }
}

/// The words a Roman numeral is a number after, capitalized as in a title: "Chapter IV", "World
/// War II". A lower case "chapter I" may be the pronoun.
const ROMAN_AFTER: &[&str] = &[
    "Chapter", "Part", "Volume", "Vol.", "Book", "Act", "Article", "Phase", "Episode", "Season",
    "War", "Section", "Appendix", "Stage", "Round", "Level", "Tier",
];

/// The value of a Roman numeral up to 89 written the usual way, "IV", "XIV"; a single letter only
/// for "I", "V" and "X".
fn roman(s: &str) -> Option<u32> {
    let value = |c| match c {
        'I' => Some(1),
        'V' => Some(5),
        'X' => Some(10),
        'L' => Some(50),
        _ => None,
    };
    let values = s.chars().map(value).collect::<Option<Vec<u32>>>()?;
    let n = values
        .iter()
        .enumerate()
        .fold(0, |n, (i, &v)| match values.get(i + 1) {
            Some(&w) if w > v => n - v as i32,
            _ => n + v as i32,
        });
    let n = u32::try_from(n).ok().filter(|n| (1..90).contains(n))?;
    let tens = ["", "X", "XX", "XXX", "XL", "L", "LX", "LXX", "LXXX"][n as usize / 10];
    let ones = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX"][n as usize % 10];
    (format!("{tens}{ones}") == s && s != "L").then_some(n)
}

/// Whether `word` names a floor: "3rd", "ground", "top".
fn floor_number(word: &str) -> bool {
    let word = word.to_lowercase();
    let ordinal = ["st", "nd", "rd", "th"].iter().any(|s| {
        word.strip_suffix(s)
            .is_some_and(|n| !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()))
    });
    ordinal
        || matches!(
            word.as_str(),
            "ground" | "top" | "first" | "second" | "third" | "fourth"
        )
}

/// "Lt Col" as "Lieutenant Colonel".
fn ranks(words: &[&str]) -> Option<(String, usize)> {
    let [first, second, ..] = words else {
        return None;
    };
    let (rank, suffix) = split_suffix(second);
    (*first == "Lt" && rank == "Col").then(|| (format!("Lieutenant Colonel{suffix}"), 2))
}

fn elongations(word: &str) -> Option<String> {
    let (body, suffix) = split_suffix(word);
    let chars: Vec<char> = body.chars().collect();
    let stretched = |c: char| "aeiouyhw".contains(c.to_ascii_lowercase());
    if !chars.iter().all(char::is_ascii_alphabetic)
        || chars.iter().all(char::is_ascii_uppercase)
        || !chars
            .windows(3)
            .any(|w| w[0] == w[1] && w[1] == w[2] && stretched(w[0]))
    {
        return None;
    }
    let mut out = String::new();
    for (i, &c) in chars.iter().enumerate() {
        let run = i >= 1 && chars[i - 1] == c && stretched(c);
        let long = chars[i.saturating_sub(2)..(i + 3).min(chars.len())]
            .windows(3)
            .any(|w| w.iter().all(|&x| x == c));
        if !(run && long) {
            out.push(c);
        }
    }
    Some(format!("{out}{suffix}"))
}

// ---- dates and times ----

#[derive(Clone, Copy)]
struct Date<'a> {
    day: usize,
    month: usize,
    year: Option<&'a str>,
}

/// `s` as a number when it is one to `max` digits.
fn number(s: &str, max: usize) -> Option<usize> {
    (s.len() <= max && all_digits(s))
        .then(|| s.parse().ok())
        .flatten()
}

/// A day of `month`, which must exist.
fn date(day: usize, month: usize, year: Option<&str>) -> Option<Date<'_>> {
    const LENGTHS: [usize; 12] = [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let length = *LENGTHS.get(month.checked_sub(1)?)?;
    (1..=length)
        .contains(&day)
        .then_some(Date { day, month, year })
}

/// A year of four digits from 1000 to 2999.
fn year(s: &str) -> Option<&str> {
    (s.len() == 4 && all_digits(s) && (s.starts_with('1') || s.starts_with('2'))).then_some(s)
}

/// A whole date with its year: ISO "2026-03-14", and "14.03.2026" or "14/3/2026".
fn full(body: &str) -> Option<Date<'_>> {
    let mut parts = body.split('-');
    if let (Some(y), Some(m), Some(d), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    {
        if m.len() == 2 && d.len() == 2 {
            return date(number(d, 2)?, number(m, 2)?, Some(year(y)?));
        }
        return None;
    }
    let separator = if body.contains('/') { '/' } else { '.' };
    let mut parts = body.split(separator);
    match (parts.next(), parts.next(), parts.next(), parts.next()) {
        (Some(d), Some(m), Some(y), None) => date(number(d, 2)?, number(m, 2)?, Some(year(y)?)),
        _ => None,
    }
}

/// A day and month with a slash, "23/9". "24/7" is round the clock.
fn slashed(body: &str) -> Option<Date<'_>> {
    let (d, m) = body.split_once('/')?;
    let date = date(number(d, 2)?, number(m, 2)?, None)?;
    (body != "24/7").then_some(date)
}

/// An English time on the hour before "am" or "pm", "9:00 am", read "9 am".
fn hour_before_meridiem(words: &[&str]) -> Option<(String, usize)> {
    let [word, next, ..] = words else { return None };
    let hour = number(word.strip_suffix(":00")?, 2).filter(|h| (1..=12).contains(h))?;
    meridiem(split_suffix(next).0).then(|| (hour.to_string(), 1))
}

/// Whether `s` is "am" or "pm", in any case, with or without points.
fn meridiem(s: &str) -> bool {
    matches!(
        s.to_lowercase().as_str(),
        "am" | "pm" | "a.m" | "p.m" | "a.m." | "p.m."
    )
}

/// The words after which an English time on the hour is a time of day, "at 10:00".
const AT: &[&str] = &[
    "at", "by", "until", "till", "before", "after", "since", "from", "between",
];

/// Time zones read letter by letter after a time, "17:00 CET".
const ZONES: &[&str] = &[
    "CET", "CEST", "UTC", "GMT", "BST", "EST", "EDT", "PST", "PDT", "CST", "CDT", "MST", "MDT",
    "IST", "JST", "AEST", "AEDT",
];

/// An English time and the time zone after it. A time with seconds, "2:03:45", is read "2 oh 3
/// 45". On the hour, 13 to 23 are read "18 hundred", "00:00" "midnight" and an hour with a
/// leading zero "oh 6 hundred"; 1 to 12 are read "10 o'clock" after "at", "by", "until" and the
/// like, before a time zone, or before "to" or "and" and another time. Elsewhere "10:00" stays,
/// as it may be a duration ("set a timer to 5:00").
fn time(prev: Option<&str>, words: &[&str]) -> Option<(String, usize)> {
    let (body, end) = split_suffix(words.first()?);
    let next = words.get(1).map(|w| split_suffix(w));
    if next.is_some_and(|(b, _)| meridiem(b)) {
        return None;
    }
    let zone = next.filter(|(b, _)| end.is_empty() && ZONES.contains(b));
    let mut parts = body.split(':');
    let (hour, minutes, seconds) = (parts.next()?, parts.next()?, parts.next());
    let h = number(hour, 2)?;
    let sixty = |s: &str| s.len() == 2 && number(s, 2).is_some_and(|n| n < 60);
    if !sixty(minutes) || parts.next().is_some() || seconds.is_some_and(|s| !sixty(s)) {
        return None;
    }
    let oh = |s: &str| match s.strip_prefix('0') {
        Some(d) => format!("oh {d}"),
        None => s.to_string(),
    };
    let then = words.get(2).map(|w| split_suffix(w).0);
    let paired = end.is_empty()
        && next.is_some_and(|(b, _)| ["to", "and", "until"].contains(&b.to_lowercase().as_str()))
        && then.is_some_and(|t| {
            t.split_once(':')
                .is_some_and(|(h, m)| number(h, 2).is_some() && sixty(m))
        });
    let after_at = prev.is_some_and(|p| AT.contains(&split_suffix(p).0.to_lowercase().as_str()));
    let read = match (seconds, minutes, h) {
        (Some(seconds), _, _) => format!("{h} {} {}", oh(minutes), oh(seconds)),
        (None, "00", 0) => "midnight".into(),
        (None, "00", 13..=23) => format!("{h} hundred"),
        (None, "00", 1..=12) if after_at || paired || zone.is_some() => format!("{h} o'clock"),
        (None, "00", 1..=9) if hour.starts_with('0') => format!("oh {h} hundred"),
        _ if zone.is_some() && h <= 23 => body.to_string(),
        _ => return None,
    };
    match zone {
        Some((zone, zone_end)) => {
            let spelled: Vec<String> = zone.chars().map(String::from).collect();
            Some((format!("{read} {}{zone_end}", spelled.join(" ")), 2))
        }
        None => Some((format!("{read}{end}"), 1)),
    }
}

/// A range of English dates without a year whose second date shows they are day first: "01/07
/// to 30/09" read "the 1st of July to the 30th of September".
fn date_range(words: &[&str]) -> Option<(String, usize)> {
    let [first, to, second, ..] = words else {
        return None;
    };
    let (from, ..) = two_digit_month(first)?;
    let (body, end) = split_suffix(second);
    let (until, ..) = two_digit_month(body).filter(|(d, _)| d.day > 12)?;
    let to = split_suffix(to).0;
    (["to", "until"].contains(&to) && split_suffix(first).1.is_empty()).then(|| {
        (
            format!(
                "{} {to} {}{end}",
                english_date(from, None),
                english_date(until, None)
            ),
            3,
        )
    })
}

/// A day and month with a slash and a month of two digits, "23/09", and what follows it.
fn two_digit_month(word: &str) -> Option<(Date<'_>, &str)> {
    let (body, end) = split_suffix(word);
    let date = slashed(body)?;
    (body.split_once('/')?.1.len() == 2).then_some((date, end))
}

/// An English date: "the 14th of March 2026", "the 23rd of September".
fn english_date(date: Date, year: Option<&str>) -> String {
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    let Date { day, month, .. } = date;
    let th = match day {
        1 | 21 | 31 => "st",
        2 | 22 => "nd",
        3 | 23 => "rd",
        _ => "th",
    };
    let date = format!("the {day}{th} of {}", MONTHS[month - 1]);
    year.map_or(date.clone(), |year| format!("{date} {year}"))
}

/// English dates, read "the 14th of March 2026", which the models read as a code, and a time
/// on the hour joined to "am" or "pm", "9:00am" read "9 am". A date with points, "15.11.2026",
/// is always day first. One with slashes only when that is sure: the day is past 12,
/// "14/03/2026", or the same as the month, "03/03/2027", as "04/05/2026" may be American. A day
/// and month without a year are read on the same terms when the month has two digits, "23/09",
/// so that a fraction, "3/4", stays. ISO dates, "2026-03-14", only from 1900 to 2099, so that
/// codes of the same shape stay.
fn date_or_hour(word: &str) -> Option<String> {
    let (body, end) = split_suffix(word);
    // "9:00am", "9:00p.m."
    if let Some(at) = body.find(":00")
        && meridiem(&body[at + 3..])
        && let Some(hour) = number(&body[..at], 2).filter(|h| (1..=12).contains(h))
    {
        return Some(format!("{hour} {}{end}", &body[at + 3..]));
    }
    // "23/09", "10/10".
    if let Some((date, _)) = two_digit_month(body)
        && (date.day > 12 || date.day == date.month)
    {
        return Some(format!("{}{end}", english_date(date, None)));
    }
    if body.contains('-') && !(body.starts_with("19") || body.starts_with("20")) {
        return None;
    }
    let date = full(body)?;
    if body.contains('/') && date.day <= 12 && date.day != date.month {
        return None;
    }
    Some(format!("{}{end}", english_date(date, date.year)))
}
