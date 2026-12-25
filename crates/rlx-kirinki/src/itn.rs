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

//! Numbers as they are written: "twenty five dollars" to "$25", "seven fifteen pm" to "7:15 PM".
//!
//! Port of the authors' `offline_itn.py` (Apache-2.0, Feanor Labs), rule for rule and in its
//! order, with its patterns.

use std::sync::OnceLock;

use crate::re::{Match, Regex, is_space, is_word};

const DIGIT: &str = "(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)";
const NONZERO: &str = "(?:one|two|three|four|five|six|seven|eight|nine)";
const TEENS: &str =
    "ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen";
const TENS: &str = "twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety";
const HOUR: &str = "(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)";
const STREET: &str = "(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Court|Ct|Drive|Dr|Boulevard|Blvd|Way|\
                      Place|Pl|Parkway|Pkwy|Circle|Cir|Trail|Trl)";
const MONTHS: &str = "january|february|march|april|may|june|july|august|september|october|\
                      november|december";
const ORDINALS: [&str; 20] = [
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
    "eleventh",
    "twelfth",
    "thirteenth",
    "fourteenth",
    "fifteenth",
    "sixteenth",
    "seventeenth",
    "eighteenth",
    "nineteenth",
    "twentieth",
];
/// Words that take a small number before them in digits.
const UNITS: &[&str] = &[
    "seconds",
    "second",
    "minutes",
    "minute",
    "hours",
    "hour",
    "miles",
    "mile",
    "feet",
    "foot",
    "inches",
    "inch",
    "pounds",
    "grams",
    "kilograms",
    "meters",
    "kilometers",
    "gb",
    "mb",
    "kb",
    "tb",
    "ms",
    "hz",
    "khz",
    "px",
];
/// Words that no address or domain begins with.
const NOT_A_NAME: &[&str] = &[
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of", "in", "on", "for",
    "with", "by", "from", "or", "and", "but", "if", "it", "we", "he", "she", "they", "you", "i",
    "this", "that", "look", "looking", "meet", "meeting", "back", "live", "work", "working",
    "stay", "staying", "start", "starting", "end", "ending", "arrived", "arrive",
];
const NOT_A_PATH: &[&str] = &[
    "and", "or", "yes", "no", "true", "false", "he", "she", "they", "him", "her", "his", "it", "a",
    "an", "the", "to", "in", "on", "at", "for", "with", "by", "of", "is", "are", "was", "were",
    "be", "if", "so", "not", "this", "that", "either", "neither", "both",
];
/// After these (and [`UNITS`]) "at three fifteen" is no time.
const NOT_A_TIME: &[&str] = &[
    "hundred",
    "thousand",
    "million",
    "billion",
    "percent",
    "dollars",
    "dollar",
    "cents",
    "cent",
    "days",
    "day",
    "weeks",
    "week",
    "months",
    "month",
    "years",
    "year",
    "requests",
    "commits",
    "people",
    "items",
    "times",
    "blocks",
    "floors",
    "rooms",
    "street",
    "st",
    "avenue",
    "ave",
    "road",
    "rd",
    "lane",
    "ln",
    "court",
    "ct",
    "drive",
    "dr",
    "boulevard",
    "blvd",
    "way",
    "place",
    "pl",
];

fn place(word: &str, list: &str) -> Option<i64> {
    list.split('|').position(|w| w == word).map(|i| i as i64)
}

/// "oh" and "zero" to "nine".
fn digit(w: &str) -> Option<i64> {
    match w {
        "oh" | "zero" => Some(0),
        _ => place(w, "zero|one|two|three|four|five|six|seven|eight|nine"),
    }
}
fn teen(w: &str) -> Option<i64> {
    place(w, TEENS).map(|i| i + 10)
}
fn ten(w: &str) -> Option<i64> {
    place(w, TENS).map(|i| 10 * i + 20)
}
fn scale(w: &str) -> Option<i64> {
    match w {
        "hundred" => Some(100),
        "thousand" => Some(1_000),
        "million" => Some(1_000_000),
        "billion" => Some(1_000_000_000),
        _ => None,
    }
}

struct Rules {
    email: Regex,
    domain: Regex,
    doctor: Regex,
    phone10: Regex,
    phone7: Regex,
    hash: Regex,
    labelled: Regex,
    quarter: Regex,
    small: Regex,
    version: Regex,
    version_int: Regex,
    percent_point: Regex,
    percent: Regex,
    dollars_cents: Regex,
    dollars_scale: Regex,
    dollars: Regex,
    point: Regex,
    time: Regex,
    hour: Regex,
    at_time: Regex,
    at_hour: Regex,
    street: Regex,
    digits: Regex,
    code: Regex,
    month: Regex,
    ordinal: Regex,
    number: Regex,
    slash: Regex,
    noon: Regex,
    range: Regex,
}

impl Rules {
    fn new() -> Rules {
        let small = format!("(?:[\\s-]+{NONZERO})?");
        let two = format!("(?:{TEENS}|(?:{TENS}){small})");
        let minute = format!("(?:oh\\s+{NONZERO}|{TEENS}|(?:twenty|thirty|forty|fifty){small})");
        let unit = "zero|one|two|three|four|five|six|seven|eight|nine";
        let num = format!(
            "(?:(?:a\\s+)?(?:hundred|thousand|million|billion)|{unit}|{TEENS}|{TENS})\
             (?:[\\s-]+(?:and[\\s-]+)?(?:{unit}|{TEENS}|{TENS}|hundred|thousand|million|billion))*"
        );
        let run = format!(
            "(?:{DIGIT}(?:[\\s,-]+{DIGIT}){{2,7}}|{two}[\\s-]+(?:oh\\s+{NONZERO}|{two})|\
             {NONZERO}[\\s-]+(?:oh\\s+{NONZERO}|{two}))"
        );
        let digits = format!("{DIGIT}(?:\\s+{DIGIT})*");
        let spoken = |n: usize| vec![format!("({DIGIT})"); n].join("(?:[\\s,-]+)");
        let nth = "first|second|third|fourth|fifth|sixth|seventh|eighth|ninth";
        let ordinals = format!("{}|thirtieth", ORDINALS.join("|"));
        let any = |p: String, needs: &'static [&'static str]| Regex::new(&p, true, needs);
        let exact = |p: String, needs: &'static [&'static str]| Regex::new(&p, false, needs);
        Rules {
            email: any(
                "\\b([A-Za-z][A-Za-z0-9._-]{1,30})\\s+at\\s+([A-Za-z][A-Za-z0-9-]{1,30})\\s+dot\\s+\
                 (com|org|net|io|ai|dev|app|edu|gov|co)\\b"
                    .into(),
                &["dot"],
            ),
            domain: any(
                "(?<!@)\\b([A-Za-z][A-Za-z0-9_-]{1,30})(?:\\s+dot\\s+([A-Za-z][A-Za-z0-9_-]{1,30}))?\
                 \\s+dot\\s+(com|org|net|io|ai|co|dev|app|edu|gov|ts|tsx|js|jsx|py|swift|rs|go|json|\
                 yaml|yml|toml|md|sql|sh|html|css)\\b"
                    .into(),
                &["dot"],
            ),
            doctor: exact("\\bDoctor\\s+([A-Z][A-Za-z'-]{1,30})\\b".into(), &["doctor"]),
            phone10: any(format!("\\b{}\\b", spoken(10)), &[]),
            phone7: any(
                format!(
                    "\\b(number(?:\\s+is)?|phone(?:\\s+is)?|fax(?:\\s+is)?|call|text|dial)\\s+{}\\b",
                    spoken(7)
                ),
                &["number", "phone", "fax", "call", "text", "dial"],
            ),
            hash: any(
                format!("\\b(?:hash|pound)\\s+({run}|{num})\\b"),
                &["hash", "pound"],
            ),
            labelled: any(
                format!(
                    "\\b(invoice|order|ticket|issue|case|confirmation|ext|extension|pin|port|code)\\s+\
                     (?:(number|hash|pound)\\s+)?({run})\\b"
                ),
                &[],
            ),
            quarter: exact("\\b(Q)\\s+(one|two|three|four)\\b".into(), &["q"]),
            small: any(
                format!(
                    "\\b(version|build|terminal|gate|tier|phase|step|part|chapter|room|floor)\\s+\
                     ({NONZERO})(?!\\s+point\\b)\\b"
                ),
                &[],
            ),
            version: any(
                format!(
                    "\\b(v)\\s+({num})\\s+point\\s+((?:zero|oh|one|two|three|four|five|six|seven|\
                     eight|nine|{num})(?:\\s+{DIGIT})*)\\b"
                ),
                &["point"],
            ),
            version_int: any(
                "\\b(v)\\s+(one|two|three|four|five|six|seven|eight|nine|ten)\\b".into(),
                &["v"],
            ),
            percent_point: any(
                format!("\\b({num})\\s+point\\s+({digits}|{num})\\s+percent\\b"),
                &["percent"],
            ),
            percent: any(format!("\\b({num})\\s+percent\\b"), &["percent"]),
            dollars_cents: any(
                format!("\\b({num})\\s+dollars?(?:\\s+and)?\\s+({num})\\s+cents?\\b"),
                &["cent"],
            ),
            dollars_scale: any(
                format!(
                    "\\b({num})\\s+point\\s+({DIGIT}+(?:\\s+{DIGIT})*)\\s+\
                     (thousand|million|billion)\\s+dollars?\\b"
                ),
                &["dollar"],
            ),
            dollars: any(format!("\\b({num})\\s+dollars?\\b"), &["dollar"]),
            point: any(
                format!("\\b({num})\\s+point\\s+({digits})\\b"),
                &["point"],
            ),
            time: any(
                format!("\\b({HOUR})\\s+({minute})\\s*(a\\.?m\\.?|p\\.?m\\.?)\\b"),
                &["am", "pm", "a.m", "p.m"],
            ),
            hour: any(
                format!("\\b({HOUR})\\s+(a\\.?m\\.?|p\\.?m\\.?)\\b"),
                &["am", "pm", "a.m", "p.m"],
            ),
            at_time: any(
                format!(
                    "\\b(at|around|by|until|till|before|after)\\s+({HOUR})\\s+({minute})\\b"
                ),
                &[],
            ),
            at_hour: any(format!("\\b(at|around)\\s+({HOUR})(?=[.,?!]|$)"), &[]),
            street: exact(
                format!("\\b({run})\\s+([A-Z][a-z]+(?:\\s+[A-Z][a-z]+)?\\s+{STREET})\\b"),
                &["st", "ave", "r", "l", "ct", "d", "b", "way", "p", "cir", "tr"],
            ),
            digits: any(format!("\\b({DIGIT}(?:[\\s-]+{DIGIT}){{2,7}})\\b"), &[]),
            code: any(format!("\\b({NONZERO})\\s+({two})\\b"), &[]),
            month: any(
                format!(
                    "\\b({MONTHS})\\s+(?:the\\s+)?((?:twenty|thirty)[\\s-]+(?:{nth})|{ordinals})\\b"
                ),
                &[],
            ),
            ordinal: any(format!("\\b({TENS})[\\s-]+({nth})\\b"), &[]),
            number: any(format!("\\b({num})\\b"), &[]),
            slash: any(
                "\\b([A-Za-z][A-Za-z0-9_-]{1,24})\\s+slash\\s+(\\d{2,4}|[A-Za-z0-9_-]{2,24})\\b".into(),
                &["slash"],
            ),
            noon: any("(?:a\\.?m\\.?|p\\.?m\\.?)\\b".into(), &[]),
            range: any(
                "(?:or|to)\\s+(?:one|two|three|four|five|six|seven|eight|nine|ten)\\b".into(),
                &[],
            ),
        }
    }
}

/// The lower-case parts of `s` between spaces, hyphens and, if so asked, commas.
fn parts(s: &str, commas: bool) -> Vec<String> {
    s.to_lowercase()
        .split(|c| is_space(c) || c == '-' || commas && c == ',')
        .filter(|t| !t.is_empty())
        .map(str::to_string)
        .collect()
}

/// A spoken whole number; `None` if it is none or can be read in two ways.
fn number(phrase: &str) -> Option<i64> {
    let mut words = parts(phrase, false);
    words.retain(|t| t != "and");
    if words.first()? == "a" && words.len() >= 2 && scale(&words[1]).is_some() {
        words[0] = "one".into();
    }
    let t: Vec<&str> = words.iter().map(|w| &w[..]).collect();
    // years: "twenty twenty six", "nineteen ninety nine", "nineteen oh four"
    let century = match t[0] {
        "nineteen" => Some(1900),
        "twenty" => Some(2000),
        _ => None,
    };
    if let Some(c) = century {
        let rest = match t[1..] {
            [a] => ten(a).or(teen(a)),
            ["oh", b] => digit(b),
            [a, b] if b != "oh" => ten(a).zip(digit(b)).map(|(a, b)| a + b),
            _ => None,
        };
        if let Some(r) = rest {
            return Some(c + r);
        }
    }
    let (mut total, mut current) = (0i64, 0i64);
    for w in t {
        if w == "oh" {
            return None;
        }
        if let Some(d) = digit(w) {
            if current % 10 != 0 && current < 100 {
                return None;
            }
            current += d;
        } else if let Some(d) = teen(w).or(ten(w)) {
            if current % 100 != 0 {
                return None;
            }
            current += d;
        } else if w == "hundred" {
            current = match current {
                0 => 100,
                c if c < 100 => c * 100,
                _ => return None,
            };
        } else {
            let s = scale(w)?;
            total = total.checked_add(current.max(1).checked_mul(s)?)?;
            current = 0;
        }
    }
    total.checked_add(current)
}

/// "four", "two five" to "4.25".
fn decimal(whole: &str, part: &str) -> Option<String> {
    let whole = number(whole)?;
    let words = parts(part, false);
    if words.is_empty() {
        return None;
    }
    let digits: Option<String> = words
        .iter()
        .map(|w| digit(w).map(|d| d.to_string()))
        .collect();
    if let Some(d) = digits {
        return Some(format!("{whole}.{d}"));
    }
    let n = number(part).filter(|n| (0..1000).contains(n))?;
    Some(format!("{whole}.{n}"))
}

fn thousands(n: i64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn dollars(n: i64, cents: Option<i64>) -> String {
    if let Some(c) = cents {
        let n = if n >= 10_000 {
            thousands(n)
        } else {
            n.to_string()
        };
        return format!("${n}.{c:02}");
    }
    if n >= 1_000_000 && n % 1_000_000 == 0 {
        return format!("${} million", n / 1_000_000);
    }
    format!(
        "${}",
        if n >= 1_000 {
            thousands(n)
        } else {
            n.to_string()
        }
    )
}

fn suffixed(n: i64) -> String {
    let end = match (n % 100, n % 10) {
        (11..=13, _) => "th",
        (_, 1) => "st",
        (_, 2) => "nd",
        (_, 3) => "rd",
        _ => "th",
    };
    format!("{n}{end}")
}

fn ordinal(text: &str) -> Option<String> {
    let words = parts(text, false);
    let one = |w: &str| match w {
        "thirtieth" => Some(30),
        _ => ORDINALS.iter().position(|o| *o == w).map(|i| i as i64 + 1),
    };
    match &words[..] {
        [w] => one(w).map(suffixed),
        [a, b] => Some(suffixed(ten(a)? + one(b)?)),
        _ => None,
    }
}

/// "four eight one nine" to 4819, "twelve forty" to 1240, "two fourteen" to 214.
fn digits(phrase: &str) -> Option<String> {
    let words = parts(phrase, true);
    let t: Vec<&str> = words.iter().map(|w| &w[..]).collect();
    if t.len() >= 3
        && let Some(d) = t.iter().map(|w| digit(w).map(|d| d.to_string())).collect()
    {
        return Some(d);
    }
    let two = |t: &[&str]| match *t {
        [a] => teen(a).or(ten(a)),
        [a, b] if b != "oh" => ten(a).zip(digit(b)).map(|(a, b)| a + b),
        _ => None,
    };
    let second = |t: &[&str]| match *t {
        ["oh", b] if b != "oh" && digit(b).is_some() => digit(b).map(|d| format!("0{d}")),
        _ => two(t).map(|v| format!("{v:02}")),
    };
    if let Some(d) = t.first().filter(|w| **w != "oh").and_then(|w| digit(w))
        && let Some(s) = second(&t[1..])
    {
        return Some(format!("{d}{s}"));
    }
    for i in [1, 2] {
        if i < t.len()
            && let (Some(a), Some(b)) = (two(&t[..i]), second(&t[i..]))
        {
            return Some(format!("{a}{b}"));
        }
    }
    number(phrase).map(|n| n.to_string())
}

fn is_in(w: &str, list: &[&str]) -> bool {
    list.contains(&&w.to_lowercase()[..])
}

/// Where the text goes on after a match and its spaces.
fn after(m: &Match) -> usize {
    let rest = m.text[m.end..].iter();
    m.end + rest.take_while(|c| is_space(**c)).count()
}

/// The word of Latin letters that follows a match.
fn next_word(m: &Match) -> String {
    let rest = &m.text[after(m)..];
    let n = rest.iter().take_while(|c| c.is_ascii_alphabetic()).count();
    if rest.get(n).is_some_and(|c| is_word(*c)) {
        return String::new();
    }
    rest[..n].iter().map(|c| c.to_ascii_lowercase()).collect()
}

/// The last word before a match and where it begins.
fn word_before(text: &[char]) -> (String, usize) {
    let end = text
        .iter()
        .rposition(|c| !is_space(*c))
        .map_or(0, |i| i + 1);
    let from = text[..end]
        .iter()
        .rposition(|c| !is_word(*c))
        .map_or(0, |i| i + 1);
    let w: String = text[from..end].iter().collect();
    (w.to_lowercase(), from)
}

/// A clock time from its spoken hour and minute.
fn clock(hour: &str, minute: &str) -> Option<String> {
    let h = number(hour).filter(|h| (1..=12).contains(h))?;
    let words = parts(minute, false);
    let m = match &words[..] {
        [oh, d] if oh == "oh" => digit(d)?,
        _ => number(minute)?,
    };
    (0..60).contains(&m).then(|| format!("{h}:{m:02}"))
}

fn noon(m: &str) -> String {
    m.replace('.', "").to_uppercase()
}

/// Rewrites the spoken numbers, amounts, times, dates, codes and web names of an English text.
pub fn format_numbers(text: &str) -> String {
    static RULES: OnceLock<Rules> = OnceLock::new();
    if text.chars().all(is_space) {
        return text.to_string();
    }
    let r = RULES.get_or_init(Rules::new);
    let t: Vec<char> = text.chars().collect();

    // names and titles
    let t = r.email.replace(t, |m| {
        let (user, host) = (m.group(1), m.group(2));
        let no = is_in(&user, NOT_A_NAME) || is_in(&host, NOT_A_NAME);
        (!no).then(|| format!("{user}@{host}.{}", m.group(3)).to_lowercase())
    });
    let t = r.domain.replace(t, |m| {
        let (a, b) = (m.group(1), m.get(2));
        if is_in(&a, NOT_A_NAME) || b.as_ref().is_some_and(|b| is_in(b, NOT_A_NAME)) {
            return None;
        }
        let b = b.map_or(String::new(), |b| format!(".{b}"));
        Some(format!("{a}{b}.{}", m.group(3)).to_lowercase())
    });
    let t = r.doctor.replace(t, |m| Some(format!("Dr. {}", m.group(1))));

    // telephone numbers
    let spoken = |m: &Match, from: usize, n: usize| -> Option<String> {
        (from..from + n)
            .map(|i| digit(&m.group(i).to_lowercase()).map(|d| d.to_string()))
            .collect()
    };
    let t = r.phone10.replace(t, |m| {
        let d = spoken(m, 1, 10)?;
        Some(format!("({}) {}-{}", &d[..3], &d[3..6], &d[6..]))
    });
    let t = r.phone7.replace(t, |m| {
        let d = spoken(m, 2, 7)?;
        Some(format!("{} {}-{}", m.group(1), &d[..3], &d[3..]))
    });

    // numbers with a label
    let t = r
        .hash
        .replace(t, |m| Some(format!("#{}", digits(&m.group(1))?)));
    let t = r.labelled.replace(t, |m| {
        let hash = m.get(2).is_some_and(|s| is_in(&s, &["hash", "pound"]));
        let hash = if hash { "#" } else { "" };
        Some(format!("{} {hash}{}", m.group(1), digits(&m.group(3))?))
    });
    let one = |m: &Match| digit(&m.group(2).to_lowercase());
    let t = r.quarter.replace(t, |m| Some(format!("Q{}", one(m)?)));
    let t = r
        .small
        .replace(t, |m| Some(format!("{} {}", m.group(1), one(m)?)));
    let t = r.version.replace(t, |m| {
        Some(format!("v{}", decimal(&m.group(2), &m.group(3))?))
    });
    let t = r
        .version_int
        .replace(t, |m| Some(format!("v{}", number(&m.group(2))?)));

    // parts of a hundred, money, decimals
    let t = r
        .percent_point
        .replace(t, |m| Some(decimal(&m.group(1), &m.group(2))? + "%"));
    let t = r
        .percent
        .replace(t, |m| Some(format!("{}%", number(&m.group(1))?)));
    let t = r.dollars_cents.replace(t, |m| {
        let (d, c) = (number(&m.group(1))?, number(&m.group(2))?);
        (0..100).contains(&c).then(|| dollars(d, Some(c)))
    });
    let t = r.dollars_scale.replace(t, |m| {
        let n = decimal(&m.group(1), &m.group(2))?;
        Some(format!("${n} {}", m.group(3).to_lowercase()))
    });
    let t = r
        .dollars
        .replace(t, |m| Some(dollars(number(&m.group(1))?, None)));
    let t = r.point.replace(t, |m| decimal(&m.group(1), &m.group(2)));

    // times
    let no_time = |m: &Match| {
        let w = next_word(m);
        is_in(&w, UNITS) || is_in(&w, NOT_A_TIME) || r.noon.at(m.text, after(m)).is_some()
    };
    let t = r.time.replace(t, |m| {
        Some(format!(
            "{} {}",
            clock(&m.group(1), &m.group(2))?,
            noon(&m.group(3))
        ))
    });
    let t = r.hour.replace(t, |m| {
        Some(format!("{} {}", number(&m.group(1))?, noon(&m.group(2))))
    });
    let t = r.at_time.replace(t, |m| {
        if no_time(m) {
            return None;
        }
        Some(format!(
            "{} {}",
            m.group(1),
            clock(&m.group(2), &m.group(3))?
        ))
    });
    let t = r.at_hour.replace(t, |m| {
        Some(format!("{} {}", m.group(1), number(&m.group(2))?))
    });

    // addresses and codes
    let t = r.street.replace(t, |m| {
        Some(format!("{} {}", digits(&m.group(1))?, m.group(2)))
    });
    let t = r.digits.replace(t, |m| {
        let counts = &[
            "hundred", "thousand", "million", "billion", "percent", "dollars", "dollar",
        ];
        (!is_in(&next_word(m), counts)).then(|| digits(&m.group(1)))?
    });
    let t = r.code.replace(t, |m| {
        let (before, _) = word_before(&m.text[..m.start]);
        let at = &["at", "around", "by", "until", "till", "before", "after"];
        // "at" must end the text before, with no mark after it
        let at = is_in(&before, at);
        (!at && !no_time(m)).then(|| digits(&m.group(0)))?
    });

    // dates and ordinals
    let t = r.month.replace(t, |m| {
        Some(format!("{} {}", m.group(1), ordinal(&m.group(2))?))
    });
    let t = r.ordinal.replace(t, |m| ordinal(&m.group(0)));

    // what is left of 10 or more, years, and 2 to 9 before a unit
    let t = r.number.replace(t, |m| {
        let raw = m.group(1);
        let lower = raw.to_lowercase();
        let words: Vec<&str> = lower.split(is_space).filter(|w| !w.is_empty()).collect();
        let bare = match words[..] {
            [w] => scale(w).is_some(),
            ["a", w] => scale(w).is_some(),
            _ => false,
        };
        // "one or two", "two to three"
        let next = after(m);
        if bare || r.range.at(m.text, next).is_some() {
            return None;
        }
        let (or, at) = word_before(&m.text[..m.start]);
        if is_in(&or, &["or", "to"]) && at > 0 && is_space(m.text[at - 1]) {
            let (w, _) = word_before(&m.text[..at]);
            if w != "oh" && w != "zero" && digit(&w).is_some() {
                return None;
            }
        }
        if lower == "one hundred" && lowercase_at(m.text, next, "percent") {
            return None;
        }
        let n = number(&raw)?;
        if n >= 10 {
            let year = (1900..=2099).contains(&n) && matches!(parts(&raw, false).len(), 2 | 3);
            return Some(if year || n < 10_000 {
                n.to_string()
            } else {
                thousands(n)
            });
        }
        (n >= 2 && is_in(&next_word(m), UNITS)).then(|| n.to_string())
    });

    let t = r.slash.replace(t, |m| {
        let (a, b) = (m.group(1), m.group(2));
        let no = is_in(&a, NOT_A_PATH) || is_in(&b, NOT_A_PATH);
        (!no).then(|| format!("{a}/{b}"))
    });
    t.into_iter().collect()
}

fn lowercase_at(text: &[char], at: usize, word: &str) -> bool {
    let rest: String = text[at..].iter().take(word.len()).collect();
    rest.to_lowercase() == word
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pairs written by the authors' Python (`kirinki_dump_reference.py itn`).
    #[test]
    fn as_the_authors() {
        let mut n = 0;
        for l in include_str!("../tests/fixtures/itn.tsv").lines() {
            let (from, want) = l.split_once('\t').unwrap();
            assert_eq!(format_numbers(from), want, "from {from:?}");
            n += usize::from(from != want);
        }
        assert!(n > 200, "only {n} lines change");
    }

    #[test]
    fn odd_input() {
        assert_eq!(format_numbers(""), "");
        assert_eq!(format_numbers(" \t"), " \t");
        assert_eq!(
            format_numbers("\u{17f}even hours İ ß \u{0}"),
            "\u{17f}even hours İ ß \u{0}"
        );
        // a long run of digits is linear work for all but the rules that need another word
        let long = "one ".repeat(20_000) + "percent";
        assert!(format_numbers(&long).starts_with("(111) 111-1111 (111)"));
        for word in ["twenty ", "nine hundred billion ", "a ", "- "] {
            format_numbers(&(word.repeat(800) + "x dollar percent point cent dot slash"));
        }
        // the longest numbers anybody says are far from the bound
        let long = "nine hundred and ninety-nine billion seven hundred and seventy-seven million \
                    three hundred and thirty-three thousand eight hundred and eighty-eight dollars \
                    and seventy-seven cents";
        assert_eq!(format_numbers(long), "$999,777,333,888.77");
    }
}
