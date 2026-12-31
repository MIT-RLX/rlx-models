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

//! Text to the words to say and the marks between them.
//!
//! Everything that is not a plain word is turned into words by rule: numbers, money, dates,
//! times, telephone numbers, units, abbreviations, initialisms, symbols, chat spellings, codes,
//! web addresses and file names. The passes and their patterns are those of dizione's
//! `normalize.py`, in the same order; each works on what the ones before it left.

use std::collections::BTreeSet;

use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::canonical_combining_class;

use super::convert::{convert, is_arpabet};
use super::numbers::*;
use super::symbols::{Phones, from_text, is_mark};
use super::tables::{Tables, When};
use crate::pattern::{Match, Pattern, is_digit, is_space, rx};

type Text = Vec<char>;

/// A word to say.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Word {
    /// Letters and apostrophes, lower case.
    pub text: String,
    /// Continues the word before it.
    pub attach: bool,
    /// As written.
    pub raw: String,
    /// Read letter by letter.
    pub spell: bool,
    /// Pronunciation given in the text.
    pub phones: Option<Phones>,
}

impl Word {
    fn new(text: impl Into<String>, raw: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            raw: raw.into(),
            ..Self::default()
        }
    }

    fn spelled(text: impl Into<String>, raw: impl Into<String>) -> Self {
        Self {
            spell: true,
            ..Self::new(text, raw)
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Token {
    Word(Word),
    Mark(char),
}

impl Token {
    fn word(&self) -> Option<&Word> {
        match self {
            Token::Word(word) => Some(word),
            Token::Mark(_) => None,
        }
    }

    fn is_mark_in(&self, marks: &str) -> bool {
        matches!(self, Token::Mark(mark) if marks.contains(*mark))
    }
}

// Private-use characters that carry decisions through the rewriting. Letters to be named sit
// between SPELL and SPELL_END; an inline pronunciation is one character, its number added to
// INLINE_BASE, between two INLINE. IS stands after the first value of a comparison, ANGLE for a
// bracket that encloses something, FORMULA for the sign that closes a formula.
const SPELL: char = '\u{e000}';
const SPELL_END: char = '\u{e001}';
const INLINE: char = '\u{e003}';
const FORMULA: char = '\u{e004}';
const ANGLE: char = '\u{e005}';
const IS: char = '\u{e006}';
const INLINE_BASE: u32 = 0xe100;
/// Inline pronunciations a text can hold: the private-use area ends there.
const INLINE_MOST: usize = 0x1800;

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
const MONTH: &str = "January|February|March|April|May|June|July|August|September|October|November|\
                     December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec";
const DAY: &str = "Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|Thurs|Thur|Tues|Mon|\
                   Tue|Wed|Thu|Fri|Sat|Sun";
const CODES: &str = "USD|EUR|GBP|JPY|INR|CHF|CAD|AUD|CNY";
const SYMBOL_WORDS: [(char, &str); 18] = [
    ('&', "and"),
    ('@', "at"),
    ('+', "plus"),
    ('=', "equals"),
    ('%', "percent"),
    ('×', "times"),
    ('÷', "divided by"),
    ('±', "plus or minus"),
    ('©', "copyright"),
    ('§', "section"),
    ('°', "degrees"),
    ('≥', "greater than or equal to"),
    ('≤', "less than or equal to"),
    ('≠', "not equal to"),
    ('≈', "approximately"),
    ('∞', "infinity"),
    ('√', "square root of"),
    ('π', "pi"),
];
/// Capitals read letter by letter although they also spell a word.
const INITIALISMS: &str = "US IT AI ID UN EU UK LA AD BC AM PM OS PE PA MA LED SAT RIP ER";
const SOUNDS: &str = "sh shh ss zz hm hmm mm tsk psst pfft hmph psh pssh";
const CLAUSE_OPENERS: &str = "if elif while when whenever where whether that because since as and or \
    but so then think thinks thought know knows say says said suppose assume means implies hence \
    thus therefore although though unless until once else also clearly obviously indeed here now \
    again first next finally similarly otherwise however moreover";
const SENTENCE_STARTERS: &str = "the he she it i we they this that there but and in on at a an if \
    when what why how who my our you then so now after before however";
const YEAR_CONTEXT: &str = "in since by from until till before after during around circa of year \
    early late mid summer winter spring fall autumn class";
const CARDINAL_AFTER: &str = "war chapter part book volume act scene section phase type class level \
    stage title article appendix world";
const LABELLED: &str = "plan vitamin grade type option class section part team group exhibit \
    appendix point model series hepatitis level";
const ROMAN: [(&str, u128); 15] = [
    ("II", 2),
    ("III", 3),
    ("IV", 4),
    ("VI", 6),
    ("VII", 7),
    ("VIII", 8),
    ("IX", 9),
    ("XI", 11),
    ("XII", 12),
    ("XIII", 13),
    ("XIV", 14),
    ("XV", 15),
    ("XVI", 16),
    ("XVIII", 18),
    ("XX", 20),
];
const LEADING_APOSTROPHE: &str = "'em 'tis 'twas 'til 'cause 'bout 'round 'n";
// Words that say what the number after them is.
const PHONE_WORDS: &str =
    "call dial ring phone telephone tel mobile cell fax hotline text sms whatsapp";
const PHONE_LINKS: &str = "to on at or us me him her them back";
const PIN_WORDS: &str = "code pin extension ext passcode password zip postcode cvv cvc otp";
const STRONG_WORDS: &str = "number id reference ref serial account tracking booking confirmation";
const WEAK_WORDS: &str = "order ticket invoice case claim policy receipt transaction parcel \
    shipment container payment reservation membership customer batch lot item job issue bug request";
const LINK_WORDS: &str = "is was are were ends ending in with starts starting begins beginning";
const NOT_COUNTED: &str = "is was has does goes ships arrives departs leaves shows needs blocks \
    remains includes contains says reads starts ends closes opens runs takes comes this his its us \
    as yes plus minus less";
const NUMBERED: &str = "ref reference serial account order invoice tracking part model phone tel \
    fax id room flight case ticket policy licence license booking customer vat tax reg registration";
const DATE_BEFORE: &str = "on dated due until till by since from before after for shipped delivered \
    arriving arrives arrive arrived expires expired ends ending starts starting begins beginning \
    monday tuesday wednesday thursday friday saturday sunday mon tue tues wed thu thur thurs fri \
    sat sun";
const CLASSIC_FRACTIONS: [u128; 11] = [2, 3, 4, 5, 6, 8, 10, 16, 32, 64, 100];
const RATIO_WORDS: &str = "ratio ratios scale odds aspect mix split proportion";
const DURATION_WORDS: &str =
    "lasted took duration runtime recording video clip track lap pace length long";
const CLOCK_WORDS: &str = "window slot open opens opening hours shift session served service \
    available booked appointment delivery arrive arrives arriving";
const CAPITAL_WORDS: &str = "IN ON AT TO OF BY OR IS AS IF NO SO WE HE MY ME DO GO UP AN AM PM BE \
    IT US THE AND FOR BUT NOT ALL";
const SHORT_WORDS: &str =
    "my to in on of go up no do me we us it is at by be so or an as if he hi ok";
const ZONES: &str = "ET|CT|MT|PT|EST|EDT|CST|CDT|MST|MDT|PST|PDT|GMT|UTC|BST|CET|CEST|IST|AEST|\
                     AEDT|JST";
const SIZES: &str = "XXXL|XXL|XXS|XL|XS|S|M|L";
const LENGTHS: &str = "mm|cm|km|m|ft|in|inch|inches|feet|foot|metres?|meters?|yards?|yd|px|pixels?";
/// Before a number these mean a version: its parts are read as whole numbers.
const VERSIONED: &str = "version|ver|release|firmware|patch|kernel|build|python|node|nodejs|ios|\
    ipados|macos|watchos|tvos|android|chrome|firefox|safari|java|php|ruby|rust|swift|kotlin|\
    golang|django|rails|react|angular|vue|docker|kubernetes|ubuntu|debian|fedora|windows|linux|\
    postgres|postgresql|mysql|redis|numpy|pytorch|tensorflow|cuda|xcode|gcc|clang|unity|minecraft|\
    typescript|bluetooth|usb|hdmi|opengl|vulkan|directx|upgrade[ds]?|update[ds]?|downgrade[ds]?";
const HALF_DAY: &str = r"(?:\s?([AaPp])\.[Mm]\.?|\s?([AaPp])[Mm]\b)";

fn listed(list: &str, word: &str) -> bool {
    list.split_ascii_whitespace().any(|w| w == word)
}

fn any_listed(list: &str, words: &[String]) -> bool {
    words.iter().any(|w| listed(list, w))
}

fn replace(text: &[char], from: &str, to: &str) -> Text {
    let from: Text = from.chars().collect();
    let (mut out, mut at) = (Vec::with_capacity(text.len()), 0);
    while at < text.len() {
        if text[at..].starts_with(&from) {
            out.extend(to.chars());
            at += from.len();
        } else {
            out.push(text[at]);
            at += 1;
        }
    }
    out
}

fn trim_start(text: &[char]) -> &[char] {
    let from = text.iter().position(|&c| !is_space(c));
    &text[from.unwrap_or(text.len())..]
}

fn trim_end(text: &[char]) -> &[char] {
    let to = text.iter().rposition(|&c| !is_space(c));
    &text[..to.map_or(0, |i| i + 1)]
}

fn all_digits(text: &str) -> bool {
    !text.is_empty() && text.chars().all(is_digit)
}

/// All cased letters, of which there is one, are capitals (`str.isupper`).
fn is_upper(text: &str) -> bool {
    text.chars().any(char::is_uppercase) && !text.chars().any(char::is_lowercase)
}

fn is_lower(text: &str) -> bool {
    text.chars().any(char::is_lowercase) && !text.chars().any(char::is_uppercase)
}

fn spelled(letters: &str) -> String {
    format!("{SPELL}{letters}{SPELL_END}")
}

/// The word a text begins with after spaces, in lower case.
fn next_word(text: &[char]) -> Option<String> {
    let found = rx!(r"\s*([A-Za-z]+)").at_start(text)?;
    Some(found.get(1).to_lowercase())
}

/// Whether what follows a full stop shows that it ends the sentence.
fn sentence_ends(following: &[char]) -> bool {
    let following = trim_start(following);
    let Some(first) = following.first() else {
        return true;
    };
    first.is_uppercase()
        && rx!(r"[A-Za-z']+")
            .at_start(following)
            .is_some_and(|m| listed(SENTENCE_STARTERS, &m.whole().to_lowercase()))
}

/// The last `count` words of the clause before `position`, in lower case.
fn words_before(text: &[char], position: usize, count: usize) -> Vec<String> {
    let near = &text[position.saturating_sub(80)..position];
    let clause = rx!("[.!?;…]\\s|[()\"]")
        .split(near)
        .pop()
        .unwrap_or_default();
    let words = rx!(r"[A-Za-z]+").all(&clause);
    let mut words: Vec<String> = words.map(|m| m.whole().to_lowercase()).collect();
    words.split_off(words.len().saturating_sub(count))
}

/// What the words before a number say it is.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Phone,
    Pin,
    /// A number, an ID, a reference.
    Strong,
    /// An order, a ticket.
    Weak,
    Enter,
}

fn identifier(text: &[char], position: usize) -> Option<Kind> {
    let words = words_before(text, position, 4);
    let last = words.last()?;
    let nearby = &words[words.len().saturating_sub(3)..words.len() - 1];
    if listed(PHONE_WORDS, last) || listed(PHONE_LINKS, last) && any_listed(PHONE_WORDS, nearby) {
        return Some(Kind::Phone);
    }
    let named = words.iter().rposition(|w| !listed(LINK_WORDS, w));
    let word = &words[named.unwrap_or(0)];
    let kinds = [
        (Kind::Phone, PHONE_WORDS),
        (Kind::Pin, PIN_WORDS),
        (Kind::Strong, STRONG_WORDS),
        (Kind::Weak, WEAK_WORDS),
    ];
    let kind = kinds.iter().find(|(_, list)| listed(list, word));
    let enter = || (last == "enter").then_some(Kind::Enter);
    kind.map(|k| k.0).or_else(enter)
}

/// "1,5" before a unit is one number; "1,250" is left as it is.
fn decimal_comma(text: &str) -> String {
    let chars: Text = text.chars().collect();
    if rx!(r"\d+,\d{1,2}").full(&chars).is_some() {
        text.replace(',', ".")
    } else {
        text.into()
    }
}

/// An accented Latin letter without its accent; other characters are left alone.
fn plain_letter(c: char, out: &mut Text) {
    if c.is_ascii() || !c.is_alphabetic() {
        out.push(c);
        return;
    }
    let form = match c {
        'ß' => "ss",
        'æ' => "ae",
        'Æ' => "Ae",
        'œ' => "oe",
        'Œ' => "Oe",
        'ø' => "o",
        'Ø' => "O",
        'đ' => "d",
        'ł' => "l",
        'Ł' => "L",
        _ => {
            let from = out.len();
            let parts = std::iter::once(c).nfkd();
            out.extend(parts.filter(|&p| canonical_combining_class(p) == 0));
            let base = &out[from..];
            if base.is_empty() || !base.iter().all(char::is_ascii_alphabetic) {
                out.truncate(from);
                out.push(c);
            }
            return;
        }
    };
    out.extend(form.chars());
}

/// One and many of a currency and of its hundredth part.
fn currency(symbol: &str) -> [&'static str; 4] {
    match symbol {
        "$" | "USD" => ["dollar", "dollars", "cent", "cents"],
        "£" | "GBP" => ["pound", "pounds", "penny", "pence"],
        "€" | "EUR" => ["euro", "euros", "cent", "cents"],
        "¥" | "JPY" => ["yen", "yen", "", ""],
        "₹" | "INR" => ["rupee", "rupees", "paisa", "paise"],
        "CHF" => ["Swiss franc", "Swiss francs", "centime", "centimes"],
        "CAD" => ["Canadian dollar", "Canadian dollars", "cent", "cents"],
        "AUD" => ["Australian dollar", "Australian dollars", "cent", "cents"],
        _ => ["yuan", "yuan", "", ""],
    }
}

fn amount(symbol: &str, whole: &str, fraction: &str, scale: &str) -> String {
    let [one, many, cent, cents] = currency(symbol);
    let point = if fraction.is_empty() { "" } else { "." };
    let number = || number_words(&format!("{whole}{point}{fraction}"));
    if !scale.is_empty() {
        let scale = match scale.to_lowercase().as_str() {
            "k" => "thousand".to_string(),
            "m" => "million".into(),
            "b" | "bn" => "billion".into(),
            "t" => "trillion".into(),
            other => other.into(),
        };
        return format!("{} {scale} {many}", number());
    }
    if !fraction.is_empty() && (fraction.chars().count() > 2 || cent.is_empty()) {
        return format!("{} {many}", number());
    }
    let change = match fraction.chars().count() {
        1 => 10 * int(fraction),
        _ => int(fraction),
    };
    let mut parts = vec![];
    if int(whole) > 0 || change == 0 {
        let unit = if int(whole) == 1 { one } else { many };
        parts.push(format!("{} {unit}", cardinal_of(whole)));
    }
    if change > 0 && !cent.is_empty() {
        parts.push(format!(
            "{} {}",
            cardinal(change),
            if change == 1 { cent } else { cents }
        ));
    }
    parts.join(" and ")
}

fn money(m: &Match<'_>) -> String {
    let part = |name| m.name(name).unwrap_or_default();
    let minus = m.name("minus").is_some() || m.name("inner").is_some();
    let whole = part("whole").replace([',', ' '], "");
    let words = amount(&part("symbol"), &whole, &part("fraction"), &part("scale"));
    format!("{}{words} ", if minus { " minus " } else { " " })
}

/// " A M" or " P M" as letters. A full stop that closes "p.m." is kept as the end of the
/// sentence only when a new one follows.
fn half_day(m: &Match<'_>, dotted: Option<String>, plain: Option<String>) -> String {
    let closes = dotted.is_some() && m.whole().ends_with('.') && sentence_ends(m.after());
    match dotted.or(plain) {
        None => String::new(),
        Some(half) => {
            let half = spelled(&format!("{}M", half.to_uppercase()));
            format!("{half}{} ", if closes { " ." } else { "" })
        }
    }
}

fn time(m: &Match<'_>) -> String {
    let (hour, minute) = (int(&m.get(1)), int(&m.get(2)));
    let second = m.maybe(3).map(|s| int(&s));
    let half = m.has(4) || m.has(5);
    let before = words_before(m.text, m.start(), 3);
    let oh = if minute < 10 { "oh " } else { "" };
    if let Some(second) = second
        && !half
        && before.last().is_none_or(|w| w != "at")
    {
        return format!(" {} ", duration(hour, minute, second)); // 2:03:45
    }
    if hour > 24 && second.is_none() && !half {
        let lasts = any_listed(DURATION_WORDS, &before)
            || next_word(m.after()).is_some_and(|w| listed(DURATION_WORDS, &w));
        if lasts {
            return format!(" {} ", duration(0, hour, minute)); // 48:12 long
        }
        return format!(" {} {oh}{} ", cardinal(hour), cardinal(minute));
    }
    if hour > 24 {
        return m.whole();
    }
    let mut words = cardinal(hour);
    if minute > 0 {
        words += &format!(" {oh}{}", cardinal(minute));
    } else if !half {
        match hour {
            0 => words = "midnight".into(),
            13.. => words += " hundred",
            _ => words += " o'clock",
        }
    }
    if let Some(second) = second {
        let unit = if second == 1 { "second" } else { "seconds" };
        words += &format!(" and {} {unit}", cardinal(second));
    }
    format!(" {words} {}", half_day(m, m.maybe(4), m.maybe(5)))
}

/// 16:9, 3:1. Two digits after the colon are a time unless the words say "ratio".
fn ratio(m: &Match<'_>) -> String {
    let (first, second) = (m.get(1), m.get(2));
    let clock = first.chars().count() <= 2
        && second.chars().count() == 2
        && second.starts_with(['0', '1', '2', '3', '4', '5']);
    let said = || {
        any_listed(RATIO_WORDS, &words_before(m.text, m.start(), 3))
            || next_word(m.after()).is_some_and(|w| listed(RATIO_WORDS, &w))
    };
    if clock && !said() {
        return m.whole();
    }
    format!(" {} to {} ", number_words(&first), number_words(&second))
}

fn date(month: u128, day: u128, written_year: Option<String>, the: bool) -> Option<String> {
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let (name, day) = (MONTHS[month as usize - 1], ordinal(day));
    let mut words = if the {
        format!("the {day} of {name}")
    } else {
        format!("{name} {day}")
    };
    if let Some(text) = written_year {
        let number = int(&text);
        words += &if text.chars().count() == 4 {
            format!(" {}", year(number))
        } else {
            format!(
                " {}{}",
                if number < 10 { "oh " } else { "" },
                cardinal(number)
            )
        };
    }
    Some(format!(" {words} "))
}

/// Number of a month by its name or a short form of it.
fn month_number(name: &str) -> u128 {
    let start: String = name.to_lowercase().chars().take(3).collect();
    let found = MONTHS.iter().position(|m| m[..3].to_lowercase() == start);
    found.map_or(0, |i| i as u128 + 1)
}

/// 15.11.2026: dates written with full stops put the day first.
fn dot_date(m: &Match<'_>) -> String {
    let (mut day, mut month) = (int(&m.get(1)), int(&m.get(2)));
    if month > 12 && day <= 12 {
        (day, month) = (month, day);
    }
    date(month, day, m.maybe(3), false).unwrap_or_else(|| m.whole())
}

/// "22 February", "5 Jan. 2026". The stop after a short month name is dropped.
fn day_month(m: &Match<'_>) -> String {
    let month = m.get(2);
    match date(month_number(&month), int(&m.get(1)), m.maybe(4), true) {
        None => m.whole(),
        Some(said) if m.has(3) && MONTHS.contains(&month.as_str()) => said + ". ",
        Some(said) => said,
    }
}

/// "3-17 November" and "November 3-17".
fn days_of_month(m: &Match<'_>) -> String {
    let month_first = m.get(1).starts_with(char::is_alphabetic);
    let (month, first, second) = if month_first {
        (m.get(1), m.get(2), m.get(3))
    } else {
        (m.get(3), m.get(1), m.get(2))
    };
    let (first, second) = (int(&first), int(&second));
    if !(1..=31).contains(&first) || !(1..=31).contains(&second) {
        return m.whole();
    }
    let name = MONTHS[month_number(&month) as usize - 1];
    let (first, second) = (ordinal(first), ordinal(second));
    let words = if month_first {
        format!("{name} {first} to {second}")
    } else {
        format!("the {first} to the {second} of {name}")
    };
    let when = m.maybe(4).map(|y| format!(" {}", year(int(&y))));
    format!(" {words}{} ", when.unwrap_or_default())
}

/// "2 1/2": two and a half.
fn mixed_fraction(m: &Match<'_>) -> String {
    let (top, bottom) = (int(&m.get(2)), int(&m.get(3)));
    if top == 0 || top >= bottom {
        return m.whole();
    }
    let part = fraction_words(top, bottom, true);
    format!(" {} and {part} ", number_words(&m.get(1)))
}

/// "½" and "1½", before the text is normalised, which would turn "1½" into "11/2".
fn vulgar(m: &Match<'_>) -> String {
    let parts: String = m.get(2).nfkc().collect();
    let (top, bottom) = parts.split_once('⁄').unwrap_or(("0", "1"));
    match m.maybe(1) {
        None => format!(" {top}/{bottom} "),
        Some(whole) => {
            let part = fraction_words(int(top), int(bottom), true);
            format!(" {} and {part} ", cardinal_of(&whole))
        }
    }
}

fn phone(m: &Match<'_>, groups: usize) -> String {
    let said = |g: String| match g.as_str() {
        "800" => "eight hundred".into(),
        _ => digits_as(&g, "oh"),
    };
    let groups: Vec<String> = (1..=groups).filter_map(|i| m.maybe(i)).map(said).collect();
    format!(" {} ", groups.join(", "))
}

/// "1.299,50" as "1,299.50"; four groups that could be an internet address are left alone.
fn continental(m: &Match<'_>) -> String {
    let whole = m.get(1);
    let groups: Vec<&str> = whole.split('.').collect();
    if groups.len() == 4 && groups.iter().all(|g| int(g) <= 255) {
        return m.whole();
    }
    format!("{}.{}", groups.join(","), m.get(2))
}

/// A group that mixes letters and digits: letters are named, digits read one by one.
fn alnum(group: &str, zero: &str) -> String {
    let chars: Text = group.chars().collect();
    let runs = rx!(r"[A-Za-z]+|\d+").all(&chars).map(|m| m.whole());
    let said: Vec<String> = runs
        .map(|run| {
            if all_digits(&run) {
                digits_as(&run, zero)
            } else {
                spelled(&run)
            }
        })
        .collect();
    said.join(" ")
}

/// Groups of digits with a short break between them. Small numbers stay numbers: 9-1-1.
fn digit_groups(groups: &[String], zero: &str) -> String {
    let small = groups.iter().all(|g| is_short(g) && g.chars().count() <= 2);
    let said = |g: &String| {
        if small {
            cardinal(int(g))
        } else {
            digits_as(g, zero)
        }
    };
    groups.iter().map(said).collect::<Vec<_>>().join(" , ")
}

const ANGLES: &str = "(?<![\\w)\u{e001}\u{e006}])<[A-Za-z0-9/!?][^<>(){}+*;|\\n]*>\
    |(?<=[\\w\u{e001}\u{e006}])<[^<>(){}+*;|\\n]{1,80}>(?![\\w$])\
    |</?[A-Za-z][\\w-]+/?>";

/// `text` with the angle brackets that enclose something replaced by a mark, the inner ones
/// first; the length stays.
fn without_angles(text: &[char]) -> Text {
    let mut text = text.to_vec();
    while text.contains(&'<') && text.contains(&'>') {
        let marked = rx!(ANGLES).sub(&text, |m| {
            let whole = m.whole();
            format!("{ANGLE}{}{ANGLE}", &whole[1..whole.len() - 1])
        });
        if marked == text {
            break;
        }
        text = marked;
    }
    text
}

/// Places of letters that stand for something: "a=10", "b>a", "(k)".
fn letter_places() -> &'static [Pattern] {
    static PATTERNS: std::sync::OnceLock<Vec<Pattern>> = std::sync::OnceLock::new();
    PATTERNS.get_or_init(|| {
        let sign = r"[<>+*/^≤≥≠≈×÷±]";
        let spaced = r" [<>+*≤≥≠≈×÷±] ";
        // after "=" or a spaced sign the letter must not open a phrase
        let no_phrase = r"(?![\w'’-]|\s+(?!(?:and|or|then|if|when|where|while|for|is|are|was|but|so|in|to)\b)[A-Za-z])";
        let letter = "(?P<letter>[Aakur])";
        [
            format!(r"(?<![\w'’.-]){letter}(?={IS}?\s?[<>!=]?=)"),
            format!(r"[<>!=]?=\s?{letter}{no_phrase}"),
            format!(r"(?<![\w'’.-]){letter}(?={IS}?{sign}(?:[\w($]|\.\d))"),
            format!(r"(?<=[\w){IS}]{sign})(?<![Ww]/){letter}(?![\w'’-])"),
            format!(r"(?<![\w'’.-]){letter}(?={IS}?{spaced}(?:[A-Za-z]|\d[\d.,]*)(?![\w'’]))"),
            format!(r"(?<![\w'’.])(?:[A-Za-z]|\d[\d.,]*){IS}?{spaced}{letter}{no_phrase}"),
            format!(r"(?<=\(){letter}(?=\)|, )"),
            format!(r"(?<=, ){letter}(?=\))"),
            r"(?:(?<=\s)|^)(?P<letter>[akur])(?=\)\s)".to_string(),
        ]
        .iter()
        .map(|p| Pattern::new(p))
        .collect()
    })
}

/// Name the letters that stand for something.
fn named_letters(text: Text) -> Text {
    if !text.iter().any(|&c| "=<>+*/^()≤≥≠≈×÷±".contains(c)) {
        return text;
    }
    let plain = without_angles(&text);
    let places: BTreeSet<usize> = letter_places()
        .iter()
        .flat_map(|p| p.all(&plain).filter_map(|m| m.name_start("letter")))
        .collect();
    let mut out = vec![];
    for (i, c) in text.into_iter().enumerate() {
        if places.contains(&i) {
            out.extend([SPELL, c.to_ascii_uppercase(), SPELL_END]);
        } else {
            out.push(c);
        }
    }
    out
}

/// Mark the first value of each comparison between two values, "67 > 66", "f(x) >= 0", but not
/// where the comparison only describes the value: "for n > 4".
fn mark_comparisons(text: &[char]) -> Text {
    let plain = without_angles(text);
    let compared = rx!(r"(?P<gap>[ \t]?)(?P<sign>>=|<=|!=|[<>≥≤≠])(?P=gap)");
    compared.sub(text, |m| {
        let whole = m.whole();
        let (before, after) = (&plain[..m.start()], &plain[m.end()..]);
        let value = rx!(r"(?:(?<![\w.,])\d[\d.,]*%?|(?<![\w'’.-])[A-Za-z]|[)\]])$").search(before);
        let sign = m.name_start("sign").unwrap_or(m.start());
        let follows = rx!(r"(?:[-+]?[$£€¥₹]?\d[\d.,]*%?(?!\w)|\.\d|[A-Za-z](?![\w'’])|[(\[])")
            .at_start(after);
        let (Some(value), Some(_), true) = (value, follows, plain[sign] == text[sign]) else {
            return whole;
        };
        let mut start = value.start();
        if matches!(value.whole().as_str(), ")" | "]") {
            // "f(x) > 0": the whole of it is the value
            let mut depth = 0;
            let open = before[..=start].iter().rposition(|c| {
                depth += match c {
                    ')' | ']' => 1,
                    '(' | '[' => -1,
                    _ => 0,
                };
                depth == 0
            });
            start = open.unwrap_or(0);
            while start > 0
                && (before[start - 1].is_alphanumeric() || "_.".contains(before[start - 1]))
            {
                start -= 1;
            }
        }
        let word = rx!(r"[A-Za-z']+$").search(trim_end(&before[..start]));
        match word {
            Some(w) if !listed(CLAUSE_OPENERS, &w.whole().to_lowercase()) => whole,
            _ => format!("{IS}{whole}"),
        }
    })
}

/// `words` for a comparison sign, after "is" where the mark for it stands before the sign.
fn compared(m: &Match<'_>, words: &str) -> String {
    let marked = m.text[m.start()] == IS || {
        let before = m.before().iter().rev();
        before.copied().find(|&c| c != ' ') == Some(IS)
    };
    format!(" {}{words} ", if marked { "is " } else { "" })
}

/// "b>a", "x<5", "p<.05": the words for "<" and ">" written with no spaces.
fn joined_comparisons(text: &[char]) -> Text {
    let plain = without_angles(text);
    let sign = rx!("(?<=[\\w)\u{e001}\u{e006}])[<>](?=[\\w(\u{e000}]|\\.\\d| minus \\d)");
    sign.sub(text, |m| {
        let mut before = m.before();
        while let [rest @ .., IS] = before {
            before = rest;
        }
        let figures = || {
            rx!(r"(?<![\w.,])\d[\d.,]*%?$").is_in(before)
                || rx!(r"(?:\d[\d.,]*%?(?!\w)|\.\d| minus \d)")
                    .at_start(m.after())
                    .is_some()
        };
        let letters = || {
            rx!("(?:(?<![\\w'’.])[A-Za-z]|[)\u{e001}])$").is_in(before)
                && rx!("(?:[A-Za-z](?![\\w'’])|[(\u{e000}])")
                    .at_start(m.after())
                    .is_some()
        };
        // a sign that is gone from the plain text is the bracket of a tag
        if plain[m.start()] != text[m.start()] || !(figures() || letters()) {
            return m.whole();
        }
        let less = text[m.start()] == '<';
        compared(m, if less { "less than" } else { "greater than" })
    })
}

/// "U.S.", "e.g.", "p.m.": letters with full stops.
fn dotted(m: &Match<'_>) -> String {
    let letters = m.whole().replace('.', "");
    let words = match letters.to_lowercase().as_str() {
        "eg" => "for example".into(),
        "ie" => "that is".into(),
        _ => spelled(&letters.to_uppercase()),
    };
    let ends = sentence_ends(m.after()) && m.whole().ends_with('.');
    format!(" {words}{} ", if ends { " ." } else { "" })
}

/// Patterns that hold names of the unit table.
pub struct UnitPatterns {
    /// A number (or a range) and its unit.
    measure: Pattern,
    /// A unit at the start of a text.
    follows: Pattern,
    /// The same, or a percentage or a scale word.
    amount_follows: Pattern,
}

impl UnitPatterns {
    pub fn new(tables: &Tables) -> Self {
        let mut names: Vec<&String> = tables
            .units
            .keys()
            .chain(tables.exact_units.keys())
            .collect();
        names.sort_by_key(|n| (std::cmp::Reverse(n.chars().count()), n.as_str()));
        names.dedup();
        let escape = |name: &&String| -> String {
            let special = |c: char| c.is_ascii() && !c.is_ascii_alphanumeric();
            name.chars()
                .flat_map(|c| special(c).then_some('\\').into_iter().chain([c]))
                .collect()
        };
        let names = names.iter().map(escape).collect::<Vec<_>>().join("|");
        Self {
            measure: Pattern::ignore_case(&format!(
                r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)(?:[-–](\d[\d,]*(?:\.\d+)?))?\s?({names})(?![A-Za-z])(\.(?=\s+(?-i:[a-z])))?"
            )),
            follows: Pattern::ignore_case(&format!(r"\s?(?:{names})(?![A-Za-z])")),
            amount_follows: Pattern::ignore_case(&format!(
                r"\s?(?:%|percent|million|billion|{names})(?![A-Za-z])"
            )),
        }
    }
}

/// Normalises one text.
pub struct Normalizer<'a> {
    pub tables: &'a Tables,
    pub units: &'a UnitPatterns,
    /// Whether the dictionary knows a spelling.
    pub is_word: &'a dyn Fn(&str) -> bool,
}

impl Normalizer<'_> {
    fn known(&self, word: &str) -> bool {
        (self.is_word)(word)
    }

    /// "9.30 to 11.30" where the words before say it is a time of day.
    fn dot_times(&self, m: &Match<'_>) -> String {
        let clock = any_listed(CLOCK_WORDS, &words_before(m.text, m.start(), 4));
        if int(&m.get(1)) > 23
            || int(&m.get(4)) > 23
            || !clock
            || self.units.amount_follows.at_start(m.after()).is_some()
        {
            return m.whole();
        }
        let [a, b, c, d, e] = [1, 2, 3, 4, 5].map(|i| m.get(i));
        format!("{a}:{b}{c}{d}:{e}")
    }

    /// "Mon.-Fri.", "Jan-Mar": from one day or month to another.
    fn day_range(&self, m: &Match<'_>) -> String {
        let name = |i| {
            let written = m.get(i);
            let key = written.to_lowercase();
            if let Some((_, words)) = self.tables.abbreviations.get(&key) {
                return words.clone();
            }
            let day = match key.as_str() {
                "mon" => "Monday",
                "tue" => "Tuesday",
                "wed" => "Wednesday",
                "thu" => "Thursday",
                "fri" => "Friday",
                "sat" => "Saturday",
                "sun" => "Sunday",
                _ => return written,
            };
            day.into()
        };
        let ends = !m.get(4).is_empty() && sentence_ends(m.after());
        format!("{} to {}{}", name(1), name(3), if ends { " ." } else { "" })
    }

    fn unit(&self, name: &str) -> Option<&(String, String)> {
        let exact = self.tables.exact_units.get(name);
        exact.or_else(|| self.tables.units.get(&name.to_lowercase()))
    }

    fn measure(&self, m: &Match<'_>) -> String {
        let unit = m.get(3);
        let after = m.span(3).and_then(|r| m.text.get(r.end));
        let joined = after.is_some_and(|c| "-'/".contains(*c));
        let Some((one, many)) = self
            .unit(&unit)
            .filter(|_| unit.chars().count() > 1 || !joined)
        else {
            return m.whole();
        };
        let value = decimal_comma(&m.get(1));
        match m.maybe(2) {
            Some(upper) => {
                let upper = number_words(&decimal_comma(&upper));
                format!(" {} to {upper} {many} ", number_words(&value))
            }
            None => {
                let single = matches!(value.as_str(), "1" | "1.0");
                format!(
                    " {} {} ",
                    number_words(&value),
                    if single { one } else { many }
                )
            }
        }
    }

    /// "120 m²", "3 m3": square and cubic measures.
    fn square(&self, m: &Match<'_>) -> String {
        let unit = m.get(2);
        let (one, many) = match (unit.as_str(), self.unit(&unit)) {
            ("in", _) => ("inch", "inches"),
            (_, Some((one, many))) => (one.as_str(), many.as_str()),
            (_, None) => return m.whole(),
        };
        let kind = if matches!(m.get(3).as_str(), "²" | "2") {
            "square"
        } else {
            "cubic"
        };
        let value = decimal_comma(&m.get(1));
        let single = matches!(value.as_str(), "1" | "1.0");
        let unit = if single { one } else { many };
        format!(" {} {kind} {unit} ", number_words(&value))
    }

    /// Whether a plural noun follows: the number is then an amount, not a reference.
    fn counted(&self, after: &[char]) -> bool {
        next_word(after).is_some_and(|word| {
            listed("people men women children feet miles", &word)
                || word.len() > 3
                    && word.ends_with('s')
                    && !word.ends_with("ss")
                    && !listed(NOT_COUNTED, &word)
                    && self.known(&word[..word.len() - 1])
        })
    }

    fn number(&self, m: &Match<'_>) -> String {
        let value = m.whole();
        let plain = value.replace(',', "");
        let size = plain.chars().count();
        let simple = !plain.contains('.') && !value.contains(',') && !plain.starts_with('0');
        if simple && size > 2 {
            let kind = identifier(m.text, m.start());
            let limit = match kind {
                Some(Kind::Phone | Kind::Pin) => 3,
                Some(Kind::Strong | Kind::Enter) => 4,
                Some(Kind::Weak) => 5,
                None => 7,
            };
            let recent = size == 4 && (1900..=2099).contains(&int(&plain));
            if size >= limit
                && !(kind.is_none() && plain.ends_with("000"))
                && !(kind == Some(Kind::Enter) && recent)
                && !(matches!(kind, None | Some(Kind::Phone | Kind::Weak))
                    && self.counted(m.after()))
            {
                let zero = if kind == Some(Kind::Phone) {
                    "oh"
                } else {
                    "zero"
                };
                return format!(" {} ", digits_as(&plain, zero)); // a reference, not an amount
            }
        }
        if simple && size == 4 {
            let number = int(&plain);
            let before = m.before();
            let near = &before[before.len().saturating_sub(24)..];
            let word = rx!(r"[A-Za-z]+").all(near).last();
            let word = word.map(|w| w.whole().to_lowercase()).unwrap_or_default();
            let counted = next_word(m.after()).is_some_and(|w| {
                let w: Text = w.chars().collect();
                rx!(r"(?:[^s]s|people|men|women|children|feet|miles)$").is_in(&w)
            });
            let dated = listed(YEAR_CONTEXT, &word) || month_number(&word) > 0;
            let model = rx!(r"(?<![A-Za-z])([A-Z]{2,5}) $").search(before);
            if model.is_some_and(|m| !listed(CAPITAL_WORDS, &m.get(1))) && !counted {
                return format!(" {} ", pairs(number)); // RTX 4070
            }
            if (1100..=1999).contains(&number)
                || (2000..=2099).contains(&number) && (dated || !counted)
            {
                return format!(" {} ", year(number));
            }
        }
        format!(" {} ", number_words(&value))
    }

    /// Letters inside a code that are a word to say, not letters to name: SAVE-20.
    fn reads_as_word(&self, letters: &str) -> bool {
        let lower = letters.to_lowercase();
        let ends = ["s", "es", "ed", "ing"];
        lower.len() >= 3
            && self.known(&lower)
            && (lower.len() > 3 || ends.iter().any(|e| self.known(&format!("{lower}{e}"))))
    }

    fn code_words(&self, groups: &[String], m: &Match<'_>) -> Option<String> {
        #[derive(Clone, Copy, PartialEq)]
        enum Is {
            Digits,
            Mixed,
            Upper,
            Letters,
        }
        let kinds: Vec<Is> = groups
            .iter()
            .map(|g| {
                if all_digits(g) {
                    Is::Digits
                } else if g.chars().any(is_digit) {
                    Is::Mixed
                } else if is_upper(g) {
                    Is::Upper
                } else {
                    Is::Letters
                }
            })
            .collect();
        if !kinds.iter().any(|k| matches!(k, Is::Digits | Is::Mixed)) {
            return None; // well-known, Wi-Fi
        }
        let size = |g: &String| g.chars().count();
        if kinds.iter().all(|&k| k == Is::Digits) {
            if groups.len() == 2 {
                let years = groups
                    .iter()
                    .all(|g| size(g) == 4 && (1000..=2100).contains(&int(g)));
                let zero = groups.iter().any(|g| size(g) > 1 && g.starts_with('0'));
                let long = groups.iter().all(|g| size(g) >= 4) && !years;
                let kind = identifier(m.text, m.start());
                let named = matches!(kind, Some(Kind::Strong | Kind::Pin));
                if !(m.has(1) || zero || long || named) {
                    return None; // 10-15 and 2019-2021 are ranges
                }
            }
            return Some(digit_groups(groups, "zero"));
        }
        if let ([letters, number], [first, Is::Digits]) = (groups, &kinds[..])
            && matches!(first, Is::Upper | Is::Letters)
        {
            if *first == Is::Letters && letters.len() > 1 || self.reads_as_word(letters) {
                return None; // pre-2020, COVID-19
            }
            return Some(if is_short(number) {
                format!("{} {}", spelled(letters), cardinal_of(number)) // B-12, KX-300
            } else {
                format!("{} , {}", spelled(letters), digits(number))
            });
        }
        let full = |p: &Pattern, g: &str| p.full(&g.chars().collect::<Text>()).is_some();
        if let ([_, second], [Is::Digits, kind]) = (groups, &kinds[..])
            && (*kind == Is::Letters || size(second) == 1 || full(rx!(r"\d+[A-Za-z]+"), second))
        {
            return None; // 5-year, 3-D, 5-10MB
        }
        let plain = |(kind, g): (&Is, &String)| {
            *kind == Is::Letters && g.len() > 2
                || *kind == Is::Mixed && full(rx!(r"\d+(?:s|st|nd|rd|th)"), g)
        };
        if kinds.iter().zip(groups).any(plain) {
            return None; // 20-year-old, F-16s
        }
        if !groups.iter().any(|g| g.chars().any(char::is_uppercase))
            && kinds.iter().any(|k| matches!(k, Is::Letters | Is::Mixed))
        {
            return None; // 3-in-1, 50s-60s
        }
        let said = |(kind, g): (&Is, &String)| match kind {
            Is::Digits => digits(g),
            Is::Mixed => alnum(g, "zero"),
            _ if g.len() > 3 && self.known(&g.to_lowercase()) || g.len() > 5 => g.clone(),
            _ => spelled(g),
        };
        let parts: Vec<String> = kinds.iter().zip(groups).map(said).collect();
        Some(parts.join(" , "))
    }

    /// Codes written with hyphens: AB-4471-Z, 91-220-0017, #A7-4419.
    fn code(&self, m: &Match<'_>) -> String {
        let groups: Vec<String> = m.get(2).split('-').map(str::to_string).collect();
        match self.code_words(&groups, m) {
            None => m.whole(),
            Some(words) => format!("{}{words} ", if m.has(1) { " number " } else { " " }),
        }
    }

    /// Digits written in groups with spaces: a telephone number, a card or tracking number, or
    /// a large number with spaces between the thousands.
    fn grouped(&self, m: &Match<'_>) -> String {
        let plus = m.name("plus").is_some();
        let (mut lead, mut trail) = (m.name("lead"), m.name("trail"));
        let core = m.name("core").unwrap_or_default();
        let core: Vec<String> = core.split(' ').map(str::to_string).collect();
        let (mut head, mut tail) = (String::new(), String::new());
        if let Some(word) = lead.take_if(|l| listed(CAPITAL_WORDS, l)) {
            head = format!("{word} "); // "IN 2019 150 ..." in capitals
            tail = trail.take().map(|t| format!(" {t}")).unwrap_or_default();
        }
        let kind = identifier(m.text, m.start());
        let pure = core.iter().all(|g| all_digits(g));
        let size = |g: &String| g.chars().count();
        let zero_first = core[0].starts_with('0');
        if pure && !plus && lead.is_none() {
            let amount =
                self.counted(m.after()) || self.units.follows.at_start(m.after()).is_some();
            let last = &core[core.len() - 1];
            if kind.is_none()
                && !zero_first
                && size(&core[0]) <= 3
                && core[1..].iter().all(|g| size(g) == 3)
                && (last == "000" || amount && core.len() > 2)
            {
                return format!("{head}{}{tail}", core.join(",")); // 1 000 000
            }
            let long = core.len() > 2 && core.iter().any(|g| size(g) > 2);
            if kind.is_none() && !(size(&core[0]) > 1 && zero_first) && !long {
                return m.whole();
            }
        } else if !pure && lead.is_none() && !plus && kind.is_none() {
            return m.whole();
        }
        let long = core.iter().map(size).sum::<usize>() >= 10;
        let zero = if plus || kind == Some(Kind::Phone) || pure && zero_first && long {
            "oh"
        } else {
            "zero"
        };
        let mut said = if pure {
            digit_groups(&core, zero)
        } else {
            let part = |g: &String| {
                if all_digits(g) {
                    digits_as(g, zero)
                } else {
                    alnum(g, zero)
                }
            };
            core.iter().map(part).collect::<Vec<_>>().join(" , ")
        };
        if let Some(lead) = lead {
            said = format!("{} , {said}", spelled(&lead));
        }
        if let Some(trail) = trail {
            said = format!("{said} , {}", spelled(&trail));
        }
        format!("{head}{}{said} {tail}", if plus { " plus " } else { " " })
    }

    /// Letters and digits written together: B12, 14C, PS5. A single letter is always named.
    fn glued(&self, m: &Match<'_>) -> String {
        let whole: Text = m.whole().chars().collect();
        let runs = rx!(r"[A-Za-z]+|\d+").all(&whole).map(|m| m.whole());
        let said = |run: String| {
            if all_digits(&run) {
                if is_short(&run) {
                    cardinal_of(&run)
                } else {
                    digits(&run)
                }
            } else if run.len() == 1
                || (is_upper(&run) || run.len() <= 3) && !self.reads_as_word(&run)
            {
                spelled(&run)
            } else {
                run
            }
        };
        format!(" {} ", runs.map(said).collect::<Vec<_>>().join(" "))
    }

    /// One run of letters inside an address: a word (true), or letters to name.
    fn address_word(&self, part: &str) -> bool {
        let lower = part.to_lowercase();
        part.len() > 1 && self.known(&lower) && (part.len() > 2 || listed(SHORT_WORDS, &lower))
            || part.len() > 3
    }

    fn spoken_address(&self, core: &str) -> String {
        let chars: Text = core.chars().collect();
        let pieces: Vec<String> = rx!(r"[A-Za-z]+|\d+|.")
            .all(&chars)
            .map(|m| m.whole())
            .collect();
        let (mail, mut host) = (core.contains('@'), false);
        let endings = &self.tables.endings;
        let mut out: Vec<String> = vec![];
        for (i, piece) in pieces.iter().enumerate() {
            let following = pieces.get(i + 1).map_or("", String::as_str);
            let lower = piece.to_lowercase();
            host |= piece == "@";
            if all_digits(piece) {
                out.push(address_digits(piece));
            } else if !piece.chars().all(char::is_alphabetic) {
                let sign = match piece.as_str() {
                    "." => "dot",
                    "/" => "slash",
                    "@" => "at",
                    "-" => "dash",
                    "_" => "underscore",
                    ":" => "colon",
                    "=" => "equals",
                    "&" => "and",
                    "+" => "plus",
                    _ => "",
                };
                out.push(sign.into());
            } else if i > 0
                && pieces[i - 1] == "."
                && (host || !mail)
                && (matches!(following, "" | "/" | ":" | "?" | "#")
                    || piece.chars().count() <= 3
                        && (endings.contains_key(&lower) || !self.known(&lower)))
            {
                // the ending of a file name or an address
                let word = endings.get(&lower) == Some(&true);
                out.push(if word { lower } else { spelled(piece) });
            } else {
                let chars: Text = piece.chars().collect();
                let mut letters = String::new();
                for part in rx!(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])").all(&chars) {
                    let part = part.whole();
                    if !self.address_word(&part) {
                        letters += &part;
                        continue;
                    }
                    if !letters.is_empty() {
                        out.push(spelled(&std::mem::take(&mut letters)));
                    }
                    out.push(part);
                }
                if !letters.is_empty() {
                    out.push(spelled(&letters));
                }
            }
        }
        out.retain(|s| !s.is_empty());
        out.join(" ")
    }

    /// Web and mail addresses, file names and paths, with their signs spoken.
    fn address(&self, m: &Match<'_>) -> String {
        let whole = m.whole();
        // the punctuation of the sentence is not the address's
        let text = whole.trim_end_matches(['.', ',', ';', ':', '!', '?', ')']);
        let tail = &whole[text.len()..];
        if m.name("file").is_some() {
            let ending = m.name("ending").unwrap_or_default();
            let lower = ending.to_lowercase();
            let marked = m.name("folder").is_some_and(|f| !f.is_empty())
                || m.name("path").is_some_and(|p| !p.is_empty())
                || m.name("stem").is_some_and(|s| s.contains('_'));
            let file = marked
                && ending.len() <= 5
                && (is_lower(&ending) || is_upper(&ending))
                && !self.known(&lower);
            if !self.tables.endings.contains_key(&lower) && !file {
                return whole; // "the end.Then": a missing space
            }
        }
        let core = text
            .strip_prefix("https://")
            .or(text.strip_prefix("http://"));
        let core = core.unwrap_or(text);
        let core = core
            .strip_prefix("www.")
            .unwrap_or(core)
            .trim_end_matches('/');
        format!(" {} {tail}", self.spoken_address(core))
    }

    /// Chat spellings that contain a digit or a slash: gr8, b4, 2day.
    fn chat_form(&self, m: &Match<'_>) -> String {
        match self.tables.chat.get(&m.whole().to_lowercase()) {
            None => m.whole(),
            Some(said) if said == "-" => " ".into(),
            Some(said) => {
                let part = |p: &str| p.strip_prefix('*').map_or(p.into(), spelled);
                let parts: Vec<String> = said.split_whitespace().map(part).collect();
                format!(" {} ", parts.join(" "))
            }
        }
    }

    fn abbreviation(&self, m: &Match<'_>) -> String {
        let (token, stop) = (m.get(1), !m.get(2).is_empty());
        let key = token.to_lowercase();
        let capital = token.starts_with(char::is_uppercase);
        let following = m.after();
        let next = rx!(r"\s*([A-Za-z]+|\d)")
            .at_start(following)
            .map(|n| n.get(1));
        let next_is = |test: fn(char) -> bool| next.as_ref().is_some_and(|n| n.starts_with(test));
        let capital_next = next_is(char::is_uppercase);
        let nothing_next = trim_start(following).is_empty();
        if matches!(key.as_str(), "st" | "dr") && capital {
            let saint = key == "st";
            if capital_next && (stop || !saint) {
                return if saint { " saint " } else { " doctor " }.into();
            }
            if stop && rx!(r"[A-Z][a-z]+\s+$").is_in(m.before()) {
                let word = if saint { "street" } else { "drive" };
                return format!(" {word}{}", if nothing_next { " ." } else { " " });
            }
            return m.whole();
        }
        let Some((when, words)) = self.tables.abbreviations.get(&key) else {
            return m.whole();
        };
        let number_next = next_is(is_digit);
        let also_word = matches!(
            key.as_str(),
            "mar" | "sun" | "sat" | "jan" | "dec" | "max" | "min" | "est" | "no"
        );
        let applies = match when {
            When::Title => capital && (capital_next || stop),
            When::Number => {
                stop && (number_next
                    || key == "no"
                        && rx!(r"([A-Za-z]+)\.?\s+$")
                            .search(m.before())
                            .is_some_and(|p| listed(NUMBERED, &p.get(1).to_lowercase())))
            }
            _ if !stop || *when == When::Small && is_upper(&token) => false,
            // "max. load" is the abbreviation, "he sat." is not
            _ if also_word && !capital && !number_next => {
                matches!(key.as_str(), "max" | "min" | "est") && next_is(char::is_lowercase)
            }
            _ => true,
        };
        if !applies {
            return m.whole();
        }
        // "Est. arrival"; "est. 1885" is "established"
        let words = if key == "est" && !number_next {
            "estimated"
        } else {
            words
        };
        let starter = || {
            let next = next.as_ref().map(|n| n.to_lowercase());
            next.is_some_and(|n| listed(SENTENCE_STARTERS, &n))
        };
        let ends = *when != When::Title && (nothing_next || capital_next && starter());
        format!(" {words}{} ", if ends { " ." } else { "" })
    }

    /// The text with every non-word written out, and the pronunciations given in it.
    fn rewrite(&self, text: &str) -> (Text, Vec<(String, Phones)>) {
        let text: Text = text.chars().collect();
        // before "1½" becomes "11/2" and "m²" becomes "m2"
        let text = rx!(r"(?<![\d.,/])(?:(\d+)\s?)?([½⅓⅔¼¾⅕⅖⅗⅘⅙⅚⅐⅛⅜⅝⅞⅑⅒])").sub(&text, vulgar);
        let area = rx!(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s?(km|cm|mm|m|ft|mi|yd|in)([²³])");
        let text = area.sub(&text, |m| self.square(m));
        let text = replace(&replace(&text, "²", " squared "), "³", " cubed ");
        let text: Text = text.into_iter().nfkc().collect();
        let mut text = replace(&replace(&text, "⁄", "/"), "−", " minus ");
        if !text.iter().all(char::is_ascii) {
            text = accents(&text);
        }
        let mut text = rx!(r"(?<=\d)–(?=\d)").sub(&text, |_| "-".into()); // 10–15
        text = rx!(format!(
            r"\b({DAY}|{MONTH})\b(\.?)\s?[-–]\s?({DAY}|{MONTH})\b(\.?)"
        ))
        .sub(&text, |m| self.day_range(m));
        for c in &mut text {
            *c = match *c {
                '‘' | '’' | '‚' | '‛' | '`' | '´' => '\'',
                '“' | '”' | '„' | '‟' | '«' | '»' => '"',
                '–' | '―' => '—',
                '[' => '(',
                ']' => ')',
                other => other,
            };
        }
        let mut inline = vec![];
        text = rx!(r"([A-Za-z']+)?\{([^{}]*)\}").sub(&text, |m| {
            let symbols: Vec<String> = m.get(2).split_whitespace().map(str::to_string).collect();
            // other braces, and single letters that are phones only by chance, are read as text
            let single = |s: &String| s.len() == 1;
            if symbols.iter().all(single) || inline.len() == INLINE_MOST {
                return m.whole();
            }
            let phones = if is_arpabet(&symbols) {
                convert("", &symbols, None)
            } else {
                match from_text(&symbols.join(" ")) {
                    Ok(phones) => phones,
                    Err(_) => return m.whole(),
                }
            };
            inline.push((m.get(1), phones));
            let number = char::from_u32(INLINE_BASE + inline.len() as u32 - 1);
            format!(" {INLINE}{}{INLINE} ", number.unwrap_or(INLINE))
        });
        text = replace(&replace(&text, "{", "("), "}", ")");
        let address = concat!(
            r#"(?P<url>(?:https?://|www\.)[^\s<>"']+)"#,
            r"|(?P<mail>[\w.+-]+@[\w-]+(?:\.[\w-]+)+)",
            r"|(?P<file>(?<![\w@./-])(?P<folder>/?(?:[\w~-]+/)+)?(?P<stem>[\w-]+(?:\.[\w-]+)*)",
            r#"\.(?P<ending>[A-Za-z][A-Za-z0-9]{0,9})(?![\w-])(?P<path>/[^\s<>"']*)?)"#,
        );
        text = rx!(address).sub(&text, |m| self.address(m));
        text = replace(&text, "→", " to ");
        text = rx!("[\u{1F000}-\u{1FAFF}☀-➿←-⇿⬀-⯿\u{fe0f}\u{200d}\u{20e3}]+")
            .sub(&text, |_| " ".into());
        let face = concat!(
            r"(?<![A-Za-z0-9])(?:[:;=]['^-]?[DPpOo3|/\\*\]\[}{><]+|[)(\]\[][-^']?[:;=]|<3+|</3|",
            r"\^_?\^|-_-|[oO]_[oO]|>_<|T_T|\\o/|:'[()])(?![A-Za-z0-9])",
            r"|[:;]['^-]?[)(]+",
            r"|(?<![A-Za-z0-9)])=['^-]?[)(]+|=['^-]?[)(]+(?![A-Za-z0-9(.$-])",
            r"|(?<=[A-Za-z]{2})<3+(?![.,]?\d)",
        );
        text = rx!(face).sub(&text, |_| " ".into());
        text = rx!(r"\.{3,}").sub(&text, |_| "…".into());
        text = rx!(r"(?<=\d)\s-\s(?=\d[\d.,]*\s?=)").sub(&text, |_| " minus ".into());
        // 10-3=7, not the date 2024-11-15=
        text = rx!(r"(?<![\d.,/-])(\d[\d.,]*)-(?=\d[\d.,]*=)")
            .sub(&text, |m| format!("{} minus ", m.get(1)));
        text = rx!(r"-{2,}|\s-\s").sub(&text, |_| "—".into());
        text = rx!(i r"\bw/o\b").sub(&text, |_| " without ".into());
        text = rx!(i r"\bw/(?=\s|$)").sub(&text, |_| " with ".into());
        text = rx!(i r"\bn/a\b").sub(&text, |_| " not applicable ".into());
        text = replace(&text, "'n'", " 'n ");
        if rx!(r"[<>≥≤≠]|!=").is_in(&text) {
            text = mark_comparisons(&text);
        }
        if text.iter().any(|&c| is_digit(c)) {
            text = self.figures(text);
        }
        (self.signs(text), inline)
    }

    /// The passes that need a digit.
    fn figures(&self, text: Text) -> Text {
        let formula = concat!(
            r"(?<![\w$])(?<!\d\s)\$(?:(?=[^\s\d$.,;:!?)])[^$\n]{0,80}",
            r"|(?=\d)[^$\n]{0,80}[=^_\\{}+*/<>][^$\n]{0,80}",
            r"|(?=\s)[^$\n]{0,80}[=^_\\{}+*<>][^$\n]{0,80})\d\s?\$(?![\w$])",
        );
        let mut text = rx!(formula).sub(&text, |m| {
            let whole = m.whole();
            format!("{}{FORMULA}", &whole[..whole.len() - 1])
        });
        // continental figures become American ones, so every rule below sees one notation
        let sign_after = format!(r"[$£€¥₹](?![\w$£€¥₹])|(?:{CODES})(?![A-Za-z])");
        text = rx!(r"(?<![\w.,])([1-9]\d{0,2}(?:\.\d{3})+),(\d{1,2})(?!\d|[.,]\d)")
            .sub(&text, continental);
        let point = |m: &Match<'_>| format!("{}.{}", m.get(1), m.get(2));
        text = rx!(format!(
            r"((?:[$£€¥₹]|(?<![A-Za-z])(?:{CODES}))\s?-?\d+),(\d{{1,2}})(?!\d|[.,]\d)"
        ))
        .sub(&text, point);
        text = rx!(format!(
            r"(?<![\w.,])(\d+),(\d{{1,2}})(?=\s?(?:%|{sign_after}))"
        ))
        .sub(&text, point);
        let before_amount = format!(
            r"(?:(?<![\w.])(?P<minus>-)\s?)?(?P<symbol>[$£€¥₹]|(?<![A-Za-z])(?:{CODES})(?![A-Za-z]))\s?(?P<inner>-)?(?P<whole>\d{{1,3}}(?:,\d{{3}})+|\d+)(?:\.(?P<fraction>\d+))?(?:\s?(?P<scale>thousand|million|billion|trillion|bn|[kKmMbB])(?![A-Za-z]))?"
        );
        text = rx!(before_amount).sub(&text, money);
        text = rx!(format!(
            r"(?<![\w.,-])(\d[\d,]*(?:\.\d+)?)-(?=\d[\d,]*(?:\.\d+)?\s?(?:{sign_after}))"
        ))
        .sub(&text, |m| format!("{} to ", m.get(1))); // 5-10 €
        text = rx!(format!(
            r"(?:(?<![\w.])(?P<minus>-)\s?)?(?<![\w.,^])(?P<whole>\d{{1,3}}(?:,\d{{3}})+|[1-9]\d{{0,2}}(?: \d{{3}})+|\d+)(?:\.(?P<fraction>\d+))?\s?(?P<symbol>{sign_after})"
        ))
        .sub(&text, money);
        text = rx!(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s?¢").sub(&text, |m| {
            let unit = if m.get(1) == "1" { "cent" } else { "cents" };
            format!(" {} {unit} ", number_words(&m.get(1)))
        });
        text = self.clock(text);
        let dates;
        (text, dates) = read_dates(text);
        text = self.codes(text);
        text = self.measures(text);
        ranges(text, dates)
    }

    /// Times of day, lengths of time, ratios.
    fn clock(&self, mut text: Text) -> Text {
        let clock = r"\d{1,2}:[0-5]\d(?:\s?[AaPp]\.?[Mm]\.?)?|\b\d{1,2}\s?[AaPp]\.?[Mm]\.?";
        text = rx!(format!(r"({clock})\s({ZONES})\b"))
            .sub(&text, |m| format!("{} {}", m.get(1), spelled(&m.get(2))));
        text = rx!(r"(?<![\d.,:])(\d{1,2})\.([0-5]\d)(?=\s?[AaPp]\.?[Mm]\b)")
            .sub(&text, |m| format!("{}:{}", m.get(1), m.get(2)));
        text = rx!(r"(?<![\d.,:])(\d{1,2})\.(00|15|30|45)(\s?(?:to|until|till|and|[-—])\s?)(\d{1,2})\.(00|15|30|45)(?!\d|\.\d)")
            .sub(&text, |m| self.dot_times(m));
        text = rx!(format!(
            r"({clock})\s?[-—]\s?(?=\d{{1,2}}(?::[0-5]\d|\s?[AaPp]\.?[Mm]\b))"
        ))
        .sub(&text, |m| format!("{} to ", m.get(1)));
        text = rx!(r"(?<![\d:.,])(\d{1,3}):(\d{1,3}(?:,\d{3})+|\d+)(?![\d:]|[.,]\d)")
            .sub(&text, ratio);
        text = rx!(format!(
            r"(?<![\d:])(\d{{1,2}}):([0-5]\d)(?::([0-5]\d))?{HALF_DAY}?(?![\d:])"
        ))
        .sub(&text, time);
        rx!(format!(r"(?<![\d.:,])(\d{{1,2}}){HALF_DAY}(?![A-Za-z])")).sub(&text, |m| {
            let half = half_day(m, m.maybe(2), m.maybe(3));
            format!(" {} {half}", cardinal(int(&m.get(1))))
        })
    }

    /// Telephone numbers, versions, codes.
    fn codes(&self, mut text: Text) -> Text {
        text = rx!(r"(?<![\d-])(?:\+?(1)[-.\s])?\(?(\d{3})\)?[-.\s](\d{3})[-.\s](\d{4})(?![\d-])")
            .sub(&text, |m| phone(m, 4));
        text = rx!(r"(?<![\w.,-])(\d{3})-(\d{4})(?![\w-])").sub(&text, |m| phone(m, 2));
        text = rx!(r"(?<![\w.])([vV])?(\d+(?:\.\d+){2,})(?:-(\d+)(?![\w-]|\.\d))?(?![\w])").sub(
            &text,
            |m| {
                let v = m.maybe(1).map(|v| spelled(&v) + " ").unwrap_or_default();
                let parts: Vec<String> = m.get(2).split('.').map(version_part).collect();
                let dash = m.maybe(3).map(|d| format!(" dash {}", number_words(&d)));
                format!(" {v}{}{} ", parts.join(" point "), dash.unwrap_or_default())
            },
        );
        text = rx!(r"(?<![\w.])([vV])(\d+)\.(\d{2,3})(?!\d|\.\d|\w)").sub(&text, |m| {
            let (v, whole) = (spelled(&m.get(1)), cardinal_of(&m.get(2)));
            format!(" {v} {whole} point {} ", minor(&m.get(3)))
        });
        text = rx!(i format!(
            r"\b({VERSIONED})(\.?\s(?:(?:from|to)\s)?)(\d+)\.(\d{{2,3}})(?:(\s(?:to|or|and)\s)(\d+)\.(\d{{2,3}}))?(?!\d|\.\d|\s?%|\s(?:percent|million|billion)\b)"
        ))
        .sub(&text, |m| {
            let version = |a, b| format!("{} point {}", cardinal_of(&m.get(a)), minor(&m.get(b)));
            let second = m.maybe(5).map(|link| link + &version(6, 7));
            format!("{}{}{}{} ", m.get(1), m.get(2), version(3, 4), second.unwrap_or_default())
        });
        text = rx!(r"(?<![\w.,/-])(#)?([A-Za-z0-9]+(?:-[A-Za-z0-9]+)+)(?![\w-]|[.,]\d)")
            .sub(&text, |m| self.code(m));
        text = rx!(r"(?<![\w.,/-])(\d+(?:/\d+){2,})(?![\w/]|[.,]\d)").sub(&text, |m| {
            let groups: Vec<String> = m.get(1).split('/').map(str::to_string).collect();
            format!(" {} ", digit_groups(&groups, "zero"))
        });
        let grouped = concat!(
            r"(?<![\w.,:/#+-])(?P<plus>\+)?(?:(?P<lead>[A-Z]{2}) )?",
            r"(?P<core>[A-Z0-9]*\d[A-Z0-9]*(?: [A-Z0-9]*\d[A-Z0-9]*)+)",
            r"(?(lead)(?: (?P<trail>[A-Z]{2})(?![\w]))?)",
            r"(?![\w]|[.,:/-]\d|\s?[%°])",
        );
        rx!(grouped).sub(&text, |m| self.grouped(m))
    }

    /// Signs beside figures, chat forms, ordinals, percentages, units.
    fn measures(&self, mut text: Text) -> Text {
        text = rx!(r"(?<![\w.])-(?=\d)").sub(&text, |_| " minus ".into());
        text = rx!(format!(
            r"(?:(?<=\d)\s?[xX×]|×)\s?(?=\d[\d.,]*\s?(?:{LENGTHS})\b)"
        ))
        .sub(&text, |_| " by ".into()); // 3 × 4 metres
        text = rx!(r"(?<=\d)\s[xX×]\s(?=\d)").sub(&text, |_| " times ".into());
        text = rx!(r"(?<![\w/'])[A-Za-z0-9/]*[0-9/][A-Za-z0-9/]*(?![\w/'])")
            .sub(&text, |m| self.chat_form(m));
        text = rx!(r"(?<![\w.])'?(\d{2}|\d{4})'?s\b").sub(&text, |m| {
            let number = int(&m.get(1));
            let four = m.get(1).chars().count() == 4;
            let words = if four { year(number) } else { cardinal(number) };
            format!(" {} ", plural_of(&words))
        });
        text = rx!(r"(?<![\w.])(\d+)(?:st|nd|rd|th)\b")
            .sub(&text, |m| format!(" {} ", ordinal_of(&m.get(1))));
        text = rx!(r"(?<![\w.])(144|240|360|480|540|576|720|900|1080|1440|2160|4320)([pi])\b")
            .sub(&text, |m| {
                format!(" {} {} ", pairs(int(&m.get(1))), spelled(&m.get(2)))
            });
        text = rx!(r"(\d[\d,]*(?:\.\d+)?)\s?%")
            .sub(&text, |m| format!(" {} percent ", number_words(&m.get(1))));
        text = rx!(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s?(km|cm|mm|m|ft)([23])(?![\w])")
            .sub(&text, |m| self.square(m));
        self.units.measure.sub(&text, |m| self.measure(m))
    }

    /// The passes that follow the figures: signs, abbreviations, and the numbers that are left.
    fn signs(&self, text: Text) -> Text {
        let mut text = named_letters(text);
        if text.contains(&'<') || text.contains(&'>') {
            text = joined_comparisons(&text);
        }
        text = rx!(format!(r"(?<![\w-])({SIZES})-({SIZES})(?![\w-])")).sub(&text, |m| {
            format!(" {} to {} ", spelled(&m.get(1)), spelled(&m.get(2)))
        });
        text = rx!(r"#(?=\d)").sub(&text, |_| " number ".into());
        text = rx!(r"#(?=[A-Z]{1,4}-?\d)").sub(&text, |_| " number ".into()); // Order #A7
        text = rx!(r"#(?=[A-Za-z])").sub(&text, |_| " hashtag ".into());
        text = rx!(r"~(?=\s?\d)").sub(&text, |_| " about ".into());
        text = rx!("(?<=[\\w\\s\u{e001}\u{e006}])(>=|<=|!=)(?=[\\w\\s\u{e000}])").sub(&text, |m| {
            let words = match m.get(1).as_str() {
                ">=" => "greater than or equal to",
                "<=" => "less than or equal to",
                _ => "not equal to",
            };
            compared(m, words)
        });
        text = rx!(r"(?<=\d) Ti\b").sub(&text, |_| format!(" {}", spelled("TI"))); // RTX 4070 Ti
        text = rx!(r"\b([Rr])ef\.\s?[Nn]o\.(?=\s)")
            .sub(&text, |m| format!("{}eference number", m.get(1)));
        if text.contains(&'.') {
            text = rx!(r"\b((?:[A-Za-z]\.){2,})").sub(&text, dotted);
        }
        text = rx!(r"\b([A-Za-z]{1,6})\b(\.?)(?![A-Za-z'’])").sub(&text, |m| self.abbreviation(m));
        if text.iter().any(|&c| is_digit(c)) {
            text = rx!(
                r"(?<![\w'.])(?=[A-Za-z0-9]*[A-Za-z])(?=[A-Za-z0-9]*\d)[A-Za-z0-9]+(?![\w']|\.\d)"
            )
            .sub(&text, |m| self.glued(m));
            text = rx!(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|(?<![\w.])\.\d+")
                .sub(&text, |m| self.number(m));
        }
        text = rx!(r"(?<=[A-Za-z])/(?=[A-Za-z])").sub(&text, |_| " ".into());
        text = rx!("(?<=\\d)\u{e006}?\\s?[<>]\\s?(?=\\d)|(?<=\\s)[<>](?=\\s)").sub(&text, |m| {
            let less = m.whole().contains('<');
            compared(m, if less { "less than" } else { "greater than" })
        });
        text = rx!("[&@+=%×÷±©§°≥≤≠≈∞√π]").sub(&text, |m| {
            let sign = m.text[m.start()];
            let words = SYMBOL_WORDS.iter().find(|(s, _)| *s == sign);
            let words = words.map_or("", |w| w.1);
            if "≥≤≠".contains(sign) {
                compared(m, words)
            } else {
                format!(" {words} ")
            }
        });
        text.retain(|&c| c != IS);
        text
    }

    /// Words for one row of the chat table: to say, or letters to name.
    fn chat_words(said: &str, raw: &str) -> Vec<Word> {
        if said == "-" {
            return vec![];
        }
        said.split_whitespace()
            .map(|part| match part.strip_prefix('*') {
                Some(letters) => Word::spelled(letters.to_lowercase(), raw),
                None => Word::new(part.to_lowercase(), part),
            })
            .collect()
    }

    /// Words for one run of letters and apostrophes as written. `previous` is the word before,
    /// `following` whether a word follows directly, `fresh` whether a sentence starts here.
    fn words(
        &self,
        raw: &str,
        all_caps: bool,
        previous: &str,
        following: bool,
        fresh: bool,
    ) -> Vec<Word> {
        let lower = raw.to_lowercase();
        if let Some(said) = self.tables.chat.get(&lower)
            && (raw.len() > 1 || is_lower(raw))
            && !self.tables.replies.contains(&lower)
        {
            return Self::chat_words(said, raw);
        }
        let roman = ROMAN.iter().find(|(numeral, _)| *numeral == raw);
        if let Some(&(_, number)) = roman.filter(|_| previous.starts_with(char::is_uppercase)) {
            let words = if listed(CARDINAL_AFTER, &previous.to_lowercase()) {
                cardinal(number)
            } else {
                format!("the {}", ordinal(number))
            };
            return words.split(' ').map(|w| Word::new(w, raw)).collect();
        }
        let possessive = lower.ends_with("'s");
        let stem = if possessive {
            &raw[..raw.len() - 2]
        } else {
            raw
        };
        let alphabetic = |s: &str| !s.is_empty() && s.chars().all(char::is_alphabetic);
        if stem.len() == 1 && alphabetic(stem) {
            // "A" is the article unless it labels something: "Plan A.", "vitamin A"
            let label = stem == "A"
                && !previous.is_empty()
                && (!following || !fresh && listed(LABELLED, &previous.to_lowercase()));
            if matches!(stem, "a" | "A" | "I" | "i") && !possessive && !label {
                return vec![Word::new(stem.to_lowercase(), raw)];
            }
            return vec![Word::spelled(lower, raw)];
        }
        let same = lower.chars().all(|c| lower.starts_with(c));
        if stem.len() > 2
            && same
            && stem.starts_with(['S', 's', 'Z', 'z'])
            && (all_caps || !is_upper(stem))
        {
            return vec![hiss(Word::new(lower, raw))]; // "Sss", "Zzzz"
        }
        let is_word = self.known(&stem.to_lowercase());
        if is_upper(stem)
            && alphabetic(stem)
            && (2..=5).contains(&stem.len())
            && (!all_caps || !is_word)
            && (listed(INITIALISMS, stem) || !is_word)
        {
            return vec![Word::spelled(lower, raw)];
        }
        if !alphabetic(&raw.replace('\'', "")) {
            return vec![];
        }
        // iOS, macOS, eSIM: small letters, then capitals that are named
        let chars: Text = raw.chars().collect();
        let capitals = rx!(r"[a-z]+(?:[A-Z][a-z]+)*[A-Z]{2,}(?:'s)?")
            .full(&chars)
            .is_some();
        if capitals || !self.known(&lower) {
            if !capitals {
                let said = unstretched(&lower).into_iter().find(|w| self.known(w));
                if let Some(word) = said {
                    return vec![Word::new(word, raw)]; // "soooo"
                }
            }
            let parts = rx!(r"[A-Z]?[a-z']+|[A-Z]+(?![a-z])").all(&chars);
            let parts: Vec<String> = parts.map(|m| m.whole()).collect();
            if parts.len() > 1 && parts.concat() == raw {
                let mut out: Vec<Word> = vec![]; // iPhone, YouTube
                for part in &parts {
                    let lower = part.to_lowercase();
                    let named = capitals && listed(INITIALISMS, part);
                    let spell = part.len() == 1 || named || is_upper(part) && !self.known(&lower);
                    match out.last_mut() {
                        Some(last) if capitals && last.spell && (spell || part == "'s") => {
                            last.text += &lower; // i + OS
                            last.raw += part;
                        }
                        _ => out.push(Word {
                            attach: !out.is_empty(),
                            spell,
                            ..Word::new(lower, part.as_str())
                        }),
                    }
                }
                return out;
            }
        }
        vec![Word::new(lower, raw)]
    }

    pub fn tokens(&self, text: &str) -> Vec<Token> {
        let (text, inline) = self.rewrite(text);
        let runs: Vec<String> = rx!(r"[A-Za-z]{2,}").all(&text).map(|m| m.whole()).collect();
        let capitals = runs.iter().filter(|r| is_upper(r)).count();
        let all_caps = runs.len() >= 3 && capitals as f64 >= 0.6 * runs.len() as f64;
        let mut out: Vec<Token> = vec![];
        let (mut attach, mut previous, mut fresh) = (false, String::new(), true);
        // where "Ss" or "Zz" stands apart, and where a spelling that is read only as a reply does
        let (mut short, mut replies) = (vec![], vec![]);
        let pattern = "\u{e000}([A-Za-z ]+)\u{e001}|\u{e003}(.)\u{e003}|('?[A-Za-z]+(?:'[A-Za-z]+)*)|(\\d+)|(-)|(\\S)";
        for m in rx!(pattern).all(&text) {
            let before = m.before().last().copied().unwrap_or(' ');
            let after = m.after();
            let alnum_next = after.first().is_some_and(|c| c.is_alphanumeric());
            if m.has(5) {
                attach =
                    matches!(out.last(), Some(Token::Word(_))) && !is_space(before) && alnum_next;
                continue;
            }
            let mut new = vec![];
            if let Some(letters) = m.maybe(1) {
                new.push(Word::spelled(
                    letters.replace(' ', "").to_lowercase(),
                    letters,
                ));
            } else if let Some(at) = m.span(2) {
                let number = (text[at.start] as u32).checked_sub(INLINE_BASE);
                if let Some((written, phones)) = number.and_then(|n| inline.get(n as usize)) {
                    new.push(Word {
                        phones: Some(phones.clone()),
                        ..Word::new(written.to_lowercase(), written.as_str())
                    });
                }
            } else if let Some(mut word) = m.maybe(3) {
                let lower = word.to_lowercase();
                if word.starts_with('\'') && !listed(LEADING_APOSTROPHE, &lower) {
                    out.push(Token::Mark('\''));
                    word.remove(0);
                } else if word.starts_with('\'') && !self.known(&lower) {
                    word.remove(0);
                }
                let following = rx!(r"\s*[A-Za-z]").at_start(after).is_some();
                new = self.words(&word, all_caps, &previous, following, fresh);
                let apart = is_space(before) || "\"'".contains(before);
                if matches!(word.as_str(), "Ss" | "ss" | "Zz" | "zz")
                    && new.len() == 1
                    && (apart || before == '(')
                    && rx!("[.!?…,;:—\"')]*(?:\\s|$)").at_start(after).is_some()
                {
                    short.push(out.len());
                }
                // a reply stands free: not "(k)", "/k/", and not before a colon
                if self.tables.replies.contains(&word.to_lowercase())
                    && (word.len() > 1 || is_lower(&word))
                    && new.len() == 1
                    && apart
                    && rx!("(?:[.?…,;—]*[\"']?(?:\\s|$)|!+[\"']?\\s*$)")
                        .at_start(after)
                        .is_some()
                {
                    replies.push(out.len());
                }
                previous = word;
            } else if let Some(number) = m.maybe(4) {
                let words = number_words(&number);
                new.extend(words.split(' ').map(|w| Word::new(w, number.as_str())));
            } else if is_mark(text[m.start()]) {
                let mark = text[m.start()];
                if !(mark == '\'' && before.is_alphanumeric() && alnum_next) {
                    out.push(Token::Mark(mark));
                }
                fresh |= ".!?;…".contains(mark);
                attach = false;
                continue;
            }
            if attach && let Some(first) = new.first_mut() {
                first.attach = true;
            }
            fresh &= new.is_empty();
            attach = false;
            out.extend(new.into_iter().map(Token::Word));
        }
        hisses(&mut out, &short);
        for &place in replies.iter().rev() {
            if is_reply(&out, place)
                && let Some(raw) = out[place].word().map(|w| w.raw.clone())
                && let Some(said) = self.tables.chat.get(&raw.to_lowercase())
            {
                let words = Self::chat_words(said, &raw).into_iter().map(Token::Word);
                out.splice(place..place + 1, words);
            }
        }
        out
    }
}

/// Words whose accent is the only sign of how they are read, then every other accent dropped.
fn accents(text: &[char]) -> Text {
    let said = |word: &str| match word {
        "résumé" | "resumé" => "R EH1 Z AH0 M EY2",
        "exposé" => "EH2 K S P OW0 Z EY1",
        "rosé" => "R OW0 Z EY1",
        "pâté" => "P AA0 T EY1",
        "maté" => "M AA1 T EY2",
        "saké" => "S AA1 K EY2",
        _ => "L AA0 M EY1",
    };
    let words = rx!(i r"\b(résumé|resumé|exposé|rosé|pâté|maté|saké|lamé)(s?)\b");
    let text = words.sub(text, |m| {
        let plural = if m.get(2).is_empty() { "" } else { " Z" };
        format!("{{{}{plural}}}", said(&m.get(1).to_lowercase()))
    });
    let mut out = Vec::with_capacity(text.len());
    text.into_iter().for_each(|c| plain_letter(c, &mut out));
    out
}

/// What the dates of a text say about "3/4".
#[derive(Clone, Copy)]
struct Dates {
    /// The text writes the day first.
    day_first: bool,
    /// It has a date with its year.
    full: bool,
}

fn read_dates(mut text: Text) -> (Text, Dates) {
    let seen: Vec<(u128, u128)> =
        rx!(r"(?<![\d/.])(\d{1,2})/(\d{1,2})(?:/(?:\d{4}|\d{2}))?(?![\d/])")
            .all(&text)
            .map(|m| (int(&m.get(1)), int(&m.get(2))))
            .filter(|&pair| pair != (24, 7))
            .collect();
    let day_first = seen.iter().any(|&(a, b)| a > 12 && b <= 12)
        && !seen.iter().any(|&(a, b)| b > 12 && a <= 12);
    let full = rx!(r"(?<![\d/])\d{1,2}/\d{1,2}/(?:\d{4}|\d{2})(?![\d/])").is_in(&text);

    let year_first = |m: &Match<'_>| {
        let said = date(int(&m.get(2)), int(&m.get(3)), m.maybe(1), false);
        said.unwrap_or_else(|| m.whole())
    };
    text = rx!(r"(?<![\d-])(\d{4})-(\d{1,2})-(\d{1,2})(?![\d-])").sub(&text, year_first);
    text = rx!(r"(?<![\d/])(\d{4})/(\d{1,2})/(\d{1,2})(?![\d/])").sub(&text, year_first);
    text = rx!(r"(?<![\d.])(\d{1,2})\.(\d{1,2})\.(\d{4})(?!\d|\.\d)").sub(&text, dot_date);
    text = rx!(r"(?<![\d/])(\d{1,2})/(\d{1,2})/(\d{4}|\d{2})(?![\d/])").sub(&text, |m| {
        let (mut month, mut day) = (int(&m.get(1)), int(&m.get(2)));
        if month > 12 && day <= 12 || day_first && day <= 12 {
            (month, day) = (day, month);
        }
        date(month, day, m.maybe(3), false).unwrap_or_else(|| m.whole())
    });
    text = rx!(format!(
        r"\b({MONTH})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\s?[-—]\s?(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?(?![\d:])"
    ))
    .sub(&text, days_of_month);
    text = rx!(format!(
        r"(?<![\d.,/:-])(\d{{1,2}})(?:st|nd|rd|th)?\s?[-—]\s?(\d{{1,2}})(?:st|nd|rd|th)?\s+({MONTH})\b(?:,?\s+(\d{{4}}))?"
    ))
    .sub(&text, days_of_month);
    text = rx!(format!(
        r"\b({MONTH})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?(?![\d:])"
    ))
    .sub(&text, |m| {
        let said = date(month_number(&m.get(1)), int(&m.get(2)), m.maybe(3), false);
        said.unwrap_or_else(|| m.whole())
    });
    text = rx!(format!(
        r"(?<![\d.,/:-])(\d{{1,2}})(?:st|nd|rd|th)?\s+({MONTH})\b(\.(?=\s+[a-z\d]))?(?:,?\s+(\d{{4}}))?"
    ))
    .sub(&text, day_month);
    (text, Dates { day_first, full })
}

/// "14/03", "12/10" as a day of the year, or `None` when it is a fraction.
fn short_date(m: &Match<'_>, dates: Dates) -> Option<String> {
    let (first_text, second_text) = (m.get(1), m.get(2));
    let size = |s: &str| s.chars().count();
    if size(&first_text) > 2 || size(&second_text) > 2 {
        return None;
    }
    let (mut month, mut day) = (int(&first_text), int(&second_text));
    let before = words_before(m.text, m.start(), 4);
    if (1..=12).contains(&month) && (20..=49).contains(&day) && before.iter().any(|w| w == "card") {
        let name = MONTHS[month as usize - 1];
        return Some(format!(" {name} {} ", year(2000 + day))); // a card that expires 08/27
    }
    let last = before.last().map_or("", String::as_str);
    let classic = month < day && CLASSIC_FRACTIONS.contains(&day); // 1/2, 3/4, 7/10
    let zero = |s: &str| size(s) == 2 && s.starts_with('0');
    if !(zero(&first_text)
        || zero(&second_text)
        || (13..=31).contains(&month) && day <= 12 && (month, day) != (24, 7)
        || listed(DATE_BEFORE, last) && (!classic || last == "on")
        || dates.full && !classic && month != day)
    {
        return None;
    }
    if month > 12 || dates.day_first && day <= 12 {
        (month, day) = (day, month);
    }
    date(month, day, None, false)
}

fn fraction(m: &Match<'_>, dates: Dates) -> String {
    if let Some(date) = short_date(m, dates) {
        return date;
    }
    let (top, bottom) = (int(&m.get(1)), int(&m.get(2)));
    if (top, bottom) == (24, 7) || top == bottom {
        return format!(" {} {} ", cardinal(top), cardinal(bottom)); // fifty fifty
    }
    if !(1..100).contains(&top) || !(2..=100).contains(&bottom) {
        return format!(
            " {} over {} ",
            cardinal_of(&m.get(1)),
            cardinal_of(&m.get(2))
        );
    }
    format!(" {} ", fraction_words(top, bottom, false))
}

/// Fractions, ranges, powers.
fn ranges(mut text: Text, dates: Dates) -> Text {
    text = rx!(r"(?<![\d/.,-])(\d+) (\d)/(2|3|4|5|6|8|10|16)(?![\d/]|\.\d)")
        .sub(&text, mixed_fraction);
    text = rx!(r"(?<![\d/.])(\d+)/(\d+)(?![\d/]|\.\d)").sub(&text, |m| fraction(m, dates));
    text = rx!(r"(?<![\w.,-])(\d{4})[-–](\d{4})(?![\w.,-])").sub(&text, |m| {
        format!(" {} to {} ", year(int(&m.get(1))), year(int(&m.get(2))))
    });
    text = rx!(r"(?<![\w.,-])(\d+)[-–](\d+)(?![\w-]|[.,]\d)").sub(&text, |m| {
        format!(
            " {} to {} ",
            number_words(&m.get(1)),
            number_words(&m.get(2))
        )
    });
    text =
        rx!(r"(?<![\w.])(\d+)x\b").sub(&text, |m| format!(" {} times ", number_words(&m.get(1))));
    rx!(r"(?<=\d)\^(?=\d)").sub(&text, |_| " to the power of ".into())
}

/// Spellings a word stretched for emphasis may stand for. A letter typed three times or more is
/// cut to one or two: "sooo", "goood", "alll".
fn unstretched(word: &str) -> Vec<String> {
    // runs of one letter
    let mut runs: Vec<(char, usize)> = vec![];
    for c in word.chars() {
        match runs.last_mut() {
            Some((last, n)) if *last == c => *n += 1,
            _ => runs.push((c, 1)),
        }
    }
    let Some(&(end, end_size)) = runs.last().filter(|_| runs.iter().any(|r| r.1 >= 3)) else {
        return vec![];
    };
    let cut = |inside: bool, last: bool| -> String {
        let count = runs.len();
        let letters = runs.iter().enumerate().map(|(i, &(c, n))| {
            let double = if i + 1 == count { last } else { inside };
            let n = if n < 3 { n } else { 1 + double as usize };
            c.to_string().repeat(n)
        });
        letters.collect()
    };
    let to = runs.len() == 2 && runs[0] == ('t', 1) && end == 'o';
    let liked = end_size >= 3 && "lfsz".contains(end) || runs.len() == 1 && end == 'm' || to;
    let mut out: Vec<String> = vec![];
    for (inside, last) in [
        (true, liked),
        (true, !liked),
        (false, liked),
        (false, !liked),
    ] {
        let word = cut(inside, last);
        if !out.contains(&word) {
            out.push(word);
        }
    }
    out
}

/// A word said as its first consonant alone.
fn hiss(word: Word) -> Word {
    let sound = if word.text.starts_with('z') { "z" } else { "s" };
    Word {
        phones: Some(vec![(sound, 0)]),
        ..word
    }
}

/// "Ss!" and "Sh, ss, tsk" are a hiss. Beside an ordinary word the two letters stay letters, as
/// in "the ss"; quotation marks and brackets do not part them from it.
fn hisses(out: &mut [Token], places: &[usize]) {
    let one_clause = |t: &Token| t.word().is_some() || t.is_mark_in("\"'()");
    for &place in places {
        let first = out[..place].iter().rposition(|t| !one_clause(t));
        let first = first.map_or(0, |i| i + 1);
        let last = out[place + 1..].iter().position(|t| !one_clause(t));
        let last = last.map_or(out.len(), |i| place + 1 + i);
        let sound = |w: &Word| {
            let same = w.text.chars().all(|c| w.text.starts_with(c));
            listed(SOUNDS, &w.text) || w.phones.is_some() && same && !w.text.is_empty()
        };
        if out[first..last].iter().filter_map(Token::word).all(sound)
            && let Token::Word(word) = &mut out[place]
        {
            *word = hiss(std::mem::take(word));
        }
    }
}

/// Whether the word at `place` is a clause by itself: "k", "k, thanks", "see you there, k?", but
/// not one of a list: "i, j, k".
fn is_reply(out: &[Token], place: usize) -> bool {
    let quotes = |t: &&Token| t.is_mark_in("\"'()");
    let mut commas = 0;
    let before = out[..place].iter().rev().skip_while(quotes);
    let after = out[place + 1..].iter().skip_while(quotes);
    let sides: [&mut dyn Iterator<Item = &Token>; 2] =
        [&mut before.into_iter(), &mut after.into_iter()];
    for side in sides {
        match side.next() {
            None => {}
            Some(Token::Word(_)) => return false, // a word in the same clause: "the value of k"
            Some(Token::Mark(',')) => {
                commas += 1;
                let beyond = side.next().and_then(Token::word);
                if beyond.is_some_and(|w| w.text.chars().count() == 1 && w.text != "i") {
                    return false;
                }
            }
            Some(Token::Mark(_)) => {}
        }
    }
    commas < 2
}
