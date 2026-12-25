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

//! English text normalisation: typographic characters become the ones the model was trained
//! on, symbols are spelled out, and [`words`] rewrites numbers, money, dates and addresses.
//!
//! The English half of the reference runtime's normaliser, adapted from ptts 0.10.1
//! (gradium-ai/xn-ptts, MIT; see LICENSE-ptts). Other languages are not ported.

mod tlds;
mod words;

use words::{is_currency_symbol, rewrite_text, rewrite_word};

/// Character sink that keeps the output free of the punctuation pile-ups the substitutions
/// below would otherwise produce: a `.` or `,` swallows any whitespace and punctuation
/// immediately before it, and runs of whitespace collapse to a single space.
struct StringAppender {
    buffer: Vec<char>,
}

impl StringAppender {
    fn push(&mut self, c: char) {
        if c == '.' || c == ',' {
            while self
                .buffer
                .last()
                .is_some_and(|&l| l.is_whitespace() || (l.is_ascii_punctuation() && !self.keeps(l)))
            {
                self.buffer.pop();
            }
        }
        self.buffer.push(c);
    }

    fn push_str(&mut self, s: &str) {
        for c in s.chars() {
            self.push(c);
        }
    }

    /// Whether `last`, the last character pushed, stays before a `.` or `,`. Quotes do: dropping
    /// a closing one would leave the opening one unbalanced. So do the symbols the rewrite rules
    /// read: `@` and `+`, which are spelled out after the rules, and the `$` of an amount, as in
    /// "it costs 5$.". So do `%`, `#` and `&`, which the model reads aloud: dropping one changes
    /// what is said.
    fn keeps(&self, last: char) -> bool {
        match last {
            '"' | '\'' | '@' | '+' | '%' | '#' | '&' => true,
            '$' => self.buffer.len() >= 2 && self.buffer[self.buffer.len() - 2].is_ascii_digit(),
            _ => false,
        }
    }

    fn ends_with_one(&self) -> bool {
        let b = &self.buffer[..self
            .buffer
            .iter()
            .rposition(|c| !c.is_whitespace())
            .map_or(0, |i| i + 1)];
        b.last() == Some(&'1')
            && !b
                .len()
                .checked_sub(2)
                .is_some_and(|i| b[i].is_ascii_digit() || b[i] == '.' || b[i] == ',')
    }

    /// Whether the text ends with an "n" or "N" that is a word of its own, with or without a
    /// period: before a `°` or the ordinal sign `º`, it is the number sign, written "n°" in
    /// French and "n.º" or "nº" in Spanish and Portuguese, rather than "n degrees".
    fn ends_with_n(&self) -> bool {
        let b = self.buffer.strip_suffix(&['.']).unwrap_or(&self.buffer);
        matches!(b.last(), Some('n' | 'N'))
            && !b
                .len()
                .checked_sub(2)
                .is_some_and(|i| b[i].is_alphanumeric())
    }

    /// Whether the text ends with a digit and then whitespace, as before the `€` of "250 €".
    fn ends_with_spaced_digit(&self) -> bool {
        let b = &self.buffer;
        self.last_is_whitespace()
            && b.iter()
                .rev()
                .find(|c| !c.is_whitespace())
                .is_some_and(char::is_ascii_digit)
    }

    /// The letters the text ends with, the word a superscript is written after.
    fn trailing_word(&self) -> String {
        let n = self
            .buffer
            .iter()
            .rev()
            .take_while(|c| c.is_ascii_alphabetic())
            .count();
        self.buffer[self.buffer.len() - n..].iter().collect()
    }

    /// Whether the word the text ends with follows a number, as a unit does: "40 km", "40km".
    fn unit_after_number(&self) -> bool {
        let n = self
            .buffer
            .iter()
            .rev()
            .take_while(|c| c.is_ascii_alphabetic())
            .count();
        let before = &self.buffer[..self.buffer.len() - n];
        let before = before.strip_suffix(&[' ']).unwrap_or(before);
        before.last().is_some_and(char::is_ascii_digit)
    }

    /// Whether the text ends with a word of plain digits, as "9" before the dash of "9–17" and
    /// not "1/7" before the dash between two dates.
    fn ends_with_plain_number(&self) -> bool {
        let word = self.buffer.iter().rev().take_while(|c| !c.is_whitespace());
        let mut any = false;
        for c in word {
            if !c.is_ascii_digit() {
                return false;
            }
            any = true;
        }
        any
    }

    /// Whether the text ends with a decimal of a few digits, "4.2", which may start a range.
    fn ends_with_short_decimal(&self) -> bool {
        let word: Vec<char> = self
            .buffer
            .iter()
            .rev()
            .take_while(|c| !c.is_whitespace())
            .copied()
            .collect();
        // Read backwards, so the point's position is the number of decimals.
        let Some(decimals) = word.iter().position(|c| *c == '.') else {
            return false;
        };
        (1..=3).contains(&decimals)
            && (1..=3).contains(&(word.len() - decimals - 1))
            && word
                .iter()
                .enumerate()
                .all(|(i, c)| i == decimals || c.is_ascii_digit())
    }

    /// `word` as a word of its own, for a symbol read aloud.
    fn push_spoken(&mut self, word: &str) {
        self.push_whitespace();
        self.push_str(word);
        self.push_whitespace();
    }

    fn into_string(mut self) -> String {
        self.pop_whitespace();
        self.buffer.into_iter().collect()
    }

    fn last_is_whitespace(&self) -> bool {
        self.buffer.last().is_some_and(|c| c.is_whitespace())
    }

    fn push_whitespace(&mut self) {
        if !self.last_is_whitespace() && !self.buffer.is_empty() {
            self.push(' ');
        }
    }

    fn pop_whitespace(&mut self) {
        while self.last_is_whitespace() {
            self.buffer.pop();
        }
    }
}

/// Letters with a diacritic the tokenizer has no piece for, which it would otherwise hand the
/// model as raw bytes, paired with the letter they fold to.
const FOLDS: &str = "ÌIÒOÝYìiòoýyÿyĀAāaĂAăaĄAąaĆCćcĈCĉcĊCċcČCčcĎDďdĒEēeĔEĕeĖEėeĘEęeĚEěeĜGĝgĞGğgĠGġgĢGģgĤHĥhĨIĩiĪIīiĬIĭiĮIįiİIĴJĵjĶKķkĹLĺlĻLļlĽLľlŃNńnŅNņnŇNňnŌOōoŎOŏoŐOőoŔRŕrŖRŗrŘRřrŚSśsŜSŝsŞSşsŠSšsŢTţtŤTťtŨUũuŪUūuŬUŭuŮUůuŰUűuŲUųuŴWŵwŶYŷyŸYŹZźzŻZżzŽZžzƠOơoƯUưuǍAǎaǏIǐiǑOǒoǓUǔuǕUǖuǗUǘuǙUǚuǛUǜuǞAǟaǠAǡaǦGǧgǨKǩkǪOǫoǬOǭoǰjǴGǵgǸNǹnǺAǻaȀAȁaȂAȃaȄEȅeȆEȇeȈIȉiȊIȋiȌOȍoȎOȏoȐRȑrȒRȓrȔUȕuȖUȗuȘSșsȚTțtȞHȟhȦAȧaȨEȩeȪOȫoȬOȭoȮOȯoȰOȱoȲYȳyḀAḁaḂBḃbḄBḅbḆBḇbḈCḉcḊDḋdḌDḍdḎDḏdḐDḑdḒDḓdḔEḕeḖEḗeḘEḙeḚEḛeḜEḝeḞFḟfḠGḡgḢHḣhḤHḥhḦHḧhḨHḩhḪHḫhḬIḭiḮIḯiḰKḱkḲKḳkḴKḵkḶLḷlḸLḹlḺLḻlḼLḽlḾMḿmṀMṁmṂMṃmṄNṅnṆNṇnṈNṉnṊNṋnṌOṍoṎOṏoṐOṑoṒOṓoṔPṕpṖPṗpṘRṙrṚRṛrṜRṝrṞRṟrṠSṡsṢSṣsṤSṥsṦSṧsṨSṩsṪTṫtṬTṭtṮTṯtṰTṱtṲUṳuṴUṵuṶUṷuṸUṹuṺUṻuṼVṽvṾVṿvẀWẁwẂWẃwẄWẅwẆWẇwẈWẉwẊXẋxẌXẍxẎYẏyẐZẑzẒZẓzẔZẕzẖhẗtẘwẙyẠAạaẢAảaẤAấaẦAầaẨAẩaẪAẫaẬAậaẮAắaẰAằaẲAẳaẴAẵaẶAặaẸEẹeẺEẻeẼEẽeẾEếeỀEềeỂEểeỄEễeỆEệeỈIỉiỊIịiỌOọoỎOỏoỐOốoỒOồoỔOổoỖOỗoỘOộoỚOớoỜOờoỞOởoỠOỡoỢOợoỤUụuỦUủuỨUứuỪUừuỬUửuỮUữuỰUựuỲYỳyỴYỵyỶYỷyỸYỹy";

/// The letter `c` folds to in [`FOLDS`], if it has a diacritic listed there.
fn unaccented(c: char) -> Option<char> {
    if (c as u32) < 0xCC {
        return None;
    }
    let mut it = FOLDS.chars();
    while let (Some(a), Some(b)) = (it.next(), it.next()) {
        if a == c {
            return Some(b);
        }
    }
    None
}

/// The ASCII digit `c` stands for, when it is an Arabic-Indic, Persian, Devanagari or
/// full-width digit.
fn native_digit(c: char) -> Option<char> {
    let zero = match c {
        '٠'..='٩' => '٠',
        '۰'..='۹' => '۰',
        '०'..='९' => '०',
        '０'..='９' => '０',
        _ => return None,
    };
    char::from_u32('0' as u32 + (c as u32 - zero as u32))
}

/// The ASCII form of a full-width Latin letter or symbol, and the narrow yen and won signs.
/// Full-width punctuation stays: the Japanese and Korean tokenizers have pieces for it.
fn fullwidth(c: char) -> Option<char> {
    match c {
        'Ａ'..='Ｚ'
        | 'ａ'..='ｚ'
        | '＄'
        | '％'
        | '＋'
        | '＝'
        | '＠'
        | '／'
        | '＃'
        | '＆'
        | '＊'
        | '－' => char::from_u32(c as u32 - 0xFEE0),
        '￥' => Some('¥'),
        '￦' => Some('₩'),
        _ => None,
    }
}

/// Whether `chars` start with digits that end the word, "15" in "#15." but not in "#15-B".
fn plain_number(mut chars: std::iter::Peekable<std::str::Chars<'_>>) -> bool {
    let mut digits = 0;
    while chars.next_if(char::is_ascii_digit).is_some() {
        digits += 1;
    }
    digits > 0
        && chars
            .peek()
            .is_none_or(|c| !c.is_alphanumeric() && !matches!(c, '-' | '/'))
}

/// Whether `chars` start with a code to read after "number": letters, digits and dashes with a
/// digit, and a letter or a part after a dash with a leading zero.
fn hash_code(chars: std::iter::Peekable<std::str::Chars<'_>>) -> bool {
    let code: String = chars
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '-')
        .collect();
    let code = code.trim_end_matches('-');
    code.starts_with(|c: char| c.is_ascii_alphanumeric())
        && code.contains(|c: char| c.is_ascii_digit())
        && (code.contains(|c: char| c.is_ascii_alphabetic()) || code.contains("-0"))
}

/// Whether one space and then an amount follow, as after the symbol of "€ 5,50": digits that
/// do not run into a dash, which would make them a range.
fn spaced_amount_follows(chars: &std::iter::Peekable<std::str::Chars<'_>>) -> bool {
    let mut ahead = chars.clone();
    ahead.next().is_some_and(char::is_whitespace)
        && ahead.clone().next().is_some_and(|c| c.is_ascii_digit())
        && ahead.find(|c| !c.is_ascii_digit()) != Some('-')
}

fn subscript(c: char) -> Option<char> {
    Some(match c {
        '₀'..='₉' => char::from(b'0' + (c as u32 - '₀' as u32) as u8),
        '₊' => '+',
        '₋' => '-',
        'ₐ' => 'a',
        'ₑ' => 'e',
        'ₒ' => 'o',
        'ₓ' => 'x',
        'ₕ' => 'h',
        'ₖ' => 'k',
        'ₗ' => 'l',
        'ₘ' => 'm',
        'ₙ' => 'n',
        'ₚ' => 'p',
        'ₛ' => 's',
        'ₜ' => 't',
        'ᵢ' => 'i',
        'ⱼ' => 'j',
        _ => return None,
    })
}

fn superscript(c: char) -> Option<char> {
    Some(match c {
        '⁰' => '0',
        '¹' => '1',
        '²' => '2',
        '³' => '3',
        '⁴'..='⁹' => char::from(b'4' + (c as u32 - '⁴' as u32) as u8),
        '⁻' => '-',
        '⁺' => '+',
        'ⁿ' => 'n',
        _ => return None,
    })
}

fn is_emoji(c: char) -> bool {
    let c = c as u32;
    matches!(c,
        // Every pictograph block from mahjong tiles to the symbols and pictographs extension:
        // "🎉", "🏆" and "🌍" sit below the emoticons, and flags (regional indicators) in between.
        0x1F000..=0x1FAFF |
        0x2600..=0x27BF |
        0x2B00..=0x2BFF |
        // The variation selector and joiner that emoji sequences leave behind: "☀️", "👩‍💻".
        0xFE0F | 0x200D
    )
}

/// Unicode characters that read as a double quotation mark: guillemets,
/// including the single-angle `‹ ›` pair, which quotes speech in the same way
/// the double one does, the curly and reversed variants, the low-9 ones
/// sitting on the baseline (German/Czech opening quotes), double primes,
/// dingbat and CJK corner quotes, and the fullwidth form.
fn is_double_quote(c: char) -> bool {
    matches!(
        c,
        '»' | '«'
            | '‹'
            | '›'
            | '“'
            | '”'
            | '„'
            | '‟'
            | '″'
            | '‶'
            | '⹂'
            | '❝'
            | '❞'
            | '❠'
            | '〝'
            | '〞'
            | '〟'
            | '＂'
    )
}

/// Unicode characters that read as a single quotation mark or apostrophe:
/// the curly and reversed variants, the low-9 one sitting on the baseline,
/// primes, dingbat quotes, the fullwidth form and the modifier letter and
/// accent characters commonly typed in place of an apostrophe.
fn is_single_quote(c: char) -> bool {
    matches!(
        c,
        '‘' | '’'
            | '‚'
            | '‛'
            | '′'
            | '‵'
            | '❛'
            | '❜'
            | '❟'
            | '＇'
            | 'ʼ'
            | 'ʻ'
            | 'ʹ'
            | '´'
            | '`'
    )
}

/// The spoken form of a mathematical sign.
fn symbol(c: char) -> Option<&'static str> {
    Some(match c {
        '×' => "times",
        '÷' => "divided by",
        '≤' => "less than or equal to",
        '≥' => "greater than or equal to",
        '≠' => "is not equal to",
        '≈' => "approximately",
        '√' => "square root of",
        '∞' => "infinity",
        '∑' => "sigma",
        '‰' => "per mille",
        _ => return None,
    })
}

fn greek(c: char) -> Option<&'static str> {
    const NAMES: [&str; 24] = [
        "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa",
        "lambda", "mu", "nu", "xi", "omicron", "pi", "rho", "sigma", "tau", "upsilon", "phi",
        "chi", "psi", "omega",
    ];
    let i = match c {
        'α'..='ρ' => c as usize - 'α' as usize,
        'ς' => 17,
        'σ'..='ω' => c as usize - 'α' as usize - 1,
        'Α'..='Ρ' => c as usize - 'Α' as usize,
        'Σ'..='Ω' => c as usize - 'Α' as usize - 1,
        _ => return None,
    };
    NAMES.get(i).copied()
}

/// "km" and "2" as "square kilometers".
fn area_unit(unit: &str, n: &str) -> Option<&'static str> {
    Some(match (unit, n) {
        ("m", "2") => "square meters",
        ("km", "2") => "square kilometers",
        ("cm", "2") => "square centimeters",
        ("mm", "2") => "square millimeters",
        ("mi", "2") => "square miles",
        ("m", "3") => "cubic meters",
        ("cm", "3") => "cubic centimeters",
        _ => return None,
    })
}

fn power(n: &str) -> String {
    match n {
        "2" => "squared".into(),
        "3" => "cubed".into(),
        n => format!("to the power of {n}"),
    }
}

/// Rewrite English `input` the way the model was trained to read it.
///
/// Quotes and dashes fold to ASCII, bullets, arrows and emoji go, `;`, brackets and a loose
/// `:` become commas, symbols are spelled out, and then each word goes to the rules.
pub fn normalize(input: &str) -> String {
    let mut res = StringAppender { buffer: Vec::new() };
    let mut chars = input.chars().peekable();
    let mut prev = None;
    while let Some(c) = chars.next() {
        let digit_next = chars.peek().is_some_and(char::is_ascii_digit);
        match c {
            c if is_double_quote(c) => res.push('"'),
            c if is_single_quote(c) => res.push('\''),
            '‐' | '‑' | '‒' | '―' => res.push('-'),
            '★' | '☆' => {
                let mut full = usize::from(c == '★');
                let mut empty = usize::from(c == '☆');
                while let Some(next) = chars.next_if(|&c| c == '★' || c == '☆') {
                    full += usize::from(next == '★');
                    empty += usize::from(next == '☆');
                }
                let half = chars.next_if_eq(&'½').is_some();
                let n = if half {
                    format!("{full}.5")
                } else {
                    full.to_string()
                };
                res.push_spoken(&match empty {
                    0 => format!("{n} stars"),
                    _ => format!("{n} out of {} stars", full + empty + usize::from(half)),
                });
            }
            // "n°" is the number sign.
            '°' | 'º' if res.ends_with_n() => {
                res.buffer.pop_if(|c| *c == '.');
                let capital = res.buffer.pop() == Some('N');
                res.push_spoken(if capital { "Number" } else { "number" });
            }
            '°' | '℃' | '℉' => {
                res.push_spoken(if res.ends_with_one() {
                    "degree"
                } else {
                    "degrees"
                });
                let scale = match (c, chars.peek()) {
                    ('℃', _) | ('°', Some('C' | 'م')) => Some("Celsius"),
                    ('℉', _) | ('°', Some('F' | 'ف')) => Some("Fahrenheit"),
                    _ => None,
                };
                let mut after = chars.clone();
                if c == '°' {
                    after.next();
                }
                if let Some(scale) =
                    scale.filter(|_| !after.peek().is_some_and(|c| c.is_ascii_alphanumeric()))
                {
                    if c == '°' {
                        chars.next();
                    }
                    res.push_str(scale);
                }
            }
            c if native_digit(c).is_some() => res.push(native_digit(c).unwrap_or(c)),
            '٫' => res.push('.'),
            '٬' => res.push(','),
            '٪' => res.push('%'),
            // Bidirectional and byte-order marks say nothing aloud.
            '\u{200E}'
            | '\u{200F}'
            | '\u{061C}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2066}'..='\u{2069}'
            | '\u{FEFF}' => {}
            c if fullwidth(c).is_some() => res.push(fullwidth(c).unwrap_or(c)),
            c if unaccented(c).is_some() => res.push(unaccented(c).unwrap_or(c)),
            c if subscript(c).is_some() => res.push(subscript(c).unwrap_or(c)),
            c if superscript(c).is_some() => {
                let mut n: String = superscript(c).into_iter().collect();
                while let Some(d) = chars.peek().and_then(|&c| superscript(c)) {
                    n.push(d);
                    chars.next();
                }
                let unit = res.trailing_word();
                if let Some(area) = area_unit(&unit, &n).filter(|_| res.unit_after_number()) {
                    res.buffer.truncate(res.buffer.len() - unit.chars().count());
                    res.push_str(area);
                } else if prev.is_some_and(|p: char| p.is_alphanumeric() || p == ')') {
                    res.push_spoken(&power(&n));
                } else {
                    res.push_str(&n);
                }
            }
            c if greek(c).is_some() => res.push_spoken(greek(c).unwrap_or_default()),
            c if symbol(c).is_some() => res.push_spoken(symbol(c).unwrap_or_default()),
            '±' => res.push_spoken("plus or minus"),
            // "#15" and "#A12", not "#2026-77", which would read as a range.
            '#' if plain_number(chars.clone()) || hash_code(chars.clone()) => {
                res.push_spoken("number")
            }
            '<' | '>'
                if prev.is_none_or(char::is_whitespace)
                    && chars
                        .clone()
                        .find(|c| *c != ' ')
                        .is_some_and(|c| c.is_ascii_digit()) =>
            {
                res.push_spoken(if c == '<' {
                    "less than"
                } else {
                    "greater than"
                })
            }
            '¼' | '½' | '¾' => {
                let part = match c {
                    '¼' => "a quarter",
                    '½' => "a half",
                    _ => "three quarters",
                };
                match prev.is_some_and(|p: char| p.is_ascii_digit()) {
                    true => res.push_spoken(&format!("and {part}")),
                    false => res.push_spoken(part),
                }
            }
            '❤' | '♥' => {
                chars.next_if_eq(&'\u{FE0F}');
                res.push_spoken("love");
            }
            '~' if digit_next => res.push_spoken("about"),
            '*' if prev.is_none_or(char::is_whitespace) && digit_next => res.push_spoken("star"),
            // An en dash between two numbers is a range.
            '–' if (res.ends_with_plain_number() || res.ends_with_short_decimal())
                && digit_next =>
            {
                res.push('-')
            }
            '-' if chars.peek() == Some(&'-') => {
                while chars.next_if_eq(&'-').is_some() {}
                res.push_whitespace();
            }
            '–' | '*' | '—' | '[' | ']' | '{' | '}' => res.push_whitespace(),
            '•' | '‣' | '◦' | '·' | '→' | '←' | '↑' | '↓' | '➡' | '➜' => {
                res.push_whitespace()
            }
            // "250 €" and "€ 250": the symbol joins its number.
            c if is_currency_symbol(c) && res.ends_with_spaced_digit() && !digit_next => {
                res.pop_whitespace();
                res.push(c);
            }
            c if is_currency_symbol(c)
                && !prev.is_some_and(|p| p.is_ascii_alphabetic())
                && spaced_amount_follows(&chars) =>
            {
                res.push(c);
                chars.next();
            }
            '…' => res.push('.'),
            '=' => res.push_spoken("equals"),
            ':' if !prev.is_none_or(char::is_whitespace)
                && !chars.peek().is_none_or(|c| c.is_whitespace()) =>
            {
                res.push(':')
            }
            ';' | ':' | '(' | ')' => {
                res.pop_whitespace();
                res.push(',');
                res.push_whitespace();
            }
            c if is_emoji(c) || c.is_control() || c.is_whitespace() => res.push_whitespace(),
            c => res.push(c),
        }
        prev = Some(c);
    }
    // A text left ending on a comma can keep the model talking after it.
    let mut text = res.into_string();
    if text.ends_with(',') {
        text.pop();
        text.truncate(text.trim_end().len());
    }
    strip_closing_quote(&rewrite_text(&text, spell_symbols)).to_string()
}

fn strip_closing_quote(text: &str) -> &str {
    let trimmed = text.trim_end_matches('"');
    match trimmed.strip_suffix('\'') {
        Some(rest) if rest.ends_with(['.', '!', '?', ',', ';']) => rest,
        _ => trimmed,
    }
}

/// Spell out the `@` and `+` of a word no rule claimed, and give the pieces they leave their
/// own turn at the rules. A slash between words ("and/or") is a pause, not "slash".
fn spell_symbols(word: &str) -> String {
    let rewrite = |text: &str| {
        let words = text
            .split(' ')
            .map(|w| rewrite_word(w).unwrap_or_else(|| w.into()));
        words.collect::<Vec<_>>().join(" ")
    };
    if let Some(text) = split_slash(word) {
        return rewrite(&text);
    }
    if !word.contains(['@', '+']) {
        return word.to_string();
    }
    let mut res = StringAppender { buffer: Vec::new() };
    for c in word.chars() {
        match c {
            '@' => res.push_spoken("at"),
            '+' => res.push_spoken("plus"),
            c => res.push(c),
        }
    }
    rewrite(&res.into_string())
}

/// Units that are written with a slash between letters ("mg/kg", "kJ/mol"), which keep it.
const SLASH_UNITS: &[&str] = &[
    "km", "kg", "mg", "ml", "mL", "dL", "mol", "kJ", "kW", "kWh", "Hz", "min", "hr", "hrs", "sec",
    "ft", "lb", "lbs", "oz", "mi", "mph", "kph", "yd", "cm", "mm", "yr", "wk", "mo", "kcal", "rpm",
];

/// `word` with each slash replaced by a space, when every part it separates is a word of two
/// letters or more and not a unit; `None` otherwise, which leaves "c/o", "km/h", "mg/kg", dates
/// and fractions alone.
fn split_slash(word: &str) -> Option<String> {
    let body = word.trim_end_matches(|c: char| c.is_ascii_punctuation() && c != '/');
    let parts: Vec<&str> = body.split('/').collect();
    let wordlike = |p: &&str| {
        p.chars().count() >= 2 && p.chars().all(char::is_alphabetic) && !SLASH_UNITS.contains(p)
    };
    (parts.len() > 1 && parts.iter().all(wordlike))
        .then(|| format!("{}{}", parts.join(" "), &word[body.len()..]))
}
