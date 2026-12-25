//! Shared rules: the port of the workbench's `langrules/shared.py` (ids `all.*`), as they apply to English: S05 leading
//! zeros, S06 phone extensions, S32 Unicode fractions, dollar signs with a country prefix (US$, HK$, A$, C$, NZ$, S$,
//! NT$, R$). The words these rules write themselves (an extension, a code) are wrapped in U+E000 … U+E001 so the
//! grammar passes them through.

use super::super::{Ctx, chars_before, g, is_alnum, rx, search};
use super::{LangRule, digit_words, words};

/// Run right after `en.url`.
pub(in crate::textnorm::zyphra::prepass) const EARLY: &[LangRule] = &[
    ("all.dollar-prefix", all_dollar_prefix),
    ("all.phone", all_phone),
    ("all.fraction-char", all_fraction_char),
];
/// Run right after `ch.midbullet` and before the language's own rules.
pub(in crate::textnorm::zyphra::prepass) const PRE_LANG: &[LangRule] = &[
    ("all.unit-normalize", all_unit_normalize),
    ("all.acronym-boundary", acronym_boundary),
];
/// Give locale-specific readings (ordinals, model names, decades, ranges) precedence over numeric labels.
pub(in crate::textnorm::zyphra::prepass) const LATE: &[LangRule] = &[
    ("all.hyphen-number", hyphen_number),
    ("all.dotted-code", all_dotted_code),
    ("all.leading-zero", all_leading_zero),
];

pub(super) fn verbatim(s: &str) -> String {
    format!("\u{e000}{s}\u{e001}")
}

fn lookup<'a>(map: &[(&str, &'a str)], k: &str) -> Option<&'a str> {
    map.iter().find(|(a, _)| *a == k).map(|(_, v)| *v)
}

/// Each digit of `s` as a code is read.
fn code_digits(s: &str) -> String {
    digit_words(s, " ")
}

/// A whole numeric component, rather than a count modifying the word after it.
pub(super) fn code_number(s: &str) -> String {
    let ascii;
    let s = if s.is_ascii() {
        s
    } else {
        ascii = super::super::py_int_str(s);
        &ascii
    };
    if s.len() > 1 && s.starts_with('0') {
        return code_digits(s);
    }
    words(s)
}

/// Space a Latin acronym after a bound prefix or a word in a space-delimited, non-Latin script.
/// Never split a Latin brand, a Roman numeral with a localized suffix, or an unsegmented CJK sentence.
fn acronym_boundary(t: String, c: &mut Ctx) -> String {
    if !t.as_bytes().windows(2).any(|w| w[0].is_ascii_uppercase() && w[1].is_ascii_uppercase()) {
        return t;
    }
    let pat = concat!(
        r"\x{E000}[^\x{E001}]*\x{E001}|(?<![\w\p{M}@./#:\-])",
        r"([وف][بلك]?|[بلك]|[ובכלמשה]{1,3}|",
        r"(?=\p{L})[\p{Cyrillic}\p{Greek}\p{Georgian}\p{Devanagari}\p{Bengali}\p{Gujarati}\p{Gurmukhi}",
        r"\p{Oriya}\p{Tamil}\p{Telugu}\p{Kannada}\p{Malayalam}\p{M}]+)",
        r"ـ*([A-Z]{2,})(?![\w\p{M}@/]|[.-]\w)"
    );
    c.sub(&rx(pat), &t, |m| Some(format!("{} {}", m.get(1)?.as_str(), g(m, 2))))
}

/// Rescue a word-number label only if the grammar drops the boundary and leaves digits or reads a minus.
/// In particular, leave native dates, ordinals, signed offsets and multi-part identifiers alone.
fn hyphen_number(t: String, c: &mut Ctx) -> String {
    if !t.contains('-') {
        return t;
    }
    let pat = concat!(
        r"\x{E000}[^\x{E001}]*\x{E001}|(?<![\w\p{M}@./#:+\-])",
        r"(\p{L}[\p{L}\p{M}]+)-(\d+)(?![\w\p{M}@/%\-]|[.:]\w|,\d)"
    );
    c.sub(&rx(pat), &t, |m| {
        let label = m.get(1)?.as_str();
        let digits = g(m, 2);
        if label.eq_ignore_ascii_case("utc") || label.eq_ignore_ascii_case("gmt") {
            return None;
        }
        let whole = m.get(0)?;
        if t[whole.end()..].trim_start().starts_with(label) && search(r"\d[ \x{A0}]$", chars_before(&t, whole.start(), 2)) {
            return None; // a repeated-unit range, e.g. 5 kg-10 kg
        }
        let native = words(whole.as_str());
        if !native.chars().any(crate::textnorm::zyphra::text::is_py_digit) && !native.split_whitespace().any(|w| w == "dash") {
            let signed = words(&whole.as_str()[label.len()..]);
            if !native.ends_with(&signed) || signed == words(digits) {
                return None;
            }
        }
        Some(format!("{label} {}", verbatim(&code_number(digits))))
    })
}

/// The letters and digits of `s`.
fn alnum(s: &str) -> String {
    s.chars().filter(|&c| is_alnum(c)).collect()
}

/// Letters said one by one.
fn spell(s: &str) -> String {
    s.chars().map(String::from).collect::<Vec<_>>().join(" ")
}

// ------------------------------------------------------------------------------------------------- S06 phone numbers

const PHONE: &str = r"(?:(?<![\w+(.,/:@-])|(?<=\()(?=\+))(\+ ?)?(\([0-9]{1,5}\)|[0-9]{1,15})( ?\(0\))?((?:(?:(?<=\)) ?|[ ./-])[0-9]{1,12}|[ ./-]?\([0-9]{1,5}\)){0,7})(,? ?(?:ext|Ext|EXT|extn|Extn)\.? ?([0-9]{1,6}))?(?![\w@)]|[.,/:-][0-9])";

fn digit_groups(first: &str, rest: &str) -> Vec<String> {
    let mut groups = vec![first.trim_matches(|c| c == '(' || c == ')').to_string()];
    groups.extend(rx(r"[0-9]+").find_iter(rest).flatten().map(|m| m.as_str().to_string()));
    groups
}

/// Whether the digits are a phone number: prototype `phone_shape`.
fn phone_shape(plus: bool, first: &str, rest: &str, before: &str) -> bool {
    let groups = digit_groups(first, rest);
    let seps: Vec<char> = rest.chars().filter(|c| " ./-".contains(*c)).collect();
    let n: usize = groups.iter().map(String::len).sum();
    if plus {
        return (8..=15).contains(&n) && (groups.len() > 1 || first.len() >= 8) && !seps.contains(&'/');
    }
    if first.starts_with('(') {
        return (8..=12).contains(&n) && !seps.contains(&'/') && !seps.contains(&'.');
    }
    if groups.len() < 2 || first.len() > 5 {
        return false;
    }
    if first.starts_with('0') && first.len() >= 2 {
        if !(9..=12).contains(&n) {
            return false;
        }
        if seps.contains(&'/') {
            return groups.len() == 2 && groups[1].len() >= 5;
        }
        if seps.contains(&'.') {
            return groups.len() >= 3 && !(groups.len() == 4 && groups.iter().all(|g| g.len() <= 3));
        }
        return true;
    }
    if seps.contains(&'/') || seps.contains(&'.') || !(9..=12).contains(&n) || groups.iter().any(|g| g.len() < 2) {
        return false;
    }
    let lens: Vec<usize> = groups.iter().map(String::len).collect();
    if !seps.is_empty() && seps.iter().all(|&s| s == '-') {
        return groups.len() >= 3
            && lens[lens.len() - 1] == 4
            && lens[1..lens.len() - 1].iter().all(|x| (3..=4).contains(x))
            && ((2..=4).contains(&lens[0]) || (lens[0] == 1 && groups.len() == 4));
    }
    if groups.len() > 4 || lens[lens.len() - 1] < 3 || lens.iter().all(|&x| x == 4) {
        return false;
    }
    if lens[0] <= 3 && lens[1..].iter().all(|&x| x == 3) {
        return search(
            r"(?i)(?<!\w)(?:call\w*|phone\w*|tel|mobile|cell|fax|ring|dial\w*|whatsapp|hotline)(?!\w)",
            before,
        );
    }
    true
}

/// The grammar's telephone reading stands; only an extension is read here.
fn all_phone(t: String, c: &mut Ctx) -> String {
    c.sub(&rx(PHONE), &t, |m| {
        let (plus, first, rest) = (!g(m, 1).is_empty(), g(m, 2), g(m, 4));
        let whole = m.get(0).expect("group 0");
        if !phone_shape(plus, first, rest, chars_before(&t, whole.start(), 40)) {
            return None;
        }
        let e = m.get(5)?;
        Some(format!(
            "{}, {}",
            &whole.as_str()[..e.start() - whole.start()],
            verbatim(&format!("extension {}", code_digits(g(m, 6))))
        ))
    })
}

// ------------------------------------------------------------------------------------------------- S32 fractions

const FRACTIONS: &[(&str, &str)] = &[
    ("½", "1/2"),
    ("⅓", "1/3"),
    ("⅔", "2/3"),
    ("¼", "1/4"),
    ("¾", "3/4"),
    ("⅕", "1/5"),
    ("⅖", "2/5"),
    ("⅗", "3/5"),
    ("⅘", "4/5"),
    ("⅙", "1/6"),
    ("⅚", "5/6"),
    ("⅐", "1/7"),
    ("⅛", "1/8"),
    ("⅜", "3/8"),
    ("⅝", "5/8"),
    ("⅞", "7/8"),
    ("⅑", "1/9"),
    ("⅒", "1/10"),
];

fn all_fraction_char(t: String, c: &mut Ctx) -> String {
    c.sub(&rx(r"(?<![0-9])(?:([0-9]+)[ \x{A0}]?)?([½⅓⅔¼¾⅕⅖⅗⅘⅙⅚⅐⅛⅜⅝⅞⅑⅒])"), &t, |m| {
        let (whole, frac) = (g(m, 1), g(m, 2));
        if !words(&format!("{whole}{frac}")).contains(frac) {
            return None; // the grammar reads it
        }
        let new = lookup(FRACTIONS, frac)?;
        Some(if whole.is_empty() { new.to_string() } else { format!("{whole} {new}") })
    })
}

// ------------------------------------------------------------------------------------------------- S05 leading zeros

fn all_leading_zero(t: String, c: &mut Ctx) -> String {
    let nxt = r"((?:[.,]?[ \t\x{A0}]?(?:[^\W\d_]+|[^\w\s]))?)";
    let pat = format!(
        r"(?<![\w.,:/'’$€£¥₹#№+-])(?<![0-9][ ,.\x{{A0}}\x{{202F}}])(0[0-9]+)(?![0-9]|[.,:/-]?[ \t\x{{A0}}\x{{202F}}]?[0-9]){nxt}"
    );
    c.sub(&rx(&pat), &t, |m| {
        let (num, nxt) = (g(m, 1), g(m, 2));
        let said = code_digits(num);
        let alone = words(num);
        if alnum(&alone) == alnum(&said) {
            return None; // the grammar reads it digit by digit already
        }
        if !nxt.is_empty() && alnum(&words(&format!("{num}{nxt}"))) != alnum(&(alone + &words(nxt))) {
            return None; // read together with what follows: a date, a time, a unit, an ordinal
        }
        Some(verbatim(&said) + nxt)
    })
}

// ------------------------------------------------------------------------------------------------- dollar prefixes

/// The prefix, and the words for more and for one.
const DP_WORDS: &[(&str, [&str; 2])] = &[
    ("US", ["US dollars", "US dollar"]),
    ("HK", ["Hong Kong dollars", "Hong Kong dollar"]),
    ("AU", ["Australian dollars", "Australian dollar"]),
    ("CA", ["Canadian dollars", "Canadian dollar"]),
    ("NZ", ["New Zealand dollars", "New Zealand dollar"]),
    ("SG", ["Singapore dollars", "Singapore dollar"]),
    ("NT", ["New Taiwan dollars", "New Taiwan dollar"]),
    ("A", ["Australian dollars", "Australian dollar"]),
    ("C", ["Canadian dollars", "Canadian dollar"]),
    ("S", ["Singapore dollars", "Singapore dollar"]),
    ("R", ["Brazilian reais", "Brazilian real"]),
];

const DP_STOP: &[&str] = &[
    "the",
    "in",
    "of",
    "to",
    "from",
    "across",
    "throughout",
    "within",
    "for",
    "at",
    "by",
    "into",
    "outside",
    "inside",
    "around",
    "over",
    "all",
];

fn dp_words_of(p: &str) -> Option<[&'static str; 2]> {
    DP_WORDS.iter().find(|w| w.0 == p).map(|w| w.1)
}

/// No digit and no dollar sign: the grammar read the amount.
fn dp_read(s: &str) -> bool {
    !s.chars().any(|ch| ch.is_ascii_digit() || ch == '$')
}

/// The integer digits and the decimals of an amount.
fn dp_amount(s: &str) -> Option<(String, String)> {
    let (dec, grp) = ('.', ',');
    let mut nums: Vec<String> = vec![String::new()];
    let mut seps: Vec<char> = Vec::new();
    for ch in s.chars() {
        if matches!(ch, '.' | ',' | '\u{a0}' | '\u{202f}' | ' ') {
            seps.push(ch);
            nums.push(String::new());
        } else {
            nums.last_mut().expect("a group").push(ch);
        }
    }
    let mut frac = String::new();
    if let Some(&last) = seps.last()
        && (last == dec
            || (last == grp
                && nums.last().expect("a group").len() <= 2
                && seps.iter().filter(|&&x| x == grp).count() == 1))
    {
        frac = nums.pop().expect("a group");
        seps.pop();
    }
    if !seps.is_empty()
        && (seps.iter().any(|&x| x != seps[0])
            || seps[0] == dec
            || nums[0].len() > 3
            || nums[1..].iter().any(|x| x.len() != 3))
    {
        return None;
    }
    Some((nums.concat(), frac))
}

/// The spoken words of a prefixed amount: prototype `dp_words`.
fn dp_words(repl: [&str; 2], whole: &str, frac: &str, scale: &str, written: &str, unit: &str) -> Option<String> {
    let mut frac = frac.to_string();
    if scale.is_empty() && frac.len() == 1 {
        frac.push('0'); // $2.5 is two dollars fifty
    }
    if scale.is_empty() && frac.trim_matches('0').is_empty() {
        frac.clear(); // 5.00 is five
    }
    let num = if frac.is_empty() { whole.to_string() } else { format!("{whole}.{frac}") };
    let mut base = words(&format!("${num}{scale}"));
    if !dp_read(&base) {
        return None;
    }
    let mut unit = unit;
    if !unit.is_empty() {
        let per = words(&format!("${num}{unit}"));
        if per.starts_with(&format!("{base} ")) && dp_read(&per) && !per.contains('/') {
            base = per; // the grammar reads the unit after a plain dollar amount
            unit = "";
        }
    }
    let mut toks: Vec<&str> = base.split(' ').collect();
    let form = |tok: &str| ["dollars", "dollar"].iter().position(|f| *f == tok);
    if !scale.is_empty() {
        let k = toks.iter().rposition(|t| form(t).is_some()).filter(|&k| k + 1 == toks.len());
        let Some(k) = k else { return Some(format!("{written}{scale} {}{unit}", repl[0])) };
        toks[k] = repl[form(toks[k])?];
        return Some(toks.join(" ") + unit);
    }
    if let Some((k, i)) = toks.iter().enumerate().find_map(|(k, t)| form(t).map(|i| (k, i))) {
        toks[k] = repl[i];
        return Some(toks.join(" ") + unit);
    }
    // cents only (HK$0.50 → fifty Hong Kong cents): the cents word becomes the currency's cents
    let cent = |tok: &str| ["cents", "cent"].iter().position(|c| *c == tok);
    let (k, own) = toks.iter().enumerate().find_map(|(k, t)| cent(t).map(|i| (k, repl[i])))?;
    let pairs = [("dollars", "cents"), ("dollar", "cent"), ("reais", "centavos"), ("real", "centavo")];
    let (a, b) = pairs.iter().find(|(a, _)| own.contains(a))?;
    let cents = own.replacen(a, b, 1);
    toks[k] = &cents;
    Some(toks.join(" ") + unit)
}

/// The amount as the rule writes it for the grammar: prototype `dp_flat`.
fn dp_flat(n: &str, whole: &str, frac: &str, scale: &str) -> String {
    if frac.trim_matches('0').is_empty() {
        return whole.to_string();
    }
    let at = n.len() - frac.len();
    let pad = if frac.len() == 1 && scale.is_empty() { "0" } else { "" };
    format!("{whole}{}{frac}{pad}", &n[at - 1..at])
}

/// Whether amount a (integer digits, decimals) is smaller than amount b: prototype `dp_less`.
fn dp_less(a: &(String, String), b: &(String, String)) -> bool {
    let key = |x: &(String, String)| {
        let whole = x.0.trim_start_matches('0').to_string();
        let mut frac = x.1.clone();
        while frac.chars().count() < 9 {
            frac.push('0');
        }
        (whole.chars().count(), whole, frac)
    };
    key(a) < key(b)
}

/// The rewrite of one prefixed amount: prototype `all_dollar_prefix.positive`.
fn dp_positive(p: &str, n: &str, sc: &str, u: &str) -> Option<String> {
    let (whole, frac) = dp_amount(n)?;
    let said = dp_words(dp_words_of(p)?, &whole, &frac, sc, n, u);
    if said.is_none() && p == "US" {
        return Some(format!("${n}{sc}{u}")); // the grammar's dollar is the US dollar
    }
    said
}

/// One prefixed amount in the text: prototype `all_dollar_prefix.f`.
fn dp_rewrite(p: &str, n: &str, sc: &str, u: &str, first: bool) -> Option<String> {
    // as typed, give or take the space after the sign (US$ 5)
    dp_positive(p, n, sc, u).filter(|new| !first || *new != format!("{p}${n}{sc}{u}"))
}

/// A negative amount: prototype `all_dollar_prefix.neg`.
fn dp_negative(p: &str, n: &str, sc: &str, u: &str) -> Option<String> {
    let new = dp_positive(p, n, sc, u)?;
    if new.starts_with(|ch: char| ch.is_ascii_digit()) {
        return Some(format!("-{new}"));
    }
    Some(format!("minus {new}"))
}

/// A range: prototype `all_dollar_prefix.rng` (a hyphen with spaces around it only when the second amount is the
/// larger: HK$10 - HK$3 is a subtraction).
fn dp_range(p: &str, a: &str, s: &str, b: &str, sc: &str) -> Option<String> {
    let repl = dp_words_of(p)?;
    let pa = dp_amount(a)?;
    let pb = dp_amount(b)?;
    if s.contains('-') && s != "-" && !dp_less(&pa, &pb) {
        return None;
    }
    let (fa, fb) = (dp_flat(a, &pa.0, &pa.1, sc), dp_flat(b, &pb.0, &pb.1, sc));
    Some(format!("{fa}-{fb}{sc} {}", repl[0]))
}

fn all_dollar_prefix(t: String, c: &mut Ctx) -> String {
    if !t.contains('$') {
        return t;
    }
    let pre = DP_WORDS.iter().map(|w| w.0).collect::<Vec<_>>().join("|");
    let amount = r"[0-9]+(?:[.,][0-9]+|[ \x{A0}\x{202F}][0-9]{3}(?![0-9]))*";
    let scale = r"([ \x{A0}]?(?:million|billion|trillion|bn|mn|tn|m|b|k)(?![^\W\d_]))?";
    let unit = r"(/[^\W\d_]{1,12})?";
    let sep = r"([ \x{A0}]?[-–~〜][ \x{A0}]?)";
    // (a range the range pass left, HK$5-HK$10 with another prefix, stays as typed; a spaced hyphen is a subtraction
    // there, HK$10 - HK$3, and each amount is read)
    let tail = format!(r"(?![\w$]|[.,][0-9]|:[A-Za-z]|(?:-|[ \x{{A0}}]?[–~〜][ \x{{A0}}]?)(?:[A-Z]{{1,2}}\$)?[0-9])");
    let lb = format!(r"(?<![\w$/@.,:=+\-–~])");
    // US $5 → US$5 (the letters apart from the sign)
    let t = c.sub(&rx(&format!(r"{lb}(US|HK|AU|CA|NZ|SG|NT) \$(?=[0-9])")), &t, |m| {
        let start = m.get(0).expect("group 0").start();
        let before = rx(r"(\w+)[ \t]*$").captures(&t[..start]).ok().flatten();
        if before.is_some_and(|b| DP_STOP.contains(&g(&b, 1).to_lowercase().as_str())) {
            return None;
        }
        Some(format!("{}$", g(m, 1)))
    });
    // ranges: HK$5-10, HK$5–HK$10, US$5~10 and 5-10 US$
    let t = c.sub(
        &rx(&format!(r"{lb}({pre})\$[ \x{{A0}}]?({amount}){sep}(?:\1\$[ \x{{A0}}]?)?({amount}){scale}{tail}")),
        &t,
        |m| dp_range(g(m, 1), g(m, 2), g(m, 3), g(m, 4), g(m, 5)),
    );
    let t = c.sub(&rx(&format!(r"{lb}({amount}){sep}({amount}){scale}[ \x{{A0}}]?({pre})\$(?![\w$])")), &t, |m| {
        dp_range(g(m, 5), g(m, 1), g(m, 2), g(m, 3), g(m, 4))
    });
    // negatives: -HK$5, −US$5, HK$-5, -5 HK$
    let t = c.sub(&rx(&format!(r"{lb}[-−]({pre})\$[ \x{{A0}}]?({amount}){scale}{unit}{tail}")), &t, |m| {
        dp_negative(g(m, 1), g(m, 2), g(m, 3), g(m, 4))
    });
    let t = c.sub(&rx(&format!(r"{lb}({pre})\$[ \x{{A0}}]?[-−]({amount}){scale}{unit}{tail}")), &t, |m| {
        dp_negative(g(m, 1), g(m, 2), g(m, 3), g(m, 4))
    });
    let t = c.sub(&rx(&format!(r"{lb}[-−]({amount}){scale}[ \x{{A0}}]?({pre})\$(?![\w$])")), &t, |m| {
        dp_negative(g(m, 3), g(m, 1), g(m, 2), "")
    });
    // amounts: HK$5, US$ 5, 5 US$
    let t = c.sub(&rx(&format!(r"{lb}({pre})\$[ \x{{A0}}]?({amount}){scale}{unit}{tail}")), &t, |m| {
        dp_rewrite(g(m, 1), g(m, 2), g(m, 3), g(m, 4), true)
    });
    c.sub(&rx(&format!(r"{lb}({amount}){scale}[ \x{{A0}}]?({pre})\$(?![\w$])")), &t, |m| {
        dp_rewrite(g(m, 3), g(m, 1), g(m, 2), "", false)
    })
}

// ------------------------------------------------------------------------------------------------- unit normalize

/// Canonicalize the casing of Hz units, skipping verbatim spans.
fn all_unit_normalize(t: String, c: &mut Ctx) -> String {
    c.sub(
        &rx(r"\x{E000}[^\x{E001}]*\x{E001}|(?<![\w.,/-])(\d+(?:[.,]\d+)?)([ \t\x{A0}]?)((?i:[gmk]?hz))(?![\w/])"),
        &t,
        |m| {
            if m.get(1).is_none() {
                return None;
            }
            let (num, sp, unit) = (g(m, 1), g(m, 2), g(m, 3));
            // `mHz` (lowercase m, uppercase H, lowercase z) is SI millihertz, never megahertz.
            if unit == "mHz" {
                return None;
            }
            let low = unit.to_ascii_lowercase();
            let target = match low.as_str() {
                "ghz" => "GHz",
                "mhz" => "MHz",
                "khz" => "kHz",
                _ => "Hz",
            };
            if unit == target || unit == low {
                return None;
            }
            Some(format!("{num}{sp}{target}"))
        },
    )
}

// ------------------------------------------------------------------------------------------------- dotted codes

const DOTTED_CODE_UNITS: &[&str] = &[
    "g", "m", "l", "s", "h", "t", "b", "f", "c", "d", "v", "w", "k", "a", "n", "j", "x", "kg", "mg", "cm", "mm", "km",
    "ml", "dl", "cl", "ms", "ns", "hz", "kb", "mb", "gb", "tb", "pb", "eb", "pa", "db", "ha", "oz", "lb", "lbs", "ft",
    "mi", "yd", "in", "kw", "mw", "gw", "ghz", "mhz", "khz", "cal", "kcal", "mph", "kph", "nmi", "kt", "kts", "px",
    "pt", "em", "rem", "vw", "vh", "am", "pm", "st", "nd", "rd", "th", "er", "te", "en", "es", "de", "la", "le", "du",
    "au", "et", "ou", "og", "och", "und", "bn", "mn", "hr", "yr", "cc", "hp", "kv", "mv", "ma", "um", "nm", "dm", "ug",
    "ng", "ul", "kj", "mj", "ev", "wh", "ah", "va", "lx", "lm", "sq", "cu", "ly", "pc", "gbps", "mbps", "kbps", "kwh",
    "mah", "hpa", "kpa", "mpa",
];

const DOTTED_CODE_CUE: &str = r"(?i)(?<!\w)(?:(?:ieee|wi-fi|wifi|iso|rfc|version|standard|standarden|معيار|إصدار|نسخة|версия|версія|norme|norma|estándar)(?!\w)|ver\.)[ \t\x{A0}:/-]*$";

/// Dotted numeric standards/versions with trailing short ASCII letter(s) (e.g. `802.11b`, `802.11n-standarden`,
/// `v2.4b`, `1.2.3a`), skipping verbatim spans.
fn all_dotted_code(t: String, c: &mut Ctx) -> String {
    c.sub(
        &rx(
            r"\x{E000}[^\x{E001}]*\x{E001}|(?<![\w.,\-−+])([vV])?([0-9]+(?:\.[0-9]+)+)([A-Za-z]{1,4})(?:(-)(?=[A-Za-zÀ-ÖØ-öø-ÿ]{3,})|(?![\w/$€£¥]|\.\w))",
        ),
        &t,
        |m| {
            if m.get(2).is_none() {
                return None;
            }
            let whole = m.get(0).expect("group 0");
            let (prefix, nums, letters, hyphen) = (g(m, 1), g(m, 2), g(m, 3), !g(m, 4).is_empty());
            let segs: Vec<&str> = nums.split('.').collect();
            if segs.iter().any(|s| s.len() > 4) {
                return None;
            }
            let has_cue = !prefix.is_empty() || search(DOTTED_CODE_CUE, chars_before(&t, whole.start(), 30));
            // Reject European dot-grouped thousands numbers (e.g. `4.790.822dkk`, `9.191.160nok`) unless cued.
            if !has_cue && segs.len() >= 3 && segs[0].len() <= 3 && segs[1..].iter().all(|s| s.len() == 3) {
                return None;
            }
            let low_letters = letters.to_ascii_lowercase();
            // Multi-letter measurement/SI units after a 2-segment decimal without a `v` prefix (e.g. `Wi-Fi 2.4GHz`,
            // `IEEE 5.0GHz`, `standard 1.5GB`) are measurements, never dotted standard/version codes.
            if prefix.is_empty()
                && segs.len() == 2
                && low_letters.len() >= 2
                && DOTTED_CODE_UNITS.contains(&low_letters.as_str())
            {
                return None;
            }

            // Disambiguation signals to avoid false positives on measurements (2.5g, 1.8m, 3.5l, 10.5s, 2.4Ghz).
            let sig_a = has_cue || segs.len() >= 3;
            let sig_b = segs.len() == 2 && segs[0] == "802";
            let sig_c = !DOTTED_CODE_UNITS.contains(&low_letters.as_str()) && hyphen;

            if !(sig_a || sig_b || sig_c) {
                return None;
            }

            let num_spoken = segs
                .iter()
                .map(|seg| code_number(seg))
                .collect::<Vec<_>>()
                .join(" point ");

            let mut parts = Vec::new();
            if !prefix.is_empty() {
                parts.push(spell(&prefix.to_ascii_lowercase()));
            }
            parts.push(num_spoken);
            parts.push(spell(letters));
            let spoken = verbatim(&parts.join(" "));
            Some(if hyphen { format!("{spoken} ") } else { spoken })
        },
    )
}
