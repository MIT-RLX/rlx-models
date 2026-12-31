//! The layer around the grammars, ported literally from the Python wrapper: line-break collapsing, markup and verbatim
//! spans kept out of the grammar, the passes before and after it, and the sentence retry after a grammar failure.
//!
//! The passes work around reproduced NeMo r1.2.0 grammar behaviour (the grammars are ported as they are, quirks
//! included): a digit directly followed by sentence punctuation and two spoken-form conventions (`24/7`, `$20k`).

use std::borrow::Cow;
use std::panic::AssertUnwindSafe;
use std::sync::LazyLock;

use crate::textnorm::zyphra::lang;
use crate::textnorm::zyphra::pipeline::{self, GrammarError};
use crate::textnorm::zyphra::text::{is_py_digit, is_py_space, py_leading_ws, py_strip, py_trailing_ws};

static WORD_RANGES: LazyLock<Vec<(u32, u32)>> = LazyLock::new(|| {
    include_str!("data/unicode/word_ranges.txt")
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let (a, b) = l.split_once('\t').expect("range row");
            (u32::from_str_radix(a, 16).unwrap(), u32::from_str_radix(b, 16).unwrap())
        })
        .collect()
});

/// Python `re` `\w` for `str` patterns.
fn is_py_word(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphanumeric() || c == '_';
    }
    let cp = c as u32;
    let r = &*WORD_RANGES;
    let i = r.partition_point(|&(_, hi)| hi < cp);
    i < r.len() && r[i].0 <= cp
}

/// `_LINE_BREAK_RE = \s*[^\S ]\s*` → `" "`: every maximal whitespace run holding a non-`' '` whitespace char.
pub fn collapse_line_breaks(text: &str) -> Cow<'_, str> {
    if !text.chars().any(|c| c != ' ' && is_py_space(c)) {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    let mut run_start: Option<usize> = None;
    let mut run_has_break = false;
    let flush = |out: &mut String, run: &str, has_break: bool| {
        out.push_str(if has_break { " " } else { run });
    };
    for (i, c) in text.char_indices() {
        if is_py_space(c) {
            run_start.get_or_insert(i);
            run_has_break |= c != ' ';
        } else {
            if let Some(s) = run_start.take() {
                flush(&mut out, &text[s..i], std::mem::take(&mut run_has_break));
            }
            out.push(c);
        }
    }
    if let Some(s) = run_start {
        flush(&mut out, &text[s..], run_has_break);
    }
    Cow::Owned(out)
}

// ------------------------------------------------------------------------------------------------ pre/post passes

fn followed_by_space_or_end(c: &[char], i: usize) -> bool {
    i >= c.len() || is_py_space(c[i])
}

/// Whether a char matching `a` is directly followed by one matching `b` (a pass's cheap precondition).
fn has_pair(text: &str, a: impl Fn(char) -> bool, b: impl Fn(char) -> bool) -> bool {
    let mut prev = false;
    text.chars().any(|c| {
        let hit = prev && b(c);
        prev = a(c);
        hit
    })
}

/// `pass` applied to the previous passes' output, still borrowing the input when none of them changed it.
fn then<'t>(text: Cow<'t, str>, pass: fn(&str) -> Cow<'_, str>) -> Cow<'t, str> {
    match text {
        Cow::Borrowed(s) => pass(s),
        Cow::Owned(s) => {
            let changed = match pass(&s) {
                Cow::Owned(n) => Some(n),
                Cow::Borrowed(_) => None,
            };
            Cow::Owned(changed.unwrap_or(s))
        }
    }
}

/// `re.sub(r"(\d)([<marks>])(?=\s|$)", r"\1 \2", text)`. Marks are ASCII, so every match is found from a mark's byte
/// position; unmatched stretches are copied as slices.
fn space_digit_punct<'t>(text: &'t str, marks: &str) -> Cow<'t, str> {
    let marks = marks.as_bytes();
    let mut out: Option<String> = None;
    let mut copied = 0;
    for (m, &b) in text.as_bytes().iter().enumerate() {
        if !marks.contains(&b) {
            continue;
        }
        let Some(d) = text[..m].chars().next_back() else { continue };
        if !is_py_digit(d) || !text[m + 1..].chars().next().is_none_or(is_py_space) {
            continue;
        }
        // a digit directly before a mark is never itself a mark, so matches never overlap
        let o = out.get_or_insert_with(|| String::with_capacity(text.len() + 8));
        o.push_str(&text[copied..m]);
        o.push(' ');
        copied = m;
    }
    match out {
        None => Cow::Borrowed(text),
        Some(mut o) => {
            o.push_str(&text[copied..]);
            Cow::Owned(o)
        }
    }
}

/// `\b` between `c[p-1]` and `c[p]`.
fn word_boundary(c: &[char], p: usize) -> bool {
    let before = p > 0 && is_py_word(c[p - 1]);
    let after = p < c.len() && is_py_word(c[p]);
    before != after
}

/// Decimal value of a Unicode `Nd` character (blocks are runs of 10 starting at a code point ending in 0).
fn nd_value(c: char) -> u32 {
    if c.is_ascii_digit() {
        return c as u32 - '0' as u32;
    }
    // every Nd range in Unicode 15.0 is made of complete 0..9 runs aligned to their range start
    let cp = c as u32;
    let start = crate::textnorm::zyphra::text::nd_range_start(c).expect("is_py_digit");
    (cp - start) % 10
}

/// `_EN_SLASH_RE = \b(\d{1,2})/(\d{1,2})\b` with `_en_slash`. Every match holds one `/`, so the scan goes from slash
/// to slash. A start position fixes which slash it can match (two digits then `/`, or one digit then `/`), and `\b`
/// before a digit rules out a start right after another digit, so for each slash the only possible start is the first
/// of the 1–2 digits before it. Matches never overlap (`re.sub` resumes after a match, also an unchanged one).
fn en_slash(text: &str) -> Cow<'_, str> {
    const PAIRS: [(&str, &str); 3] = [("24", "7"), ("9", "11"), ("7", "11")];
    let not_word_before = |p: usize| !text[..p].chars().next_back().is_some_and(is_py_word);
    // value and length of a digit run
    let num = |s: &str| s.chars().fold((0u64, 0usize), |(v, n), d| (v * 10 + nd_value(d) as u64, n + 1));
    let mut out: Option<String> = None;
    // `text[..copied]` is in `out`; a match may not start before `from` (the previous match's end)
    let (mut copied, mut from) = (0, 0);
    for (s, _) in text.match_indices('/') {
        if s < from {
            continue;
        }
        let mut before = text[from..s].char_indices().rev();
        let Some((p1, _)) = before.next().filter(|&(_, c)| is_py_digit(c)) else { continue };
        let a = match before.next() {
            Some((p2, c)) if is_py_digit(c) => from + p2,
            _ => from + p1,
        };
        if !not_word_before(a) {
            continue;
        }
        // `\d{1,2}\b` after the slash: greedy two, then one
        let after = &text[s + 1..];
        let b_end = [2usize, 1].into_iter().find_map(|n| {
            let mut end = 0;
            for c in after.chars().take(n) {
                if !is_py_digit(c) {
                    return None;
                }
                end += c.len_utf8();
            }
            let complete = after[..end].chars().count() == n;
            (complete && !after[end..].chars().next().is_some_and(is_py_word)).then_some(s + 1 + end)
        });
        let Some(e) = b_end else { continue };
        from = e;
        let (a_s, b_s) = (&text[a..s], &text[s + 1..e]);
        let ((av, an), (bv, bn)) = (num(a_s), num(b_s));
        if PAIRS.iter().any(|&(x, y)| x == a_s && y == b_s) || (an == 2 && bn == 2 && av + bv == 100) {
            let o = out.get_or_insert_with(|| String::with_capacity(text.len()));
            o.push_str(&text[copied..s]);
            o.push(' ');
            copied = s + 1;
        }
    }
    match out {
        None => Cow::Borrowed(text),
        Some(mut o) => {
            o.push_str(&text[copied..]);
            Cow::Owned(o)
        }
    }
}

/// `f"{int(round(float(x) * 1000)):,}"`.
fn money_k_amount(digits: &[char]) -> String {
    let ascii: String =
        digits.iter().map(|&d| if d == '.' { '.' } else { char::from_digit(nd_value(d), 10).unwrap() }).collect();
    let x: f64 = ascii.parse().expect("digits");
    let v = (x * 1000.0).round_ties_even();
    let s = format!("{v:.0}");
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (k, ch) in s.chars().enumerate() {
        if k > 0 && (s.len() - k) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// `_EN_MONEY_K_RE = ([$£€])(\d+(?:\.\d+)?)[kK]\b` with `_en_money_k`.
fn en_money_k(text: &str) -> Cow<'_, str> {
    // every match starts with a currency sign directly followed by a digit, and holds a `k`/`K`
    if !text.contains(['k', 'K']) || !has_pair(text, |c| matches!(c, '$' | '£' | '€'), is_py_digit) {
        return Cow::Borrowed(text);
    }
    let c: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + 8);
    let mut i = 0;
    while i < c.len() {
        if matches!(c[i], '$' | '£' | '€') {
            let s = i + 1;
            let mut d1 = s;
            while d1 < c.len() && is_py_digit(c[d1]) {
                d1 += 1;
            }
            if d1 > s {
                let k_ok = |p: usize| p < c.len() && matches!(c[p], 'k' | 'K') && word_boundary(&c, p + 1);
                // (?:\.\d+)? greedy first
                let mut hit = None;
                if d1 < c.len() && c[d1] == '.' {
                    let mut d2 = d1 + 1;
                    while d2 < c.len() && is_py_digit(c[d2]) {
                        d2 += 1;
                    }
                    if d2 > d1 + 1 && k_ok(d2) {
                        hit = Some(d2);
                    }
                }
                if hit.is_none() && k_ok(d1) {
                    hit = Some(d1);
                }
                if let Some(e) = hit {
                    out.push(c[i]);
                    out.push_str(&money_k_amount(&c[s..e]));
                    i = e + 1;
                    continue;
                }
            }
        }
        out.push(c[i]);
        i += 1;
    }
    Cow::Owned(out)
}

// ------------------------------------------------------------------------------------------------ markup / groups

/// `</?(?:<tag>|…)\s*/?>` at `c[i..]` for one of `tags`: the match end.
fn markup_at(c: &[char], i: usize, tags: &[Box<str>]) -> Option<usize> {
    if c.get(i) != Some(&'<') {
        return None;
    }
    let mut j = i + 1;
    if c.get(j) == Some(&'/') {
        j += 1;
    }
    let name_len = tags.iter().find_map(|t| crate::textnorm::zyphra::text::match_str(c, j, t))?;
    j += name_len;
    while j < c.len() && is_py_space(c[j]) {
        j += 1;
    }
    if c.get(j) == Some(&'/') {
        j += 1;
    }
    (c.get(j) == Some(&'>')).then_some(j + 1)
}

/// `split_nonverbal_markup`: alternating text / marker pieces (`None` without a marker).
fn split_markup(text: &str, tags: &[Box<str>]) -> Option<Vec<String>> {
    if tags.is_empty() || !text.contains('<') {
        return None;
    }
    let c: Vec<char> = text.chars().collect();
    let mut pieces = Vec::new();
    let mut last = 0;
    let mut i = 0;
    while i < c.len() {
        if let Some(e) = markup_at(&c, i, tags) {
            pieces.push(c[last..i].iter().collect());
            pieces.push(c[i..e].iter().collect());
            last = e;
            i = e;
        } else {
            i += 1;
        }
    }
    if pieces.is_empty() {
        return None;
    }
    pieces.push(c[last..].iter().collect());
    Some(pieces)
}

/// The rewrite applied right before the grammar (see the module docs).
fn pre_normalize(text: &str) -> Cow<'_, str> {
    then(then(space_digit_punct(text, ".!?,;:"), en_slash), en_money_k)
}

/// `" +([<marks>]+?)(?=\s|$)"`-style removal of the spaces before a punctuation run followed by whitespace or end.
fn remove_space_before<'t>(text: &'t str, marks: &str) -> Cow<'t, str> {
    if !has_pair(text, |c| c == ' ', |c| marks.contains(c)) {
        return Cow::Borrowed(text);
    }
    let c: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < c.len() {
        if c[i] == ' ' {
            let mut j = i;
            while j < c.len() && c[j] == ' ' {
                j += 1;
            }
            let mut k = j;
            if k < c.len() && marks.contains(c[k]) {
                k += 1;
            }
            if k > j && followed_by_space_or_end(&c, k) {
                out.extend(&c[j..k]);
                i = k;
                continue;
            }
            out.extend(&c[i..j]);
            i = j;
            continue;
        }
        out.push(c[i]);
        i += 1;
    }
    Cow::Owned(out)
}

/// `_PHONEME_GROUP_RE.split`: alternating stretch / verbatim-span pieces (U+E000 … U+E001, the delimiters included).
fn split_groups(text: &str) -> Vec<String> {
    let c: Vec<char> = text.chars().collect();
    let mut pieces = Vec::new();
    let mut last = 0;
    let mut i = 0;
    while i < c.len() {
        if c[i] == '\u{e000}' {
            let close = c[i + 1..].iter().position(|&x| x == '\u{e000}' || x == '\u{e001}').map(|p| i + 1 + p);
            if let Some(e) = close.filter(|&e| c[e] == '\u{e001}') {
                pieces.push(c[last..i].iter().collect());
                pieces.push(c[i..=e].iter().collect());
                last = e + 1;
                i = e + 1;
                continue;
            }
        }
        i += 1;
    }
    pieces.push(c[last..].iter().collect());
    pieces
}

/// `_SENTENCE_RE.split(text)`: `(?<=[.!?;:])\s+|(?<=[。！？])`.
fn split_sentences(text: &str) -> Vec<String> {
    let c: Vec<char> = text.chars().collect();
    let mut pieces = Vec::new();
    let mut last = 0;
    let mut p = 0;
    let mut must_advance_at = usize::MAX;
    while p <= c.len() {
        if p > 0
            && ".!?;:".contains(c[p - 1])
            && p < c.len()
            && is_py_space(c[p])
        {
            let mut j = p;
            while j < c.len() && is_py_space(c[j]) {
                j += 1;
            }
            pieces.push(c[last..p].iter().collect());
            last = j;
            p = j;
            must_advance_at = usize::MAX;
            continue;
        }
        if p > 0 && "。！？".contains(c[p - 1]) && must_advance_at != p {
            pieces.push(c[last..p].iter().collect());
            last = p;
            must_advance_at = p;
            continue;
        }
        p += 1;
    }
    pieces.push(c[last..].iter().collect());
    pieces
}

/// `_normalize_once`: one grammar call with the pre/post passes. A panic inside a grammar is a grammar failure, like any
/// exception the NeMo code raised under the Python wrapper (`except Exception`).
fn normalize_once(text: &str) -> Result<String, GrammarError> {
    let input = pre_normalize(text);
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| pipeline::normalize(lang::en::grammar(), &input, true)))
        .unwrap_or(Err(GrammarError::Panic))?;
    if py_strip(&result).is_empty() {
        return Err(GrammarError::Empty);
    }
    let changed = match remove_space_before(&result, ".!?,;:") {
        Cow::Owned(s) => Some(s),
        Cow::Borrowed(_) => None,
    };
    Ok(changed.unwrap_or(result))
}

/// `_normalize_text`: whole text, then sentence by sentence after a failure.
fn normalize_text(text: &str) -> String {
    let text = collapse_line_breaks(text);
    if py_strip(&text).is_empty() {
        return text.into_owned();
    }
    match normalize_once(&text) {
        Ok(s) => s,
        Err(_) => {
            let pieces: Vec<String> = split_sentences(&text)
                .into_iter()
                .filter(|p| !py_strip(p).is_empty())
                .map(|p| normalize_once(&p).unwrap_or(p))
                .collect();
            pieces.join(" ")
        }
    }
}

/// `_normalize_groups`: verbatim spans (U+E000 … U+E001) kept as typed.
fn normalize_groups(text: &str) -> String {
    if !text.contains('\u{e000}') {
        return normalize_text(text);
    }
    let mut pieces = split_groups(text);
    for i in (0..pieces.len()).step_by(2) {
        let stretch = &pieces[i];
        if !py_strip(stretch).is_empty() {
            let lead = py_leading_ws(stretch);
            let trail = py_trailing_ws(stretch);
            pieces[i] = format!("{lead}{}{trail}", normalize_text(py_strip(stretch)));
        }
    }
    pieces.concat()
}

/// The spoken form of `text`. Never fails: a sentence the grammar fails on is kept as typed.
pub fn normalize(text: &str, tags: &[Box<str>]) -> String {
    let text = collapse_line_breaks(text);
    let Some(pieces) = split_markup(&text, tags) else { return normalize_groups(&text) };
    let mut out = String::with_capacity(text.len() * 2);
    for (index, piece) in pieces.iter().enumerate() {
        let core = py_strip(piece);
        if index % 2 == 1 {
            out.push_str(piece);
        } else if core.is_empty() {
            if !piece.is_empty() {
                out.push(' ');
            }
        } else {
            if piece.starts_with(is_py_space) {
                out.push(' ');
            }
            out.push_str(&normalize_groups(core));
            if piece.ends_with(is_py_space) {
                out.push(' ');
            }
        }
    }
    py_strip(&out).to_string()
}
