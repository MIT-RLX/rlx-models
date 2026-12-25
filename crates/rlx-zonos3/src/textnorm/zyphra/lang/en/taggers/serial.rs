//! `en/taggers/serial.py` (deterministic).
//!
//! The composed grammar accepts a whitespace-free span (≥ 2 chars, not `alpha+/alpha+`) that splits into chunks
//! (an ASCII-letter run, a digit run or one symbol of `whitelist/symbol.tsv`) separated by single delimiters
//! (`-`, `/`, `" "`), where some window of chunks is a `serial_graph` piece (+0.0001): letters·number,
//! number·letters, number·number·number, or number·number with a symbol in it. It is tried on the input as typed
//! and, failing that, on the input with spaces inserted between letters/symbols and digits/symbols
//! (`graph_with_space`; union order puts the unspaced form first on equal cost). `X^2`/`X^3` → `X squared/cubed`
//! at no extra weight.

use crate::textnorm::zyphra::lang::en::taggers::cardinal::{graph, single_digits};
use crate::textnorm::zyphra::lattice::{Candidate, Classifier};
use crate::textnorm::zyphra::text::{cost, is_alpha, is_digit, is_nemo_space};

labels!(SYMBOL, "en/whitelist/symbol.tsv");

/// One-char keys of `whitelist/symbol.tsv` with the value of their first row, sorted by key.
static SYMBOLS: std::sync::LazyLock<Vec<(char, &'static str)>> = std::sync::LazyLock::new(|| {
    let mut v: Vec<(char, &'static str)> = Vec::new();
    for r in SYMBOL.iter() {
        let mut it = r[0].chars();
        let (Some(c), None) = (it.next(), it.next()) else { continue };
        if !v.iter().any(|x| x.0 == c) {
            v.push((c, r[1].as_str()));
        }
    }
    v.sort_by_key(|x| x.0);
    v
});

fn symbol_value(c: char) -> Option<&'static str> {
    SYMBOLS.binary_search_by_key(&c, |x| x.0).ok().map(|i| SYMBOLS[i].1)
}

fn is_symbol(c: char) -> bool {
    SYMBOLS.binary_search_by_key(&c, |x| x.0).is_ok()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum K {
    Alpha,
    Num,
}

/// `num_graph` on a digit run.
fn num(d: &str) -> Option<String> {
    if d.len() >= 6 || d.starts_with('0') { single_digits(d) } else { graph(d) }
}

/// Parse `v` (chars) into chunks/delims and call `accept` for the end of each prefix in which some window is a serial
/// piece: letters·number, number·letters, three numbers in a row, or two numbers with a symbol in or between them.
/// What is verbalized goes to `out`. Only the last two chunks are kept.
///
/// One pass for all ends (a change for RLX): the original parses every span anew, cubic work on a long run.
fn parse(v: &[char], mut out: Option<&mut String>, mut accept: impl FnMut(usize)) {
    // per chunk: (kind, symbol-ish: the chunk is a symbol or a "/" follows it)
    let mut prev2: Option<(K, bool)> = None;
    let mut prev: Option<(K, bool)> = None;
    let mut ok = false;
    let push = |k: (K, bool), prev2: &mut Option<(K, bool)>, prev: &mut Option<(K, bool)>, ok: &mut bool| {
        if let Some(a) = *prev {
            if (a.0 == K::Alpha && k.0 == K::Num) || (a.0 == K::Num && k.0 == K::Alpha) {
                *ok = true;
            }
            if a.0 == K::Num && k.0 == K::Num && (a.1 || k.1) {
                *ok = true;
            }
            if let Some(b) = *prev2 {
                if b.0 == K::Num && a.0 == K::Num && k.0 == K::Num {
                    *ok = true;
                }
            }
        }
        *prev2 = *prev;
        *prev = Some(k);
    };
    let mut i = 0;
    while i < v.len() {
        if prev.is_some() {
            let d = v[i];
            if !matches!(d, '-' | '/' | ' ') {
                return;
            }
            if let Some(o) = &mut out {
                o.push(d);
            }
            if d == '/' {
                if let Some(l) = prev.as_mut() {
                    l.1 = true;
                }
            }
            i += 1;
            if i >= v.len() {
                return;
            }
        }
        let c = v[i];
        let s = i;
        if is_alpha(c) {
            push((K::Alpha, false), &mut prev2, &mut prev, &mut ok);
            while i < v.len() && is_alpha(v[i]) {
                i += 1;
                if ok {
                    accept(i);
                }
            }
            if let Some(o) = &mut out {
                o.extend(&v[s..i]);
            }
        } else if is_digit(c) {
            let first = prev.is_none();
            push((K::Num, false), &mut prev2, &mut prev, &mut ok);
            while i < v.len() && is_digit(v[i]) {
                i += 1;
                if ok {
                    accept(i);
                }
            }
            // num_graph accepts every digit run (≥ 6 digits or a leading zero: spelled; else the FAR)
            if let Some(o) = &mut out {
                let d: String = v[s..i].iter().collect();
                o.push_str(&num(&d).unwrap_or(d));
            }
            // next_alpha_or_num: delimiter + num + insert(" ") + alphas
            if !first && i < v.len() && is_alpha(v[i]) {
                let s = i;
                push((K::Alpha, false), &mut prev2, &mut prev, &mut ok);
                while i < v.len() && is_alpha(v[i]) {
                    i += 1;
                    if ok {
                        accept(i);
                    }
                }
                if let Some(o) = &mut out {
                    o.push(' ');
                    o.extend(&v[s..i]);
                }
            }
        } else if let Some(val) = symbol_value(c) {
            if let Some(o) = &mut out {
                o.push_str(val);
            }
            i += 1;
            push((K::Num, true), &mut prev2, &mut prev, &mut ok);
            if ok {
                accept(i);
            }
        } else {
            return;
        }
    }
}

/// Whether `graph_with_space` puts a space between `p` and `c`: between (letter|symbol) and (digit|symbol), and
/// between (digit|symbol) and (letter|symbol).
fn space_between(p: char, c: char) -> bool {
    if c == '-' || p == '-' {
        return false;
    }
    let (ls, rs) = (is_symbol(p), is_symbol(c));
    ((is_alpha(p) || ls) && (is_digit(c) || rs)) || ((is_digit(p) || ls) && (is_alpha(c) || rs))
}

/// `graph_with_space` on `s`, and for each of its chars the end in `s`.
fn spaced(s: &[char]) -> (Vec<char>, Vec<usize>) {
    let mut v = Vec::with_capacity(s.len() * 2);
    let mut ends = Vec::with_capacity(s.len() * 2);
    for (i, &c) in s.iter().enumerate() {
        if i > 0 && space_between(s[i - 1], c) {
            v.push(' ');
            ends.push(i);
        }
        v.push(c);
        ends.push(i + 1);
    }
    (v, ends)
}

fn is_alpha_slash_alpha(s: &[char]) -> bool {
    let Some(k) = s.iter().position(|&c| !is_alpha(c)) else { return false };
    k > 0 && s[k] == '/' && k + 1 < s.len() && s[k + 1..].iter().all(|&c| is_alpha(c))
}

/// `X^2` and `X^3`: `X` and how the power is read.
fn power(s: &[char]) -> Option<(&[char], &'static str)> {
    match s {
        [pre @ .., '^', '2'] if !pre.is_empty() => Some((pre, " squared")),
        [pre @ .., '^', '3'] if !pre.is_empty() => Some((pre, " cubed")),
        _ => None,
    }
}

/// The output of `SerialFst.graph` on exactly `s`, a span [`Serial`] found.
fn serial(s: &[char]) -> Option<String> {
    if let Some((pre, word)) = power(s) {
        return Some(pre.iter().collect::<String>() + word);
    }
    let read = |v: &[char]| {
        let (mut o, mut whole) = (String::new(), false);
        parse(v, Some(&mut o), |e| whole = e == v.len());
        whole.then_some(o)
    };
    read(s).or_else(|| read(&spaced(s).0))
}

pub struct Serial;

impl Classifier for Serial {
    fn candidates(&self, text: &[char], start: usize, out: &mut Vec<Candidate>) {
        let mut end = start;
        let mut numeric = false;
        while end < text.len() && !is_nemo_space(text[end]) {
            numeric |= is_digit(text[end]) || is_symbol(text[end]);
            end += 1;
        }
        if !numeric {
            return;
        }
        // no chunk or delimiter holds another char: a span over it can only be a power
        let chunk = |c: char| is_alpha(c) || is_digit(c) || is_symbol(c) || matches!(c, '-' | '/');
        let run = text[start..end].iter().position(|&c| !chunk(c)).map_or(end, |i| start + i);
        let s = &text[start..run];
        let mut accepted = vec![false; s.len() + 1];
        parse(s, None, |e| accepted[e] = true);
        let (v, ends) = spaced(s);
        if v.len() > s.len() {
            parse(&v, None, |e| accepted[ends[e - 1]] = true);
        }
        for e in start + 2..=end {
            if !crate::textnorm::zyphra::lang::en::lazy::keep_end(text, e) {
                continue;
            }
            let s = &text[start..e];
            let c = if power(s).is_some() {
                0
            } else if e <= run && accepted[e - start] && !is_alpha_slash_alpha(s) {
                cost(0.0001)
            } else {
                continue;
            };
            out.push(Candidate { end: e, cost: cost(1.12) + c, rank: 0, tag: String::new() });
        }
    }

    /// The tag (spaces as NBSP) is a function of the span alone (one serial output per span): written from it, no rerun.
    fn materialize(&self, text: &[char], start: usize, candidate: &mut Candidate) {
        let o = serial(&text[start..candidate.end]);
        debug_assert!(o.is_some(), "serial winner at {start}");
        if let Some(o) = o {
            candidate.tag = format!("name: \"{}\"", o.replace(' ', "\u{a0}"));
        }
    }
}
