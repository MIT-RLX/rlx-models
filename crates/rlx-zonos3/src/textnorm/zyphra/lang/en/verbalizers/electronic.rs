//! `en/verbalizers/electronic.py` (deterministic).

use std::sync::LazyLock;

use crate::textnorm::zyphra::lang::common::Fields;
use crate::textnorm::zyphra::lang::en::taggers::cardinal::DIGIT;
use crate::textnorm::zyphra::tag::Dict;
use crate::textnorm::zyphra::text::{Table, is_alpha, is_digit, is_upper};

tsv!(SYMBOL, "en/electronic/symbol.tsv");
tsv!(DOMAIN, "en/electronic/domain.tsv");
tsv!(WORDS, "en/electronic/words.tsv");

/// Output side of `words.tsv` (the dict words a domain keeps verbatim at −0.0001 each).
static DICT_OUT: LazyLock<Table> =
    LazyLock::new(|| Table::from_pairs(WORDS.rows().iter().map(|r| (r.value.clone(), r.value.clone()))));

/// `default_chars_symbols`: every symbol / digit replaced by ` word ` (`d000` → ` d thousand `, preferred).
/// `None` if a `{`/`}` occurs.
fn chars_symbols(s: &[char]) -> Option<String> {
    let mut out = String::new();
    let mut i = 0;
    while i < s.len() {
        let c = s[i];
        if c == '{' || c == '}' {
            return None;
        }
        if is_digit(c) {
            if c != '0' && s.get(i + 1..i + 4) == Some(&['0', '0', '0']) {
                out.push(' ');
                out.push_str(DIGIT[c as usize - '0' as usize]);
                out.push_str(" thousand ");
                i += 4;
                continue;
            }
            out.push(' ');
            out.push_str(DIGIT[c as usize - '0' as usize]);
            out.push(' ');
            i += 1;
            continue;
        }
        if let Some((r, e)) = SYMBOL.prefix_matches(s, i).last() {
            out.push(' ');
            out.push_str(&r.value);
            out.push(' ');
            i = e;
            continue;
        }
        out.push(c);
        i += 1;
    }
    Some(out)
}

/// `domain_all` on every prefix of one string: symbols spelled, letters lowercased except dict words (kept, −0.0001
/// each). One pass for all prefixes (a change for RLX): the original spells each part before a dot anew, cubic work.
struct DomainAll {
    rewritten: Vec<char>,
    /// Per prefix of `rewritten`: the number of dict words used and where the last piece starts, or `None` if some
    /// char cannot be lowercased/kept.
    best: Vec<Option<(usize, usize)>>,
}

impl DomainAll {
    fn new(s: &[char]) -> Option<Self> {
        let rewritten: Vec<char> = chars_symbols(s)?.chars().collect();
        // DP maximizing dict matches; earliest-found on ties
        let mut best = vec![None; rewritten.len() + 1];
        best[0] = Some((0, 0));
        for i in 0..rewritten.len() {
            let Some((k, _)) = best[i] else { continue };
            let mut relax = |e: usize, k: usize| {
                if best[e].is_none_or(|b: (usize, usize)| k > b.0) {
                    best[e] = Some((k, i));
                }
            };
            for (_, e) in DICT_OUT.prefix_matches(&rewritten, i) {
                relax(e, k + 1);
            }
            let c = rewritten[i];
            if is_upper(c) || c.is_ascii_lowercase() || c == ' ' {
                relax(i + 1, k);
            }
        }
        Some(Self { rewritten, best })
    }

    /// The output for the first `n` chars of `rewritten`.
    fn text(&self, n: usize) -> Option<String> {
        let (mut end, mut pieces) = (n, Vec::new());
        while end > 0 {
            let (k, from) = self.best[end]?;
            pieces.push((from, end, k > self.best[from]?.0));
            end = from;
        }
        let mut out = String::with_capacity(n);
        for (from, end, word) in pieces.into_iter().rev() {
            let piece = self.rewritten[from..end].iter();
            if word { out.extend(piece) } else { out.extend(piece.map(char::to_ascii_lowercase)) }
        }
        Some(out)
    }
}

/// The `domain` field (cheapest path).
fn domain(v: &str) -> Option<String> {
    let s: Vec<char> = v.trim_end_matches(' ').chars().collect();
    // with a `{`/`}` neither `domain_all` nor any split reads the whole string
    let all = DomainAll::new(&s)?;
    // (cost in 1e-4 units, prefix of `rewritten`, the dot's output, end of the dot); `domain_all` alone costs 100
    let mut best: Option<(i64, usize, &str, usize)> = None;
    // the length of `rewritten` for the text before the current dot
    let (mut from, mut n) = (0, 0);
    for split in (0..s.len()).filter(|&i| s[i] == '.') {
        n += chars_symbols(&s[from..split])?.chars().count();
        from = split;
        let Some((k, _)) = all.best[n] else { continue };
        let mut commons = DOMAIN.prefix_matches(&s, split).map(|(r, e)| (0, r.value.as_str(), e)).peekable();
        let dot = commons.peek().is_none().then_some((1, "dot", split + 1));
        for (c, mid, e) in commons.chain(dot) {
            let cost = c - k as i64;
            if best.is_none_or(|b| cost < b.0) {
                best = Some((cost, n, mid, e));
            }
        }
    }
    let Some((_, n, mid, e)) = best else { return all.text(all.rewritten.len()) };
    let pre = all.text(n)?;
    if e == s.len() {
        return Some(format!("{pre} {mid}"));
    }
    Some(format!("{pre} {mid} {}", chars_symbols(&s[e..])?))
}

fn collapse(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = false;
    for c in s.chars() {
        if c == ' ' {
            if !prev_space {
                out.push(c);
            }
            prev_space = true;
        } else {
            out.push(c);
            prev_space = false;
        }
    }
    out
}

pub fn electronic(d: &Dict) -> Option<String> {
    let mut f = Fields::new(d);
    let mut out = String::new();
    if let Some(p) = f.opt("protocol")? {
        if p.is_empty() {
            return None;
        }
        out.push_str(p);
    }
    if let Some(u) = f.opt("username")? {
        if u.is_empty() {
            return None;
        }
        let chars: Vec<char> = u.chars().collect();
        let spaced = chars.first().is_some_and(|&c| is_alpha(c))
            && chars.iter().all(|&c| is_alpha(c) || c == ' ')
            && chars.contains(&' ');
        let user = if spaced { u.to_string() } else { chars_symbols(&chars)? };
        out.push_str(&user);
        out.push_str(" at ");
    }
    let dv = f.take("domain")?;
    if dv.is_empty() {
        return None;
    }
    out.push_str(&domain(dv)?);
    f.done().then(|| collapse(&out))
}
