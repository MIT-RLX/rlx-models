//! The English rules, and those shared by all languages.

use super::{Ctx, RuleFn};

/// One rule: its id and its function.
pub(super) type LangRule = (&'static str, RuleFn);

pub(super) mod en;
pub(super) mod ratio;
mod shared;

pub(super) use shared::{EARLY, LATE, PRE_LANG};

/// The grammar's reading of `s` without the pre-pass.
fn words(s: &str) -> String {
    crate::textnorm::zyphra::normalize_plain(s)
}

/// Each digit of `s` read alone, joined by `sep`.
fn digit_words(s: &str, sep: &str) -> String {
    s.chars().map(|d| words(&d.to_string())).collect::<Vec<_>>().join(sep)
}

/// Runs `rules` on `t`, each under its own id.
pub(super) fn run(rules: &[LangRule], mut t: String, c: &mut Ctx) -> String {
    for &(_, f) in rules {
        t = f(t, c);
    }
    t
}
