//! Colon pairs share clock and token boundaries, not the way the two numbers are read.

use super::super::{Ctx, chars_after, chars_before, g, matches_at_start, py_int, rx, search};
use super::shared;

/// Local cues which can disambiguate a clock-shaped ratio like 16:10.
const CUES: &str = "ratio|ratios|odds|scale|mix|split|aspect|margin|majority|lead|win|victory|vote";

pub(in crate::textnorm::zyphra::prepass) fn apply(t: String, c: &mut Ctx) -> String {
    pairs(t, c, "")
}

// A preceding reference is stronger evidence than the shape of a bare pair (Psalm 23:4, not a ratio).
const REFERENCE: &str = concat!(
    r"(?i)\b(?:verse|chapter|section|article|genesis|exodus|leviticus|numbers|deuteronomy|joshua|judges|ruth|",
    r"samuel|kings|chronicles|ezra|nehemiah|esther|job|psalms?|proverbs|ecclesiastes|isaiah|jeremiah|ezekiel|",
    r"daniel|matthew|mark|luke|john|acts|romans|corinthians|galatians|ephesians|philippians|colossians|",
    r"timothy|hebrews|james|peter|revelation|qur['’]?an|surah?)\s+$"
);

fn cued(head: &str, tail: &str) -> bool {
    let head = head.trim_end_matches([' ', '\t', ':', '=', '\u{e000}', '\u{e001}']).to_lowercase();
    let tail = tail.trim_start_matches([' ', '\t', '\u{e000}', '\u{e001}']).to_lowercase();
    let head = head.rsplit_once(' ').map_or(head.as_str(), |(stem, word)| match word {
        "is" | "of" | "are" | "was" | "were" | "de" | "es" | "est" | "ist" | "on" => stem,
        _ => &head,
    });
    CUES.split('|').any(|cue| {
        head.strip_suffix(cue).is_some_and(|s| s.chars().next_back().is_none_or(|c| !c.is_alphanumeric()))
            || tail.strip_prefix(cue).is_some_and(|s| {
                // In “10:30 ratio 3:2” the cue belongs to the following pair.
                s.chars().next().is_none_or(|c| !c.is_alphanumeric())
                    && !s.trim_start_matches([' ', '\t', ':', '=']).starts_with(char::is_numeric)
            })
    })
}

pub(super) fn pairs(t: String, c: &mut Ctx, score_cue: &str) -> String {
    if !t.contains([':', '：']) {
        return t;
    }
    let pat = r"\x{E000}[^\x{E001}]*\x{E001}|(?<![\w.:/@#=+\-])(\d{1,9}):(\d{1,9})(?![\w:/@-]|[.,]\d)";
    let mut cue_end = None;
    c.sub(&rx(pat), &t, |m| {
        let a = m.get(1)?.as_str();
        let b = g(m, 2);
        let w = m.get(0)?;
        let head = chars_before(&t, w.start(), 48);
        let tail = chars_after(&t, w.end(), 36);
        if search(REFERENCE, head) {
            return None;
        }
        let minutes = (b.chars().count() == 2 && a.chars().count() <= 2 && py_int(a) <= 23)
            .then(|| py_int(b))
            .filter(|&n| n < 60);
        let explicit = cue_end.is_some_and(|end| {
            matches!(t[end..w.start()].trim(), "," | "and" | "or" | ", and" | ", or")
        }) || cued(head, tail);
        // A zero-padded minute is strong clock evidence even next to a ratio heading.
        if minutes.is_some_and(|n| !explicit || n < 10) && (score_cue.is_empty() || !matches_at_start(score_cue, tail)) {
            return None;
        }
        if explicit {
            cue_end = Some(w.end());
        }
        let number = shared::code_number;
        Some(shared::verbatim(&format!("{} to {}", number(a), number(b))))
    })
}
