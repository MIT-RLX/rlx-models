// Copyright (c) 2026 Zyphra, Inc.
//
// The English part of zyphra-textnorm 0.4.3 (https://github.com/Zyphra/zyphra-textnorm, commit
// e1801f6405b49ba6270dcc7f9ccd8486989fdae7): MIT, Apache-2.0 (the grammars port NVIDIA's NeMo-text-processing), MIT
// (sacremoses) and Unicode-3.0. See NOTICE, LICENSE and licenses/ in this folder.
//
// Changes for RLX: the other 42 languages, the C and Python interfaces, the memo and the 175 kB ASR whitelist are left
// out, the emoji table is stored without its repetitions, and the modules live below this one.

//! Text normalization for TTS: written text to its spoken form ("$5.32" → "five dollars thirty two cents").

macro_rules! tsv {
    ($name:ident, $path:literal) => {
        pub static $name: ::std::sync::LazyLock<crate::textnorm::zyphra::text::Table> = ::std::sync::LazyLock::new(|| {
            crate::textnorm::zyphra::text::Table::parse(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/src/textnorm/zyphra/data/",
                $path
            )))
        });
    };
}

macro_rules! labels {
    ($name:ident, $path:literal) => {
        pub static $name: ::std::sync::LazyLock<Vec<Vec<String>>> = ::std::sync::LazyLock::new(|| {
            crate::textnorm::zyphra::text::csv_rows(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/src/textnorm/zyphra/data/",
                $path
            )))
        });
    };
}

mod lang;
mod lattice;
mod moses;
mod permute;
mod pipeline;
mod prepass;
mod punct_post;
mod tag;
mod text;
mod wrapper;

pub use wrapper::collapse_line_breaks;

/// The spoken form of `text`. The markup of the tag names `tags` stays as typed.
pub fn normalize(text: &str, tags: &[Box<str>]) -> String {
    // the pre-pass keeps a word as typed by marking it verbatim (U+E000 … U+E001); the marks it added go
    let (pre, added) = prepass::apply(text, tags);
    prepass::strip_added_marks(&wrapper::normalize(&pre, tags), &added)
}

/// The grammars' own reading, without the pre-pass: what the pre-pass's rules start from.
fn normalize_plain(text: &str) -> String {
    wrapper::normalize(text, &[])
}
