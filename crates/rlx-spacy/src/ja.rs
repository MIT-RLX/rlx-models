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

//! spaCy's Japanese tokenizer (`spacy.ja.JapaneseTokenizer`, `split_mode=None`):
//! SudachiPy 0.7.0's analyser — sudachi.rs v0.7.0 itself, configured as
//! `sudachipy.Dictionary()` is (the package's `sudachi.json` and resource directory, the
//! `sudachidict_core` system dictionary) and run in mode A — then spaCy's
//! `_get_dtokens` (empty surfaces dropped, runs of `空白` space tokens merged),
//! `get_dtokens_and_spaces`, and each token's NORM set to Sudachi's normalised form.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use sudachi::analysis::stateful_tokenizer::StatefulTokenizer;
use sudachi::config::ConfigBuilder;
use sudachi::dic::dictionary::JapaneseDictionary;
use sudachi::prelude::{Mode, MorphemeList};

use crate::tokenizer::{Token, py_isspace};

const GAP_TAG: &str = "空白";

pub struct Sudachi {
    dict: Arc<JapaneseDictionary>,
}

/// One morpheme as spaCy keeps it: `(surface, tag, norm)`.
#[derive(Debug, Clone)]
struct DToken {
    surface: String,
    tag: String,
    norm: String,
}

fn is_space(s: &str) -> bool {
    !s.is_empty() && s.chars().all(py_isspace)
}

impl Sudachi {
    /// `sudachipy.Dictionary()`: `resources` is the package's `resources` directory (its
    /// `sudachi.json`, char / unk definitions), `system_dic` the dictionary
    /// (`sudachidict_core/resources/system.dic`).
    pub fn load(resources: &Path, system_dic: &Path) -> Result<Self> {
        let cfg = ConfigBuilder::from_file(&resources.join("sudachi.json"))
            .with_context(|| format!("{}/sudachi.json", resources.display()))?
            .push_resolver_root(resources)
            .system_dict(system_dic)
            .build();
        let dict = JapaneseDictionary::from_cfg(&cfg)
            .with_context(|| format!("Sudachi dictionary {}", system_dic.display()))?;
        Ok(Self {
            dict: Arc::new(dict),
        })
    }

    /// `JapaneseTokenizer.__call__` as far as tokens, spaces and NORM go.
    pub fn tokenize(&self, text: &str) -> Result<Vec<Token>> {
        let mut tok = StatefulTokenizer::new(self.dict.clone(), Mode::A);
        tok.reset().push_str(text);
        tok.do_tokenize()?;
        let mut list = MorphemeList::empty(self.dict.clone());
        list.collect_results(&mut tok)?;
        // _get_dtokens
        let all: Vec<DToken> = list
            .iter()
            .filter(|m| !m.surface().is_empty())
            .map(|m| {
                let pos = m.part_of_speech();
                DToken {
                    surface: m.surface().to_string(),
                    tag: pos
                        .iter()
                        .take(4)
                        .filter(|p| *p != "*")
                        .cloned()
                        .collect::<Vec<_>>()
                        .join("-"),
                    norm: m.normalized_form().to_string(),
                }
            })
            .collect();
        let spaced = |t: &DToken| is_space(&t.surface) && t.tag == GAP_TAG;
        let dtokens: Vec<DToken> = all
            .iter()
            .enumerate()
            .filter(|(i, t)| *i == 0 || !spaced(t) || !spaced(&all[i - 1]))
            .map(|(_, t)| t.clone())
            .collect();
        dtokens_and_spaces(&dtokens, text)
    }
}

/// `get_dtokens_and_spaces(dtokens, text)`: the text's tokens with gap tokens for the
/// whitespace the analyser dropped, and each token's trailing-space flag.
fn dtokens_and_spaces(dtokens: &[DToken], text: &str) -> Result<Vec<Token>> {
    let squeeze = |s: &str| s.split(py_isspace).collect::<String>();
    let words: Vec<&str> = dtokens.iter().map(|d| d.surface.as_str()).collect();
    if squeeze(&words.concat()) != squeeze(text) {
        bail!("the analyser's surfaces do not reproduce the text (E194)");
    }
    let t: Vec<char> = text.chars().collect();
    let gap = |w: String, idx: usize| Token {
        norm: Some(w.clone()),
        text: w,
        whitespace: false,
        idx,
    };
    let mut out: Vec<Token> = Vec::new();
    if words.is_empty() {
        return Ok(out);
    }
    if words.iter().all(|w| is_space(w)) {
        return Ok(vec![gap(text.to_string(), 0)]);
    }
    let mut pos = 0usize;
    for (i, d) in dtokens.iter().enumerate() {
        if is_space(&d.surface) {
            continue;
        }
        let wc: Vec<char> = d.surface.chars().collect();
        let start = (pos..=t.len().saturating_sub(wc.len()))
            .find(|&s| t[s..s + wc.len()] == wc[..])
            .context("a surface missing from the text (E194)")?;
        if start > pos {
            out.push(gap(t[pos..start].iter().collect(), pos));
            pos = start;
        }
        out.push(Token {
            text: d.surface.clone(),
            whitespace: false,
            norm: Some(d.norm.clone()),
            idx: pos,
        });
        pos += wc.len();
        if i + 1 < dtokens.len() && dtokens[i + 1].surface == " " {
            out.last_mut().expect("a token").whitespace = true;
            pos += 1;
        }
    }
    if pos < t.len() {
        out.push(gap(t[pos..].iter().collect(), pos));
    }
    Ok(out)
}
