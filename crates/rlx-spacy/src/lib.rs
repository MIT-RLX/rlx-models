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

//! spaCy 3.8 English pipeline inference in pure Rust, as far as sentence
//! boundaries need it (`doc.sents` of `en_core_web_lg`): the rule-based
//! tokenizer, the `tok2vec` embedding (hash embeddings + static vectors,
//! maxout window CNN) and the transition-based dependency parser.

#[cfg(feature = "ja")]
pub mod ja;
pub mod parser;
pub mod tok2vec;
pub mod tokenizer;
pub mod zh;

pub use parser::{Parse, Parser};
pub use tok2vec::Tok2Vec;
pub use tokenizer::{Token, Tokenizer};
pub use zh::Pkuseg;

/// Where a Japanese pipeline's analyser lives (SudachiPy's `resources` directory and the
/// `sudachidict_core` `system.dic`); unused by other languages.
#[derive(Debug, Clone, Default)]
pub struct TokenizerPaths {
    pub sudachi_resources: Option<std::path::PathBuf>,
    pub sudachi_dict: Option<std::path::PathBuf>,
}

/// A pipeline's tokenizer, as its `config.cfg` names it (`[nlp.tokenizer] @tokenizers`):
/// the rule-based `spacy.Tokenizer.v1`, `spacy.zh.ChineseTokenizer` (pkuseg) or
/// `spacy.ja.JapaneseTokenizer` (Sudachi, with the `ja` feature).
pub enum AnyTokenizer {
    Rules(Tokenizer),
    Zh(Pkuseg),
    #[cfg(feature = "ja")]
    Ja(ja::Sudachi),
}

impl AnyTokenizer {
    pub fn load(model_dir: &std::path::Path, paths: &TokenizerPaths) -> anyhow::Result<Self> {
        let cfg = std::fs::read_to_string(model_dir.join("config.cfg"))?;
        let mut section = "";
        let mut kind = String::from("spacy.Tokenizer.v1");
        for line in cfg.lines() {
            let l = line.trim();
            if l.starts_with('[') {
                section = l;
            } else if section == "[nlp.tokenizer]" && l.starts_with("@tokenizers") {
                kind = l
                    .split_once('=')
                    .map(|(_, v)| v.trim().trim_matches('"').to_string())
                    .unwrap_or_default();
            }
        }
        match kind.as_str() {
            "spacy.Tokenizer.v1" => Ok(Self::Rules(Tokenizer::load(&model_dir.join("tokenizer"))?)),
            "spacy.zh.ChineseTokenizer" => Ok(Self::Zh(Pkuseg::load(model_dir)?)),
            #[cfg(feature = "ja")]
            "spacy.ja.JapaneseTokenizer" => {
                let (Some(r), Some(d)) = (&paths.sudachi_resources, &paths.sudachi_dict) else {
                    anyhow::bail!(
                        "a Japanese pipeline needs SudachiPy's resources directory and sudachidict_core's system.dic"
                    );
                };
                Ok(Self::Ja(ja::Sudachi::load(r, d)?))
            }
            #[cfg(not(feature = "ja"))]
            "spacy.ja.JapaneseTokenizer" => {
                let _ = paths;
                anyhow::bail!("Japanese pipelines need rlx-spacy's `ja` feature (Sudachi)")
            }
            k => anyhow::bail!("tokenizer {k} is not ported"),
        }
    }

    pub fn tokenize(&self, text: &str) -> anyhow::Result<Vec<Token>> {
        match self {
            Self::Rules(t) => Ok(t.tokenize(text)),
            Self::Zh(t) => t.tokenize(text),
            #[cfg(feature = "ja")]
            Self::Ja(t) => t.tokenize(text),
        }
    }
}
