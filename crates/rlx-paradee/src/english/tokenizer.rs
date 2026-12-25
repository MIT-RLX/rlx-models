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

//! spaCy's rule-based tokenizer, with the rules of a pipeline's `tokenizer` file.

use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result};
use rmpv::Value;

use crate::pattern::{Pattern, is_space};

/// Numbers of spaCy's attributes in the file.
const ORTH: u64 = 65;
const NORM: u64 = 67;

#[derive(Clone, Debug, PartialEq)]
pub struct Token {
    pub text: String,
    /// Whether a space follows.
    pub space: bool,
    /// The normal form an exception gives.
    pub norm: Option<String>,
}

impl Token {
    fn new(text: &[char]) -> Self {
        Self {
            text: text.iter().collect(),
            space: false,
            norm: None,
        }
    }
}

pub struct Tokenizer {
    prefix: Pattern,
    suffix: Pattern,
    infix: Pattern,
    url: Pattern,
    /// Chunks with tokens of their own.
    exceptions: HashMap<String, Vec<Token>>,
    /// The exceptions the rules would split, as token texts by the first of them.
    split: HashMap<String, Vec<Vec<String>>>,
}

pub fn field<'v>(map: &'v Value, name: &str) -> Option<&'v Value> {
    let entries = map.as_map()?.iter();
    let named = |key: &Value| {
        let text = key.as_str().map(str::as_bytes);
        text.or_else(|| key.as_slice()) == Some(name.as_bytes())
    };
    entries.into_iter().find(|(k, _)| named(k)).map(|(_, v)| v)
}

impl Tokenizer {
    pub fn read(mut bytes: &[u8]) -> Result<Self> {
        let rules = rmpv::decode::read_value(&mut bytes)?;
        let pattern = |name: &str| {
            let text = field(&rules, name).and_then(Value::as_str);
            let text = text.with_context(|| format!("no rule {name}"))?;
            Pattern::parse(text).with_context(|| format!("the rule {name}"))
        };
        let mut out = Self {
            prefix: pattern("prefix_search")?,
            suffix: pattern("suffix_search")?,
            infix: pattern("infix_finditer")?,
            url: pattern("url_match")?,
            exceptions: HashMap::new(),
            split: HashMap::new(),
        };
        let exceptions = field(&rules, "exceptions").and_then(Value::as_map);
        for (chunk, tokens) in exceptions.context("no exceptions")? {
            let mut list = vec![];
            for token in tokens.as_array().context("an exception without tokens")? {
                let attribute = |id: u64| {
                    let mut all = token.as_map()?.iter();
                    let (_, value) = all.find(|(k, _)| k.as_u64() == Some(id))?;
                    value.as_str().map(String::from)
                };
                list.push(Token {
                    text: attribute(ORTH).context("an exception without text")?,
                    space: false,
                    norm: attribute(NORM),
                });
            }
            let chunk = chunk.as_str().context("an exception that is no text")?;
            out.exceptions.insert(chunk.into(), list);
        }
        for chunk in out.exceptions.keys() {
            let chars: Vec<char> = chunk.chars().collect();
            let split = chars.contains(&' ')
                || out.prefix.is_in(&chars)
                || out.suffix.is_in(&chars)
                || out.infix.is_in(&chars);
            let tokens = if split {
                out.chunks(&chars, false)
            } else {
                vec![]
            };
            if let Some(first) = tokens.first() {
                let texts = tokens.iter().map(|t| t.text.clone()).collect();
                out.split.entry(first.text.clone()).or_default().push(texts);
            }
        }
        Ok(out)
    }

    /// Tokens of a run without spaces: exceptions, else what is left after taking punctuation
    /// off both ends, split where the rules say.
    fn run(&self, text: &[char], exceptions: bool, out: &mut Vec<Token>) {
        let own = |text: &[char]| {
            let found = exceptions.then(|| self.exceptions.get(&text.iter().collect::<String>()));
            found.flatten()
        };
        if let Some(tokens) = own(text) {
            out.extend_from_slice(tokens);
            return;
        }
        let length =
            |rule: &Pattern, text: &[char]| rule.search(text).map_or(0, |m| m.range().len());
        let mut after = vec![];
        let mut text = text;
        while !text.is_empty() && own(text).is_none() {
            let prefix = length(&self.prefix, text);
            if prefix > 0 && prefix < text.len() && own(&text[prefix..]).is_some() {
                out.push(Token::new(&text[..prefix]));
                text = &text[prefix..];
                break;
            }
            let suffix = length(&self.suffix, &text[prefix..]);
            let end = text.len() - suffix;
            if suffix > 0 && end > 0 && own(&text[..end]).is_some() {
                after.push(Token::new(&text[end..]));
                text = &text[..end];
                break;
            }
            if prefix == 0 && suffix == 0 {
                break;
            }
            if prefix > 0 {
                out.push(Token::new(&text[..prefix]));
            }
            if suffix > 0 {
                after.push(Token::new(&text[end..]));
            }
            text = &text[prefix..end];
        }
        if let Some(tokens) = own(text) {
            out.extend_from_slice(tokens);
        } else if text.is_empty() {
        } else if self.url.search(text).is_some() {
            out.push(Token::new(text));
        } else {
            let mut from = 0;
            for found in self.infix.all(text) {
                // a mark at the very start stays with what follows
                if found.start() == 0 {
                    continue;
                }
                if found.start() > from {
                    out.push(Token::new(&text[from..found.start()]));
                }
                if !found.range().is_empty() {
                    out.push(Token::new(&text[found.range()]));
                }
                from = found.end();
            }
            if from < text.len() {
                out.push(Token::new(&text[from..]));
            }
        }
        out.extend(after.into_iter().rev());
    }

    /// Tokens of a text cut at its spaces. A single space belongs to the token before it; more
    /// are a token.
    fn chunks(&self, text: &[char], exceptions: bool) -> Vec<Token> {
        let mut out: Vec<Token> = vec![];
        let mut start = 0;
        let Some(&first) = text.first() else {
            return out;
        };
        let mut spaces = is_space(first);
        for (i, &c) in text.iter().enumerate() {
            if is_space(c) == spaces {
                continue;
            }
            if start < i {
                self.run(&text[start..i], exceptions, &mut out);
            }
            start = i;
            if c == ' ' {
                if let Some(last) = out.last_mut() {
                    last.space = true;
                }
                start += 1;
            }
            spaces = !spaces;
        }
        if start < text.len() {
            self.run(&text[start..], exceptions, &mut out);
            if let Some(last) = out.last_mut() {
                last.space = text.ends_with(&[' ']) && !spaces;
            }
        }
        out
    }

    /// Exceptions that the rules have split are put together again: the longest first, then the
    /// leftmost.
    fn restored(&self, tokens: Vec<Token>) -> Vec<Token> {
        let mut spans = vec![];
        for (i, token) in tokens.iter().enumerate() {
            for texts in self.split.get(&token.text).into_iter().flatten() {
                let end = i + texts.len();
                let same = |tokens: &[Token]| tokens.iter().zip(texts).all(|(t, x)| t.text == *x);
                if tokens.get(i..end).is_some_and(same) {
                    spans.push(i..end);
                }
            }
        }
        spans.sort_by_key(|s| (std::cmp::Reverse(s.len()), s.start));
        spans.dedup();
        let mut taken = HashSet::new();
        spans.retain(|s| {
            let free = !taken.contains(&s.start) && !taken.contains(&(s.end - 1));
            taken.extend(s.clone());
            free
        });
        spans.sort_by_key(|s| s.start);
        let mut out = Vec::with_capacity(tokens.len());
        let mut from = 0;
        for span in spans {
            out.extend_from_slice(&tokens[from..span.start]);
            from = span.end;
            let part = &tokens[span];
            let last = part.len() - 1;
            let mut text = String::new();
            for (i, token) in part.iter().enumerate() {
                text.push_str(&token.text);
                if i < last && token.space {
                    text.push(' ');
                }
            }
            match self.exceptions.get(&text) {
                Some(own) => {
                    out.extend_from_slice(own);
                    if let Some(token) = out.last_mut() {
                        token.space = part[last].space;
                    }
                }
                None => out.extend_from_slice(part),
            }
        }
        out.extend_from_slice(&tokens[from..]);
        out
    }

    pub fn tokens(&self, text: &str) -> Vec<Token> {
        let chars: Vec<char> = text.chars().collect();
        self.restored(self.chunks(&chars, true))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokenizer() -> Tokenizer {
        let text = |t: &str| Value::from(t);
        let token = |t: &str, norm: Option<&str>| {
            let mut map = vec![(Value::from(ORTH), text(t))];
            map.extend(norm.map(|n| (Value::from(NORM), text(n))));
            Value::Map(map)
        };
        let exceptions = vec![
            (
                text("don't"),
                Value::Array(vec![token("do", None), token("n't", Some("not"))]),
            ),
            (text("a.m."), Value::Array(vec![token("a.m.", None)])),
            (text(":-)"), Value::Array(vec![token(":-)", None)])),
        ];
        let rules = Value::Map(vec![
            (text("prefix_search"), text(r#"^\(|^"|^:"#)),
            (text("suffix_search"), text(r#"\)$|"$|\.$|,$"#)),
            (text("infix_finditer"), text(r"(?<=[a-z])-(?=[a-z])")),
            (text("url_match"), text(r"(?u)^www\.\S+$")),
            (text("exceptions"), Value::Map(exceptions)),
        ]);
        let mut bytes = vec![];
        rmpv::encode::write_value(&mut bytes, &rules).unwrap();
        Tokenizer::read(&bytes).unwrap()
    }

    #[test]
    fn text_is_cut_into_tokens() {
        let tokens = tokenizer();
        for (text, want) in [
            ("(Well-made,  don't,", "(|Well|-|made|,_| |do|n't|,"),
            ("(don't) \"stop\".", "(|do|n't|)_|\"|stop|\"|."),
            ("9 a.m. www.a-b.c :-).", "9_|a.m._|www.a-b.c_|:-)|."),
        ] {
            let got = tokens.tokens(text).into_iter();
            let got: Vec<String> = got
                .map(|t| t.text + if t.space { "_" } else { "" })
                .collect();
            assert_eq!(got.join("|"), want, "{text}");
        }
        assert_eq!(tokens.tokens("don't")[1].norm.as_deref(), Some("not"));
        assert!(Tokenizer::read(&[0x80]).is_err());
    }
}
