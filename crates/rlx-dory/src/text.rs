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

//! The tokenizer and chat template of a checkpoint.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use rlx_cli::ChatTemplate;
use rlx_core::tokenizer::{build_gguf_tokenizer, qwen_pre_tokenizer};
use rlx_gguf::MetaValue;
use rlx_text::ChatRenderOptions;
use serde_json::Value;
use tokenizers::Tokenizer;

use crate::config::gguf_header;

/// How the `tokenizer.json` of both models splits words. GGUF files only name it, `pixtral`.
const SPLIT: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Text to tokens and back.
pub struct Text {
    tokenizer: Tokenizer,
    template: Option<ChatTemplate>,
}

fn message(e: tokenizers::Error) -> anyhow::Error {
    anyhow::anyhow!("{e}")
}

impl Text {
    /// Open the files next to the weights of a directory, or the vocabulary of a GGUF file.
    pub fn open(path: &Path) -> Result<Self> {
        if path.is_dir() {
            let file = path.join("tokenizer.json");
            let tokenizer = Tokenizer::from_file(&file).map_err(message);
            let tokenizer = tokenizer.with_context(|| format!("reading {}", file.display()))?;
            let file = path.join("chat_template.jinja");
            let template = if file.is_file() {
                let text = std::fs::read_to_string(&file)
                    .with_context(|| format!("reading {}", file.display()))?;
                Some(ChatTemplate::from_source(text)?)
            } else {
                None
            };
            return Ok(Self {
                tokenizer,
                template,
            });
        }
        let gguf = gguf_header(path)?;
        let pre = gguf
            .metadata
            .get("tokenizer.ggml.pre")
            .and_then(MetaValue::as_str);
        ensure!(
            pre == Some("pixtral"),
            "{}: tokenizer {pre:?}, expected pixtral",
            path.display()
        );
        // Tokens that are in the vocabulary as a whole are used without merging.
        let tokenizer = build_gguf_tokenizer(path)?
            .to_string(false)
            .map_err(message)?;
        let mut json: Value = serde_json::from_str(&tokenizer)?;
        json["model"]["ignore_merges"] = true.into();
        let mut tokenizer = Tokenizer::from_bytes(json.to_string()).map_err(message)?;
        tokenizer.with_pre_tokenizer(Some(qwen_pre_tokenizer(SPLIT)?));
        let template = gguf
            .metadata
            .get("tokenizer.chat_template")
            .and_then(MetaValue::as_str);
        let template = template.map(ChatTemplate::from_source).transpose()?;
        Ok(Self {
            tokenizer,
            template,
        })
    }

    /// The token ids of a text; markers such as `<|im_start|>` in it become their token.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let e = self.tokenizer.encode(text, false).map_err(message)?;
        Ok(e.get_ids().to_vec())
    }

    /// The text of token ids. Control tokens are left out, `<think>` is not one of them.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer.decode(ids, true).map_err(message)
    }

    /// The prompt for a conversation, a list of messages as the chat template takes them.
    pub fn chat(&self, messages: &[Value], thinking: bool, tools: &[Value]) -> Result<String> {
        let template = self
            .template
            .as_ref()
            .context("the checkpoint has no chat template")?;
        ensure!(!messages.is_empty(), "a conversation without messages");
        let options = ChatRenderOptions {
            add_generation_prompt: true,
            enable_thinking: thinking,
            tools: tools.to_vec(),
            ..Default::default()
        };
        template.render_json_with_options(messages, options)
    }

    /// Decodes tokens as they come.
    pub fn stream(&self) -> Stream<'_> {
        Stream {
            text: self,
            ids: Vec::new(),
            shown: 0,
            start: 0,
        }
    }
}

/// Gives the text of a growing list of tokens piece by piece, in whole characters.
pub struct Stream<'a> {
    text: &'a Text,
    ids: Vec<u32>,
    /// Tokens before this one are only decoded for what they do to the ones after.
    start: usize,
    /// Tokens whose text has been given.
    shown: usize,
}

impl Stream<'_> {
    /// Add a token; returns the text that is new.
    pub fn push(&mut self, id: u32) -> Result<String> {
        self.ids.push(id);
        self.rest(false)
    }

    /// The text of the last tokens, also if they end within a character.
    pub fn finish(&mut self) -> Result<String> {
        self.rest(true)
    }

    fn rest(&mut self, end: bool) -> Result<String> {
        let before = self.text.decode(&self.ids[self.start..self.shown])?;
        let now = self.text.decode(&self.ids[self.start..])?;
        if now.ends_with('\u{fffd}') && !end {
            return Ok(String::new());
        }
        let new = now.strip_prefix(&before).unwrap_or_default().to_string();
        self.start = self.shown;
        self.shown = self.ids.len();
        Ok(new)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rendered as jinja2 does with trim_blocks and lstrip_blocks.
    #[test]
    fn whitespace_around_blocks() {
        let all = [
            ("a\n  {% if true %}\n  b\n  {% endif %}\nc", "a\n  b\nc"),
            ("{{ '%}' }}\n{% set x = '%}' %}\n{{ x }}\n", "%}\n%}"),
            (
                "{% if true %}\n  {% if true %}\n x{% endif %}{% endif %}",
                " x",
            ),
            ("a {# note's #}\nb {%- if true %}\n\nc{% endif %}", "a b\nc"),
        ];
        for (source, want) in all {
            let template = ChatTemplate::from_source(source).unwrap();
            let got = template.render_json_with_options(&[], ChatRenderOptions::default());
            assert_eq!(got.unwrap(), want, "{source:?}");
        }
    }
}
