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

//! The chat format: messages to tokens, and tokens back to messages.

use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};
use rlx_core::ordered_json::{Json, obj};
use rlx_gguf::{GgufFile, MetaValue};
use rlx_text::{DetokenizerState, TokenizerHandle};
use serde_json::{Map, json};
use tokenizers::Tokenizer;

use crate::preprocess::{Picture, Video};
use crate::template::Template;
use crate::weights::is_gguf;

/// Pre-tokenizer of both releases; GGUF files only name it (`inkling2`).
const SPLIT: &str = "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*\
[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\
[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+\
[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?\
[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

/// First token of a prompt.
const START: &str = "<|begin_of_text|>";

/// A piece of a message.
#[derive(Clone, Debug, PartialEq)]
pub enum Part {
    Text(String),
    Picture(Picture),
    Video(Video),
}

/// A message of a conversation.
#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    /// `system`, `user`, `assistant` or `tool`.
    pub role: String,
    pub parts: Vec<Part>,
    /// Other fields of the chat template, such as `reasoning_content`, `tool_calls`,
    /// `tool_call_id` and `name`.
    pub fields: Vec<(String, Json)>,
}

impl Message {
    pub fn new(role: &str, text: impl Into<String>) -> Self {
        Self {
            role: role.to_string(),
            parts: vec![Part::Text(text.into())],
            fields: Vec::new(),
        }
    }

    pub fn user(parts: Vec<Part>) -> Self {
        Self {
            role: "user".to_string(),
            parts,
            fields: Vec::new(),
        }
    }

    fn json(&self) -> Json {
        let part = |p: &Part| match p {
            Part::Text(t) => obj([("type", "text".into()), ("text", t.as_str().into())]),
            Part::Picture(_) => obj([("type", "image".into())]),
            Part::Video(_) => obj([("type", "video".into())]),
        };
        let content = match &self.parts[..] {
            [Part::Text(t)] => t.as_str().into(),
            parts => Json::Array(parts.iter().map(part).collect()),
        };
        let own = [("role", self.role.as_str().into()), ("content", content)];
        let own = own.map(|(k, v)| (k.to_string(), v));
        Json::Object(own.into_iter().chain(self.fields.iter().cloned()).collect())
    }
}

/// What a prompt says besides its messages.
#[derive(Clone, Debug, Default)]
pub struct Setting {
    /// How long the model reasons: `low`, `medium`, `high` or `xhigh`. 1.5 defaults to `xhigh`,
    /// 1.0 to `high`.
    pub effort: Option<String>,
    /// The date the prompt states, as `2026-01-31`; today in UTC if not given.
    pub date: Option<String>,
    /// Functions the model may call, in the form of the OpenAI interface.
    pub tools: Vec<Json>,
    /// Other variables of the chat template.
    pub variables: Vec<(String, Json)>,
}

/// Tokens with a meaning in the format.
#[derive(Clone, Copy, Debug)]
pub struct Special {
    pub message: u32,
    pub end_of_message: u32,
    pub end_of_turn: u32,
    pub end_of_text: u32,
    pub picture: u32,
    pub video: u32,
}

/// One place of a prompt, before pictures are expanded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    Token(u32),
    /// All tokens of picture `n`.
    Picture(usize),
    /// All tokens of moment `moment` of video `video`.
    Moment {
        video: usize,
        moment: usize,
    },
}

/// The tokenizer and the chat template.
pub struct Prompt {
    tokenizer: TokenizerHandle,
    template: Template,
    pub special: Special,
}

fn read(path: &Path) -> Result<String> {
    std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))
}

impl Prompt {
    /// Of a repository, or of a GGUF file of the language model. `tokenizer` and `template`
    /// name files to be used instead.
    pub fn open(model: &Path, tokenizer: Option<&Path>, template: Option<&Path>) -> Result<Self> {
        let gguf = is_gguf(model)
            .then(|| GgufFile::header_from_path(model))
            .transpose()
            .with_context(|| format!("reading {}", model.display()))?;
        let words = match (tokenizer, &gguf) {
            (None, Some(file)) => gguf_tokenizer(file)?,
            (given, _) => {
                let path = match given {
                    Some(p) if !p.is_dir() => p.to_path_buf(),
                    dir => dir.unwrap_or(model).join("tokenizer.json"),
                };
                let words = Tokenizer::from_bytes(read(&path)?.as_bytes());
                words.map_err(|e| anyhow!("{}: {e}", path.display()))?
            }
        };
        let template = match (template, &gguf) {
            (Some(path), _) => read(path)?,
            (None, None) => read(&model.join("chat_template.jinja"))?,
            (None, Some(file)) => file
                .metadata
                .get("tokenizer.chat_template")
                .and_then(MetaValue::as_str)
                .context("the GGUF file has no chat template")?
                .to_string(),
        };
        Self::new(words, &template)
    }

    pub fn new(words: Tokenizer, template: &str) -> Result<Self> {
        let id = |name: &str| {
            let id = words.token_to_id(name);
            id.with_context(|| format!("the tokenizer has no {name}"))
        };
        let special = Special {
            message: id("<|message|>")?,
            end_of_message: id("<|eom|>")?,
            end_of_turn: id("<|eot|>")?,
            end_of_text: id("<|end_of_text|>")?,
            picture: id("<|patch|>")?,
            video: id("<|video|>")?,
        };
        id(START)?;
        Ok(Self {
            tokenizer: TokenizerHandle::from_raw(words),
            template: Template::new(template)?,
            special,
        })
    }

    /// The conversation in the chat format, up to where the model answers. A picture is one
    /// `<|patch|>`, a video one `<|video|>`.
    pub fn render(&self, messages: &[Message], setting: &Setting) -> Result<String> {
        ensure!(!messages.is_empty(), "a conversation without messages");
        for m in messages {
            // The templates skip a role they do not know.
            ensure!(
                ["system", "developer", "user", "assistant", "tool"].contains(&m.role.as_str()),
                "a message of role {:?}",
                m.role
            );
        }
        let tools = if setting.tools.is_empty() {
            Json::Null
        } else {
            Json::Array(setting.tools.clone())
        };
        let mut variables = vec![
            (
                "messages".to_string(),
                Json::Array(messages.iter().map(Message::json).collect()),
            ),
            ("tools".into(), tools),
            ("add_generation_prompt".into(), true.into()),
            ("bos_token".into(), START.into()),
        ];
        if let Some(effort) = &setting.effort {
            // The names in 1.5 and in 1.0.
            for key in ["reasoning_effort", "reasoning_strength"] {
                variables.push((key.into(), effort.as_str().into()));
            }
        }
        if let Some(date) = &setting.date {
            variables.push(("current_date".into(), date.as_str().into()));
        }
        variables.extend(setting.variables.iter().cloned());
        self.template.render(variables)
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        self.tokenizer.encode(text, false)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer.decode(ids, false)
    }

    /// The tokens of a rendered conversation with `pictures` pictures and with videos whose
    /// moments are at the seconds `videos`.
    pub fn slots(&self, text: &str, pictures: usize, videos: &[Vec<f64>]) -> Result<Vec<Slot>> {
        // Each moment of a video has one <|video|> after its time.
        let mut pieces = text.split("<|video|>");
        let mut full = pieces.next().unwrap_or_default().to_string();
        let mut seen = 0;
        for piece in pieces {
            let times = videos
                .get(seen)
                .context("the prompt has more <|video|> than videos")?;
            let times: Vec<String> = times
                .iter()
                .map(|t| format!("Time: {t:.1}s<|video|>"))
                .collect();
            full += "<|vid_start|>";
            full += &times.join("<|vid_frame_separator|>");
            full += "<|vid_end|>";
            full += piece;
            seen += 1;
        }
        ensure!(
            seen == videos.len(),
            "the prompt has {seen} <|video|> for {} videos",
            videos.len()
        );
        let full = full.replace("<|patch|>", "<|image_start|><|patch|><|image_end|>");
        let mut moments = videos
            .iter()
            .enumerate()
            .flat_map(|(video, t)| (0..t.len()).map(move |moment| Slot::Moment { video, moment }));
        let mut seen = 0;
        let mut out = Vec::new();
        for id in self.encode(&full)? {
            out.push(if id == self.special.picture {
                seen += 1;
                Slot::Picture(seen - 1)
            } else if id == self.special.video {
                moments
                    .next()
                    .context("the prompt has too many <|video|>")?
            } else {
                Slot::Token(id)
            });
        }
        ensure!(
            seen == pictures,
            "the prompt has {seen} <|patch|> for {pictures} pictures"
        );
        Ok(out)
    }

    pub(crate) fn reader(&self) -> Reader<'_> {
        Reader {
            prompt: self,
            head: Vec::new(),
            body: None,
            answer: Answer::default(),
        }
    }
}

/// The tokenizer stored in a GGUF file.
fn gguf_tokenizer(file: &GgufFile) -> Result<Tokenizer> {
    let get = |key: &str| file.metadata.get(&format!("tokenizer.ggml.{key}"));
    let kind = [get("model"), get("pre")].map(|v| v.and_then(MetaValue::as_str).unwrap_or(""));
    ensure!(
        kind == ["gpt2", "inkling2"],
        "the GGUF file has a tokenizer of kind {kind:?}, give a tokenizer.json"
    );
    let list = |key: &str| -> Result<Vec<&str>> {
        let Some(MetaValue::Array(items)) = get(key) else {
            bail!("the GGUF file has no tokenizer.ggml.{key}");
        };
        let items: Option<Vec<&str>> = items.iter().map(MetaValue::as_str).collect();
        items.with_context(|| format!("tokenizer.ggml.{key} is not a list of texts"))
    };
    let tokens = list("tokens")?;
    let mut vocab = Map::new();
    let mut added = Vec::new();
    for (id, &token) in tokens.iter().enumerate() {
        // All tokens after the vocabulary proper have this form, and none before.
        if token.starts_with("<|") && token.ends_with("|>") && token.len() > 4 {
            added.push(
                json!({"id": id, "content": token, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true}),
            );
        } else {
            vocab.insert(token.to_string(), id.into());
        }
    }
    let json = json!({
        "version": "1.0",
        "added_tokens": added,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": SPLIT}, "behavior": "Isolated",
                "invert": false},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true,
                "use_regex": false},
        ]},
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true,
            "use_regex": true},
        "model": {"type": "BPE", "ignore_merges": true, "vocab": vocab, "merges": list("merges")?},
    });
    let words = Tokenizer::from_bytes(json.to_string().as_bytes());
    let words = words.map_err(|e| anyhow!("the tokenizer of the GGUF file: {e}"))?;
    // Special tokens are numbered after the others, whatever number they are given.
    for (id, token) in tokens.iter().enumerate() {
        ensure!(
            words.token_to_id(token) == Some(id as u32),
            "tokenizer.ggml.tokens: {token:?} is out of order"
        );
    }
    Ok(words)
}

/// A function call of the model. Values are as the model wrote them: text as it is, lists and
/// objects in JSON.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Call {
    pub name: String,
    pub arguments: Vec<(String, String)>,
}

impl Call {
    fn json(&self) -> Json {
        let arguments = self.arguments.iter();
        let arguments = arguments.map(|(k, v)| (k.clone(), v.as_str().into()));
        let function = obj([
            ("name", self.name.as_str().into()),
            ("arguments", Json::Object(arguments.collect())),
        ]);
        obj([("type", "function".into()), ("function", function)])
    }
}

/// What the model answered.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Answer {
    /// What it wrote to itself before it answered.
    pub reasoning: String,
    /// What it wrote to the user, remarks before function calls included.
    pub text: String,
    pub calls: Vec<Call>,
    pub ids: Vec<u32>,
    /// Whether the model ended its turn, rather than running out of tokens or being stopped.
    pub finished: bool,
}

impl Answer {
    /// The answer as a message for the next turn.
    pub fn message(&self) -> Message {
        let mut out = Message::new("assistant", self.text.as_str());
        if !self.reasoning.is_empty() {
            let reasoning = self.reasoning.as_str().into();
            out.fields.push(("reasoning_content".into(), reasoning));
        }
        if !self.calls.is_empty() {
            let calls = self.calls.iter().map(Call::json).collect();
            out.fields.push(("tool_calls".into(), Json::Array(calls)));
        }
        out
    }
}

/// Reads an answer token by token.
pub(crate) struct Reader<'a> {
    prompt: &'a Prompt,
    /// Tokens between `<|start|>` and `<|message|>`.
    head: Vec<u32>,
    /// Recipient, text and decoder of the message being written.
    body: Option<(String, String, DetokenizerState)>,
    answer: Answer,
}

impl Reader<'_> {
    /// Take one token, and give new text to `show` with its recipient. Returns whether the turn
    /// is over.
    pub fn push(&mut self, id: u32, show: &mut dyn FnMut(&str, &str)) -> Result<bool> {
        let s = &self.prompt.special;
        self.answer.ids.push(id);
        if [s.end_of_turn, s.end_of_text, s.end_of_message].contains(&id) {
            self.close(show)?;
            self.answer.finished = id != s.end_of_message;
            return Ok(self.answer.finished);
        }
        match &mut self.body {
            Some((to, text, state)) => {
                let new = state.push(&self.prompt.tokenizer, id)?;
                if !new.is_empty() {
                    show(to, &new);
                    text.push_str(&new);
                }
            }
            None if id == s.message => {
                let head = self.prompt.tokenizer.decode(&self.head, true)?;
                let to = head.split_whitespace().find_map(|w| w.strip_prefix("to="));
                let to = to.unwrap_or("user").to_string();
                self.body = Some((to, String::new(), DetokenizerState::new(true)));
                self.head.clear();
            }
            None => self.head.push(id),
        }
        Ok(false)
    }

    /// End the current message.
    fn close(&mut self, show: &mut dyn FnMut(&str, &str)) -> Result<()> {
        self.head.clear();
        let Some((to, mut text, mut state)) = self.body.take() else {
            return Ok(());
        };
        let rest = state.finish(&self.prompt.tokenizer)?;
        if !rest.is_empty() {
            show(&to, &rest);
            text.push_str(&rest);
        }
        let join = |all: &mut String| {
            if !all.is_empty() {
                all.push('\n');
            }
            all.push_str(&text);
        };
        match to.as_str() {
            "self" => join(&mut self.answer.reasoning),
            "user" | "commentary" => join(&mut self.answer.text),
            _ => self.answer.calls.push(parse_call(&to, &text)),
        }
        Ok(())
    }

    pub fn finish(mut self, show: &mut dyn FnMut(&str, &str)) -> Result<Answer> {
        self.close(show)?;
        Ok(self.answer)
    }
}

fn unescape(text: &str) -> String {
    let mut out = text.to_string();
    for (from, to) in [
        ("&gt;", ">"),
        ("&lt;", "<"),
        ("&#39;", "'"),
        ("&quot;", "\""),
        ("&amp;", "&"),
    ] {
        out = out.replace(from, to);
    }
    out
}

/// A call as the model writes it: `<atem:invoke name="f">` with one `<atem:parameter name="a">`
/// for each argument.
fn parse_call(to: &str, text: &str) -> Call {
    let named = |rest: &str| -> Option<(String, usize)> {
        let end = rest.find("\">")?;
        Some((unescape(&rest[..end]), end + 2))
    };
    let invoke = text.split_once("<atem:invoke name=\"");
    let name = invoke.and_then(|(_, rest)| named(rest));
    let mut call = Call {
        name: name.map_or_else(|| to.to_string(), |(name, _)| name),
        arguments: Vec::new(),
    };
    for piece in text.split("<atem:parameter name=\"").skip(1) {
        if let Some((key, start)) = named(piece) {
            let value = &piece[start..];
            let end = value.rfind("</atem:parameter>").unwrap_or(value.len());
            call.arguments.push((key, value[..end].to_string()));
        }
    }
    call
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calls() {
        let text = "<atem:function_calls>\n<atem:invoke name=\"a.b\">\n\
            <atem:parameter name=\"x\">1 < 2\n</atem:parameter>\n\
            <atem:parameter name=\"&quot;y&quot;\">{\"k\": [1]}</atem:parameter>\n\
            </atem:invoke>\n</atem:function_calls>";
        let call = parse_call("a.b", text);
        assert_eq!(call.name, "a.b");
        let want = [("x", "1 < 2\n"), ("\"y\"", "{\"k\": [1]}")];
        assert_eq!(call.arguments, want.map(|(k, v)| (k.into(), v.into())));
        // Cut short, and not a call at all.
        let cut = parse_call("f", "<atem:invoke name=\"g\"><atem:parameter name=\"x\">ab");
        assert_eq!((cut.name.as_str(), cut.arguments.len()), ("g", 1));
        assert_eq!(parse_call("f", "é").name, "f");
    }
}
