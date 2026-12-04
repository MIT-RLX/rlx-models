// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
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

//! Qwen4 tokenizer & chat protocol helpers.
//!
//! Qwen4 uses the `qwen35` byte-level BPE pre-tokenizer with `ignore_merges`
//! (`tokenizer.ggml.pre = "qwen4"` in GGUF) and a system-injected reasoning
//! effort instruction (`Reasoning effort is set to {effort}.`) paired with
//! `<|im_start|>assistant\n<think>` (or `<think></think>` when effort is
//! `off`).

use std::fmt;

/// Canonical Qwen4 chat/control token IDs (matching `generation_config.json`
/// and `tokenizer.ggml` in published checkpoints).
pub const QWEN4_BOS_TOKEN_ID: u32 = 248_044; // `<|endoftext|>`
pub const QWEN4_IM_START_TOKEN_ID: u32 = 248_045; // `<|im_start|>`
pub const QWEN4_IM_END_TOKEN_ID: u32 = 248_046; // `<|im_end|>`

/// Reasoning effort levels supported by Qwen4's chat protocol (`encoding_qwen4.py`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReasoningEffort {
    XHigh,
    #[default]
    High,
    Low,
    Off,
}

impl ReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::XHigh => "xhigh",
            Self::High => "high",
            Self::Low => "low",
            Self::Off => "off",
        }
    }
}

impl fmt::Display for ReasoningEffort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One chat turn for [`render_qwen4_chat`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatTurn<'a> {
    pub role: &'a str,
    pub content: &'a str,
}

impl<'a> ChatTurn<'a> {
    pub fn system(content: &'a str) -> Self {
        Self {
            role: "system",
            content,
        }
    }

    pub fn user(content: &'a str) -> Self {
        Self {
            role: "user",
            content,
        }
    }

    pub fn assistant(content: &'a str) -> Self {
        Self {
            role: "assistant",
            content,
        }
    }
}

/// Render chat turns into the canonical Qwen4 prompt string.
///
/// Mirrors `Qwen4ChatEncoder` (`encoding_qwen4.py`): prepends a system turn
/// `Reasoning effort is set to {effort}.`, formats each turn as
/// `<|im_start|>{role}\n{content}<|im_end|>\n`, and appends
/// `<|im_start|>assistant\n<think>` (plus `</think>` when `effort == Off`).
pub fn render_qwen4_chat(
    turns: &[ChatTurn<'_>],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> String {
    let mut out = String::new();
    out.push_str("<|im_start|>system\nReasoning effort is set to ");
    out.push_str(effort.as_str());
    out.push_str(".<|im_end|>\n");
    for turn in turns {
        let role = if turn.role == "developer" {
            "system"
        } else {
            turn.role
        };
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        out.push_str(turn.content);
        out.push_str("<|im_end|>\n");
    }
    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n<think>");
        if effort == ReasoningEffort::Off {
            out.push_str("</think>");
        }
    }
    out
}

/// Host-side tokenizer wrapper backed by `rlx-core`'s GGUF / HF `tokenizer.json`
/// loader (supports `tokenizer.ggml.pre = "qwen4"` and `"qwen35"`).
#[cfg(feature = "tokenizer")]
pub struct Qwen4Tokenizer {
    weights_path: std::path::PathBuf,
    explicit_tokenizer: Option<std::path::PathBuf>,
}

#[cfg(feature = "tokenizer")]
impl Qwen4Tokenizer {
    /// Open a tokenizer from a GGUF file (reads `tokenizer.ggml.*` metadata) or
    /// a directory / `tokenizer.json` next to `weights_path`.
    pub fn open(weights_path: impl AsRef<std::path::Path>) -> Self {
        Self {
            weights_path: weights_path.as_ref().to_path_buf(),
            explicit_tokenizer: None,
        }
    }

    /// Supply an explicit `tokenizer.json` path instead of auto-resolving from
    /// `weights_path`.
    pub fn with_tokenizer_json(mut self, path: impl AsRef<std::path::Path>) -> Self {
        self.explicit_tokenizer = Some(path.as_ref().to_path_buf());
        self
    }

    /// Encode raw text to token IDs.
    pub fn encode(&self, text: &str) -> anyhow::Result<Vec<u32>> {
        rlx_core::tokenizer::encode_prompt_auto(
            &self.weights_path,
            self.explicit_tokenizer.as_deref(),
            text,
        )
    }

    /// Render chat turns with `effort` and encode to token IDs.
    pub fn encode_chat(
        &self,
        turns: &[ChatTurn<'_>],
        effort: ReasoningEffort,
        add_generation_prompt: bool,
    ) -> anyhow::Result<Vec<u32>> {
        let rendered = render_qwen4_chat(turns, effort, add_generation_prompt);
        self.encode(&rendered)
    }

    /// Decode token IDs back to text.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> anyhow::Result<String> {
        rlx_core::tokenizer::decode_ids_auto(
            &self.weights_path,
            self.explicit_tokenizer.as_deref(),
            ids,
            skip_special_tokens,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_qwen4_chat_with_reasoning_effort() {
        let rendered = render_qwen4_chat(&[ChatTurn::user("Hello")], ReasoningEffort::High, true);
        assert_eq!(
            rendered,
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
             <|im_start|>user\nHello<|im_end|>\n\
             <|im_start|>assistant\n<think>"
        );

        let off = render_qwen4_chat(&[ChatTurn::user("Hello")], ReasoningEffort::Off, true);
        assert!(off.ends_with("<|im_start|>assistant\n<think></think>"));
    }
}
