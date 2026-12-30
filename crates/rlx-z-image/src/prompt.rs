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

//! Prompts to token ids.

use std::path::Path;

use anyhow::{Context, Result, anyhow, ensure};
use tokenizers::Tokenizer;

/// Tokens the published pipeline keeps of a prompt.
pub const MAX_TOKENS: usize = 512;

/// The tokenizer with the chat template of the published pipeline.
pub struct PromptTokenizer(Tokenizer);

impl PromptTokenizer {
    /// Load `tokenizer.json`, a directory with it, or the vocabulary of a GGUF text encoder.
    pub fn open(path: &Path) -> Result<Self> {
        let context = || format!("tokenizer {}", path.display());
        if path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            let t = rlx_core::tokenizer::build_gguf_tokenizer(path).with_context(context)?;
            return Ok(Self(t));
        }
        let file = if path.is_dir() {
            path.join("tokenizer.json")
        } else {
            path.to_path_buf()
        };
        ensure!(file.is_file(), "{}: no such file", file.display());
        let t = Tokenizer::from_file(&file)
            .map_err(|e| anyhow!("{e}"))
            .with_context(context)?;
        Ok(Self(t))
    }

    /// The ids of a text as it is.
    pub fn ids(&self, text: &str) -> Result<Vec<u32>> {
        let ids = self.0.encode(text, true);
        let ids = ids.map_err(|e| anyhow!("tokenizer: {e}"))?;
        ensure!(!ids.is_empty(), "the tokenizer returned no tokens");
        Ok(ids.get_ids().to_vec())
    }

    /// The ids of a prompt inside the template, cut to [`MAX_TOKENS`]. The second value is how
    /// many tokens were cut.
    pub fn encode(&self, prompt: &str) -> Result<(Vec<u32>, usize)> {
        // Qwen3's template for one user message, with thinking left on as the pipeline has it.
        let text = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
        let mut ids = self.ids(&text)?;
        let cut = ids.len().saturating_sub(MAX_TOKENS);
        ids.truncate(MAX_TOKENS);
        Ok((ids, cut))
    }
}
