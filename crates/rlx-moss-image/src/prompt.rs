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

//! The chat template of the published pipeline.

use anyhow::Result;
use rlx_z_image::PromptTokenizer;

/// Tokens the published pipeline keeps of a prompt with its template.
pub const MAX_TOKENS: usize = 4096;

/// What Python's `str.strip` removes.
fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// The token ids of a prompt: one user message and the start of an answer that thinks. The second
/// value is how many tokens over [`MAX_TOKENS`] were cut off.
pub fn encode(tokenizer: &PromptTokenizer, prompt: &str) -> Result<(Vec<u32>, usize)> {
    let prompt = prompt.trim_matches(is_space);
    let text = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n");
    let mut ids = tokenizer.ids(&text)?;
    let cut = ids.len().saturating_sub(MAX_TOKENS);
    ids.truncate(MAX_TOKENS);
    Ok((ids, cut))
}
