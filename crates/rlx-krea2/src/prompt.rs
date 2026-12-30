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

use anyhow::{Result, ensure};
use rlx_z_image::PromptTokenizer as Plain;

use crate::text::Prompt;

const PREFIX: &str = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, \
texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n\
<|im_start|>user\n";
const SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n";
const IMAGE: &str = "<|image_pad|>";
/// Tokens the transformer gets of a prompt, with the end of the template.
const MAX_TOKENS: usize = 512;
/// Tokens of a prompt with pictures, which is not cut.
const MAX_WITH_PICTURES: usize = 8192;

/// The tokenizer with the template of the published pipeline.
pub struct PromptTokenizer {
    plain: Plain,
    prefix: usize,
    suffix: Vec<u32>,
    image: u32,
}

impl PromptTokenizer {
    /// Load `tokenizer.json`, a directory with it, or the vocabulary of a GGUF text encoder.
    pub fn open(path: &Path) -> Result<Self> {
        let plain = Plain::open(path)?;
        let image = plain.ids(IMAGE)?;
        ensure!(
            image.len() == 1,
            "{}: no token {IMAGE}, this is not the tokenizer of Qwen3-VL",
            path.display()
        );
        Ok(Self {
            prefix: plain.ids(PREFIX)?.len(),
            suffix: plain.ids(SUFFIX)?,
            image: image[0],
            plain,
        })
    }

    /// Leading tokens of every prompt that the transformer does not get.
    pub fn prefix_len(&self) -> usize {
        self.prefix
    }

    /// A prompt after pictures of `[height, width]` tokens. The second value is how many tokens
    /// were cut off its end.
    pub fn encode(&self, prompt: &str, pictures: &[[usize; 2]]) -> Result<(Prompt, usize)> {
        let mut text = PREFIX.to_string();
        for i in 1..=pictures.len() {
            text += &format!("Picture {i}: <|vision_start|>{IMAGE}<|vision_end|>");
        }
        text += prompt;
        let mut plain = self.plain.ids(&text)?;
        let mut cut = 0;
        if pictures.is_empty() {
            let room = self.prefix + MAX_TOKENS - self.suffix.len();
            cut = plain.len().saturating_sub(room);
            plain.truncate(room);
        } else {
            let found = plain.iter().filter(|&&id| id == self.image).count();
            ensure!(
                found == pictures.len(),
                "a prompt about pictures must not contain {IMAGE}"
            );
        }
        plain.extend(&self.suffix);

        let mut out = Prompt {
            ids: Vec::with_capacity(plain.len()),
            positions: Vec::with_capacity(plain.len()),
            pictures: Vec::new(),
        };
        let mut next = 0;
        let mut left = pictures.iter();
        for id in plain {
            let picture = (id == self.image).then(|| left.next()).flatten();
            let Some(&[h, w]) = picture else {
                out.ids.push(id);
                out.positions.push([next; 3]);
                next += 1;
                continue;
            };
            let start = out.ids.len();
            out.pictures.extend(start..start + h * w);
            out.ids.resize(start + h * w, id);
            let at = |i: usize| [next, next + i / w, next + i % w];
            out.positions.extend((0..h * w).map(at));
            next += h.max(w);
        }
        ensure!(
            out.ids.len() <= MAX_WITH_PICTURES,
            "a prompt of {} tokens, at most {MAX_WITH_PICTURES} are possible",
            out.ids.len()
        );
        Ok((out, cut))
    }
}
