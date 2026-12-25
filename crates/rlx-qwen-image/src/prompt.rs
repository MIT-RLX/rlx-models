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

//! Z-Image-Turbo text-to-image generation (6B diffusion transformer, 8 steps) on RLX.
//! Prompts to token ids.

use std::path::Path;

use anyhow::{Result, ensure};
use rlx_z_image::PromptTokenizer as Plain;
use rlx_z_image::text_encoder::Prompt;

use crate::transformer::Part;

const SYSTEM: &str = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";
const IMAGE: &str = "<|image_pad|>";
/// Tokens of a prompt, beyond which its positions would be longer than any the model saw.
const MAX_TOKENS: usize = 8192;

/// The tokenizer with the template of the published pipeline.
pub struct PromptTokenizer {
    plain: Plain,
    /// Tokens of the system message, which the transformer does not get.
    system: usize,
    image: u32,
}

impl PromptTokenizer {
    /// Load `tokenizer.json`, a directory with it, or the vocabulary of a GGUF text encoder.
    pub fn open(path: &Path) -> Result<Self> {
        let plain = Plain::open(path)?;
        let system = plain.ids(SYSTEM)?.len();
        let image = plain.ids(IMAGE)?;
        ensure!(
            image.len() == 1,
            "{}: no token {IMAGE}, this is not the tokenizer of Qwen3-VL",
            path.display()
        );
        Ok(Self {
            plain,
            system,
            image: image[0],
        })
    }

    /// Leading tokens of every prompt that the transformer does not get.
    pub fn system_len(&self) -> usize {
        self.system
    }

    /// The id that stands for a picture's tokens.
    pub fn image_token(&self) -> u32 {
        self.image
    }

    /// The token ids of a prompt about pictures of `[height, width]` latent pixels, with their
    /// positions, and the runs of text and pictures the transformer gets.
    pub fn encode(&self, prompt: &str, images: &[[usize; 2]]) -> Result<(Prompt, Vec<Part>)> {
        let mut text = format!("{SYSTEM}<|im_start|>user\n");
        for i in 1..=images.len() {
            let gap = if i > 1 { " " } else { "" };
            text += &format!("{gap}<image{i}><|vision_start|>{IMAGE}<|vision_end|>");
        }
        // An empty prompt would leave the encoder nothing to read.
        text += if prompt.is_empty() { " " } else { prompt };
        text += "<|im_end|>\n<|im_start|>assistant\n";
        let plain = self.plain.ids(&text)?;
        let found = plain.iter().filter(|&&id| id == self.image).count();
        ensure!(
            found == images.len(),
            "a prompt must not contain {IMAGE}: {found} for {} pictures",
            images.len()
        );
        ensure!(
            plain.len() <= MAX_TOKENS,
            "a prompt of {} tokens, at most {MAX_TOKENS} are possible",
            plain.len()
        );

        let mut out = Prompt::default();
        let mut parts = Vec::new();
        let mut positions = Vec::new();
        let (mut next, mut run) = (0, 0);
        let mut images = images.iter();
        for (i, &id) in plain.iter().enumerate() {
            let image = (id == self.image).then(|| images.next()).flatten();
            let Some(&[h, w]) = image else {
                out.ids.push(id);
                positions.push([next; 3]);
                next += 1;
                run += usize::from(i >= self.system);
                continue;
            };
            parts.extend([Part::Text(run), Part::Image([h, w])]);
            run = 0;
            // A token of the text encoder is 2 x 2 latent pixels.
            let (h, w) = (h / 2, w / 2);
            for y in 0..h {
                positions.extend((0..w).map(|x| [next, next + y, next + x]));
            }
            out.ids.resize(out.ids.len() + h * w, id);
            next += h.max(w);
        }
        parts.push(Part::Text(run));
        if parts.len() > 1 {
            out.positions = Some(positions);
        }
        Ok((out, parts))
    }
}
