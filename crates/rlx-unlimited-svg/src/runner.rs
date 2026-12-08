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

//! Image → SVG on the shared DeepSeek-OCR stack.

use crate::config::{MAX_NEW_TOKENS, PROMPT, UnlimitedSvgConfig};
use crate::svg::extract_svg;
use anyhow::{Context, Result, ensure};
use rlx_runtime::Device;
use rlx_unlimited_ocr::generation::SampleOpts;
use rlx_unlimited_ocr::lm_precision::LmWeightPrecision;
use rlx_unlimited_ocr::preprocess::PreprocessedImage;
use rlx_unlimited_ocr::runner::{RunnerOptions, UnlimitedOcrRunner};
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

/// Decoder weight precision unless `--lm-precision` / [`RunnerOptions`] says otherwise.
///
/// Not the shared crate's `Auto` (f32, then f16 when RAM allows): both widen to
/// f32 parameters on the device, ~11 GB here, and decode several times slower
/// than packed Q8_0 — which matters at 10 000-30 000 tokens per document.
/// Q8_0 reproduces the reference's greedy tokens on the parity image.
pub const DEFAULT_PRECISION: LmWeightPrecision = LmWeightPrecision::Q8_0;

/// The card's decode recipe: greedy, no repetition penalty, no n-gram guard,
/// 30 000 new tokens. The card suggests `temperature` 0.5-0.8 for photos and
/// 0-0.3 for diagrams and CAD.
pub fn default_sample_opts() -> SampleOpts {
    SampleOpts {
        temperature: 0.0,
        repetition_penalty: 1.0,
        no_repeat_ngram_size: 0,
        ngram_window: 0,
        ngram_whitelist: Vec::new(),
        max_new_tokens: MAX_NEW_TOKENS,
    }
}

/// One finished conversion.
#[derive(Debug, Clone, Default)]
pub struct SvgOutput {
    /// The first complete `<svg …>…</svg>` in [`Self::raw_text`], if any.
    pub svg: Option<String>,
    /// Everything generated, special tokens kept (EOS included when reached).
    pub raw_text: String,
    pub prompt_len: usize,
    pub new_tokens: usize,
    /// Generation stopped at EOS (rather than the token budget or the caller).
    pub reached_eos: bool,
    /// Prompt + generated ids.
    pub token_ids: Vec<u32>,
}

pub struct UnlimitedSvgRunner {
    inner: UnlimitedOcrRunner,
    config: UnlimitedSvgConfig,
    model_dir: PathBuf,
    tokenizer: Tokenizer,
}

impl UnlimitedSvgRunner {
    /// [`Self::open_with`] at [`DEFAULT_PRECISION`], dropping the vision
    /// weights once the image is encoded (`RunnerOptions::release_vision`).
    pub fn open(model_dir: &Path, device: Device) -> Result<Self> {
        Self::open_with(
            model_dir,
            RunnerOptions::new(device)
                .weight_precision(DEFAULT_PRECISION)
                .release_vision(true),
        )
    }

    pub fn open_with(model_dir: &Path, opts: RunnerOptions) -> Result<Self> {
        let config = UnlimitedSvgConfig::from_model_dir(model_dir)?;
        config.validate()?;
        let inner = UnlimitedOcrRunner::open_with_config(model_dir, config.lm.clone(), opts)?;
        let tokenizer = rlx_unlimited_ocr::tokenizer::load_tokenizer(model_dir)?;
        Ok(Self {
            inner,
            config,
            model_dir: model_dir.to_path_buf(),
            tokenizer,
        })
    }

    pub fn config(&self) -> &UnlimitedSvgConfig {
        &self.config
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    pub fn device(&self) -> Device {
        self.inner.device()
    }

    /// The shared runner, for harnesses that feed their own ids or embeds.
    pub fn inner_mut(&mut self) -> &mut UnlimitedOcrRunner {
        &mut self.inner
    }

    pub fn set_weight_precision(&mut self, p: LmWeightPrecision) {
        self.inner.set_weight_precision(p);
    }

    pub fn load_weights(&mut self) -> Result<()> {
        self.inner.load_weights()
    }

    /// `[BOS] <image span> " SVG:"` — the plain template leaves the prompt as is.
    pub fn prompt_ids(&self, image: &PreprocessedImage) -> Result<Vec<u32>> {
        let ids = self
            .inner
            .build_prompt_ids(PROMPT, std::slice::from_ref(image))?;
        let n_image = ids
            .iter()
            .filter(|&&t| t == self.config.lm.image_token_id)
            .count();
        ensure!(
            n_image == self.config.image_tokens(),
            "prompt has {n_image} image placeholders, expected {}",
            self.config.image_tokens()
        );
        Ok(ids)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer
            .decode(ids, false)
            .map_err(|e| anyhow::anyhow!("decode {} ids: {e}", ids.len()))
    }

    /// Convert a preprocessed image.
    pub fn generate(&mut self, image: &PreprocessedImage, opts: &SampleOpts) -> Result<SvgOutput> {
        self.generate_streaming(image, opts, |_, _| true)
    }

    /// [`Self::generate`], calling `on_token(id, text)` per generated token.
    /// `text` is the newly decodable text — empty while a multi-byte character
    /// is still incomplete. Returning `false` stops after that token.
    pub fn generate_streaming(
        &mut self,
        image: &PreprocessedImage,
        opts: &SampleOpts,
        mut on_token: impl FnMut(u32, &str) -> bool,
    ) -> Result<SvgOutput> {
        let prompt_ids = self.prompt_ids(image)?;
        let prompt_len = prompt_ids.len();
        let eos = self.config.lm.eos_token_id;
        let tokenizer = &self.tokenizer;
        let mut pending: Vec<u32> = Vec::new();
        let mut decode_error = None;
        let token_ids = self.inner.generate_from_ids_streaming(
            prompt_ids,
            std::slice::from_ref(image),
            opts,
            |id| {
                pending.push(id);
                let text = match tokenizer.decode(&pending, false) {
                    Ok(t) => t,
                    Err(e) => {
                        decode_error = Some(anyhow::anyhow!("decode token {id}: {e}"));
                        return false;
                    }
                };
                if text.ends_with('\u{FFFD}') {
                    return on_token(id, "");
                }
                pending.clear();
                on_token(id, &text)
            },
        )?;
        if let Some(e) = decode_error {
            return Err(e);
        }
        let generated = &token_ids[prompt_len..];
        let raw_text = self.decode(generated).context("decode output")?;
        Ok(SvgOutput {
            svg: extract_svg(&raw_text).map(str::to_string),
            raw_text,
            prompt_len,
            new_tokens: generated.len(),
            reached_eos: generated.last() == Some(&eos),
            token_ids,
        })
    }
}
