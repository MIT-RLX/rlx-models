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

//! `baidu/Unlimited-SVG` configuration.
//!
//! The checkpoint is DeepSeek-OCR under the tensor names [`rlx_unlimited_ocr`]
//! already reads (`model_type = "deepseek_vl_v2"`), so the decoder, vision and
//! projector config is an [`UnlimitedOcrConfig`]. Two values differ from what
//! that parser falls back to, and both are silent when wrong:
//!
//! * **No sliding window.** The card has no `sliding_window` key and its
//!   `configuration_deepseek_v2.py` dropped the field altogether; attention is
//!   `mha_eager` = transformers' `LlamaAttention`, plain causal over the whole
//!   history. [`UnlimitedOcrConfig`] falls back to Unlimited-OCR's `128`, which
//!   would clamp a 10 000-token SVG to its last 128 tokens of context.
//! * **One 2048-pixel global view, no tiles** (`infer(base_size=2048,
//!   image_size=2048, crop_mode=False)` in the card's examples), so 32 × 32
//!   vision queries rather than the OCR checkpoints' 16 × 16.

use anyhow::{Context, Result, ensure};
use rlx_unlimited_ocr::config::UnlimitedOcrConfig;
use serde::Deserialize;
use std::path::Path;

/// Side of the single square view the card's examples feed the encoder.
pub const IMAGE_SIZE: u32 = 2048;
/// The prompt both card examples use (`format_messages(..., sft_format="plain")`
/// leaves it unchanged; BOS is prepended).
pub const PROMPT: &str = "<image> SVG:";
/// `max_new_tokens` in the card's transformers example.
pub const MAX_NEW_TOKENS: usize = 30_000;

#[derive(Debug, Default, Deserialize)]
struct RawWindow {
    sliding_window: Option<usize>,
    sliding_window_size: Option<usize>,
    #[serde(default)]
    language_config: Option<Box<RawWindow>>,
}

impl RawWindow {
    fn window(&self) -> Option<usize> {
        self.sliding_window
            .or(self.sliding_window_size)
            .or_else(|| self.language_config.as_ref().and_then(|l| l.window()))
    }
}

/// Resolved `baidu/Unlimited-SVG` config.
#[derive(Debug, Clone)]
pub struct UnlimitedSvgConfig {
    /// Decoder + vision + projector, in the shape [`rlx_unlimited_ocr`] builds.
    pub lm: UnlimitedOcrConfig,
}

impl UnlimitedSvgConfig {
    pub const HF_MODEL_ID: &'static str = "baidu/Unlimited-SVG";
    pub const MODEL_TYPE: &'static str = "deepseek_vl_v2";

    pub fn from_json_str(data: &str) -> Result<Self> {
        let raw: RawWindow =
            serde_json::from_str(data).context("parse Unlimited-SVG config.json")?;
        let mut lm = UnlimitedOcrConfig::from_json_str(data)?;
        // Absent => no window (see module docs); never inherit the 128 fallback.
        lm.sliding_window = raw.window().unwrap_or(0);
        Ok(Self { lm })
    }

    pub fn from_model_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let data = std::fs::read_to_string(&path)
            .with_context(|| format!("read Unlimited-SVG config {path:?}"))?;
        Self::from_json_str(&data).with_context(|| format!("parse {path:?}"))
    }

    pub fn validate(&self) -> Result<()> {
        self.lm.validate()?;
        ensure!(
            self.lm.model_type == Self::MODEL_TYPE,
            "expected model_type {}, got {}",
            Self::MODEL_TYPE,
            self.lm.model_type
        );
        ensure!(
            self.lm.sliding_window == 0,
            "Unlimited-SVG uses plain causal attention; got sliding_window={}",
            self.lm.sliding_window
        );
        Ok(())
    }

    /// Image placeholder tokens for one [`IMAGE_SIZE`] view: `q * (q + 1) + 1`.
    pub fn image_tokens(&self) -> usize {
        let q = self.lm.num_queries(IMAGE_SIZE as usize);
        rlx_unlimited_ocr::preprocess::base_image_tokens(q)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `config.json` as published (2026-12-01, `b639846`).
    const REAL_CONFIG: &str = include_str!("../tests/config.json");

    fn real() -> UnlimitedSvgConfig {
        UnlimitedSvgConfig::from_json_str(REAL_CONFIG).unwrap()
    }

    #[test]
    fn published_config_validates() {
        real().validate().unwrap();
    }

    #[test]
    fn no_sliding_window_key_means_full_causal() {
        assert!(!REAL_CONFIG.contains("sliding_window"));
        let parent = UnlimitedOcrConfig::from_json_str(REAL_CONFIG).unwrap();
        assert_eq!(parent.sliding_window, 128, "shared fallback changed");
        assert_eq!(real().lm.sliding_window, 0);
    }

    #[test]
    fn decoder_shape_and_rope_base() {
        let lm = real().lm;
        assert_eq!(
            (lm.hidden_size, lm.num_hidden_layers, lm.num_attention_heads),
            (1280, 12, 10)
        );
        assert_eq!((lm.n_routed_experts, lm.num_experts_per_tok), (64, 6));
        assert_eq!(lm.vocab_size, 129_280);
        // No `rope_theta` key: DeepseekV2Config's 10 000, as for Unlimited-OCR.
        assert_eq!(lm.rope_theta, 10_000.0);
        assert!(MAX_NEW_TOKENS + 2048 <= lm.max_position_embeddings);
    }

    #[test]
    fn a_2048_view_is_1057_image_tokens() {
        assert_eq!(real().image_tokens(), 32 * 33 + 1);
    }

    #[test]
    fn an_explicit_window_is_kept_and_rejected() {
        let with = REAL_CONFIG.replacen('{', "{\"sliding_window\": 128,", 1);
        let cfg = UnlimitedSvgConfig::from_json_str(&with).unwrap();
        assert_eq!(cfg.lm.sliding_window, 128);
        assert!(cfg.validate().is_err());
    }
}
