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

//! [Qwen-SVG](https://github.com/QwenLM/Qwen-SVG) — the Qwen-Image team's
//! unified vision / language / audio generation as SVG code (tech report,
//! December 2026). Images are paths and gradients (CodeImage), motion is
//! `<animateTransform>` / CSS keyframes (CodeVideo), text is `<text>` or glyph
//! paths (CodeLanguage), and sound is CodeAudio: an `<audio>` element of
//! quantized MDCT coefficients plus banded background noise, turned into a
//! waveform by a fixed JavaScript decoder the documents carry.
//!
//! The release has no checkpoint, no inference code and no stated base model,
//! so there is no LM here yet. What is implemented is everything the format
//! fixes:
//!
//! - [`codeaudio`] — the decoder: every validation rule and the synthesis of
//!   the reference, sample for sample (recurrence-built bases, the xorshift
//!   noise stream, f32 overlap-add, peak limiting);
//! - [`encode`](mod@encode) — waveform → CodeAudio on the decoder's own MDCT
//!   grid (Qwen's encoder is not published; this one is ours);
//! - [`xml`] — the namespace-aware reader both need;
//! - [`wav`], [`cli`] — `rlx-qwen-svg decode | encode | info`.

pub mod cli;
pub mod codeaudio;
pub mod encode;
pub mod fdlibm;
pub mod wav;
pub mod xml;

pub use codeaudio::{Audio, AudioParams, read_audio_parameters, render, synthesize};
pub use encode::{EncodeOptions, Encoded, encode, encode_svg};
