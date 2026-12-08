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

//! Cohere Transcribe 2 (`cohere_asr_v2`) on RLX —
//! `CohereLabs/cohere-transcribe-2.0-nano` (450M) and
//! `CohereLabs/cohere-transcribe-2.0` (2.1B), one code path.
//!
//! ```text
//!  16 kHz PCM ─► pre-emphasis ─► STFT ─► 128 Slaney mels ─► ln ─► per-bin CMVN   (host)
//!   ─► 3 × stride-2 Conv2d (first full, then depthwise-separable), SiLU ─► linear   (8×, 80 ms)
//!   ─► N × Conformer [½ SwiGLU ─► QK-RMSNorm + RoPE MHSA ─► GLU / depthwise conv / BN
//!                     ─► ½ SwiGLU], pre-RMSNorm ─► RMSNorm
//!   ─► linear bridge ─► decoder: M × [RoPE GQA self-attn ─► cross-attn ─► SwiGLU] ─► RMSNorm
//!   ─► tied LM head, greedy
//! ```
//!
//! Two small heads read encoder blocks for word timestamps: a CTC head
//! (80 ms) and a convolutional word boundary head on the spectrogram's own
//! frames (10 ms); [`CohereAsr::alignment_logits`] returns both.
//!
//! The checkpoint keeps NeMo's tensor names ([`keys`]); the graphs follow
//! transformers' `modeling_cohere_asr_v2.py`.

pub mod config;
pub mod graph;
pub mod keys;
pub mod mel;
pub mod model;
pub mod prompt;

pub use config::{
    AlignmentHeadConfig, CohereAsrConfig, DecoderConfig, EncoderConfig, FeatureConfig,
};
pub use mel::{Features, MelFrontend};
pub use model::{AlignmentLogits, CohereAsr, DEFAULT_MAX_LENGTH, Encoded, TranscribeOptions};
pub use prompt::Prompt;

/// Sample rate the model takes.
pub const SAMPLE_RATE: usize = 16_000;
