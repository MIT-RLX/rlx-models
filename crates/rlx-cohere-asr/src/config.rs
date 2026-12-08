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

//! `config.json` (`model_type: cohere_asr_v2`) and the parts of
//! `processor_config.json` the model needs.

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::Value;

/// The Conformer encoder (`encoder_config`).
#[derive(Debug, Clone, PartialEq)]
pub struct EncoderConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub mlp_bias: bool,
    pub attention_bias: bool,
    pub convolution_bias: bool,
    pub conv_kernel_size: usize,
    pub subsampling_factor: usize,
    pub subsampling_conv_channels: usize,
    pub subsampling_conv_kernel_size: usize,
    pub subsampling_conv_stride: usize,
    pub num_mel_bins: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
}

impl EncoderConfig {
    /// Stride-2 conv stages in the subsampler (`log2(subsampling_factor)`).
    pub fn subsampling_stages(&self) -> usize {
        self.subsampling_factor.trailing_zeros() as usize
    }

    /// Mel bins left after the subsampler (the frequency axis is strided too).
    pub fn subsampled_mel_bins(&self) -> usize {
        self.num_mel_bins
            / self
                .subsampling_conv_stride
                .pow(self.subsampling_stages() as u32)
    }

    /// One stride-2 conv stage: `(n + 2·pad − k) / stride + 1`.
    pub fn conv_out_len(&self, n: usize) -> usize {
        let k = self.subsampling_conv_kernel_size;
        let pad = (k - 1) / 2;
        (n + 2 * pad - k) / self.subsampling_conv_stride + 1
    }

    /// Encoder frames for `n` mel frames.
    pub fn subsampled_len(&self, n: usize) -> usize {
        (0..self.subsampling_stages()).fold(n, |n, _| self.conv_out_len(n))
    }
}

/// The Transformer decoder (`decoder_config`).
#[derive(Debug, Clone, PartialEq)]
pub struct DecoderConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub max_position_embeddings: usize,
}

impl DecoderConfig {
    /// Width of the self-attention K / V (`num_key_value_heads · head_dim`).
    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    /// Width of Q, of the cross-attention K / V and of the attention output.
    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }
}

/// The two timestamp heads (`alignment_head_config`).
#[derive(Debug, Clone, PartialEq)]
pub struct AlignmentHeadConfig {
    /// Encoder block whose output the word timestamp (CTC) head reads.
    pub word_timestamp_layer: usize,
    /// CTC classes, the blank included.
    pub vocab_size: usize,
    /// Encoder block whose output the word boundary head reads.
    pub word_boundary_layer: usize,
    pub hidden_size: usize,
    pub kernel_size: usize,
    pub word_boundary_dilations: Vec<usize>,
}

/// The whole checkpoint.
#[derive(Debug, Clone, PartialEq)]
pub struct CohereAsrConfig {
    pub encoder: EncoderConfig,
    pub decoder: DecoderConfig,
    pub alignment: AlignmentHeadConfig,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    /// The decoder prompt's first token, SentencePiece's word-start `▁`.
    pub decoder_start_token_id: u32,
}

fn usize_at(v: &Value, key: &str) -> Result<usize> {
    v[key]
        .as_u64()
        .map(|x| x as usize)
        .ok_or_else(|| anyhow!("cohere-asr config: missing integer `{key}`"))
}

fn bool_or(v: &Value, key: &str, default: bool) -> bool {
    v[key].as_bool().unwrap_or(default)
}

fn rope_theta(v: &Value) -> Result<f64> {
    let rope = &v["rope_parameters"];
    if let Some(kind) = rope["rope_type"].as_str()
        && kind != "default"
    {
        bail!("cohere-asr config: rope_type {kind:?} is not supported (only \"default\")");
    }
    if rope["partial_rotary_factor"]
        .as_f64()
        .is_some_and(|f| f != 1.0)
    {
        bail!("cohere-asr config: partial rotary embeddings are not supported");
    }
    Ok(rope["rope_theta"].as_f64().unwrap_or(10_000.0))
}

fn act_is(v: &Value, key: &str, want: &str) -> Result<()> {
    match v[key].as_str() {
        None => Ok(()),
        Some(a) if a == want => Ok(()),
        Some(a) => bail!("cohere-asr config: {key} {a:?} is not supported (only {want:?})"),
    }
}

impl CohereAsrConfig {
    pub fn from_file(path: &std::path::Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("cohere-asr: read {}", path.display()))?;
        Self::from_json(&raw)
    }

    /// Parse the text of a `cohere_asr_v2` `config.json`.
    pub fn from_json(raw: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(raw)?;
        ensure!(
            v["model_type"].as_str() == Some("cohere_asr_v2"),
            "cohere-asr: model_type is {:?}, expected \"cohere_asr_v2\"",
            v["model_type"]
        );

        let e = &v["encoder_config"];
        act_is(e, "hidden_act", "silu")?;
        act_is(e, "subsampling_act", "silu")?;
        act_is(e, "subsampler_hidden_act", "silu")?;
        let hidden = usize_at(e, "hidden_size")?;
        let heads = usize_at(e, "num_attention_heads")?;
        let head_dim = e["head_dim"]
            .as_u64()
            .map_or(hidden / heads, |x| x as usize);
        ensure!(
            head_dim * heads == hidden,
            "cohere-asr config: encoder head_dim {head_dim} × {heads} heads != hidden {hidden}"
        );
        let encoder = EncoderConfig {
            hidden_size: hidden,
            num_hidden_layers: usize_at(e, "num_hidden_layers")?,
            num_attention_heads: heads,
            head_dim,
            intermediate_size: usize_at(e, "intermediate_size")?,
            mlp_bias: bool_or(e, "mlp_bias", true),
            attention_bias: bool_or(e, "attention_bias", false),
            convolution_bias: bool_or(e, "convolution_bias", true),
            conv_kernel_size: usize_at(e, "conv_kernel_size")?,
            subsampling_factor: usize_at(e, "subsampling_factor")?,
            subsampling_conv_channels: usize_at(e, "subsampling_conv_channels")?,
            subsampling_conv_kernel_size: usize_at(e, "subsampling_conv_kernel_size")?,
            subsampling_conv_stride: usize_at(e, "subsampling_conv_stride")?,
            num_mel_bins: usize_at(e, "num_mel_bins")?,
            rms_norm_eps: e["rms_norm_eps"].as_f64().unwrap_or(2.44140625e-10) as f32,
            rope_theta: rope_theta(e)?,
        };
        ensure!(
            encoder.subsampling_factor.is_power_of_two() && encoder.subsampling_conv_stride == 2,
            "cohere-asr config: the subsampler is a stack of stride-2 convs"
        );
        ensure!(
            !encoder.conv_kernel_size.is_multiple_of(2),
            "cohere-asr config: conv_kernel_size must be odd"
        );

        let d = &v["decoder_config"];
        act_is(d, "hidden_act", "silu")?;
        ensure!(
            !bool_or(d, "attention_bias", false) && !bool_or(d, "mlp_bias", false),
            "cohere-asr config: decoder biases are not supported"
        );
        let decoder = DecoderConfig {
            vocab_size: usize_at(d, "vocab_size")?,
            hidden_size: usize_at(d, "hidden_size")?,
            num_hidden_layers: usize_at(d, "num_hidden_layers")?,
            num_attention_heads: usize_at(d, "num_attention_heads")?,
            num_key_value_heads: usize_at(d, "num_key_value_heads")?,
            head_dim: usize_at(d, "head_dim")?,
            intermediate_size: usize_at(d, "intermediate_size")?,
            rms_norm_eps: d["rms_norm_eps"].as_f64().unwrap_or(2.44140625e-10) as f32,
            rope_theta: rope_theta(d)?,
            max_position_embeddings: usize_at(d, "max_position_embeddings")?,
        };
        ensure!(
            decoder
                .num_attention_heads
                .is_multiple_of(decoder.num_key_value_heads),
            "cohere-asr config: query heads must be a multiple of the key/value heads"
        );
        if let Some(w) = d["encoder_hidden_size"].as_u64() {
            ensure!(
                w as usize == encoder.hidden_size,
                "cohere-asr config: decoder encoder_hidden_size {w} != encoder hidden_size {}",
                encoder.hidden_size
            );
        }
        ensure!(
            bool_or(&v, "tie_word_embeddings", true),
            "cohere-asr config: only a tied LM head is supported"
        );

        let a = &v["alignment_head_config"];
        act_is(a, "hidden_act", "gelu")?;
        let alignment = AlignmentHeadConfig {
            word_timestamp_layer: usize_at(a, "word_timestamp_layer")?,
            vocab_size: usize_at(a, "vocab_size")?,
            word_boundary_layer: usize_at(a, "word_boundary_layer")?,
            hidden_size: usize_at(a, "hidden_size")?,
            kernel_size: usize_at(a, "kernel_size")?,
            word_boundary_dilations: a["word_boundary_dilations"]
                .as_array()
                .ok_or_else(|| anyhow!("cohere-asr config: missing word_boundary_dilations"))?
                .iter()
                .map(|x| {
                    x.as_u64()
                        .map(|x| x as usize)
                        .ok_or_else(|| anyhow!("cohere-asr config: bad dilation {x}"))
                })
                .collect::<Result<_>>()?,
        };
        for layer in [
            alignment.word_timestamp_layer,
            alignment.word_boundary_layer,
        ] {
            ensure!(
                layer < encoder.num_hidden_layers,
                "cohere-asr config: alignment head reads encoder block {layer} of {}",
                encoder.num_hidden_layers
            );
        }

        let id = |k: &str| -> Result<u32> {
            v[k].as_u64()
                .or_else(|| d[k].as_u64())
                .map(|x| x as u32)
                .ok_or_else(|| anyhow!("cohere-asr config: missing `{k}`"))
        };
        Ok(Self {
            encoder,
            decoder,
            alignment,
            eos_token_id: id("eos_token_id")?,
            pad_token_id: id("pad_token_id")?,
            decoder_start_token_id: id("decoder_start_token_id")?,
        })
    }
}

/// The feature extractor's settings (`processor_config.json`,
/// `feature_extractor`), with transformers' defaults for absent keys.
#[derive(Debug, Clone, PartialEq)]
pub struct FeatureConfig {
    pub sampling_rate: usize,
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub n_mels: usize,
    pub preemphasis: f32,
    /// Longest chunk, in seconds; longer audio is split at quiet points.
    pub max_audio_clip_s: f64,
    /// How far back from a chunk's end to look for a quiet split point.
    pub overlap_chunk_second: f64,
    /// Window of the energy search for a split point, in samples.
    pub min_energy_window_samples: usize,
}

impl Default for FeatureConfig {
    fn default() -> Self {
        Self {
            sampling_rate: 16_000,
            n_fft: 512,
            win_length: 400,
            hop_length: 160,
            n_mels: 128,
            preemphasis: 0.97,
            max_audio_clip_s: 35.0,
            overlap_chunk_second: 5.0,
            min_energy_window_samples: 1600,
        }
    }
}

impl FeatureConfig {
    /// Parse `processor_config.json`; keys it lacks keep their default.
    pub fn from_processor_json(raw: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(raw)?;
        let f = &v["feature_extractor"];
        let d = Self::default();
        let u = |k: &str, def: usize| f[k].as_u64().map_or(def, |x| x as usize);
        let x = |k: &str, def: f64| f[k].as_f64().unwrap_or(def);
        Ok(Self {
            sampling_rate: u("sampling_rate", d.sampling_rate),
            n_fft: u("n_fft", d.n_fft),
            win_length: u("win_length", d.win_length),
            hop_length: u("hop_length", d.hop_length),
            n_mels: u("feature_size", d.n_mels),
            preemphasis: x("preemphasis", d.preemphasis as f64) as f32,
            max_audio_clip_s: x("max_audio_clip_s", d.max_audio_clip_s),
            overlap_chunk_second: x("overlap_chunk_second", d.overlap_chunk_second),
            min_energy_window_samples: u("min_energy_window_samples", d.min_energy_window_samples),
        })
    }
}
