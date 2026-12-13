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

//! [SperoAI/odesa-1-pro](https://huggingface.co/SperoAI/odesa-1-pro)
//! (`sovereignai_transcribe`): speech to text with three stock parts.
//!
//! ```text
//! 16 kHz PCM ─ Whisper log-mel (128 bins, whole 30 s windows, one normalization)
//!   └ per window: Whisper-large-v3 encoder (rlx-whisper)      [1500, 1280]
//!       └ 4 frames → 1 row, linear 5120→H, erf-gelu, linear H→H   [375, H]
//! prompt: <bos><|turn>user\n{instruction}<|audio> <|audio|>×375·windows <audio|>
//!         <turn|>\n<|turn>model\n<|channel>thought\n<channel|>
//!   └ token rows scaled by √H, audio rows spliced in unscaled
//!       └ Gemma-4-26B-A4B (rlx-gemma), plain causal mask
//! ```
//!
//! Tensors: `model.audio_tower.*` (Whisper encoder names),
//! `model.embed_audio.linear_{1,2}.weight` (no biases) and
//! `model.language_model.*` (Gemma 4 text model, embeddings tied to the head).
//! The LM is served to [`GemmaGenerator`] as `model.*` with norm gains as
//! `w − 1`: Gemma 4 multiplies by `w`, the rlx Gemma builders by `1 + w`.
//!
//! Every tensor is read to f32: the real checkpoint needs about 110 GB.

use anyhow::{Context, Result, anyhow, bail};
use rlx_core::host_kernels::{gelu_erf, matmul_bt};
use rlx_core::weight_loader::{WeightLoader, is_gemma_norm_weight, load_from_path};
use rlx_core::weight_map::WeightMap;
use rlx_gemma::prelude::SampleOpts;
use rlx_gemma::{GemmaConfig, GemmaGenerator};
use rlx_runtime::{CompiledGraph, Device};
use rlx_whisper::config::WhisperConfig;
use rlx_whisper::weights::WhisperWeightPrefix;
use std::collections::HashMap;
use std::path::Path;

/// 30 s at 16 kHz: the encoder only takes whole, zero-padded windows.
pub const WINDOW_SAMPLES: usize = 480_000;
/// Mel frames per window.
pub const WINDOW_FRAMES: usize = 3000;
const AUDIO_TOWER: &str = "model.audio_tower";
const LANGUAGE_MODEL: &str = "model.language_model.";

/// The fields of odesa's `config.json` outside the two sub-models.
#[derive(Clone, Debug)]
pub struct OdesaConfig {
    pub audio: WhisperConfig,
    pub text: GemmaConfig,
    /// `<|audio|>`, one per projected audio row.
    pub audio_token_id: u32,
    /// Encoder frames per audio row.
    pub downsample_factor: usize,
    pub eos_token_ids: Vec<u32>,
}

impl OdesaConfig {
    pub fn from_json(raw: &str) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_str(raw)?;
        let model_type = v["model_type"].as_str().unwrap_or_default();
        if model_type != "sovereignai_transcribe" {
            bail!("odesa: model_type {model_type:?}, expected \"sovereignai_transcribe\"");
        }
        let act = v["projector_hidden_act"].as_str().unwrap_or("gelu");
        if act != "gelu" {
            bail!("odesa: projector_hidden_act {act:?} (only \"gelu\" is wired)");
        }
        let a = &v["audio_config"];
        let num = |k: &str| {
            a[k].as_u64()
                .map(|x| x as usize)
                .ok_or_else(|| anyhow!("odesa: audio_config.{k} missing"))
        };
        if a["scale_embedding"].as_bool() == Some(true) {
            bail!("odesa: audio_config.scale_embedding = true is not wired");
        }
        // Only the encoder fields matter; the decoder ones are carried along.
        let audio = WhisperConfig {
            num_mel_bins: num("num_mel_bins")?,
            max_source_positions: num("max_source_positions")?,
            d_model: num("d_model")?,
            encoder_attention_heads: num("encoder_attention_heads")?,
            encoder_layers: num("encoder_layers")?,
            vocab_size: num("vocab_size")?,
            max_target_positions: num("max_target_positions")?,
            decoder_attention_heads: num("decoder_attention_heads")?,
            decoder_layers: num("decoder_layers")?,
            suppress_tokens: Vec::new(),
            begin_suppress_tokens: Vec::new(),
        };
        // rlx-whisper's encoder takes the MLP width as 4 · d_model.
        if a["encoder_ffn_dim"].as_u64() != Some(4 * audio.d_model as u64) {
            bail!(
                "odesa: audio_config.encoder_ffn_dim {} != 4 · d_model",
                a["encoder_ffn_dim"]
            );
        }
        if audio.max_source_positions * 2 != WINDOW_FRAMES {
            bail!(
                "odesa: {} encoder positions; the 30 s window gives {}",
                audio.max_source_positions,
                WINDOW_FRAMES / 2
            );
        }
        let mut text = GemmaConfig::from_hf_value(&v, raw)?;
        // `"vision"` makes image spans bidirectional; odesa has no image
        // tokens, and its audio rows attend causally like text.
        text.use_bidirectional_attention = None;
        let eos: Vec<u64> = match &v["eos_token_id"] {
            serde_json::Value::Array(a) => a.iter().filter_map(|x| x.as_u64()).collect(),
            x => x.as_u64().into_iter().collect(),
        };
        let eos_token_ids = eos.into_iter().map(|x| x as u32).collect();
        Ok(Self {
            audio,
            text,
            audio_token_id: v["audio_token_id"].as_u64().unwrap_or(258_881) as u32,
            downsample_factor: v["downsample_factor"].as_u64().unwrap_or(4) as usize,
            eos_token_ids,
        })
    }

    /// Audio rows one window contributes (375 for the released model).
    pub fn rows_per_window(&self) -> usize {
        self.audio.max_source_positions / self.downsample_factor
    }

    /// Windows a clip of `samples` fills (at least one).
    pub fn windows(samples: usize) -> usize {
        samples.div_ceil(WINDOW_SAMPLES).max(1)
    }
}

/// The odesa model: encoder graph, projector, Gemma 4 generator.
pub struct Odesa {
    cfg: OdesaConfig,
    encoder: CompiledGraph,
    /// `[H, d_model · downsample]`, `[H, H]` (torch `Linear` layout).
    linear_1: Vec<f32>,
    linear_2: Vec<f32>,
    lm: GemmaGenerator,
}

impl Odesa {
    /// Open a checkpoint directory (`config.json` + safetensors).
    pub fn open(dir: &Path, device: Device) -> Result<Self> {
        let raw = std::fs::read_to_string(dir.join("config.json"))
            .with_context(|| format!("reading {}", dir.join("config.json").display()))?;
        let mut cfg = OdesaConfig::from_json(&raw)?;
        // `generation_config.json` adds the turn end (`<turn|>`, 106) and more.
        if let Ok(g) = std::fs::read_to_string(dir.join("generation_config.json")) {
            let g: serde_json::Value = serde_json::from_str(&g)?;
            for id in g["eos_token_id"]
                .as_array()
                .cloned()
                .unwrap_or_else(|| vec![g["eos_token_id"].clone()])
            {
                if let Some(id) = id.as_u64().map(|x| x as u32)
                    && !cfg.eos_token_ids.contains(&id)
                {
                    cfg.eos_token_ids.push(id);
                }
            }
        }
        let mut loader = load_from_path(
            dir.to_str()
                .ok_or_else(|| anyhow!("odesa: non-UTF-8 path"))?,
        )?;

        let mut audio = HashMap::new();
        let mut text = HashMap::new();
        let (mut linear_1, mut linear_2) = (None, None);
        for key in loader.remaining_keys() {
            let t = loader
                .take(&key)
                .with_context(|| format!("reading {key}"))?;
            if key.starts_with(AUDIO_TOWER) {
                audio.insert(key, t);
            } else if let Some(rest) = key.strip_prefix(LANGUAGE_MODEL) {
                let name = format!("model.{rest}");
                let (mut data, shape) = t;
                if is_gemma_norm_weight(&name) {
                    data.iter_mut().for_each(|w| *w -= 1.0);
                }
                text.insert(name, (data, shape));
            } else if key == "model.embed_audio.linear_1.weight" {
                linear_1 = Some(t);
            } else if key == "model.embed_audio.linear_2.weight" {
                linear_2 = Some(t);
            } else if key != "lm_head.weight" {
                bail!("odesa: unexpected tensor {key}");
            }
        }
        drop(loader);

        let h = cfg.text.hidden_size;
        let rows_in = cfg.audio.d_model * cfg.downsample_factor;
        let check = |t: Option<(Vec<f32>, Vec<usize>)>, name: &str, want: [usize; 2]| {
            let (data, shape) = t.ok_or_else(|| anyhow!("odesa: missing {name}"))?;
            if shape != want {
                bail!("odesa: {name} is {shape:?}, expected {want:?}");
            }
            Ok(data)
        };
        let linear_1 = check(linear_1, "embed_audio.linear_1.weight", [h, rows_in])?;
        let linear_2 = check(linear_2, "embed_audio.linear_2.weight", [h, h])?;

        let pfx = WhisperWeightPrefix {
            encoder: AUDIO_TOWER.into(),
            decoder: "model.audio_decoder".into(),
            hf_embed_names: false,
        };
        let built = rlx_whisper::flow::build_whisper_encoder_built(
            &cfg.audio,
            &mut WeightMap::from_tensors(audio),
            &pfx,
            1,
            WINDOW_FRAMES,
        )?;
        let encoder = rlx_core::flow_util::compile_built(built, device)?;
        let lm = GemmaGenerator::from_loader(
            cfg.text.clone(),
            &mut WeightMap::from_tensors(text),
            device,
        )?;
        Ok(Self {
            cfg,
            encoder,
            linear_1,
            linear_2,
            lm,
        })
    }

    pub fn config(&self) -> &OdesaConfig {
        &self.cfg
    }

    /// The Gemma 4 language model (text-only prompts, other samplers).
    pub fn lm_mut(&mut self) -> &mut GemmaGenerator {
        &mut self.lm
    }

    /// Whisper log-mel of the whole clip padded to whole windows, as
    /// `[windows][n_mels × 3000]`. The log is clamped to its maximum − 8
    /// over the padded clip, so windows are not independent.
    pub fn log_mel(&self, pcm: &[f32]) -> Vec<Vec<f32>> {
        let n = OdesaConfig::windows(pcm.len());
        let mut padded = vec![0f32; n * WINDOW_SAMPLES];
        padded[..pcm.len()].copy_from_slice(pcm);
        let n_mels = self.cfg.audio.num_mel_bins;
        let mel = rlx_whisper::mel::pcm_to_log_mel(&padded, n_mels, n * WINDOW_FRAMES);
        let total = n * WINDOW_FRAMES;
        (0..n)
            .map(|w| {
                let mut win = Vec::with_capacity(n_mels * WINDOW_FRAMES);
                for m in 0..n_mels {
                    let row = &mel.data[m * total + w * WINDOW_FRAMES..][..WINDOW_FRAMES];
                    win.extend_from_slice(row);
                }
                win
            })
            .collect()
    }

    /// The projected audio rows for a clip: `rows_per_window · windows × H`.
    pub fn audio_rows(&mut self, pcm: &[f32]) -> Result<Vec<f32>> {
        let h = self.cfg.text.hidden_size;
        let k = self.cfg.audio.d_model * self.cfg.downsample_factor;
        let rows = self.cfg.rows_per_window();
        let mut out = Vec::new();
        for mel in self.log_mel(pcm) {
            let frames = self
                .encoder
                .run(&[("mel", &mel)])
                .into_iter()
                .next()
                .ok_or_else(|| anyhow!("odesa: encoder produced no output"))?;
            if frames.len() != rows * k {
                bail!("odesa: encoder output {} != {rows} × {k}", frames.len());
            }
            // `[1500, d]` reshaped to `[375, 4d]` is the same buffer.
            let mut mid = vec![0f32; rows * h];
            matmul_bt(&frames, &self.linear_1, &mut mid, rows, k, h, 1.0);
            gelu_erf(&mut mid);
            let at = out.len();
            out.resize(at + rows * h, 0.0);
            matmul_bt(&mid, &self.linear_2, &mut out[at..], rows, h, h, 1.0);
        }
        Ok(out)
    }

    /// `prefix ++ <|audio|> × n_rows ++ suffix`. The prefix ends with
    /// `<|audio>` and the suffix starts with `<audio|>` in the chat format.
    pub fn prompt(&self, prefix: &[u32], n_rows: usize, suffix: &[u32]) -> Vec<u32> {
        let mut ids = prefix.to_vec();
        ids.extend(std::iter::repeat_n(self.cfg.audio_token_id, n_rows));
        ids.extend_from_slice(suffix);
        ids
    }

    /// Token rows scaled by √H with each `<|audio|>` replaced, in order, by
    /// an audio row (`masked_scatter`).
    pub fn embeds(&self, ids: &[u32], audio_rows: &[f32]) -> Result<Vec<f32>> {
        let h = self.cfg.text.hidden_size;
        let mut e = rlx_gemma::multimodal_embed::embed_token_ids_scaled(
            self.lm.weights_cache(),
            &self.cfg.text,
            ids,
        )?;
        let slots: Vec<usize> = (0..ids.len())
            .filter(|&i| ids[i] == self.cfg.audio_token_id)
            .collect();
        if slots.len() * h != audio_rows.len() {
            bail!(
                "odesa: {} audio tokens in the prompt, {} audio rows",
                slots.len(),
                audio_rows.len() / h
            );
        }
        for (r, &i) in slots.iter().enumerate() {
            e[i * h..(i + 1) * h].copy_from_slice(&audio_rows[r * h..(r + 1) * h]);
        }
        Ok(e)
    }

    /// Logits after `ids` (with audio rows spliced in), for checks.
    pub fn last_logits(&mut self, ids: &[u32], audio_rows: &[f32]) -> Result<Vec<f32>> {
        let e = self.embeds(ids, audio_rows)?;
        self.lm.prefill_embeds_get_last_logits(ids, &e)
    }

    /// Greedy continuation of `ids`, stopping at an end token (not returned)
    /// or after `max_new` tokens.
    pub fn generate(
        &mut self,
        ids: &[u32],
        audio_rows: &[f32],
        max_new: usize,
    ) -> Result<Vec<u32>> {
        let e = self.embeds(ids, audio_rows)?;
        self.lm.prefill_from_embeds(ids, &e, None)?;
        let eos = self.cfg.eos_token_ids.clone();
        let mut out = self
            .lm
            .generate_cached_until(max_new, SampleOpts::greedy(), |t| !eos.contains(&t))?;
        if out.last().is_some_and(|t| eos.contains(t)) {
            out.pop();
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_round_up() {
        assert_eq!(OdesaConfig::windows(0), 1);
        assert_eq!(OdesaConfig::windows(WINDOW_SAMPLES), 1);
        assert_eq!(OdesaConfig::windows(WINDOW_SAMPLES + 1), 2);
    }
}
