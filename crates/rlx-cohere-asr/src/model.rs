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

//! Loading, encoding and greedy decoding.
//!
//! The encoder is compiled per mel-frame bucket ([`MEL_BUCKETS`]) with the
//! padding masked, so a handful of graphs serve every clip up to 35 s; they
//! share weight pages (one param-sharing scope per loaded model). It returns
//! every decoder layer's cross-attention K / V, which a single KV-cached
//! decode-step graph then reads as parameters for the whole utterance. The
//! tied embedding / LM head stays on the host.

use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};
use rlx_core::autoregressive::run_bucketed_kv_decode_keyed_batched;
use rlx_core::flow_bridge::compile_options_for_profile;
use rlx_core::flow_util::{compile_built, graph_from_built};
use rlx_core::weight_map::WeightMap;
use rlx_flow::{CompileProfile, WeightSource};
use rlx_runtime::attn_mask::bucket_decode_mask;
use rlx_runtime::compile_cache::{BucketedCompileCache, CacheRunInput};
use rlx_runtime::{CompiledGraph, Device, LayerKvCache};

use crate::config::{CohereAsrConfig, FeatureConfig};
use crate::graph::{self, EncoderOutputs};
use crate::keys;
use crate::mel::{Features, MelFrontend};
use crate::prompt::Prompt;

/// Mel-frame buckets the encoder is compiled for (5 s, 10 s, 20 s, 35 s);
/// longer inputs round up to a multiple of the last.
pub const MEL_BUCKETS: [usize; 4] = [512, 1024, 2048, 3504];

/// Encoder graphs kept compiled (most recent first).
const RESIDENT_ENCODERS: usize = 2;

/// transformers' `generation_config.max_length`: prompt + generated tokens.
pub const DEFAULT_MAX_LENGTH: usize = 512;

fn mel_bucket(frames: usize) -> usize {
    let last = *MEL_BUCKETS.last().unwrap();
    MEL_BUCKETS
        .iter()
        .copied()
        .find(|&b| b >= frames)
        .unwrap_or_else(|| frames.div_ceil(last) * last)
}

/// KV capacity of the step graph for `max_len` decoder tokens: the last fed
/// token sits at `max_len − 2`.
fn step_capacity(max_len: usize) -> usize {
    max_len.saturating_sub(1).next_power_of_two().max(64)
}

/// Clones tensors out of the loaded map, so graphs for several buckets can be
/// built from it.
struct Cloning<'a>(&'a WeightMap);

impl WeightSource for Cloning<'_> {
    fn take(&mut self, key: &str, transpose: bool) -> Result<(Vec<f32>, Vec<usize>)> {
        let (data, shape) = self
            .0
            .get(key)
            .ok_or_else(|| anyhow!("cohere-asr: missing weight `{key}`"))?;
        if !transpose {
            return Ok((data.to_vec(), shape.to_vec()));
        }
        // A kernel-1 conv `[out, in, 1]` transposes as `[out, in]`.
        let &[r, c] = squeeze_trailing_ones(shape) else {
            bail!("cohere-asr: transpose of non-2-D `{key}` {shape:?}");
        };
        Ok((rlx_core::weight_map::transpose_2d(data, r, c), vec![c, r]))
    }

    fn has(&self, key: &str) -> bool {
        self.0.has(key)
    }
}

/// `shape` without trailing unit axes.
pub(crate) fn squeeze_trailing_ones(shape: &[usize]) -> &[usize] {
    let n = shape.iter().rposition(|&d| d != 1).map_or(0, |i| i + 1);
    &shape[..n.max(2.min(shape.len()))]
}

/// Distinct param-sharing scope per loaded model.
static NEXT_MODEL_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
/// Distinct id per [`Encoded`], so the step graph knows whose cross K / V it holds.
static NEXT_ENCODED_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// One utterance, encoded.
pub struct Encoded {
    id: u64,
    /// The features (unpadded), for the alignment heads.
    pub features: Features,
    /// Encoder frames of the audio; the graph's other frames are padding.
    pub frames: usize,
    /// Encoder frames of the graph (cross K / V rows).
    pub graph_frames: usize,
    /// Encoder output after its final norm, real frames only (`[frames · d_enc]`).
    pub hidden: Vec<f32>,
    /// Output of encoder block `word_timestamp_layer` (real frames).
    pub timestamp_hidden: Vec<f32>,
    /// Output of encoder block `word_boundary_layer` (real frames).
    pub boundary_hidden: Vec<f32>,
    cross_k: Vec<Vec<f32>>,
    cross_v: Vec<Vec<f32>>,
    src_mask: Vec<f32>,
}

/// The decode-step graph and the geometry it was compiled for.
struct StepSlot {
    bound: Option<u64>,
    src: usize,
    capacity: usize,
    cache: BucketedCompileCache,
}

/// Raw outputs of the two timestamp heads.
#[derive(Debug, Clone)]
pub struct AlignmentLogits {
    /// `[frames, ctc_vocab]`, per encoder frame (80 ms), before log-softmax.
    pub word_timestamp: Vec<f32>,
    pub ctc_vocab: usize,
    /// `[mel_frames, 2]` word-start / word-end logits per spectrogram frame
    /// (10 ms), before log-sigmoid; zero past the audio.
    pub word_boundary: Vec<f32>,
}

/// A loaded `cohere_asr_v2` checkpoint.
pub struct CohereAsr {
    cfg: CohereAsrConfig,
    frontend: MelFrontend,
    device: Device,
    weights: WeightMap,
    /// `[vocab, d_dec]`: the token embedding, also the (tied) LM head.
    embed: Vec<f32>,
    prompt: Option<Prompt>,
    encoders: Vec<(usize, CompiledGraph, EncoderOutputs)>,
    share_scope: String,
    step: Option<StepSlot>,
    #[cfg(feature = "tokenizer")]
    tokenizer: Option<tokenizers::Tokenizer>,
}

impl CohereAsr {
    /// Open a checkpoint directory (`config.json`, `model.safetensors`, and
    /// when present `processor_config.json`, `tokenizer.json`).
    pub fn open(dir: impl AsRef<Path>, device: Device) -> Result<Self> {
        let dir = dir.as_ref();
        rlx_core::validate_standard_device("cohere-asr", device)?;
        let cfg = CohereAsrConfig::from_file(&dir.join("config.json"))?;
        let feat = match std::fs::read_to_string(dir.join("processor_config.json")) {
            Ok(raw) => FeatureConfig::from_processor_json(&raw)?,
            Err(_) => FeatureConfig::default(),
        };
        let (_, weights) = rlx_core::weights::open_map(dir.join("model.safetensors"))
            .with_context(|| format!("cohere-asr: load {}", dir.display()))?;
        let tok_path = dir.join("tokenizer.json");
        let prompt = match std::fs::read_to_string(&tok_path) {
            Ok(raw) => Some(Prompt::from_tokenizer_json(
                &raw,
                cfg.decoder_start_token_id,
            )?),
            Err(_) => None,
        };
        #[cfg(feature = "tokenizer")]
        let tokenizer = if tok_path.is_file() {
            Some(
                tokenizers::Tokenizer::from_file(&tok_path)
                    .map_err(|e| anyhow!("cohere-asr: load {}: {e}", tok_path.display()))?,
            )
        } else {
            None
        };
        let mut model = Self::from_weights(cfg, feat, weights, device)?;
        model.prompt = prompt;
        #[cfg(feature = "tokenizer")]
        {
            model.tokenizer = tokenizer;
        }
        Ok(model)
    }

    /// Build from an in-memory weight map (tests, synthetic checkpoints).
    pub fn from_weights(
        cfg: CohereAsrConfig,
        feat: FeatureConfig,
        weights: WeightMap,
        device: Device,
    ) -> Result<Self> {
        ensure!(
            feat.n_mels == cfg.encoder.num_mel_bins,
            "cohere-asr: feature extractor makes {} mel bins, the encoder takes {}",
            feat.n_mels,
            cfg.encoder.num_mel_bins
        );
        let (embed, shape) = weights
            .get(keys::DEC_EMBED)
            .map(|(d, s)| (d.to_vec(), s.to_vec()))
            .ok_or_else(|| anyhow!("cohere-asr: missing {}", keys::DEC_EMBED))?;
        let dc = &cfg.decoder;
        ensure!(
            shape == [dc.vocab_size, dc.hidden_size],
            "cohere-asr: token embedding {shape:?} != [{}, {}]",
            dc.vocab_size,
            dc.hidden_size
        );
        Ok(Self {
            frontend: MelFrontend::new(feat),
            cfg,
            device,
            weights,
            embed,
            prompt: None,
            encoders: Vec::new(),
            share_scope: format!(
                "rlx-cohere-asr-{}",
                NEXT_MODEL_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            ),
            step: None,
            #[cfg(feature = "tokenizer")]
            tokenizer: None,
        })
    }

    pub fn config(&self) -> &CohereAsrConfig {
        &self.cfg
    }

    pub fn feature_config(&self) -> &FeatureConfig {
        self.frontend.config()
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// Prompt vocabulary from `tokenizer.json`, if one was loaded.
    pub fn prompt(&self) -> Option<&Prompt> {
        self.prompt.as_ref()
    }

    /// Features of 16 kHz mono PCM (no chunking).
    pub fn features(&self, pcm: &[f32]) -> Features {
        self.frontend.compute(pcm)
    }

    /// Encode one chunk of 16 kHz mono PCM (at most `max_audio_clip_s` for
    /// the model's trained range; longer runs, at a larger graph).
    pub fn encode(&mut self, pcm: &[f32]) -> Result<Encoded> {
        let hop = self.frontend.config().hop_length;
        ensure!(
            pcm.len() >= 2 * hop,
            "cohere-asr: need at least {} samples",
            2 * hop
        );
        let features = self.frontend.compute(pcm);
        self.encode_features(features)
    }

    /// Encode precomputed features.
    pub fn encode_features(&mut self, features: Features) -> Result<Encoded> {
        let e = self.cfg.encoder.clone();
        let n_mels = e.num_mel_bins;
        ensure!(
            features.n_mels == n_mels,
            "cohere-asr: features have {} mel bins",
            features.n_mels
        );
        ensure!(features.valid >= 1, "cohere-asr: no valid feature frames");
        let bucket = mel_bucket(features.frames);
        let mut mel = features.data.clone();
        mel.resize(bucket * n_mels, 0.0);

        // Validity per stage, as HF masks a padded batch row.
        let stages = e.subsampling_stages();
        let (mut total, mut valid) = (bucket, features.valid);
        let mut masks = Vec::with_capacity(stages + 1);
        for s in 0..=stages {
            if s > 0 {
                total = e.conv_out_len(total);
                valid = e.conv_out_len(valid);
            }
            masks.push(
                (0..total)
                    .map(|i| f32::from(u8::from(i < valid)))
                    .collect::<Vec<_>>(),
            );
        }
        let (t, frames) = (total, valid);

        let idx = self.ensure_encoder(bucket)?;
        let (_, g, outs) = &mut self.encoders[idx];
        let names: Vec<String> = (0..=stages).map(graph::subsampling_mask_name).collect();
        let key_mask = masks[stages].clone();
        let mut inputs: Vec<(&str, &[f32])> = vec![
            ("mel", &mel),
            ("key_mask", &key_mask),
            ("frame_mask", &key_mask),
        ];
        for (n, m) in names.iter().zip(&masks) {
            inputs.push((n, m));
        }
        let mut out: Vec<Option<Vec<f32>>> = g.run(&inputs).into_iter().map(Some).collect();
        let mut take = |i: usize| -> Result<Vec<f32>> {
            out.get_mut(i)
                .and_then(Option::take)
                .ok_or_else(|| anyhow!("cohere-asr: encoder output {i} missing"))
        };
        let d = e.hidden_size;
        let mut hidden = take(outs.hidden)?;
        hidden.truncate(frames * d);
        let n = self.cfg.decoder.num_hidden_layers;
        let (mut cross_k, mut cross_v) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for l in 0..n {
            cross_k.push(take(outs.cross + 2 * l)?);
            cross_v.push(take(outs.cross + 2 * l + 1)?);
        }
        let mut timestamp_hidden = take(outs.taps[0])?;
        timestamp_hidden.truncate(frames * d);
        let mut boundary_hidden = take(outs.taps[1])?;
        boundary_hidden.truncate(frames * d);
        Ok(Encoded {
            id: NEXT_ENCODED_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            features,
            frames,
            graph_frames: t,
            hidden,
            timestamp_hidden,
            boundary_hidden,
            cross_k,
            cross_v,
            src_mask: key_mask,
        })
    }

    /// Index of the encoder graph for `bucket`, compiling it if needed.
    fn ensure_encoder(&mut self, bucket: usize) -> Result<usize> {
        if let Some(i) = self.encoders.iter().position(|(b, ..)| *b == bucket) {
            let hit = self.encoders.remove(i);
            self.encoders.insert(0, hit);
            return Ok(0);
        }
        self.encoders.truncate(RESIDENT_ENCODERS - 1);
        let a = &self.cfg.alignment;
        let taps = [a.word_timestamp_layer, a.word_boundary_layer];
        let (built, outs) =
            graph::build_encoder(&self.cfg, &mut Cloning(&self.weights), bucket, &taps)?;
        let device = self.device;
        let g = rlx_runtime::with_param_sharing_scope(&self.share_scope, || {
            compile_built(built, device)
        })?;
        self.encoders.insert(0, (bucket, g, outs));
        Ok(0)
    }

    /// Token embedding row (`[d_dec]`).
    fn embed_row(&self, tok: u32) -> &[f32] {
        let d = self.cfg.decoder.hidden_size;
        &self.embed[tok as usize * d..(tok as usize + 1) * d]
    }

    /// Tied LM head over one hidden row.
    pub fn logits(&self, hidden: &[f32]) -> Vec<f32> {
        let dc = &self.cfg.decoder;
        let mut out = vec![0f32; dc.vocab_size];
        rlx_core::host_kernels::matmul_bt_few_rows(
            hidden,
            &self.embed,
            &mut out,
            1,
            dc.hidden_size,
            dc.vocab_size,
        );
        out
    }

    /// Greedy decoding after `prompt_ids` (which start with the decoder start
    /// token) until the end token or `max_length` tokens in all. Returns the
    /// whole sequence, prompt included, as transformers' `generate` does.
    pub fn generate(
        &mut self,
        enc: &Encoded,
        prompt_ids: &[u32],
        max_length: usize,
    ) -> Result<Vec<u32>> {
        ensure!(!prompt_ids.is_empty(), "cohere-asr: empty decoder prompt");
        let max_length = max_length.min(self.cfg.decoder.max_position_embeddings);
        ensure!(
            prompt_ids.len() < max_length,
            "cohere-asr: prompt of {} tokens leaves no room under max_length {max_length}",
            prompt_ids.len()
        );
        let mut kv = self.start(max_length);
        let mut hidden = Vec::new();
        for &tok in prompt_ids {
            hidden = self.step(enc, &mut kv, tok, max_length)?;
        }
        let mut seq = prompt_ids.to_vec();
        loop {
            let next = argmax(&self.logits(&hidden));
            seq.push(next);
            if next == self.cfg.eos_token_id || seq.len() >= max_length {
                break;
            }
            hidden = self.step(enc, &mut kv, next, max_length)?;
        }
        Ok(seq)
    }

    /// Hidden rows (`[len · d_dec]`) of feeding `ids` one by one through the
    /// KV-cached step graph — what [`Self::generate`] computes, for every
    /// position, to compare with [`Self::decode_full`].
    pub fn decode_steps(&mut self, enc: &Encoded, ids: &[u32]) -> Result<Vec<f32>> {
        let max_length = ids.len() + 1;
        let mut kv = self.start(max_length);
        let mut out = Vec::with_capacity(ids.len() * self.cfg.decoder.hidden_size);
        for &tok in ids {
            out.extend(self.step(enc, &mut kv, tok, max_length)?);
        }
        Ok(out)
    }

    fn start(&self, _max_length: usize) -> LayerKvCache {
        let n = self.cfg.decoder.num_hidden_layers;
        LayerKvCache {
            past_len: 0,
            layers_k: vec![Vec::new(); n],
            layers_v: vec![Vec::new(); n],
            layers_kv_base: vec![0; n],
        }
    }

    /// Feed one token; returns the final-norm hidden row and appends its K / V.
    fn step(
        &mut self,
        enc: &Encoded,
        kv: &mut LayerKvCache,
        tok: u32,
        max_length: usize,
    ) -> Result<Vec<f32>> {
        let dc = self.cfg.decoder.clone();
        let n = dc.num_hidden_layers;
        let past = kv.past_len;
        let capacity = step_capacity(max_length);
        ensure!(
            past <= capacity,
            "cohere-asr: position {past} beyond {capacity}"
        );
        let x = self.embed_row(tok).to_vec();
        let (cos, sin) = graph::rope_tables(dc.rope_theta, dc.head_dim, past, 1);
        let mask = bucket_decode_mask(past, capacity);

        let src = enc.graph_frames;
        if self.step.as_ref().map(|s| (s.src, s.capacity)) != Some((src, capacity)) {
            let cap = capacity as u64;
            self.step = Some(StepSlot {
                bound: None,
                src,
                capacity,
                #[allow(clippy::single_range_in_vec_init)]
                cache: BucketedCompileCache::new(self.device, vec![0..cap + 1]),
            });
        }
        let options = compile_options_for_profile(&CompileProfile::encoder(), self.device);
        let slot = self.step.as_mut().unwrap();
        if slot.cache.compiled_count() == 0 {
            let built =
                graph::build_decode_step(&self.cfg, &mut Cloning(&self.weights), capacity, src)?;
            let parts = graph_from_built(built)?;
            slot.cache
                .ensure_graph_with_params(past as u64, |_| parts, &options)
                .ok_or_else(|| anyhow!("cohere-asr: position {past} outside the step graph"))?;
            slot.bound = None;
        }
        if slot.bound != Some(enc.id) {
            let g = slot
                .cache
                .compiled_for_key_mut(past as u64)
                .ok_or_else(|| anyhow!("cohere-asr: step graph missing"))?;
            g.set_param(graph::SRC_MASK_PARAM, &enc.src_mask);
            for (i, names) in graph::cross_kv_param_names(n).chunks(2).enumerate() {
                g.set_param(&names[0], &enc.cross_k[i]);
                g.set_param(&names[1], &enc.cross_v[i]);
            }
            slot.bound = Some(enc.id);
        }
        let specs = [
            CacheRunInput {
                name: "x",
                data: &x,
                row_inner: None,
            },
            CacheRunInput {
                name: "cos",
                data: &cos,
                row_inner: None,
            },
            CacheRunInput {
                name: "sin",
                data: &sin,
                row_inner: None,
            },
            CacheRunInput {
                name: "mask",
                data: &mask,
                row_inner: None,
            },
        ];
        let (hidden, k, v) = run_bucketed_kv_decode_keyed_batched(
            &mut slot.cache,
            past as u64,
            past,
            1,
            kv,
            dc.kv_dim(),
            n,
            &specs,
            |_| unreachable!("cohere-asr: the step graph is compiled above"),
            &options,
        )?;
        kv.layers_k = k;
        kv.layers_v = v;
        kv.past_len = past + 1;
        Ok(hidden)
    }

    /// Teacher-forced decoder hidden states for every position of `ids`
    /// (`[len · d_dec]`) in one causal pass, compiled for this call: the
    /// independent spelling of [`Self::generate`]'s step path.
    pub fn decode_full(&mut self, enc: &Encoded, ids: &[u32]) -> Result<Vec<f32>> {
        let d = self.cfg.decoder.hidden_size;
        let mut embeds = Vec::with_capacity(ids.len() * d);
        for &t in ids {
            embeds.extend_from_slice(self.embed_row(t));
        }
        let built = graph::build_decoder_full(
            &self.cfg,
            &mut Cloning(&self.weights),
            ids.len(),
            enc.frames,
        )?;
        let mut g = compile_built(built, self.device)?;
        let mask = vec![1f32; enc.frames];
        g.run(&[
            ("embeds", embeds.as_slice()),
            ("encoder_hidden", enc.hidden.as_slice()),
            ("src_mask", mask.as_slice()),
        ])
        .into_iter()
        .next()
        .ok_or_else(|| anyhow!("cohere-asr: decoder produced no output"))
    }

    /// The word timestamp and word boundary heads' logits for `enc`.
    pub fn alignment_logits(&mut self, enc: &Encoded) -> Result<AlignmentLogits> {
        let e = &self.cfg.encoder;
        let f = &enc.features;
        let built =
            graph::build_alignment(&self.cfg, &mut Cloning(&self.weights), enc.frames, f.frames)?;
        let mut g = compile_built(built, self.device)?;
        let mask: Vec<f32> = (0..f.frames)
            .map(|i| f32::from(u8::from(i < f.valid)))
            .collect();
        debug_assert_eq!(f.n_mels, e.num_mel_bins);
        let mut out = g
            .run(&[
                ("timestamp_hidden", enc.timestamp_hidden.as_slice()),
                ("boundary_hidden", enc.boundary_hidden.as_slice()),
                ("mel", f.data.as_slice()),
                ("mel_mask", mask.as_slice()),
            ])
            .into_iter();
        let word_timestamp = out
            .next()
            .ok_or_else(|| anyhow!("cohere-asr: no CTC logits"))?;
        let word_boundary = out
            .next()
            .ok_or_else(|| anyhow!("cohere-asr: no boundary logits"))?;
        Ok(AlignmentLogits {
            word_timestamp,
            ctc_vocab: self.cfg.alignment.vocab_size,
            word_boundary,
        })
    }

    /// Transcribe 16 kHz mono PCM: long audio is split at quiet points
    /// (as the feature extractor does), each chunk decoded greedily and the
    /// texts joined — without spaces for Chinese and Japanese.
    #[cfg(feature = "tokenizer")]
    pub fn transcribe(&mut self, pcm: &[f32], opts: &TranscribeOptions) -> Result<String> {
        let prompt = self
            .prompt
            .as_ref()
            .ok_or_else(|| anyhow!("cohere-asr: tokenizer.json is needed to build the prompt"))?
            .ids(opts.language.as_deref(), &opts.mode)?;
        let mut texts = Vec::new();
        for (s, e) in crate::mel::split_chunks(pcm, self.frontend.config()) {
            let enc = self.encode(&pcm[s..e])?;
            let ids = self.generate(&enc, &prompt, opts.max_length)?;
            texts.push(self.decode_text(&ids)?);
        }
        let no_space = match opts.language.as_deref() {
            Some(l) => crate::prompt::NO_SPACE_LANGUAGES.contains(&l),
            None => crate::prompt::is_chinese_or_japanese_script(&texts.concat()),
        };
        let texts: Vec<&str> = texts
            .iter()
            .map(|t| t.trim())
            .filter(|t| !t.is_empty())
            .collect();
        Ok(texts.join(if no_space { "" } else { " " }))
    }

    /// Token ids to text, special tokens skipped, trimmed (the processor's `decode`).
    #[cfg(feature = "tokenizer")]
    pub fn decode_text(&self, ids: &[u32]) -> Result<String> {
        let tok = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| anyhow!("cohere-asr: no tokenizer.json loaded"))?;
        let text = tok
            .decode(ids, true)
            .map_err(|e| anyhow!("cohere-asr: detokenize: {e}"))?;
        Ok(text.trim().to_string())
    }
}

/// Options of [`CohereAsr::transcribe`].
#[derive(Debug, Clone)]
pub struct TranscribeOptions {
    /// One of the trained languages, or `None` to let the model detect it.
    pub language: Option<String>,
    /// `verbatim` (keeps fillers and repetitions) or `clean`.
    pub mode: String,
    /// Prompt + generated tokens per chunk.
    pub max_length: usize,
}

impl Default for TranscribeOptions {
    fn default() -> Self {
        Self {
            language: None,
            mode: "verbatim".into(),
            max_length: DEFAULT_MAX_LENGTH,
        }
    }
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = (0usize, f32::NEG_INFINITY);
    for (i, &x) in v.iter().enumerate() {
        if x > best.1 {
            best = (i, x);
        }
    }
    best.0 as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_cover_every_clip() {
        assert_eq!(mel_bucket(1), 512);
        assert_eq!(mel_bucket(512), 512);
        assert_eq!(mel_bucket(513), 1024);
        // 35 s at hop 160: 1 + 560000 / 160 frames.
        assert_eq!(mel_bucket(3501), 3504);
        assert_eq!(mel_bucket(3505), 7008);
        assert!(MEL_BUCKETS.iter().all(|b| b % 8 == 0));
        for max_len in 2..1000 {
            assert!(step_capacity(max_len) >= max_len - 2);
        }
    }
}
