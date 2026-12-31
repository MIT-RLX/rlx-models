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

//! [`Clap`]: load, compile, encode, classify.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use rlx_core::flow_util::compile_built;
use rlx_core::validate_standard_device;
use rlx_core::weight_map::WeightMap;
use rlx_runtime::{CompiledGraph, Device};

use crate::config::{AudioConfig, ClapConfig, TextConfig};
use crate::features::{Crop, FeatureExtractor, Features};
use crate::graph;
use crate::tokenizer::ClapTokenizer;
use crate::weights;

/// Which towers to compile.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Towers {
    #[default]
    All,
    Audio,
    Text,
}

#[derive(Debug, Clone)]
pub struct ClapBuilder {
    model_dir: Option<PathBuf>,
    device: Device,
    towers: Towers,
    audio_batch: usize,
    text_batch: usize,
    text_len: usize,
}

impl Default for ClapBuilder {
    fn default() -> Self {
        Self {
            model_dir: None,
            device: Device::Cpu,
            towers: Towers::All,
            audio_batch: 1,
            text_batch: 1,
            text_len: 64,
        }
    }
}

impl ClapBuilder {
    /// A folder with `config.json`, `preprocessor_config.json`, `tokenizer.json` and the
    /// weights (see [`weights::load`]).
    pub fn model_dir(mut self, p: impl Into<PathBuf>) -> Self {
        self.model_dir = Some(p.into());
        self
    }
    pub fn device(mut self, d: Device) -> Self {
        self.device = d;
        self
    }
    pub fn towers(mut self, t: Towers) -> Self {
        self.towers = t;
        self
    }
    /// Clips per graph run (default 1); any number can be encoded.
    pub fn audio_batch(mut self, n: usize) -> Self {
        self.audio_batch = n.max(1);
        self
    }
    /// Texts per graph run (default 1); any number can be encoded.
    pub fn text_batch(mut self, n: usize) -> Self {
        self.text_batch = n.max(1);
        self
    }
    /// Tokens per text that the graph is compiled for, special tokens included (default
    /// 64, or the model's maximum if that is less). A longer text is an error; a shorter
    /// one costs as much as this.
    pub fn text_len(mut self, n: usize) -> Self {
        self.text_len = n;
        self
    }

    pub fn build(self) -> Result<Clap> {
        let dir = self
            .model_dir
            .as_deref()
            .context(".model_dir(...) is required")?;
        let cfg = ClapConfig::from_file(dir.join("config.json"))?;
        let features = match self.towers {
            Towers::Text => None,
            _ => Some(FeatureExtractor::from_file(
                dir.join("preprocessor_config.json"),
            )?),
        };
        let tokenizer = match self.towers {
            Towers::Audio => None,
            _ => Some(ClapTokenizer::from_dir(dir, cfg.text.max_tokens())?),
        };
        let mut w = weights::load(dir)?;
        self.build_from(cfg, features, tokenizer, &mut w)
    }

    /// As [`Self::build`], from parts in memory. The audio tower needs `features`; without
    /// a tokenizer only token ids can be encoded. Weights are taken out of `w`.
    pub fn build_from(
        &self,
        cfg: ClapConfig,
        features: Option<FeatureExtractor>,
        tokenizer: Option<ClapTokenizer>,
        w: &mut WeightMap,
    ) -> Result<Clap> {
        validate_standard_device("clap", self.device)?;
        weights::check(&cfg, w)?;
        let scale = |key: &str| -> Result<f32> {
            let (v, _) = w.get(key).with_context(|| format!("{key} is missing"))?;
            Ok(v[0].exp())
        };
        let (scale_audio, scale_text) = (scale("logit_scale_a")?, scale("logit_scale_t")?);
        let audio = if self.towers == Towers::Text {
            None
        } else {
            let features = features.context("the audio tower needs a feature extractor")?;
            let c = &cfg.audio;
            ensure!(
                (features.num_mel_bins, features.fusion) == (c.num_mel_bins, c.enable_fusion),
                "the feature extractor makes {} mel bins (fusion: {}), the model takes {} ({})",
                features.num_mel_bins,
                features.fusion,
                c.num_mel_bins,
                c.enable_fusion
            );
            let built = graph::build_audio(&cfg, w, self.audio_batch, features.frames())?;
            Some(Audio {
                graph: compile_built(built, self.device)?,
                batch: self.audio_batch,
                cfg: cfg.audio.clone(),
                features,
            })
        };
        let text = if self.towers == Towers::Audio {
            None
        } else {
            let len = self.text_len.min(cfg.text.max_tokens());
            let built = graph::build_text(&cfg, w, self.text_batch, len)?;
            Some(Text {
                graph: compile_built(built, self.device)?,
                batch: self.text_batch,
                len,
                cfg: cfg.text.clone(),
                tokenizer,
            })
        };
        Ok(Clap {
            scale_audio,
            scale_text,
            audio,
            text,
            cfg,
        })
    }
}

struct Audio {
    graph: CompiledGraph,
    batch: usize,
    cfg: AudioConfig,
    features: FeatureExtractor,
}

struct Text {
    graph: CompiledGraph,
    batch: usize,
    len: usize,
    cfg: TextConfig,
    tokenizer: Option<ClapTokenizer>,
}

/// Rows of `dim` values of unit length.
#[derive(Debug, Clone, PartialEq)]
pub struct Embeddings {
    pub dim: usize,
    pub data: Vec<f32>,
}

impl Embeddings {
    pub fn len(&self) -> usize {
        self.data.len() / self.dim
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn rows(&self) -> std::slice::ChunksExact<'_, f32> {
        self.data.chunks_exact(self.dim)
    }

    /// Cosine similarities `[self.len()][other.len()]`.
    pub fn cosine(&self, other: &Self) -> Result<Vec<Vec<f32>>> {
        ensure!(
            self.dim == other.dim,
            "embeddings of {} and {} dimensions",
            self.dim,
            other.dim
        );
        let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f32>();
        Ok(self
            .rows()
            .map(|x| other.rows().map(|y| dot(x, y)).collect())
            .collect())
    }

    /// Append the first `n` of the `batch` rows a graph returned, normalised.
    fn push(&mut self, y: &[Vec<f32>], n: usize, batch: usize) -> Result<()> {
        let y = y.first().context("the graph returned nothing")?;
        ensure!(
            y.len() == batch * self.dim,
            "the graph returned {} values, expected {batch} x {}",
            y.len(),
            self.dim
        );
        for row in y.chunks_exact(self.dim).take(n) {
            // PyTorch's normalize clamps the norm at 1e-12
            let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
            self.data.extend(row.iter().map(|v| v / norm));
        }
        Ok(())
    }
}

/// Zero-shot classification, one row per clip, one column per label.
#[derive(Debug, Clone, PartialEq)]
pub struct ZeroShot {
    /// `transformers`' `logits_per_audio`.
    pub logits: Vec<Vec<f32>>,
    /// Softmax of the logits over the labels.
    pub probs: Vec<Vec<f32>>,
}

/// A compiled CLAP model, or one tower of it.
pub struct Clap {
    cfg: ClapConfig,
    scale_audio: f32,
    scale_text: f32,
    audio: Option<Audio>,
    text: Option<Text>,
}

impl Clap {
    pub fn builder() -> ClapBuilder {
        ClapBuilder::default()
    }

    pub fn config(&self) -> &ClapConfig {
        &self.cfg
    }

    /// `exp(logit_scale_a)`, of `logits_per_audio`.
    pub fn logit_scale_audio(&self) -> f32 {
        self.scale_audio
    }

    /// `exp(logit_scale_t)`, of `logits_per_text`.
    pub fn logit_scale_text(&self) -> f32 {
        self.scale_text
    }

    pub fn feature_extractor(&self) -> Result<&FeatureExtractor> {
        Ok(&self.audio.as_ref().context("no audio tower")?.features)
    }

    /// Hz of the samples that the audio tower takes.
    pub fn sampling_rate(&self) -> Result<usize> {
        Ok(self.feature_extractor()?.sampling_rate)
    }

    /// Embed mono clips in [-1, 1] at [`Self::sampling_rate`]; see [`crate::load_wav`].
    /// Of clips longer than the window (10 s), the parts read are the first ones that
    /// the reference could draw; [`Self::encode_audio_at`] takes others.
    pub fn encode_audio<S: AsRef<[f32]>>(&mut self, clips: &[S]) -> Result<Embeddings> {
        self.encode_audio_at(clips, Crop::default())
    }

    pub fn encode_audio_at<S: AsRef<[f32]>>(
        &mut self,
        clips: &[S],
        crop: Crop,
    ) -> Result<Embeddings> {
        let fe = self.feature_extractor()?;
        let x = clips
            .iter()
            .map(|c| fe.extract(c.as_ref(), crop))
            .collect::<Result<Vec<_>>>()?;
        self.encode_features(&x)
    }

    pub fn encode_features(&mut self, clips: &[Features]) -> Result<Embeddings> {
        let a = self.audio.as_mut().context("no audio tower")?;
        let per = a.cfg.channels() * a.features.frames() * a.cfg.num_mel_bins;
        let mut out = Embeddings {
            dim: self.cfg.projection_dim,
            data: vec![],
        };
        for chunk in clips.chunks(a.batch) {
            let mut mel = Vec::with_capacity(a.batch * per);
            let mut longer = vec![0f32; a.batch];
            for (c, l) in chunk.iter().zip(&mut longer) {
                ensure!(
                    c.mel.len() == per,
                    "features of {} values, expected {per}",
                    c.mel.len()
                );
                mel.extend_from_slice(&c.mel);
                *l = f32::from(u8::from(c.longer));
            }
            mel.resize(a.batch * per, 0.0);
            let mut inputs = vec![(graph::MEL, mel.as_slice())];
            if a.cfg.enable_fusion {
                inputs.push((graph::LONGER, longer.as_slice()));
            }
            out.push(&a.graph.run(&inputs), chunk.len(), a.batch)?;
        }
        Ok(out)
    }

    /// Token ids of a text, with the special tokens, truncated to the model's maximum.
    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        let t = self.text.as_ref().context("no text tower")?;
        t.tokenizer.as_ref().context("no tokenizer")?.encode(text)
    }

    pub fn encode_texts<S: AsRef<str>>(&mut self, texts: &[S]) -> Result<Embeddings> {
        let ids = texts
            .iter()
            .map(|t| self.tokenize(t.as_ref()))
            .collect::<Result<Vec<_>>>()?;
        self.encode_ids(&ids)
    }

    /// Embed token sequences as [`Self::tokenize`] returns them, without padding.
    pub fn encode_ids<S: AsRef<[u32]>>(&mut self, seqs: &[S]) -> Result<Embeddings> {
        let t = self.text.as_mut().context("no text tower")?;
        let (len, pad, vocab) = (t.len, t.cfg.pad_token_id, t.cfg.bert.vocab_size);
        let mut out = Embeddings {
            dim: self.cfg.projection_dim,
            data: vec![],
        };
        let n = t.batch * len;
        for chunk in seqs.chunks(t.batch) {
            let (mut ids, mut mask) = (vec![pad as f32; n], vec![0f32; n]);
            let mut positions = vec![pad as f32; n];
            // an unused row attends to one token, not to none
            (0..t.batch).for_each(|i| mask[i * len] = 1.0);
            for (i, s) in chunk.iter().enumerate() {
                let s = s.as_ref();
                ensure!(!s.is_empty(), "text {i} has no tokens");
                ensure!(
                    s.len() <= len,
                    "a text of {} tokens: the graph takes {len}, see text_len",
                    s.len()
                );
                let mut position = pad;
                for (j, &id) in s.iter().enumerate() {
                    let id = id as usize;
                    ensure!(id < vocab, "token id {id}: the vocabulary has {vocab}");
                    ids[i * len + j] = id as f32;
                    mask[i * len + j] = 1.0;
                    if id != pad {
                        position += 1;
                        positions[i * len + j] = position as f32;
                    }
                }
            }
            let y = t.graph.run(&[
                (graph::IDS, &ids),
                (graph::MASK, &mask),
                (graph::TYPES, &vec![0f32; n]),
                (graph::POSITIONS, &positions),
            ]);
            out.push(&y, chunk.len(), t.batch)?;
        }
        Ok(out)
    }

    /// Scores of texts for clips: `exp(logit_scale_a) · cos`, and their softmax.
    pub fn classify(&self, clips: &Embeddings, texts: &Embeddings) -> Result<ZeroShot> {
        ensure!(!texts.is_empty(), "no labels");
        let mut logits = clips.cosine(texts)?;
        let scale = self.scale_audio;
        logits.iter_mut().flatten().for_each(|v| *v *= scale);
        let probs = logits.iter().map(|r| softmax(r)).collect();
        Ok(ZeroShot { logits, probs })
    }

    /// Classify clips among `labels`, each put for `{}` in `template` (`"{}"` for complete
    /// captions).
    pub fn zero_shot<C: AsRef<[f32]>, S: AsRef<str>>(
        &mut self,
        clips: &[C],
        labels: &[S],
        template: &str,
    ) -> Result<ZeroShot> {
        let texts = captions(labels, template)?;
        let t = self.encode_texts(&texts)?;
        let a = self.encode_audio(clips)?;
        self.classify(&a, &t)
    }
}

pub(crate) fn captions<S: AsRef<str>>(labels: &[S], template: &str) -> Result<Vec<String>> {
    ensure!(template.contains("{}"), "template {template:?} has no {{}}");
    let one = |l: &S| template.replace("{}", l.as_ref());
    Ok(labels.iter().map(one).collect())
}

/// Longest of the texts in tokens, for [`ClapBuilder::text_len`].
pub fn longest<S: AsRef<str>>(dir: &Path, texts: &[S]) -> Result<usize> {
    let cfg = ClapConfig::from_file(dir.join("config.json"))?;
    let tk = ClapTokenizer::from_dir(dir, cfg.text.max_tokens())?;
    let mut max = 2;
    for t in texts {
        max = max.max(tk.encode(t.as_ref())?.len());
    }
    Ok(max)
}

fn softmax(x: &[f32]) -> Vec<f32> {
    let top = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = x.iter().map(|v| (v - top).exp()).collect();
    let sum: f32 = e.iter().sum();
    e.iter().map(|v| v / sum).collect()
}
