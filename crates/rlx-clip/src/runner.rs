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

//! [`Clip`]: load, compile, encode, classify.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use image::DynamicImage;
use rlx_core::flow_util::compile_built;
use rlx_core::validate_standard_device;
use rlx_core::weight_map::WeightMap;
use rlx_runtime::{CompiledGraph, Device};

use crate::config::{ClipConfig, TextConfig, VisionConfig};
use crate::flow::{build_text_flow, build_vision_flow};
use crate::preprocess::{ImageProcessor, unfold_patches};
use crate::tokenizer::ClipTokenizer;
use crate::weights;

/// Which of a checkpoint's towers to compile.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Towers {
    /// Every tower the checkpoint has.
    #[default]
    All,
    Image,
    Text,
}

#[derive(Debug, Clone)]
pub struct ClipBuilder {
    model_dir: Option<PathBuf>,
    weights: Option<PathBuf>,
    tokenizer: Option<PathBuf>,
    device: Device,
    towers: Towers,
    image_batch: usize,
    text_batch: usize,
    text_len: Option<usize>,
}

impl Default for ClipBuilder {
    fn default() -> Self {
        Self {
            model_dir: None,
            weights: None,
            tokenizer: None,
            device: Device::Cpu,
            towers: Towers::All,
            image_batch: 1,
            text_batch: 1,
            text_len: None,
        }
    }
}

impl ClipBuilder {
    /// A folder with `config.json`, the weights (see [`weights::load`]) and, if
    /// present, `preprocessor_config.json` and the tokenizer's files.
    pub fn model_dir(mut self, p: impl Into<PathBuf>) -> Self {
        self.model_dir = Some(p.into());
        self
    }
    /// Weights file, when it has another name.
    pub fn weights(mut self, p: impl Into<PathBuf>) -> Self {
        self.weights = Some(p.into());
        self
    }
    /// Tokenizer folder, when it is not the model's (as in diffusers' pipelines).
    pub fn tokenizer(mut self, p: impl Into<PathBuf>) -> Self {
        self.tokenizer = Some(p.into());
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
    /// Images per graph run (default 1); any number can be encoded.
    pub fn image_batch(mut self, n: usize) -> Self {
        self.image_batch = n.max(1);
        self
    }
    /// Texts per graph run (default 1); any number can be encoded.
    pub fn text_batch(mut self, n: usize) -> Self {
        self.text_batch = n.max(1);
        self
    }
    /// Tokens per text in the graph (default: all of the model's positions, 77).
    /// A smaller value is faster, gives the same embeddings, and makes longer texts
    /// an error.
    pub fn text_len(mut self, n: usize) -> Self {
        self.text_len = Some(n);
        self
    }

    pub fn build(self) -> Result<Clip> {
        let dir = self
            .model_dir
            .clone()
            .context(".model_dir(...) is required")?;
        let cfg = ClipConfig::from_file(dir.join("config.json"))?;
        let processor = dir.join("preprocessor_config.json");
        let processor = processor
            .is_file()
            .then(|| ImageProcessor::from_file(&processor))
            .transpose()?;
        let max_len = cfg.text.as_ref().map(|t| t.max_position_embeddings);
        let tokenizer = match (max_len, &self.tokenizer) {
            (Some(n), Some(d)) => Some(ClipTokenizer::from_dir(d, n)?),
            (Some(n), None) if ClipTokenizer::exists(&dir) => {
                Some(ClipTokenizer::from_dir(&dir, n)?)
            }
            _ => None,
        };
        let w = weights::load(self.weights.as_deref().unwrap_or(&dir))?;
        self.build_from(cfg, w, processor, tokenizer)
    }

    /// As [`Self::build`], from parts in memory. Without a processor, CLIP's own is
    /// used at the model's image size; without a tokenizer, only ids can be encoded.
    pub fn build_from(
        self,
        cfg: ClipConfig,
        mut w: WeightMap,
        processor: Option<ImageProcessor>,
        tokenizer: Option<ClipTokenizer>,
    ) -> Result<Clip> {
        validate_standard_device("clip", self.device)?;
        cfg.validate()?;
        weights::check(&cfg, &w)?;
        let logit_scale = match w.get("logit_scale") {
            Some((v, _)) => Some(v.first().context("logit_scale is empty")?.exp()),
            None => None,
        };
        let vision = match &cfg.vision {
            Some(c) if self.towers != Towers::Text => {
                let built = build_vision_flow(c, &mut w, self.image_batch)?;
                Some(Vision {
                    cfg: c.clone(),
                    processor: processor.unwrap_or_else(|| ImageProcessor::new(c.image_size)),
                    batch: self.image_batch,
                    graph: compile_built(built, self.device)?,
                })
            }
            _ => None,
        };
        let text = match &cfg.text {
            Some(c) if self.towers != Towers::Image => {
                let len = self.text_len.unwrap_or(c.max_position_embeddings);
                let built = build_text_flow(c, &mut w, self.text_batch, len)?;
                Some(Text {
                    cfg: c.clone(),
                    tokenizer,
                    batch: self.text_batch,
                    len,
                    graph: compile_built(built, self.device)?,
                })
            }
            _ => None,
        };
        ensure!(
            vision.is_some() || text.is_some(),
            "the checkpoint does not have the requested tower ({:?})",
            self.towers
        );
        Ok(Clip {
            cfg,
            logit_scale,
            vision,
            text,
        })
    }
}

struct Vision {
    cfg: VisionConfig,
    processor: ImageProcessor,
    batch: usize,
    graph: CompiledGraph,
}

struct Text {
    cfg: TextConfig,
    tokenizer: Option<ClipTokenizer>,
    batch: usize,
    len: usize,
    graph: CompiledGraph,
}

/// Projected embeddings `[n, dim]`, not normalised.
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

    /// Every row scaled to unit length.
    pub fn normalized(&self) -> Self {
        let unit = |r: &[f32]| {
            let n = r.iter().map(|v| v * v).sum::<f32>().sqrt();
            r.iter().map(|v| v / n).collect::<Vec<f32>>()
        };
        Self {
            dim: self.dim,
            data: self.rows().flat_map(unit).collect(),
        }
    }

    /// Cosine similarities `[self.len()][other.len()]`.
    pub fn cosine(&self, other: &Self) -> Result<Vec<Vec<f32>>> {
        ensure!(
            self.dim == other.dim,
            "embeddings of {} and {} dimensions",
            self.dim,
            other.dim
        );
        let (a, b) = (self.normalized(), other.normalized());
        let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f32>();
        Ok(a.rows()
            .map(|x| b.rows().map(|y| dot(x, y)).collect())
            .collect())
    }
}

/// Zero-shot classification, one row per image, one column per label.
#[derive(Debug, Clone, PartialEq)]
pub struct ZeroShot {
    /// `transformers`' `logits_per_image`.
    pub logits: Vec<Vec<f32>>,
    /// Softmax of the logits over the labels.
    pub probs: Vec<Vec<f32>>,
}

/// A compiled CLIP model, or one tower of it.
pub struct Clip {
    cfg: ClipConfig,
    logit_scale: Option<f32>,
    vision: Option<Vision>,
    text: Option<Text>,
}

impl Clip {
    pub fn builder() -> ClipBuilder {
        ClipBuilder::default()
    }

    /// Both towers with default settings on the CPU.
    pub fn open(model_dir: impl AsRef<Path>) -> Result<Self> {
        Self::builder().model_dir(model_dir.as_ref()).build()
    }

    pub fn config(&self) -> &ClipConfig {
        &self.cfg
    }

    /// `exp(logit_scale)`: 100 in the published models. `None` in a single-tower
    /// checkpoint, which does not store it.
    pub fn logit_scale(&self) -> Option<f32> {
        self.logit_scale
    }

    /// Preprocess images of any size: `[n, 3, image_size, image_size]`.
    pub fn preprocess(&self, images: &[DynamicImage]) -> Result<Vec<f32>> {
        let v = self.vision.as_ref().context("no vision tower")?;
        let s = v.cfg.image_size;
        let mut out = Vec::with_capacity(images.len() * 3 * s * s);
        for im in images {
            let (h, w, px) = v.processor.process(im)?;
            ensure!(
                (h, w) == (s, s),
                "the image processor makes {w}x{h} images, the model takes {s}x{s}"
            );
            out.extend(px);
        }
        Ok(out)
    }

    pub fn encode_images(&mut self, images: &[DynamicImage]) -> Result<Embeddings> {
        let px = self.preprocess(images)?;
        self.encode_pixels(&px)
    }

    /// Encode preprocessed pixels `[n, 3, image_size, image_size]`.
    pub fn encode_pixels(&mut self, pixels: &[f32]) -> Result<Embeddings> {
        let v = self.vision.as_mut().context("no vision tower")?;
        let (s, dim) = (v.cfg.image_size, v.cfg.projection_dim);
        let per = 3 * s * s;
        ensure!(
            pixels.len().is_multiple_of(per),
            "{} values are not [n, 3, {s}, {s}]",
            pixels.len()
        );
        let mut data = Vec::with_capacity(pixels.len() / per * dim);
        for chunk in pixels.chunks(v.batch * per) {
            let n = chunk.len() / per;
            let mut x: Vec<f32> = chunk
                .chunks_exact(per)
                .flat_map(|im| unfold_patches(im, s, v.cfg.patch_size))
                .collect();
            x.resize(x.len() / n * v.batch, 0.0);
            let y = v.graph.run(&[("patches", &x)]);
            take_rows(&mut data, y, n, v.batch, dim)?;
        }
        Ok(Embeddings { dim, data })
    }

    /// Token ids of a text, with the special tokens, truncated, not padded.
    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        let t = self.text.as_ref().context("no text tower")?;
        let tk = t.tokenizer.as_ref();
        tk.context("no tokenizer beside the model: pass its folder, or encode ids")?
            .encode(text)
    }

    pub fn encode_texts<S: AsRef<str>>(&mut self, texts: &[S]) -> Result<Embeddings> {
        let ids = texts
            .iter()
            .map(|t| self.tokenize(t.as_ref()))
            .collect::<Result<Vec<_>>>()?;
        self.encode_ids(&ids)
    }

    /// Encode token sequences, padded or not, as [`Self::tokenize`] returns them.
    pub fn encode_ids<S: AsRef<[u32]>>(&mut self, seqs: &[S]) -> Result<Embeddings> {
        let t = self.text.as_mut().context("no text tower")?;
        let (dim, len) = (t.cfg.projection_dim, t.len);
        let mut data = Vec::with_capacity(seqs.len() * dim);
        for chunk in seqs.chunks(t.batch) {
            let mut ids = vec![0f32; t.batch * len];
            let mut pool = vec![0f32; t.batch * len];
            for (i, s) in chunk.iter().enumerate() {
                let s = s.as_ref();
                ensure!(
                    s.len() <= len,
                    "a text of {} tokens: the graph takes {len}",
                    s.len()
                );
                for (o, &id) in ids[i * len..].iter_mut().zip(s) {
                    ensure!(
                        (id as usize) < t.cfg.vocab_size,
                        "token id {id}: the vocabulary has {}",
                        t.cfg.vocab_size
                    );
                    *o = id as f32;
                }
                pool[i * len + t.cfg.pool_index(s)?] = 1.0;
            }
            let y = t.graph.run(&[("ids", &ids), ("pool", &pool)]);
            take_rows(&mut data, y, chunk.len(), t.batch, dim)?;
        }
        Ok(Embeddings { dim, data })
    }

    /// Scores of texts for images: `exp(logit_scale) · cos`, and their softmax.
    pub fn classify(&self, images: &Embeddings, texts: &Embeddings) -> Result<ZeroShot> {
        let scale = self
            .logit_scale
            .context("a single-tower checkpoint has no logit_scale")?;
        ensure!(!texts.is_empty(), "no labels");
        let mut logits = images.cosine(texts)?;
        logits.iter_mut().flatten().for_each(|v| *v *= scale);
        let probs = logits.iter().map(|r| softmax(r)).collect();
        Ok(ZeroShot { logits, probs })
    }

    /// Classify images among `labels`, each put for `{}` in `template`
    /// (`"{}"` for complete captions).
    pub fn zero_shot<S: AsRef<str>>(
        &mut self,
        images: &[DynamicImage],
        labels: &[S],
        template: &str,
    ) -> Result<ZeroShot> {
        ensure!(template.contains("{}"), "template {template:?} has no {{}}");
        let texts: Vec<String> = labels
            .iter()
            .map(|l| template.replace("{}", l.as_ref()))
            .collect();
        let t = self.encode_texts(&texts)?;
        let i = self.encode_images(images)?;
        self.classify(&i, &t)
    }
}

/// Append the first `n` of the `batch` rows a graph returned.
fn take_rows(
    out: &mut Vec<f32>,
    y: Vec<Vec<f32>>,
    n: usize,
    batch: usize,
    dim: usize,
) -> Result<()> {
    let y = y.first().context("the graph returned nothing")?;
    ensure!(
        y.len() == batch * dim,
        "the graph returned {} values, expected {batch} x {dim}",
        y.len()
    );
    out.extend_from_slice(&y[..n * dim]);
    Ok(())
}

fn softmax(x: &[f32]) -> Vec<f32> {
    let top = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = x.iter().map(|v| (v - top).exp()).collect();
    let sum: f32 = e.iter().sum();
    e.iter().map(|v| v / sum).collect()
}
