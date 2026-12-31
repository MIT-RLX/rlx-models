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

//! [`MuseRunner`], the text-only [`LmRunner`] for Muse checkpoints (runner
//! [`RUNNER`]), and [`Encoders`], which turn images, video and audio into rows.

use crate::audio::{AudioTower, SAMPLE_RATE};
use crate::builder::{Profile, release};
use crate::media::{Image, Media, clip_patches, image_patches, sample_frames};
use crate::session::{MuseModel, MuseOptions, Prompt};
use crate::source::MuseSource;
use crate::vision::VisionTower;
use anyhow::{Context, Result, bail};
use rlx_runtime::{Device, LmRunner, samplers::argmax_logits};
use std::path::{Path, PathBuf};

pub const RUNNER: &str = "muse";

/// The media encoders of a checkpoint, each built on first use.
pub struct Encoders {
    src: MuseSource,
    device: Device,
    vision: Option<VisionTower>,
    audio: Option<AudioTower>,
    /// Cap on the tokens of one image (the released limit is 4096).
    pub max_image_tokens: Option<usize>,
}

impl Drop for Encoders {
    fn drop(&mut self) {
        release(&self.src, Profile::Encoder);
    }
}

impl Encoders {
    /// `path`: an mmproj GGUF or an HF checkpoint directory.
    pub fn open(path: impl AsRef<Path>, device: Device) -> Result<Self> {
        Ok(Self {
            src: MuseSource::open(path)?,
            device,
            vision: None,
            audio: None,
            max_image_tokens: None,
        })
    }

    /// The `mmproj*.gguf` beside `weights`, or `weights` itself when it is an
    /// HF directory.
    pub fn find(weights: &Path) -> Result<PathBuf> {
        let dir = if weights.is_dir() {
            if weights.join("config.json").is_file() {
                return Ok(weights.to_path_buf());
            }
            weights
        } else {
            weights
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."))
        };
        let mut v: Vec<PathBuf> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                n.starts_with("mmproj") && n.ends_with(".gguf")
            })
            .collect();
        v.sort();
        v.into_iter()
            .next()
            .with_context(|| format!("muse: no mmproj-*.gguf in {}; pass one", dir.display()))
    }

    fn vision(&mut self) -> Result<(&mut VisionTower, &MuseSource)> {
        if self.vision.is_none() {
            self.vision = Some(VisionTower::new(&self.src, self.device)?);
        }
        Ok((self.vision.as_mut().unwrap(), &self.src))
    }

    pub fn image(&mut self, img: &Image) -> Result<Media> {
        let cap = self.max_image_tokens;
        let (tower, src) = self.vision()?;
        let cfg = &tower.cfg;
        let cell = cfg.cell(false);
        let p = image_patches(img, cfg.patch, cell, cap.unwrap_or(cfg.max_image_tokens))?;
        let tokens = p.gh * p.gw / (cfg.merge * cfg.merge);
        Ok(Media::Image {
            tokens,
            rows: tower.encode(src, &p, false)?,
        })
    }

    /// A clip of `total` frames at `fps`; `frame(i)` decodes the sampled ones.
    pub fn video(
        &mut self,
        total: usize,
        fps: f64,
        mut frame: impl FnMut(usize) -> Result<Image>,
    ) -> Result<Media> {
        let (tower, src) = self.vision()?;
        let cfg = &tower.cfg;
        let frames = sample_frames(total, fps, cfg.fps, cfg.max_frames)
            .into_iter()
            .map(|i| Ok((frame(i)?, i as f64 / fps)))
            .collect::<Result<Vec<_>>>()?;
        let clip = clip_patches(&frames, cfg.patch, cfg.cell(true), cfg.max_frame_tokens)?;
        let side = cfg.merge * cfg.video_pool;
        let tokens = clip.pairs[0].gh * clip.pairs[0].gw / (side * side);
        let mut rows = Vec::new();
        for p in &clip.pairs {
            rows.extend(tower.encode(src, p, true)?);
        }
        Ok(Media::Video {
            tokens,
            seconds: clip.seconds,
            rows,
        })
    }

    /// Mono samples at `rate` Hz.
    pub fn audio(&mut self, pcm: &[f32], rate: usize) -> Result<Media> {
        if self.audio.is_none() {
            self.audio = Some(AudioTower::new(&self.src, self.device)?);
        }
        let tower = self.audio.as_mut().unwrap();
        let pcm = rlx_core::audio::resample_sinc(pcm, rate, SAMPLE_RATE);
        Ok(Media::Audio {
            tokens: pcm.len().div_ceil(tower.cfg.samples_per_token()),
            rows: tower.encode(&pcm)?,
        })
    }
}

/// Text-only [`LmRunner`] with prefix reuse.
pub struct MuseRunner {
    model: MuseModel,
    /// Tokens the cached state holds, in order.
    history: Vec<u32>,
    /// Logits after the last token of `history`.
    last: Vec<f32>,
}

impl MuseRunner {
    pub fn open(path: impl AsRef<Path>, opts: MuseOptions) -> Result<Self> {
        Ok(Self {
            model: MuseModel::open(path, opts)?,
            history: Vec::new(),
            last: Vec::new(),
        })
    }

    pub fn model(&self) -> &MuseModel {
        &self.model
    }

    fn sync(&mut self, prompt: &[u32]) -> Result<Vec<f32>> {
        if prompt.is_empty() {
            bail!("muse: empty prompt");
        }
        if prompt != self.history {
            let mut keep = prompt
                .iter()
                .zip(&self.history)
                .take_while(|(a, b)| a == b)
                .count()
                // At least one token must run to have logits.
                .min(prompt.len() - 1);
            if keep < self.history.len() && self.model.truncate(keep).is_err() {
                self.model.reset();
                keep = 0;
            }
            self.history.truncate(keep);
            // Not in the state until the run below succeeds.
            let logits = self.model.step(&Prompt::from(&prompt[keep..]), false);
            if logits.is_err() {
                self.model.reset();
                self.history.clear();
                self.last.clear();
            }
            self.last = logits?.logits;
            self.history = prompt.to_vec();
        }
        Ok(self.last.clone())
    }

    fn push(&mut self, token: u32) -> Result<Vec<f32>> {
        self.last = self.model.feed(&[token])?;
        self.history.push(token);
        Ok(self.last.clone())
    }
}

impl LmRunner for MuseRunner {
    fn family(&self) -> &'static str {
        RUNNER
    }

    fn vocab_size(&self) -> usize {
        self.model.cfg.vocab
    }

    fn predict_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
        self.sync(prompt_ids)
    }

    fn generate(
        &mut self,
        prompt_ids: &[u32],
        n_new: usize,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        let mut logits = self.sync(prompt_ids)?;
        let mut out = Vec::with_capacity(n_new);
        for i in 0..n_new {
            let next = argmax_logits(&logits);
            out.push(next);
            if !on_token(next) || i + 1 == n_new {
                break;
            }
            logits = self.push(next)?;
        }
        Ok(out)
    }

    fn prefill_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
        self.sync(prompt_ids)
    }

    fn decode_logits(&mut self, token: u32) -> Result<Vec<f32>> {
        self.push(token)
    }
}

/// Options from the generic registry's build options.
pub fn options(opts: &rlx_core::lm_registry::LmBuildOptions) -> MuseOptions {
    let mut o = MuseOptions::new(opts.device_or_auto());
    if let Some(n) = opts.max_seq {
        o.context = n;
    }
    o
}

/// Make [`RUNNER`] constructible through `rlx_core::lm_registry` (for crates
/// that do not go through the `rlx-models` facade).
pub fn register() {
    use rlx_core::lm_registry::{LmRunnerRegistration, register_lm_runner};
    register_lm_runner(
        LmRunnerRegistration::new(RUNNER, |path, opts| {
            Ok(Box::new(MuseRunner::open(path, options(opts))?))
        })
        .mmproj_note(
            "images, video and audio run through rlx-muse (`Encoders`), not the text runner",
        ),
    );
}
