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

//! From prompts, and reference pictures, to pictures.
//!
//! The vision tower, the text encoder, the transformer and the autoencoder are loaded one after
//! another, each freed before the next.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context as _, Result, bail, ensure};
use rlx_runtime::Device;
use rlx_z_image::Generator;
use rlx_z_image::config::{Fields, read_json};
use serde_json::Value;

use crate::config::{PATCH, Schedule, TAPS};
use crate::picture::{PIXELS, Picture};
use crate::prompt::PromptTokenizer;
use crate::text::{States, TextEncoder};
use crate::transformer::{Context, References, Transformer};
use crate::vae::{Vae, to_tokens};
use crate::vision::{CELL, Features, Vision};

/// A LoRA file and how much of it to add: 1 is as trained.
#[derive(Clone, Debug)]
pub struct LoraFile {
    pub path: PathBuf,
    pub strength: f32,
}

/// Where the parts of the model are. Each is a directory in the diffusers layout or a single
/// file.
#[derive(Clone, Debug)]
pub struct Files {
    pub transformer: PathBuf,
    pub text_encoder: PathBuf,
    /// The vision tower, only read for reference pictures: the text encoder's file or directory,
    /// or the GGUF ("mmproj") that goes with a GGUF one.
    pub vision: Option<PathBuf>,
    pub vae: PathBuf,
    /// Without it, the vocabulary of a GGUF text encoder is used.
    pub tokenizer: Option<PathBuf>,
    pub loras: Vec<LoraFile>,
    pub schedule: Schedule,
    /// The transformer gets the states of the text encoder after each of these layers.
    pub taps: Vec<usize>,
}

impl Files {
    /// The parts of a repository in the diffusers layout.
    pub fn in_dir(dir: &Path) -> Result<Self> {
        let index = read_json(&dir.join("model_index.json"))?;
        let scheduler = read_json(&dir.join("scheduler/scheduler_config.json"))?;
        let f = Fields(&index);
        f.only("_class_name", &Value::from("Krea2Pipeline"))?;
        f.only("patch_size", &Value::from(PATCH))?;
        let taps = match f.get("text_encoder_select_layers") {
            Some(_) => f.list("text_encoder_select_layers")?,
            None => TAPS.to_vec(),
        };
        Ok(Self {
            transformer: dir.join("transformer"),
            text_encoder: dir.join("text_encoder"),
            vision: Some(dir.join("text_encoder")),
            vae: dir.join("vae"),
            tokenizer: Some(dir.join("tokenizer")),
            loras: Vec::new(),
            schedule: Schedule::from_json(&scheduler, &index)?,
            taps,
        })
    }

    /// The schedule for a transformer without a repository: that of Turbo if its name says so.
    pub fn schedule_for(transformer: &Path) -> Schedule {
        let name = transformer.file_name().unwrap_or_default();
        match name.to_string_lossy().to_lowercase().contains("turbo") {
            true => Schedule::turbo(),
            false => Schedule::raw(),
        }
    }
}

/// What to draw.
#[derive(Clone, Debug, Default)]
pub struct Request {
    pub prompts: Vec<String>,
    /// One picture of each prompt per seed; without any, seed 0.
    pub seeds: Vec<u64>,
    /// Height and width; without, 1024 x 1024.
    pub size: Option<[usize; 2]>,
    /// Without, as many as the model is made for.
    pub steps: Option<usize>,
    /// Krea's guidance scale: 0 is off, and it is one less than that of other models. Without,
    /// what the model is made for.
    pub guidance: Option<f32>,
    /// What the picture should not show. Needs guidance.
    pub negative_prompt: Option<String>,
    /// Pictures to refer to, for a transformer with a LoRA that is trained for them.
    pub references: Vec<Picture>,
    /// Hold matrices stored in f32 or f16 in bf16.
    pub floats_as_bf16: bool,
}

/// Denoise `latents` (`[tokens, channels]` of a picture of `[height, width]` tokens) along
/// `sigmas`, which end in 0. With `negative`, the prediction moves away from it by `guidance`.
#[allow(clippy::too_many_arguments)]
pub fn denoise(
    model: &mut Transformer,
    mut latents: Vec<f32>,
    image: [usize; 2],
    sigmas: &[f32],
    references: &References,
    prompt: &Context,
    negative: Option<(&Context, f32)>,
    mut step: impl FnMut(usize),
) -> Result<Vec<f32>> {
    for (i, pair) in sigmas.windows(2).enumerate() {
        // As published: the time through the scheduler's timestep, in f32.
        let t = pair[0] * 1000.0 / 1000.0;
        let mut v = model.predict(&latents, image, t, references, prompt)?;
        if let Some((negative, guidance)) = negative {
            let other = model.predict(&latents, image, t, references, negative)?;
            for (p, n) in v.iter_mut().zip(&other) {
                *p += guidance * (*p - n);
            }
        }
        for (x, v) in latents.iter_mut().zip(&v) {
            *x += (pair[1] - pair[0]) * v;
        }
        ensure!(
            latents.iter().all(|v| v.is_finite()),
            "step {} gave numbers that are not finite",
            i + 1
        );
        step(i + 1);
    }
    Ok(latents)
}

/// A request with everything filled in and checked.
struct Plan<'a> {
    seeds: Vec<u64>,
    /// Height and width in tokens.
    image: [usize; 2],
    steps: usize,
    guidance: f32,
    /// All prompts, the negative one last.
    texts: Vec<&'a str>,
}

/// The model's files and the device it runs on.
pub struct Krea2 {
    files: Files,
    tokenizer: PromptTokenizer,
    device: Device,
}

impl Krea2 {
    /// Read the tokenizer; weights are read by [`Self::generate`].
    pub fn open(files: Files, device: Device) -> Result<Self> {
        let gguf = files
            .text_encoder
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
        let tokenizer = match &files.tokenizer {
            Some(path) => path,
            None if gguf => &files.text_encoder,
            None => bail!("no tokenizer given, and the text encoder is not a GGUF"),
        };
        Ok(Self {
            tokenizer: PromptTokenizer::open(tokenizer)?,
            files,
            device,
        })
    }

    /// Draw the pictures: for each prompt, one per seed. `log` gets a line for each stage.
    pub fn generate(&self, r: &Request, log: &mut dyn FnMut(&str)) -> Result<Vec<Picture>> {
        let mut out = Vec::new();
        self.generate_each(r, log, &mut |_, picture| {
            out.push(picture);
            Ok(())
        })?;
        Ok(out)
    }

    fn plan<'a>(&self, r: &'a Request) -> Result<Plan<'a>> {
        ensure!(!r.prompts.is_empty(), "no prompt");
        let schedule = &self.files.schedule;
        let steps = r.steps.unwrap_or(schedule.default_steps());
        ensure!(
            (1..=1000).contains(&steps),
            "{steps} steps, expected 1 to 1000"
        );
        let guidance = r.guidance.unwrap_or(schedule.default_guidance());
        ensure!(
            guidance.is_finite() && guidance >= 0.0,
            "guidance {guidance}, expected 0 (off) or more"
        );
        ensure!(
            r.negative_prompt.is_none() || guidance > 0.0,
            "a negative prompt has no effect without a guidance above 0"
        );
        let [height, width] = r.size.unwrap_or([1024; 2]);
        ensure!(
            height > 0
                && width > 0
                && height.is_multiple_of(PIXELS)
                && width.is_multiple_of(PIXELS)
                && height.max(width) <= 1 << 14,
            "{width}x{height} pixels: width and height must be positive multiples of {PIXELS}, \
             at most 16384"
        );
        r.references.iter().try_for_each(Picture::check)?;
        let mut texts: Vec<&str> = r.prompts.iter().map(String::as_str).collect();
        if guidance > 0.0 {
            texts.push(r.negative_prompt.as_deref().unwrap_or(""));
        }
        Ok(Plan {
            seeds: match r.seeds.is_empty() {
                true => vec![0],
                false => r.seeds.clone(),
            },
            image: [height / PIXELS, width / PIXELS],
            steps,
            guidance,
            texts,
        })
    }

    /// As [`Self::generate`], but each picture goes to `each`, with its number from 0, before
    /// the next one is decoded, so that only one is in memory. An error of `each` ends the run.
    pub fn generate_each(
        &self,
        r: &Request,
        log: &mut dyn FnMut(&str),
        each: &mut dyn FnMut(usize, Picture) -> Result<()>,
    ) -> Result<()> {
        let plan = self.plan(r)?;
        log(&format!(
            "{} steps, guidance {}, the noise levels of {}",
            plan.steps,
            plan.guidance,
            self.files.schedule.name()
        ));

        // Open the transformer and the autoencoder first: a wrong file then fails before the long
        // work.
        let mut model = Transformer::open(&self.files.transformer, self.device)?;
        model.floats_as_bf16(r.floats_as_bf16);
        for lora in &self.files.loras {
            model.add_lora(&lora.path, lora.strength)?;
        }
        let channels = model.config().latent_channels();
        let vae = Vae::open(&self.files.vae, self.device)?;
        ensure!(
            vae.channels() == channels,
            "the autoencoder has {} latent channels, the transformer {channels}",
            vae.channels()
        );
        let references = self.references(r, &vae, log)?;
        drop(vae);

        let states = self.encode(r, &plan.texts, model.config(), log)?;
        let start = Instant::now();
        let mut prompts = model.contexts(&states)?;
        drop(states);
        model.prepare(plan.image, &references, &prompts)?;
        for line in model.unused()? {
            log(&format!("not used: {line}"));
        }
        log(&format!(
            "loaded the transformer in {:.1} s",
            start.elapsed().as_secs_f32()
        ));
        let negative = match plan.guidance > 0.0 {
            true => prompts.pop(),
            false => None,
        };
        let steps = plan.steps;
        let sigmas = (self.files.schedule).sigmas(steps, plan.image[0] * plan.image[1]);
        let mut done = Vec::new();
        for prompt in &prompts {
            for &seed in &plan.seeds {
                let mut start = Instant::now();
                let step = |i: usize| {
                    let time = start.elapsed().as_secs_f32();
                    log(&format!("step {i} of {steps}: {time:.1} s"));
                    start = Instant::now();
                };
                done.push(denoise(
                    &mut model,
                    noise(seed, channels, plan.image)?,
                    plan.image,
                    &sigmas,
                    &references,
                    prompt,
                    negative.as_ref().map(|n| (n, plan.guidance)),
                    step,
                )?);
            }
        }
        drop((model, prompts, negative));

        let vae = Vae::open(&self.files.vae, self.device)?;
        let count = done.len();
        for (i, tokens) in done.into_iter().enumerate() {
            let start = Instant::now();
            let picture = Picture::from_planes(&vae.decode(&tokens, plan.image)?);
            let time = start.elapsed().as_secs_f32();
            log(&format!("decoded {} of {count}: {time:.1} s", i + 1));
            each(i, picture)?;
        }
        Ok(())
    }

    /// The references as the transformer gets them.
    fn references(&self, r: &Request, vae: &Vae, log: &mut dyn FnMut(&str)) -> Result<References> {
        let mut out = References::default();
        if r.references.is_empty() {
            return Ok(out);
        }
        let start = Instant::now();
        for p in &r.references {
            let (tokens, size) = vae.encode(&p.for_autoencoder())?;
            out.tokens.extend(tokens);
            out.sizes.push(size);
        }
        log(&format!(
            "encoded the references in {:.1} s",
            start.elapsed().as_secs_f32()
        ));
        Ok(out)
    }

    /// The states of the text encoder for prompts about the references of a request.
    fn encode(
        &self,
        r: &Request,
        texts: &[&str],
        cfg: &crate::TransformerConfig,
        log: &mut dyn FnMut(&str),
    ) -> Result<Vec<States>> {
        let start = Instant::now();
        let taps = &self.files.taps;
        let mut encoder = TextEncoder::open(&self.files.text_encoder, taps, self.device)?;
        encoder.floats_as_bf16(r.floats_as_bf16);
        let dim = encoder.config().hidden_size;
        ensure!(
            dim == cfg.text_dim && taps.len() == cfg.text_taps,
            "the text encoder gives {} states of {dim} values per token, the transformer takes \
             {} of {}",
            taps.len(),
            cfg.text_taps,
            cfg.text_dim
        );
        let mut sizes = Vec::with_capacity(r.references.len());
        let mut features = Features::default();
        if !r.references.is_empty() {
            let vision = self.files.vision.as_deref();
            let vision =
                vision.context("references need the vision tower of the text encoder (mmproj)")?;
            let vision = Vision::open(vision, self.device)?;
            ensure!(
                vision.config().out_dim == dim,
                "the vision tower gives {} values per token, the text encoder takes {dim}",
                vision.config().out_dim
            );
            let seen: Vec<_> = r.references.iter().map(Picture::for_vision).collect();
            sizes.extend(seen.iter().map(|p| p.size.map(|n| n / CELL)));
            features = vision.encode(&seen)?;
            for line in vision.unused()? {
                log(&format!("not used: {line}"));
            }
        }
        let mut prompts = Vec::with_capacity(texts.len());
        for (i, text) in texts.iter().enumerate() {
            let (prompt, cut) = self.tokenizer.encode(text, &sizes)?;
            if cut > 0 {
                log(&format!("prompt {}: the last {cut} tokens are cut", i + 1));
            }
            prompts.push(prompt);
        }
        let mut states = encoder.encode(&prompts, &features)?;
        for line in encoder.unused()? {
            log(&format!("not used: {line}"));
        }
        let prefix = self.tokenizer.prefix_len();
        for s in &mut states {
            s.values.drain(..prefix * taps.len() * dim);
            s.len -= prefix;
        }
        log(&format!(
            "encoded the text in {:.1} s",
            start.elapsed().as_secs_f32()
        ));
        Ok(states)
    }
}

/// The noise of a CPU generator of torch, for a picture of `image` tokens.
pub fn noise(seed: u64, channels: usize, image: [usize; 2]) -> Result<Vec<f32>> {
    let n = channels * image[0] * image[1] * PATCH * PATCH;
    to_tokens(&Generator::new(seed).randn(n), channels, image)
}
