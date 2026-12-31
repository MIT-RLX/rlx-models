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

//! Text to image and image to image.
//!
//! The text encoder, the transformer and the autoencoder are loaded one after another, each
//! freed before the next.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use rlx_core::image_preprocess::{Filter, pil13_resize_rgb8_exact};
use rlx_runtime::Device;

use crate::config::{PATCH, Shift, TransformerConfig};
use crate::prompt::PromptTokenizer;
use crate::rng::Generator;
use crate::text_encoder::{Caption, TextEncoder};
use crate::transformer::Transformer;
use crate::vae::{self, SCALE, Vae};

/// Sizes of a picture are multiples of this.
pub const PIXELS: usize = SCALE * PATCH;

/// Where the parts of the model are. Each is a directory in the diffusers layout or a single
/// file.
#[derive(Clone, Debug)]
pub struct Files {
    pub transformer: PathBuf,
    pub text_encoder: PathBuf,
    pub vae: PathBuf,
    /// Without it, the vocabulary of a GGUF text encoder is used.
    pub tokenizer: Option<PathBuf>,
    /// Without it, the schedule of Z-Image-Turbo is used.
    pub scheduler: Option<PathBuf>,
}

impl Files {
    /// The parts of a repository in the diffusers layout.
    pub fn in_dir(dir: &Path) -> Self {
        let scheduler = dir.join("scheduler/scheduler_config.json");
        Self {
            transformer: dir.join("transformer"),
            text_encoder: dir.join("text_encoder"),
            vae: dir.join("vae"),
            tokenizer: Some(dir.join("tokenizer")),
            scheduler: scheduler.is_file().then_some(scheduler),
        }
    }
}

/// An RGB picture, 8 bits per channel.
#[derive(Clone, Debug, PartialEq)]
pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// What to draw.
#[derive(Clone, Debug)]
pub struct Request {
    pub prompts: Vec<String>,
    /// One picture of each prompt per seed.
    pub seeds: Vec<u64>,
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    pub guidance: Guidance,
    /// What the picture should not show. Needs a guidance scale above 0.
    pub negative_prompt: Option<String>,
    /// Start from this picture, resized to `width` and `height`, with this much of it redrawn
    /// (0 to 1).
    pub image: Option<(Picture, f64)>,
    /// Hold matrices stored in f32 or f16 in bf16.
    pub floats_as_bf16: bool,
}

impl Default for Request {
    fn default() -> Self {
        Self {
            prompts: Vec::new(),
            seeds: vec![0],
            width: 1024,
            height: 1024,
            steps: 8,
            guidance: Guidance::default(),
            negative_prompt: None,
            image: None,
            floats_as_bf16: false,
        }
    }
}

/// Classifier-free guidance. Z-Image-Turbo is made to run without, which is the default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Guidance {
    /// 0 is off.
    pub scale: f32,
    /// Limit the norm of the guided prediction to this multiple of the unguided one.
    pub normalization: Option<f32>,
    /// Guide only while the time (0 for noise, 1 for the picture) is at most this.
    pub truncation: f32,
}

impl Default for Guidance {
    fn default() -> Self {
        Self {
            scale: 0.0,
            normalization: None,
            truncation: 1.0,
        }
    }
}

/// Denoise `latents` (`[channels, h, w]`) along `sigmas`, which end in 0. `negative` is needed
/// for guidance.
pub fn denoise(
    model: &mut Transformer,
    mut latents: Vec<f32>,
    size: [usize; 2],
    sigmas: &[f32],
    caption: &Caption,
    negative: Option<&Caption>,
    guidance: &Guidance,
    mut step: impl FnMut(usize),
) -> Result<Vec<f32>> {
    for (i, pair) in sigmas.windows(2).enumerate() {
        // As published: the time through the scheduler's timestep, in f32.
        let t = (1000.0 - pair[0] * 1000.0) / 1000.0;
        let mut v = model.predict(&latents, size, t, caption)?;
        if guidance.scale > 0.0 && t <= guidance.truncation {
            let negative = negative.context("guidance needs a negative caption")?;
            let neg = model.predict(&latents, size, t, negative)?;
            let norm = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
            let limit = guidance.normalization.map(|n| norm(&v) * f64::from(n));
            for (p, n) in v.iter_mut().zip(&neg) {
                *p += guidance.scale * (*p - n);
            }
            let now = norm(&v);
            if let Some(limit) = limit.filter(|&l| l > 0.0 && now > l) {
                let k = (limit / now) as f32;
                v.iter_mut().for_each(|x| *x *= k);
            }
        }
        for (x, v) in latents.iter_mut().zip(&v) {
            *x += (pair[1] - pair[0]) * -v;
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

/// Pixels to the autoencoder's range, `[3, h, w]`, after resizing.
pub fn picture_to_rgb(picture: &Picture, width: usize, height: usize) -> Result<Vec<f32>> {
    let (w, h) = (picture.width, picture.height);
    ensure!(
        w > 0
            && h > 0
            && w.checked_mul(h).and_then(|n| n.checked_mul(3)) == Some(picture.rgb.len()),
        "a picture of {w}x{h} in {} bytes",
        picture.rgb.len()
    );
    let resized;
    let rgb = if (w, h) == (width, height) {
        &picture.rgb
    } else {
        resized = pil13_resize_rgb8_exact(&picture.rgb, w, h, width, height, Filter::Lanczos);
        &resized
    };
    let channel = |c| rgb.iter().skip(c).step_by(3);
    Ok((0..3)
        .flat_map(channel)
        .map(|&v| f32::from(v) / 255.0 * 2.0 - 1.0)
        .collect())
}

/// The model's files and the device it runs on.
pub struct ZImage {
    files: Files,
    shift: Shift,
    tokenizer: PromptTokenizer,
    device: Device,
}

impl ZImage {
    /// Read the settings and the tokenizer; weights are read by [`Self::generate`].
    pub fn open(files: Files, device: Device) -> Result<Self> {
        let shift = match &files.scheduler {
            Some(path) => Shift::from_file(path)?,
            None => Shift::default(),
        };
        let gguf = files
            .text_encoder
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
        let tokenizer = match &files.tokenizer {
            Some(path) => path,
            None if gguf => &files.text_encoder,
            None => anyhow::bail!("no tokenizer given, and the text encoder is not a GGUF"),
        };
        Ok(Self {
            shift,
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

    /// As [`Self::generate`], but each picture goes to `each`, with its number from 0, before
    /// the next one is decoded, so that only one is in memory. An error of `each` ends the run.
    pub fn generate_each(
        &self,
        r: &Request,
        log: &mut dyn FnMut(&str),
        each: &mut dyn FnMut(usize, Picture) -> Result<()>,
    ) -> Result<()> {
        ensure!(!r.prompts.is_empty(), "no prompt");
        ensure!(!r.seeds.is_empty(), "no seed");
        ensure!(
            (1..=1000).contains(&r.steps),
            "{} steps, expected 1 to 1000",
            r.steps
        );
        ensure!(
            r.width > 0
                && r.height > 0
                && r.width.is_multiple_of(PIXELS)
                && r.height.is_multiple_of(PIXELS),
            "{}x{} pixels: width and height must be positive multiples of {PIXELS}",
            r.width,
            r.height
        );
        let g = &r.guidance;
        ensure!(
            g.scale.is_finite()
                && g.scale >= 0.0
                && g.truncation.is_finite()
                && g.truncation >= 0.0
                && g.normalization.is_none_or(|n| n.is_finite() && n >= 0.0),
            "guidance settings must be finite and not negative"
        );
        ensure!(
            r.negative_prompt.is_none() || g.scale > 0.0,
            "a negative prompt has no effect without guidance (which Z-Image-Turbo is not made for)"
        );
        let size = [r.height / SCALE, r.width / SCALE];
        let mut skip = 0;
        if let Some((_, strength)) = &r.image {
            ensure!(
                (0.0..=1.0).contains(strength),
                "strength {strength}, expected 0 to 1"
            );
            let steps = r.steps as f64;
            skip = (steps - (steps * strength).min(steps)) as usize;
            ensure!(
                skip < r.steps,
                "strength {strength} leaves none of {} steps",
                r.steps
            );
        }

        let start = Instant::now();
        let mut texts: Vec<&str> = r.prompts.iter().map(String::as_str).collect();
        if g.scale > 0.0 {
            texts.push(r.negative_prompt.as_deref().unwrap_or(""));
        }
        let mut ids = Vec::with_capacity(texts.len());
        for text in texts {
            let (tokens, cut) = self.tokenizer.encode(text)?;
            if cut > 0 {
                log(&format!("the last {cut} tokens of a prompt were cut off"));
            }
            ids.push(tokens);
        }
        // Open the transformer and the autoencoder first: a wrong file or size then fails before
        // the long work.
        let mut model = Transformer::open(&self.files.transformer, None, self.device)?;
        model.floats_as_bf16(r.floats_as_bf16);
        let cfg = model.config().clone();
        for tokens in &ids {
            Transformer::check(&cfg, size, tokens.len())?;
        }
        let image = {
            let vae = Vae::open(&self.files.vae, None, self.device)?;
            self.fits(&vae, &cfg)?;
            for line in vae.unused() {
                log(&format!("not used: {line}"));
            }
            match &r.image {
                Some((picture, _)) => {
                    let rgb = picture_to_rgb(picture, r.width, r.height)?;
                    let moments = vae.encode(&rgb, [r.height, r.width])?;
                    Some((vae.config().clone(), moments))
                }
                None => None,
            }
        };
        let (mut captions, dim) = {
            let mut encoder = TextEncoder::open(&self.files.text_encoder, None, self.device)?;
            encoder.floats_as_bf16(r.floats_as_bf16);
            let captions = encoder.encode(&ids)?;
            for line in encoder.unused()? {
                log(&format!("not used: {line}"));
            }
            (captions, encoder.config().hidden_size)
        };
        ensure!(
            dim == cfg.cap_feat_dim,
            "the text encoder gives {dim} values per token, the transformer takes {}",
            cfg.cap_feat_dim
        );
        let negative = if g.scale > 0.0 { captions.pop() } else { None };
        log(&format!(
            "encoded the text in {:.1} s",
            start.elapsed().as_secs_f32()
        ));

        let sigmas = self
            .shift
            .sigmas(r.steps, size[0] / PATCH * (size[1] / PATCH));
        let sigmas = &sigmas[skip..];
        // The latent image a seed starts from.
        let first = |seed: u64| -> Vec<f32> {
            let mut rng = Generator::new(seed);
            let n = cfg.in_channels * size[0] * size[1];
            let Some((vae, moments)) = &image else {
                return rng.randn(n);
            };
            let image = vae::sample(vae, moments, &mut rng);
            let noise = rng.randn(n);
            let both = image.iter().zip(noise);
            both.map(|(x, e)| sigmas[0] * e + (1.0 - sigmas[0]) * x)
                .collect()
        };

        let start = Instant::now();
        let mut lens: Vec<usize> = captions.iter().map(|c| c.len).collect();
        lens.extend(negative.iter().map(|c| c.len));
        model.prepare(size, &lens)?;
        for line in model.unused()? {
            log(&format!("not used: {line}"));
        }
        log(&format!(
            "loaded the transformer in {:.1} s",
            start.elapsed().as_secs_f32()
        ));
        let mut done = Vec::new();
        for caption in &captions {
            for &seed in &r.seeds {
                let mut start = Instant::now();
                let step = |i: usize| {
                    let time = start.elapsed().as_secs_f32();
                    log(&format!("step {i} of {}: {time:.1} s", sigmas.len() - 1));
                    start = Instant::now();
                };
                let (z, neg) = (first(seed), negative.as_ref());
                done.push(denoise(&mut model, z, size, sigmas, caption, neg, g, step)?);
            }
        }
        drop(model);

        let mut start = Instant::now();
        let vae = Vae::open(&self.files.vae, None, self.device)?;
        let (mut i, n) = (0, done.len());
        vae.decode_each(done, size, |rgb| {
            let picture = Picture {
                width: r.width,
                height: r.height,
                rgb: rlx_flux1::vae::rgb_to_u8(&rgb, r.height, r.width),
            };
            drop(rgb);
            let time = start.elapsed().as_secs_f32();
            log(&format!("decoded {} of {n}: {time:.1} s", i + 1));
            each(i, picture)?;
            i += 1;
            start = Instant::now();
            Ok(())
        })
    }

    fn fits(&self, vae: &Vae, cfg: &TransformerConfig) -> Result<()> {
        let have = vae.config().latent_channels;
        ensure!(
            have == cfg.in_channels,
            "the autoencoder has {have} latent channels, the transformer {}",
            cfg.in_channels
        );
        Ok(())
    }
}
