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

//! Z-Image-Turbo text-to-image generation (6B diffusion transformer, 8 steps) on RLX.
//! From prompts, and pictures to edit, to pictures.
//!
//! The vision tower, the text encoder, the transformer and the autoencoder are loaded one after
//! another, each freed before the next.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use rlx_core::image_preprocess::{Filter, pil13_resize_rgb8_exact};
use rlx_runtime::Device;
use rlx_z_image::Generator;
use rlx_z_image::config::read_json;
use rlx_z_image::text_encoder::{Caption, TextEncoder};

use crate::config::{CHANNELS, SCALE, Schedule};
use crate::prompt::PromptTokenizer;
use crate::transformer::{Part, Prefix, Transformer};
use crate::vae::Vae;
use crate::vision::{MIN_PIXELS, Vision};

/// Sizes of a picture are multiples of this.
pub const PIXELS: usize = 2 * SCALE;

/// Where the parts of the model are. Each is a directory in the diffusers layout or a single
/// file.
#[derive(Clone, Debug)]
pub struct Files {
    pub transformer: PathBuf,
    pub text_encoder: PathBuf,
    /// The vision tower, only read to edit pictures: the text encoder's directory, or the GGUF
    /// ("mmproj") that goes with a GGUF one.
    pub vision: Option<PathBuf>,
    pub vae: PathBuf,
    /// Without it, the vocabulary of a GGUF text encoder is used.
    pub tokenizer: Option<PathBuf>,
    /// The noise levels; see [`Files::schedule_of`].
    pub schedule: Schedule,
}

impl Files {
    /// The parts of a repository in the diffusers layout.
    pub fn in_dir(dir: &Path) -> Self {
        Self {
            transformer: dir.join("transformer"),
            text_encoder: dir.join("text_encoder"),
            vision: Some(dir.join("text_encoder")),
            vae: dir.join("vae"),
            tokenizer: Some(dir.join("processor")),
            schedule: Self::schedule_of(dir).unwrap_or_else(|_| Schedule::base()),
        }
    }

    /// The schedule in a repository in the diffusers layout.
    pub fn schedule_of(dir: &Path) -> Result<Schedule> {
        let scheduler = read_json(&dir.join("scheduler/scheduler_config.json"))?;
        let index = dir.join("model_index.json");
        let index = index.is_file().then(|| read_json(&index)).transpose()?;
        Schedule::from_json(&scheduler, index.as_ref())
    }

    /// The schedule for a transformer without a repository: that of Turbo if its name says so.
    pub fn schedule_for(transformer: &Path) -> Schedule {
        let name = transformer.file_name().unwrap_or_default();
        match name.to_string_lossy().to_lowercase().contains("turbo") {
            true => Schedule::turbo(),
            false => Schedule::base(),
        }
    }
}

/// A picture with opacity, 8 bits per channel.
#[derive(Clone, Debug, PartialEq)]
pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
}

/// What to draw.
#[derive(Clone, Debug)]
pub struct Request {
    pub prompts: Vec<String>,
    /// One picture of each prompt per seed.
    pub seeds: Vec<u64>,
    /// Without, 1024 x 1024, or the shape of the last of `images` with `image_size` squared
    /// pixels.
    pub size: Option<[usize; 2]>,
    /// Without, as many as the model is made for.
    pub steps: Option<usize>,
    /// Classifier-free guidance: 1 is off, which is the default and what the models are made for.
    pub guidance: f32,
    /// What the picture should not show. Needs a guidance above 1.
    pub negative_prompt: Option<String>,
    /// Pictures the prompts are about.
    pub images: Vec<Picture>,
    /// The model sees each of them with this many pixels, squared.
    pub image_size: usize,
    /// Hold matrices stored in f32 or f16 in bf16.
    pub floats_as_bf16: bool,
}

impl Default for Request {
    fn default() -> Self {
        Self {
            prompts: Vec::new(),
            seeds: vec![0],
            size: None,
            steps: None,
            guidance: 1.0,
            negative_prompt: None,
            images: Vec::new(),
            image_size: 1024,
            floats_as_bf16: false,
        }
    }
}

/// Denoise `latents` (`[tokens, channels]` of `[height, width]` latent pixels) along `sigmas`,
/// which end in 0. With `negative`, the prediction moves away from it by `guidance`.
pub fn denoise(
    model: &mut Transformer,
    mut latents: Vec<f32>,
    image: [usize; 2],
    sigmas: &[f32],
    prefix: &Prefix,
    negative: Option<(&Prefix, f32)>,
    mut step: impl FnMut(usize),
) -> Result<Vec<f32>> {
    for (i, pair) in sigmas.windows(2).enumerate() {
        // As published: the time through the scheduler's timestep, in f32.
        let t = pair[0] * 1000.0 / 1000.0;
        let mut v = model.predict(&latents, image, t, prefix)?;
        if let Some((negative, guidance)) = negative {
            let neg = model.predict(&latents, image, t, negative)?;
            for (p, n) in v.iter_mut().zip(&neg) {
                *p = n + guidance * (*p - n);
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

/// Height and width of about `side` squared pixels in the shape of a picture.
fn shaped_like(p: &Picture, side: usize) -> [usize; 2] {
    let ratio = p.width as f64 / p.height as f64;
    let width = ((side * side) as f64 * ratio).sqrt();
    let round = |v: f64| (v / PIXELS as f64).round_ties_even() as usize * PIXELS;
    [round(width / ratio), round(width)]
}

/// `v` times `k` / 255, rounded, in the integers of Pillow.
fn scale8(v: u8, k: u8) -> u8 {
    let t = u32::from(v) * u32::from(k) + 128;
    (((t >> 8) + t) >> 8) as u8
}

impl Picture {
    fn check(&self) -> Result<()> {
        let (w, h) = (self.width, self.height);
        ensure!(
            w > 0
                && h > 0
                && w.checked_mul(h).and_then(|n| n.checked_mul(CHANNELS)) == Some(self.rgba.len()),
            "a picture of {w}x{h} in {} bytes",
            self.rgba.len()
        );
        Ok(())
    }

    /// Resized as Pillow does it, with the colors weighted by the opacity.
    fn resized(&self, [height, width]: [usize; 2]) -> Self {
        if (self.height, self.width) == (height, width) {
            return self.clone();
        }
        let pixels = || self.rgba.as_chunks::<CHANNELS>().0.iter();
        let colors: Vec<u8> = pixels()
            .flat_map(|&[r, g, b, a]| [scale8(r, a), scale8(g, a), scale8(b, a)])
            .collect();
        let alpha: Vec<u8> = pixels().flat_map(|p| [p[3]; 3]).collect();
        let [colors, alpha] = [colors, alpha].map(|p| {
            pil13_resize_rgb8_exact(&p, self.width, self.height, width, height, Filter::Lanczos)
        });
        let rgba = colors
            .as_chunks::<3>()
            .0
            .iter()
            .zip(alpha.iter().step_by(3))
            .flat_map(|(c, &a)| {
                let full = |v: u8| match a {
                    0 | 255 => v,
                    _ => (255 * u32::from(v) / u32::from(a)).min(255) as u8,
                };
                [full(c[0]), full(c[1]), full(c[2]), a]
            })
            .collect();
        Self {
            width,
            height,
            rgba,
        }
    }

    /// The colors over white, `[3, height, width]` in -1 to 1.
    fn over_white(&self) -> Vec<f32> {
        let pixels = self.rgba.as_chunks::<CHANNELS>().0;
        let one = |p: &[u8; CHANNELS], c: usize| {
            let a = u32::from(p[3]);
            let t = u32::from(p[c]) * a + 255 * (255 - a) + 128;
            to_signed((((t >> 8) + t) >> 8) as u8)
        };
        (0..3)
            .flat_map(|c| pixels.iter().map(move |p| one(p, c)))
            .collect()
    }

    /// All channels, `[4, height, width]` in -1 to 1.
    fn planes(&self) -> Vec<f32> {
        (0..CHANNELS)
            .flat_map(|c| self.rgba.iter().skip(c).step_by(CHANNELS))
            .map(|&v| to_signed(v))
            .collect()
    }

    fn from_planes(planes: &[f32], [height, width]: [usize; 2]) -> Self {
        let n = height * width;
        let one = |v: f32| ((v / 2.0 + 0.5).clamp(0.0, 1.0) * 255.0).round_ties_even() as u8;
        Self {
            width,
            height,
            rgba: (0..n)
                .flat_map(|i| (0..CHANNELS).map(move |c| one(planes[c * n + i])))
                .collect(),
        }
    }
}

fn to_signed(v: u8) -> f32 {
    f32::from(v) / 255.0 * 2.0 - 1.0
}

/// The model's files and the device it runs on.
pub struct QwenImage {
    files: Files,
    tokenizer: PromptTokenizer,
    device: Device,
}

impl QwenImage {
    /// Read the tokenizer; weights are read by [`Self::generate`].
    pub fn open(files: Files, device: Device) -> Result<Self> {
        let gguf = files.text_encoder.extension().is_some_and(|e| e == "gguf");
        let tokenizer = match &files.tokenizer {
            Some(path) => path,
            None if gguf => &files.text_encoder,
            None => anyhow::bail!("no tokenizer given, and the text encoder is not a GGUF"),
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
        let steps = r.steps.unwrap_or(self.files.schedule.default_steps());
        ensure!(
            (1..=1000).contains(&steps),
            "{steps} steps, expected 1 to 1000"
        );
        ensure!(
            r.guidance.is_finite() && r.guidance >= 1.0,
            "guidance {}, expected 1 (off) or more",
            r.guidance
        );
        ensure!(
            r.negative_prompt.is_none() || r.guidance > 1.0,
            "a negative prompt has no effect without a guidance above 1"
        );
        r.images.iter().try_for_each(Picture::check)?;
        let seen: Vec<[usize; 2]> = r
            .images
            .iter()
            .map(|p| shaped_like(p, r.image_size))
            .collect();
        for [h, w] in &seen {
            ensure!(
                h * w >= MIN_PIXELS && *h > 0 && *w > 0,
                "pictures to edit would be seen in {w}x{h} pixels, too small; image_size is {}",
                r.image_size
            );
        }
        let size = r.size.or(seen.last().copied()).unwrap_or([1024; 2]);
        let [height, width] = size;
        ensure!(
            height > 0
                && width > 0
                && height.is_multiple_of(PIXELS)
                && width.is_multiple_of(PIXELS),
            "{width}x{height} pixels: width and height must be positive multiples of {PIXELS}"
        );
        let latent = |[h, w]: [usize; 2]| [h / SCALE, w / SCALE];

        let start = Instant::now();
        let mut texts: Vec<&str> = r.prompts.iter().map(String::as_str).collect();
        if r.guidance > 1.0 {
            texts.push(r.negative_prompt.as_deref().unwrap_or(""));
        }
        let shapes: Vec<[usize; 2]> = seen.iter().copied().map(latent).collect();
        let (mut prompts, mut parts) = (Vec::new(), Vec::new());
        for text in texts {
            let (prompt, runs) = self.tokenizer.encode(text, &shapes)?;
            prompts.push(prompt);
            parts.push(runs);
        }

        // Open the transformer and the autoencoder first: a wrong file then fails before the long
        // work.
        let mut model = Transformer::open(&self.files.transformer, self.device)?;
        model.floats_as_bf16(r.floats_as_bf16);
        let cfg = model.config().clone();
        let mut known = Vec::new();
        {
            let vae = Vae::open(&self.files.vae, self.device)?;
            let have = vae.config().z_dim;
            ensure!(
                have == cfg.in_channels && have == cfg.out_channels,
                "the autoencoder has {have} latent channels, the transformer {}",
                cfg.in_channels
            );
            if !r.images.is_empty() {
                let vision = self.files.vision.as_deref();
                let vision = vision.context(
                    "editing pictures needs the vision tower of the text encoder (mmproj)",
                )?;
                let vision = Vision::open(vision, self.device)?;
                let mut flat = Vec::with_capacity(r.images.len());
                for (picture, &size) in r.images.iter().zip(&seen) {
                    let picture = picture.resized(size);
                    known.extend(vae.encode(&picture.planes(), size)?);
                    flat.push((picture.over_white(), size));
                }
                let pictures = vision.encode(&flat, self.tokenizer.image_token())?;
                for p in &mut prompts {
                    p.pictures = Some(pictures.clone());
                }
                log(&format!(
                    "looked at the pictures in {:.1} s",
                    start.elapsed().as_secs_f32()
                ));
            }
        }

        let start = Instant::now();
        let captions = {
            let mut encoder = TextEncoder::open_vl(&self.files.text_encoder, self.device)?;
            encoder.floats_as_bf16(r.floats_as_bf16);
            let dim = encoder.config().hidden_size;
            ensure!(
                dim == cfg.context_dim,
                "the text encoder gives {dim} values per token, the transformer takes {}",
                cfg.context_dim
            );
            let mut captions = encoder.encode_prompts(&prompts)?;
            for line in encoder.unused()? {
                log(&format!("not used: {line}"));
            }
            let system = self.tokenizer.system_len();
            for c in &mut captions {
                c.states.drain(..system * dim);
                c.len -= system;
            }
            captions
        };
        drop(prompts);
        log(&format!(
            "encoded the text in {:.1} s",
            start.elapsed().as_secs_f32()
        ));

        let start = Instant::now();
        let runs: Vec<(&Caption, &[Part])> = captions
            .iter()
            .zip(parts.iter().map(Vec::as_slice))
            .collect();
        let mut prefixes = model.prefixes(&runs, &known)?;
        drop(captions);
        let image = latent(size);
        model.prepare(image, &prefixes)?;
        for line in model.unused()? {
            log(&format!("not used: {line}"));
        }
        let negative = if r.guidance > 1.0 {
            prefixes.pop()
        } else {
            None
        };
        log(&format!(
            "loaded the transformer in {:.1} s",
            start.elapsed().as_secs_f32()
        ));
        let n = image[0] * image[1];
        let sigmas = self.files.schedule.sigmas(steps, n);
        let mut done = Vec::new();
        for prefix in &prefixes {
            for &seed in &r.seeds {
                let mut start = Instant::now();
                let step = |i: usize| {
                    let time = start.elapsed().as_secs_f32();
                    log(&format!("step {i} of {steps}: {time:.1} s"));
                    start = Instant::now();
                };
                // Drawn channel by channel, used token by token.
                let c = cfg.in_channels;
                let noise = Generator::new(seed).randn(c * n);
                let z = (0..n)
                    .flat_map(|i| noise[i..].iter().step_by(n).copied())
                    .collect();
                let negative = negative.as_ref().map(|p| (p, r.guidance));
                done.push(denoise(
                    &mut model, z, image, &sigmas, prefix, negative, step,
                )?);
            }
        }
        drop((model, prefixes, negative));

        let vae = Vae::open(&self.files.vae, self.device)?;
        let count = done.len();
        for (i, z) in done.into_iter().enumerate() {
            let start = Instant::now();
            let picture = Picture::from_planes(&vae.decode(&z, image)?, size);
            let time = start.elapsed().as_secs_f32();
            log(&format!("decoded {} of {count}: {time:.1} s", i + 1));
            each(i, picture)?;
        }
        for line in vae.unused()? {
            log(&format!("not used: {line}"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_follow_a_picture() {
        let p = |width, height| Picture {
            width,
            height,
            rgba: Vec::new(),
        };
        assert_eq!(shaped_like(&p(500, 500), 1024), [1024, 1024]);
        assert_eq!(shaped_like(&p(1920, 1080), 1024), [768, 1376]);
        assert_eq!(shaped_like(&p(300, 400), 512), [576, 448]);
    }
}
