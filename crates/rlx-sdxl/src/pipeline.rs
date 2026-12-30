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

//! From prompts to pictures.

use std::time::Instant;

use anyhow::{Context, Result, ensure};
use rlx_runtime::Device;
use rlx_z_image::{Generator, Picture, picture_to_rgb};

use crate::config::UnetConfig;
use crate::model::{Files, Model};
use crate::scheduler::{Schedule, SchedulerConfig};
use crate::text::{self, Encoded, TOKENS};
use crate::unet::{Condition, Unet, sinusoid};
use crate::vae::{self, Decoder, SCALE};
use crate::weights::{Hold, Weights};

/// Classifier-free guidance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Guidance {
    /// Off at 1 and below.
    pub scale: f32,
    /// How much of the contrast that guidance adds is taken back, 0 to 1 (arXiv 2305.08891).
    pub rescale: f32,
}

/// What the UNet is told about the picture's sizes, each as width and height in pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sizes {
    /// Of the picture before it was cropped; default: the size drawn.
    pub original: Option<(usize, usize)>,
    /// Pixels cut off at the left and at the top.
    pub crop: (usize, usize),
    /// Default: the size drawn.
    pub target: Option<(usize, usize)>,
}

/// What to draw.
#[derive(Clone, Debug)]
pub struct Request {
    pub prompts: Vec<String>,
    /// For the second text encoder, if it should read another prompt.
    pub prompt_2: Option<String>,
    /// What the picture should not show.
    pub negative_prompt: Option<String>,
    pub negative_prompt_2: Option<String>,
    /// One picture of each prompt per seed.
    pub seeds: Vec<u64>,
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    pub guidance: Guidance,
    pub sizes: Sizes,
    /// Layers of the text encoders left out for the prompt, besides the last one.
    pub clip_skip: usize,
    /// Start from this picture, resized to `width` and `height`, with this much of it redrawn
    /// (0 to 1).
    pub image: Option<(Picture, f64)>,
    /// Where on the way (0 to 1) the refiner takes over.
    pub refiner_start: f64,
}

impl Default for Request {
    fn default() -> Self {
        Self {
            prompts: Vec::new(),
            prompt_2: None,
            negative_prompt: None,
            negative_prompt_2: None,
            seeds: vec![0],
            width: 1024,
            height: 1024,
            steps: 50,
            guidance: Guidance {
                scale: 5.0,
                rescale: 0.0,
            },
            sizes: Sizes::default(),
            clip_skip: 0,
            image: None,
            refiner_start: 0.8,
        }
    }
}

/// Scores of the refiner's training pictures: for the prompt and for what to guide away from.
const SCORES: [f32; 2] = [6.0, 2.5];

/// What the UNet is told: the text, and the pooled text with the sizes.
pub fn condition(
    cfg: &UnetConfig,
    context: Vec<f32>,
    pooled: &[f32],
    sizes: &[f32],
) -> Result<Condition> {
    let mut added = pooled.to_vec();
    for &s in sizes {
        added.extend(sinusoid(s, cfg.size_embed));
    }
    ensure!(
        added.len() == cfg.added,
        "{} pooled values and {} sizes for a UNet that takes {}",
        pooled.len(),
        sizes.len(),
        cfg.added
    );
    Ok(Condition { context, added })
}

fn deviation(x: &[f32]) -> f64 {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let sum: f64 = x.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum();
    (sum / (n - 1.0)).sqrt()
}

/// Take steps `from..to` of a schedule. `negative` is what guidance leads away from.
#[allow(clippy::too_many_arguments)]
pub fn denoise(
    unet: &mut Unet,
    schedule: &mut Schedule,
    [from, to]: [usize; 2],
    guidance: Guidance,
    [positive, negative]: [&Condition; 2],
    mut x: Vec<f32>,
    rng: &mut Generator,
    log: &mut dyn FnMut(&str),
) -> Result<Vec<f32>> {
    schedule.reset();
    for i in from..to {
        let start = Instant::now();
        let time = schedule.timesteps[i];
        let input = schedule.scale(&x, i);
        let mut out = unet.predict(&input, time, positive)?;
        if guidance.scale > 1.0 {
            let away = unet.predict(&input, time, negative)?;
            let before = deviation(&out);
            let k = guidance.scale;
            let both = out.iter_mut().zip(&away);
            both.for_each(|(c, u)| *c = u + k * (*c - u));
            if guidance.rescale > 0.0 {
                let same = (before / deviation(&out)) as f32;
                let k = guidance.rescale * same + 1.0 - guidance.rescale;
                out.iter_mut().for_each(|v| *v *= k);
            }
        }
        ensure!(
            out.iter().all(|v| v.is_finite()),
            "the UNet's output at time {time} is not finite"
        );
        x = schedule.step(&x, &out, i, rng);
        let seconds = start.elapsed().as_secs_f32();
        log(&format!("step {} of {to}: {seconds:.1} s", i + 1));
    }
    Ok(x)
}

/// The autoencoder's output, `[3, h, w]` in -1 to 1, as a picture.
pub fn to_picture(rgb: &[f32], width: usize, height: usize) -> Picture {
    let n = width * height;
    let pixel = |v: f32| ((v / 2.0 + 0.5).clamp(0.0, 1.0) * 255.0).round_ties_even() as u8;
    let one = |i: usize| [0, 1, 2].map(|c| pixel(rgb[c * n + i]));
    Picture {
        width,
        height,
        rgb: (0..n).flat_map(one).collect(),
    }
}

/// The conditions of one prompt: for it, and for what to guide away from.
type Pair = [Condition; 2];

/// An open model, and perhaps the refiner.
pub struct Sdxl {
    model: Model,
    refiner: Option<(UnetConfig, Weights)>,
    device: Device,
}

impl Sdxl {
    /// Open the files and check them; weights are read by [`Self::generate`].
    pub fn open(
        files: &Files,
        refiner: Option<&Files>,
        hold: Hold,
        device: Device,
        log: &mut dyn FnMut(&str),
    ) -> Result<Self> {
        let model = Model::open(files, hold, log)?;
        let mut second = None;
        if let Some(files) = refiner {
            let (unet, weights) = Model::open_unet(files, hold).context("refiner")?;
            let text = &model.text_2.cfg;
            ensure!(
                unet.context == text.hidden_size
                    && unet.added == text.projection_dim + 5 * unet.size_embed
                    && unet.latent_channels == model.unet.latent_channels,
                "that is not the refiner of this model"
            );
            second = Some((unet, weights));
        }
        Ok(Self {
            model,
            refiner: second,
            device,
        })
    }

    /// The scheduler, to change its settings.
    pub fn scheduler(&mut self) -> &mut SchedulerConfig {
        &mut self.model.scheduler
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
        check(r)?;
        let model = &self.model;
        let guided = r.guidance.scale > 1.0;
        let no_negative = r.negative_prompt.is_none() && r.negative_prompt_2.is_none();
        ensure!(
            guided || no_negative,
            "a negative prompt has no effect without guidance above 1"
        );
        let mut schedule = Schedule::new(&model.scheduler, r.steps)?;
        let steps = schedule.len();
        let from = match &r.image {
            Some((_, strength)) => steps - ((r.steps as f64 * strength) as usize).min(steps),
            None => 0,
        };
        let to = match &self.refiner {
            Some(_) => schedule.step_at(r.refiner_start),
            None => steps,
        };
        ensure!(from < to, "none of the {steps} steps is left to take");

        let start = Instant::now();
        let conditions = self.conditions(r, log)?;
        let seconds = start.elapsed().as_secs_f32();
        log(&format!("encoded the text in {seconds:.1} s"));

        let size = [r.height / SCALE, r.width / SCALE];
        let moments = match &r.image {
            Some((picture, _)) => {
                let start = Instant::now();
                let rgb = picture_to_rgb(picture, r.width, r.height)?;
                let size = [r.height, r.width];
                let m = vae::encode(&model.vae, &model.vae_weights, &rgb, size, self.device)?;
                let seconds = start.elapsed().as_secs_f32();
                log(&format!("encoded the picture in {seconds:.1} s"));
                Some(m)
            }
            None => None,
        };
        let mut works = Vec::with_capacity(r.prompts.len() * r.seeds.len());
        for prompt in 0..r.prompts.len() {
            for &seed in &r.seeds {
                let mut rng = Generator::new(seed);
                let n = model.vae.latent_channels * size[0] * size[1];
                let x = match &moments {
                    Some(m) => {
                        let picture = vae::sample(&model.vae, m, &mut rng);
                        schedule.add_noise(&picture, &rng.randn(n), from)
                    }
                    None => {
                        let k = schedule.start();
                        rng.randn(n).iter().map(|v| v * k).collect()
                    }
                };
                works.push((prompt, x, rng));
            }
        }

        let refiner = self.refiner.as_ref().map(|(c, w)| (c, w, [to, steps]));
        let networks = [
            Some((&model.unet, &model.unet_weights, [from, to])),
            refiner,
        ];
        for (n, (cfg, weights, range)) in networks.into_iter().flatten().enumerate() {
            if range[0] == range[1] {
                continue;
            }
            let start = Instant::now();
            // One UNet in memory at a time.
            let mut unet = Unet::load(cfg, weights, size, self.device)?;
            let name = ["UNet", "refiner"][n];
            let seconds = start.elapsed().as_secs_f32();
            log(&format!("loaded the {name} in {seconds:.1} s"));
            for (prompt, x, rng) in &mut works {
                let [positive, negative] = &conditions[n][*prompt];
                *x = denoise(
                    &mut unet,
                    &mut schedule,
                    range,
                    r.guidance,
                    [positive, negative],
                    std::mem::take(x),
                    rng,
                    log,
                )?;
            }
        }

        let start = Instant::now();
        let mut decoder = Decoder::load(&model.vae, &model.vae_weights, size, self.device)?;
        for (i, (_, x, _)) in works.iter().enumerate() {
            let rgb = decoder.decode(x)?;
            ensure!(
                rgb.iter().all(|v| v.is_finite()),
                "the autoencoder's output is not finite"
            );
            each(i, to_picture(&rgb, r.width, r.height))?;
        }
        let seconds = start.elapsed().as_secs_f32();
        log(&format!("decoded in {seconds:.1} s"));
        Ok(())
    }

    /// The conditions for the UNet and the refiner, for each prompt.
    fn conditions(&self, r: &Request, log: &mut dyn FnMut(&str)) -> Result<[Vec<Pair>; 2]> {
        let model = &self.model;
        let negative = r.negative_prompt.as_deref();
        let none = negative.is_none() && r.negative_prompt_2.is_none();
        // The negative prompt comes last.
        let mut firsts: Vec<&str> = r.prompts.iter().map(String::as_str).collect();
        firsts.push(negative.unwrap_or(""));
        let mut seconds: Vec<&str> = firsts.clone();
        if let Some(p) = &r.prompt_2 {
            seconds[..r.prompts.len()].fill(p);
        }
        if let Some(p) = &r.negative_prompt_2 {
            seconds[r.prompts.len()] = p;
        }
        let mut encode = |e: &crate::model::Encoder, prompts: &[&str], pooled: bool| {
            let mut ids = Vec::with_capacity(prompts.len());
            for p in prompts {
                let (tokens, cut) = e.tokenizer.encode(p)?;
                if cut > 0 {
                    log(&format!("the last {cut} tokens of a prompt were cut off"));
                }
                ids.push(tokens);
            }
            let skips = [r.clip_skip, 0];
            text::encode(&e.cfg, &e.weights, &ids, &skips, pooled, self.device)
        };
        let text = match &model.text {
            Some(e) => Some(encode(e, &firsts, false)?),
            None => None,
        };
        let text_2 = encode(&model.text_2, &seconds, true)?;
        let last = r.prompts.len();

        let pair = |cfg: &UnetConfig, i: usize, base: bool| -> Result<Pair> {
            let one = |i: usize, skip: usize| -> Result<(Vec<f32>, &[f32])> {
                let e: &Encoded = &text_2[i];
                let context = match text.as_ref().filter(|_| base) {
                    Some(t) => join(&t[i].hidden[skip], &e.hidden[skip]),
                    None => e.hidden[skip].clone(),
                };
                let pooled = e.pooled.as_deref();
                Ok((context, pooled.context("no pooled text")?))
            };
            let (mut away, mut pooled) = one(last, 1)?;
            let zeros = vec![0.0; pooled.len()];
            if base && none && model.zeros_for_empty {
                away.fill(0.0);
                pooled = &zeros;
            }
            let (context, own) = one(i, 0)?;
            let score = !base || model.takes_score();
            Ok([
                condition(cfg, context, own, &sizes(r, score.then_some(SCORES[0])))?,
                condition(cfg, away, pooled, &sizes(r, score.then_some(SCORES[1])))?,
            ])
        };
        let all = 0..r.prompts.len();
        let base = all.clone().map(|i| pair(&model.unet, i, true));
        let refiner = match &self.refiner {
            Some((cfg, _)) => all.map(|i| pair(cfg, i, false)).collect::<Result<_>>()?,
            None => Vec::new(),
        };
        Ok([base.collect::<Result<_>>()?, refiner])
    }
}

/// Two texts of 77 tokens side by side.
fn join(a: &[f32], b: &[f32]) -> Vec<f32> {
    let rows = a
        .chunks_exact(a.len() / TOKENS)
        .zip(b.chunks_exact(b.len() / TOKENS));
    rows.flat_map(|(a, b)| a.iter().chain(b)).copied().collect()
}

/// The numbers for the added embedding, heights before widths.
fn sizes(r: &Request, score: Option<f32>) -> Vec<f32> {
    let drawn = (r.width, r.height);
    let (w, h) = r.sizes.original.unwrap_or(drawn);
    let (left, top) = r.sizes.crop;
    let mut out = [h, w, top, left].map(|v| v as f32).to_vec();
    match score {
        Some(s) => out.push(s),
        None => {
            let (w, h) = r.sizes.target.unwrap_or(drawn);
            out.extend([h as f32, w as f32]);
        }
    }
    out
}

fn check(r: &Request) -> Result<()> {
    ensure!(!r.prompts.is_empty(), "no prompt");
    ensure!(!r.seeds.is_empty(), "no seed");
    let good = |n: usize| (1..=1 << 16).contains(&n) && n.is_multiple_of(SCALE);
    ensure!(
        good(r.width) && good(r.height),
        "{}x{} pixels: width and height must be positive multiples of {SCALE}",
        r.width,
        r.height
    );
    let g = r.guidance;
    ensure!(
        g.scale.is_finite() && g.scale >= 0.0 && (0.0..=1.0).contains(&g.rescale),
        "guidance {} rescaled by {}: expected a scale of 0 or more and 0 to 1",
        g.scale,
        g.rescale
    );
    ensure!(
        (0.0..=1.0).contains(&r.refiner_start),
        "the refiner starts at {}, expected 0 to 1",
        r.refiner_start
    );
    if let Some((_, strength)) = &r.image {
        ensure!(
            (0.0..=1.0).contains(strength),
            "strength {strength}, expected 0 to 1"
        );
    }
    Ok(())
}
