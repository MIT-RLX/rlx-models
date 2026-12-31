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
//!
//! The text encoder, the transformer and the autoencoder are loaded one after another, each
//! freed before the next.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use rlx_runtime::Device;
use rlx_z_image::{Generator, Picture, PromptTokenizer, picture_to_rgb};

use crate::config::Schedule;
use crate::lora::Lora;
use crate::prompt;
use crate::text_encoder::TextEncoder;
use crate::transformer::{Denoiser, Latent, Step, Transformer};
use crate::vae::{SCALE, Vae};

/// Sizes of a picture are multiples of this.
pub const PIXELS: usize = SCALE;

/// Where the parts of the model are. Each is a directory in the layout of the original
/// repository or a single file.
#[derive(Clone, Debug)]
pub struct Files {
    pub transformer: PathBuf,
    pub text_encoder: PathBuf,
    pub vae: PathBuf,
    /// Without it, the vocabulary of a GGUF text encoder is used.
    pub tokenizer: Option<PathBuf>,
    /// Without it, the published schedule is used.
    pub scheduler: Option<PathBuf>,
    /// Adapters of the transformer and their strengths.
    pub loras: Vec<(PathBuf, f32)>,
}

impl Files {
    /// The parts of the original repository.
    pub fn in_dir(dir: &Path) -> Self {
        let scheduler = dir.join("scheduler/scheduler_config.json");
        Self {
            transformer: dir.join("transformer"),
            text_encoder: dir.join("text_encoder"),
            vae: dir.join("vae"),
            tokenizer: Some(dir.join("tokenizer")),
            scheduler: scheduler.is_file().then_some(scheduler),
            loras: Vec::new(),
        }
    }
}

/// What to draw.
#[derive(Clone, Debug)]
pub struct Request {
    pub prompts: Vec<String>,
    /// What the pictures should not show.
    pub negative_prompt: String,
    /// One picture of each prompt per seed.
    pub seeds: Vec<u64>,
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    pub guidance: Guidance,
    /// Replaces the shift of the schedule.
    pub shift: Option<f32>,
    /// Pictures to edit, for a transformer with the edit LoRA.
    pub references: Vec<Picture>,
    /// References are resized to about this many pixels.
    pub reference_pixels: usize,
    /// For a transformer with the control LoRA.
    pub control: Option<Control>,
    /// Hold matrices stored in f32 or f16 in bf16.
    pub floats_as_bf16: bool,
}

impl Default for Request {
    fn default() -> Self {
        Self {
            prompts: Vec::new(),
            negative_prompt: String::new(),
            seeds: vec![0],
            width: 1024,
            height: 1024,
            steps: 50,
            guidance: Guidance::default(),
            shift: None,
            references: Vec::new(),
            reference_pixels: 1024 * 1024,
            control: None,
            floats_as_bf16: false,
        }
    }
}

/// Classifier-free guidance and guidance by leaving out blocks.
#[derive(Clone, Debug, PartialEq)]
pub struct Guidance {
    /// 1 is off, and then the negative prompt has no effect.
    pub scale: f32,
    /// Blocks left out for the negative prompt.
    pub negative_skip: Vec<usize>,
    /// Blocks left out of one more evaluation of the prompt, from which `skip_scale` leads away.
    pub skip: Vec<usize>,
    /// 0 is off.
    pub skip_scale: f32,
    /// Blocks are left out from the first to before the second of these fractions of the steps.
    pub skip_range: [f64; 2],
}

impl Default for Guidance {
    fn default() -> Self {
        Self {
            scale: 3.0,
            negative_skip: vec![22],
            skip: Vec::new(),
            skip_scale: 0.0,
            skip_range: [0.0, 1.0],
        }
    }
}

impl Guidance {
    fn check(&self) -> Result<()> {
        for s in [self.scale, self.skip_scale] {
            ensure!(s.is_finite() && s >= 0.0, "a guidance scale of {s}");
        }
        let [from, to] = self.skip_range;
        ensure!(
            0.0 <= from && from <= to && to <= 1.0,
            "blocks left out from {from} to {to}, expected 0 to 1 in order"
        );
        Ok(())
    }

    fn negative(&self) -> bool {
        self.scale != 1.0
    }

    fn skips(&self) -> bool {
        !self.skip.is_empty() && self.skip_scale > 0.0
    }

    /// The blocks a run leaves out at some step.
    pub fn skippable(&self) -> Vec<usize> {
        let mut out = Vec::new();
        if self.negative() {
            out.extend(&self.negative_skip);
        }
        if self.skips() {
            out.extend(&self.skip);
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}

/// Maps the control LoRA follows, of the size of the picture.
#[derive(Clone, Debug)]
pub struct Control {
    /// One flat colour per region.
    pub color: Option<Picture>,
    /// Near is white.
    pub depth: Option<Picture>,
    pub strength: f32,
    /// The maps count from the first to the second of these fractions of the schedule.
    pub range: [f64; 2],
}

impl Default for Control {
    fn default() -> Self {
        Self {
            color: None,
            depth: None,
            strength: 1.0,
            range: [0.0, 1.0],
        }
    }
}

impl Control {
    fn check(&self) -> Result<()> {
        ensure!(
            self.color.is_some() || self.depth.is_some(),
            "a control without a colour or depth map"
        );
        ensure!(
            self.strength.is_finite() && self.strength >= 0.0,
            "a control strength of {}",
            self.strength
        );
        let [from, to] = self.range;
        ensure!(
            0.0 <= from && from <= to && to <= 1.0,
            "a control from {from} to {to}, expected 0 to 1 in order"
        );
        Ok(())
    }
}

/// Encoded control maps and the noise levels between which they count.
#[derive(Clone, Debug, Default)]
pub struct Maps {
    pub values: Vec<f32>,
    /// Highest and lowest level.
    pub levels: [f32; 2],
}

/// The noise levels at these fractions of a schedule, as ComfyUI has them.
pub fn control_levels(range: [f64; 2], shift: f32) -> [f32; 2] {
    range.map(|p| {
        if p <= 0.0 {
            f32::INFINITY
        } else if p >= 1.0 {
            0.0
        } else {
            let (t, s) = (1.0 - p, f64::from(shift));
            (s * t / (1.0 + (s - 1.0) * t)) as f32
        }
    })
}

/// Remove the noise from `latents` along `sigmas`. `texts` are what
/// [`Transformer::embed_text`] made of the prompt and the negative prompt; the second may be
/// empty if the guidance scale is 1. `step` is called after each step with its number from 1.
pub fn denoise(
    model: &mut Denoiser,
    mut latents: Vec<f32>,
    sigmas: &[f32],
    [positive, negative]: [&[f32]; 2],
    maps: &Maps,
    g: &Guidance,
    mut step: impl FnMut(usize),
) -> Result<Vec<f32>> {
    g.check()?;
    let steps = sigmas.len().saturating_sub(1);
    for (i, pair) in sigmas.windows(2).enumerate() {
        let part = i as f64 / steps as f64;
        let skipping = g.skip_range[0] <= part && part < g.skip_range[1];
        let [from, to] = maps.levels;
        let on = pair[0] <= from && pair[0] >= to;
        let base = Step {
            latent: &latents,
            control: if on { &maps.values } else { &[] },
            sigma: pair[0],
            text: positive,
            skip: &[],
        };
        let with = model.predict(&base)?;
        let mut v = if g.negative() {
            let without = model.predict(&Step {
                text: negative,
                skip: if skipping { &g.negative_skip } else { &[] },
                ..base
            })?;
            let guided = |(p, n): (&f32, &f32)| n + g.scale * (p - n);
            with.iter().zip(&without).map(guided).collect()
        } else {
            with.clone()
        };
        if g.skips() && skipping {
            let less = model.predict(&Step {
                skip: &g.skip,
                ..base
            })?;
            if !g.negative() {
                v.copy_from_slice(&less);
            }
            for ((v, p), l) in v.iter_mut().zip(&with).zip(&less) {
                *v += g.skip_scale * (p - l);
            }
        }
        let dt = pair[1] - pair[0];
        for (z, v) in latents.iter_mut().zip(&v) {
            *z += dt * v;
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

/// The size a reference is resized to: about `pixels` in the same proportions.
pub fn reference_size(width: usize, height: usize, pixels: usize) -> [usize; 2] {
    let scale = (pixels as f64 / (width as f64 * height as f64)).sqrt();
    let side = |n: usize| {
        let n = (n as f64 * scale / PIXELS as f64).round() as usize;
        n.max(1) * PIXELS
    };
    [side(width), side(height)]
}

/// The model's files and the device it runs on.
pub struct MossImage {
    files: Files,
    schedule: Schedule,
    tokenizer: PromptTokenizer,
    device: Device,
}

impl MossImage {
    /// Read the settings and the tokenizer; weights are read by [`Self::generate`].
    pub fn open(files: Files, device: Device) -> Result<Self> {
        let schedule = match &files.scheduler {
            Some(path) => Schedule::from_file(path)?,
            None => Schedule::default(),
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
            schedule,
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
    /// the next one is decoded. An error of `each` ends the run.
    pub fn generate_each(
        &self,
        r: &Request,
        log: &mut dyn FnMut(&str),
        each: &mut dyn FnMut(usize, Picture) -> Result<()>,
    ) -> Result<()> {
        let schedule = self.check(r)?;
        let g = &r.guidance;
        let size = [r.height / SCALE, r.width / SCALE];

        let mut texts: Vec<&str> = r.prompts.iter().map(String::as_str).collect();
        if g.negative() {
            texts.push(&r.negative_prompt);
        }
        let mut ids = Vec::with_capacity(texts.len());
        for text in texts {
            let (tokens, cut) = prompt::encode(&self.tokenizer, text)?;
            if cut > 0 {
                log(&format!("the last {cut} tokens of a prompt were cut off"));
            }
            ids.push(tokens);
        }

        // Open every part first: a wrong file then fails before the long work.
        let loras = &self.files.loras;
        let loras = loras.iter().map(|(path, s)| Lora::open(path, *s));
        let loras = loras.collect::<Result<Vec<_>>>()?;
        if !r.references.is_empty()
            && let Some(remark) = Lora::editing(&loras)?
        {
            log(remark);
        }
        let mut model = Transformer::open(&self.files.transformer, None, loras, self.device)?;
        model.floats_as_bf16(r.floats_as_bf16);
        let cfg = model.config().clone();
        let skippable = g.skippable();
        if let Some(i) = skippable.iter().find(|&&i| i >= cfg.num_layers) {
            anyhow::bail!("block {i} to leave out, the model has {}", cfg.num_layers);
        }
        let mut encoder = TextEncoder::open(&self.files.text_encoder, self.device)?;
        encoder.floats_as_bf16(r.floats_as_bf16);
        ensure!(
            encoder.hidden_size() == cfg.text_dim,
            "the text encoder makes {} values per token, the transformer takes {}",
            encoder.hidden_size(),
            cfg.text_dim
        );
        let mut start = Instant::now();
        let mut lap = |what: &str, log: &mut dyn FnMut(&str)| {
            log(&format!("{what}: {:.1} s", start.elapsed().as_secs_f32()));
            start = Instant::now();
        };
        let (references, maps) = {
            let vae = Vae::open(&self.files.vae, self.device)?;
            ensure!(
                vae.channels() == cfg.latent_channels,
                "the autoencoder has {} latent channels, the transformer {}",
                vae.channels(),
                cfg.latent_channels
            );
            for line in vae.unused() {
                log(&format!("not used: {line}"));
            }
            let maps = self.maps(r, &vae, &model, schedule.shift)?;
            let mut references = Vec::with_capacity(r.references.len());
            for p in &r.references {
                references.push(reference(p, &vae, r.reference_pixels)?);
            }
            (references, maps)
        };
        if !references.is_empty() || !maps.values.is_empty() {
            lap("pictures encoded", log);
        }

        let captions = encoder.encode(&ids)?;
        for line in encoder.unused()? {
            log(&format!("not used: {line}"));
        }
        drop(encoder);
        lap("text", log);

        let mut texts = Vec::with_capacity(captions.len());
        for c in &captions {
            texts.push(model.embed_text(c)?);
        }
        let references = match references.is_empty() {
            true => None,
            false => Some(model.references(&references)?),
        };
        let lens: Vec<usize> = captions.iter().map(|c| c.len).collect();
        let mut denoiser = model.denoiser(size, &lens, references, &skippable)?;
        for line in model.unused()? {
            log(&format!("not used: {line}"));
        }
        drop(model);
        lap("transformer loaded", log);

        let sigmas = schedule.sigmas(r.steps);
        let steps = sigmas.len() - 1;
        let n = cfg.latent_channels * size[0] * size[1];
        let mut done = Vec::new();
        for text in &texts[..r.prompts.len()] {
            for &seed in &r.seeds {
                let z = Generator::new(seed).randn(n);
                let negative = if g.negative() {
                    texts[r.prompts.len()].as_slice()
                } else {
                    &[]
                };
                let step = |i| lap(&format!("step {i} of {steps}"), log);
                let texts = [text.as_slice(), negative];
                done.push(denoise(&mut denoiser, z, &sigmas, texts, &maps, g, step)?);
            }
        }
        drop(denoiser);

        let vae = Vae::open(&self.files.vae, self.device)?;
        let (mut i, n) = (0, done.len());
        vae.decode_each(done, size, |rgb| {
            let picture = Picture {
                width: r.width,
                height: r.height,
                rgb: rlx_flux1::vae::rgb_to_u8(&rgb, r.height, r.width),
            };
            drop(rgb);
            lap(&format!("decoded {} of {n}", i + 1), log);
            each(i, picture)?;
            i += 1;
            Ok(())
        })
    }

    /// Refuse what cannot be drawn, and give the schedule of the request.
    fn check(&self, r: &Request) -> Result<Schedule> {
        ensure!(!r.prompts.is_empty(), "no prompt");
        ensure!(!r.seeds.is_empty(), "no seed");
        ensure!(
            (1..=1000).contains(&r.steps),
            "{} steps, expected 1 to 1000",
            r.steps
        );
        let side = |n: usize| (PIXELS..=16_384).contains(&n) && n.is_multiple_of(PIXELS);
        ensure!(
            side(r.width) && side(r.height),
            "{}x{} pixels: width and height must be multiples of {PIXELS} up to 16384",
            r.width,
            r.height
        );
        r.guidance.check()?;
        if let Some(c) = &r.control {
            c.check()?;
        }
        ensure!(
            r.references.is_empty() || !self.files.loras.is_empty(),
            "pictures to edit need the edit LoRA"
        );
        ensure!(
            (PIXELS * PIXELS..=1 << 26).contains(&r.reference_pixels),
            "references of {} pixels",
            r.reference_pixels
        );
        let mut schedule = self.schedule;
        schedule.shift = r.shift.unwrap_or(schedule.shift);
        schedule.check()?;
        Ok(schedule)
    }

    /// Encode the control maps, colour before depth. One that is missing is zero.
    fn maps(&self, r: &Request, vae: &Vae, model: &Transformer, shift: f32) -> Result<Maps> {
        let Some(c) = &r.control else {
            return Ok(Maps::default());
        };
        ensure!(
            model.controls() == 2,
            "control maps need the colour and depth control LoRA"
        );
        let mut values = Vec::new();
        for picture in [&c.color, &c.depth] {
            let len = vae.channels() * r.height / SCALE * (r.width / SCALE);
            let Some(p) = picture else {
                values.resize(values.len() + len, 0.0);
                continue;
            };
            ensure!(
                (p.width, p.height) == (r.width, r.height),
                "a control map of {}x{} for a picture of {}x{}",
                p.width,
                p.height,
                r.width,
                r.height
            );
            let rgb = picture_to_rgb(p, r.width, r.height)?;
            let z = vae.encode(&rgb, [r.height, r.width])?;
            values.extend(z.values.iter().map(|v| v * c.strength));
        }
        Ok(Maps {
            values,
            levels: control_levels(c.range, shift),
        })
    }
}

fn reference(p: &Picture, vae: &Vae, pixels: usize) -> Result<Latent> {
    ensure!(p.width > 0 && p.height > 0, "an empty reference picture");
    let [w, h] = reference_size(p.width, p.height, pixels);
    ensure!(
        w.max(h) <= 16_384,
        "a reference of {}x{} pixels is too narrow",
        p.width,
        p.height
    );
    let rgb = picture_to_rgb(p, w, h)?;
    vae.encode(&rgb, [h, w]).context("reference picture")
}
