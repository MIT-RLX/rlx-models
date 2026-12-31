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

//! Prompt (and first frame) to video: text encoder, sampling loop, autoencoder.
//!
//! Components are read when their turn comes and dropped before the next, so
//! the peak is the largest of them; of the two Wan 2.2 A14B experts only one
//! is loaded at a time.

use anyhow::{Context, Result, bail, ensure};
use image::ImageDecoder;
use rlx_core::image_preprocess::{Filter, pil13_resize_rgb8_exact};
use rlx_runtime::Device;
use std::path::{Path, PathBuf};

use crate::config::{
    PATCH, Preset, TEXT_LEN, Task, TransformerConfig, VAE_TIME_STRIDE, VaeConfig, read_json,
};
use crate::output::{Video, to_rgb8};
use crate::scheduler::{Scheduler, Solver};
use crate::text::{self, Tokenizer};
use crate::transformer::{GRAPH_BYTES, Geometry, WanTransformer};
use crate::vae::WanVae;
use crate::weights::{Family, Store};

/// The negative prompt of the published pipelines.
pub const NEGATIVE_PROMPT: &str = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，\
最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，\
形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走";

/// Where each component is: a file or a directory of shards.
#[derive(Debug, Clone, Default)]
pub struct WanPaths {
    /// The transformer, or the high-noise expert.
    pub transformer: PathBuf,
    /// The low-noise expert of the A14B models.
    pub transformer_low: Option<PathBuf>,
    pub text_encoder: PathBuf,
    /// `spiece.model` or `tokenizer.json`; the one inside the encoder file when
    /// absent.
    pub tokenizer: Option<PathBuf>,
    pub vae: PathBuf,
    /// `flow_shift` of `scheduler_config.json`, for model directories.
    pub shift: Option<f32>,
    /// `boundary_ratio` of `model_index.json`.
    pub boundary: Option<f32>,
}

impl WanPaths {
    /// The components of a diffusers model directory.
    pub fn discover(dir: &Path) -> Result<Self> {
        let index = read_json(&dir.join("model_index.json"))?;
        let class = index["_class_name"].as_str().unwrap_or("");
        ensure!(
            matches!(class, "WanPipeline" | "WanImageToVideoPipeline"),
            "{} holds a `{class}`; WanPipeline and WanImageToVideoPipeline are supported",
            dir.display()
        );
        let shift = read_json(&dir.join("scheduler/scheduler_config.json"))?;
        // A component the pipeline does not have is listed as [null, null].
        let low = index["transformer_2"][1].is_string();
        Ok(Self {
            transformer: dir.join("transformer"),
            transformer_low: low.then(|| dir.join("transformer_2")),
            text_encoder: dir.join("text_encoder"),
            tokenizer: Some(dir.join("tokenizer")),
            vae: dir.join("vae"),
            shift: shift["flow_shift"].as_f64().map(|s| s as f32),
            boundary: index["boundary_ratio"].as_f64().map(|s| s as f32),
        })
    }
}

/// An 8-bit RGB picture.
#[derive(Debug, Clone)]
pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

impl Picture {
    /// Read a PNG or JPEG file, turned upright as its EXIF data say.
    pub fn open(path: &Path) -> Result<Self> {
        let open = || {
            image::ImageReader::open(path)
                .and_then(image::ImageReader::with_guessed_format)
                .with_context(|| format!("opening {}", path.display()))
        };
        let context = || format!("decoding {}", path.display());
        // Read twice: only `decode` limits the memory a picture may take.
        let orientation = open()?.into_decoder().and_then(|mut d| d.orientation());
        let mut img = open()?.decode().with_context(context)?;
        img.apply_orientation(orientation.with_context(context)?);
        let img = img.into_rgb8();
        Ok(Self {
            width: img.width() as usize,
            height: img.height() as usize,
            rgb: img.into_raw(),
        })
    }

    /// The size that covers `w` x `h`.
    fn cover(&self, w: usize, h: usize) -> (usize, usize) {
        let scale = (w as f64 / self.width as f64).max(h as f64 / self.height as f64);
        let side = |from: usize, to: usize| ((from as f64 * scale).round() as usize).max(to);
        (side(self.width, w), side(self.height, h))
    }

    /// What is left out where the picture has another shape than `w` x `h`.
    fn crop_note(&self, w: usize, h: usize) -> Option<String> {
        let (sw, sh) = self.cover(w, h);
        ((sw, sh) != (w, h)).then(|| {
            format!(
                "the {}x{} picture is scaled to {sw}x{sh} and only its middle {w}x{h} is used",
                self.width, self.height
            )
        })
    }

    /// Scaled to cover `w` x `h` (Lanczos), centre-cropped, as `[3, h, w]` in -1..1.
    fn fit(&self, w: usize, h: usize) -> Result<Vec<f32>> {
        ensure!(
            self.width > 0 && self.height > 0 && self.rgb.len() == self.width * self.height * 3,
            "a {}x{} picture with {} bytes",
            self.width,
            self.height,
            self.rgb.len()
        );
        let (sw, sh) = self.cover(w, h);
        ensure!(
            sw.max(sh) <= 1 << 16,
            "a {}x{} picture is too narrow for {w}x{h}",
            self.width,
            self.height
        );
        let big =
            pil13_resize_rgb8_exact(&self.rgb, self.width, self.height, sw, sh, Filter::Lanczos);
        let (x0, y0) = ((sw - w) / 2, (sh - h) / 2);
        let mut out = Vec::with_capacity(3 * w * h);
        for c in 0..3 {
            for y in 0..h {
                let row = ((y0 + y) * sw + x0) * 3 + c;
                out.extend((0..w).map(|x| f32::from(big[row + 3 * x]) / 255.0 * 2.0 - 1.0));
            }
        }
        Ok(out)
    }
}

/// Text states `[512, text_dim]`, zero past each prompt's last token.
#[derive(Debug, Clone)]
pub struct Embeds {
    pub prompt: Vec<f32>,
    /// Needed when guidance is above 1.
    pub negative: Option<Vec<f32>>,
}

/// What to generate. `None` takes the published setting of the model.
#[derive(Debug, Clone)]
pub struct Request {
    pub prompt: String,
    pub negative_prompt: String,
    /// The first frame (I2V-A14B needs one, TI2V-5B may have one).
    pub image: Option<Picture>,
    pub width: usize,
    pub height: usize,
    /// A multiple of 4, plus 1.
    pub frames: usize,
    pub steps: Option<usize>,
    pub guidance: Option<f32>,
    pub guidance_low: Option<f32>,
    pub shift: Option<f32>,
    pub boundary: Option<f32>,
    pub fps: Option<u32>,
    pub solver: Solver,
    /// Seeds the same noise as a PyTorch CPU generator.
    pub seed: u32,
    /// Start noise `[C, T, h, w]` instead of the seed's.
    pub latents: Option<Vec<f32>>,
    /// Skip the text encoder.
    pub embeds: Option<Embeds>,
}

impl Default for Request {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            negative_prompt: NEGATIVE_PROMPT.to_string(),
            image: None,
            width: 832,
            height: 480,
            frames: 81,
            steps: None,
            guidance: None,
            guidance_low: None,
            shift: None,
            boundary: None,
            fps: None,
            solver: Solver::default(),
            seed: 0,
            latents: None,
            embeds: None,
        }
    }
}

/// How to run.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    pub device: Device,
    /// Bound on the transformer weights of one graph.
    pub graph_bytes: usize,
    /// Bound on the text encoder weights in memory.
    pub text_bytes: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            device: Device::Cpu,
            graph_bytes: GRAPH_BYTES,
            text_bytes: 1 << 30,
        }
    }
}

/// Latents in the autoencoder's normalized space.
#[derive(Debug, Clone)]
pub struct Latents {
    pub data: Vec<f32>,
    /// `[C, T, h, w]`.
    pub shape: [usize; 4],
}

/// A model whose files were opened and checked, with no weights loaded.
pub struct WanPipeline {
    paths: WanPaths,
    opts: Options,
    high: Store,
    low: Option<Store>,
    vae: Store,
    cfg: TransformerConfig,
    vae_cfg: VaeConfig,
    task: Task,
}

fn transformer_config(store: &Store) -> Result<TransformerConfig> {
    let json = store.path().join("config.json");
    let cfg = if json.is_file() {
        TransformerConfig::from_json(&read_json(&json)?)
    } else {
        TransformerConfig::from_index(store.index())
    };
    let cfg = cfg.and_then(|cfg| store.index().check_layers(cfg.layers).map(|()| cfg));
    let cfg = cfg.with_context(|| store.path().display().to_string())?;
    let fits = store.index().expect(&cfg.tensors());
    fits.with_context(|| store.path().display().to_string())?;
    Ok(cfg)
}

/// The settings a request runs with.
struct Settings {
    preset: Preset,
    timesteps: Vec<f32>,
    scheduler: Scheduler,
    /// `[C, T, h, w]`.
    shape: [usize; 4],
}

impl WanPipeline {
    pub fn open(paths: WanPaths, opts: Options) -> Result<Self> {
        let high = Store::open(&paths.transformer, Family::Transformer)?;
        let cfg = transformer_config(&high)?;
        let low = paths
            .transformer_low
            .as_deref()
            .map(|p| Store::open(p, Family::Transformer))
            .transpose()?;
        if let Some(low) = &low {
            let other = transformer_config(low)?;
            ensure!(
                other == cfg,
                "the two transformers differ: {cfg:?} and {other:?}"
            );
        }
        let vae = Store::open(&paths.vae, Family::Vae)?;
        let json = paths.vae.join("config.json");
        let vae_cfg = if json.is_file() {
            VaeConfig::from_json(&read_json(&json)?)
        } else {
            VaeConfig::from_index(vae.index())
        };
        let vae_cfg = vae_cfg.and_then(|c| vae.index().check_layers(c.num_res_blocks).map(|()| c));
        let vae_cfg = vae_cfg.with_context(|| paths.vae.display().to_string())?;
        let fits = vae.index().expect(&vae_cfg.tensors());
        fits.with_context(|| paths.vae.display().to_string())?;
        let task = Task::new(&cfg, &vae_cfg, 1 + usize::from(low.is_some()))?;
        Ok(Self {
            paths,
            opts,
            high,
            low,
            vae,
            cfg,
            vae_cfg,
            task,
        })
    }

    pub fn task(&self) -> Task {
        self.task
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.cfg
    }

    pub fn vae_config(&self) -> &VaeConfig {
        &self.vae_cfg
    }

    fn settings(&self, r: &Request) -> Result<Settings> {
        let unit = self.vae_cfg.spatial_stride() * PATCH;
        ensure!(
            r.width > 0
                && r.height > 0
                && r.width.is_multiple_of(unit)
                && r.height.is_multiple_of(unit),
            "size {}x{}: width and height must be multiples of {unit}",
            r.width,
            r.height
        );
        ensure!(
            r.frames % VAE_TIME_STRIDE == 1,
            "{} frames: expected a multiple of 4, plus 1",
            r.frames
        );
        match (self.task, &r.image) {
            (Task::I2vA14b, None) => bail!("this image-to-video model needs a first frame"),
            (Task::T2v21 | Task::T2vA14b, Some(_)) => {
                bail!("this text-to-video model takes no image")
            }
            _ => {}
        }
        let mut preset = self.task.preset(r.width, r.height);
        preset.steps = r.steps.unwrap_or(preset.steps);
        preset.shift = r.shift.or(self.paths.shift).unwrap_or(preset.shift);
        preset.boundary = r
            .boundary
            .or(self.paths.boundary)
            .unwrap_or(preset.boundary);
        preset.guidance_low = r.guidance_low.or(r.guidance).unwrap_or(preset.guidance_low);
        preset.guidance = r.guidance.unwrap_or(preset.guidance);
        preset.fps = r.fps.unwrap_or(preset.fps);
        ensure!(
            preset.guidance.is_finite() && preset.guidance_low.is_finite(),
            "guidance is not a finite number"
        );
        ensure!(
            (0.0..=1.0).contains(&preset.boundary),
            "boundary {} is not between 0 and 1",
            preset.boundary
        );
        ensure!(
            (1..=1000).contains(&preset.fps),
            "{} frames per second",
            preset.fps
        );
        let scheduler = Scheduler::new(r.solver, preset.steps, preset.shift)?;
        let s = self.vae_cfg.spatial_stride();
        let shape = [
            self.vae_cfg.z_dim,
            (r.frames - 1) / VAE_TIME_STRIDE + 1,
            r.height / s,
            r.width / s,
        ];
        let geo = Geometry {
            frames: shape[1],
            height: shape[2],
            width: shape[3],
            timesteps: 1,
        };
        geo.check()?;
        Ok(Settings {
            preset,
            timesteps: scheduler.timesteps().to_vec(),
            scheduler,
            shape,
        })
    }

    /// Whether `t` (0..1000) is the high-noise expert's.
    fn is_high(&self, s: &Settings, t: f32) -> bool {
        self.low.is_none() || t >= s.preset.boundary * 1000.0
    }

    /// Encode a prompt and, when given, a negative prompt.
    pub fn encode_text(&self, prompt: &str, negative: Option<&str>) -> Result<Embeds> {
        let path = &self.paths.text_encoder;
        let store = Store::open(path, Family::Umt5)?;
        let cfg = text::encoder_config(&store)?;
        ensure!(
            cfg.d_model == self.cfg.text_dim,
            "the text encoder is {} wide, the transformer expects {}",
            cfg.d_model,
            self.cfg.text_dim
        );
        let tokenizer = match &self.paths.tokenizer {
            Some(p) => Tokenizer::open(p)?,
            None => Tokenizer::embedded(&store)?,
        };
        let ids: Vec<Vec<u32>> = std::iter::once(prompt)
            .chain(negative)
            .map(|p| tokenizer.encode(&text::clean(p)))
            .collect();
        drop(tokenizer);
        let states = text::encode(&store, &cfg, &ids, self.opts.device, self.opts.text_bytes)?;
        let mut states = states.into_iter();
        Ok(Embeds {
            prompt: states.next().context("no prompt states")?,
            negative: states.next(),
        })
    }

    /// Run the sampling loop. `log` gets a line per stage and step.
    pub fn sample(&self, r: &Request, log: &mut dyn FnMut(&str)) -> Result<Latents> {
        let mut s = self.settings(r)?;
        let shape = s.shape;
        let n: usize = shape.iter().product();
        let guided = s.timesteps.iter().any(|&t| self.guidance(&s, t) > 1.0);

        let mut x = match &r.latents {
            Some(x) => {
                ensure!(
                    x.len() == n,
                    "start latents have {} values, expected {n} {shape:?}",
                    x.len()
                );
                ensure!(
                    x.iter().all(|v| v.is_finite()),
                    "start latents are not finite"
                );
                x.clone()
            }
            None => rlx_rng::torch::RandomState::new(r.seed).normal_tensor_f32(n, 0.0, 1.0),
        };

        let crop = r
            .image
            .as_ref()
            .and_then(|p| p.crop_note(r.width, r.height));
        if let Some(line) = crop {
            log(&line);
        }

        let embeds = match &r.embeds {
            Some(e) => e.clone(),
            None => {
                log("encoding text");
                self.encode_text(&r.prompt, guided.then_some(r.negative_prompt.as_str()))?
            }
        };
        let want = TEXT_LEN * self.cfg.text_dim;
        for e in std::iter::once(&embeds.prompt).chain(&embeds.negative) {
            ensure!(
                e.len() == want && e.iter().all(|v| v.is_finite()),
                "text states must be {want} finite values"
            );
        }
        ensure!(
            !guided || embeds.negative.is_some(),
            "guidance above 1 needs negative text states"
        );

        let first = match &r.image {
            Some(p) => {
                log("encoding image");
                Some(self.condition(p, r)?)
            }
            None => None,
        };
        let per_frame = self.task == Task::Ti2v5b && first.is_some();
        let geo = Geometry {
            frames: shape[1],
            height: shape[2],
            width: shape[3],
            timesteps: if per_frame { shape[1] } else { 1 },
        };

        let mut at = 0;
        while at < s.timesteps.len() {
            let high = self.is_high(&s, s.timesteps[at]);
            let store = match (&self.low, high) {
                (Some(low), false) => low,
                _ => &self.high,
            };
            log(&format!("loading {}", store.path().display()));
            let mut net = WanTransformer::compile(
                store,
                &self.cfg,
                geo,
                self.opts.device,
                self.opts.graph_bytes,
            )?;
            let positive = net.embed_text(&embeds.prompt)?;
            let negative = match &embeds.negative {
                Some(e) if guided => Some(net.embed_text(e)?),
                _ => None,
            };
            while at < s.timesteps.len() && self.is_high(&s, s.timesteps[at]) == high {
                let t0 = std::time::Instant::now();
                let t = s.timesteps[at];
                let (input, ts) = match &first {
                    Some(c) if per_frame => {
                        let mut ts = vec![t; geo.timesteps];
                        ts[0] = 0.0;
                        (with_first_frame(&x, c, &shape), ts)
                    }
                    Some(c) => ([x.as_slice(), c].concat(), vec![t]),
                    None => (x.clone(), vec![t]),
                };
                let mut v = net.forward(&input, &ts, &positive)?;
                let g = self.guidance(&s, t);
                if let (Some(negative), true) = (&negative, g > 1.0) {
                    let u = net.forward(&input, &ts, negative)?;
                    v.iter_mut()
                        .zip(&u)
                        .for_each(|(v, u)| *v = u + g * (*v - u));
                }
                ensure!(
                    v.iter().all(|v| v.is_finite()),
                    "the transformer produced non-finite values at step {}",
                    at + 1
                );
                s.scheduler.step(&v, &mut x)?;
                at += 1;
                log(&format!(
                    "step {at}/{} t={t} {:.1}s",
                    s.timesteps.len(),
                    t0.elapsed().as_secs_f32()
                ));
            }
        }
        if let (Some(c), true) = (&first, per_frame) {
            x = with_first_frame(&x, c, &shape);
        }
        Ok(Latents { data: x, shape })
    }

    fn guidance(&self, s: &Settings, t: f32) -> f32 {
        if self.is_high(s, t) {
            s.preset.guidance
        } else {
            s.preset.guidance_low
        }
    }

    /// TI2V-5B: the latent of the picture alone. I2V-A14B: the mask and the
    /// latents of the picture followed by grey frames.
    fn condition(&self, p: &Picture, r: &Request) -> Result<Vec<f32>> {
        let (w, h) = (r.width, r.height);
        let still = p.fit(w, h)?;
        let vae = WanVae::new(&self.vae, self.vae_cfg.clone(), self.opts.device)?;
        if self.task == Task::Ti2v5b {
            return vae.encode(&still, 1, h, w);
        }
        let latents = vae.encode_with(r.frames, h, w, |at, n| {
            Ok(if at == 0 {
                still.clone()
            } else {
                vec![0.0; 3 * n * h * w]
            })
        })?;
        let t = (r.frames - 1) / VAE_TIME_STRIDE + 1;
        let plane = latents.len() / (self.vae_cfg.z_dim * t);
        let mut out = Vec::with_capacity(latents.len() + VAE_TIME_STRIDE * t * plane);
        for _ in 0..VAE_TIME_STRIDE {
            out.extend(std::iter::repeat_n(1.0, plane));
            out.extend(std::iter::repeat_n(0.0, (t - 1) * plane));
        }
        out.extend(latents);
        Ok(out)
    }

    /// Decode latents to 8-bit frames.
    pub fn decode(&self, x: &Latents, fps: u32) -> Result<Video> {
        let vae = WanVae::new(&self.vae, self.vae_cfg.clone(), self.opts.device)?;
        let [c, t, h, w] = x.shape;
        ensure!(c == self.vae_cfg.z_dim, "latents have {c} channels");
        let s = self.vae_cfg.spatial_stride();
        let mut rgb = Vec::new();
        vae.decode(&x.data, t, h, w, |chunk, n| {
            ensure!(
                chunk.iter().all(|v| v.is_finite()),
                "the autoencoder produced non-finite values"
            );
            rgb.extend(to_rgb8(chunk, n));
            Ok(())
        })?;
        Ok(Video {
            width: w * s,
            height: h * s,
            fps,
            rgb,
        })
    }

    /// The frame rate `r` is made for. Fails on a request this model cannot run.
    pub fn fps(&self, r: &Request) -> Result<u32> {
        Ok(self.settings(r)?.preset.fps)
    }

    pub fn generate(&self, r: &Request, log: &mut dyn FnMut(&str)) -> Result<Video> {
        let fps = self.fps(r)?;
        let x = self.sample(r, log)?;
        log("decoding");
        self.decode(&x, fps)
    }
}

/// `x` with its first latent frame replaced by `c` `[C, h, w]`.
fn with_first_frame(x: &[f32], c: &[f32], shape: &[usize; 4]) -> Vec<f32> {
    let [_, t, h, w] = *shape;
    let mut out = x.to_vec();
    for (to, from) in out.chunks_mut(t * h * w).zip(c.chunks(h * w)) {
        to[..h * w].copy_from_slice(from);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_is_covered_and_cropped() {
        // Left half black, right half white, twice as wide as the target.
        let rgb = (0..8 * 4)
            .flat_map(|i| [if i % 8 < 4 { 0 } else { 255 }; 3])
            .collect();
        let p = Picture {
            width: 8,
            height: 4,
            rgb,
        };
        let x = p.fit(4, 4).unwrap();
        assert_eq!(x.len(), 48);
        assert_eq!(x[..4], [-1.0, -1.0, 1.0, 1.0]);
        let note = p.crop_note(4, 4).unwrap();
        assert!(
            note.contains("scaled to 8x4") && note.contains("middle 4x4"),
            "{note}"
        );
        assert_eq!(p.crop_note(16, 8), None);
        let broken = Picture { height: 5, ..p };
        assert!(broken.fit(4, 4).is_err());
    }

    /// Phones store a portrait on its side with a note in the EXIF data.
    #[test]
    fn pictures_are_upright() {
        use image::codecs::jpeg::JpegEncoder;
        use image::{ImageEncoder, Rgb, RgbImage};
        // Little-endian TIFF with one entry: orientation (0x112), a short, 6: turn right.
        let exif = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0";
        // Left half red, right half blue.
        let rgb = RgbImage::from_fn(32, 16, |x, _| {
            Rgb(if x < 16 { [255, 0, 0] } else { [0, 0, 255] })
        });
        let mut jpg = Vec::new();
        let mut encoder = JpegEncoder::new(&mut jpg);
        encoder.set_exif_metadata(exif.to_vec()).unwrap();
        encoder.encode_image(&rgb).unwrap();
        let name = format!("rlx-wan-exif-{}.jpg", std::process::id());
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, jpg).unwrap();
        let p = Picture::open(&path);
        std::fs::remove_file(&path).unwrap();
        let p = p.unwrap();
        assert_eq!((p.width, p.height), (16, 32));
        let (top, bottom) = (&p.rgb[..3], &p.rgb[p.rgb.len() - 3..]);
        assert!(top[0] > 200 && top[2] < 50, "{top:?}");
        assert!(bottom[2] > 200 && bottom[0] < 50, "{bottom:?}");
    }
}
