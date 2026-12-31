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

//! Caramel-2 expressive English text-to-speech (1.1B parameters) on RLX.
//!
//! ```no_run
//! # fn main() -> anyhow::Result<()> {
//! let files = rlx_core::AssetSource::from_path("caramel-2");
//! let mut tts = rlx_caramel::Caramel::from_source(&files, rlx_runtime::Device::Cpu)?;
//! tts.speak_streaming("Hey, um... is this on?", None, &mut |block| {
//!     println!("{} samples", block.len());
//!     true
//! })?;
//! # Ok(())
//! # }
//! ```

#[cfg(not(target_family = "wasm"))]
pub mod cli;
pub mod config;
mod graph;
pub mod model;
pub mod noise;
pub mod sound;
pub mod text;
pub mod tokenizer;
pub mod vocoder;
pub mod weights;

use std::fmt;
use std::str::FromStr;

use anyhow::{Context, Result, bail, ensure};
use rlx_core::AssetSource;
use rlx_runtime::Device;

use config::Config;
use model::{Cache, Model, Schedule};
use noise::Noise;
use sound::Take;
use tokenizer::Tokenizer;
use vocoder::Vocoder;
pub use weights::Precision;
use weights::Weights;

/// Files that may hold the model, in the order they are looked for.
pub const WEIGHT_FILES: [&str; 3] = ["model.q8.gguf", "model.q4k.gguf", "model.safetensors"];
const VOICES: [&str; 2] = ["caramel-2-female", "caramel-2-male"];
/// Patches in an audio block: 0.32 s.
const BLOCK: usize = 2;
/// The published code never makes more patches than this.
const MOST_PATCHES: usize = 4096;
const MOST_TAKES: usize = 4;
const MOST_STEPS: usize = 256;

/// A way of speaking, given to the model as words before the text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Tone {
    #[default]
    Normal,
    Thinking,
    Happy,
    Excited,
    Serious,
    Shout,
}

impl Tone {
    pub const ALL: [Self; 6] = [
        Self::Normal,
        Self::Thinking,
        Self::Happy,
        Self::Excited,
        Self::Serious,
        Self::Shout,
    ];

    fn words(self) -> &'static str {
        match self {
            Self::Normal => "",
            Self::Thinking => "thoughtful and warm, speaking clearly with little pauses",
            Self::Happy => "warm, smiling, cheerful tone",
            Self::Excited => "joyful, warm and animated, speaking clearly at an easy pace",
            Self::Serious => "serious, lower pitched, slow and restrained",
            Self::Shout => "shouting loudly, projecting the voice over a long distance",
        }
    }
}

/// How the guidance grows over the flow steps, by the published names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Guidance {
    #[default]
    Cosine125To180,
    Cosine130To185,
    Linear120To185,
    Flat125,
}

impl Guidance {
    pub const ALL: [Self; 4] = [
        Self::Cosine125To180,
        Self::Cosine130To185,
        Self::Linear120To185,
        Self::Flat125,
    ];

    /// At `u`, from 0 for the first step to 1 for the last.
    fn at(self, u: f64) -> f64 {
        let eased = (1.0 - (std::f64::consts::PI * u).cos()) / 2.0;
        match self {
            Self::Cosine125To180 => 1.25 + 0.55 * eased,
            Self::Cosine130To185 => 1.30 + 0.55 * eased,
            Self::Linear120To185 => 1.20 + 0.65 * u,
            Self::Flat125 => 1.25,
        }
    }
}

macro_rules! named {
    ($ty:ident, $what:literal, $($value:ident = $name:literal),*) => {
        impl fmt::Display for $ty {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(match self { $(Self::$value => $name),* })
            }
        }
        impl FromStr for $ty {
            type Err = anyhow::Error;
            fn from_str(s: &str) -> Result<Self> {
                match s {
                    $($name => Ok(Self::$value),)*
                    _ => bail!(concat!("no ", $what, " {:?}, there are {:?}"), s, [$($name),*]),
                }
            }
        }
    };
}
named!(
    Tone,
    "tone",
    Normal = "normal",
    Thinking = "thinking",
    Happy = "happy",
    Excited = "excited",
    Serious = "serious",
    Shout = "shout"
);
named!(
    Guidance,
    "schedule",
    Cosine125To180 = "cosine125_180",
    Cosine130To185 = "cosine130_185",
    Linear120To185 = "linear120_185",
    Flat125 = "flat125"
);

/// How to speak. The defaults are those of the published `generate`.
#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    /// The same seed gives the noise the published code draws.
    pub seed: u64,
    /// Flow steps, 2 or more. The first one is idle.
    pub steps: usize,
    pub tone: Tone,
    pub guidance: Guidance,
    /// Takes to choose from, 1 to 4, with seeds from `seed` on.
    pub best_of: usize,
    /// Filter and level finished audio. Streams are not mastered.
    pub master: bool,
    /// Longer texts are cut at sentences and spoken piece by piece.
    pub max_tokens: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            seed: 697,
            steps: 16,
            tone: Tone::Normal,
            guidance: Guidance::default(),
            best_of: MOST_TAKES,
            master: true,
            max_tokens: 100,
        }
    }
}

impl Options {
    /// The published `stream`: one take of 7 steps, as it comes.
    pub fn streaming() -> Self {
        Self {
            steps: 7,
            best_of: 1,
            master: false,
            ..Self::default()
        }
    }

    fn check(&self) -> Result<()> {
        let steps = 2..=MOST_STEPS;
        ensure!(
            steps.contains(&self.steps),
            "steps is {}, not {steps:?}",
            self.steps
        );
        let takes = 1..=MOST_TAKES;
        ensure!(
            takes.contains(&self.best_of),
            "best_of is {}, not {takes:?}",
            self.best_of
        );
        ensure!(self.max_tokens > 0, "max_tokens is 0");
        Ok(())
    }
}

struct Voice {
    name: String,
    /// The rows the language models start from.
    cache: Cache,
    /// The average latent frame.
    average: Vec<f32>,
}

/// A loaded model.
pub struct Caramel {
    cfg: Config,
    tokenizer: Tokenizer,
    model: Model,
    vocoder: Vocoder,
    voices: Vec<Voice>,
    schedule: Option<((usize, Guidance), Schedule)>,
}

impl Caramel {
    /// Load `config.json`, `tokenizer.json`, `vocoder.safetensors`, `voices.safetensors` and the
    /// first of [`WEIGHT_FILES`] there is. Float weights are quantized to 8 bits.
    pub fn from_source(files: &AssetSource, device: Device) -> Result<Self> {
        Self::from_source_with(files, None, None, device)
    }

    /// Load the model from the file `weights`, and float weights as `precision`. Without
    /// `weights`, a file that can be used as `precision` goes before the others.
    pub fn from_source_with(
        files: &AssetSource,
        weights: Option<&str>,
        precision: Option<Precision>,
        device: Device,
    ) -> Result<Self> {
        let cfg = Config::parse(&files.read_to_string("config.json")?)?;
        let tokenizer =
            Tokenizer::from_json(&files.read("tokenizer.json")?).context("tokenizer.json")?;
        ensure!(
            (tokenizer.max_id() as usize) < cfg.vocab,
            "the tokenizer has more tokens than the model's {}",
            cfg.vocab
        );

        let name = "voices.safetensors";
        let w = Weights::new(files.read(name)?, None).context(name)?;
        let mut voices = Vec::new();
        for voice in VOICES {
            if w.shape(&format!("{voice}.bk")).is_ok() {
                voices.push(Voice {
                    name: voice.to_string(),
                    cache: Model::voice(&cfg, &w, voice).context(name)?,
                    average: w.f32(&format!("{voice}.vec"), &[cfg.feat]).context(name)?,
                });
            }
        }
        ensure!(
            !voices.is_empty(),
            "{name} has none of the voices {VOICES:?}"
        );
        w.check_all_used().context(name)?;
        drop(w);

        let name = "vocoder.safetensors";
        let w = Weights::new(files.read(name)?, None).context(name)?;
        let vocoder = Vocoder::new(&cfg, &w, BLOCK * cfg.patch, device).context(name)?;
        drop(w);

        let name = weights
            .or_else(|| {
                let there = || WEIGHT_FILES.into_iter().filter(|f| files.exists(f));
                let mut fitting = there().filter(|f| match (*f, precision) {
                    ("model.q8.gguf", Some(p)) => p == Precision::Q8,
                    ("model.q4k.gguf", Some(p)) => p == Precision::Q4K,
                    _ => true,
                });
                fitting.next().or_else(|| there().next())
            })
            .with_context(|| format!("no weights found, looked for {WEIGHT_FILES:?}"))?;
        let w = Weights::new(files.read(name)?, precision).context(name.to_string())?;
        // In a page the file is in memory: keeping hold of it would keep it there.
        let source = (!cfg!(target_family = "wasm")).then(|| (files.clone(), name.to_string()));
        let model = Model::new(&cfg, w, source, device).context(name.to_string())?;
        Ok(Self {
            cfg,
            tokenizer,
            model,
            vocoder,
            voices,
            schedule: None,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.cfg.sample_rate as u32
    }

    /// The first is the default.
    pub fn voices(&self) -> Vec<String> {
        self.voices.iter().map(|v| v.name.clone()).collect()
    }

    /// Speak `text` as the published `stream` does, 0.32 s at a time. `on_block` returns
    /// whether to go on.
    pub fn speak_streaming(
        &mut self,
        text: &str,
        voice: Option<&str>,
        on_block: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<()> {
        self.speak_streaming_with(text, voice, &Options::streaming(), on_block)
    }

    /// [`Self::speak_streaming`] with options. A stream is one take and is not mastered.
    pub fn speak_streaming_with(
        &mut self,
        text: &str,
        voice: Option<&str>,
        opts: &Options,
        on_block: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<()> {
        opts.check()?;
        ensure!(
            opts.best_of == 1 && !opts.master,
            "a stream cannot choose between takes or master them"
        );
        let voice = self.voice(voice)?;
        for ids in self.prompts(text, voice, opts)? {
            let vocoder = &mut self.vocoder;
            vocoder.reset();
            let size = vocoder.frames() * self.cfg.feat;
            let mut pending = Vec::with_capacity(size);
            let mut stopped = false;
            let schedule = schedule(&mut self.model, &mut self.schedule, opts)?;
            let mut on_patch = |patches: &[Option<&[f32]>], last: bool| {
                pending.extend_from_slice(patches[0].unwrap_or_default());
                if last || pending.len() == size {
                    stopped = !on_block(&vocoder.decode(&pending)?);
                    pending.clear();
                }
                Ok(!stopped)
            };
            let start = &self.voices[voice].cache;
            takes(
                &mut self.model,
                &self.cfg,
                start,
                &ids,
                schedule,
                opts,
                &mut on_patch,
            )?;
            if stopped {
                break;
            }
        }
        Ok(())
    }

    /// All of `text`, as the published `generate` makes it: the best of some takes, mastered.
    pub fn speak(&mut self, text: &str, voice: Option<&str>, opts: &Options) -> Result<Vec<f32>> {
        opts.check()?;
        let voice = self.voice(voice)?;
        let mut audio = Vec::new();
        for ids in self.prompts(text, voice, opts)? {
            let mut takes = self.takes(&ids, voice, opts)?;
            let best = sound::choose(&takes, &self.voices[voice].average);
            audio.append(&mut takes[best].audio);
        }
        Ok(if opts.master {
            sound::master(&audio)
        } else {
            audio
        })
    }

    /// The takes [`Self::speak`] chooses from, for one prompt.
    pub fn takes(&mut self, ids: &[u32], voice: usize, opts: &Options) -> Result<Vec<Take>> {
        opts.check()?;
        let mut latents = vec![Vec::new(); opts.best_of];
        let schedule = schedule(&mut self.model, &mut self.schedule, opts)?;
        let start = &self.voices.get(voice).context("no such voice")?.cache;
        let mut on_patch = |patches: &[Option<&[f32]>], _: bool| {
            for (all, new) in latents.iter_mut().zip(patches) {
                all.extend_from_slice(new.unwrap_or_default());
            }
            Ok(true)
        };
        let ended = takes(
            &mut self.model,
            &self.cfg,
            start,
            ids,
            schedule,
            opts,
            &mut on_patch,
        )?;
        let mut out = Vec::new();
        for (latents, stopped) in latents.into_iter().zip(ended) {
            self.vocoder.reset();
            let mut audio = Vec::new();
            for block in latents.chunks(self.vocoder.frames() * self.cfg.feat) {
                audio.extend(self.vocoder.decode(block)?);
            }
            out.push(Take {
                latents,
                audio,
                stopped,
            });
        }
        Ok(out)
    }

    /// The number of a voice in [`Self::voices`].
    fn voice(&self, name: Option<&str>) -> Result<usize> {
        let Some(name) = name else {
            return Ok(0);
        };
        let at = self.voices.iter().position(|v| v.name == name);
        at.with_context(|| format!("no voice {name:?}, there are {:?}", self.voices()))
    }

    /// The tokens of each piece of `text`.
    fn prompts(&self, text: &str, voice: usize, opts: &Options) -> Result<Vec<Vec<u32>>> {
        ensure!(
            !tokenizer::squeeze(text).is_empty(),
            "nothing to say: the text is empty"
        );
        let tone = match opts.tone.words() {
            "" => String::new(),
            words => format!("({words})"),
        };
        // A piece of n tokens may take 6 n + 10 patches, and all must fit one cache.
        let room = self.model.longest() - self.voices[voice].cache.len;
        let most = (room / 7).saturating_sub(8 + self.tokenizer.encode(&tone).len());
        ensure!(most > 1, "the model has no room for text");
        let pieces = text::pieces(&self.tokenizer, text, opts.max_tokens.min(most));
        let prompt = |piece: String| {
            let mut ids = self.tokenizer.encode(&format!("{tone}{piece}"));
            ids.push(tokenizer::AUDIO_START);
            ids
        };
        Ok(pieces.into_iter().map(prompt).collect())
    }
}

fn schedule<'a>(
    model: &mut Model,
    kept: &'a mut Option<((usize, Guidance), Schedule)>,
    opts: &Options,
) -> Result<&'a Schedule> {
    let key = (opts.steps, opts.guidance);
    if kept.as_ref().is_none_or(|(k, _)| *k != key) {
        *kept = Some((key, model.schedule(opts.steps, |u| opts.guidance.at(u))?));
    }
    Ok(&kept.as_ref().expect("made above").1)
}

/// Make `opts.best_of` takes side by side. `on_patch` gets the next patch of each that has not
/// ended, and whether these are the last, and returns whether to go on. Returns which takes
/// ended by themselves.
fn takes(
    model: &mut Model,
    cfg: &Config,
    voice: &Cache,
    ids: &[u32],
    schedule: &Schedule,
    opts: &Options,
    on_patch: &mut dyn FnMut(&[Option<&[f32]>], bool) -> Result<bool>,
) -> Result<Vec<bool>> {
    let n = opts.best_of;
    let size = cfg.patch * cfg.feat;
    let rows = voice.len + ids.len();
    let room = model.longest().saturating_sub(rows + 1);
    let cap = (6 * ids.len().saturating_sub(1) + 10)
        .min(MOST_PATCHES)
        .min(room);
    ensure!(cap > 0, "the text is too long");
    model.prepare(n, rows + cap)?;
    let noise: Vec<Vec<f32>> = (0..n as u64)
        .map(|k| Noise::new(opts.seed.wrapping_add(k)).normal(cap * size))
        .collect();

    let (mut cache, mut state) = model.start(voice, ids, n)?;
    let mut patches = vec![0.0; n * size];
    let mut ended = vec![false; n];
    let mut lengths = Vec::new();
    let mut end = cap;
    for i in 0..cap {
        let noise: Vec<f32> = noise
            .iter()
            .flat_map(|x| &x[i * size..(i + 1) * size])
            .copied()
            .collect();
        patches = model.patch(&state, &patches, &noise, schedule)?;
        let running = ended.clone();
        for (k, ended) in ended.iter_mut().enumerate() {
            if !*ended && i > 2 && state.stops(k) {
                *ended = true;
                lengths.push(i as f64 + 1.0);
            }
        }
        // Takes much longer than half of the others have run away.
        if n > 1 && lengths.len() >= n.div_ceil(2) {
            lengths.sort_by(f64::total_cmp);
            let half = lengths.len() / 2;
            let median = match lengths.len() % 2 {
                1 => lengths[half],
                _ => (lengths[half - 1] + lengths[half]) / 2.0,
            };
            end = cap.min((median * 1.35) as usize + 4);
        }
        let last = ended.iter().all(|e| *e) || i + 1 >= end;
        let new: Vec<Option<&[f32]>> = (patches.chunks_exact(size).zip(&running))
            .map(|(p, done)| (!done).then_some(p))
            .collect();
        if !on_patch(&new, last)? || last {
            break;
        }
        state = model.feed(&mut cache, &patches)?;
    }
    Ok(ended)
}

/// Write the float weights in `files` as the GGUF file `path`, with the matrices of the
/// transformers quantized. Loading that file gives what quantizing at load gives.
#[cfg(not(target_family = "wasm"))]
pub fn quantize(files: &AssetSource, path: &std::path::Path, to: Precision) -> Result<()> {
    let w = Weights::new(files.read("model.safetensors")?, None)?;
    let packed = |name: &str| name.contains(".layers.") || name.contains(".embed_tokens.");
    w.write_quantized(path, to, packed)
}
