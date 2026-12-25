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

//! Phonon streaming text-to-speech (flow-matching transformer + Mimi decoder, 31M parameters) on RLX, for browsers and phones.
//!
//! ```no_run
//! # fn main() -> anyhow::Result<()> {
//! let files = rlx_core::AssetSource::from_path("phonon-31m-en");
//! let mut tts = rlx_phonon::Phonon::from_source(&files, rlx_runtime::Device::Cpu)?;
//! tts.speak_streaming("It costs $5.50.", None, &mut |block| {
//!     println!("{} samples", block.len());
//!     true
//! })?;
//! # Ok(())
//! # }
//! ```

#[cfg(not(target_family = "wasm"))]
pub mod cli;
pub mod config;
pub mod flow_lm;
mod graph;
pub mod mimi;
pub mod normalize;
pub mod text;
pub mod voice;
pub mod weights;

use anyhow::{Context, Result, anyhow, bail};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};
use rlx_core::AssetSource;
use rlx_core::sentencepiece::SentencePiece;
use rlx_runtime::Device;

use config::Config;
use flow_lm::{Cache, FlowLmModel};
use mimi::Decoder;
use voice::Voice;
use weights::Weights;

/// Checkpoint files, in the order they are looked for.
pub const WEIGHT_FILES: [&str; 3] = ["model.q8.gguf", "model.q4k.gguf", "model.safetensors"];

/// Latent frames per codec call, and so per audio block: 80 ms each.
const BLOCK_FRAMES: usize = 1;

/// How to read a text. The defaults are the reference runtime's.
#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    /// Variance of the noise the latents are made from.
    pub temperature: f32,
    pub seed: u64,
    /// Whole sentences are read together up to this many tokens.
    pub max_tokens_per_chunk: usize,
    /// Spell out numbers, dates, prices and symbols first.
    pub normalize: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            temperature: 0.3,
            seed: 4_242_424_242_424_242,
            max_tokens_per_chunk: text::MAX_TOKENS_PER_CHUNK,
            normalize: true,
        }
    }
}

/// A loaded model.
pub struct Phonon {
    cfg: Config,
    files: AssetSource,
    weights: String,
    tokenizer: SentencePiece,
    lm: FlowLmModel,
    mimi: Decoder,
    voices: Vec<voice::Entry>,
    /// The last voice used, already run through the transformer.
    primed: Option<(String, Cache)>,
}

impl Phonon {
    /// Load `config.json`, `tokenizer.model` and the first of [`WEIGHT_FILES`] there is.
    pub fn from_source(files: &AssetSource, device: Device) -> Result<Self> {
        let weights = WEIGHT_FILES
            .iter()
            .find(|f| files.exists(f))
            .ok_or_else(|| anyhow!("no weights found, looked for {WEIGHT_FILES:?}"))?;
        Self::from_source_with(files, weights, device)
    }

    /// Load with the weights in the file `weights`.
    pub fn from_source_with(files: &AssetSource, weights: &str, device: Device) -> Result<Self> {
        let cfg = Config::parse(&files.read_to_string("config.json")?)?;
        let tokenizer = SentencePiece::from_bytes(&files.read("tokenizer.model")?)
            .context("tokenizer.model")?;
        // A file cut between two pieces still reads, with fewer of them.
        let bins = cfg.flow_lm.n_bins;
        if tokenizer.len() != bins && tokenizer.len() != bins + 1 {
            bail!(
                "the tokenizer has {} pieces, the model {}",
                tokenizer.len(),
                bins
            );
        }
        let w = read_weights(files, weights)?;
        let mimi = Decoder::new(&cfg, &w, BLOCK_FRAMES, device).context("codec")?;
        let mut lm = FlowLmModel::new(&cfg, w, device).context("language model")?;
        lm.weights().check_all_used()?;
        lm.trim();
        Ok(Self {
            voices: voice::list(files)?,
            files: files.clone(),
            weights: weights.to_string(),
            cfg,
            tokenizer,
            lm,
            mimi,
            primed: None,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.cfg.mimi.sample_rate as u32
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// Voice names, the default first.
    pub fn voices(&self) -> Vec<String> {
        self.voices.iter().map(|v| v.name.clone()).collect()
    }

    /// Read `text`, handing out audio in blocks as it is made. `on_block` returns false to stop.
    pub fn speak_streaming(
        &mut self,
        text: &str,
        voice: Option<&str>,
        on_block: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<()> {
        self.speak_streaming_with(text, voice, &Options::default(), on_block)
    }

    /// Read `text` and return all of the audio.
    pub fn speak(&mut self, text: &str, voice: Option<&str>, opts: &Options) -> Result<Vec<f32>> {
        let mut audio = Vec::new();
        self.speak_streaming_with(text, voice, opts, &mut |block| {
            audio.extend_from_slice(block);
            true
        })?;
        Ok(audio)
    }

    /// The text split as it will be read.
    pub fn chunks(&self, text: &str, opts: &Options) -> Result<Vec<text::Chunk>> {
        let normal = match opts.normalize {
            true => normalize::normalize(text),
            false => text.to_string(),
        };
        text::chunks(&self.tokenizer, &normal, opts.max_tokens_per_chunk)
    }

    /// [`Self::speak_streaming`] with options.
    pub fn speak_streaming_with(
        &mut self,
        text: &str,
        voice: Option<&str>,
        opts: &Options,
        on_block: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<()> {
        if !(opts.temperature >= 0.0 && opts.temperature.is_finite()) {
            bail!("temperature is {}", opts.temperature);
        }
        let chunks = self.chunks(text, opts)?;
        let frame_rate = self.cfg.mimi.frame_rate;
        let mut cache = self.prime(voice)?;
        let voice_rows = cache.len;
        let rows = |c: &text::Chunk| voice_rows + c.tokens.len() + c.frame_budget(frame_rate);
        self.reserve(chunks.iter().map(rows).max().unwrap_or(0))?;

        let mut rng = StdRng::seed_from_u64(opts.seed);
        let noise = Normal::new(0f32, opts.temperature.sqrt()).map_err(|e| anyhow!("{e}"))?;
        let ldim = self.cfg.flow_lm.ldim;
        let fade = self.cfg.mimi.sample_rate / 50;
        for chunk in &chunks {
            cache.truncate(voice_rows);
            let rows = self.lm.embed(&chunk.tokens)?;
            self.lm.prefill(&mut cache, &rows)?;
            self.mimi.reset();
            let mut prev = self.lm.bos.clone();
            let mut pending = Vec::with_capacity(self.mimi.frames() * ldim);
            let mut made = 0;
            let mut left = None;
            for frame in 1..=chunk.frame_budget(frame_rate) {
                let noise: Vec<f32> = (0..ldim).map(|_| noise.sample(&mut rng)).collect();
                let step = self.lm.step(&mut cache, &prev, &noise)?;
                pending.extend_from_slice(&step.latent);
                prev = step.latent;
                // The frame that says the end, and a few more, are still spoken.
                left = match left {
                    Some(n) => Some(n - 1),
                    None => (step.eos > self.cfg.eos_threshold).then_some(chunk.frames_after_eos),
                };
                let last = left == Some(0) || frame == chunk.frame_budget(frame_rate);
                if last || pending.len() == self.mimi.frames() * ldim {
                    let mut audio = self.mimi.decode(&pending)?;
                    pending.clear();
                    fade_in(&mut audio, made, fade);
                    made += audio.len();
                    if !on_block(&audio) {
                        return Ok(());
                    }
                }
                if last {
                    break;
                }
            }
        }
        Ok(())
    }

    fn reserve(&mut self, rows: usize) -> Result<()> {
        self.lm
            .reserve(rows, || read_weights(&self.files, &self.weights))
    }

    /// The cache after the prompt of `voice`.
    fn prime(&mut self, voice: Option<&str>) -> Result<Cache> {
        let entry = match voice {
            None => self.voices.first(),
            Some(v) => (self.voices.iter().find(|e| e.name == v))
                .or_else(|| self.voices.iter().find(|e| e.id == v)),
        };
        let entry = entry.ok_or_else(|| match voice {
            Some(v) => anyhow!("no voice {v:?}, there are {:?}", self.voices()),
            None => anyhow!("the model has no voice file (default-voice.safetensors)"),
        })?;
        if let Some((name, cache)) = &self.primed
            && *name == entry.name
        {
            return Ok(cache.clone());
        }
        let name = entry.name.clone();
        let bytes = self.files.read(&entry.file)?;
        let (exts, d) = (&self.cfg.voice_exts, self.cfg.flow_lm.d_model);
        let rows = match voice::read(&bytes, exts, d, self.cfg.voice_dim)
            .with_context(|| entry.file.clone())?
        {
            Voice::Rows(rows) => rows,
            Voice::Latents(x) => self.lm.project_voice(&x, self.cfg.voice_dim)?,
        };
        self.reserve(rows.len() / d + 1)?;
        let mut cache = self.lm.new_cache();
        self.lm.prefill(&mut cache, &rows)?;
        self.primed = Some((name, cache.clone()));
        Ok(cache)
    }
}

fn read_weights(files: &AssetSource, name: &str) -> Result<Weights> {
    Weights::from_bytes(&files.read(name)?).with_context(|| name.to_string())
}

/// Raise the first `len` samples of a chunk from silence; `at` is where `audio` starts in it.
/// The decoder starts from zeros, which clicks.
fn fade_in(audio: &mut [f32], at: usize, len: usize) {
    for (i, x) in audio.iter_mut().enumerate().take(len.saturating_sub(at)) {
        let phase = std::f32::consts::PI * (at + i) as f32 / len as f32;
        *x *= 0.5 - 0.5 * phase.cos();
    }
}
