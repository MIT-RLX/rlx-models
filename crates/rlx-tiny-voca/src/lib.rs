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

//! tiny-voca English text-to-speech (4.5M parameters, 24 kHz) on RLX, for browsers and phones.
//!
//! Plain text goes through a port of the dizione phonemizer (rules, a dictionary, a small model
//! for unknown words), then two graphs: tokens to durations, frames to pitch and filter
//! parameters. A pulse train and noise, shaped by those filters, are the voice.

#[cfg(not(target_family = "wasm"))]
pub mod cli;
mod config;
pub mod dizione;
mod files;
mod graph;
mod network;
mod pattern;
mod sound;
mod text;
mod weights;

use anyhow::{Context, Result, ensure};
use rlx_core::AssetSource;
use rlx_runtime::Device;

pub use config::Config;
pub use network::{Frames, Network, Options};
pub use sound::Synth;
pub use weights::Weights;

use dizione::Phonemizer;
use dizione::symbols::Tokens;
use files::Files;

/// The loudest sample returned; the model sometimes goes above 1.
const PEAK: f32 = 0.99;
/// Tokens kept free in an utterance, as in the reference.
const SPARE_TOKENS: usize = 12;

/// A loaded voice model.
pub struct TinyVoca {
    phonemizer: Phonemizer,
    network: Network,
    synth: Synth,
    weights: String,
    /// Speed, pitch and noise of what is spoken next.
    pub options: Options,
}

impl TinyVoca {
    /// Load the first weight file found: `tiny-voca-js.gguf` (8 MB, complete in itself), another
    /// GGUF of the release, or `tiny-voca.pt` with `config.json` and `phonemizer/` beside it.
    pub fn from_source(files: &AssetSource, device: Device) -> Result<Self> {
        Self::with_weights(files, None, device)
    }

    /// The same with a weight file by name.
    pub fn with_weights(
        files: &AssetSource,
        weights: Option<&str>,
        device: Device,
    ) -> Result<Self> {
        let files = Files::open(files, weights)?;
        let config = Config::read(&files.json("config.json")?)?;
        Ok(Self {
            synth: Synth::new(&config),
            network: Network::new(config, files.model()?, device)?,
            phonemizer: Phonemizer::new(&files, device)?,
            weights: files.name,
            options: Options::default(),
        })
    }

    pub fn config(&self) -> &Config {
        self.network.config()
    }

    /// Name of the weight file in use.
    pub fn weights(&self) -> &str {
        &self.weights
    }

    pub fn sample_rate(&self) -> u32 {
        self.config().sample_rate as u32
    }

    /// Names of the voices, the default one first.
    pub fn voices(&self) -> Vec<String> {
        self.config().speakers.clone()
    }

    pub fn network(&mut self) -> &mut Network {
        &mut self.network
    }

    pub fn phonemizer(&mut self) -> &mut Phonemizer {
        &mut self.phonemizer
    }

    fn voice(&self, name: Option<&str>) -> Result<usize> {
        let voices = &self.config().speakers;
        let Some(name) = name else {
            return Ok(0);
        };
        let found = voices.iter().position(|v| v.eq_ignore_ascii_case(name));
        found.with_context(|| format!("no voice {name:?}; there are {}", voices.join(", ")))
    }

    /// The sentences `text` is spoken in.
    pub fn sentences(&self, text: &str) -> Vec<String> {
        text::sentences(&text::finished(text))
    }

    /// One utterance from its tokens, not scaled; `None` when it needs more frames than the
    /// model has. `index` counts the utterances of a text, each with noise of its own.
    pub fn speak_tokens(
        &mut self,
        tokens: &Tokens,
        voice: Option<&str>,
        index: usize,
    ) -> Result<Option<Vec<f32>>> {
        let voice = self.voice(voice)?;
        let options = self.options;
        let frames = self.network.run(tokens, voice, &options)?;
        let seed = options.seed.wrapping_add(index as u64);
        Ok(frames.map(|f| self.synth.run(&f, options.pitch_shift, seed)))
    }

    /// Speak `text` sentence by sentence. `on_block` gets the sound of each as soon as it is ready
    /// and returns false to stop. A sentence with nothing to pronounce is skipped; a text with
    /// none is an error. A sentence louder than 0.99 is scaled down as a whole.
    pub fn speak_streaming(
        &mut self,
        text: &str,
        voice: Option<&str>,
        on_block: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<()> {
        self.options.check()?;
        self.voice(voice)?;
        let most = self.config().max_tokens - SPARE_TOKENS;
        let mut waiting = self.sentences(text);
        waiting.reverse();
        let mut spoken = 0;
        while let Some(piece) = waiting.pop() {
            let Some(tokens) = self.phonemizer.phonemize(&piece)? else {
                continue;
            };
            let sound = if tokens.len() <= most {
                self.speak_tokens(&tokens, voice, spoken)?
            } else {
                None
            };
            let Some(mut sound) = sound else {
                let pieces = text::shorter(&piece);
                let start = || piece.chars().take(40).collect::<String>();
                ensure!(
                    !pieces.is_empty(),
                    "one word is too long to speak: {:?}",
                    start()
                );
                waiting.extend(pieces.into_iter().rev());
                continue;
            };
            spoken += 1;
            let loudest = sound.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            if loudest > PEAK {
                sound.iter_mut().for_each(|v| *v *= PEAK / loudest);
            }
            if !on_block(&sound) {
                return Ok(());
            }
        }
        ensure!(
            spoken > 0,
            "nothing in the text could be read: tiny-voca only reads English"
        );
        Ok(())
    }

    /// The whole of `text` at once.
    pub fn speak(&mut self, text: &str, voice: Option<&str>) -> Result<Vec<f32>> {
        let mut out = vec![];
        self.speak_streaming(text, voice, &mut |block| {
            out.extend_from_slice(block);
            true
        })?;
        Ok(out)
    }
}
