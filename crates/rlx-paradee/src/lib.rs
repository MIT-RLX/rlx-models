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

//! Paradee multilingual text-to-speech (7.9M parameters, distilled from Kokoro) on RLX, for browsers and phones.

#[cfg(not(target_family = "wasm"))]
pub mod cli;
mod config;
mod english;
mod fft;
mod front;
mod graph;
mod network;
mod onnx;
mod pattern;
mod sound;
mod speller;
mod text;
mod weights;

use anyhow::{Context, Result, ensure};
use rlx_core::AssetSource;
use rlx_runtime::Device;

use front::Front;

pub use config::{Config, Language};
pub use network::{Frames, Network, Sizes};
pub use sound::{Synth, noise};

/// Weight files, the preferred one first.
const WEIGHTS: [&str; 4] = [
    "paradee_int8.onnx",
    "onnx/paradee_int8.onnx",
    "paradee.onnx",
    "onnx/paradee.onnx",
];

/// Phonemes the network takes at once.
const MOST: usize = 510;

/// How to speak.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// 0.25 to 4; 2 is twice as fast.
    pub speed: f32,
    /// Seed of the noise in the sound.
    pub seed: u64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            speed: 1.0,
            seed: 0,
        }
    }
}

impl Options {
    fn check(&self) -> Result<()> {
        ensure!(
            (0.25..=4.0).contains(&self.speed),
            "the speed {} is not in 0.25 to 4",
            self.speed
        );
        Ok(())
    }
}

/// A loaded voice model.
pub struct Paradee {
    config: Config,
    network: Network,
    synth: Synth,
    front: Front,
    weights: String,
    /// Speed and noise of what is spoken next.
    pub options: Options,
}

impl Paradee {
    /// Load the first weight file found: `paradee_int8.onnx` (8.5 MB) or `paradee.onnx`, here or
    /// in `onnx/`, with `config.json`.
    ///
    /// Reading text also needs, here or in `g2p/` and as they are or as `.gz`: `g2p.json` and
    /// `g2p.onnx`; for English, misaki's dictionaries `us_gold.json` and `us_silver.json` or
    /// `gb_gold.json` and `gb_silver.json`, and the folder `en_core_web_sm`. They are read when a
    /// language is first used, for the default voice here.
    pub fn from_source(files: &AssetSource, device: Device) -> Result<Self> {
        Self::with_weights(files, None, device)
    }

    /// The same with a weight file by name.
    pub fn with_weights(
        files: &AssetSource,
        weights: Option<&str>,
        device: Device,
    ) -> Result<Self> {
        let name = match weights {
            Some(name) => name,
            None => {
                let found = WEIGHTS.into_iter().find(|name| files.exists(name));
                found.with_context(|| format!("none of {} found", WEIGHTS.join(", ")))?
            }
        };
        let config = Config::read(&files.read_json("config.json")?)?;
        let network = Network::new(&config, &files.read(name)?, device)
            .with_context(|| format!("reading {name}"))?;
        let mut front = Front::new(files, device);
        let first = config.languages[0];
        if front.missing(first).is_empty() {
            front.prepare(first)?;
        }
        Ok(Self {
            front,
            synth: Synth::new(network.sizes()),
            network,
            config,
            weights: name.into(),
            options: Options::default(),
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Name of the weight file in use.
    pub fn weights(&self) -> &str {
        &self.weights
    }

    pub fn sample_rate(&self) -> u32 {
        self.config.sample_rate
    }

    /// Names of the voices, the default one first.
    pub fn voices(&self) -> Vec<String> {
        self.config.voices.clone()
    }

    pub fn network(&mut self) -> &mut Network {
        &mut self.network
    }

    fn voice(&self, name: Option<&str>) -> Result<usize> {
        let voices = &self.config.voices;
        let Some(name) = name else {
            return Ok(0);
        };
        let found = voices.iter().position(|v| v.eq_ignore_ascii_case(name));
        found.with_context(|| format!("no voice {name:?}; there are {}", voices.join(", ")))
    }

    /// Ids of the phonemes the model knows, with a pad at each end.
    pub fn tokens(&self, phonemes: &str) -> Vec<usize> {
        let known = phonemes.chars().filter_map(|c| self.config.vocab.get(&c));
        std::iter::once(0)
            .chain(known.copied())
            .chain([0])
            .collect()
    }

    /// The language of a voice.
    pub fn language(&self, voice: Option<&str>) -> Result<Language> {
        Ok(self.config.languages[self.voice(voice)?])
    }

    /// Load what reading text for `voice` needs, which its first sentence would do otherwise.
    pub fn prepare(&mut self, voice: Option<&str>) -> Result<()> {
        let language = self.language(voice)?;
        self.front.prepare(language)
    }

    /// The phonemes of each sentence of `text` in the language of `voice`.
    pub fn phonemize(&mut self, text: &str, voice: Option<&str>) -> Result<Vec<String>> {
        let language = self.language(voice)?;
        let sentences = front::sentences(text);
        let said = sentences.iter().map(|s| self.front.phonemes(s, language));
        said.collect()
    }

    /// Speak phonemes, long ones in pieces. `count` counts the pieces of a text, each with noise
    /// of its own. Returns whether to go on.
    fn pieces(
        &mut self,
        phonemes: &str,
        voice: usize,
        count: &mut u64,
        on_block: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<bool> {
        for piece in front::chunks(phonemes, MOST) {
            let tokens = self.tokens(&piece);
            // only the two pads
            if tokens.len() == 2 {
                continue;
            }
            let frames = self.network.run(&tokens, voice, self.options.speed)?;
            let seed = self.options.seed.wrapping_add(*count);
            let noise = noise(seed, Synth::samples(&frames));
            *count += 1;
            if !on_block(&self.synth.run(&frames, &noise)) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Speak `text` sentence by sentence. `on_block` gets the sound of each and returns whether
    /// to go on.
    pub fn speak_streaming(
        &mut self,
        text: &str,
        voice: Option<&str>,
        on_block: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<()> {
        self.options.check()?;
        let voice = self.voice(voice)?;
        let language = self.config.languages[voice];
        let mut count = 0;
        for sentence in front::sentences(text) {
            let phonemes = self.front.phonemes(&sentence, language)?;
            if !self.pieces(&phonemes, voice, &mut count, on_block)? {
                return Ok(());
            }
        }
        ensure!(count > 0, "nothing in the text could be read");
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

    /// Speak phonemes of Kokoro's alphabet, in any of the languages.
    pub fn speak_phonemes(&mut self, phonemes: &str, voice: Option<&str>) -> Result<Vec<f32>> {
        self.options.check()?;
        let voice = self.voice(voice)?;
        let (mut out, mut count) = (vec![], 0);
        self.pieces(phonemes, voice, &mut count, &mut |block| {
            out.extend_from_slice(block);
            true
        })?;
        ensure!(count > 0, "no phonemes that the model knows");
        Ok(out)
    }
}
