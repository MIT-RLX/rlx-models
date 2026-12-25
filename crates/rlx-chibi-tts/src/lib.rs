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
//! chibi-tts Japanese text-to-speech with the chibi-yomi reading model on RLX, for browsers and
//! phones.
//!
//! A text is cut into sentences. chibi-yomi, a small Transformer, reads each one into kana with
//! accents; rules turn them into phonemes with a pitch each and whisper some vowels. chibi-tts
//! predicts how long each phoneme lasts and, for every frame, the pitch and two filters. A pulse
//! train and noise, shaped by those filters, are the voice.

#[cfg(not(target_family = "wasm"))]
pub mod cli;
mod config;
mod files;
mod graph;
mod network;
mod reader;
pub mod reading;
mod sound;
pub mod text;
mod weights;

use anyhow::{Context, Result, ensure};
use rlx_core::AssetSource;
use rlx_runtime::Device;

pub use config::{Config, YomiConfig};
pub use files::Precision;
pub use network::{Frames, Network, Options};
pub use reader::{Logits, Reader, Reading};
pub use sound::Synth;
pub use weights::Weights;

use files::Checkpoint;
use text::Tokens;

/// The loudest sample returned; the model sometimes goes above 1.
const PEAK: f32 = 0.99;
/// Tokens kept free in an utterance, as in the reference.
const SPARE_TOKENS: usize = 12;

/// The loaded models.
pub struct ChibiTts {
    reader: Reader,
    network: Network,
    synth: Synth,
    weights: [String; 2],
    /// Speed, pitch and noise of what is spoken next.
    pub options: Options,
}

/// Scale `sound` down as a whole when it is louder than the limit.
fn limit(sound: &mut [f32]) {
    let loudest = sound.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    if loudest > PEAK {
        sound.iter_mut().for_each(|v| *v *= PEAK / loudest);
    }
}

impl ChibiTts {
    /// Load the smallest weights there are of each model: `chibi-tts-int4.gguf`, the int8 file or
    /// `model.safetensors` with `config.json`, the same of chibi-yomi, and `words.tsv`. Each may
    /// be in the root, in `chibi-tts/` or `chibi-yomi/`, or as the published repositories have it.
    pub fn from_source(files: &AssetSource, device: Device) -> Result<Self> {
        Self::with_precision(files, None, device)
    }

    /// The same with both models in one precision.
    pub fn with_precision(
        files: &AssetSource,
        precision: Option<Precision>,
        device: Device,
    ) -> Result<Self> {
        let voice = Checkpoint::open(files, "chibi-tts", precision)?;
        let yomi = Checkpoint::open(files, "chibi-yomi", precision)?;
        let config = Config::read(&voice.settings).with_context(|| voice.file.clone())?;
        let yomi_config = YomiConfig::read(&yomi.settings).with_context(|| yomi.file.clone())?;
        let dictionary = files::dictionary(files)?;
        Ok(Self {
            synth: Synth::new(&config),
            network: Network::new(config, voice.weights, device)?,
            reader: Reader::new(yomi_config, yomi.weights, &dictionary, device)?,
            weights: [voice.file, yomi.file],
            options: Options::default(),
        })
    }

    pub fn config(&self) -> &Config {
        self.network.config()
    }

    /// Names of the two weight files in use.
    pub fn weights(&self) -> &[String; 2] {
        &self.weights
    }

    pub fn sample_rate(&self) -> u32 {
        self.config().sample_rate as u32
    }

    /// Names of the voices, the default one first.
    pub fn voices(&self) -> Vec<String> {
        self.config().voices.clone()
    }

    pub fn network(&mut self) -> &mut Network {
        &mut self.network
    }

    /// The reading model, which also takes new English words.
    pub fn reader(&mut self) -> &mut Reader {
        &mut self.reader
    }

    fn voice(&self, name: Option<&str>) -> Result<usize> {
        let voices = &self.config().voices;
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
        let sound = frames.map(|f| self.synth.run(&f, voice, options.pitch_shift, seed));
        if let Some(sound) = &sound {
            ensure!(
                sound.iter().all(|v| v.is_finite()),
                "the voice made a sample that is not finite"
            );
        }
        Ok(sound)
    }

    /// The utterances of `text` one by one, unscaled.
    fn utterances(
        &mut self,
        text: &str,
        voice: Option<&str>,
        on_sound: &mut dyn FnMut(Vec<f32>) -> bool,
    ) -> Result<()> {
        self.options.check()?;
        self.voice(voice)?;
        let most = self.config().max_tokens - SPARE_TOKENS;
        let mut waiting = self.sentences(text);
        waiting.reverse();
        let mut spoken = 0;
        while let Some(piece) = waiting.pop() {
            let mut sound = None;
            match self.reader.read(&piece)? {
                Reading::Nothing => continue,
                Reading::TooLong => {}
                Reading::Read { layer1, .. } => {
                    if layer1.symbols.len() <= most {
                        sound = self.speak_tokens(&layer1.tokens()?, voice, spoken)?;
                    }
                }
            }
            let Some(sound) = sound else {
                let pieces = text::shorter(&piece);
                ensure!(!pieces.is_empty(), "{piece:?} is too long to speak");
                waiting.extend(pieces.into_iter().rev());
                continue;
            };
            spoken += 1;
            if !on_sound(sound) {
                return Ok(());
            }
        }
        ensure!(
            spoken > 0,
            "nothing in the text could be read: chibi-tts only reads Japanese"
        );
        Ok(())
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
        self.utterances(text, voice, &mut |mut sound| {
            limit(&mut sound);
            on_block(&sound)
        })
    }

    /// The whole of `text` at once, scaled down as a whole when it is louder than 0.99, as the
    /// reference does.
    pub fn speak(&mut self, text: &str, voice: Option<&str>) -> Result<Vec<f32>> {
        let mut out = vec![];
        self.utterances(text, voice, &mut |sound| {
            out.extend(sound);
            true
        })?;
        limit(&mut out);
        Ok(out)
    }
}
