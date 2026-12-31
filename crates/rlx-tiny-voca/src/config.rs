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

//! Model settings, read from `config.json` and checked.

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

use crate::dizione::symbols::SYMBOLS;

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub sample_rate: usize,
    /// Samples an acoustic frame.
    pub hop: usize,
    pub f0_min: f32,
    pub f0_max: f32,
    pub pitch_reference_hz: f32,
    pub speakers: Vec<String>,
    pub channels: usize,
    pub heads: usize,
    pub feedforward: usize,
    /// Width of the depthwise convolutions.
    pub kernel: usize,
    pub encoder_layers: usize,
    pub prosody_layers: usize,
    pub acoustic_layers: usize,
    pub predictor_channels: usize,
    pub synth_fft: usize,
    pub synth_hop: usize,
    pub noise_fft: usize,
    pub noise_hop: usize,
    /// Orders of the complex cepstra.
    pub cep_causal: usize,
    pub cep_anti: usize,
    pub noise_cep: usize,
    /// Highest harmonic, as a part of the sample rate.
    pub harmonic_limit: f64,
    pub max_tokens: usize,
    pub max_frames: usize,
}

impl Config {
    /// From the whole file, or its `model` part alone.
    pub fn read(json: &Value) -> Result<Self> {
        for name in ["model_format", "format", "architecture"] {
            if let Some(format) = json[name].as_str().filter(|f| f.contains("kartoffel")) {
                bail!(
                    "{format} is not supported: the Kartoffel finetunes have another vocoder and \
                     front end than tiny-voca"
                );
            }
        }
        let model = if json["model"].is_object() {
            &json["model"]
        } else {
            json
        };
        let number = |name: &str| {
            let n = model[name].as_f64();
            n.with_context(|| format!("config.json: no number {name}"))
        };
        let size = |name: &str| {
            let n = model[name].as_u64().filter(|n| (1..1 << 24).contains(n));
            n.map(|n| n as usize)
                .with_context(|| format!("config.json: {name} must be a positive integer"))
        };
        let speakers = model["speakers"]
            .as_array()
            .context("config.json: no speakers")?;
        let speakers: Vec<String> = speakers
            .iter()
            .map(|s| {
                s.as_str()
                    .map(str::to_string)
                    .context("config.json: speakers")
            })
            .collect::<Result<_>>()?;
        let vocab = size("vocab_size")?;
        ensure!(
            vocab == SYMBOLS.len(),
            "config.json: a vocabulary of {vocab}, but the phone inventory has {}",
            SYMBOLS.len()
        );
        if let Some(name) = json["phonemizer"]["name"].as_str() {
            ensure!(
                name == "dizione",
                "config.json: the phonemizer {name:?} is not supported"
            );
        }
        let config = Self {
            sample_rate: size("sample_rate")?,
            hop: size("hop")?,
            f0_min: number("f0_min")? as f32,
            f0_max: number("f0_max")? as f32,
            pitch_reference_hz: number("pitch_reference_hz")? as f32,
            speakers,
            channels: size("channels")?,
            heads: size("heads")?,
            feedforward: size("feedforward")?,
            kernel: size("kernel")?,
            encoder_layers: size("encoder_layers")?,
            prosody_layers: size("prosody_layers")?,
            acoustic_layers: size("acoustic_layers")?,
            predictor_channels: size("predictor_channels")?,
            synth_fft: size("synth_fft")?,
            synth_hop: size("synth_hop")?,
            noise_fft: size("noise_fft")?,
            noise_hop: size("noise_hop")?,
            cep_causal: size("cep_causal")?,
            cep_anti: size("cep_anti")?,
            noise_cep: size("noise_cep")?,
            harmonic_limit: number("harmonic_limit")?,
            max_tokens: size("max_tokens")?,
            max_frames: size("max_frames")?,
        };
        config.check()?;
        Ok(config)
    }

    fn check(&self) -> Result<()> {
        ensure!(
            self.channels.is_multiple_of(self.heads)
                && (self.channels / self.heads).is_multiple_of(2),
            "config.json: channels must divide into heads of an even width"
        );
        ensure!(self.kernel % 2 == 1, "config.json: the kernel must be odd");
        ensure!(!self.speakers.is_empty(), "config.json: no speakers");
        for (fft, hop) in [
            (self.synth_fft, self.synth_hop),
            (self.noise_fft, self.noise_hop),
        ] {
            ensure!(
                fft == 4 * hop && self.hop.is_multiple_of(hop) && fft.is_power_of_two(),
                "config.json: a synthesis window of {fft} with a hop of {hop} is not supported"
            );
        }
        ensure!(
            self.cep_causal + self.cep_anti < self.synth_fft / 2
                && self.noise_cep < self.noise_fft / 2,
            "config.json: the cepstra are too long for their windows"
        );
        ensure!(
            0.0 < self.harmonic_limit && self.harmonic_limit < 0.5,
            "config.json: harmonic_limit"
        );
        ensure!(
            0.0 < self.f0_min && self.f0_min < self.f0_max && self.pitch_reference_hz > 0.0,
            "config.json: the pitch range"
        );
        ensure!(self.max_tokens > 12, "config.json: max_tokens");
        Ok(())
    }

    /// Outputs of the harmonic head: two cepstra and a gain a sub-frame.
    pub fn harmonic_outputs(&self) -> usize {
        self.cep_causal + self.cep_anti + self.hop / self.synth_hop
    }

    pub fn noise_outputs(&self) -> usize {
        self.noise_cep + self.hop / self.noise_hop
    }
}
