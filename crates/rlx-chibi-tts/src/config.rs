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
//! Settings of the two models, from `config.json` or a GGUF file's keys, and their checks.

use anyhow::{Context, Result, ensure};
use serde_json::Value;

use crate::text::{DEVOICE, LAYOUT, PITCH_VALUES, SYMBOLS};

/// Reads named settings of one file.
struct Fields<'a>(&'a Value);

impl Fields<'_> {
    fn size(&self, name: &str) -> Result<usize> {
        let n = self.0[name].as_u64().filter(|n| (1..1 << 24).contains(n));
        n.map(|n| n as usize)
            .with_context(|| format!("config: {name} must be a positive integer"))
    }

    fn number(&self, name: &str) -> Result<f64> {
        let n = self.0[name].as_f64();
        n.with_context(|| format!("config: no number {name}"))
    }

    fn strings(&self, name: &str) -> Result<Vec<String>> {
        let list = self.0[name].as_array();
        let list = list.with_context(|| format!("config: no list {name}"))?;
        let text = |v: &Value| v.as_str().map(str::to_string);
        list.iter()
            .map(|v| text(v).with_context(|| format!("config: {name} holds other than text")))
            .collect()
    }

    fn text(&self, name: &str) -> Result<&str> {
        let text = self.0[name].as_str();
        text.with_context(|| format!("config: no text {name}"))
    }

    /// The kind of model and, in a `config.json`, its format. A setting not in `known` is an error.
    fn check(&self, model: &str, format: u64, known: &str) -> Result<()> {
        let found = self.text("model")?;
        ensure!(found == model, "config: the model is {found}, not {model}");
        if let Some(found) = self.0["format"].as_u64() {
            ensure!(
                found == format,
                "config: format {found} of {model} is not supported, only {format}"
            );
        }
        let identity = "format model name version license source data";
        for name in self.0.as_object().into_iter().flat_map(|o| o.keys()) {
            ensure!(
                identity
                    .split(' ')
                    .chain(known.split_whitespace())
                    .any(|k| k == name),
                "config: {name} is not a setting this version knows"
            );
        }
        Ok(())
    }
}

/// Every setting of chibi-tts; the last two lines are used in training only.
const VOICE_SETTINGS: &str = "
    input voices phase_noise phase_noise_start phase_noise_full phase_noise_smooth sample_rate hop
    f0_min f0_max pitch_reference_hz channels heads feedforward kernel encoder_layers
    prosody_layers acoustic_layers predictor_channels synth_fft synth_hop noise_fft noise_hop
    cep_causal cep_anti noise_cep harmonic_limit max_tokens max_frames
    step n_fft n_mels edge_lead edge_trail edge_threshold_db dropout mel_mean mel_scale
    energy_mean energy_scale";

/// Every setting of chibi-yomi; `dropout` is used in training only.
const YOMI_SETTINGS: &str = "
    d emb layers slot_layers heads ff k max_chars accent_layers accent_ff accent_max_moras
    activation layer_norm_eps layout chars tokens moras boundaries dropout";

/// Settings of chibi-tts.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub voices: Vec<String>,
    /// Radians of phase noise in the harmonic filter, for each voice.
    pub phase_noise: Vec<f32>,
    pub phase_noise_start: f32,
    pub phase_noise_full: f32,
    pub phase_noise_smooth: usize,
    pub sample_rate: usize,
    /// Samples of a frame.
    pub hop: usize,
    pub f0_min: f32,
    pub f0_max: f32,
    pub pitch_reference_hz: f32,
    pub channels: usize,
    pub heads: usize,
    pub feedforward: usize,
    /// Taps of the depthwise convolutions.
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
    pub fn read(json: &Value) -> Result<Self> {
        let f = Fields(json);
        f.check("chibi-tts", 1, VOICE_SETTINGS)?;
        let input = Fields(&json["input"]);
        for (name, want) in [("layout", LAYOUT), ("devoice", DEVOICE)] {
            let got = input.text(name)?;
            ensure!(got == want, "config: {name} {got} is not {want}");
        }
        ensure!(
            input.strings("symbols")? == SYMBOLS && input.size("pitch_values")? == PITCH_VALUES,
            "config: the model reads other symbols than {LAYOUT} has"
        );
        let noise = json["phase_noise"].as_array();
        let noise = noise.context("config: no list phase_noise")?;
        let noise = noise.iter().map(|v| v.as_f64().map(|v| v as f32));
        let config = Self {
            voices: f.strings("voices")?,
            phase_noise: noise
                .collect::<Option<_>>()
                .context("config: phase_noise holds other than numbers")?,
            phase_noise_start: f.number("phase_noise_start")? as f32,
            phase_noise_full: f.number("phase_noise_full")? as f32,
            phase_noise_smooth: f.number("phase_noise_smooth")? as usize,
            sample_rate: f.size("sample_rate")?,
            hop: f.size("hop")?,
            f0_min: f.number("f0_min")? as f32,
            f0_max: f.number("f0_max")? as f32,
            pitch_reference_hz: f.number("pitch_reference_hz")? as f32,
            channels: f.size("channels")?,
            heads: f.size("heads")?,
            feedforward: f.size("feedforward")?,
            kernel: f.size("kernel")?,
            encoder_layers: f.size("encoder_layers")?,
            prosody_layers: f.size("prosody_layers")?,
            acoustic_layers: f.size("acoustic_layers")?,
            predictor_channels: f.size("predictor_channels")?,
            synth_fft: f.size("synth_fft")?,
            synth_hop: f.size("synth_hop")?,
            noise_fft: f.size("noise_fft")?,
            noise_hop: f.size("noise_hop")?,
            cep_causal: f.size("cep_causal")?,
            cep_anti: f.size("cep_anti")?,
            noise_cep: f.size("noise_cep")?,
            harmonic_limit: f.number("harmonic_limit")?,
            max_tokens: f.size("max_tokens")?,
            max_frames: f.size("max_frames")?,
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<()> {
        ensure!(!self.voices.is_empty(), "config: no voices");
        ensure!(
            self.phase_noise.len() == self.voices.len()
                && self.phase_noise.iter().all(|v| (0.0..100.0).contains(v)),
            "config: phase_noise needs one value from 0 up for each voice"
        );
        ensure!(
            0.0 <= self.phase_noise_start
                && self.phase_noise_start < self.phase_noise_full
                && self.phase_noise_smooth <= 64,
            "config: the range or the smoothing of the phase noise"
        );
        ensure!(
            self.channels.is_multiple_of(self.heads)
                && (self.channels / self.heads).is_multiple_of(2),
            "config: channels must divide into heads of an even width"
        );
        ensure!(self.kernel % 2 == 1, "config: the kernel must be odd");
        for (fft, hop) in [
            (self.synth_fft, self.synth_hop),
            (self.noise_fft, self.noise_hop),
        ] {
            ensure!(
                fft == 4 * hop && self.hop.is_multiple_of(hop) && fft.is_power_of_two(),
                "config: a synthesis window of {fft} with a hop of {hop} is not supported"
            );
        }
        ensure!(
            self.cep_causal + self.cep_anti < self.synth_fft / 2
                && self.noise_cep < self.noise_fft / 2,
            "config: the cepstra are too long for their windows"
        );
        ensure!(
            0.0 < self.harmonic_limit && self.harmonic_limit < 0.5,
            "config: harmonic_limit"
        );
        ensure!(
            0.0 < self.f0_min && self.f0_min < self.f0_max && self.pitch_reference_hz > 0.0,
            "config: the range of the pitch"
        );
        ensure!(self.max_tokens > 16, "config: max_tokens");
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

/// Settings of chibi-yomi.
#[derive(Clone, Debug, PartialEq)]
pub struct YomiConfig {
    pub d: usize,
    pub emb: usize,
    pub layers: usize,
    pub slot_layers: usize,
    pub heads: usize,
    pub ff: usize,
    /// Kana slots of a character.
    pub k: usize,
    pub max_chars: usize,
    pub accent_layers: usize,
    pub accent_ff: usize,
    pub max_moras: usize,
    pub chars: Vec<String>,
    /// Kana by output of the reading head; the first is the blank.
    pub tokens: Vec<String>,
    pub moras: Vec<String>,
}

impl YomiConfig {
    pub fn read(json: &Value) -> Result<Self> {
        let f = Fields(json);
        f.check("chibi-yomi", 2, YOMI_SETTINGS)?;
        for (name, want) in [("layout", LAYOUT), ("activation", "relu")] {
            let got = f.text(name)?;
            ensure!(got == want, "config: {name} {got} is not {want}");
        }
        ensure!(
            f.number("layer_norm_eps")? as f32 == 1e-5,
            "config: layer_norm_eps must be 1e-5"
        );
        ensure!(
            f.strings("boundaries")? == ["", "/", "_"],
            "config: other boundaries than /, _ and none"
        );
        let config = Self {
            d: f.size("d")?,
            emb: f.size("emb")?,
            layers: f.size("layers")?,
            slot_layers: f.size("slot_layers")?,
            heads: f.size("heads")?,
            ff: f.size("ff")?,
            k: f.size("k")?,
            max_chars: f.size("max_chars")?,
            accent_layers: f.size("accent_layers")?,
            accent_ff: f.size("accent_ff")?,
            max_moras: f.size("accent_max_moras")?,
            chars: f.strings("chars")?,
            tokens: f.strings("tokens")?,
            moras: f.strings("moras")?,
        };
        ensure!(
            config.d.is_multiple_of(config.heads),
            "config: d must divide into heads"
        );
        for (name, list) in [("chars", &config.chars), ("moras", &config.moras)] {
            ensure!(
                list.starts_with(&["<pad>".into(), "<unk>".into()]),
                "config: {name} must start with <pad> and <unk>"
            );
        }
        ensure!(
            config.tokens.first().is_some_and(|t| t == "<blank>"),
            "config: tokens must start with <blank>"
        );
        Ok(config)
    }
}
