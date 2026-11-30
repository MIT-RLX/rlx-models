// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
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

//! The `config.yaml` released next to every NMFP checkpoint: the audio and
//! mel-spectrogram settings the model was trained with. Only the `MODEL`
//! section matters at inference; `TRAIN` is ignored.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};

/// Inference settings from `config.yaml`.
#[derive(Debug, Clone, PartialEq)]
pub struct NmfpConfig {
    /// `MODEL.NAME`.
    pub name: String,
    /// `MODEL.AUDIO.FS` (Hz). The released models use 8000.
    pub sample_rate: usize,
    /// `MODEL.AUDIO.SEGMENT_DUR` in samples: one fingerprint per segment.
    pub segment_len: usize,
    /// `MODEL.INPUT.STFT_WIN`.
    pub n_fft: usize,
    /// `MODEL.INPUT.STFT_HOP`.
    pub stft_hop: usize,
    /// `MODEL.INPUT.F_MIN` / `F_MAX` (Hz).
    pub f_min: f64,
    pub f_max: f64,
    /// `MODEL.INPUT.N_MELS`.
    pub n_mels: usize,
    /// `MODEL.INPUT.DYNAMIC_RANGE` (dB) the log-mel is clipped to.
    pub dynamic_range: f32,
    /// `MODEL.INPUT.SCALE`: map `[-dynamic_range, 0]` dB to `[-1, 1]`.
    pub scale: bool,
    /// `MODEL.ARCHITECTURE.EMB_SZ`: fingerprint dimension.
    pub emb_dim: usize,
    /// `MODEL.ARCHITECTURE.BN`: only `layer_norm2d` (both released models).
    pub norm: String,
}

impl NmfpConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("parse {}", path.display()))
    }

    pub fn parse(text: &str) -> Result<Self> {
        let kv = flatten_yaml(text);
        let get = |k: &str| -> Result<&str> {
            kv.get(k)
                .map(String::as_str)
                .with_context(|| format!("missing {k}"))
        };
        let num = |k: &str| -> Result<f64> {
            get(k)?
                .parse::<f64>()
                .with_context(|| format!("{k}: not a number"))
        };
        let int = |k: &str| -> Result<usize> {
            let v = num(k)?;
            ensure!(v >= 0.0 && v.fract() == 0.0, "{k}: {v} is not a count");
            Ok(v as usize)
        };
        let sample_rate = int("MODEL.AUDIO.FS")?;
        let segment = num("MODEL.AUDIO.SEGMENT_DUR")? * sample_rate as f64;
        let cfg = Self {
            name: get("MODEL.NAME").unwrap_or("nmfp").to_string(),
            sample_rate,
            // The reference truncates: `int(fs * segment_duration)`.
            segment_len: segment as usize,
            n_fft: int("MODEL.INPUT.STFT_WIN")?,
            stft_hop: int("MODEL.INPUT.STFT_HOP")?,
            f_min: num("MODEL.INPUT.F_MIN")?,
            f_max: num("MODEL.INPUT.F_MAX")?,
            n_mels: int("MODEL.INPUT.N_MELS")?,
            dynamic_range: num("MODEL.INPUT.DYNAMIC_RANGE")? as f32,
            scale: match get("MODEL.INPUT.SCALE")?.to_ascii_lowercase().as_str() {
                "true" => true,
                "false" => false,
                v => bail!("MODEL.INPUT.SCALE: {v}"),
            },
            emb_dim: int("MODEL.ARCHITECTURE.EMB_SZ")?,
            norm: get("MODEL.ARCHITECTURE.BN")?.to_string(),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.norm == "layer_norm2d",
            "MODEL.ARCHITECTURE.BN = {}: only layer_norm2d is supported",
            self.norm
        );
        ensure!(
            self.stft_hop > 0 && self.n_fft.is_multiple_of(self.stft_hop),
            "STFT_WIN {} must be a multiple of STFT_HOP {}",
            self.n_fft,
            self.stft_hop
        );
        ensure!(
            self.n_fft.is_power_of_two(),
            "STFT_WIN {} is not 2^k",
            self.n_fft
        );
        ensure!(
            0.0 < self.f_min
                && self.f_min < self.f_max
                && self.f_max <= self.sample_rate as f64 / 2.0,
            "mel band {}..{} Hz outside 0..{} Hz",
            self.f_min,
            self.f_max,
            self.sample_rate / 2
        );
        ensure!(
            self.segment_len >= self.stft_hop,
            "segment shorter than a hop"
        );
        ensure!(self.dynamic_range > 0.0, "DYNAMIC_RANGE must be positive");
        Ok(())
    }

    /// STFT frames per segment. Essentia's `FrameGenerator` with
    /// `startFromZero=False` centres frame `k` on sample `k·hop` (zero padded
    /// both ends) and stops after the first frame centred past the end:
    /// `ceil(len / hop) + 1` (33 for one second at 8 kHz, hop 256).
    pub fn n_frames(&self) -> usize {
        self.segment_len.div_ceil(self.stft_hop) + 1
    }

    pub fn n_bins(&self) -> usize {
        self.n_fft / 2 + 1
    }
}

/// `a.b.c → value` for every scalar in an indentation-nested YAML mapping.
/// Lists, anchors and multi-line scalars are skipped — the NMFP config uses
/// them only in `TRAIN`, which inference does not read.
fn flatten_yaml(text: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let mut stack: Vec<(usize, String)> = Vec::new();
    for raw in text.lines() {
        let line = match raw.find(" #") {
            Some(i) => &raw[..i],
            None if raw.trim_start().starts_with('#') => "",
            None => raw,
        };
        let content = line.trim_start();
        if content.is_empty() || content.starts_with("- ") || content == "-" {
            continue;
        }
        let indent = line.len() - content.len();
        let Some((key, value)) = content.split_once(':') else {
            continue;
        };
        while stack.last().is_some_and(|(i, _)| *i >= indent) {
            stack.pop();
        }
        let path: Vec<&str> = stack
            .iter()
            .map(|(_, k)| k.as_str())
            .chain([key.trim()])
            .collect();
        let value = value.trim().trim_matches(|c| c == '"' || c == '\'');
        if value.is_empty() {
            stack.push((indent, key.trim().to_string()));
        } else {
            out.insert(path.join("."), value.to_string());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const RELEASED: &str = include_str!("../tests/fixtures/nmfp-triplet.config.yaml");

    #[test]
    fn parses_released_config() {
        let c = NmfpConfig::parse(RELEASED).unwrap();
        assert_eq!(c.name, "nmfp-triplet");
        assert_eq!((c.sample_rate, c.segment_len), (8000, 8000));
        assert_eq!((c.n_fft, c.stft_hop, c.n_mels), (1024, 256, 256));
        assert_eq!((c.f_min, c.f_max), (160.0, 4000.0));
        assert_eq!((c.dynamic_range, c.scale, c.emb_dim), (80.0, true, 128));
        // Measured from essentia 2.1b6 on an 8000-sample segment.
        assert_eq!(c.n_frames(), 33);
    }

    #[test]
    fn comments_and_nesting() {
        let kv = flatten_yaml(
            "A:\n  B: 1 # one\n  # gone\n  C:\n    D: x\n  E: 2\nF: [1]\nG:\n  - a\n  - b\n",
        );
        assert_eq!(kv["A.B"], "1");
        assert_eq!(kv["A.C.D"], "x");
        assert_eq!(kv["A.E"], "2");
        assert_eq!(kv["F"], "[1]");
        assert!(!kv.keys().any(|k| k.starts_with("G.")));
    }
}
