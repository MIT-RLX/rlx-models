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

//! NMFP — Neural Music Fingerprinting (Araz et al., ISMIR 2025,
//! <https://github.com/raraz15/neural-music-fp>) on RLX.
//!
//! One 128-d unit vector per 1 s of 8 kHz audio, robust to noise, room and
//! microphone responses; a recording is identified by searching a database
//! of those vectors for an aligned run ([`search`]).
//!
//! - [`config`]: the `config.yaml` released with each checkpoint.
//! - [`tf_bundle`]: reads the released TensorFlow checkpoint directly.
//! - [`weights`]: maps it onto the graph, deriving the architecture.
//! - [`frontend`] + [`model`]: mel-spectrogram and network, one RLX graph
//!   from samples to fingerprints, on any device.
//! - [`search`]: the reference's sequence search, exact.

pub mod audio;
pub mod cli;
pub mod config;
pub mod frontend;
pub mod index;
pub mod model;
pub mod search;
pub mod tf_bundle;
pub mod weights;

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use rlx_runtime::{CompileOptions, CompiledGraph, Session};

pub use config::NmfpConfig;
pub use model::Input;
pub use rlx_runtime::Device;
pub use search::{Database, Match};
pub use weights::{Arch, Weights};

/// Segments per graph run (the last run compiles for the remainder).
pub const DEFAULT_BATCH: usize = 64;

/// Fingerprints of one recording.
#[derive(Debug, Clone, PartialEq)]
pub struct Fingerprints {
    pub dim: usize,
    /// `rows × dim`, row-major, each row unit-norm.
    pub data: Vec<f32>,
    /// Hop between rows, in samples.
    pub hop: usize,
}

impl Fingerprints {
    pub fn rows(&self) -> usize {
        self.data.len() / self.dim
    }

    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.dim..(i + 1) * self.dim]
    }
}

/// A loaded fingerprinter.
pub struct Nmfp {
    pub config: NmfpConfig,
    weights: Weights,
    device: Device,
    batch: usize,
    compiled: HashMap<usize, CompiledGraph>,
}

impl Nmfp {
    /// A released model directory: `config.yaml`, `checkpoint`, `ckpt-*`.
    pub fn load(dir: &Path, device: Device) -> Result<Self> {
        let config = NmfpConfig::load(&weights::config_path(dir))?;
        let weights = Weights::load(dir, &config)?;
        Ok(Self::new(config, weights, device))
    }

    pub fn new(config: NmfpConfig, weights: Weights, device: Device) -> Self {
        Self {
            config,
            weights,
            device,
            batch: DEFAULT_BATCH,
            compiled: HashMap::new(),
        }
    }

    pub fn arch(&self) -> &Arch {
        &self.weights.arch
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// Segments per graph run.
    pub fn with_batch(mut self, batch: usize) -> Self {
        self.batch = batch.max(1);
        self
    }

    fn graph(&mut self, batch: usize) -> &mut CompiledGraph {
        let (cfg, w, device) = (&self.config, &self.weights, self.device);
        self.compiled.entry(batch).or_insert_with(|| {
            let g = model::build_graph(cfg, &w.arch, batch, Input::Audio, false);
            let mut c = compile(device, g);
            for (name, (v, _)) in &w.tensors {
                c.set_param(name, v);
            }
            c
        })
    }

    /// Fingerprints of `n` segments of exactly `segment_len` samples each,
    /// concatenated in `segments`.
    pub fn fingerprint_segments(&mut self, segments: &[f32]) -> Result<Vec<f32>> {
        let len = self.config.segment_len;
        ensure!(
            !segments.is_empty() && segments.len().is_multiple_of(len),
            "{} samples are not whole {len}-sample segments",
            segments.len()
        );
        let dim = self.weights.arch.emb_dim();
        let mut out = Vec::with_capacity(segments.len() / len * dim);
        for chunk in segments.chunks(self.batch * len) {
            let b = chunk.len() / len;
            let mut r = self.graph(b).run(&[("audio", chunk)]);
            ensure!(
                !r.is_empty() && r[0].len() == b * dim,
                "graph returned no fingerprints"
            );
            out.append(&mut r[0]);
        }
        Ok(out)
    }

    /// Fingerprints of a recording at the model's rate, one per
    /// `segment_len` window every `hop` samples; a trailing partial window is
    /// dropped, as in the reference's extraction.
    pub fn fingerprint(&mut self, audio: &[f32], hop: usize) -> Result<Fingerprints> {
        let segs = segment(audio, self.config.segment_len, hop)
            .context("recording shorter than one segment")?;
        Ok(Fingerprints {
            dim: self.weights.arch.emb_dim(),
            data: self.fingerprint_segments(&segs)?,
            hop,
        })
    }
}

/// Compile an NMFP graph for `device`, with strict f32 matmuls.
///
/// The frontend's DFT is a matmul, and CUDA's default TF32 (10-bit mantissa
/// inputs) moves the log-mel of quiet bands by 4.7e-3, 200 times its error in
/// f32. The conv tower is unaffected, but strictness is per graph.
pub fn compile(device: Device, graph: rlx_ir::Graph) -> CompiledGraph {
    let mut options = CompileOptions::new();
    options.exact_f32_matmul = true;
    Session::new(device).compile_with(graph, &options)
}

/// Consecutive `len`-sample windows every `hop` samples, concatenated; `None`
/// when `audio` is shorter than one window.
pub fn segment(audio: &[f32], len: usize, hop: usize) -> Option<Vec<f32>> {
    if audio.len() < len || hop == 0 {
        return None;
    }
    let n = (audio.len() - len) / hop + 1;
    let mut out = Vec::with_capacity(n * len);
    for i in 0..n {
        out.extend_from_slice(&audio[i * hop..i * hop + len]);
    }
    Some(out)
}

/// A mono recording at `rate` Hz, resampled (windowed sinc) to the model's
/// rate when it differs.
pub fn to_model_rate(cfg: &NmfpConfig, audio: Vec<f32>, rate: usize) -> Vec<f32> {
    if rate == cfg.sample_rate {
        audio
    } else {
        rlx_core::audio::resample_sinc(&audio, rate, cfg.sample_rate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_like_the_reference() {
        // nmfp/audio_processing/segmentation.py: N = (len − L) // H + 1, remainder dropped.
        let a: Vec<f32> = (0..12027).map(|i| i as f32).collect();
        let s = segment(&a, 8000, 4000).unwrap();
        assert_eq!(s.len(), 2 * 8000);
        assert_eq!((s[8000], s[15999]), (4000.0, 11999.0));
        assert!(segment(&a[..7999], 8000, 4000).is_none());
    }
}
