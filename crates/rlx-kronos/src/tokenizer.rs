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

//! The tokenizer: a candle to a pair of codes and back.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use rlx_core::validate_standard_device;
use rlx_runtime::Device;

use crate::config::{FEATURES, TokenizerConfig};
use crate::graph::{self, Size};
use crate::net::{Graphs, bucket, chunks, finite};
use crate::weights::{Manifest, Weights};

/// Most candles encoded or decoded at once: attention takes steps² memory.
pub const MAX_HISTORY: usize = 8192;

/// Codes of a batch of series, `[rows · steps]` each.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Codes {
    /// The coarse token.
    pub s1: Vec<u32>,
    /// The fine token.
    pub s2: Vec<u32>,
}

/// Transformer encoder and decoder around binary spherical quantization.
pub struct KronosTokenizer {
    cfg: TokenizerConfig,
    weights: Weights,
    device: Device,
    encoders: Graphs,
    decoders: Graphs,
}

impl KronosTokenizer {
    /// A folder with `config.json` and `model.safetensors`.
    pub fn load(dir: impl AsRef<Path>, device: Device) -> Result<Self> {
        let dir = dir.as_ref();
        let cfg = TokenizerConfig::from_file(dir.join("config.json"))?;
        let weights = Weights::open(dir, Manifest::tokenizer(&cfg))?;
        Self::new(cfg, weights, device)
    }

    /// From a safetensors file in memory.
    pub fn from_bytes(cfg: TokenizerConfig, file: Vec<u8>, device: Device) -> Result<Self> {
        let weights = Weights::from_bytes(file, Manifest::tokenizer(&cfg))?;
        Self::new(cfg, weights, device)
    }

    fn new(cfg: TokenizerConfig, weights: Weights, device: Device) -> Result<Self> {
        validate_standard_device("kronos", device)?;
        Ok(Self {
            cfg,
            weights,
            device,
            encoders: Graphs::default(),
            decoders: Graphs::default(),
        })
    }

    pub fn config(&self) -> &TokenizerConfig {
        &self.cfg
    }

    /// Checkpoint tensors that no graph reads, with the reason.
    pub fn unused_tensors(&self) -> Vec<(String, &'static str)> {
        let unused = Manifest::tokenizer(&self.cfg).unused;
        unused.into_iter().map(|(n, _, why)| (n, why)).collect()
    }

    fn check(rows: usize, len: usize, width: usize) -> Result<usize> {
        ensure!(rows > 0 && len > 0, "no candles");
        ensure!(
            len.is_multiple_of(rows * width),
            "{len} values are not {rows} series of {width} per candle"
        );
        let steps = len / (rows * width);
        ensure!(
            steps <= MAX_HISTORY,
            "{steps} candles; at most {MAX_HISTORY} fit in one pass"
        );
        Ok(steps)
    }

    /// Run `x [rows, steps, from]` through one of the graphs → `[rows, steps, to]`.
    fn run(&mut self, x: &[f32], [rows, steps]: [usize; 2], encode: bool) -> Result<Vec<f32>> {
        let bits = self.cfg.code_bits();
        let (from, to) = if encode {
            (FEATURES, bits)
        } else {
            (bits, FEATURES)
        };
        let (n, runs) = chunks(rows);
        // padding goes on the right, where no real candle sees it
        let size = Size {
            rows: n,
            steps: bucket(steps, MAX_HISTORY),
        };
        let (cfg, w, device) = (&self.cfg, &self.weights, self.device);
        let graph = if encode {
            let build = |s| graph::encoder(cfg, w, s, device);
            self.encoders.get(size, build)?
        } else {
            let build = |s| graph::decoder(cfg, w, s, device);
            self.decoders.get(size, build)?
        };
        let mut out = Vec::with_capacity(rows * steps * to);
        for run in runs {
            let mut padded = vec![0f32; n * size.steps * from];
            for (slot, r) in padded.chunks_exact_mut(size.steps * from).zip(run.clone()) {
                slot[..steps * from].copy_from_slice(&x[r * steps * from..][..steps * from]);
            }
            let y = graph.run(&[("x", &padded)]).into_iter().next();
            let y = y.context("the graph returned nothing")?;
            for row in y.chunks_exact(size.steps * to).take(run.len()) {
                out.extend_from_slice(&row[..steps * to]);
            }
        }
        finite(&out)?;
        Ok(out)
    }

    /// Codes of normalised candles `[rows, steps, 6]`.
    pub fn encode(&mut self, x: &[f32], rows: usize) -> Result<Codes> {
        let steps = Self::check(rows, x.len(), FEATURES)?;
        ensure!(x.iter().all(|v| v.is_finite()), "a candle is not finite");
        let z = self.run(x, [rows, steps], true)?;
        // A bit is the sign: the unit sphere before it and the scale after it change none.
        // Bit i of a token is worth 2^i.
        let token = |z: &[f32]| (0..z.len()).fold(0, |t, i| t | u32::from(z[i] > 0.0) << i);
        let halves = z.chunks_exact(self.cfg.code_bits());
        let pair = |z: &[f32]| {
            let (a, b) = z.split_at(self.cfg.s1_bits);
            (token(a), token(b))
        };
        let (s1, s2) = halves.map(pair).unzip();
        Ok(Codes { s1, s2 })
    }

    /// Normalised candles `[rows, steps, 6]` of the codes.
    pub fn decode(&mut self, codes: &Codes, rows: usize) -> Result<Vec<f32>> {
        let steps = Self::check(rows, codes.s1.len(), 1)?;
        ensure!(
            codes.s1.len() == codes.s2.len(),
            "s1 and s2 differ in length"
        );
        let half = self.cfg.s1_bits;
        let scale = 1.0 / (self.cfg.code_bits() as f64).sqrt() as f32;
        let mut x = Vec::with_capacity(codes.s1.len() * self.cfg.code_bits());
        for (&a, &b) in codes.s1.iter().zip(&codes.s2) {
            for t in [a, b] {
                ensure!(t >> half == 0, "token {t} is beyond {half} bits");
                x.extend((0..half).map(|i| if t >> i & 1 == 1 { scale } else { -scale }));
            }
        }
        self.run(&x, [rows, steps], false)
    }
}
