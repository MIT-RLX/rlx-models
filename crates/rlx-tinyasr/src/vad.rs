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

//! Silero VAD: the probability of speech in every 32 ms.

use anyhow::{Context, Result};
use rlx_core::AssetSource;

use crate::net::{self, Net, Target, VAD_CHUNK, VAD_CONTEXT, VAD_HIDDEN};
use crate::pack::gunzip;

/// Samples a probability is for.
pub(crate) const CHUNK: usize = VAD_CHUNK;

/// Tells speech from silence.
pub(crate) enum Vad {
    /// Without a model everything counts as speech.
    None,
    Silero(Net),
    /// The probabilities themselves.
    #[cfg(test)]
    Given(Vec<f32>),
}

/// One stream's state.
#[derive(Clone)]
pub(crate) struct VadState {
    h: Vec<f32>,
    c: Vec<f32>,
    /// The end of the last chunk.
    before: Vec<f32>,
    /// Chunks so far.
    #[cfg(test)]
    at: usize,
}

impl VadState {
    pub fn new() -> VadState {
        VadState {
            h: vec![0.0; VAD_HIDDEN],
            c: vec![0.0; VAD_HIDDEN],
            before: vec![0.0; VAD_CONTEXT],
            #[cfg(test)]
            at: 0,
        }
    }
}

impl Vad {
    /// `silero_vad.onnx` or `silero_vad.onnx.gz` (v5 or v6), if it is there.
    pub fn open(files: &AssetSource, to: &Target) -> Result<Vad> {
        for name in ["silero_vad.onnx.gz", "silero_vad.onnx"] {
            if files.exists(name) {
                let raw = files.read(name)?;
                let net = gunzip(&raw).and_then(|b| net::silero(&b, to));
                return Ok(Vad::Silero(net.with_context(|| format!("read {name}"))?));
            }
        }
        Ok(Vad::None)
    }

    /// The model is there.
    pub fn listens(&self) -> bool {
        !matches!(self, Vad::None)
    }

    /// P(speech) in the next [`CHUNK`] samples.
    pub fn chunk(&mut self, st: &mut VadState, x: &[f32]) -> f32 {
        let net = match self {
            Vad::None => return 1.0,
            Vad::Silero(net) => net,
            #[cfg(test)]
            Vad::Given(p) => {
                st.at += 1;
                return p.get(st.at - 1).copied().unwrap_or(0.0);
            }
        };
        let mut all = std::mem::take(&mut st.before);
        all.extend_from_slice(x);
        st.before = x[CHUNK - VAD_CONTEXT..].to_vec();
        let mut out = net.run(&[("x", &all), ("h", &st.h), ("c", &st.c)]);
        st.c = out.swap_remove(2);
        st.h = out.swap_remove(1);
        out[0][0]
    }
}
