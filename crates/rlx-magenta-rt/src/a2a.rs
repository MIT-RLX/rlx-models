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

//! Audio-to-audio conditioning, as the release's streaming `generate`:
//! per 40 ms frame the encoder reads 24 tokens
//!
//! ```text
//! 12 MusicCoCa style (first `style_levels` kept) | 8 input SpectroStream
//! levels | role | guidance tokens for style / audio / role
//! ```
//!
//! Every token is offset by 7 (6 = masked); the three guidance tokens bin
//! their scales (style and role: −1 … 4 in steps of 0.2, audio: 0 … 2 in
//! steps of 0.1) and are offset by 6. Guidance is conditioning, not a second
//! batch row: the released model runs one row per frame.

use crate::depthformer::{self, Depthformer, Stream};
use anyhow::{Result, bail};

/// Target roles, in the order the checkpoint was trained with.
pub const ROLES: [&str; 7] = [
    "bass",
    "drums",
    "other",
    "bass+drums",
    "bass+other",
    "drums+other",
    "bass+drums+other",
];

/// Input SpectroStream levels the encoder reads.
pub const INPUT_LEVELS: usize = 8;

/// What to accompany with what.
#[derive(Clone, Debug)]
pub struct Conditioning {
    /// MusicCoCa tokens of the style, if any.
    pub style: Option<[u32; 12]>,
    /// Style levels kept (the rest are masked); the release uses 6.
    pub style_levels: usize,
    /// Index into [`ROLES`], if any.
    pub role: Option<usize>,
    pub cfg_style: f32,
    pub cfg_audio: f32,
    pub cfg_role: f32,
}

impl Default for Conditioning {
    /// The release's defaults: guidance 3 / 1 / 2, six style levels.
    fn default() -> Self {
        Self {
            style: None,
            style_levels: 6,
            role: None,
            cfg_style: 3.0,
            cfg_audio: 1.0,
            cfg_role: 2.0,
        }
    }
}

/// `round((clamp(v) − min) / step)` with Python's ties-to-even.
fn guidance_token(v: f32, step: f64, max_bin: u32, min: f64) -> u32 {
    let hi = min + step * max_bin as f64;
    let c = (v as f64).clamp(min, hi);
    (((c - min) / step).round_ties_even() as i64).clamp(0, max_bin as i64) as u32 + 6
}

impl Conditioning {
    /// Index of a role name.
    pub fn role_index(name: &str) -> Result<usize> {
        match ROLES.iter().position(|r| *r == name) {
            Some(i) => Ok(i),
            None => bail!("unknown role {name:?}; one of {ROLES:?}"),
        }
    }

    /// Encoder tokens of a frame, given its input SpectroStream codes
    /// (`None` masks the input).
    pub fn row(&self, audio: Option<&[u32]>) -> [u32; 24] {
        let mut r = [6u32; 24];
        if let Some(s) = self.style {
            for k in 0..self.style_levels.min(12) {
                r[k] = s[k] + 7;
            }
        }
        if let Some(a) = audio {
            for k in 0..INPUT_LEVELS {
                r[12 + k] = a[k] + 7;
            }
        }
        if let Some(role) = self.role {
            r[20] = role as u32 + 7;
        }
        r[21] = guidance_token(self.cfg_style, 0.2, 25, -1.0);
        r[22] = guidance_token(self.cfg_audio, 0.1, 20, 0.0);
        r[23] = guidance_token(self.cfg_role, 0.2, 25, -1.0);
        r
    }
}

/// Generates one frame of output codes (12 levels, 0 … 1023) per frame of
/// input codes (`[T, ≥ 8]`, `levels` per frame), or `frames` frames with the
/// input masked when `input` is `None`.
pub fn accompany(
    df: &mut Depthformer,
    stream: &mut Stream,
    cond: &Conditioning,
    input: Option<(&[u32], usize)>,
    frames: usize,
    mut progress: impl FnMut(usize),
) -> Result<Vec<u32>> {
    let n = match input {
        Some((codes, levels)) => {
            if levels < INPUT_LEVELS {
                bail!("input codes need ≥ {INPUT_LEVELS} levels, got {levels}");
            }
            codes.len() / levels
        }
        None => frames,
    };
    let mut out = Vec::with_capacity(n * depthformer::LEVELS);
    for f in 0..n {
        let audio = input.map(|(c, l)| &c[f * l..f * l + INPUT_LEVELS]);
        let ids = df.step(stream, &cond.row(audio), None)?;
        out.extend(
            ids.iter()
                .map(|&id| (id - depthformer::RESERVED as u32) % depthformer::CODEBOOK as u32),
        );
        progress(f);
    }
    Ok(out)
}
