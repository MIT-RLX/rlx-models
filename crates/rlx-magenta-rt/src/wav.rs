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

//! Minimal RIFF/WAVE reading and writing (16-bit PCM or 32-bit float).

use anyhow::{Result, anyhow, bail};
use std::path::Path;

/// `(sample rate, interleaved stereo)`; mono is duplicated.
pub fn read_stereo(path: &Path) -> Result<(usize, Vec<f32>)> {
    let b = std::fs::read(path)?;
    if b.len() < 12 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        bail!("{} is not a RIFF/WAVE file", path.display());
    }
    let (mut fmt, mut data) = (None, None);
    let mut o = 12;
    while o + 8 <= b.len() {
        let len = u32::from_le_bytes(b[o + 4..o + 8].try_into()?) as usize;
        let body = &b[o + 8..(o + 8 + len).min(b.len())];
        match &b[o..o + 4] {
            b"fmt " => fmt = Some(body),
            b"data" => data = Some(body),
            _ => {}
        }
        o += 8 + len + (len & 1);
    }
    let (fmt, data) = (
        fmt.ok_or_else(|| anyhow!("no fmt chunk"))?,
        data.ok_or_else(|| anyhow!("no data chunk"))?,
    );
    let tag = u16::from_le_bytes([fmt[0], fmt[1]]);
    let ch = u16::from_le_bytes([fmt[2], fmt[3]]) as usize;
    let rate = u32::from_le_bytes(fmt[4..8].try_into()?) as usize;
    let bits = u16::from_le_bytes([fmt[14], fmt[15]]);
    let samples: Vec<f32> = match (tag, bits) {
        (1, 16) | (0xfffe, 16) => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|s| i16::from_le_bytes(*s) as f32 / 32768.0)
            .collect(),
        (3, 32) | (0xfffe, 32) => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|s| f32::from_le_bytes(*s))
            .collect(),
        _ => bail!("unsupported WAV format {tag} / {bits} bits"),
    };
    let stereo = match ch {
        1 => samples.iter().flat_map(|&s| [s, s]).collect(),
        2 => samples,
        _ => bail!("{ch} channels"),
    };
    Ok((rate, stereo))
}

/// 16-bit stereo WAV of interleaved samples in [-1, 1].
pub fn write_stereo(path: &Path, rate: usize, stereo: &[f32]) -> Result<()> {
    let data: Vec<u8> = stereo
        .iter()
        .flat_map(|&s| ((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes())
        .collect();
    let mut w = Vec::with_capacity(44 + data.len());
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&2u16.to_le_bytes());
    w.extend_from_slice(&(rate as u32).to_le_bytes());
    w.extend_from_slice(&(rate as u32 * 4).to_le_bytes());
    w.extend_from_slice(&4u16.to_le_bytes());
    w.extend_from_slice(&16u16.to_le_bytes());
    w.extend_from_slice(b"data");
    w.extend_from_slice(&(data.len() as u32).to_le_bytes());
    w.extend_from_slice(&data);
    std::fs::write(path, w)?;
    Ok(())
}
