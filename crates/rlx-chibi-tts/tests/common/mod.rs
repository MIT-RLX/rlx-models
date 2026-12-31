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

#![allow(dead_code)]

use std::collections::HashMap;

use rlx_chibi_tts::text::Tokens;
use rlx_chibi_tts::{Frames, Options, Weights};
use safetensors::SafeTensors;

/// Tensors by name and the metadata of a safetensors file.
pub struct Reference {
    pub tensors: HashMap<String, (Vec<usize>, Vec<f32>)>,
    pub metadata: HashMap<String, String>,
}

pub fn read(bytes: &[u8]) -> Reference {
    let file = SafeTensors::deserialize(bytes).unwrap();
    let (_, header) = SafeTensors::read_metadata(bytes).unwrap();
    let floats = |data: &[u8]| {
        let values = data.as_chunks::<4>().0.iter();
        values.map(|b| f32::from_le_bytes(*b)).collect()
    };
    Reference {
        tensors: file
            .tensors()
            .into_iter()
            .map(|(name, view)| (name, (view.shape().to_vec(), floats(view.data()))))
            .collect(),
        metadata: header.metadata().clone().unwrap_or_default(),
    }
}

impl Reference {
    pub fn get(&self, name: &str) -> &[f32] {
        &self.tensors[name].1
    }

    /// The tensors under `prefix`.
    pub fn weights(&self, prefix: &str) -> Weights {
        let mut out = Weights::default();
        for (name, (shape, data)) in &self.tensors {
            if let Some(name) = name.strip_prefix(prefix) {
                out.insert(name, shape.clone(), data.clone()).unwrap();
            }
        }
        out
    }

    pub fn cases(&self) -> usize {
        (0..)
            .take_while(|i| self.tensors.contains_key(&format!("case{i}.ids")))
            .count()
    }

    pub fn case(&self, i: usize) -> Case {
        let get = |name: &str| self.get(&format!("case{i}.{name}")).to_vec();
        let options = get("options");
        Case {
            tokens: Tokens {
                ids: get("ids").iter().map(|&v| v as u32).collect(),
                pitch: get("stress").iter().map(|&v| v as u8).collect(),
            },
            voice: options[0] as usize,
            options: Options {
                speed: options[1],
                pitch_shift: options[2],
                pitch_range: options[3],
                seed: options[4] as u64,
            },
            durations: get("durations").iter().map(|&v| v as usize).collect(),
            prosody: get("prosody"),
            harmonic: get("harmonic"),
            noise: get("noise"),
            audio: get("audio"),
        }
    }
}

pub struct Case {
    pub tokens: Tokens,
    pub voice: usize,
    pub options: Options,
    pub durations: Vec<usize>,
    pub prosody: Vec<f32>,
    pub harmonic: Vec<f32>,
    pub noise: Vec<f32>,
    pub audio: Vec<f32>,
}

/// Largest difference over the largest reference value.
pub fn error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let worst = got
        .iter()
        .zip(want)
        .fold(0.0f32, |m, (g, w)| m.max((g - w).abs()));
    worst / scale
}

/// Signal to error in dB. Of sound, for its largest error is at the peak of a pulse, where a
/// rounding of the phase counts a hundredfold.
pub fn snr(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let power = |v: &mut dyn Iterator<Item = f32>| v.map(|v| (v as f64).powi(2)).sum::<f64>();
    let wrong = power(&mut got.iter().zip(want).map(|(g, w)| g - w));
    10.0 * (power(&mut want.iter().copied()) / wrong.max(1e-30)).log10()
}

impl Case {
    /// What the reference's network returned.
    pub fn frames(&self) -> Frames {
        let last = self.durations.len() - 1;
        Frames {
            edges: [self.durations[0], self.durations[last]],
            durations: self.durations.clone(),
            count: self.durations.iter().sum(),
            prosody: self.prosody.clone(),
            harmonic: self.harmonic.clone(),
            noise: self.noise.clone(),
        }
    }
}

/// Errors of the prosody and of the two filter heads.
pub fn errors(frames: &Frames, case: &Case) -> [f32; 3] {
    assert_eq!(frames.durations, case.durations);
    [
        error(&frames.prosody, &case.prosody),
        error(&frames.harmonic, &case.harmonic),
        error(&frames.noise, &case.noise),
    ]
}
