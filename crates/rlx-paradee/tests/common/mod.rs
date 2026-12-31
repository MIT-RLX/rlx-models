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

//! Reading reference files.
#![allow(dead_code)]

use std::collections::HashMap;
use std::path::Path;

use safetensors::{Dtype, SafeTensors};
use serde_json::Value;

pub struct Reference {
    pub floats: HashMap<String, Vec<f32>>,
    pub bytes: HashMap<String, Vec<u8>>,
    metadata: HashMap<String, String>,
}

impl Reference {
    pub fn read(path: &Path) -> Self {
        let data = std::fs::read(path).unwrap();
        let (_, header) = SafeTensors::read_metadata(&data).unwrap();
        let file = SafeTensors::deserialize(&data).unwrap();
        let (mut floats, mut bytes) = (HashMap::new(), HashMap::new());
        for (name, view) in file.tensors() {
            if view.dtype() == Dtype::F32 {
                let words = view.data().as_chunks::<4>().0;
                floats.insert(name, words.iter().map(|b| f32::from_le_bytes(*b)).collect());
            } else {
                bytes.insert(name, view.data().to_vec());
            }
        }
        Self {
            floats,
            bytes,
            metadata: header.metadata().clone().unwrap_or_default(),
        }
    }

    pub fn json(&self, name: &str) -> Value {
        serde_json::from_str(&self.metadata[name]).unwrap()
    }
}

/// Largest difference relative to the largest value.
pub fn error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "length");
    let top = want.iter().fold(1e-30f32, |m, v| m.max(v.abs()));
    let far = got.iter().zip(want).map(|(a, b)| (a - b).abs());
    far.fold(0.0, f32::max) / top
}
