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

//! Reading references written by `scripts/segformer_dump_reference.py`.

use std::collections::HashMap;
use std::path::Path;

use safetensors::SafeTensors;
use serde_json::Value;

pub struct Reference {
    bytes: Vec<u8>,
}

impl Reference {
    pub fn open(path: &Path) -> Self {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        Self { bytes }
    }

    pub fn tensors(&self) -> SafeTensors<'_> {
        SafeTensors::deserialize(&self.bytes).expect("safetensors")
    }

    /// A JSON value of the file's metadata.
    pub fn meta(&self, key: &str) -> Value {
        let (_, m) = SafeTensors::read_metadata(&self.bytes).expect("header");
        let m: &HashMap<String, String> = m.metadata().as_ref().expect("metadata");
        serde_json::from_str(&m[key]).expect("json")
    }

    pub fn floats(&self, key: &str) -> Vec<f32> {
        let t = self.tensors();
        let t = t.tensor(key).unwrap_or_else(|e| panic!("{key}: {e}"));
        assert_eq!(t.dtype(), safetensors::Dtype::F32, "{key}");
        let four = t.data().as_chunks().0;
        four.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }

    pub fn has(&self, key: &str) -> bool {
        self.tensors().tensor(key).is_ok()
    }

    /// Bytes and shape of a `u8` tensor.
    pub fn bytes(&self, key: &str) -> (Vec<u8>, Vec<usize>) {
        let t = self.tensors();
        let t = t.tensor(key).unwrap_or_else(|e| panic!("{key}: {e}"));
        assert_eq!(t.dtype(), safetensors::Dtype::U8, "{key}");
        (t.data().to_vec(), t.shape().to_vec())
    }

    pub fn shape(&self, key: &str) -> Vec<usize> {
        let t = self.tensors();
        let t = t.tensor(key).unwrap_or_else(|e| panic!("{key}: {e}"));
        t.shape().to_vec()
    }
}

/// Largest difference over the largest reference value.
pub fn relative(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    assert!(got.iter().all(|v| v.is_finite()));
    let d = got
        .iter()
        .zip(want)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    d / want.iter().fold(0f32, |m, v| m.max(v.abs()))
}
