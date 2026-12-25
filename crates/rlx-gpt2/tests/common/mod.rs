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

//! Reading the reference files of `scripts/gpt2_dump_reference.py`.

use std::collections::HashMap;
use std::path::Path;

use safetensors::SafeTensors;

pub struct Reference {
    bytes: Vec<u8>,
    pub meta: HashMap<String, String>,
}

impl Reference {
    pub fn open(path: &Path) -> Self {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let (_, m) = SafeTensors::read_metadata(&bytes).expect("header");
        let meta = m.metadata().clone().unwrap_or_default();
        Self { bytes, meta }
    }

    pub fn tensors(&self) -> SafeTensors<'_> {
        SafeTensors::deserialize(&self.bytes).expect("safetensors")
    }

    fn words(&self, name: &str) -> Vec<[u8; 4]> {
        let t = self.tensors();
        let t = t.tensor(name).unwrap_or_else(|e| panic!("{name}: {e}"));
        t.data().as_chunks().0.to_vec()
    }

    pub fn f32s(&self, name: &str) -> Vec<f32> {
        self.words(name)
            .into_iter()
            .map(f32::from_le_bytes)
            .collect()
    }

    pub fn ids(&self, name: &str) -> Vec<u32> {
        self.words(name)
            .into_iter()
            .map(u32::from_le_bytes)
            .collect()
    }
}

/// Largest difference over the largest value of `want`.
pub fn rel_err(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    assert!(got.iter().all(|v| v.is_finite()));
    let d = got.iter().zip(want).map(|(a, b)| (a - b).abs());
    d.fold(0.0, f32::max) / want.iter().fold(0.0, |m, v| f32::max(m, v.abs()))
}
