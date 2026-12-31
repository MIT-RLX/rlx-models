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

//! Reading the reference files `scripts/bart_dump_reference.py` writes.

use safetensors::{Dtype, SafeTensors};

pub struct Reference<'a>(pub SafeTensors<'a>);

impl Reference<'_> {
    pub fn f32s(&self, name: &str) -> Vec<f32> {
        let t = self.0.tensor(name).unwrap();
        assert_eq!(t.dtype(), Dtype::F32, "{name}");
        let (words, _) = t.data().as_chunks::<4>();
        words.iter().map(|&b| f32::from_le_bytes(b)).collect()
    }

    pub fn u32s(&self, name: &str) -> Vec<u32> {
        let t = self.0.tensor(name).unwrap();
        assert_eq!(t.dtype(), Dtype::I32, "{name}");
        let (words, _) = t.data().as_chunks::<4>();
        words
            .iter()
            .map(|&b| i32::from_le_bytes(b).try_into().unwrap())
            .collect()
    }

    pub fn shape(&self, name: &str) -> Vec<usize> {
        self.0.tensor(name).unwrap().shape().to_vec()
    }
}

pub fn metadata(bytes: &[u8], key: &str) -> String {
    let (_, m) = SafeTensors::read_metadata(bytes).unwrap();
    m.metadata().as_ref().unwrap()[key].clone()
}

/// Largest absolute difference over the largest reference magnitude.
pub fn rel_err(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let max = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let diff = got.iter().zip(want).map(|(a, b)| (a - b).abs());
    // The first NaN stays: no comparison with one holds.
    let largest = |m: f32, v| if m.is_nan() || v <= m { m } else { v };
    diff.fold(0.0f32, largest) / max
}
