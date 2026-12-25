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

//! Reading the dumps of `scripts/clap_dump_reference.py`.

use std::collections::HashMap;
use std::path::Path;

use rlx_core::weight_map::WeightMap;
use safetensors::{Dtype, SafeTensors};

pub struct Dump {
    bytes: Vec<u8>,
    meta: HashMap<String, String>,
}

impl Dump {
    pub fn open(path: &Path) -> Self {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let (_, head) = SafeTensors::read_metadata(&bytes).expect("header");
        let meta = head.metadata().clone().unwrap_or_default();
        Self { bytes, meta }
    }

    #[allow(dead_code)] // tests/parity.rs has its own path
    pub fn fixture(name: &str) -> Self {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        Self::open(&dir.join(format!("{name}.safetensors")))
    }

    pub fn meta(&self, k: &str) -> &str {
        &self.meta[k]
    }

    fn tensors(&self) -> SafeTensors<'_> {
        SafeTensors::deserialize(&self.bytes).expect("dump")
    }

    pub fn floats(&self, k: &str) -> Vec<f32> {
        let t = self.tensors();
        let t = t.tensor(k).unwrap_or_else(|e| panic!("{k}: {e}"));
        assert_eq!(t.dtype(), Dtype::F32, "{k}");
        let four = t.data().as_chunks::<4>().0;
        four.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }

    /// The checkpoint stored as `model.*`.
    #[allow(dead_code)]
    pub fn weights(&self) -> HashMap<String, (Vec<f32>, Vec<usize>)> {
        let t = self.tensors();
        let names = t.names().into_iter().filter_map(|k| {
            let short = k.strip_prefix("model.")?;
            let shape = t.tensor(k).expect("tensor").shape().to_vec();
            Some((short.to_string(), (self.floats(k), shape)))
        });
        names.collect()
    }

    #[allow(dead_code)]
    pub fn weight_map(&self) -> WeightMap {
        WeightMap::from_tensors(self.weights())
    }
}

/// Largest difference, relative to the largest reference value.
pub fn error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    assert!(got.iter().all(|v| v.is_finite()));
    let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let d = got.iter().zip(want).map(|(a, b)| (a - b).abs());
    d.fold(0f32, f32::max) / top
}
