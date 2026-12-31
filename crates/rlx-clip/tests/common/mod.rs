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

//! Reading the dumps of `scripts/clip_dump_reference.py`.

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

    pub fn json<T: serde::de::DeserializeOwned>(&self, k: &str) -> T {
        serde_json::from_str(self.meta(k)).expect("metadata")
    }

    fn tensors(&self) -> SafeTensors<'_> {
        SafeTensors::deserialize(&self.bytes).expect("dump")
    }

    pub fn shape(&self, k: &str) -> Vec<usize> {
        self.tensors().tensor(k).expect("tensor").shape().to_vec()
    }

    pub fn bytes(&self, k: &str) -> Vec<u8> {
        let t = self.tensors();
        t.tensor(k).expect("tensor").data().to_vec()
    }

    pub fn floats(&self, k: &str) -> Vec<f32> {
        let t = self.tensors();
        let t = t.tensor(k).expect("tensor");
        assert_eq!(t.dtype(), Dtype::F32, "{k}");
        let b = t.data().as_chunks::<4>().0.iter();
        b.map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    }

    /// Rows of an i64 matrix.
    #[allow(dead_code)]
    pub fn ids(&self, k: &str) -> Vec<Vec<u32>> {
        let width = self.shape(k)[1];
        let b = self.bytes(k);
        let v: Vec<u32> = b
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        v.chunks_exact(width).map(<[u32]>::to_vec).collect()
    }

    /// The checkpoint stored as `model.*`.
    #[allow(dead_code)]
    pub fn weights(&self) -> HashMap<String, (Vec<f32>, Vec<usize>)> {
        let t = self.tensors();
        let names = t.names().into_iter().filter_map(|k| {
            let short = k.strip_prefix("model.")?;
            Some((short.to_string(), (self.floats(k), self.shape(k))))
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
