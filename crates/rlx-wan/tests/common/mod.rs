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

//! Fixtures of `scripts/wan_dump_reference.py` and the weights they were made with.

#![allow(dead_code)]

use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub type Shapes = BTreeMap<String, Vec<usize>>;

/// `n` values in [-1, 1) that depend on `name` alone, as the script makes them.
pub fn uniform(name: &str, n: usize) -> Vec<f64> {
    let seed = name.bytes().fold(0xCBF2_9CE4_8422_2325u64, |s, b| {
        (s ^ u64::from(b)).wrapping_mul(0x100_0000_01B3)
    });
    (1..=n as u64)
        .map(|i| {
            let mut z = seed.wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 40) as f64 / 8_388_608.0 - 1.0
        })
        .collect()
}

pub fn data(name: &str, n: usize) -> Vec<f32> {
    uniform(name, n).into_iter().map(|v| v as f32).collect()
}

/// The weight `name` of a tiny model.
pub fn synth(name: &str, shape: &[usize], seed: &str) -> Vec<f32> {
    let u = uniform(&format!("{seed}{name}"), shape.iter().product());
    let fan: usize = shape[1..].iter().product();
    let f: Box<dyn Fn(f64) -> f64> =
        if name.ends_with("gamma") || (shape.len() == 1 && name.ends_with(".weight")) {
            Box::new(|u| 1.0 + 0.2 * u)
        } else if name.ends_with(".bias") {
            Box::new(|u| 0.1 * u)
        } else if name.ends_with("scale_shift_table") || name.contains("relative_attention_bias") {
            Box::new(|u| 0.5 * u)
        } else if name == "shared.weight" {
            Box::new(|u| u)
        } else {
            let k = (3.0 / fan as f64).sqrt();
            Box::new(move |u| u * k)
        };
    u.into_iter().map(|u| f(u) as f32).collect()
}

pub struct Fixture {
    bytes: Vec<u8>,
    meta: std::collections::HashMap<String, String>,
}

impl Fixture {
    pub fn open(path: impl AsRef<Path>) -> Self {
        let bytes = std::fs::read(path.as_ref())
            .unwrap_or_else(|e| panic!("{}: {e}", path.as_ref().display()));
        let (_, m) = SafeTensors::read_metadata(&bytes).unwrap();
        let meta = m.metadata().clone().unwrap_or_default();
        Self { bytes, meta }
    }

    pub fn tiny(name: &str) -> Self {
        Self::open(fixture_path(&format!("{name}.safetensors")))
    }

    pub fn raw(&self, name: &str) -> (Dtype, Vec<usize>, Vec<u8>) {
        let st = SafeTensors::deserialize(&self.bytes).unwrap();
        let t = st.tensor(name).unwrap_or_else(|e| panic!("{name}: {e}"));
        (t.dtype(), t.shape().to_vec(), t.data().to_vec())
    }

    pub fn f32s(&self, name: &str) -> Vec<f32> {
        let (dtype, _, bytes) = self.raw(name);
        assert_eq!(dtype, Dtype::F32, "{name}");
        let words = bytes.as_chunks::<4>().0;
        words.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }

    pub fn ids(&self, name: &str) -> Vec<u32> {
        let (dtype, _, bytes) = self.raw(name);
        assert_eq!(dtype, Dtype::I64, "{name}");
        let words = bytes.as_chunks::<8>().0;
        words
            .iter()
            .map(|b| i64::from_le_bytes(*b) as u32)
            .collect()
    }

    pub fn has(&self, name: &str) -> bool {
        SafeTensors::deserialize(&self.bytes)
            .unwrap()
            .tensor(name)
            .is_ok()
    }

    pub fn shape(&self, name: &str) -> Vec<usize> {
        self.raw(name).1
    }

    pub fn meta(&self, key: &str) -> &str {
        &self.meta[key]
    }

    pub fn config(&self) -> Value {
        serde_json::from_str(self.meta("config")).unwrap()
    }

    /// Names and shapes of the reference module's own state.
    pub fn shapes(&self) -> Shapes {
        serde_json::from_str(self.meta("shapes")).unwrap()
    }
}

pub fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// A directory that is removed with the value.
pub struct TempDir(PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("rlx-wan-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub type Stored = (String, Dtype, Vec<usize>, Vec<u8>);

pub fn write_safetensors(path: &Path, tensors: &[Stored]) {
    let views = tensors
        .iter()
        .map(|(n, d, s, b)| (n.clone(), TensorView::new(*d, s.clone(), b).unwrap()));
    std::fs::write(path, safetensors::serialize(views, None).unwrap()).unwrap();
}

/// Tiny weights as safetensors entries.
pub fn stored(shapes: &Shapes, seed: &str) -> Vec<Stored> {
    shapes
        .iter()
        .map(|(n, s)| {
            (
                n.clone(),
                Dtype::F32,
                s.clone(),
                f32_bytes(&synth(n, s, seed)),
            )
        })
        .collect()
}

/// A component directory: `config.json` and one safetensors file.
pub fn write_component(dir: &Path, config: &Value, shapes: &Shapes, seed: &str) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    write_safetensors(&dir.join("model.safetensors"), &stored(shapes, seed));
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

#[track_caller]
pub fn close(what: &str, got: &[f32], want: &[f32], tolerance: f32) {
    let e = rel_err(got, want);
    println!("{what}: relative error {e:.2e}");
    assert!(e <= tolerance, "{what}: {e:.2e} over {tolerance:.0e}");
}
