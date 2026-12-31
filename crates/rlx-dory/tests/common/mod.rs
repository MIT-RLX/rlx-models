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

//! The small random models of `scripts/dory_dump_reference.py`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;

pub const DORY2: &[u8] = include_bytes!("../fixtures/dory2.safetensors");
/// Tied embeddings, no adapter or input mixing, one update per token, square states.
pub const PLAIN: &[u8] = include_bytes!("../fixtures/dory2_plain.safetensors");
/// States wider than the keys.
pub const WIDE: &[u8] = include_bytes!("../fixtures/dory2_wide.safetensors");
pub const DORY1: &[u8] = include_bytes!("../fixtures/dory1.safetensors");

/// Largest error allowed, relative to the largest reference value.
pub const TOL: f32 = 1e-5;

pub struct Reference<'a>(SafeTensors<'a>);

impl<'a> Reference<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self(SafeTensors::deserialize(bytes).unwrap())
    }

    pub fn f32s(&self, name: &str) -> Vec<f32> {
        let t = self.0.tensor(name).unwrap();
        assert_eq!(t.dtype(), Dtype::F32, "{name}");
        let (words, _) = t.data().as_chunks::<4>();
        words.iter().map(|&b| f32::from_le_bytes(b)).collect()
    }

    pub fn ids(&self) -> Vec<u32> {
        let t = self.0.tensor("ids").unwrap();
        let (words, _) = t.data().as_chunks::<4>();
        words.iter().map(|&b| u32::from_le_bytes(b)).collect()
    }
}

pub fn metadata(bytes: &[u8], key: &str) -> Value {
    let (_, m) = SafeTensors::read_metadata(bytes).unwrap();
    serde_json::from_str(&m.metadata().as_ref().unwrap()[key]).unwrap()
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

pub fn assert_close(what: &str, got: &[f32], want: &[f32]) {
    let e = rel_err(got, want);
    println!("{what}: {e:.1e}");
    assert!(e <= TOL, "{what}: relative error {e:e}");
}

pub type Tensors = BTreeMap<String, (Vec<usize>, Vec<f32>)>;

/// The weight `name`, as `synth` of the script makes it.
fn synth(name: &str, shape: &[usize]) -> Vec<f32> {
    let seed = name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    let n: usize = shape.iter().product();
    let inputs: usize = shape.iter().skip(1).product();
    let value = |i: usize| {
        let mut z = seed.wrapping_add((i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let u = (z >> 40) as f64 / f64::from(1 << 23) - 1.0;
        let v = if shape.len() >= 2 {
            u * (3.0 / inputs as f64).sqrt()
        } else if name.ends_with(".bias") {
            0.1 * u
        } else {
            1.0 + 0.2 * u
        };
        v as f32
    };
    (0..n).map(value).collect()
}

/// The weights of the model a fixture is of.
pub fn weights(fixture: &[u8]) -> Tensors {
    let shapes = metadata(fixture, "shapes");
    let one = |(name, shape): (&String, &Value)| {
        let shape: Vec<usize> = serde_json::from_value(shape.clone()).unwrap();
        (name.clone(), (shape.clone(), synth(name, &shape)))
    };
    shapes.as_object().unwrap().iter().map(one).collect()
}

/// A directory that goes away with the value.
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("rlx-dory-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub fn write_model(dir: &Path, config: &Value, tensors: &Tensors) {
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let bytes: Vec<(&String, &Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(n, (s, v))| (n, s, v.iter().flat_map(|x| x.to_le_bytes()).collect()))
        .collect();
    let views = bytes.iter().map(|(n, s, b)| {
        let view = TensorView::new(Dtype::F32, s.to_vec(), b).unwrap();
        (n.as_str(), view)
    });
    safetensors::serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();
}

/// The model of a fixture as a repository.
pub fn directory(fixture: &[u8]) -> TempDir {
    let dir = TempDir::new();
    write_model(&dir.0, &metadata(fixture, "config"), &weights(fixture));
    dir
}

/// A value of GGUF metadata.
pub enum Meta {
    U32(u32),
    F32(f32),
    Bool(bool),
    Text(String),
    U32s(Vec<u32>),
    Texts(Vec<String>),
}

fn text(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

/// Write a GGUF file. Matrices with a multiple of 32 columns become Q8_0, the rest is f32.
/// Returns the values a reader gets.
pub fn write_gguf(path: &Path, meta: &[(String, Meta)], tensors: &Tensors) -> Tensors {
    let mut head = b"GGUF".to_vec();
    head.extend(3u32.to_le_bytes());
    head.extend((tensors.len() as u64).to_le_bytes());
    head.extend((meta.len() as u64).to_le_bytes());
    for (key, value) in meta {
        text(&mut head, key);
        match value {
            Meta::U32(v) => {
                head.extend(4u32.to_le_bytes());
                head.extend(v.to_le_bytes());
            }
            Meta::F32(v) => {
                head.extend(6u32.to_le_bytes());
                head.extend(v.to_le_bytes());
            }
            Meta::Bool(v) => {
                head.extend(7u32.to_le_bytes());
                head.push(u8::from(*v));
            }
            Meta::Text(v) => {
                head.extend(8u32.to_le_bytes());
                text(&mut head, v);
            }
            Meta::U32s(v) => {
                head.extend(9u32.to_le_bytes());
                head.extend(4u32.to_le_bytes());
                head.extend((v.len() as u64).to_le_bytes());
                v.iter().for_each(|v| head.extend(v.to_le_bytes()));
            }
            Meta::Texts(v) => {
                head.extend(9u32.to_le_bytes());
                head.extend(8u32.to_le_bytes());
                head.extend((v.len() as u64).to_le_bytes());
                v.iter().for_each(|v| text(&mut head, v));
            }
        }
    }
    let (mut data, mut read) = (Vec::new(), Tensors::new());
    for (name, (shape, values)) in tensors {
        let packed = shape.len() == 2 && shape[1] % 32 == 0;
        text(&mut head, name);
        head.extend((shape.len() as u32).to_le_bytes());
        for d in shape.iter().rev() {
            head.extend((*d as u64).to_le_bytes());
        }
        head.extend(if packed { 8u32 } else { 0 }.to_le_bytes());
        head.extend((data.len() as u64).to_le_bytes());
        let mut stored = Vec::with_capacity(values.len());
        if packed {
            for block in values.as_chunks::<32>().0 {
                let scale = block.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
                let scale = half::f16::from_f32(scale);
                data.extend(scale.to_le_bytes());
                for v in block {
                    let q = (v / scale.to_f32()).round().clamp(-127.0, 127.0) as i8;
                    data.push(q as u8);
                    stored.push(f32::from(q) * scale.to_f32());
                }
            }
        } else {
            values.iter().for_each(|v| data.extend(v.to_le_bytes()));
            stored.clone_from(values);
        }
        data.resize(data.len().next_multiple_of(32), 0);
        read.insert(name.clone(), (shape.clone(), stored));
    }
    head.resize(head.len().next_multiple_of(32), 0);
    head.extend(data);
    std::fs::write(path, head).unwrap();
    read
}
