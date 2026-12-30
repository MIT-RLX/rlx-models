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

//! The small random models of `scripts/sdxl_dump_reference.py`.

#![allow(dead_code)]

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use serde_json::{Value, json};

pub const TEXT: &[u8] = include_bytes!("../fixtures/text.safetensors");
pub const UNET: &[u8] = include_bytes!("../fixtures/unet.safetensors");
pub const SCHEDULERS: &[u8] = include_bytes!("../fixtures/schedulers.safetensors");
pub const LORA: &[u8] = include_bytes!("../fixtures/lora.safetensors");
pub const VAE: &[u8] = include_bytes!("../fixtures/vae.safetensors");
pub const PIPELINE: &[u8] = include_bytes!("../fixtures/pipeline.safetensors");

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

    pub fn u32s(&self, name: &str) -> Vec<u32> {
        let t = self.0.tensor(name).unwrap();
        assert_eq!(t.dtype(), Dtype::I32, "{name}");
        let (words, _) = t.data().as_chunks::<4>();
        let one = |&b: &[u8; 4]| i32::from_le_bytes(b).try_into().unwrap();
        words.iter().map(one).collect()
    }

    pub fn bytes(&self, name: &str) -> Vec<u8> {
        let t = self.0.tensor(name).unwrap();
        assert_eq!(t.dtype(), Dtype::U8, "{name}");
        t.data().to_vec()
    }

    pub fn shape(&self, name: &str) -> Vec<usize> {
        self.0.tensor(name).unwrap().shape().to_vec()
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
    diff.fold(0.0f32, largest) / if max > 0.0 { max } else { 1.0 }
}

pub fn assert_close(what: &str, got: &[f32], want: &[f32]) {
    let e = rel_err(got, want);
    println!("{what}: {e:.1e}");
    assert!(e <= TOL, "{what}: relative error {e:e}");
}

/// Largest and mean difference of 8-bit pixels.
pub fn pixel_diff(got: &[u8], want: &[u8]) -> (u8, f64) {
    assert_eq!(got.len(), want.len());
    let diff = got.iter().zip(want).map(|(a, b)| a.abs_diff(*b));
    let sum: u64 = diff.clone().map(u64::from).sum();
    (diff.max().unwrap(), sum as f64 / got.len() as f64)
}

pub type Tensors = BTreeMap<String, (Vec<usize>, Vec<f32>)>;

/// The weight `name`, as `synth` of the script makes it.
pub fn synth(name: &str, shape: &[usize]) -> Vec<f32> {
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

/// Weights of these names and shapes.
pub fn made(shapes: &Value) -> Tensors {
    let one = |(name, shape): (&String, &Value)| {
        let shape: Vec<usize> = serde_json::from_value(shape.clone()).unwrap();
        (name.clone(), (shape.clone(), synth(name, &shape)))
    };
    shapes.as_object().unwrap().iter().map(one).collect()
}

/// The weights of the model `key` of a fixture.
pub fn weights(fixture: &[u8], key: &str) -> Tensors {
    made(&metadata(fixture, key)["shapes"])
}

/// A directory that goes away with the value.
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("rlx-sdxl-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    pub fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub fn write_safetensors(path: &Path, tensors: &Tensors) {
    write_with_note(path, tensors, None);
}

pub fn write_with_note(path: &Path, tensors: &Tensors, note: Option<(&str, String)>) {
    let note = note.map(|(k, v)| HashMap::from([(k.to_string(), v)]));
    let bytes: Vec<(&String, &Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(n, (s, v))| (n, s, v.iter().flat_map(|x| x.to_le_bytes()).collect()))
        .collect();
    let views = bytes.iter().map(|(n, s, b)| {
        let view = TensorView::new(Dtype::F32, s.to_vec(), b).unwrap();
        (n.as_str(), view)
    });
    safetensors::serialize_to_file(views, note, path).unwrap();
}

/// The parts of a model: directory, fixture, key and file.
const PARTS: [(&str, &[u8], &str, &str); 4] = [
    ("unet", UNET, "base", "diffusion_pytorch_model.safetensors"),
    ("vae", VAE, "vae", "diffusion_pytorch_model.safetensors"),
    ("text_encoder", TEXT, "one", "model.safetensors"),
    ("text_encoder_2", TEXT, "two", "model.safetensors"),
];

pub fn write_json(path: &Path, value: &Value) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, value.to_string()).unwrap();
}

fn write_settings(dir: &Path, refiner: bool) {
    for (part, fixture, key, _) in PARTS {
        let key = if refiner && part == "unet" {
            "refiner"
        } else {
            key
        };
        if refiner && part == "text_encoder" {
            continue;
        }
        let config = metadata(fixture, key)["config"].clone();
        write_json(&dir.join(part).join("config.json"), &config);
    }
    let (_, m) = SafeTensors::read_metadata(PIPELINE).unwrap();
    let texts = m.metadata().clone().unwrap();
    for (name, pad) in [("tokenizer", "<|endoftext|>"), ("tokenizer_2", "!")] {
        let dir = dir.join(name);
        write_json(
            &dir.join("special_tokens_map.json"),
            &json!({ "pad_token": pad }),
        );
        std::fs::write(dir.join("vocab.json"), &texts["vocab"]).unwrap();
        std::fs::write(dir.join("merges.txt"), &texts["merges"]).unwrap();
    }
    let scheduler = metadata(PIPELINE, "cases")["plain"]["scheduler"].clone();
    write_json(&dir.join("scheduler/scheduler_config.json"), &scheduler);
    let index = json!({ "force_zeros_for_empty_prompt": !refiner });
    write_json(&dir.join("model_index.json"), &index);
}

/// A whole small model in the diffusers layout.
pub fn write_model(dir: &Path, refiner: bool) {
    write_settings(dir, refiner);
    for (part, fixture, key, file) in PARTS {
        let key = if refiner && part == "unet" {
            "refiner"
        } else {
            key
        };
        if !(refiner && part == "text_encoder") {
            write_safetensors(&dir.join(part).join(file), &weights(fixture, key));
        }
    }
}

/// The small model with the names of the original code.
pub fn original() -> Tensors {
    let mut all = Tensors::new();
    for (fixture, key) in [(UNET, "base"), (VAE, "vae")] {
        let names = metadata(fixture, key)["names"].clone();
        for (name, (mut shape, data)) in weights(fixture, key) {
            // The original attention of the autoencoder is made of convolutions.
            if key == "vae" && name.contains(".to_") && shape.len() == 2 {
                shape.extend([1, 1]);
            }
            all.insert(names[&name].as_str().unwrap().into(), (shape, data));
        }
    }
    let prefix = "conditioner.embedders.0.transformer.";
    let text = weights(TEXT, "one").into_iter();
    all.extend(text.map(|(n, t)| (format!("{prefix}{n}"), t)));
    all.extend(made(&metadata(TEXT, "open")));
    // Published files have these too; nothing reads them.
    all.insert(
        format!("{prefix}text_model.embeddings.position_ids"),
        (vec![1, 77], vec![0.0; 77]),
    );
    all.insert(
        "conditioner.embedders.1.model.logit_scale".into(),
        (vec![], vec![1.0]),
    );
    all
}

/// The single file `model.safetensors`, and its settings in `config`.
pub fn write_single(dir: &Path) {
    write_settings(&dir.join("config"), false);
    write_safetensors(&dir.join("model.safetensors"), &original());
}
