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

//! Fixtures and files the tests share.

#![allow(dead_code)]

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use serde_json::{Value, json};

pub const TEXT: &[u8] = include_bytes!("../fixtures/text.safetensors");
pub const TRANSFORMER: &[u8] = include_bytes!("../fixtures/transformer.safetensors");
pub const VAE: &[u8] = include_bytes!("../fixtures/vae.safetensors");
pub const PIPELINE: &[u8] = include_bytes!("../fixtures/pipeline.safetensors");

/// Largest error allowed, relative to the largest reference value.
pub const TOL: f32 = 1e-5;

pub struct Reference<'a>(SafeTensors<'a>);

impl<'a> Reference<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self(SafeTensors::deserialize(bytes).unwrap())
    }

    pub fn has(&self, name: &str) -> bool {
        self.0.tensor(name).is_ok()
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
    diff.fold(0.0f32, largest) / max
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
    made(&metadata(fixture, "shapes"))
}

/// Tensors of these names and shapes.
pub fn made(shapes: &Value) -> Tensors {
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
        let dir = std::env::temp_dir().join(format!("rlx-moss-image-{}-{n}", std::process::id()));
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
    write_with(path, tensors, None);
}

fn write_with(path: &Path, tensors: &Tensors, metadata: Option<(String, String)>) {
    let bytes: Vec<(&String, &Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(n, (s, v))| (n, s, v.iter().flat_map(|x| x.to_le_bytes()).collect()))
        .collect();
    let views = bytes.iter().map(|(n, s, b)| {
        let view = TensorView::new(Dtype::F32, s.to_vec(), b).unwrap();
        (n.as_str(), view)
    });
    let metadata = metadata.map(|m| HashMap::from([m]));
    safetensors::serialize_to_file(views, metadata, path).unwrap();
}

/// Write `config.json` and the weights of one part in the diffusers layout.
pub fn write_part(dir: &Path, fixture: &[u8], file: &str) {
    std::fs::create_dir_all(dir).unwrap();
    let config = metadata(fixture, "config").to_string();
    std::fs::write(dir.join("config.json"), config).unwrap();
    write_safetensors(&dir.join(file), &weights(fixture));
}

/// A tokenizer that turns the prompts "fox" and "" into the first two of the text fixture.
const TOKENIZER: &str = r#"{"version": "1.0", "truncation": null, "padding": null,
 "added_tokens": [], "post_processor": null, "decoder": null,
 "normalizer": {"type": "Sequence", "normalizers": [
  {"type": "Replace", "pattern": {"String": "<|im_start|>assistant\n<think>\n"}, "content": " answer think"},
  {"type": "Replace", "pattern": {"String": "<|im_start|>user\n"}, "content": "start user "},
  {"type": "Replace", "pattern": {"String": "<|im_end|>\n"}, "content": " end"}]},
 "pre_tokenizer": {"type": "WhitespaceSplit"},
 "model": {"type": "WordLevel", "unk_token": "?",
  "vocab": {"start": 5, "user": 9, "fox": 250, "end": 11, "answer": 7, "think": 8, "?": 0}}}"#;

/// The whole small model in the layout of the original repository.
pub fn write_model(dir: &Path) {
    write_part(&dir.join("text_encoder"), TEXT, "model.safetensors");
    let file = "diffusion_pytorch_model.safetensors";
    write_part(&dir.join("transformer"), TRANSFORMER, file);
    write_part(&dir.join("vae"), VAE, file);
    std::fs::create_dir_all(dir.join("tokenizer")).unwrap();
    std::fs::write(dir.join("tokenizer/tokenizer.json"), TOKENIZER).unwrap();
    std::fs::create_dir_all(dir.join("scheduler")).unwrap();
    let scheduler = r#"{"num_train_timesteps": 1000, "shift": 5.0, "training_shift": 1.0}"#;
    std::fs::write(dir.join("scheduler/scheduler_config.json"), scheduler).unwrap();
}

/// Write the adapter `edit` or `control` of the transformer fixture.
pub fn write_lora(dir: &Path, name: &str) -> PathBuf {
    let tensors = made(&metadata(TRANSFORMER, "loras")[name]);
    let path = dir.join(format!("{name}.safetensors"));
    let layers = tensors.keys().filter_map(|k| k.split_once(".lora_A"));
    let modules: BTreeMap<_, _> = layers.map(|(l, _)| (l, json!({"alpha": 2.0}))).collect();
    let conf = json!({"modules": modules}).to_string();
    write_with(&path, &tensors, Some(("adapter_config".into(), conf)));
    path
}
