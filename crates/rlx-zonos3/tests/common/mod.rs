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

//! The reference's tiny random models, as checkpoints in memory.

#![allow(dead_code)]

use std::collections::HashMap;

use rlx_core::AssetSource;
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use serde_json::{Value, json};

pub const FIXTURES: [(&str, &[u8]); 2] = [
    ("layers5", include_bytes!("../fixtures/layers5.safetensors")),
    ("period2", include_bytes!("../fixtures/period2.safetensors")),
];

/// Reference values and the strings stored with them.
pub struct Reference<'a> {
    pub file: SafeTensors<'a>,
    pub meta: HashMap<String, String>,
}

impl<'a> Reference<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        let (_, header) = SafeTensors::read_metadata(bytes).expect("a header");
        Self {
            file: SafeTensors::deserialize(bytes).expect("a fixture"),
            meta: header.metadata().clone().unwrap_or_default(),
        }
    }

    pub fn json(&self, key: &str) -> Value {
        serde_json::from_str(&self.meta[key]).expect("JSON")
    }

    pub fn shape(&self, name: &str) -> Vec<usize> {
        self.view(name).shape().to_vec()
    }

    pub fn f32(&self, name: &str) -> Vec<f32> {
        let view = self.view(name);
        assert_eq!(view.dtype(), Dtype::F32, "{name}");
        (view.data().chunks_exact(4))
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    }

    pub fn ints(&self, name: &str) -> Vec<i32> {
        let view = self.view(name);
        match view.dtype() {
            Dtype::I32 => (view.data().chunks_exact(4))
                .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
            Dtype::I64 => (view.data().chunks_exact(8))
                .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
            other => panic!("{name} is {other:?}"),
        }
    }

    fn view(&self, name: &str) -> TensorView<'_> {
        (self.file.tensor(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    /// The tensors that are the model's.
    pub fn model(&self) -> Vec<(String, TensorView<'_>)> {
        let ours = ["lm.", "codec.", "speaker_encoder."];
        let ours = |n: &str| {
            let reference = [
                "lm.codes.",
                "lm.embedding.",
                "lm.plain.",
                "codec.codes",
                "codec.audio",
            ];
            ours.iter().any(|p| n.starts_with(p)) && !reference.iter().any(|p| n.starts_with(p))
        };
        (self.file.tensors().into_iter())
            .filter(|(n, _)| ours(n))
            .collect()
    }

    /// The model as the files of the transformers package, with one voice.
    pub fn package(&self) -> HashMap<String, Vec<u8>> {
        let weights = safetensors::serialize(self.model(), None).expect("weights");
        let voices = [
            ("Ref.codes", self.view("ref.codes")),
            ("Ref.embedding", self.view("ref.embedding")),
        ];
        let voices = safetensors::serialize(voices, None).expect("voices");
        [
            ("config.json", self.meta["config"].clone().into_bytes()),
            ("tokenizer.json", tokenizer().to_string().into_bytes()),
            ("model.safetensors", weights),
            ("voices.safetensors", voices),
        ]
        .map(|(name, bytes)| (name.to_string(), bytes))
        .into()
    }

    pub fn source(&self) -> AssetSource {
        AssetSource::memory(self.package())
    }
}

/// The reference script's stand-in for a tokenizer, one token a character.
fn tokenizer() -> Value {
    let vocab: serde_json::Map<String, Value> = (0x21..0x7f)
        .map(|c: u32| {
            (
                char::from_u32(c).expect("ASCII").to_string(),
                json!(4 + c % 26),
            )
        })
        // How the space is written.
        .chain([("\u{120}".to_string(), json!(4 + 32 % 26))])
        .collect();
    json!({
        "added_tokens": [{"id": 2, "content": "<|bos|>"}, {"id": 3, "content": "<|eos|>"}],
        "normalizer": null,
        "pre_tokenizer": {"pretokenizers": [
            {"type": "Split", "pattern": {
                "Regex": r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]{2,}[\r\n/]*| +(?!\S)"}},
            {"type": "ByteLevel"},
        ]},
        "post_processor": {"single": [
            {"SpecialToken": {"id": "<|bos|>"}},
            {"Sequence": {"id": "A"}},
            {"SpecialToken": {"id": "<|eos|>"}},
        ]},
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    })
}

/// The largest difference, relative to the largest value.
pub fn error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "lengths differ");
    let size = want.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-12);
    let worst = (got.iter().zip(want)).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(got.iter().all(|x| x.is_finite()), "a value is not finite");
    worst / size
}

/// Assert that `got` is `want` to within `tolerance`, relative to the largest value.
pub fn close(what: &str, got: &[f32], want: &[f32], tolerance: f32) {
    let e = error(got, want);
    println!("{what}: {e:.1e}");
    assert!(e <= tolerance, "{what} is off by {e:.1e}");
}
