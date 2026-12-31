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

//! The tiny cross-encoders of `tests/fixtures`, unpacked into checkpoint folders.

use safetensors::SafeTensors;

pub struct Fixture {
    pub dir: tempfile::TempDir,
    pub pairs: Vec<(String, String)>,
    pub scores: Vec<f32>,
}

/// `tokenizer` may edit the `tokenizer.json`.
pub fn unpack(name: &str, tokenizer: impl Fn(serde_json::Value) -> serde_json::Value) -> Fixture {
    let path = format!(
        "{}/tests/fixtures/{name}.safetensors",
        env!("CARGO_MANIFEST_DIR")
    );
    let bytes = std::fs::read(path).unwrap();
    let (_, meta) = SafeTensors::read_metadata(&bytes).unwrap();
    let meta = meta.metadata().clone().unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let scores = st.tensor("ref.scores").unwrap();
    let scores = scores.data().chunks_exact(4);
    let dir = tempfile::tempdir().unwrap();
    let write = |f: &str, b: &[u8]| std::fs::write(dir.path().join(f), b).unwrap();
    let mut model = st.tensors();
    model.retain(|(k, _)| k != "ref.scores");
    write(
        "model.safetensors",
        &safetensors::serialize(model, None).unwrap(),
    );
    write("config.json", meta["config"].as_bytes());
    let tok = tokenizer(serde_json::from_str(&meta["tokenizer"]).unwrap());
    write("tokenizer.json", tok.to_string().as_bytes());
    write("tokenizer_config.json", b"{}");
    Fixture {
        scores: scores
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect(),
        pairs: serde_json::from_str(&meta["pairs"]).unwrap(),
        dir,
    }
}
