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

//! The files of `tests/fixtures`.
#![allow(dead_code)] // Each test file uses some of these.

use std::path::PathBuf;

use safetensors::SafeTensors;
use serde_json::Value;

pub const REFERENCE: &[u8] = include_bytes!("../fixtures/reference.safetensors");
pub const TINY: [(&str, &[u8]); 2] = [
    ("10", include_bytes!("../fixtures/tiny10.safetensors")),
    ("15", include_bytes!("../fixtures/tiny15.safetensors")),
];

pub fn note(bytes: &[u8], key: &str) -> Value {
    let (_, meta) = SafeTensors::read_metadata(bytes).unwrap();
    serde_json::from_str(&meta.metadata().as_ref().unwrap()[key]).unwrap()
}

pub fn notes() -> Value {
    note(REFERENCE, "notes")
}

pub fn floats(name: &str) -> Vec<f32> {
    let file = SafeTensors::deserialize(REFERENCE).unwrap();
    let t = file.tensor(name).unwrap();
    let (words, _) = t.data().as_chunks::<4>();
    words.iter().map(|&b| f32::from_le_bytes(b)).collect()
}

pub fn ints(name: &str) -> Vec<u32> {
    floats(name).into_iter().map(f32::to_bits).collect()
}

pub fn bytes(name: &str) -> (Vec<usize>, Vec<u8>) {
    let file = SafeTensors::deserialize(REFERENCE).unwrap();
    let t = file.tensor(name).unwrap();
    (t.shape().to_vec(), t.data().to_vec())
}

/// A directory that goes when the test is over.
pub struct Dir(pub PathBuf);

impl Dir {
    pub fn new(name: &str) -> Self {
        let name = format!("rlx-muse-glimmer-{}-{name}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    /// A tiny model in the published layout, for a release of [`TINY`].
    pub fn repository(name: &str, release: usize) -> Self {
        let dir = Self::new(name);
        let (tag, weights) = TINY[release];
        let notes = notes();
        let put = |file: &str, data: &[u8]| std::fs::write(dir.0.join(file), data).unwrap();
        put("model.safetensors", weights);
        put(
            "config.json",
            note(weights, "config").to_string().as_bytes(),
        );
        put(
            "tokenizer.json",
            notes["tokenizer"].as_str().unwrap().as_bytes(),
        );
        let template = notes[tag]["template"].as_str().unwrap();
        put("chat_template.jinja", template.as_bytes());
        dir
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}
