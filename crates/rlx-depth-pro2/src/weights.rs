// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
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

//! Host-resident checkpoint tensors.
//!
//! The graph is shape-specialized — one per padded input size and frame
//! count — so a runner builds several graphs from the same tensors. Unlike
//! [`WeightMap::take`](rlx_core::weight_map::WeightMap::take), reading here does not consume; each graph build
//! records which names it read, so the "every tensor is used" check still
//! applies per build.

use anyhow::{Context, Result};
use rlx_core::weight_map::WeightMap;
use std::collections::HashMap;
use std::path::Path;

/// Checkpoint tensors by name: `(f32 data, shape)`.
#[derive(Debug, Default, Clone)]
pub struct Weights {
    tensors: HashMap<String, (Vec<f32>, Vec<usize>)>,
}

impl Weights {
    /// Load a `.safetensors` file, or the `model.safetensors` in a directory.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let mut wm = rlx_core::load_weight_map(path, &[])
            .with_context(|| format!("loading {}", path.display()))?;
        Self::from_weight_map(&mut wm)
    }

    /// Drain a [`WeightMap`].
    pub fn from_weight_map(wm: &mut WeightMap) -> Result<Self> {
        let keys: Vec<String> = wm.keys().map(str::to_string).collect();
        let mut tensors = HashMap::with_capacity(keys.len());
        for k in keys {
            let t = wm.take(&k)?;
            tensors.insert(k, t);
        }
        Ok(Self { tensors })
    }

    /// Wrap in-memory tensors (tests, synthetic checkpoints).
    pub fn from_tensors(tensors: HashMap<String, (Vec<f32>, Vec<usize>)>) -> Self {
        Self { tensors }
    }

    /// Shapes only, no data: enough to build (not run) a graph, which is how
    /// the tests check a checkpoint's whole tensor manifest without its bytes.
    pub fn from_shapes(shapes: HashMap<String, Vec<usize>>) -> Self {
        let tensors = shapes
            .into_iter()
            .map(|(k, s)| (k, (Vec::new(), s)))
            .collect();
        Self { tensors }
    }

    /// Whether `name` is present.
    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Shape of `name`.
    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        Ok(&self.get(name)?.1)
    }

    /// Data and shape of `name`.
    pub fn get(&self, name: &str) -> Result<&(Vec<f32>, Vec<usize>)> {
        self.tensors
            .get(name)
            .with_context(|| format!("missing weight {name}"))
    }

    /// All names, sorted.
    pub fn names(&self) -> Vec<&str> {
        let mut v: Vec<&str> = self.tensors.keys().map(String::as_str).collect();
        v.sort_unstable();
        v
    }

    /// Number of tensors.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Whether there are no tensors.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}
