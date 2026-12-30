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

//! The tensors of one network: found under its names, merged with LoRAs, and in the precision they
//! are kept in.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use half::{bf16, f16};
use rayon::prelude::*;
use rlx_ir::DType;

use crate::checkpoint::{Checkpoint, to_f32};
use crate::lora::Patch;
use crate::names::{Naming, Stored};

/// The four networks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Part {
    Unet,
    /// CLIP ViT-L.
    Text1,
    /// OpenCLIP bigG.
    Text2,
    Vae,
}

/// How large a tensor is kept in memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Hold {
    /// Matrices and convolutions as they are stored.
    #[default]
    Stored,
    /// Those stored in f32 in f16.
    F16,
    /// Everything in f32.
    F32,
}

/// A tensor ready for the graph.
pub enum Data {
    F32(Vec<f32>),
    /// Bytes of f16 or bf16.
    Half(DType, Vec<u8>),
}

/// One network's tensors in an open file.
#[derive(Clone)]
pub struct Weights {
    ck: Arc<Checkpoint>,
    prefix: String,
    naming: Naming,
    hold: Hold,
    patches: Arc<BTreeMap<String, Vec<Patch>>>,
}

impl Weights {
    pub fn new(ck: Arc<Checkpoint>, prefix: &str, naming: Naming, hold: Hold) -> Self {
        Self {
            ck,
            prefix: prefix.to_string(),
            naming,
            hold,
            patches: Arc::default(),
        }
    }

    /// Open a directory or file that has only this network, under the names used here.
    pub fn open(path: &Path, hold: Hold) -> Result<Self> {
        let ck = Arc::new(Checkpoint::open(path)?);
        Ok(Self::new(ck, "", Naming::Same, hold))
    }

    /// Add these to the weights when they are read, by the name of the module.
    pub fn patch(&mut self, patches: BTreeMap<String, Vec<Patch>>) -> Result<()> {
        for (module, list) in &patches {
            let s = self.stored(&format!("{module}.weight"));
            let n: usize = self.ck.shape(&s.name)?.iter().product();
            let n = n / s.part.map_or(1, |(_, of)| of);
            ensure!(
                list.iter().all(|p| p.size() == n),
                "a LoRA for {module} was made for another model"
            );
        }
        self.patches = Arc::new(patches);
        Ok(())
    }

    fn stored(&self, name: &str) -> Stored {
        let mut s = self.naming.stored(name);
        s.name.insert_str(0, &self.prefix);
        s
    }

    pub fn has(&self, name: &str) -> bool {
        self.ck.has(&self.stored(name).name)
    }

    /// Check that a tensor is there and has this shape, where a kernel of 1 x 1 does not count,
    /// and note that it is used.
    pub fn check(&self, name: &str, shape: &[usize]) -> Result<()> {
        let s = self.stored(name);
        let have = self.ck.shape(&s.name)?;
        let mut want = shape.to_vec();
        if s.transposed {
            want.reverse();
        }
        if let Some((_, of)) = s.part {
            want[0] *= of;
        }
        let trim = |shape: &[usize]| {
            let ones = shape.iter().rev().take_while(|&&d| d == 1).count();
            shape[..shape.len() - ones.min(shape.len().saturating_sub(1))].to_vec()
        };
        ensure!(
            trim(have) == trim(&want),
            "{}: {} has shape {have:?}, expected {want:?}",
            self.ck.label(),
            s.name
        );
        self.ck.dtype(&s.name)?;
        self.ck.mark(&s.name);
        Ok(())
    }

    /// The type a matrix or convolution goes into memory with.
    pub fn held(&self, name: &str) -> Result<DType> {
        let stored = self.ck.dtype(&self.stored(name).name)?;
        Ok(match (self.hold, stored) {
            (Hold::F32, _) => DType::F32,
            (_, DType::F16 | DType::BF16) => stored,
            (Hold::F16, _) => DType::F16,
            (Hold::Stored, _) => DType::F32,
        })
    }

    /// A tensor in f32, with the LoRAs.
    pub fn floats(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let (dtype, raw) = self.raw(name, shape)?;
        let mut data = to_f32(dtype, &raw)?;
        if self.stored(name).transposed {
            data = transpose(&data, shape[1], shape[0]);
        }
        for p in self.patches(name) {
            p.apply(&mut data, shape[0])
                .with_context(|| format!("LoRA for {name}"))?;
        }
        Ok(data)
    }

    fn patches(&self, name: &str) -> &[Patch] {
        let module = name.strip_suffix(".weight");
        module
            .and_then(|m| self.patches.get(m))
            .map_or(&[], Vec::as_slice)
    }

    fn raw(&self, name: &str, shape: &[usize]) -> Result<(DType, Vec<u8>)> {
        self.check(name, shape)?;
        let s = self.stored(name);
        let rows = self.ck.shape(&s.name)?[0];
        let (part, of) = s.part.unwrap_or((0, 1));
        let raw = self.ck.rows(&s.name, rows / of * part, rows / of)?;
        Ok((self.ck.dtype(&s.name)?, raw))
    }

    /// A weight in the type of [`Self::held`]; with `turn` a matrix is transposed.
    pub fn weight(&self, name: &str, shape: &[usize], turn: bool) -> Result<Data> {
        let held = self.held(name)?;
        let s = self.stored(name);
        let as_is = held != DType::F32 && self.ck.dtype(&s.name)? == held;
        if as_is && !s.transposed && self.patches(name).is_empty() {
            let (_, raw) = self.raw(name, shape)?;
            if !turn {
                return Ok(Data::Half(held, raw));
            }
            let (words, _) = raw.as_chunks::<2>();
            let turned = transpose(words, shape[0], shape[1]);
            return Ok(Data::Half(held, turned.into_flattened()));
        }
        let mut data = self.floats(name, shape)?;
        if turn {
            data = transpose(&data, shape[0], shape[1]);
        }
        Ok(match held {
            DType::F16 => Data::Half(held, narrow(&data, |v| f16::from_f32(v).to_le_bytes())),
            DType::BF16 => Data::Half(held, narrow(&data, |v| bf16::from_f32(v).to_le_bytes())),
            _ => Data::F32(data),
        })
    }

    /// Some rows of a matrix in f32, without reading the others.
    pub fn rows(&self, name: &str, shape: [usize; 2], ids: &[u32]) -> Result<Vec<f32>> {
        self.check(name, &shape)?;
        let s = self.stored(name);
        let dtype = self.ck.dtype(&s.name)?;
        let mut out = Vec::with_capacity(ids.len() * shape[1]);
        let mut seen: BTreeMap<u32, usize> = BTreeMap::new();
        for &id in ids {
            // A prompt is mostly padding.
            if let Some(&at) = seen.get(&id) {
                out.extend_from_within(at..at + shape[1]);
                continue;
            }
            seen.insert(id, out.len());
            out.extend(to_f32(dtype, &self.ck.rows(&s.name, id as usize, 1)?)?);
        }
        Ok(out)
    }

    /// Whether a stored name continues this network's prefix with `start`.
    pub fn is_in(&self, stored: &str, start: &str) -> bool {
        let own = stored.strip_prefix(&self.prefix);
        own.is_some_and(|n| n.starts_with(start))
    }

    /// The tensors under this network's prefix that are not used.
    pub fn unused(&self) -> BTreeSet<String> {
        let own = self.ck.unused().into_iter();
        own.filter(|n| n.starts_with(&self.prefix))
            .map(str::to_string)
            .collect()
    }
}

fn narrow(data: &[f32], one: impl Fn(f32) -> [u8; 2] + Sync) -> Vec<u8> {
    let words: Vec<[u8; 2]> = data.par_iter().map(|&v| one(v)).collect();
    words.into_flattened()
}

/// `[rows, cols]` to `[cols, rows]`, in tiles that stay in cache.
fn transpose<T: Copy + Default + Send + Sync>(data: &[T], rows: usize, cols: usize) -> Vec<T> {
    const TILE: usize = 32;
    let mut out = vec![T::default(); rows * cols];
    let bands = out.par_chunks_mut(TILE * rows).enumerate();
    bands.for_each(|(band, out)| {
        for r0 in (0..rows).step_by(TILE) {
            for (c, out) in out.chunks_exact_mut(rows).enumerate() {
                let tile = r0..(r0 + TILE).min(rows);
                for (r, out) in tile.clone().zip(&mut out[tile]) {
                    *out = data[r * cols + band * TILE + c];
                }
            }
        }
    });
    out
}
