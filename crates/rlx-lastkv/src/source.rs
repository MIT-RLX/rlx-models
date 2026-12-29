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

//! A lazy [`WeightSource`] over a memory-mapped safetensors checkpoint.
//!
//! The 8B release is 16 GB of BF16. Loading it through a `WeightMap` widens
//! every tensor to f32 first (32 GB) and the flow then holds a second f32 copy
//! until compile. This source reads one tensor at a time from the mmap and,
//! through [`WeightSource::take_half`], hands BF16 projections over as their
//! raw bytes — so the host transient is one BF16 copy of the weights.

use std::collections::HashSet;

use anyhow::{Context, Result, bail};
use rlx_core::safetensors_checkpoint::SafetensorsCheckpoint;
use rlx_flow::WeightSource;
use rlx_ir::DType;
use rlx_torch_ckpt::{DType as PtDType, PtModel};

/// Tensors served lazily from a [`SafetensorsCheckpoint`].
pub struct CheckpointSource<'a> {
    ckpt: &'a SafetensorsCheckpoint,
    taken: HashSet<String>,
}

impl<'a> CheckpointSource<'a> {
    pub fn new(ckpt: &'a SafetensorsCheckpoint) -> Self {
        Self {
            ckpt,
            taken: HashSet::new(),
        }
    }

    /// Checkpoint tensors no build has taken yet, sorted.
    pub fn untaken(&self) -> Vec<String> {
        let mut v: Vec<String> = self
            .ckpt
            .keys()
            .filter(|k| !self.taken.contains(*k))
            .map(str::to_string)
            .collect();
        v.sort();
        v
    }
}

fn transpose<T: Copy + Default>(data: &[T], rows: usize, cols: usize) -> Vec<T> {
    let mut out = vec![T::default(); data.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = data[r * cols + c];
        }
    }
    out
}

impl WeightSource for CheckpointSource<'_> {
    fn take(&mut self, key: &str, transpose_it: bool) -> Result<(Vec<f32>, Vec<usize>)> {
        let (data, shape) = self
            .ckpt
            .load_tensor_f32(key)
            .with_context(|| format!("lastkv: loading `{key}`"))?;
        self.taken.insert(key.to_string());
        if !transpose_it {
            return Ok((data, shape));
        }
        let [rows, cols] = shape[..] else {
            bail!("lastkv: transpose of rank-{} `{key}`", shape.len());
        };
        Ok((transpose(&data, rows, cols), vec![cols, rows]))
    }

    fn has(&self, key: &str) -> bool {
        self.ckpt.contains(key)
    }

    fn keys(&self) -> Vec<String> {
        self.ckpt.keys().map(str::to_string).collect()
    }

    fn stored_dtype(&self, key: &str) -> Option<DType> {
        match self.ckpt.stored_dtype(key)? {
            safetensors::Dtype::BF16 => Some(DType::BF16),
            safetensors::Dtype::F16 => Some(DType::F16),
            safetensors::Dtype::F32 => Some(DType::F32),
            _ => None,
        }
    }

    fn take_half(
        &mut self,
        key: &str,
        transpose_it: bool,
    ) -> Result<Option<(Vec<u8>, Vec<usize>)>> {
        let (bytes, dtype, shape) = self.ckpt.tensor_raw(key)?;
        if !matches!(dtype, safetensors::Dtype::BF16 | safetensors::Dtype::F16) || shape.len() != 2
        {
            return Ok(None);
        }
        self.taken.insert(key.to_string());
        if !transpose_it {
            return Ok(Some((bytes, shape)));
        }
        let (rows, cols) = (shape[0], shape[1]);
        let halves: Vec<u16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect();
        let t = transpose(&halves, rows, cols);
        Ok(Some((
            t.iter().flat_map(|h| h.to_le_bytes()).collect(),
            vec![cols, rows],
        )))
    }
}

/// [`WeightSource`] over a PyTorch checkpoint (`torch.save` ZIP or legacy),
/// read one tensor at a time. Names are served under a `prefix` (a training
/// checkpoint's `model.`). BF16 / F16 matrices go out through
/// [`WeightSource::take_half`] as their exact half-precision bits.
pub struct PtSource<'a> {
    pt: &'a PtModel,
    prefix: String,
    taken: HashSet<String>,
}

impl<'a> PtSource<'a> {
    pub fn new(pt: &'a PtModel, prefix: impl Into<String>) -> Self {
        Self {
            pt,
            prefix: prefix.into(),
            taken: HashSet::new(),
        }
    }

    /// The prefix under which `probe` is stored (empty when it is top-level).
    pub fn detect(pt: &'a PtModel, probe: &str) -> Self {
        let prefix = pt
            .names()
            .into_iter()
            .find_map(|n| n.strip_suffix(probe).map(str::to_string))
            .unwrap_or_default();
        Self::new(pt, prefix)
    }

    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    /// Tensors under the prefix that no build has taken, sorted.
    pub fn untaken(&self) -> Vec<String> {
        let mut v: Vec<String> = self
            .pt
            .names()
            .into_iter()
            .filter_map(|n| n.strip_prefix(&self.prefix).map(str::to_string))
            .filter(|n| !self.taken.contains(n))
            .collect();
        v.sort();
        v
    }

    fn full(&self, key: &str) -> String {
        format!("{}{key}", self.prefix)
    }
}

impl WeightSource for PtSource<'_> {
    fn take(&mut self, key: &str, transpose_it: bool) -> Result<(Vec<f32>, Vec<usize>)> {
        let t = self
            .pt
            .tensor(&self.full(key))
            .with_context(|| format!("lastkv: loading `{key}`"))?;
        self.taken.insert(key.to_string());
        if !transpose_it {
            return Ok((t.data, t.shape));
        }
        let [rows, cols] = t.shape[..] else {
            bail!("lastkv: transpose of rank-{} `{key}`", t.shape.len());
        };
        Ok((transpose(&t.data, rows, cols), vec![cols, rows]))
    }

    fn has(&self, key: &str) -> bool {
        self.pt.shape_of(&self.full(key)).is_some()
    }

    fn stored_dtype(&self, key: &str) -> Option<DType> {
        match self.pt.dtype_of(&self.full(key))? {
            PtDType::BF16 => Some(DType::BF16),
            PtDType::F16 => Some(DType::F16),
            PtDType::F32 => Some(DType::F32),
            _ => None,
        }
    }

    fn take_half(
        &mut self,
        key: &str,
        transpose_it: bool,
    ) -> Result<Option<(Vec<u8>, Vec<usize>)>> {
        let dtype = self.pt.dtype_of(&self.full(key));
        if !matches!(dtype, Some(PtDType::BF16)) {
            return Ok(None);
        }
        let (data, shape) = self.take(key, transpose_it)?;
        if shape.len() != 2 {
            return Ok(None);
        }
        // Widened from BF16, so the top 16 bits are the stored value exactly.
        let bytes = data
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        Ok(Some((bytes, shape)))
    }
}
