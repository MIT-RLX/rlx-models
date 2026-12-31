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

//! A padded batch of token ids with its attention mask.

use anyhow::{Result, ensure};

/// `batch` rows of `len` token ids, and which of them may be attended.
#[derive(Debug, Clone)]
pub struct TokenBatch {
    pub ids: Vec<u32>,
    pub keep: Vec<bool>,
    pub batch: usize,
    pub len: usize,
}

impl TokenBatch {
    /// Right-pad `rows` with `pad_id` to the longest one; pads are masked.
    pub fn pad(rows: &[Vec<u32>], pad_id: u32) -> Result<Self> {
        let len = rows.iter().map(Vec::len).max().unwrap_or(0);
        let mut ids = Vec::with_capacity(rows.len() * len);
        let mut keep = Vec::with_capacity(rows.len() * len);
        for r in rows {
            ids.extend_from_slice(r);
            ids.resize(ids.len() + len - r.len(), pad_id);
            keep.extend((0..len).map(|i| i < r.len()));
        }
        Self::with_mask(ids, keep, rows.len())
    }

    /// `batch` equal rows with nothing masked. Diffusion pipelines that pad
    /// the prompt and let the pads be attended (FLUX) want this one.
    pub fn unmasked(ids: Vec<u32>, batch: usize) -> Result<Self> {
        let keep = vec![true; ids.len()];
        Self::with_mask(ids, keep, batch)
    }

    /// Explicit mask, any padding side.
    pub fn with_mask(ids: Vec<u32>, keep: Vec<bool>, batch: usize) -> Result<Self> {
        ensure!(
            batch > 0 && !ids.is_empty() && ids.len().is_multiple_of(batch),
            "t5: {} token ids do not form {batch} non-empty rows",
            ids.len()
        );
        ensure!(
            keep.len() == ids.len(),
            "t5: mask has {} entries for {} token ids",
            keep.len(),
            ids.len()
        );
        let len = ids.len() / batch;
        ensure!(
            keep.chunks(len).all(|r| r.contains(&true)),
            "t5: a row of the batch is masked entirely"
        );
        Ok(Self {
            ids,
            keep,
            batch,
            len,
        })
    }
}
