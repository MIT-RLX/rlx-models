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

//! FlexGlue checkpoint layout: the fused `Wqkv` of the self-attention blocks.

use anyhow::Result;

use super::graph::{DIM, HEAD_DIM, HEADS};
pub use crate::nn::Weights;

/// Splits `Wqkv` (rows ordered `(H, D, 3)`) into transposed `[in, out]`
/// q, k, v weights and their biases.
#[allow(clippy::type_complexity)]
pub fn qkv_blocks(w: &Weights, prefix: &str) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
    let (wt, _) = w.get(&format!("{prefix}.weight"))?;
    let (b, _) = w.get(&format!("{prefix}.bias"))?;
    let mut ws = vec![vec![0f32; DIM * DIM]; 3];
    let mut bs = vec![vec![0f32; DIM]; 3];
    for h in 0..HEADS {
        for d in 0..HEAD_DIM {
            for part in 0..3 {
                let row = (h * HEAD_DIM + d) * 3 + part;
                let o = h * HEAD_DIM + d;
                bs[part][o] = b[row];
                for i in 0..DIM {
                    ws[part][i * DIM + o] = wt[row * DIM + i];
                }
            }
        }
    }
    Ok((ws, bs))
}
