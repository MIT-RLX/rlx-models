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

//! Block-quantized weight matrices.
//!
//! The large matrices can be held as GGUF blocks, made while loading or read
//! from a directory written by [`crate::Dory2::save`]. There a packed matrix is a
//! byte tensor named `<tensor>:<type>` (`lm_head.weight:Q6K`); everything else
//! keeps its name and dtype.

use anyhow::{Result, bail};
use rlx_gguf::GgmlType;

/// How the weight matrices are held.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Precision {
    /// As the checkpoint stores them.
    #[default]
    Stored,
    /// 8-bit blocks (`Q8_0`).
    Q8,
    /// 4-bit blocks (`Q4_K`), 6-bit ones for the output head: the mix llama.cpp
    /// calls Q4_K_M.
    Q4,
}

impl std::str::FromStr for Precision {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        Ok(match s {
            "stored" | "16" => Self::Stored,
            "q8" | "8" => Self::Q8,
            "q4" | "4" => Self::Q4,
            _ => bail!("precision is stored, q8 or q4, not {s}"),
        })
    }
}

impl Precision {
    /// The block type for the matrix `name` with rows of `cols`, `None` to
    /// leave it dense. The loop adapters and the gates that steer the state
    /// (decay, write strength, loop update) are under 2 % of the weights and
    /// stay dense.
    pub fn block(self, name: &str, cols: usize) -> Option<GgmlType> {
        let steering = ["loop_conditioning.", "a_proj.", "b_proj.", "state_update."];
        if steering.iter().any(|s| name.contains(s)) {
            return None;
        }
        let kinds: &[GgmlType] = match self {
            Self::Stored => return None,
            Self::Q8 => &[GgmlType::Q8_0],
            Self::Q4 if name == "lm_head.weight" => &[GgmlType::Q6K, GgmlType::Q8_0],
            Self::Q4 => &[GgmlType::Q4K, GgmlType::Q4_0],
        };
        kinds
            .iter()
            .copied()
            .find(|&k| rlx_gguf::bytes_for_public(k, cols).is_some())
    }
}

const TYPES: [GgmlType; 4] = [GgmlType::Q8_0, GgmlType::Q6K, GgmlType::Q4K, GgmlType::Q4_0];

/// The name of `tensor` packed as `kind`.
pub(crate) fn packed_name(tensor: &str, kind: GgmlType) -> String {
    format!("{tensor}:{kind:?}")
}

/// The packed form of `tensor` among names accepted by `has`.
pub(crate) fn stored_block(tensor: &str, has: impl Fn(&str) -> bool) -> Option<GgmlType> {
    TYPES.into_iter().find(|&k| has(&packed_name(tensor, k)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_four_bit_mix() {
        let q4 = |n, c| Precision::Q4.block(n, c);
        assert_eq!(q4("lm_head.weight", 3072), Some(GgmlType::Q6K));
        let up = "model.layers.1.mixer.up_proj.weight";
        assert_eq!(q4(up, 3072), Some(GgmlType::Q4K));
        // Rows that K-quants do not tile, then rows no block tiles.
        assert_eq!(q4(up, 32), Some(GgmlType::Q4_0));
        assert_eq!(q4(up, 48), None);
        assert_eq!(q4("model.layers.0.mixer.a_proj.weight", 3072), None);
        assert_eq!(Precision::Stored.block(up, 3072), None);
    }
}
