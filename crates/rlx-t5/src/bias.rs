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

//! Relative-position buckets and the additive attention biases built from
//! them.
//!
//! The biases depend only on the learned table and the sequence length, so
//! they are computed on the host and handed to the graphs, with masked keys
//! folded in as [`MASKED`].

use crate::config::T5Config;

/// Added to the score of a key that must not be attended.
pub const MASKED: f32 = -1e9;

/// `T5Attention._relative_position_bucket` for `rel = key - query`, in f32
/// like torch.
pub fn relative_position_bucket(
    rel: i64,
    bidirectional: bool,
    num_buckets: usize,
    max_distance: usize,
) -> usize {
    let mut buckets = num_buckets as i64;
    let mut base = 0;
    let n = if bidirectional {
        buckets /= 2;
        if rel > 0 {
            base = buckets;
        }
        rel.abs()
    } else {
        (-rel).max(0)
    };
    let max_exact = buckets / 2;
    let bucket = if n < max_exact {
        n
    } else {
        let log = (n as f32 / max_exact as f32).ln()
            / (max_distance as f64 / max_exact as f64).ln() as f32
            * (buckets - max_exact) as f32;
        (max_exact + log as i64).min(buckets - 1)
    };
    (base + bucket) as usize
}

/// Write row `table[bucket]` (`[num_buckets, heads]`) for one query/key pair
/// into every head of `out` (`[heads, pairs]`).
fn put(cfg: &T5Config, table: &[f32], out: &mut [f32], at: usize, rel: i64, bidirectional: bool) {
    let h = cfg.num_heads;
    let pairs = out.len() / h;
    let b = relative_position_bucket(
        rel,
        bidirectional,
        cfg.relative_attention_num_buckets,
        cfg.relative_attention_max_distance,
    );
    for head in 0..h {
        out[head * pairs + at] = table[b * h + head];
    }
}

/// Encoder bias `[heads, len, len]`.
pub fn encoder_bias(cfg: &T5Config, table: &[f32], len: usize) -> Vec<f32> {
    let mut out = vec![0.0; cfg.num_heads * len * len];
    for q in 0..len {
        for k in 0..len {
            put(cfg, table, &mut out, q * len + k, k as i64 - q as i64, true);
        }
    }
    out
}

/// Full-prefix decoder bias `[heads, len, len]`, future keys masked.
pub fn causal_bias(cfg: &T5Config, table: &[f32], len: usize) -> Vec<f32> {
    let mut out = vec![MASKED; cfg.num_heads * len * len];
    for q in 0..len {
        for k in 0..=q {
            put(
                cfg,
                table,
                &mut out,
                q * len + k,
                k as i64 - q as i64,
                false,
            );
        }
    }
    out
}

/// Bias `[heads, capacity + 1]` of the decoder token at position `past` over
/// `capacity` cache rows (the first `past` filled) and, last, itself.
pub fn step_bias(cfg: &T5Config, table: &[f32], past: usize, capacity: usize) -> Vec<f32> {
    let mut out = vec![MASKED; cfg.num_heads * (capacity + 1)];
    for k in 0..past {
        put(cfg, table, &mut out, k, k as i64 - past as i64, false);
    }
    put(cfg, table, &mut out, capacity, 0, false);
    out
}
