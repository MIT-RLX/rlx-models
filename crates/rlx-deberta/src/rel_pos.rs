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

//! Relative positions: the log buckets and the gather index into the
//! relative table.
//!
//! Both position terms read the same index. With `b(r)` the bucketed
//! distance and `span` the table's half-width,
//!
//! ```text
//!   idx(i, j) = clamp(b(i − j) + span, 0, 2·span − 1)
//!   c2p[i, j] = q_i · Pk[idx(i, j)]
//!   p2c[i, j] = k_j · Pq[idx(i, j)]
//! ```
//!
//! The second line is the reference's `-r_pos + att_span` gather followed by
//! a transpose, rewritten with `b(−r) = −b(r)`.
//!
//! The index only spans `idx(i, −(S−1)) ..= idx(i, S−1)` for `S` tokens, so the
//! graph projects only those `rows` of the table instead of all `2·span`: for
//! a 64-token bucket that is 127 rows of EdgeCoder's 1024.
//!
//! ## No per-pair gather
//!
//! `idx(i, j)` depends on `i − j` alone. So the graph gathers the projected
//! rows once per *distance* (`2S − 1` rows, ordered by [`RelIndex::c2p_rows`])
//! and multiplies, `X[i, m] = q_i · Pk[idx(S−1−m)]`. Then
//! `c2p[i, j] = X[i, S−1−i+j]` is a fixed diagonal skew: flatten `X`, drop
//! `S − 1` elements, and re-read it with row stride `2S − 2`. Element
//! `(i, j)` lands at `i·(2S−2) + j + S−1 = i·(2S−1) + (S−1−i) + j`. p2c is
//! the same skew over `k` and the rows in the opposite order
//! ([`RelIndex::p2c_rows`]), giving `[j, i]`, then a transpose.
//!
//! A per-pair `GatherElements` over `[H, S, S]` did the same job, but it took
//! 83 % of a 2048-token CPU forward (3.1 s of 3.7 s).

use crate::config::DebertaConfig;

/// `make_log_bucket_position` for one distance, in the reference's f32
/// arithmetic: within `±bucket_size / 2` the distance is kept, beyond it the
/// magnitude grows logarithmically up to `max_position`.
pub fn log_bucket_position(rel: i64, bucket_size: i64, max_position: i64) -> i64 {
    let mid = bucket_size / 2;
    let abs = if rel < mid && rel > -mid {
        mid - 1
    } else {
        rel.abs()
    };
    if abs <= mid {
        return rel;
    }
    // `abs_pos / mid` is an int tensor's true division (f32); the divisor is a
    // Python float turned into an f32 tensor before the log.
    let ratio = abs as f32 / mid as f32;
    let denom = (((max_position - 1) as f64 / mid as f64) as f32).ln();
    let log_pos = (ratio.ln() / denom * (mid - 1) as f32).ceil() + mid as f32;
    log_pos as i64 * rel.signum()
}

/// The bucketed distance `i − j` as the reference's `build_relative_position`.
pub fn relative_position(cfg: &DebertaConfig, rel: i64) -> i64 {
    if cfg.position_buckets > 0 && cfg.max_relative_positions > 0 {
        log_bucket_position(rel, cfg.position_buckets, cfg.max_relative_positions)
    } else {
        rel
    }
}

/// Which relative-table rows `seq` tokens read, in the two orders the
/// skewed products need.
#[derive(Debug, Clone, PartialEq)]
pub struct RelIndex {
    /// First relative-table row the index reaches.
    pub lo: usize,
    /// Rows `lo .. lo + rows` are projected.
    pub rows: usize,
    /// `2S − 1` entries: `idx(d) − lo` for distance `d = S−1−m` (descending),
    /// as f32, the graph's index dtype.
    pub c2p_rows: Vec<f32>,
    /// The same rows by ascending distance `d = m − (S−1)`.
    pub p2c_rows: Vec<f32>,
}

impl RelIndex {
    pub fn new(cfg: &DebertaConfig, seq: usize) -> Self {
        let span = cfg.att_span() as i64;
        let at = |d: i64| (relative_position(cfg, d) + span).clamp(0, 2 * span - 1);
        let last = seq as i64 - 1;
        // `relative_position` is non-decreasing, so the extremes are the ends.
        let lo = at(-last);
        let hi = at(last);
        let c2p_rows: Vec<f32> = (0..2 * seq as i64 - 1)
            .map(|m| (at(last - m) - lo) as f32)
            .collect();
        let p2c_rows = c2p_rows.iter().rev().copied().collect();
        Self {
            lo: lo as usize,
            rows: (hi - lo + 1) as usize,
            c2p_rows,
            p2c_rows,
        }
    }

    /// `idx(i, j) − lo` for every pair, `[seq, seq]` row-major — what the skew
    /// reproduces; for tests.
    pub fn pairwise(&self, seq: usize) -> Vec<f32> {
        let last = seq - 1;
        let mut out = Vec::with_capacity(seq * seq);
        for i in 0..seq {
            for j in 0..seq {
                // d = i − j sits at m = S−1−d = S−1−i+j.
                out.push(self.c2p_rows[last - i + j]);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edgecoder() -> DebertaConfig {
        DebertaConfig::from_json_str(include_str!("../tests/fixtures/edgecoder-31m.config.json"))
            .unwrap()
    }

    #[test]
    fn short_distances_are_exact() {
        for r in -256..=256 {
            assert_eq!(log_bucket_position(r, 512, 2048), r);
        }
    }

    #[test]
    fn bucket_is_odd_and_monotone() {
        let mut prev = log_bucket_position(-9000, 512, 2048);
        for r in -9000..=9000i64 {
            let b = log_bucket_position(r, 512, 2048);
            assert_eq!(log_bucket_position(-r, 512, 2048), -b, "r = {r}");
            assert!(b >= prev, "not monotone at {r}");
            prev = b;
        }
        // Distance max_position − 1 lands on the last bucket, 2·mid − 1.
        assert_eq!(log_bucket_position(2047, 512, 2048), 511);
    }

    #[test]
    fn index_covers_only_the_rows_it_reads() {
        let cfg = edgecoder();
        for seq in [1, 2, 64, 257, 600, 3000] {
            let ix = RelIndex::new(&cfg, seq);
            assert_eq!(ix.c2p_rows.len(), 2 * seq - 1);
            let max = ix.c2p_rows.iter().cloned().fold(0f32, f32::max) as usize;
            let min = ix.c2p_rows.iter().cloned().fold(f32::MAX, f32::min) as usize;
            assert_eq!(min, 0, "seq {seq}");
            assert_eq!(max + 1, ix.rows, "seq {seq}");
            assert!(ix.lo + ix.rows <= 2 * cfg.att_span(), "seq {seq}");
        }
        // Up to mid tokens, every distance is its own row.
        assert_eq!(RelIndex::new(&cfg, 64).rows, 127);
        // Diagonal is distance 0 → row `span − lo`.
        let ix = RelIndex::new(&cfg, 5);
        assert_eq!(ix.pairwise(5)[0] as usize + ix.lo, cfg.att_span());
        // Pair (i, j) reads distance i − j, directly from the bucket function.
        let span = cfg.att_span() as i64;
        let seq = 300;
        let ix = RelIndex::new(&cfg, seq);
        let pw = ix.pairwise(seq);
        for (i, j) in [(0, 0), (0, 299), (299, 0), (150, 7), (3, 290)] {
            let want = (relative_position(&cfg, i as i64 - j as i64) + span) as usize - ix.lo;
            assert_eq!(pw[i * seq + j] as usize, want, "({i}, {j})");
        }
    }
}
