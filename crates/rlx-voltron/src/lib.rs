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

//! Voltron Mini (`Akahsizrr/voltron-1.2-mini`): an LFM3 text model
//! (`Lfm3ForCausalLM`, from `LiquidAI/LFM3-1.7B`) with a **conditional n-gram
//! memory** added after six of its layers.
//!
//! The backbone is [`rlx_lfm3_audio::Lfm3Lm`], read from the HF checkpoint.
//! The memory (`voltron_ngram.py`, `VoltronNgramPLE`) is an
//! [`LmExtension`](rlx_lfm3_audio::LmExtension) ([`memory::NgramMemory`]):
//! after its layer, each module hashes the last 2..`ngram_size` tokens into
//! rows of a large table (host side, [`NgramHash`]), projects them to a key
//! and a value, gates the value by a context gate (key · normed hidden) times
//! a domain gate (a learned scalar of the hidden), runs a dilated causal
//! depthwise convolution and adds `silu` of it to the residual. Its tables
//! (3.0 B rows of parameters in the 1.2 release) stay on disk and are read a
//! row at a time from `ngram_mmap/layer_{m}_embed.pt`.
//!
//! ```no_run
//! let mut v = rlx_voltron::Voltron::open("weights/lm/voltron-1.2-mini", rlx_runtime::Device::Cpu)?;
//! let out = v.lm.generate_greedy(&[124894, 1046, 5039], 32)?;
//! # anyhow::Ok(())
//! ```

pub mod memory;

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::path::Path;

pub use memory::NgramMemory;
pub use rlx_lfm3_audio::Lfm3Lm;

/// One n-gram module, as `ngram_mmap/manifest.json` describes it.
#[derive(Debug, Clone, Deserialize)]
pub struct NgramSpec {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub embed_dim: usize,
    pub base_bucket: u64,
    /// Zero-based layer whose output the module adds to.
    pub inject_layer: usize,
    pub conv_kernel: usize,
    pub conv_dilation: usize,
    /// Index of the module (it seeds the hash and the prime moduli).
    pub layer_index: u64,
    pub seed: u64,
    pub eos_token_id: u32,
    pub pad_token_id: Option<u32>,
    pub norm_eps: f32,
    #[serde(default = "yes")]
    pub use_domain_gate: bool,
}

fn yes() -> bool {
    true
}

impl NgramSpec {
    /// Hash heads: `heads_per_ngram` for each order `2..=ngram_size`.
    pub fn n_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    /// Width of one table row.
    pub fn head_dim(&self) -> usize {
        self.embed_dim / self.n_heads()
    }

    /// Tokens of history a position's n-grams reach back over.
    pub fn context_len(&self) -> usize {
        self.ngram_size - 1
    }

    /// Positions the convolution reaches back over.
    pub fn conv_reach(&self) -> usize {
        (self.conv_kernel - 1) * self.conv_dilation
    }

    pub fn validate(&self) -> Result<()> {
        if self.ngram_size < 2
            || self.n_heads() == 0
            || !self.embed_dim.is_multiple_of(self.n_heads())
        {
            bail!(
                "voltron: embed_dim {} does not split over {} n-gram heads",
                self.embed_dim,
                self.n_heads()
            );
        }
        if self.conv_kernel == 0 || self.conv_dilation == 0 {
            bail!("voltron: the convolution needs a kernel and a dilation");
        }
        Ok(())
    }
}

/// The modules of `ngram_mmap/manifest.json`.
pub fn read_manifest(dir: &Path) -> Result<Vec<NgramSpec>> {
    #[derive(Deserialize)]
    struct Manifest {
        configs: Vec<NgramSpec>,
    }
    let path = dir.join("manifest.json");
    let m: Manifest = serde_json::from_str(
        &std::fs::read_to_string(&path).with_context(|| format!("reading {path:?}"))?,
    )
    .with_context(|| format!("parsing {path:?}"))?;
    for s in &m.configs {
        s.validate()?;
    }
    Ok(m.configs)
}

const MASK: u64 = u64::MAX;
const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const PRIME_1: u64 = 0x9E37_79B1;

fn splitmix64(v: u64) -> u64 {
    let v = v.wrapping_add(GAMMA);
    let v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    v ^ (v >> 31)
}

fn is_prime(v: u64) -> bool {
    if v < 2 {
        return false;
    }
    if v.is_multiple_of(2) {
        return v == 2;
    }
    let mut d = 3;
    while d * d <= v {
        if v.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

/// The `n`-th prime after `start`.
fn nth_prime_after(start: u64, n: u64) -> u64 {
    let mut p = start;
    for _ in 0..n {
        p += 1;
        while !is_prime(p) {
            p += 1;
        }
    }
    p
}

/// The hash of one module: which table rows a position reads.
///
/// `NgramEmbedding` in `voltron_ngram.py`: for order `o` (2..=`ngram_size`)
/// the last `o` tokens are mixed as `Σ⊕ token[t − p] · multiplier[p]` in
/// wrapping int64, and head `h` of that order reads row
/// `offset[h] + (mixed mod prime[h])` (non-negative remainder). A token
/// before the start of the sequence, or before the last end-of-sequence or
/// pad token, reads as the end-of-sequence id.
#[derive(Debug, Clone)]
pub struct NgramHash {
    pub multipliers: Vec<i64>,
    /// Prime modulus of each head.
    pub sizes: Vec<i64>,
    /// First row of each head's slice of the table.
    pub offsets: Vec<i64>,
    /// Table rows, padded to a multiple of 128.
    pub rows: u64,
    ngram: usize,
    heads_per_ngram: usize,
    eos: u32,
    pad: Option<u32>,
}

impl NgramHash {
    pub fn derive(s: &NgramSpec) -> Self {
        let mult_max = i64::MAX as u64 / (s.vocab_size.max(1) as u64);
        let half = (mult_max / 2).max(1);
        let base = s.seed.wrapping_add(PRIME_1.wrapping_mul(s.layer_index));
        let multipliers = (0..s.ngram_size as u64)
            .map(|i| {
                (2 * (splitmix64(base.wrapping_add(GAMMA.wrapping_mul(i + 1)) & MASK) % half) + 1)
                    as i64
            })
            .collect();
        let n = s.n_heads() as u64;
        let (mut sizes, mut offsets, mut total) = (Vec::new(), Vec::new(), 0u64);
        for h in 0..n {
            let p = nth_prime_after(s.base_bucket - 1, s.layer_index * n + h + 1);
            sizes.push(p as i64);
            offsets.push(total as i64);
            total += p;
        }
        Self {
            multipliers,
            sizes,
            offsets,
            rows: total.div_ceil(128) * 128,
            ngram: s.ngram_size,
            heads_per_ngram: s.heads_per_ngram,
            eos: s.eos_token_id,
            pad: s.pad_token_id,
        }
    }

    fn boundary(&self, id: u32) -> bool {
        id == self.eos || self.pad == Some(id)
    }

    /// Rows `[new.len(), n_heads]` (row-major) for tokens `new`, given the
    /// tokens before them (`hist`; only the last `ngram_size − 1` matter).
    pub fn rows_for(&self, hist: &[u32], new: &[u32]) -> Vec<u64> {
        let full: Vec<u32> = hist.iter().chain(new).copied().collect();
        let heads = (self.ngram - 1) * self.heads_per_ngram;
        let mut out = Vec::with_capacity(new.len() * heads);
        let mut last_boundary: Option<usize> = None;
        for t in 0..full.len() {
            // Segment start: after the last boundary strictly before `t`.
            let seg_start = last_boundary.map_or(0, |b| b + 1);
            if t >= hist.len() {
                let shifted = |s: usize| -> i64 {
                    if t >= s && t - seg_start >= s {
                        full[t - s] as i64
                    } else {
                        self.eos as i64
                    }
                };
                for order in 2..=self.ngram {
                    let mut mixed = shifted(0).wrapping_mul(self.multipliers[0]);
                    for p in 1..order {
                        mixed ^= shifted(p).wrapping_mul(self.multipliers[p]);
                    }
                    for j in 0..self.heads_per_ngram {
                        let h = (order - 2) * self.heads_per_ngram + j;
                        out.push((mixed.rem_euclid(self.sizes[h]) + self.offsets[h]) as u64);
                    }
                }
            }
            if self.boundary(full[t]) {
                last_boundary = Some(t);
            }
        }
        out
    }
}

/// Voltron: the LFM3 backbone with its n-gram memory.
pub struct Voltron {
    pub lm: Lfm3Lm,
}

impl Voltron {
    /// The model directory: HF `config.json` + `model.safetensors` and the
    /// `ngram_mmap/` the release ships beside them.
    pub fn open(dir: impl AsRef<Path>, device: rlx_runtime::Device) -> Result<Self> {
        let dir = dir.as_ref();
        let memory = NgramMemory::open(&dir.join("ngram_mmap"))?;
        let lm = Lfm3Lm::open_hf(dir, device)?;
        for m in memory.specs() {
            if m.inject_layer >= lm.cfg.spec.layers.len() || m.hidden_size != lm.cfg.spec.hidden {
                bail!(
                    "voltron: n-gram module at layer {} (hidden {}) does not fit the {}-layer, {}-wide backbone",
                    m.inject_layer,
                    m.hidden_size,
                    lm.cfg.spec.layers.len(),
                    lm.cfg.spec.hidden
                );
            }
        }
        Ok(Self {
            lm: lm.with_extension(Box::new(memory)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> NgramSpec {
        NgramSpec {
            hidden_size: 8,
            vocab_size: 300,
            ngram_size: 3,
            heads_per_ngram: 2,
            embed_dim: 16,
            base_bucket: 53,
            inject_layer: 0,
            conv_kernel: 4,
            conv_dilation: 2,
            layer_index: 1,
            seed: 7,
            eos_token_id: 299,
            pad_token_id: Some(298),
            norm_eps: 1e-5,
            use_domain_gate: true,
        }
    }

    /// Module 1 skips the first module's primes: its heads take the 5th..8th
    /// primes after 52 (53, 59, 61, 67, **71, 73, 79, 83**).
    #[test]
    fn primes_continue_across_modules() {
        let h = NgramHash::derive(&spec());
        assert_eq!(h.sizes, vec![71, 73, 79, 83]);
        assert_eq!(h.offsets, vec![0, 71, 144, 223]);
        assert_eq!(h.rows, 384);
        assert!(h.multipliers.iter().all(|m| m % 2 == 1 && *m > 0));
    }

    /// Feeding a sequence in pieces with its history reads the same rows as
    /// feeding it whole — including across an end-of-sequence reset.
    #[test]
    fn history_makes_pieces_match_the_whole() {
        let h = NgramHash::derive(&spec());
        let ids = [5, 17, 42, 299, 42, 17, 3, 298, 9, 9];
        let whole = h.rows_for(&[], &ids);
        let mut pieces = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            let hist = &ids[i.saturating_sub(2)..i];
            pieces.extend(h.rows_for(hist, &[id]));
        }
        assert_eq!(pieces, whole);
    }

    /// Right after an end-of-sequence token every n-gram restarts: the rows
    /// are those of the token at the very start of a sequence.
    #[test]
    fn an_end_of_sequence_resets_the_windows() {
        let h = NgramHash::derive(&spec());
        let fresh = h.rows_for(&[], &[42]);
        let after = h.rows_for(&[5, 17, 299], &[42]);
        assert_eq!(fresh, after);
        assert_ne!(h.rows_for(&[5, 17], &[42]), fresh);
    }
}
