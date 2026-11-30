// RLX models — quantization compiler on language models.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: GPL-3.0-only

//! LM glue for [`rlx_quantc`]: the compiler itself is model-agnostic (any
//! graph with logits over a last axis); this crate supplies what a language
//! model needs around it.
//!
//! - [`text`] — token windows from a text file, as calibration or held-out
//!   [`rlx_quantc::measure::Batch`]es.
//! - [`mix`] — llama.cpp's stock mixes (Q4_K_M, …) as fixed-rule plans, the
//!   references a compiled plan is compared against at equal size.
//! - [`names`] — layer index and role from HF-style param names.
//! - [`inkling`] — Inkling 2 as an [`rlx_quantc::Model`] through a Q8_0 carrier.
//!
//! The `quantc-qwen3` and `quantc-inkling2` binaries run measure → allocate →
//! score on Qwen3 and Inkling-2-Mini.

pub mod inkling;
pub mod mix;
pub mod names;
pub mod text;

/// `reference KL ÷ compiled KL` in words: "2.49× lower" or "2.27× higher".
pub fn ratio_words(r: f64) -> String {
    if r >= 1.0 {
        format!("{r:.2}× lower")
    } else {
        format!("{:.2}× higher", 1.0 / r)
    }
}

/// `Σ` KL of `q`'s rows (raw logits, rows of `v`) from the log-probabilities
/// next in `f`, read 32 positions at a time; and the row count.
pub fn kl_from_reader(
    f: &mut impl std::io::Read,
    q: &[f32],
    v: usize,
) -> anyhow::Result<(f64, usize)> {
    let mut sum = 0f64;
    let mut buf = Vec::new();
    for q in q.chunks(32 * v) {
        buf.resize(q.len() * 4, 0);
        f.read_exact(&mut buf)?;
        let lp: Vec<f32> = buf
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        sum += rlx_quantc::measure::kl_rows_sum(&lp, q, v);
    }
    Ok((sum, q.len() / v))
}
