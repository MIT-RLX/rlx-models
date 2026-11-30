// RLX models — quantization compiler on language models.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: GPL-3.0-only

//! Token windows from a text file.

use std::path::Path;

use anyhow::{Context, Result, anyhow, ensure};
use rlx_quantc::measure::Batch;

/// Tokenize at most `max_bytes` of `text` with `tokenizer` (a
/// `tokenizer.json`), cut on a line break.
pub fn tokens(tokenizer: &Path, text: &Path, max_bytes: usize) -> Result<Vec<u32>> {
    let tok = tokenizers::Tokenizer::from_file(tokenizer)
        .map_err(|e| anyhow!("{}: {e}", tokenizer.display()))?;
    let s = std::fs::read_to_string(text).with_context(|| text.display().to_string())?;
    let mut end = s.len().min(max_bytes);
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    let s = match s[..end].rfind('\n') {
        Some(i) if end < s.len() => &s[..i],
        _ => &s[..end],
    };
    let enc = tok.encode(s, false).map_err(|e| anyhow!("encode: {e}"))?;
    Ok(enc.get_ids().to_vec())
}

/// `n` windows of `seq` tokens spread evenly over `ids` (no overlap).
pub fn windows(ids: &[u32], seq: usize, n: usize) -> Result<Vec<Vec<u32>>> {
    ensure!(
        ids.len() >= n * seq,
        "{} tokens: too few for {n} windows of {seq}",
        ids.len()
    );
    let stride = ids.len() / n;
    Ok((0..n)
        .map(|k| ids[k * stride..k * stride + seq].to_vec())
        .collect())
}

/// One batch per window, fed as the graph input `input`.
pub fn batches(windows: &[Vec<u32>], input: &str) -> Vec<Batch> {
    windows
        .iter()
        .map(|w| vec![(input.to_string(), w.iter().map(|&t| t as f32).collect())])
        .collect()
}
