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

//! The parameter-free Marlin operations (`marlin-kv`), on host rows.
//!
//! Phase 1 maps an intermediate state back onto the input embeddings
//! ([`soft_decode_topk`]); phase 2 places the result right after BOS
//! ([`inject_virtual_prefix`]) or into an existing register
//! ([`overwrite_register_slots`]).

use anyhow::{Result, bail};
use std::ops::Range;

/// Where a batch keeps its padding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Padding {
    Left,
    Right,
}

/// The mean over tokens of each embedding row's RMS (`rows`: row-major,
/// `dim` wide), the scale [`soft_decode_topk`] matches.
pub fn embedding_rms(rows: &[f32], dim: usize) -> f32 {
    let n = rows.len() / dim;
    (rows.chunks_exact(dim).map(row_rms).sum::<f64>() / n as f64) as f32
}

/// RMS of one row, with the reference's 1e-12 variance floor.
pub(crate) fn row_rms(row: &[f32]) -> f64 {
    let s: f64 = row.iter().map(|&x| x as f64 * x as f64).sum();
    (s / row.len() as f64).max(1e-12).sqrt()
}

/// `z = Σ softmax(top-k logits / τ) · E_in[token]`, rescaled to `ref_rms` when
/// given: the paper's projection from output logits onto the input embedding
/// table. `row` returns a token's embedding.
///
/// `k` is capped at the vocabulary; the paper uses `k = 128, τ = 1`,
/// Marlin-4B-Dory's evaluation `k = 8`.
pub fn soft_decode_topk(
    logits: &[f32],
    k: usize,
    tau: f32,
    ref_rms: Option<f32>,
    mut row: impl FnMut(u32) -> Result<Vec<f32>>,
) -> Result<Vec<f32>> {
    if k == 0 || tau <= 0.0 || tau.is_nan() {
        bail!("marlin: k and tau must be positive, got k = {k}, tau = {tau}");
    }
    if logits.is_empty() {
        bail!("marlin: no logits");
    }
    let k = k.min(logits.len());
    let mut order: Vec<u32> = (0..logits.len() as u32).collect();
    let by_logit = |a: &u32, b: &u32| {
        logits[*b as usize]
            .total_cmp(&logits[*a as usize])
            .then(a.cmp(b))
    };
    if k < order.len() {
        order.select_nth_unstable_by(k - 1, by_logit);
        order.truncate(k);
    }
    order.sort_unstable_by(by_logit);
    let max = logits[order[0] as usize] as f64;
    let p: Vec<f64> = order
        .iter()
        .map(|&i| ((logits[i as usize] as f64 - max) / tau as f64).exp())
        .collect();
    let total: f64 = p.iter().sum();
    let mut z: Vec<f64> = Vec::new();
    for (&id, p) in order.iter().zip(&p) {
        let e = row(id)?;
        z.resize(e.len(), 0.0);
        for (z, &e) in z.iter_mut().zip(&e) {
            *z += p / total * e as f64;
        }
    }
    let scale = match ref_rms {
        Some(r) => {
            let ms = z.iter().map(|x| x * x).sum::<f64>() / z.len() as f64;
            r as f64 / ms.max(1e-12).sqrt()
        }
        None => 1.0,
    };
    Ok(z.into_iter().map(|x| (x * scale) as f32).collect())
}

/// Index just past the BOS tokens of a row of `len` positions.
fn after_bos(mask: Option<&[u8]>, len: usize, bos: usize, pad: Padding) -> Option<usize> {
    match (mask, pad) {
        (Some(m), Padding::Left) => m.iter().position(|&x| x != 0).map(|f| (f + bos).min(len)),
        _ => Some(bos),
    }
}

/// `[BOS, z₁…z_M, x₂…x_T]` for one sequence: `slots` (`M` rows of `dim`)
/// inserted into `prompt` (`T` rows) after its first `bos_count` tokens.
/// With a `mask` (1 = token) the updated mask comes back too, and a
/// left-padded row gets the slots after its padding and BOS. An all-padding
/// row stays all padding.
pub fn inject_virtual_prefix(
    prompt: &[f32],
    slots: &[f32],
    dim: usize,
    mask: Option<&[u8]>,
    bos_count: usize,
    padding: Padding,
) -> Result<(Vec<f32>, Option<Vec<u8>>)> {
    if dim == 0 || !prompt.len().is_multiple_of(dim) || !slots.len().is_multiple_of(dim) {
        bail!("marlin: prompt and slots must be rows of {dim}");
    }
    let (t, m) = (prompt.len() / dim, slots.len() / dim);
    if bos_count > t {
        bail!("marlin: bos_count must be in [0, {t}], got {bos_count}");
    }
    if let Some(mask) = mask
        && mask.len() != t
    {
        bail!("marlin: mask of {} for {t} tokens", mask.len());
    }
    let live = mask.is_none_or(|m| m.iter().any(|&x| x != 0));
    let Some(at) = after_bos(mask, t, bos_count, padding) else {
        // Left-padded and empty: the reference returns zeros.
        return Ok((vec![0.0; (t + m) * dim], Some(vec![0; t + m])));
    };
    let mut out = Vec::with_capacity(prompt.len() + slots.len());
    out.extend_from_slice(&prompt[..at * dim]);
    out.extend_from_slice(slots);
    out.extend_from_slice(&prompt[at * dim..]);
    if let (Some(mask), Padding::Left) = (mask, padding) {
        // The reference builds left-padded rows from zeros: its padding
        // positions hold zeros rather than the prompt's pad embeddings.
        let first = mask.iter().position(|&x| x != 0).unwrap_or(0);
        out[..first * dim].fill(0.0);
    }
    let mask = mask.map(|mask| {
        let mut o = mask[..at].to_vec();
        o.extend(std::iter::repeat_n(live as u8, m));
        o.extend_from_slice(&mask[at..]);
        o
    });
    Ok((out, mask))
}

/// Replace the register right after BOS with `slots` in place: a hop at a
/// constant sequence length.
pub fn overwrite_register_slots(
    seq: &mut [f32],
    slots: &[f32],
    dim: usize,
    mask: Option<&[u8]>,
    bos_count: usize,
    padding: Padding,
) -> Result<()> {
    if dim == 0 || !seq.len().is_multiple_of(dim) || !slots.len().is_multiple_of(dim) {
        bail!("marlin: sequence and slots must be rows of {dim}");
    }
    let (t, m) = (seq.len() / dim, slots.len() / dim);
    if let Some(mask) = mask
        && mask.len() != t
    {
        bail!("marlin: mask of {} for {t} tokens", mask.len());
    }
    let Some(at) = after_bos(mask, t, bos_count, padding) else {
        return Ok(());
    };
    if at + m > t {
        bail!("marlin: BOS + register ({at} + {m}) exceeds the sequence ({t})");
    }
    seq[at * dim..(at + m) * dim].copy_from_slice(slots);
    Ok(())
}

/// The tokens covering the first occurrence of `sub` in `prompt`
/// (case-insensitive, whole word if there is one), from a tokenizer's byte
/// `offsets`. `has_bos` shifts the span by the BOS the offsets leave out.
pub fn find_subspan_tokens(
    offsets: &[(usize, usize)],
    prompt: &str,
    sub: &str,
    has_bos: bool,
) -> Option<Range<usize>> {
    if sub.is_empty() {
        return None;
    }
    let word = |c: char| c.is_alphanumeric() || c == '_';
    // Matches are compared char by char on the original text, so the byte
    // range stays valid where lowercasing changes a character's length.
    let match_at = |start: usize| -> Option<usize> {
        let mut rest = prompt[start..].char_indices();
        let mut end = start;
        for s in sub.chars() {
            let (i, c) = rest.next()?;
            if !c.to_lowercase().eq(s.to_lowercase()) {
                return None;
            }
            end = start + i + c.len_utf8();
        }
        Some(end)
    };
    let mut first = None;
    let mut whole = None;
    for (start, _) in prompt.char_indices() {
        let Some(end) = match_at(start) else { continue };
        first.get_or_insert((start, end));
        let free = !prompt[..start].chars().next_back().is_some_and(word)
            && !prompt[end..].chars().next().is_some_and(word);
        if free {
            whole = Some((start, end));
            break;
        }
    }
    let (start, end) = whole.or(first)?;
    let hit = |&(s, e): &(usize, usize)| e > s && s < end && e > start;
    let a = offsets.iter().position(hit)?;
    let b = offsets.iter().rposition(hit)?;
    let shift = has_bos as usize;
    Some(a + shift..b + 1 + shift)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_matches_the_embedding_rms() {
        let table = [[1.0f32, 0.0], [0.0, 2.0], [3.0, 3.0]];
        let flat: Vec<f32> = table.concat();
        let rms = embedding_rms(&flat, 2);
        let row = |i: u32| Ok(table[i as usize].to_vec());
        let z = soft_decode_topk(&[1.0, 0.5, -4.0], 2, 1.0, Some(rms), row).unwrap();
        assert!((row_rms(&z) - rms as f64).abs() < 1e-6);
        // k = 1 without rescaling is the embedding itself.
        let z = soft_decode_topk(&[1.0, 5.0, -4.0], 1, 1.0, None, row).unwrap();
        assert_eq!(z, table[1]);
        // A tiny temperature must not overflow; a zero table must not give NaN.
        let z = soft_decode_topk(&[40.0, 5.0, -4.0], 3, 1e-4, None, row).unwrap();
        assert_eq!(z, table[0]);
        let z = soft_decode_topk(&[1.0, 0.0], 9, 1.0, Some(0.0), |_| Ok(vec![0.0; 2])).unwrap();
        assert_eq!(z, [0.0, 0.0]);
        assert!(soft_decode_topk(&[1.0], 0, 1.0, None, row).is_err());
        assert!(soft_decode_topk(&[1.0], 1, 0.0, None, row).is_err());
    }

    /// The cases of the reference's `tests/test_marlin_ops.py`.
    #[test]
    fn prefix_injection_right_left_and_all_padding() {
        let prompt: Vec<f32> = (0..5).map(|x| x as f32).collect();
        let slots = [-1.0f32, -1.0];
        let run = |mask: &[u8], pad| {
            inject_virtual_prefix(&prompt, &slots, 1, Some(mask), 1, pad).unwrap()
        };
        let (x, m) = run(&[1, 1, 1, 1, 0], Padding::Right);
        assert_eq!(x, [0.0, -1.0, -1.0, 1.0, 2.0, 3.0, 4.0]);
        assert_eq!(m.unwrap(), [1, 1, 1, 1, 1, 1, 0]);
        assert_eq!(run(&[0; 5], Padding::Right).1.unwrap(), [0; 7]);
        let (x, m) = run(&[0, 0, 1, 1, 1], Padding::Left);
        assert_eq!(x, [0.0, 0.0, 2.0, -1.0, -1.0, 3.0, 4.0]);
        assert_eq!(m.unwrap(), [0, 0, 1, 1, 1, 1, 1]);
        assert_eq!(
            run(&[0, 1, 0, 1, 1], Padding::Left).1.unwrap(),
            [0, 1, 1, 1, 0, 1, 1]
        );
        assert_eq!(run(&[0; 5], Padding::Left).1.unwrap(), [0; 7]);
        assert!(inject_virtual_prefix(&prompt, &slots, 1, None, 6, Padding::Right).is_err());
    }

    #[test]
    fn register_overwrite_keeps_the_length() {
        let prompt: Vec<f32> = (0..6).map(|x| x as f32).collect();
        let (mut x, _) =
            inject_virtual_prefix(&prompt, &[9.0], 1, None, 1, Padding::Right).unwrap();
        for hop in 0..100 {
            overwrite_register_slots(&mut x, &[hop as f32], 1, None, 1, Padding::Right).unwrap();
        }
        assert_eq!(x, [0.0, 99.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        let mask = [0u8, 0, 1, 1, 1, 1];
        let (mut x, m) =
            inject_virtual_prefix(&prompt, &[9.0], 1, Some(&mask), 1, Padding::Left).unwrap();
        overwrite_register_slots(&mut x, &[7.0], 1, m.as_deref(), 1, Padding::Left).unwrap();
        assert_eq!(x, [0.0, 0.0, 2.0, 7.0, 3.0, 4.0, 5.0]);
        assert!(overwrite_register_slots(&mut x, &[0.0; 7], 1, None, 1, Padding::Right).is_err());
    }

    #[test]
    fn subspans_cover_leading_space_tokens() {
        let p = "the person Ju is Julia";
        let off = [(0, 3), (3, 10), (10, 13), (13, 16), (16, 19), (19, 22)];
        assert_eq!(find_subspan_tokens(&off, p, "ju", true), Some(3..4));
        assert_eq!(find_subspan_tokens(&off, p, "Julia", false), Some(4..6));
        assert_eq!(find_subspan_tokens(&off, p, "ulia", false), Some(4..6));
        assert_eq!(find_subspan_tokens(&off, p, "Zed", true), None);
    }
}
