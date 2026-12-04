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

//! Transparent splitting of llama.cpp's merged GGUF tensors.
//!
//! Qwen4 checkpoints converted by llama.cpp (`qwen4exp.cpp` / Unsloth GGUFs)
//! fuse four tensor pairs along their output dimension (`ne1` in GGML):
//!
//! * `attn_qkv_gate.weight` -> `attn_qkv.weight` + `attn_gate.weight`
//! * `ssm_beta_alpha.weight` -> `ssm_beta.weight` + `ssm_alpha.weight`
//! * `hc_attn_down_inject.weight` -> `hc_attn_down.weight` + `hc_attn_inject.weight`
//! * `hc_ffn_down_inject.weight` -> `hc_ffn_down.weight` + `hc_ffn_inject.weight`
//!
//! Because GGUF quant blocks pack along `in_dim` (`ne0`), every row is
//! self-contained and byte-exact row slices reproduce the unmerged tensors
//! without re-quantizing. [`SplitMergedSource`] wraps any [`WeightSource`] and
//! splits those pairs lazily on demand, leaving unmerged checkpoints untouched.

use anyhow::{Result, bail};
use rlx_flow::{GgufPackedBank, GgufPackedLinear, WeightSource};
use rlx_ir::DType;
use std::collections::HashMap;

use crate::config::{LayerKind, Qwen4ExpConfig};

#[derive(Debug, Clone)]
struct SplitSpec {
    merged_key: String,
    sibling_key: String,
    is_first: bool,
    first_rows: usize,
    second_rows: usize,
}

/// [`WeightSource`] adapter that splits llama.cpp-merged Qwen4 GGUF tensors
/// into the separate projections read by the crate's emitters.
pub struct SplitMergedSource<'a> {
    inner: &'a mut dyn WeightSource,
    specs: HashMap<String, SplitSpec>,
    packed_cache: HashMap<String, GgufPackedLinear>,
    /// Un-transposed `[out_dim, in_dim]` slices cached when the first half is read.
    dense_cache: HashMap<String, (Vec<f32>, Vec<usize>)>,
}

impl<'a> SplitMergedSource<'a> {
    /// Wrap `inner` with split rules derived from `cfg` (trunk + optional MTP block).
    pub fn new(cfg: &Qwen4ExpConfig, inner: &'a mut dyn WeightSource) -> Self {
        let mut specs = HashMap::new();
        let qkv_w = cfg.gdn_conv_dim();
        let gate_w = cfg.ssm_inner_size;
        let beta_w = cfg.n_v_heads();
        let lr = cfg.hc_lowrank;
        let hc = cfg.hc_count;

        let mut add_pair = |merged: String, first: String, second: String, r0: usize, r1: usize| {
            specs.insert(
                first.clone(),
                SplitSpec {
                    merged_key: merged.clone(),
                    sibling_key: second.clone(),
                    is_first: true,
                    first_rows: r0,
                    second_rows: r1,
                },
            );
            specs.insert(
                second,
                SplitSpec {
                    merged_key: merged,
                    sibling_key: first,
                    is_first: false,
                    first_rows: r0,
                    second_rows: r1,
                },
            );
        };

        // Cover trunk blocks and the trailing MTP block index so MTP GGUFs work too.
        for i in 0..=cfg.num_hidden_layers {
            let b = format!("blk.{i}");
            add_pair(
                format!("{b}.hc_attn_down_inject.weight"),
                format!("{b}.hc_attn_down.weight"),
                format!("{b}.hc_attn_inject.weight"),
                lr,
                hc,
            );
            add_pair(
                format!("{b}.hc_ffn_down_inject.weight"),
                format!("{b}.hc_ffn_down.weight"),
                format!("{b}.hc_ffn_inject.weight"),
                lr,
                hc,
            );
            if i < cfg.num_hidden_layers && cfg.layer_kind(i) == LayerKind::Linear {
                add_pair(
                    format!("{b}.attn_qkv_gate.weight"),
                    format!("{b}.attn_qkv.weight"),
                    format!("{b}.attn_gate.weight"),
                    qkv_w,
                    gate_w,
                );
                add_pair(
                    format!("{b}.ssm_beta_alpha.weight"),
                    format!("{b}.ssm_beta.weight"),
                    format!("{b}.ssm_alpha.weight"),
                    beta_w,
                    beta_w,
                );
            }
        }

        Self {
            inner,
            specs,
            packed_cache: HashMap::new(),
            dense_cache: HashMap::new(),
        }
    }
}

fn transpose_2d(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; data.len()];
    for r in 0..rows {
        let src = &data[r * cols..(r + 1) * cols];
        for (c, &v) in src.iter().enumerate() {
            out[c * rows + r] = v;
        }
    }
    out
}

fn maybe_transpose(data: Vec<f32>, shape: Vec<usize>, transpose: bool) -> (Vec<f32>, Vec<usize>) {
    if !transpose || shape.len() != 2 {
        return (data, shape);
    }
    let (rows, cols) = (shape[0], shape[1]);
    (transpose_2d(&data, rows, cols), vec![cols, rows])
}

fn split_packed_linear(
    merged: GgufPackedLinear,
    spec: &SplitSpec,
) -> Result<(GgufPackedLinear, GgufPackedLinear)> {
    let total_rows = spec.first_rows + spec.second_rows;
    if merged.out_dim != total_rows {
        bail!(
            "qwen4exp: merged tensor `{}` has {} rows, expected {} ({} + {})",
            spec.merged_key,
            merged.out_dim,
            total_rows,
            spec.first_rows,
            spec.second_rows
        );
    }
    if !merged.w_q.len().is_multiple_of(total_rows) {
        bail!(
            "qwen4exp: merged tensor `{}` byte length {} is not divisible by {} rows",
            spec.merged_key,
            merged.w_q.len(),
            total_rows
        );
    }
    let row_bytes = merged.w_q.len() / total_rows;
    let byte_split = spec.first_rows * row_bytes;
    let (w0, w1) = merged.w_q.split_at(byte_split);
    let (b0, b1) = if merged.bias.is_empty() {
        (Vec::new(), Vec::new())
    } else if merged.bias.len() == total_rows {
        let (x, y) = merged.bias.split_at(spec.first_rows);
        (x.to_vec(), y.to_vec())
    } else {
        bail!(
            "qwen4exp: merged tensor `{}` bias len {} != {} rows",
            spec.merged_key,
            merged.bias.len(),
            total_rows
        );
    };
    let first = GgufPackedLinear {
        w_q: w0.to_vec(),
        scheme: merged.scheme,
        in_dim: merged.in_dim,
        out_dim: spec.first_rows,
        bias: b0,
    };
    let second = GgufPackedLinear {
        w_q: w1.to_vec(),
        scheme: merged.scheme,
        in_dim: merged.in_dim,
        out_dim: spec.second_rows,
        bias: b1,
    };
    Ok((first, second))
}

impl WeightSource for SplitMergedSource<'_> {
    fn take(&mut self, key: &str, transpose: bool) -> Result<(Vec<f32>, Vec<usize>)> {
        if let Some((data, shape)) = self.dense_cache.remove(key) {
            return Ok(maybe_transpose(data, shape, transpose));
        }
        let Some(spec) = self.specs.get(key).cloned() else {
            return self.inner.take(key, transpose);
        };
        match self.inner.take(key, transpose) {
            Ok(v) => Ok(v),
            Err(first_err) => {
                let Ok((data, shape)) = self.inner.take(&spec.merged_key, false) else {
                    return Err(first_err);
                };
                let total_rows = spec.first_rows + spec.second_rows;
                if shape.len() != 2 || shape[0] != total_rows {
                    bail!(
                        "qwen4exp: merged tensor `{}` has shape {:?}, expected [{total_rows}, in]",
                        spec.merged_key,
                        shape
                    );
                }
                let in_dim = shape[1];
                let split = spec.first_rows * in_dim;
                let first = (data[..split].to_vec(), vec![spec.first_rows, in_dim]);
                let second = (data[split..].to_vec(), vec![spec.second_rows, in_dim]);
                if spec.is_first {
                    self.dense_cache.insert(spec.sibling_key, second);
                    Ok(maybe_transpose(first.0, first.1, transpose))
                } else {
                    self.dense_cache.insert(spec.sibling_key, first);
                    Ok(maybe_transpose(second.0, second.1, transpose))
                }
            }
        }
    }

    fn take_packed(&mut self, key: &str) -> Result<Option<GgufPackedLinear>> {
        if let Some(p) = self.packed_cache.remove(key) {
            return Ok(Some(p));
        }
        let Some(spec) = self.specs.get(key).cloned() else {
            return self.inner.take_packed(key);
        };
        // `GgufLoader::take_packed` errors when an unmerged key is absent rather
        // than returning `Ok(None)`; only keep `Ok(None)` when `inner` actually
        // holds the unmerged tensor as an unquantized float.
        match self.inner.take_packed(key) {
            Ok(Some(p)) => return Ok(Some(p)),
            Ok(None) if self.inner.stored_dtype(key).is_some() => return Ok(None),
            Ok(None) | Err(_) => {}
        }
        let Some(merged) = self.inner.take_packed(&spec.merged_key)? else {
            return Ok(None);
        };
        let (first, second) = split_packed_linear(merged, &spec)?;
        if spec.is_first {
            self.packed_cache.insert(spec.sibling_key, second);
            Ok(Some(first))
        } else {
            self.packed_cache.insert(spec.sibling_key, first);
            Ok(Some(second))
        }
    }

    fn take_packed_bank(&mut self, key: &str) -> Result<Option<GgufPackedBank>> {
        self.inner.take_packed_bank(key)
    }

    fn stored_dtype(&self, key: &str) -> Option<DType> {
        self.inner.stored_dtype(key).or_else(|| {
            self.specs
                .get(key)
                .and_then(|s| self.inner.stored_dtype(&s.merged_key))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlx_ir::quant::QuantScheme;
    use std::collections::HashMap as Map;

    struct MockSource {
        dense: Map<String, (Vec<f32>, Vec<usize>)>,
        packed: Map<String, GgufPackedLinear>,
        error_on_missing_packed: bool,
    }

    impl WeightSource for MockSource {
        fn take(&mut self, key: &str, transpose: bool) -> Result<(Vec<f32>, Vec<usize>)> {
            let (d, s) = self
                .dense
                .remove(key)
                .ok_or_else(|| anyhow::anyhow!("missing {key}"))?;
            Ok(maybe_transpose(d, s, transpose))
        }

        fn take_packed(&mut self, key: &str) -> Result<Option<GgufPackedLinear>> {
            match self.packed.remove(key) {
                Some(p) => Ok(Some(p)),
                None if self.error_on_missing_packed => {
                    bail!("weight not found in GGUF: {key}")
                }
                None => Ok(None),
            }
        }
    }

    #[test]
    fn splits_merged_packed_and_dense_tensors() {
        let cfg = Qwen4ExpConfig::qwen4_35b_a3b();
        let in_dim = cfg.hc_dim();
        let lr = cfg.hc_lowrank;
        let hc = cfg.hc_count;
        let row_bytes = in_dim + in_dim / 16; // synthetic Q8_0-like stride
        let merged_bytes: Vec<u8> = (0..(lr + hc) * row_bytes)
            .map(|i| (i % 251) as u8)
            .collect();
        let merged_f32: Vec<f32> = (0..(lr + hc) * in_dim).map(|i| i as f32).collect();

        let mut mock = MockSource {
            dense: Map::from([(
                "blk.0.hc_attn_down_inject.weight".to_string(),
                (merged_f32.clone(), vec![lr + hc, in_dim]),
            )]),
            packed: Map::from([(
                "blk.0.hc_ffn_down_inject.weight".to_string(),
                GgufPackedLinear {
                    w_q: merged_bytes.clone(),
                    scheme: QuantScheme::GgufQ8_0,
                    in_dim,
                    out_dim: lr + hc,
                    bias: Vec::new(),
                },
            )]),
            error_on_missing_packed: false,
        };

        let mut src = SplitMergedSource::new(&cfg, &mut mock);
        let (down_d, down_s) = src.take("blk.0.hc_attn_down.weight", true).unwrap();
        let (inj_d, inj_s) = src.take("blk.0.hc_attn_inject.weight", false).unwrap();
        assert_eq!(down_s, vec![in_dim, lr]);
        assert_eq!(inj_s, vec![hc, in_dim]);
        assert_eq!(inj_d, merged_f32[lr * in_dim..]);
        assert_eq!(down_d[0], 0.0);
        assert_eq!(down_d[1], in_dim as f32);

        let inj_p = src
            .take_packed("blk.0.hc_ffn_inject.weight")
            .unwrap()
            .unwrap();
        let down_p = src
            .take_packed("blk.0.hc_ffn_down.weight")
            .unwrap()
            .unwrap();
        assert_eq!(down_p.out_dim, lr);
        assert_eq!(inj_p.out_dim, hc);
        assert_eq!(down_p.w_q, merged_bytes[..lr * row_bytes]);
        assert_eq!(inj_p.w_q, merged_bytes[lr * row_bytes..]);
    }

    #[test]
    fn falls_back_to_merged_packed_when_inner_errors_on_missing_key() {
        let cfg = Qwen4ExpConfig::qwen4_35b_a3b();
        let in_dim = cfg.hc_dim();
        let lr = cfg.hc_lowrank;
        let hc = cfg.hc_count;
        let row_bytes = in_dim + in_dim / 16;
        let merged_bytes: Vec<u8> = (0..(lr + hc) * row_bytes)
            .map(|i| (i % 251) as u8)
            .collect();

        let mut mock = MockSource {
            dense: Map::new(),
            packed: Map::from([(
                "blk.0.hc_attn_down_inject.weight".to_string(),
                GgufPackedLinear {
                    w_q: merged_bytes.clone(),
                    scheme: QuantScheme::GgufQ8_0,
                    in_dim,
                    out_dim: lr + hc,
                    bias: Vec::new(),
                },
            )]),
            error_on_missing_packed: true,
        };

        let mut src = SplitMergedSource::new(&cfg, &mut mock);
        let down = src
            .take_packed("blk.0.hc_attn_down.weight")
            .unwrap()
            .unwrap();
        let inject = src
            .take_packed("blk.0.hc_attn_inject.weight")
            .unwrap()
            .unwrap();
        assert_eq!(down.out_dim, lr);
        assert_eq!(inject.out_dim, hc);
        assert_eq!(down.w_q, merged_bytes[..lr * row_bytes]);
        assert_eq!(inject.w_q, merged_bytes[lr * row_bytes..]);
    }
}
