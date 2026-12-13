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

//! [WeMM-Embedding-Omni](https://huggingface.co/collections/tencent/wemm-embedding)
//! dense checkpoints (0.9B / 3B / 5B / 9B, `model_type: qwen3_5`): embeddings
//! from a Qwen3.5 language model.
//!
//! An input is one user turn, `<|im_start|>user\n{instruction}\n{text}<|im_end|>\n`,
//! tokenized with special tokens on — the tokenizer's post-processor appends
//! `<embedding>`. The embedding is the final-norm hidden state at that token,
//! pooled per `embedding_inference.pooling_normalization`:
//!
//! - `bf16_prefix`: round to bf16, keep the leading `dim` values, L2-normalize
//!   in bf16;
//! - `bf16_full_then_fp32_mrl`: normalize the full vector in bf16, then keep
//!   `dim` values and normalize again in f32.
//!
//! The language model is [`rlx_qwen35`] reading the checkpoint's
//! `model.language_model.*` tensors ([`rlx_qwen35::hf::hf_text_model`]),
//! causal, M-RoPE positions fed at run time. [`Wemm::hidden_from_embeds`]
//! takes caller-built rows and positions, for media rows spliced into the
//! prompt.

use anyhow::{Context, Result, anyhow, bail};
use half::bf16;
use rlx_qwen35::{Qwen35Config, Qwen35Flow, Qwen35Weights};
use rlx_runtime::{CompiledGraph, Device, Session};
use std::path::Path;

/// Compiled lengths kept at once; each shares the first one's weights.
const MAX_CACHED_SHAPES: usize = 4;

/// The embedding fields of a WeMM `config.json`.
#[derive(Clone, Debug)]
pub struct WemmConfig {
    /// `<embedding>`: the last token of every input.
    pub embedding_token_id: u32,
    /// Width of the full embedding (≤ hidden size).
    pub output_dimension: usize,
    /// Matryoshka widths, ascending, `output_dimension` included.
    pub dimensions: Vec<usize>,
    pub normalization: Pooling,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pooling {
    Bf16Prefix,
    Bf16FullThenF32Mrl,
}

impl WemmConfig {
    pub fn from_json(v: &serde_json::Value, hidden: usize) -> Result<Self> {
        let inference = &v["embedding_inference"];
        let setting = |k: &str| {
            if inference[k].is_null() {
                v[k].clone()
            } else {
                inference[k].clone()
            }
        };
        let embedding_token_id = v["embedding_token_id"]
            .as_u64()
            .ok_or_else(|| anyhow!("wemm: config has no embedding_token_id"))?
            as u32;
        let output_dimension = setting("embedding_dimension")
            .as_u64()
            .map_or(hidden, |d| d as usize);
        if output_dimension == 0 || output_dimension > hidden {
            bail!("wemm: embedding_dimension {output_dimension} outside 1..={hidden}");
        }
        let normalization = match setting("pooling_normalization").as_str() {
            None | Some("bf16_full_then_fp32_mrl") => Pooling::Bf16FullThenF32Mrl,
            Some("bf16_prefix") => Pooling::Bf16Prefix,
            Some(other) => bail!("wemm: pooling_normalization {other:?}"),
        };
        let listed = match setting("matryoshka_dimensions") {
            serde_json::Value::Null => setting("mrl_dimensions"),
            d => d,
        };
        let mut dimensions: Vec<usize> = match listed.as_array() {
            Some(a) => a
                .iter()
                .filter_map(|d| d.as_u64())
                .map(|d| d as usize)
                .collect(),
            None => [64, 128, 256, 512, 1024, 2048, 4096]
                .into_iter()
                .filter(|&d| d <= output_dimension)
                .collect(),
        };
        if setting("is_matryoshka").as_bool() == Some(false) {
            dimensions.clear();
        }
        if dimensions.iter().any(|&d| d == 0 || d > output_dimension) {
            bail!("wemm: Matryoshka dimension outside 1..={output_dimension}");
        }
        dimensions.push(output_dimension);
        dimensions.sort_unstable();
        dimensions.dedup();
        Ok(Self {
            embedding_token_id,
            output_dimension,
            dimensions,
            normalization,
        })
    }
}

/// The text a plain input is tokenized from (special tokens on).
pub fn text_prompt(instruction: &str, text: &str) -> String {
    let content: Vec<&str> = [instruction, text]
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect();
    format!("<|im_start|>user\n{}<|im_end|>\n", content.join("\n"))
}

/// Pool a final-norm hidden row into an embedding of width `dim`
/// (`None` = the full width), as the release does.
pub fn pool(cfg: &WemmConfig, hidden: &[f32], dim: Option<usize>) -> Result<Vec<f32>> {
    let full = cfg.output_dimension;
    if hidden.len() < full {
        bail!("wemm: hidden row {} < embedding width {full}", hidden.len());
    }
    let dim = dim.unwrap_or(full);
    if !cfg.dimensions.contains(&dim) {
        bail!("wemm: dimension {dim}; supported {:?}", cfg.dimensions);
    }
    let v: Vec<bf16> = hidden[..full].iter().map(|&x| bf16::from_f32(x)).collect();
    Ok(match cfg.normalization {
        Pooling::Bf16Prefix => normalize_bf16(&v[..dim]),
        Pooling::Bf16FullThenF32Mrl => {
            let mut out = normalize_bf16(&v);
            out.truncate(dim);
            let n = out.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            out.iter_mut().for_each(|x| *x /= n);
            out
        }
    })
}

/// `F.normalize` on a bf16 tensor: the norm accumulates in f32 and is
/// rounded to bf16, each quotient is rounded to bf16.
fn normalize_bf16(v: &[bf16]) -> Vec<f32> {
    let sq: f32 = v.iter().map(|x| x.to_f32() * x.to_f32()).sum();
    let n = bf16::from_f32(sq.sqrt().max(1e-12)).to_f32();
    v.iter()
        .map(|x| bf16::from_f32(x.to_f32() / n).to_f32())
        .collect()
}

/// A WeMM-Embedding-Omni dense checkpoint.
pub struct Wemm {
    cfg: WemmConfig,
    lm_cfg: Qwen35Config,
    weights: Qwen35Weights,
    device: Device,
    /// `(seq, graph)`, least recently used first.
    compiled: Vec<(usize, CompiledGraph)>,
}

impl Wemm {
    /// Open a checkpoint directory (`config.json` + safetensors).
    pub fn open(dir: &Path, device: Device) -> Result<Self> {
        let raw = std::fs::read_to_string(dir.join("config.json"))
            .with_context(|| format!("reading {}", dir.join("config.json").display()))?;
        let v: serde_json::Value = serde_json::from_str(&raw)?;
        match v["model_type"].as_str() {
            Some("qwen3_5") => {}
            Some("qwen3_5_moe") => bail!("wemm: the MoE checkpoint (35B-A3B) is not wired"),
            other => bail!("wemm: model_type {other:?}, expected \"qwen3_5\""),
        }
        let (mut lm_cfg, weights) = rlx_qwen35::hf::hf_text_model(dir)?;
        // Qwen3.5 interleaves its M-RoPE sections; text rotates the same
        // either way, media rows do not.
        lm_cfg.mrope_interleaved = true;
        let cfg = WemmConfig::from_json(&v, lm_cfg.hidden_size)?;
        Ok(Self {
            cfg,
            lm_cfg,
            weights,
            device,
            compiled: Vec::new(),
        })
    }

    pub fn config(&self) -> &WemmConfig {
        &self.cfg
    }

    pub fn lm_config(&self) -> &Qwen35Config {
        &self.lm_cfg
    }

    /// Token rows of `ids` (the input embedding table; Qwen3.5 does not scale it).
    pub fn embed_tokens(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let h = self.lm_cfg.hidden_size;
        let table = self.weights.token_embd();
        let mut out = Vec::with_capacity(ids.len() * h);
        for &id in ids {
            let i = id as usize;
            let row = table
                .get(i * h..(i + 1) * h)
                .ok_or_else(|| anyhow!("wemm: token {id} outside the vocabulary"))?;
            out.extend_from_slice(row);
        }
        Ok(out)
    }

    /// Final-norm hidden state at the last of `ids` (which must end with
    /// `<embedding>`), text positions.
    pub fn hidden(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        if ids.last() != Some(&self.cfg.embedding_token_id) {
            bail!("wemm: the last token must be <embedding>");
        }
        let rows = self.embed_tokens(ids)?;
        self.hidden_from_embeds(&rows, None)
    }

    /// [`Self::hidden`] for `ids`, pooled to `dim` (`None` = full width).
    pub fn embed_ids(&mut self, ids: &[u32], dim: Option<usize>) -> Result<Vec<f32>> {
        let h = self.hidden(ids)?;
        pool(&self.cfg, &h, dim)
    }

    /// Final-norm hidden state at the last row of caller-built input rows
    /// (`n × hidden`), with per-row M-RoPE positions `[t, h, w, _]`
    /// (`None` = text positions `0..n`).
    pub fn hidden_from_embeds(
        &mut self,
        rows: &[f32],
        positions: Option<&[[usize; 4]]>,
    ) -> Result<Vec<f32>> {
        let h = self.lm_cfg.hidden_size;
        if rows.is_empty() || !rows.len().is_multiple_of(h) {
            bail!(
                "wemm: {} input values is not a whole number of rows",
                rows.len()
            );
        }
        let n = rows.len() / h;
        if positions.is_some_and(|p| p.len() != n) {
            bail!("wemm: positions for a different row count");
        }
        // Causal everywhere (attention and the Gated DeltaNet scan), so rows
        // padded after the last one cannot change it.
        let seq = n.next_power_of_two().max(16);
        self.ensure_compiled(seq)?;
        let mut hidden = vec![0f32; seq * h];
        hidden[..n * h].copy_from_slice(rows);
        let ids = vec![0f32; seq];
        let padded_positions = positions.map(|p| {
            let mut all = p.to_vec();
            let last = p[n - 1];
            all.extend((1..=seq - n).map(|k| last.map(|x| x + k)));
            all
        });
        let (cos, sin) = rlx_qwen35::mrope_prefill_feeds(
            &self.lm_cfg,
            seq,
            padded_positions.as_deref(),
            self.lm_cfg.rope_dim_count / 2,
        );
        let (_, graph) = self.compiled.last_mut().expect("compiled above");
        let out = graph.run(&[
            ("hidden", &hidden[..]),
            ("input_ids", &ids[..]),
            ("rope_cos", &cos[..]),
            ("rope_sin", &sin[..]),
        ]);
        let all = out
            .first()
            .ok_or_else(|| anyhow!("wemm: the graph produced no output"))?;
        if all.len() != seq * h {
            bail!(
                "wemm: expected {seq} × {h} hidden values, got {}",
                all.len()
            );
        }
        Ok(all[(n - 1) * h..n * h].to_vec())
    }

    /// Make the graph for `seq` the last entry of `self.compiled`.
    fn ensure_compiled(&mut self, seq: usize) -> Result<()> {
        if let Some(i) = self.compiled.iter().position(|(s, _)| *s == seq) {
            let hit = self.compiled.remove(i);
            self.compiled.push(hit);
            return Ok(());
        }
        if self.compiled.len() >= MAX_CACHED_SHAPES {
            self.compiled.remove(0);
        }
        let (built, _) = Qwen35Flow::new(&self.lm_cfg)
            .weights(&self.weights)
            .batch(1)
            .seq(seq)
            .runtime_mrope()
            .export_normed_hidden()
            .build_with_weights(&self.weights)
            .with_context(|| format!("building the WeMM graph at {seq} rows"))?;
        let (hir, params) = built.into_parts()?;
        let profile = rlx_qwen35::qwen35_profile_default(false);
        let opts = rlx_core::flow_bridge::compile_options_for_profile(&profile, self.device);
        let mut graph = Session::new(self.device)
            .compile_hir_with(hir, &opts)
            .map_err(|e| anyhow!("wemm: compiling the graph at {seq} rows: {e:?}"))?;
        let shared = self
            .compiled
            .first()
            .is_some_and(|(_, donor)| graph.share_params_from(donor));
        if !shared {
            for (name, data) in params {
                graph.set_param(&name, &data);
            }
        }
        self.compiled.push((seq, graph));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(normalization: Pooling) -> WemmConfig {
        WemmConfig {
            embedding_token_id: 9,
            output_dimension: 4,
            dimensions: vec![2, 4],
            normalization,
        }
    }

    #[test]
    fn prompt_joins_instruction_and_text_with_a_newline() {
        assert_eq!(text_prompt("", "hi"), "<|im_start|>user\nhi<|im_end|>\n");
        assert_eq!(
            text_prompt("Find it.", "hi"),
            "<|im_start|>user\nFind it.\nhi<|im_end|>\n"
        );
    }

    #[test]
    fn the_two_poolings_differ_only_in_order() {
        let h = [3.0, 4.0, 12.0, 0.0, 99.0];
        let p = pool(&cfg(Pooling::Bf16Prefix), &h, Some(2)).unwrap();
        assert!((p[0] - 0.6).abs() < 4e-3 && (p[1] - 0.8).abs() < 4e-3);
        let f = pool(&cfg(Pooling::Bf16FullThenF32Mrl), &h, Some(2)).unwrap();
        assert!((f[0] - 0.6).abs() < 4e-3 && (f[1] - 0.8).abs() < 4e-3);
        let full = pool(&cfg(Pooling::Bf16Prefix), &h, None).unwrap();
        assert!((full[2] - 12.0 / 13.0).abs() < 4e-3);
        assert!(pool(&cfg(Pooling::Bf16Prefix), &h, Some(3)).is_err());
    }
}
