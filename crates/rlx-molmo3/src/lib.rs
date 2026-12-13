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

//! [Molmo3](https://huggingface.co/allenai/Molmo3-8B) (AI2, `model_type: molmo3`):
//! the language model, on [`rlx_qwen3`].
//!
//! Molmo3's LM is Qwen3 (per-head q/k RMSNorm, SwiGLU, untied head) stored in
//! OLMo's layout. This crate serves it to [`Qwen3Generator`] under Qwen3's
//! names — the same map transformers applies at load
//! (`conversion_mapping["molmo3"]`):
//!
//! | checkpoint (`model.transformer.…`) | Qwen3 |
//! |---|---|
//! | `wte.embedding` ‖ `wte.new_embedding` | `model.embed_tokens.weight` (rows concatenated) |
//! | `blocks.N.att_proj` | `q_proj` ‖ `k_proj` ‖ `v_proj` (rows) |
//! | `blocks.N.ff_proj` | `up_proj` ‖ `gate_proj` (rows — up first) |
//! | `attn_out` / `ff_out` | `o_proj` / `down_proj` |
//! | `attn_norm` / `ff_norm` / `q_norm` / `k_norm` | `input_layernorm` / `post_attention_layernorm` / `self_attn.{q,k}_norm` |
//! | `ln_f` | `model.norm.weight` |
//!
//! Only text prompts run: the vision tower (`model.vit.*`), the pooling
//! connector and the grounding heads are not read.

use anyhow::{Context, Result, anyhow, bail};
use rlx_core::weight_loader::load_from_path;
use rlx_core::weight_map::WeightMap;
use rlx_qwen3::sampling::SampleOpts;
use rlx_qwen3::{Qwen3Config, Qwen3Generator};
use rlx_runtime::Device;
use std::collections::HashMap;
use std::path::Path;

const T: &str = "model.transformer.";

/// The text model of a Molmo3 checkpoint.
pub struct Molmo3Text {
    cfg: Qwen3Config,
    eos: Vec<u32>,
    lm: Qwen3Generator,
}

/// One user turn in Molmo3's chat template, with the assistant turn opened.
pub fn chat_prompt(user: &str) -> String {
    format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
}

impl Molmo3Text {
    /// Open a checkpoint directory (`config.json` + safetensors).
    pub fn open(dir: &Path, device: Device) -> Result<Self> {
        let raw = std::fs::read_to_string(dir.join("config.json"))
            .with_context(|| format!("reading {}", dir.join("config.json").display()))?;
        let v: serde_json::Value = serde_json::from_str(&raw)?;
        if v["model_type"].as_str() != Some("molmo3") {
            bail!(
                "molmo3: model_type {}, expected \"molmo3\"",
                v["model_type"]
            );
        }
        let text = &v["text_config"];
        if let Some(t) = text["qk_norm_type"].as_str()
            && t != "qwen3"
        {
            bail!("molmo3: qk_norm_type {t:?} (only per-head \"qwen3\" norms are wired)");
        }
        let cfg = Qwen3Config::from_json_str(&text.to_string())?;
        let mut eos: Vec<u32> = text["eos_token_id"]
            .as_u64()
            .map(|x| vec![x as u32])
            .unwrap_or_default();
        if let Ok(g) = std::fs::read_to_string(dir.join("generation_config.json")) {
            let g: serde_json::Value = serde_json::from_str(&g)?;
            let ids = match &g["eos_token_id"] {
                serde_json::Value::Array(a) => a.clone(),
                x => vec![x.clone()],
            };
            for id in ids.iter().filter_map(|x| x.as_u64()).map(|x| x as u32) {
                if !eos.contains(&id) {
                    eos.push(id);
                }
            }
        }

        let mut loader = load_from_path(
            dir.to_str()
                .ok_or_else(|| anyhow!("molmo3: non-UTF-8 path"))?,
        )?;
        let mut take = |name: &str| -> Result<(Vec<f32>, Vec<usize>)> {
            loader.take(name).with_context(|| format!("reading {name}"))
        };
        let h = cfg.hidden_size;
        let hd = cfg.head_dim;
        let q_rows = cfg.num_attention_heads * hd;
        let kv_rows = cfg.num_key_value_heads * hd;
        let ff = cfg.intermediate_size;
        let mut w: HashMap<String, (Vec<f32>, Vec<usize>)> = HashMap::new();

        let (mut emb, es) = take(&format!("{T}wte.embedding"))?;
        let (new, ns) = take(&format!("{T}wte.new_embedding"))?;
        if es.get(1) != Some(&h) || ns.get(1) != Some(&h) {
            bail!("molmo3: embedding tables {es:?} + {ns:?}, hidden {h}");
        }
        emb.extend_from_slice(&new);
        let vocab = es[0] + ns[0];
        if vocab != cfg.vocab_size {
            bail!(
                "molmo3: {vocab} embedding rows, config vocab {}",
                cfg.vocab_size
            );
        }
        w.insert("model.embed_tokens.weight".into(), (emb, vec![vocab, h]));
        w.insert(
            "model.norm.weight".into(),
            take(&format!("{T}ln_f.weight"))?,
        );
        w.insert("lm_head.weight".into(), take("lm_head.weight")?);

        for i in 0..cfg.num_hidden_layers {
            let b = format!("{T}blocks.{i}.");
            let l = format!("model.layers.{i}.");
            let (qkv, s) = take(&format!("{b}att_proj.weight"))?;
            if s != [q_rows + 2 * kv_rows, h] {
                bail!("molmo3: {b}att_proj is {s:?}");
            }
            let mut rows = split_rows(qkv, h, &[q_rows, kv_rows, kv_rows]).into_iter();
            for p in ["q", "k", "v"] {
                let (d, r) = rows.next().expect("three parts");
                w.insert(format!("{l}self_attn.{p}_proj.weight"), (d, vec![r, h]));
            }
            let (upgate, s) = take(&format!("{b}ff_proj.weight"))?;
            if s != [2 * ff, h] {
                bail!("molmo3: {b}ff_proj is {s:?}");
            }
            let mut rows = split_rows(upgate, h, &[ff, ff]).into_iter();
            for p in ["up", "gate"] {
                let (d, r) = rows.next().expect("two parts");
                w.insert(format!("{l}mlp.{p}_proj.weight"), (d, vec![r, h]));
            }
            for (from, to) in [
                ("attn_out.weight", "self_attn.o_proj.weight"),
                ("ff_out.weight", "mlp.down_proj.weight"),
                ("attn_norm.weight", "input_layernorm.weight"),
                ("ff_norm.weight", "post_attention_layernorm.weight"),
                ("q_norm.weight", "self_attn.q_norm.weight"),
                ("k_norm.weight", "self_attn.k_norm.weight"),
            ] {
                w.insert(format!("{l}{to}"), take(&format!("{b}{from}"))?);
            }
        }
        drop(loader);
        let lm = Qwen3Generator::from_loader(cfg.clone(), &mut WeightMap::from_tensors(w), device)?;
        Ok(Self { cfg, eos, lm })
    }

    pub fn config(&self) -> &Qwen3Config {
        &self.cfg
    }

    /// Token ids that end a reply (`<|im_end|>` and the generation config's).
    pub fn eos_ids(&self) -> &[u32] {
        &self.eos
    }

    /// The Qwen3 generator the model runs on.
    pub fn lm_mut(&mut self) -> &mut Qwen3Generator {
        &mut self.lm
    }

    /// Greedy reply to `ids`, stopping at an end token (not returned) or after
    /// `max_new` tokens.
    pub fn generate(&mut self, ids: &[u32], max_new: usize) -> Result<Vec<u32>> {
        let eos = self.eos.clone();
        self.lm.prefill(ids);
        let mut out = self.lm.generate_cached_until(
            max_new,
            SampleOpts::greedy(),
            |t| !eos.contains(&t),
            |_| {},
        )?;
        if out.last().is_some_and(|t| eos.contains(t)) {
            out.pop();
        }
        Ok(out)
    }
}

/// Every LM tensor of a Molmo3 checkpoint except the two embedding tables
/// (`wte.embedding` / `wte.new_embedding`, whose rows sum to the vocabulary),
/// with the shape `cfg` implies.
pub fn expected_lm_tensors(cfg: &Qwen3Config) -> Vec<(String, Vec<usize>)> {
    let h = cfg.hidden_size;
    let hd = cfg.head_dim;
    let qkv = (cfg.num_attention_heads + 2 * cfg.num_key_value_heads) * hd;
    let ff = cfg.intermediate_size;
    let mut out = vec![
        (format!("{T}ln_f.weight"), vec![h]),
        ("lm_head.weight".to_string(), vec![cfg.vocab_size, h]),
    ];
    for i in 0..cfg.num_hidden_layers {
        let b = format!("{T}blocks.{i}.");
        out.extend([
            (format!("{b}att_proj.weight"), vec![qkv, h]),
            (
                format!("{b}attn_out.weight"),
                vec![h, cfg.num_attention_heads * hd],
            ),
            (format!("{b}ff_proj.weight"), vec![2 * ff, h]),
            (format!("{b}ff_out.weight"), vec![h, ff]),
            (format!("{b}attn_norm.weight"), vec![h]),
            (format!("{b}ff_norm.weight"), vec![h]),
            (format!("{b}q_norm.weight"), vec![hd]),
            (format!("{b}k_norm.weight"), vec![hd]),
        ]);
    }
    out
}

/// Cut a row-major `[Σ parts, cols]` matrix into consecutive row blocks.
fn split_rows(data: Vec<f32>, cols: usize, parts: &[usize]) -> Vec<(Vec<f32>, usize)> {
    let mut out = Vec::with_capacity(parts.len());
    let mut at = 0;
    for &rows in parts {
        out.push((data[at * cols..(at + rows) * cols].to_vec(), rows));
        at += rows;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_split_in_order() {
        let m: Vec<f32> = (0..12).map(|x| x as f32).collect();
        let parts = split_rows(m, 2, &[3, 1, 2]);
        assert_eq!(parts[0], (vec![0., 1., 2., 3., 4., 5.], 3));
        assert_eq!(parts[1], (vec![6., 7.], 1));
        assert_eq!(parts[2], (vec![8., 9., 10., 11.], 2));
    }

    #[test]
    fn prompt_is_one_user_turn() {
        assert_eq!(
            chat_prompt("Hi"),
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );
    }
}
