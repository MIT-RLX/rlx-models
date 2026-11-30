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

//! Inkling 2 text config, from HF `config.json` or from either GGUF dialect.
//!
//! Two GGUF layouts of the same checkpoint exist:
//!
//! * [`GgufDialect::Loop`] — llama.cpp master (#32694): `general.architecture =
//!   inkling2_loop`, `block_count` = physical layers, `loop.{start,end,count,
//!   gate_rank,varying}`, per-layer `blk.N.loop_msg_query` and
//!   `loop_{q,k,v,ffn}_ctrl_*`. Also plain `inkling2` (no loop).
//! * [`GgufDialect::Unrolled`] — the open PR #32695 that Unsloth's top-level
//!   files were made with: `general.architecture = inkling2`, `block_count` =
//!   layer *applications* (48 for Mini), `num_loops`, `loop.{core_start,
//!   core_end,gate_rank}`, two global query tables `loop_res_query` /
//!   `loop_kv_res_query` and `loop_{attn,k,v,mlp}_*` controllers. The same
//!   weights; [`crate::inkling2::source`] maps them onto the first layout.

use anyhow::{Context, Result, anyhow, bail};
use rlx_gguf::{GgufFile, MetaValue};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

pub const HF_MODEL_ID_MINI: &str = "thinkingmachines/Inkling-2-Mini";
pub const HF_GGUF_REPO_MINI: &str = "unsloth/Inkling-2-Mini-GGUF";
/// HF `model_type`s of the text model (top level or `text_config`).
pub const HF_MODEL_TYPES: &[&str] = &[
    "inkling2",
    "inkling2_text",
    "inkling2_loop",
    "inkling2_loop_text",
];
/// `general.architecture` values this module reads.
pub const GGUF_ARCHES: &[&str] = &["inkling2", "inkling2_loop"];

/// Which of the two GGUF layouts a file uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufDialect {
    /// llama.cpp master: physical `block_count`, per-layer loop tensors.
    Loop,
    /// PR #32695: unrolled `block_count`, global loop query tables.
    Unrolled,
}

/// The looped core: physical layers `start..end` run `passes` times.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopConfig {
    pub start: usize,
    pub end: usize,
    pub passes: usize,
    pub gate_rank: usize,
    /// Trained with a variable pass count (`is_varloop` / `loop.varying`):
    /// one pass is allowed, and [`Inkling2Options::passes`] may pick the
    /// count at run time.
    ///
    /// [`Inkling2Options::passes`]: crate::inkling2::Inkling2Options::passes
    pub varying: bool,
}

impl LoopConfig {
    pub fn core(&self) -> usize {
        self.end - self.start
    }
}

/// One layer application in execution order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Application {
    /// Physical layer whose weights run.
    pub layer: usize,
    /// Cache slot: its own KV rows and convolution state.
    pub slot: usize,
    /// Pass through the looped core (0 outside it).
    pub pass: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Inkling2Config {
    pub hidden: usize,
    /// Physical layers (weights).
    pub layers: usize,
    /// Rows of the embedding / unembedding (padded).
    pub vocab: usize,
    /// Rows that are real tokens; logits past it are dropped.
    pub unpadded_vocab: usize,
    pub heads: Vec<usize>,
    pub kv_heads: Vec<usize>,
    pub head_dim: Vec<usize>,
    /// `true` for sliding-window layers, `false` for full attention.
    pub swa: Vec<bool>,
    pub window: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub conv_k: usize,
    /// Layers per attention-residual block.
    pub block: usize,
    pub experts: usize,
    pub top_k: usize,
    pub moe_inter: usize,
    pub route_scale: f32,
    pub gate_softcap: f32,
    pub up_softcap: f32,
    /// `0` = none.
    pub logit_softcap: f32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub eps: f32,
    pub log_floor: usize,
    pub log_alpha: f32,
    pub eos: Option<u32>,
    /// Placeholder id of one image tile (`<|unused_200054|>` unless the
    /// config says otherwise).
    pub image_token: u32,
    pub looped: Option<LoopConfig>,
}

fn text_of(v: &Value) -> &Value {
    v.get("text_config").unwrap_or(v)
}

fn req_usize(t: &Value, k: &str) -> Result<usize> {
    t.get(k)
        .and_then(Value::as_u64)
        .map(|x| x as usize)
        .ok_or_else(|| anyhow!("inkling2 config: missing integer `{k}`"))
}

fn req_f32(t: &Value, k: &str) -> Result<f32> {
    t.get(k)
        .and_then(Value::as_f64)
        .map(|x| x as f32)
        .ok_or_else(|| anyhow!("inkling2 config: missing number `{k}`"))
}

fn first_usize(t: &Value, keys: &[&str]) -> Result<usize> {
    keys.iter()
        .find_map(|k| t.get(*k).and_then(Value::as_u64))
        .map(|x| x as usize)
        .ok_or_else(|| anyhow!("inkling2 config: missing integer, one of {keys:?}"))
}

impl Inkling2Config {
    /// `true` when `v` (a whole `config.json`) is an Inkling 2 model.
    pub fn is_hf_config(v: &Value) -> bool {
        let ty = |x: &Value| {
            x.get("model_type")
                .and_then(Value::as_str)
                .map(str::to_string)
        };
        [ty(v), ty(text_of(v))]
            .iter()
            .flatten()
            .any(|t| HF_MODEL_TYPES.contains(&t.as_str()))
    }

    pub fn from_json_path(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_hf_value(&serde_json::from_str(&text)?)
    }

    pub fn from_hf_value(v: &Value) -> Result<Self> {
        let t = text_of(v);
        for (k, want) in [
            ("q_bias", false),
            ("o_bias", false),
            ("use_value_norm_no_gamma", true),
            ("attn_res_normalize_values", true),
        ] {
            if let Some(b) = t.get(k).and_then(Value::as_bool)
                && b != want
            {
                bail!("inkling2: unsupported {k} = {b}");
            }
        }
        if t.get("n_shared_experts")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            != 0
        {
            bail!("inkling2: shared experts are not part of Inkling 2");
        }
        if let Some(f) = t.get("scoring_func").and_then(Value::as_str)
            && f != "sigmoid"
        {
            bail!("inkling2: unsupported scoring_func `{f}`");
        }
        let layers = req_usize(t, "num_hidden_layers")?;
        let swa: Vec<bool> = if let Some(types) = t.get("layer_types").and_then(Value::as_array) {
            types
                .iter()
                .map(|x| match x.as_str() {
                    Some("hybrid_sliding") => Ok(true),
                    Some("hybrid") => Ok(false),
                    other => Err(anyhow!("inkling2: unknown layer type {other:?}")),
                })
                .collect::<Result<_>>()?
        } else {
            let local: Vec<u64> = t
                .get("local_layer_ids")
                .and_then(Value::as_array)
                .ok_or_else(|| anyhow!("inkling2: neither layer_types nor local_layer_ids"))?
                .iter()
                .filter_map(Value::as_u64)
                .collect();
            (0..layers).map(|i| local.contains(&(i as u64))).collect()
        };
        let heads = req_usize(t, "num_attention_heads")?;
        let kv = req_usize(t, "num_key_value_heads")?;
        let hd = req_usize(t, "head_dim")?;
        let swa_heads = t
            .get("swa_num_attention_heads")
            .and_then(Value::as_u64)
            .map_or(heads, |x| x as usize);
        let swa_kv = t
            .get("swa_num_key_value_heads")
            .and_then(Value::as_u64)
            .map_or(kv, |x| x as usize);
        let swa_hd = t
            .get("swa_head_dim")
            .and_then(Value::as_u64)
            .map_or(hd, |x| x as usize);
        let pick = |s: bool, a: usize, b: usize| if s { a } else { b };
        let looped = match t.get("loop_config") {
            Some(l) if !l.is_null() => Some(LoopConfig {
                start: req_usize(l, "core_start")?,
                end: req_usize(l, "core_end")?,
                passes: req_usize(l, "num_passes")?,
                gate_rank: req_usize(l, "gate_rank")?,
                varying: l.get("is_varloop").and_then(Value::as_bool) == Some(true),
            }),
            _ => None,
        };
        let vocab = req_usize(t, "vocab_size")?;
        let cfg = Self {
            hidden: req_usize(t, "hidden_size")?,
            layers,
            vocab,
            unpadded_vocab: t
                .get("unpadded_vocab_size")
                .and_then(Value::as_u64)
                .map_or(vocab, |x| x as usize),
            heads: swa.iter().map(|&s| pick(s, swa_heads, heads)).collect(),
            kv_heads: swa.iter().map(|&s| pick(s, swa_kv, kv)).collect(),
            head_dim: swa.iter().map(|&s| pick(s, swa_hd, hd)).collect(),
            swa,
            window: req_usize(t, "sliding_window_size")?,
            d_rel: req_usize(t, "d_rel")?,
            rel_extent: req_usize(t, "rel_extent")?,
            conv_k: first_usize(t, &["sconv_kernel_size", "conv_kernel_size"])?,
            block: req_usize(t, "n_layers_per_attn_res_block")?,
            experts: req_usize(t, "n_routed_experts")?,
            top_k: req_usize(t, "num_experts_per_tok")?,
            moe_inter: first_usize(t, &["moe_intermediate_size", "intermediate_size"])?,
            route_scale: req_f32(t, "route_scale")?,
            gate_softcap: req_f32(t, "mlp_gate_softcap")?,
            up_softcap: req_f32(t, "mlp_up_softcap")?,
            logit_softcap: t
                .get("final_logit_softcapping")
                .and_then(Value::as_f64)
                .unwrap_or(0.0) as f32,
            qk_clip: req_f32(t, "qk_l2_clip_threshold")?,
            rel_clip: req_f32(t, "rel_l2_clip_threshold")?,
            eps: req_f32(t, "rms_norm_eps")?,
            log_floor: req_usize(t, "log_scaling_n_floor")?,
            log_alpha: req_f32(t, "log_scaling_alpha")?,
            eos: v
                .get("eos_token_id")
                .or_else(|| t.get("eos_token_id"))
                .and_then(Value::as_u64)
                .map(|x| x as u32),
            image_token: v
                .get("image_token_id")
                .and_then(Value::as_u64)
                .map_or(crate::inkling2::vision::IMAGE_TOKEN, |x| x as u32),
            looped,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Read the config from GGUF metadata; also reports which dialect.
    pub fn from_gguf(file: &GgufFile) -> Result<(Self, GgufDialect)> {
        Self::from_gguf_metadata(&file.metadata)
    }

    /// [`Self::from_gguf`] over a metadata map (a header read elsewhere).
    pub fn from_gguf_metadata(meta: &HashMap<String, MetaValue>) -> Result<(Self, GgufDialect)> {
        let arch = meta_str(meta, "general.architecture")?;
        if !GGUF_ARCHES.contains(&arch.as_str()) {
            bail!("inkling2: GGUF architecture `{arch}` is not one of {GGUF_ARCHES:?}");
        }
        let m = |k: &str| meta.get(&format!("{arch}.{k}"));
        let u = |k: &str| -> Result<usize> {
            meta_usize(m(k)).ok_or_else(|| anyhow!("inkling2 GGUF: missing `{arch}.{k}`"))
        };
        let f = |k: &str| -> Result<f32> {
            meta_f32(m(k)).ok_or_else(|| anyhow!("inkling2 GGUF: missing `{arch}.{k}`"))
        };
        let (dialect, looped) = if let Some(n) = meta_usize(m("num_loops")) {
            let l = LoopConfig {
                start: u("loop.core_start")?,
                end: u("loop.core_end")?,
                passes: n,
                gate_rank: u("loop.gate_rank")?,
                // PR #32695 files have no variable-pass flag.
                varying: false,
            };
            (GgufDialect::Unrolled, (n > 1).then_some(l))
        } else if m("loop.start").is_some() {
            let l = LoopConfig {
                start: u("loop.start")?,
                end: u("loop.end")?,
                passes: u("loop.count")?,
                gate_rank: u("loop.gate_rank")?,
                varying: matches!(m("loop.varying"), Some(MetaValue::Bool(true))),
            };
            (GgufDialect::Loop, Some(l))
        } else {
            (GgufDialect::Loop, None)
        };
        // The unrolled dialect counts applications, not weights.
        let unrolled = u("block_count")?;
        let layers = match (dialect, looped) {
            (GgufDialect::Unrolled, Some(l)) => unrolled - (l.passes - 1) * l.core(),
            _ => unrolled,
        };
        // Index of physical layer `l` in a per-entry array: the unrolled
        // dialect lists applications, so the coda sits after the extra passes.
        let entry = |l: usize| match (dialect, looped) {
            (GgufDialect::Unrolled, Some(lp)) if l >= lp.end => l + (lp.passes - 1) * lp.core(),
            _ => l,
        };
        let pick = |a: &[MetaValue], k: &str| -> Result<Vec<MetaValue>> {
            (0..layers)
                .map(|l| {
                    a.get(entry(l))
                        .cloned()
                        .ok_or_else(|| anyhow!("inkling2 GGUF: `{arch}.{k}` is too short"))
                })
                .collect()
        };
        let per_layer = |k: &str| -> Result<Vec<usize>> {
            match m(k) {
                Some(MetaValue::Array(a)) => pick(a, k)?
                    .iter()
                    .map(|x| x.as_u32().map(|v| v as usize))
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| anyhow!("inkling2 GGUF: `{arch}.{k}` is not integer")),
                Some(x) => Ok(vec![
                    meta_usize(Some(x)).ok_or_else(|| anyhow!(
                        "inkling2 GGUF: bad `{arch}.{k}`"
                    ))?;
                    layers
                ]),
                None => bail!("inkling2 GGUF: missing `{arch}.{k}`"),
            }
        };
        let swa: Vec<bool> = match m("attention.sliding_window_pattern") {
            Some(MetaValue::Array(a)) => pick(a, "attention.sliding_window_pattern")?
                .iter()
                .map(|x| match x {
                    MetaValue::Bool(b) => Ok(*b),
                    other => meta_usize(Some(other))
                        .map(|v| v != 0)
                        .ok_or_else(|| anyhow!("inkling2 GGUF: bad sliding_window_pattern")),
                })
                .collect::<Result<_>>()?,
            _ => bail!("inkling2 GGUF: missing `{arch}.attention.sliding_window_pattern`"),
        };
        let hd = u("attention.key_length")?;
        let swa_hd = meta_usize(m("attention.key_length_swa")).unwrap_or(hd);
        let vocab = u("vocab_size")?;
        let cfg = Self {
            hidden: u("embedding_length")?,
            layers,
            vocab,
            unpadded_vocab: meta_usize(m("vocab_size_unpadded")).unwrap_or(vocab),
            heads: per_layer("attention.head_count")?,
            kv_heads: per_layer("attention.head_count_kv")?,
            head_dim: swa.iter().map(|&s| if s { swa_hd } else { hd }).collect(),
            swa,
            window: u("attention.sliding_window")?,
            d_rel: u("attention.relative_length")?,
            rel_extent: u("attention.relative_extent")?,
            conv_k: u("shortconv.l_cache")?,
            block: u("attn_res.block_size")?,
            experts: u("expert_count")?,
            top_k: u("expert_used_count")?,
            moe_inter: u("expert_feed_forward_length")?,
            route_scale: meta_f32(m("expert_weights_scale")).unwrap_or(1.0),
            gate_softcap: f("activation.situ_beta")?,
            up_softcap: f("activation.situ_linear_beta")?,
            logit_softcap: meta_f32(m("final_logit_softcapping")).unwrap_or(0.0),
            qk_clip: f("attention.qk_clip")?,
            rel_clip: f("attention.relative_clip")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            log_floor: u("attention.log_scale_floor")?,
            log_alpha: f("attention.log_scale_alpha")?,
            eos: meta_usize(meta.get("tokenizer.ggml.eos_token_id")).map(|x| x as u32),
            image_token: crate::inkling2::vision::IMAGE_TOKEN,
            looped,
        };
        cfg.validate()?;
        Ok((cfg, dialect))
    }

    pub fn validate(&self) -> Result<()> {
        let n = self.layers;
        for (what, len) in [
            ("heads", self.heads.len()),
            ("kv_heads", self.kv_heads.len()),
            ("head_dim", self.head_dim.len()),
            ("layer types", self.swa.len()),
        ] {
            if len != n {
                bail!("inkling2: {what} has {len} entries for {n} layers");
            }
        }
        for l in 0..n {
            if self.kv_heads[l] == 0 || !self.heads[l].is_multiple_of(self.kv_heads[l]) {
                bail!(
                    "inkling2: layer {l}: {} heads over {} KV heads",
                    self.heads[l],
                    self.kv_heads[l]
                );
            }
        }
        if self.block == 0 || self.conv_k < 2 || self.top_k == 0 || self.top_k > self.experts {
            bail!("inkling2: invalid block size, conv width or expert counts");
        }
        if self.unpadded_vocab > self.vocab {
            bail!("inkling2: unpadded vocabulary exceeds the padded one");
        }
        if let Some(l) = self.looped
            && (!(0 < l.start && l.start < l.end && l.end <= n)
                || !l.start.is_multiple_of(self.block)
                || !l.end.is_multiple_of(self.block)
                // llama.cpp: a fixed loop needs 2 passes, a variable one 1
                || l.passes < if l.varying { 1 } else { 2 }
                || l.gate_rank == 0)
        {
            bail!(
                "inkling2: invalid loop core [{}, {}) x {} with block size {}",
                l.start,
                l.end,
                l.passes,
                self.block
            );
        }
        Ok(())
    }

    pub fn kv_width(&self, layer: usize) -> usize {
        self.kv_heads[layer] * self.head_dim[layer]
    }

    /// Convolution-state channels of a layer: K, V, attention out, FFN out.
    pub fn conv_channels(&self, layer: usize) -> usize {
        2 * self.kv_width(layer) + 2 * self.hidden
    }

    /// Every layer application in order; slots numbered as llama.cpp does
    /// (physical index for the first pass, then one block of `core` per extra
    /// pass after the physical layers).
    pub fn applications(&self) -> Vec<Application> {
        let one = |layer| Application {
            layer,
            slot: layer,
            pass: 0,
        };
        let Some(l) = self.looped else {
            return (0..self.layers).map(one).collect();
        };
        let mut out: Vec<Application> = (0..l.start).map(one).collect();
        for pass in 0..l.passes {
            for layer in l.start..l.end {
                let slot = if pass == 0 {
                    layer
                } else {
                    self.layers + (pass - 1) * l.core() + (layer - l.start)
                };
                out.push(Application { layer, slot, pass });
            }
        }
        out.extend((l.end..self.layers).map(one));
        out
    }

    pub fn n_slots(&self) -> usize {
        self.layers + self.looped.map_or(0, |l| (l.passes - 1) * l.core())
    }

    /// Physical layer whose weights cache slot `slot` runs.
    pub fn slot_layer(&self, slot: usize) -> usize {
        match self.looped {
            Some(l) if slot >= self.layers => l.start + (slot - self.layers) % l.core(),
            _ => slot,
        }
    }

    /// Log-scaling factor of the full-attention layers at `pos`:
    /// `1 + α·ln(max(1, (pos+1)/floor))`.
    pub fn tau(&self, pos: usize) -> f32 {
        let r = ((pos + 1) as f64 / self.log_floor as f64).max(1.0);
        (1.0 + self.log_alpha as f64 * r.ln()) as f32
    }
}

fn meta_str(meta: &HashMap<String, MetaValue>, key: &str) -> Result<String> {
    match meta.get(key) {
        Some(MetaValue::String(s)) => Ok(s.clone()),
        _ => bail!("inkling2 GGUF: missing string `{key}`"),
    }
}

fn meta_usize(v: Option<&MetaValue>) -> Option<usize> {
    match v? {
        MetaValue::U8(x) => Some(*x as usize),
        MetaValue::U16(x) => Some(*x as usize),
        MetaValue::U32(x) => Some(*x as usize),
        MetaValue::U64(x) => Some(*x as usize),
        MetaValue::I8(x) if *x >= 0 => Some(*x as usize),
        MetaValue::I16(x) if *x >= 0 => Some(*x as usize),
        MetaValue::I32(x) if *x >= 0 => Some(*x as usize),
        MetaValue::I64(x) if *x >= 0 => Some(*x as usize),
        _ => None,
    }
}

fn meta_f32(v: Option<&MetaValue>) -> Option<f32> {
    match v? {
        MetaValue::F32(x) => Some(*x),
        MetaValue::F64(x) => Some(*x as f32),
        other => meta_usize(Some(other)).map(|x| x as f32),
    }
}
