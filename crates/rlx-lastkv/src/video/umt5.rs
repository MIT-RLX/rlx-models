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

//! The UMT5-XXL text encoder (`models_t5_umt5-xxl-enc-bf16.pth`) and its
//! tokenizer, as Wan's `T5EncoderModel` runs them.
//!
//! Pre-RMSNorm blocks, attention without `1/√d` scaling, a **per-layer**
//! bucketed bidirectional relative-position bias (UMT5; T5 v1.1 shares one),
//! gated tanh-GELU FFN. Prompts are padded to `text_len` with an attention
//! mask over the keys; the output is truncated to the prompt's own length.

use std::path::Path;

use anyhow::{Context, Result, bail};
use rlx_core::flow_util::compile_built;
use rlx_flow::{BuiltModel, CompileProfile, Emit, ModelFlow, WeightSource, WeightStorage};
use rlx_ir::hir::HirMut;
use rlx_ir::{DType, HirGraphExt, HirNodeId, Shape};
use rlx_runtime::{CompiledGraph, Device};

/// Encoder hyper-parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Umt5Config {
    pub vocab: usize,
    pub dim: usize,
    pub dim_attn: usize,
    pub dim_ffn: usize,
    pub heads: usize,
    pub layers: usize,
    pub buckets: usize,
    pub max_dist: usize,
    /// Padded sequence length.
    pub seq_len: usize,
}

impl Umt5Config {
    /// `umt5_xxl(encoder_only=True)` with Wan's `text_len = 512`.
    pub fn xxl() -> Self {
        Self {
            vocab: 256384,
            dim: 4096,
            dim_attn: 4096,
            dim_ffn: 10240,
            heads: 64,
            layers: 24,
            buckets: 32,
            max_dist: 128,
            seq_len: 512,
        }
    }
    pub fn head_dim(&self) -> usize {
        self.dim_attn / self.heads
    }
}

/// `T5RelativeEmbedding._relative_position_bucket` (bidirectional), in f32
/// like the reference (`torch.log` of a float tensor, then truncation).
pub fn relative_bucket(rel: i64, buckets: usize, max_dist: usize) -> usize {
    let half = (buckets / 2) as i64;
    let base = if rel > 0 { half } else { 0 };
    let r = rel.abs();
    let max_exact = half / 2;
    if r < max_exact {
        return (base + r) as usize;
    }
    let ln_ratio = ((max_dist as f64) / (max_exact as f64)).ln() as f32;
    let x = (r as f32 / max_exact as f32).ln() / ln_ratio * (half - max_exact) as f32;
    let large = (max_exact + x as i64).min(half - 1);
    (base + large) as usize
}

/// One-hot `[L·L, buckets]` bucket matrix for an `L`-token sequence.
fn bucket_one_hot(cfg: &Umt5Config) -> Vec<f32> {
    let l = cfg.seq_len;
    let mut out = vec![0f32; l * l * cfg.buckets];
    for i in 0..l {
        for j in 0..l {
            let b = relative_bucket(j as i64 - i as i64, cfg.buckets, cfg.max_dist);
            out[(i * l + j) * cfg.buckets + b] = 1.0;
        }
    }
    out
}

pub const EMBEDS: &str = "embeds";
pub const BUCKETS: &str = "buckets";
pub const KEY_BIAS: &str = "key_bias";

pub fn build_umt5_flow(
    cfg: &Umt5Config,
    weights: &mut dyn WeightSource,
    storage: WeightStorage,
) -> Result<BuiltModel> {
    let (l, f) = (cfg.seq_len, DType::F32);
    let c = *cfg;
    let flow = ModelFlow::new("umt5_encoder")
        .with_profile(CompileProfile::llama32_prefill())
        .with_weight_storage(storage)
        .input(EMBEDS, Shape::new(&[l, cfg.dim], f))
        .input(BUCKETS, Shape::new(&[l * l, cfg.buckets], f))
        .input(KEY_BIAS, Shape::new(&[1, 1, 1, l], f))
        .plugin_named("umt5", move |emit, _prev| {
            let out = emit_encoder(emit, &c)?;
            Ok(Some(emit.wrap(out, Shape::new(&[l, c.dim], DType::F32))))
        });
    flow.output("hidden").build_with(weights, None)
}

fn mm(emit: &mut Emit<'_>, key: &str, x: HirNodeId) -> Result<HirNodeId> {
    let w = emit.load_matrix(key, true)?;
    Ok(HirMut::new(emit.hir()).mm(x, w))
}

fn emit_encoder(emit: &mut Emit<'_>, cfg: &Umt5Config) -> Result<HirNodeId> {
    let (l, d, hd, nh) = (cfg.seq_len, cfg.dim, cfg.head_dim(), cfg.heads);
    let li = l as i64;
    let input = |emit: &Emit<'_>, name: &str| emit.flow_input(name).map(|v| v.hir_id());
    let zeros = emit.synth_zeros("umt5.zeros", d);
    // T5 attention is unscaled; the kernel divides by √hd, so pre-scale q.
    let q_scale = emit.synth_param(
        "umt5.q_scale",
        vec![(hd as f32).sqrt()],
        Shape::new(&[1], DType::F32),
    );
    let mut x = input(emit, EMBEDS)?;
    let onehot = input(emit, BUCKETS)?;
    let key_bias = input(emit, KEY_BIAS)?;
    let eps = 1e-6;
    for i in 0..cfg.layers {
        let p = format!("blocks.{i}");
        let g1 = emit.load_param(&format!("{p}.norm1.weight"), false)?;
        let h = HirMut::new(emit.hir()).rms_norm(x, g1, zeros, eps);
        let q = mm(emit, &format!("{p}.attn.q.weight"), h)?;
        let k = mm(emit, &format!("{p}.attn.k.weight"), h)?;
        let v = mm(emit, &format!("{p}.attn.v.weight"), h)?;
        let table = emit.load_param(&format!("{p}.pos_embedding.embedding.weight"), false)?;
        let y = {
            let mut gb = HirMut::new(emit.hir());
            let bias = gb.mm(onehot, table); // [L·L, heads]
            let bias = gb.reshape_(bias, vec![li, li, nh as i64]);
            let bias = gb.transpose_(bias, vec![2, 0, 1]);
            let bias = gb.reshape_(bias, vec![1, nh as i64, li, li]);
            let bias = gb.add(bias, key_bias);
            let q = gb.mul(q, q_scale);
            let q = gb.reshape_(q, vec![1, li, cfg.dim_attn as i64]);
            let k = gb.reshape_(k, vec![1, li, cfg.dim_attn as i64]);
            let v = gb.reshape_(v, vec![1, li, cfg.dim_attn as i64]);
            let shape = Shape::new(&[1, l, cfg.dim_attn], DType::F32);
            let y = gb.attention_bias(q, k, v, bias, nh, hd, shape);
            gb.reshape_(y, vec![li, cfg.dim_attn as i64])
        };
        let o = mm(emit, &format!("{p}.attn.o.weight"), y)?;
        x = HirMut::new(emit.hir()).add(x, o);
        let g2 = emit.load_param(&format!("{p}.norm2.weight"), false)?;
        let h = HirMut::new(emit.hir()).rms_norm(x, g2, zeros, eps);
        let gate = mm(emit, &format!("{p}.ffn.gate.0.weight"), h)?;
        let up = mm(emit, &format!("{p}.ffn.fc1.weight"), h)?;
        let a = {
            let mut gb = HirMut::new(emit.hir());
            let g = gb.gelu_approx(gate);
            gb.mul(up, g)
        };
        let y = mm(emit, &format!("{p}.ffn.fc2.weight"), a)?;
        x = HirMut::new(emit.hir()).add(x, y);
    }
    let g = emit.load_param("norm.weight", false)?;
    Ok(HirMut::new(emit.hir()).rms_norm(x, g, zeros, eps))
}

/// Where token embeddings come from: a 1 GB+ table is looked up row by row.
pub type EmbedLookup = Box<dyn FnMut(&[u32]) -> Result<Vec<f32>>>;

/// A compiled encoder.
pub struct Umt5Encoder {
    pub cfg: Umt5Config,
    graph: CompiledGraph,
    embed: EmbedLookup,
    buckets: Vec<f32>,
}

impl Umt5Encoder {
    pub fn new(
        cfg: Umt5Config,
        weights: &mut dyn WeightSource,
        embed: EmbedLookup,
        device: Device,
    ) -> Result<Self> {
        let built = build_umt5_flow(&cfg, weights, WeightStorage::Auto)?;
        Ok(Self {
            graph: compile_built(built, device)?,
            buckets: bucket_one_hot(&cfg),
            cfg,
            embed,
        })
    }

    /// Open Wan's `models_t5_umt5-xxl-enc-bf16.pth` (strict: every tensor is
    /// read; the token table is looked up per prompt).
    pub fn open(path: impl AsRef<Path>, device: Device) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let pt = rlx_torch_ckpt::PtModel::open(&path)
            .with_context(|| format!("umt5: opening {path:?}"))?;
        let cfg = Umt5Config::xxl();
        let mut src = crate::source::PtSource::new(&pt, "");
        let built = build_umt5_flow(&cfg, &mut src, WeightStorage::Auto)?;
        let left = src.untaken();
        if left != ["token_embedding.weight"] {
            bail!("umt5: unexpected checkpoint tensors {left:?}");
        }
        let graph = compile_built(built, device)?;
        let embed: EmbedLookup = Box::new(move |ids: &[u32]| {
            let rows: Vec<usize> = ids.iter().map(|&i| i as usize).collect();
            pt.read_rows("token_embedding.weight", &rows)
        });
        Ok(Self {
            graph,
            buckets: bucket_one_hot(&cfg),
            cfg,
            embed,
        })
    }

    /// Encode one prompt's ids (special tokens included, at most `seq_len`):
    /// `[len, dim]`.
    pub fn encode(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let (l, d) = (self.cfg.seq_len, self.cfg.dim);
        if ids.is_empty() || ids.len() > l {
            bail!("umt5: 1..={l} tokens expected, got {}", ids.len());
        }
        // Pad with id 0 (the tokenizer's pad); padded keys are masked out.
        let mut padded = ids.to_vec();
        padded.resize(l, 0);
        let embeds = (self.embed)(&padded)?;
        let mut key_bias = vec![f32::MIN; l];
        for b in &mut key_bias[..ids.len()] {
            *b = 0.0;
        }
        let out = self
            .graph
            .run(&[
                (EMBEDS, embeds.as_slice()),
                (BUCKETS, self.buckets.as_slice()),
                (KEY_BIAS, key_bias.as_slice()),
            ])
            .into_iter()
            .next()
            .context("umt5: no output")?;
        Ok(out[..ids.len() * d].to_vec())
    }
}

/// `HuggingfaceTokenizer(seq_len=512, clean='whitespace')` over
/// `google/umt5-xxl/tokenizer.json`.
///
/// Cleaning is `html.unescape` twice, strip, and whitespace collapsing.
/// `ftfy.fix_text` (mojibake repair) is not reproduced; it changes only text
/// with encoding damage.
pub struct Umt5Tokenizer {
    tok: tokenizers::Tokenizer,
    max_len: usize,
}

impl Umt5Tokenizer {
    pub fn open(dir: impl AsRef<Path>, max_len: usize) -> Result<Self> {
        let path = dir.as_ref().join("tokenizer.json");
        let tok = tokenizers::Tokenizer::from_file(&path)
            .map_err(|e| anyhow::anyhow!("umt5: loading {path:?}: {e}"))?;
        Ok(Self { tok, max_len })
    }

    pub fn clean(text: &str) -> String {
        let t = html_unescape(&html_unescape(text));
        t.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    /// Ids with the end token, truncated to `max_len` (keeping the end token).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .tok
            .encode(Self::clean(text), true)
            .map_err(|e| anyhow::anyhow!("umt5: tokenizing: {e}"))?;
        let mut ids = enc.get_ids().to_vec();
        if ids.len() > self.max_len {
            let last = *ids.last().unwrap();
            ids.truncate(self.max_len - 1);
            ids.push(last);
        }
        Ok(ids)
    }
}

/// Python's `html.unescape` for named, decimal and hex references (the
/// HTML5 named set is reduced to the common ones).
fn html_unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        rest = &rest[i..];
        let end = rest[1..].find(|c: char| !(c.is_ascii_alphanumeric() || c == '#'));
        let (name, after) = match end {
            Some(e) => (&rest[1..1 + e], &rest[1 + e..]),
            None => (&rest[1..], ""),
        };
        let after_semi = after.strip_prefix(';').unwrap_or(after);
        let decoded = if let Some(num) = name.strip_prefix("#x").or(name.strip_prefix("#X")) {
            u32::from_str_radix(num, 16).ok().and_then(char::from_u32)
        } else if let Some(num) = name.strip_prefix('#') {
            num.parse::<u32>().ok().and_then(char::from_u32)
        } else {
            match name {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "nbsp" => Some('\u{a0}'),
                _ => None,
            }
        };
        match decoded {
            Some(c) if !name.is_empty() => {
                out.push(c);
                rest = after_semi;
            }
            _ => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}
