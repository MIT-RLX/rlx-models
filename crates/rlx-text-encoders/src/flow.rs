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

//! The encoder graph.
//!
//! ```text
//!   ids [B, S] ─► word table (+ positions) (+ token types) ─► norm
//!   post-norm (MPNet, DistilBERT, GTE)      pre-norm (ModernBERT)
//!     x = norm(x + attention(x))              x += attention(norm(x))
//!     x = norm(x + ffn(x))                    x += ffn(norm(x))      … norm(x)
//! ```
//!
//! Positions enter as a table (MPNet, DistilBERT), as rotations of query and
//! key (ModernBERT, GTE), and in MPNet also as a bias on the scores by bucketed
//! distance. ModernBERT's local layers see `local_reach` tokens to either side;
//! see [`Windows`].

use anyhow::{Context, Result, ensure};
use rlx_core::flow_util::WeightMapSource;
use rlx_core::weight_map::WeightMap;
use rlx_flow::{BuiltModel, CompileProfile, Emit, ModelFlow};
use rlx_ir::hir::HirMut;
use rlx_ir::op::Activation;
use rlx_ir::{DType, HirGraphExt, HirNodeId, Shape};

use crate::config::{Act, ClassifierPooling, Family, Rope, TextEncoderConfig};
use crate::tensors::{Names, Task, ffn_in_bias};

/// Token ids, `[batch, seq]`, as f32 like every input.
pub const INPUT_IDS: &str = "input_ids";
/// `[batch, seq]`: 1 for a token, 0 for padding.
pub const INPUT_MASK: &str = "attention_mask";
/// `[batch, seq]` rows of the position table (MPNet and DistilBERT only).
pub const INPUT_POSITIONS: &str = "position_ids";
/// `[batch, seq]`, only with two or more token types.
pub const INPUT_TYPES: &str = "token_type_ids";

/// Rows of MPNet's relative-position table.
pub const MPNET_BUCKETS: usize = 32;

/// Score bias of a key that must not be seen: finite, so that a padding
/// query with nothing to see stays finite.
const HIDDEN: f32 = -1e9;

const BIAS: &str = "text_encoders.bias";
const LOCAL_BIAS: &str = "text_encoders.local_bias";
const LOCAL_QUERIES: &str = "text_encoders.local_queries";
const LOCAL_KEYS: &str = "text_encoders.local_keys";

/// MPNet's bucket (T5's bidirectional rule) for a key `relative` places after
/// the query: exact up to 7, then logarithmic up to 128; +16 for a key that follows.
pub fn mpnet_bucket(relative: i64) -> usize {
    let half = MPNET_BUCKETS / 2;
    let exact = half / 2;
    let n = relative.unsigned_abs() as usize;
    let side = if relative > 0 { half } else { 0 };
    if n < exact {
        return side + n;
    }
    // f32 for the logarithm, f64 for the constant, as the reference
    let ratio = (n as f32 / exact as f32).ln() / (128.0 / exact as f64).ln() as f32;
    side + (exact + (ratio * (half - exact) as f32) as usize).min(half - 1)
}

/// `[seq, d/2]` cosines and sines. Frequency and angle are rounded to f32 as the
/// reference does; at position 500 that moves an angle by up to 3e-5.
fn rope_tables(rope: Rope, head_dim: usize, seq: usize) -> (Vec<f32>, Vec<f32>) {
    let inv: Vec<f32> = rope.inv_freq(head_dim).iter().map(|&f| f as f32).collect();
    (0..seq)
        .flat_map(|p| inv.iter().map(move |f| ((p as f32 * f) as f64).sin_cos()))
        .map(|(s, c)| (c as f32, s as f32))
        .unzip()
}

/// How local attention is laid out for a sequence length.
///
/// A dense score mask grows with `seq²`: 8192 tokens and 12 heads take 3 GB.
/// So a long sequence is cut into blocks of `reach` queries, each attending to
/// its own block and the two beside it, which hold every key in reach. Up to three
/// blocks the sequence stays whole. The bias hides what is out of reach.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Windows {
    reach: usize,
    seq: usize,
    blocks: usize,
    queries: usize,
    keys: usize,
}

impl Windows {
    /// `None` when every token reaches every other.
    fn new(reach: usize, seq: usize) -> Option<Self> {
        if seq <= reach + 1 {
            return None;
        }
        let (blocks, queries, keys) = if seq <= 3 * reach {
            (1, seq, seq)
        } else {
            (seq.div_ceil(reach), reach, 3 * reach)
        };
        Some(Self {
            reach,
            seq,
            blocks,
            queries,
            keys,
        })
    }

    /// Position of key `k` of block `b`; outside the sequence for the edge blocks.
    fn key(&self, b: usize, k: usize) -> Option<usize> {
        let before = if self.blocks == 1 { 0 } else { self.reach };
        (b * self.queries + k)
            .checked_sub(before)
            .filter(|&p| p < self.seq)
    }

    /// `[blocks · queries]` and `[blocks · keys]` positions to gather. Positions
    /// outside the sequence read token 0, which the bias hides or the output drops.
    fn gathers(&self) -> (Vec<f32>, Vec<f32>) {
        let q = 0..self.blocks * self.queries;
        let k = (0..self.blocks).flat_map(|b| (0..self.keys).map(move |k| (b, k)));
        (
            q.map(|p| if p < self.seq { p as f32 } else { 0.0 })
                .collect(),
            k.map(|(b, k)| self.key(b, k).unwrap_or(0) as f32).collect(),
        )
    }

    /// `[1, blocks, queries, keys]` score bias.
    fn bias(&self) -> Vec<f32> {
        let mut v = Vec::with_capacity(self.blocks * self.queries * self.keys);
        for b in 0..self.blocks {
            for q in 0..self.queries {
                let q = b * self.queries + q;
                v.extend((0..self.keys).map(|k| match self.key(b, k) {
                    Some(p) if p.abs_diff(q) <= self.reach => 0.0,
                    _ => HIDDEN,
                }));
            }
        }
        v
    }
}

/// What the stages of one graph share.
#[derive(Clone)]
struct Ctx {
    cfg: TextEncoderConfig,
    names: Names,
    batch: usize,
    seq: usize,
    windows: Option<Windows>,
}

fn linear(emit: &mut Emit<'_>, x: HirNodeId, name: &str, bias: bool) -> Result<HirNodeId> {
    let w = emit.load_matrix(&format!("{name}.weight"), true)?;
    let b = match bias {
        true => Some(emit.load_param(&format!("{name}.bias"), false)?),
        false => None,
    };
    let mut g = HirMut::new(emit.hir());
    let y = g.mm(x, w);
    Ok(match b {
        Some(b) => g.add(y, b),
        None => y,
    })
}

fn activation(emit: &mut Emit<'_>, x: HirNodeId, act: Act) -> HirNodeId {
    let mut g = HirMut::new(emit.hir());
    match act {
        Act::Gelu => g.gelu(x),
        Act::GeluTanh => g.gelu_approx(x),
        Act::Relu => g.relu(x),
        Act::Silu => g.silu(x),
    }
}

/// A named constant, created on first use.
fn constant(emit: &mut Emit<'_>, name: &str, data: Vec<f32>, dims: &[usize]) -> HirNodeId {
    if let Ok(id) = emit.named(name) {
        return id;
    }
    let id = emit.synth_param(name, data, Shape::new(dims, DType::F32));
    emit.set_named(name, id);
    id
}

impl Ctx {
    fn norm(&self, emit: &mut Emit<'_>, x: HirNodeId, name: &str) -> Result<HirNodeId> {
        let h = self.cfg.hidden_size;
        let g = emit.load_param(&format!("{name}.weight"), false)?;
        let b = match self.cfg.norm_bias {
            true => emit.load_param(&format!("{name}.bias"), false)?,
            false => constant(emit, "text_encoders.no_bias", vec![0.0; h], &[h]),
        };
        Ok(HirMut::new(emit.hir()).ln(x, g, b, self.cfg.layer_norm_eps))
    }

    /// `[batch, seq]` score bias of the keys: 0, or [`HIDDEN`] for padding.
    fn padding_bias(&self, emit: &mut Emit<'_>) -> Result<HirNodeId> {
        let one = constant(emit, "text_encoders.one", vec![1.0], &[1]);
        let hidden = constant(emit, "text_encoders.hidden", vec![-HIDDEN], &[1]);
        let mask = emit.flow_input(INPUT_MASK)?.hir_id();
        let mut g = HirMut::new(emit.hir());
        let m = g.sub(mask, one);
        Ok(g.mul(m, hidden))
    }

    fn embeddings(&self, emit: &mut Emit<'_>) -> Result<HirNodeId> {
        let cfg = &self.cfg;
        let gather = |emit: &mut Emit<'_>, table: String, input: &str| -> Result<HirNodeId> {
            let t = emit.load_param(&table, false)?;
            let i = emit.flow_input(input)?.hir_id();
            Ok(HirMut::new(emit.hir()).gather_(t, i, 0))
        };
        let mut x = gather(emit, self.names.word_table(), INPUT_IDS)?;
        if cfg.rope.is_none() {
            let table = self.names.key("embeddings.position_embeddings.weight");
            let p = gather(emit, table, INPUT_POSITIONS)?;
            x = HirMut::new(emit.hir()).add(x, p);
        }
        let types = self.names.key("embeddings.token_type_embeddings.weight");
        match cfg.type_vocab_size {
            0 => {}
            // a single type is the same row for every token
            1 => {
                let t = emit.load_param(&types, false)?;
                x = HirMut::new(emit.hir()).add(x, t);
            }
            _ => {
                let t = gather(emit, types, INPUT_TYPES)?;
                x = HirMut::new(emit.hir()).add(x, t);
            }
        }
        self.norm(emit, x, &self.names.embed_norm())
    }

    /// The score biases the layers share.
    fn biases(&self, emit: &mut Emit<'_>) -> Result<()> {
        let (b, s, h) = (self.batch, self.seq, self.cfg.num_attention_heads);
        if self.cfg.family == Family::MpNet {
            let table = self.names.key("encoder.relative_attention_bias.weight");
            let table = emit.load_param(&table, false)?;
            let at = |q: usize, k: usize| mpnet_bucket(k as i64 - q as i64) as f32;
            let buckets = (0..s).flat_map(|q| (0..s).map(move |k| at(q, k))).collect();
            let buckets = constant(emit, "text_encoders.buckets", buckets, &[s, s]);
            let pad = self.padding_bias(emit)?;
            let mut g = HirMut::new(emit.hir());
            let rel = g.gather_(table, buckets, 0);
            let rel = g.transpose_(rel, vec![2, 0, 1]);
            let rel = g.reshape_(rel, vec![1, h as i64, s as i64, s as i64]);
            let pad = g.reshape_(pad, vec![b as i64, 1, 1, s as i64]);
            let bias = g.add(rel, pad);
            emit.set_named(BIAS, bias);
        }
        if let Some(w) = self.windows {
            let (n, q, k) = (w.blocks, w.queries, w.keys);
            let window = constant(emit, "text_encoders.window", w.bias(), &[1, n, q, k]);
            let mut pad = self.padding_bias(emit)?;
            if n > 1 {
                let (qi, ki) = w.gathers();
                constant(emit, LOCAL_QUERIES, qi, &[n * q]);
                let ki = constant(emit, LOCAL_KEYS, ki, &[n * k]);
                pad = HirMut::new(emit.hir()).gather_(pad, ki, 1);
            }
            let mut g = HirMut::new(emit.hir());
            let pad = g.reshape_(pad, vec![b as i64, n as i64, 1, k as i64]);
            let bias = g.add(window, pad);
            let bias = g.reshape_(bias, vec![(b * n) as i64, 1, q as i64, k as i64]);
            let bias = g.expand_(bias, vec![(b * n) as i64, h as i64, q as i64, k as i64]);
            emit.set_named(LOCAL_BIAS, bias);
        }
        Ok(())
    }

    fn attention(&self, emit: &mut Emit<'_>, x: HirNodeId, i: usize) -> Result<HirNodeId> {
        let cfg = &self.cfg;
        let (h, heads, dim) = (cfg.hidden_size, cfg.num_attention_heads, cfg.head_dim());
        let names = self.names.layer(i);
        let local = cfg.local_layers[i];
        let mut qkv = Vec::with_capacity(3);
        for n in &names.qkv {
            qkv.push(linear(emit, x, n, cfg.attention_bias)?);
        }
        if let [fused] = qkv[..] {
            let mut g = HirMut::new(emit.hir());
            qkv = (0..3).map(|j| g.narrow_(fused, 2, j * h, h)).collect();
        }
        let [mut q, mut k, v] = qkv[..] else {
            unreachable!("one fused or three projections")
        };
        if let Some(rope) = if local { cfg.local_rope } else { cfg.rope } {
            let kind = if local { "local" } else { "global" };
            let (cos, sin) = rope_tables(rope, dim, self.seq);
            let dims = [self.seq, dim / 2];
            let cos = constant(emit, &format!("text_encoders.{kind}_cos"), cos, &dims);
            let sin = constant(emit, &format!("text_encoders.{kind}_sin"), sin, &dims);
            let mut g = HirMut::new(emit.hir());
            q = g.rope(q, cos, sin, dim);
            k = g.rope(k, cos, sin, dim);
        }
        let y = match self.windows.filter(|_| local) {
            Some(w) => self.local_attention(emit, w, [q, k, v])?,
            None if cfg.family == Family::MpNet => {
                let bias = emit.named(BIAS)?;
                let mut g = HirMut::new(emit.hir());
                let shape = rlx_ir::shape::attention_shape(g.shape(q));
                g.attention_bias(q, k, v, bias, heads, dim, shape)
            }
            None => {
                let mask = emit.flow_input(INPUT_MASK)?.hir_id();
                HirMut::new(emit.hir()).attention_(q, k, v, mask, heads, dim)
            }
        };
        linear(emit, y, &names.out, cfg.attention_bias)
    }

    fn local_attention(
        &self,
        emit: &mut Emit<'_>,
        w: Windows,
        qkv: [HirNodeId; 3],
    ) -> Result<HirNodeId> {
        let (b, s, h) = (
            self.batch as i64,
            self.seq as i64,
            self.cfg.hidden_size as i64,
        );
        let (heads, dim) = (self.cfg.num_attention_heads, self.cfg.head_dim());
        let bias = emit.named(LOCAL_BIAS)?;
        let [mut q, mut k, mut v] = qkv;
        if w.blocks > 1 {
            let (qi, ki) = (emit.named(LOCAL_QUERIES)?, emit.named(LOCAL_KEYS)?);
            let mut g = HirMut::new(emit.hir());
            let mut cut = |x, at, len: usize| {
                let x = g.gather_(x, at, 1);
                g.reshape_(x, vec![b * w.blocks as i64, len as i64, h])
            };
            q = cut(q, qi, w.queries);
            k = cut(k, ki, w.keys);
            v = cut(v, ki, w.keys);
        }
        let mut g = HirMut::new(emit.hir());
        let shape = rlx_ir::shape::attention_shape(g.shape(q));
        let y = g.attention_bias(q, k, v, bias, heads, dim, shape);
        if w.blocks == 1 {
            return Ok(y);
        }
        let y = g.reshape_(y, vec![b, (w.blocks * w.queries) as i64, h]);
        Ok(g.narrow_(y, 1, 0, s as usize))
    }

    fn ffn(&self, emit: &mut Emit<'_>, x: HirNodeId, i: usize) -> Result<HirNodeId> {
        let cfg = &self.cfg;
        let (names, f) = (self.names.layer(i), cfg.intermediate_size);
        let y = linear(emit, x, &names.ffn_in, ffn_in_bias(cfg))?;
        let y = match cfg.family {
            Family::MpNet | Family::DistilBert => activation(emit, y, cfg.act),
            Family::ModernBert | Family::Gte => {
                let mut g = HirMut::new(emit.hir());
                let (a, b) = (g.narrow_(y, 2, 0, f), g.narrow_(y, 2, f, f));
                // ModernBERT activates the first half, GTE the second
                let (gate, up) = match cfg.family {
                    Family::ModernBert => (a, b),
                    _ => (b, a),
                };
                let gate = activation(emit, gate, cfg.act);
                HirMut::new(emit.hir()).mul(gate, up)
            }
        };
        linear(emit, y, &names.ffn_out, cfg.mlp_bias)
    }

    fn layer(&self, emit: &mut Emit<'_>, x: HirNodeId, i: usize) -> Result<HirNodeId> {
        let names = self.names.layer(i);
        if self.cfg.family == Family::ModernBert {
            let n = match &names.attn_norm {
                Some(name) => self.norm(emit, x, name)?,
                None => x,
            };
            let y = self.attention(emit, n, i)?;
            let x = HirMut::new(emit.hir()).add(x, y);
            let n = self.norm(emit, x, &names.ffn_norm)?;
            let y = self.ffn(emit, n, i)?;
            return Ok(HirMut::new(emit.hir()).add(x, y));
        }
        let y = self.attention(emit, x, i)?;
        let x = HirMut::new(emit.hir()).add(x, y);
        let x = self.norm(
            emit,
            x,
            names.attn_norm.as_deref().context("no attention norm")?,
        )?;
        let y = self.ffn(emit, x, i)?;
        let x = HirMut::new(emit.hir()).add(x, y);
        self.norm(emit, x, &names.ffn_norm)
    }

    /// dense, activation, norm: the masked-LM transform, and ModernBERT's
    /// ahead of any classifier.
    fn transform(&self, emit: &mut Emit<'_>, x: HirNodeId) -> Result<HirNodeId> {
        let y = linear(emit, x, self.names.lm_dense(), self.cfg.head_bias)?;
        let y = activation(emit, y, self.cfg.head_act);
        self.norm(emit, y, self.names.lm_norm())
    }

    /// The first token, or for a ModernBERT mean classifier the mean token.
    fn pool(&self, emit: &mut Emit<'_>, x: HirNodeId) -> Result<HirNodeId> {
        let (b, s, h) = (
            self.batch as i64,
            self.seq as i64,
            self.cfg.hidden_size as i64,
        );
        if self.cfg.classifier_pooling == ClassifierPooling::Cls {
            let mut g = HirMut::new(emit.hir());
            let x = g.narrow_(x, 1, 0, 1);
            return Ok(g.reshape_(x, vec![b, h]));
        }
        let mask = emit.flow_input(INPUT_MASK)?.hir_id();
        let mut g = HirMut::new(emit.hir());
        let n = g.sum(mask, vec![1], true);
        let m = g.reshape_(mask, vec![b, s, 1]);
        let x = g.mul(x, m);
        let x = g.sum(x, vec![1], false);
        Ok(g.div(x, n))
    }

    fn head(&self, emit: &mut Emit<'_>, x: HirNodeId, task: Task) -> Result<HirNodeId> {
        let dense = |emit: &mut Emit<'_>, x, name: &str, act: Activation| -> Result<HirNodeId> {
            let y = linear(emit, x, name, true)?;
            let shape = HirMut::new(emit.hir()).shape(y).clone();
            Ok(HirMut::new(emit.hir()).activation(act, y, shape))
        };
        match task {
            Task::HiddenStates => Ok(x),
            Task::MaskedLm => {
                let (b, s, h) = (
                    self.batch as i64,
                    self.seq as i64,
                    self.cfg.hidden_size as i64,
                );
                let y = self.transform(emit, x)?;
                let table = match self.cfg.tie_word_embeddings {
                    true => self.names.word_table(),
                    false => self.names.lm_decoder().to_string(),
                };
                let table = emit.load_param(&table, false)?;
                // table · yᵀ, transposed: turns the activations, not the table
                let mut g = HirMut::new(emit.hir());
                let y = g.reshape_(y, vec![b * s, h]);
                let y = g.transpose_(y, vec![1, 0]);
                let y = g.mm(table, y);
                let y = g.transpose_(y, vec![1, 0]);
                let y = g.reshape_(y, vec![b, s, self.cfg.vocab_size as i64]);
                if !self.cfg.decoder_bias {
                    return Ok(y);
                }
                let bias = emit.load_param(self.names.lm_bias(), false)?;
                Ok(HirMut::new(emit.hir()).add(y, bias))
            }
            Task::SequenceClassification { .. } => {
                let x = self.pool(emit, x)?;
                let (x, out) = match self.cfg.family {
                    Family::MpNet => (
                        dense(emit, x, "classifier.dense", Activation::Tanh)?,
                        "classifier.out_proj",
                    ),
                    Family::DistilBert => (
                        dense(emit, x, "pre_classifier", Activation::Relu)?,
                        "classifier",
                    ),
                    Family::Gte => {
                        let pooler = self.names.key("pooler.dense");
                        (dense(emit, x, &pooler, Activation::Tanh)?, "classifier")
                    }
                    Family::ModernBert => (self.transform(emit, x)?, "classifier"),
                };
                linear(emit, x, out, true)
            }
            Task::TokenClassification { .. } => {
                let x = match self.cfg.family {
                    Family::ModernBert => self.transform(emit, x)?,
                    _ => x,
                };
                linear(emit, x, "classifier", true)
            }
        }
    }
}

/// The graph of `task` for `batch` sequences of `seq` tokens. Inputs are
/// [`INPUT_IDS`], [`INPUT_MASK`] and, where the model has them,
/// [`INPUT_POSITIONS`] and [`INPUT_TYPES`]; the output is [`Task::output`].
/// Consumes the tensors it reads. A checkpoint with missing, misshapen or
/// unknown tensors is an error ([`Names::check`]).
pub fn build_flow(
    cfg: &TextEncoderConfig,
    weights: &mut WeightMap,
    task: Task,
    batch: usize,
    seq: usize,
) -> Result<BuiltModel> {
    ensure!(batch > 0 && seq > 0, "an empty batch: {batch} x {seq}");
    ensure!(
        seq <= cfg.max_seq(),
        "{seq} tokens; the model takes {}",
        cfg.max_seq()
    );
    let names = Names::detect(cfg.family, weights)?;
    names.check(cfg, task, weights)?;
    let ctx = Ctx {
        windows: match cfg.local_layers.contains(&true) {
            true => Windows::new(cfg.local_reach, seq),
            false => None,
        },
        cfg: cfg.clone(),
        names,
        batch,
        seq,
    };
    let f = DType::F32;
    let row = || Shape::new(&[batch, seq], f);
    let hidden = Shape::new(&[batch, seq, cfg.hidden_size], f);
    let mut flow = ModelFlow::new("text_encoder")
        .with_profile(CompileProfile::encoder())
        .input(INPUT_IDS, row())
        .input(INPUT_MASK, row());
    if cfg.rope.is_none() {
        flow = flow.input(INPUT_POSITIONS, row());
    }
    if cfg.type_vocab_size > 1 {
        flow = flow.input(INPUT_TYPES, row());
    }
    let (c, shape) = (ctx.clone(), hidden.clone());
    flow = flow.plugin_named("embeddings", move |emit, _| {
        let x = c.embeddings(emit)?;
        c.biases(emit)?;
        Ok(Some(emit.wrap(x, shape.clone())))
    });
    for i in 0..cfg.num_hidden_layers {
        let (c, shape) = (ctx.clone(), hidden.clone());
        flow = flow.plugin_named(format!("layer{i}"), move |emit, prev| {
            let x = prev.context("no hidden state")?.hir_id();
            let x = c.layer(emit, x, i)?;
            Ok(Some(emit.wrap(x, shape.clone())))
        });
    }
    let out = match task {
        Task::HiddenStates => hidden,
        Task::MaskedLm => Shape::new(&[batch, seq, cfg.vocab_size], f),
        Task::SequenceClassification { labels } => Shape::new(&[batch, labels], f),
        Task::TokenClassification { labels } => Shape::new(&[batch, seq, labels], f),
    };
    flow.plugin_named("head", move |emit, prev| {
        let mut x = prev.context("no hidden state")?.hir_id();
        if ctx.cfg.family == Family::ModernBert {
            x = ctx.norm(emit, x, &ctx.names.key("final_norm"))?;
        }
        let y = ctx.head(emit, x, task)?;
        Ok(Some(emit.wrap(y, out.clone())))
    })
    .output(task.output())
    .build_with(&mut WeightMapSource(weights), None)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whole or in blocks, a query sees exactly the keys in reach.
    #[test]
    fn windows_cover_the_reach() {
        assert_eq!(Windows::new(4, 5), None);
        for seq in [6, 12, 13, 16, 17, 30] {
            let w = Windows::new(4, seq).unwrap();
            assert_eq!(w.blocks == 1, seq <= 12);
            let (bias, (queries, keys)) = (w.bias(), w.gathers());
            for q in 0..seq {
                let (b, r) = (q / w.queries, q % w.queries);
                assert_eq!(queries[q], q as f32);
                let row = &bias[(b * w.queries + r) * w.keys..][..w.keys];
                let mut seen: Vec<usize> = (0..w.keys)
                    .filter(|&k| row[k] == 0.0)
                    .map(|k| keys[b * w.keys + k] as usize)
                    .collect();
                seen.sort_unstable();
                let want: Vec<usize> = (0..seq).filter(|p| p.abs_diff(q) <= 4).collect();
                assert_eq!(seen, want, "seq {seq}, query {q}");
            }
        }
    }
}
