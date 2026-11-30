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

//! The encoder graph for one sequence of `seq` tokens.
//!
//! ```text
//!   inputs_embeds [1, S, E] ─► embed_proj (E ≠ H) ─► LayerNorm
//!   rel_embeddings[lo .. lo+R] ─► encoder.LayerNorm            (once)
//!   × L:
//!     q, k, v = proj(x)
//!     c2p = skew(q · key_proj(rel)[rows by distance ↓]ᵀ)      [H, S, S]
//!     p2c = skew(k · query_proj(rel)[rows by distance ↑]ᵀ)ᵀ   [H, S, S]
//!     x   = LN(x + o(SDPA(q, k, v, bias = (c2p + p2c)/√(3d) + key_bias)))
//!     x   = LN(x + down(gelu(up(x))))
//! ```
//!
//! The content score uses the same `1/√(d · scale_factor)` scale, passed to
//! the attention op as its score scale, so the fused kernel computes the
//! whole `softmax(qkᵀ/√(3d) + c2p/√(3d) + p2c/√(3d))`. `skew` is the
//! reshape-only diagonal shift described in [`crate::rel_pos`].

use anyhow::{Result, anyhow, bail};
use rlx_flow::{BuiltModel, CompileProfile, Emit, ModelFlow, WeightSource};
use rlx_ir::hir::HirMut;
use rlx_ir::op::{Activation, MaskKind, Op, PadMode};
use rlx_ir::{DType, HirGraphExt, HirNodeId, Shape};

use crate::config::{Act, DebertaConfig, Version};
use crate::rel_pos::RelIndex;

/// Inputs of the graph [`build_encoder`] returns.
pub const INPUT_EMBEDS: &str = "inputs_embeds";
/// `[1, 1, 1, S]` additive key bias: 0 for a real token, [`MASKED`] for padding.
pub const INPUT_KEY_BIAS: &str = "key_bias";
/// `[2S − 1]` projected-table row per distance, descending: [`RelIndex::c2p_rows`].
pub const INPUT_C2P_ROWS: &str = "c2p_rows";
/// `[2S − 1]` the same, ascending: [`RelIndex::p2c_rows`].
pub const INPUT_P2C_ROWS: &str = "p2c_rows";

/// Additive bias for a padding key; finite so padded query rows stay finite.
pub const MASKED: f32 = -1e9;

/// What the graph puts on top of the encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Head {
    /// None: `hidden_states` `[B, S, hidden]` out.
    #[default]
    None,
    /// `*ForSequenceClassification`: the first token through `pooler.dense`
    /// and `pooler_hidden_act`, then `classifier`: `logits` `[B, labels]`.
    SequenceClassification { labels: usize },
    /// `*ForTokenClassification`: `classifier` on every token: `logits`
    /// `[B, S, labels]`.
    TokenClassification { labels: usize },
    /// The ELECTRA-style replaced-token-detection head the EdgeCoder
    /// checkpoints carry (`rtd_head.*`): LayerNorm, dense, GELU, a 1-wide
    /// classifier on every token: `logits` `[B, S]`, positive = replaced.
    ReplacedTokenDetection,
    /// `*ForQuestionAnswering`: `qa_outputs` on every token: `logits`
    /// `[B, S, labels]`, start then end (`labels` = 2).
    QuestionAnswering { labels: usize },
    /// `*ForMultipleChoice` (v2): each (prompt, choice) sequence through the
    /// pooler (as a sequence classifier's) and a 1-wide `classifier`:
    /// `logits` `[B]`, one per sequence; a question's choices are `B`'s
    /// consecutive rows.
    MultipleChoice,
    /// `*ForMaskedLM`: dense, `hidden_act`, LayerNorm, then the word table
    /// (tied) and a per-token bias: `logits` `[B, S, vocab]`. `legacy`:
    /// `cls.predictions.*`, the transform `hidden → embedding_size`;
    /// otherwise `lm_predictions.lm_head.*`, `hidden → hidden` (what the
    /// original DeBERTa checkpoints, `microsoft/deberta-base` among them,
    /// carry).
    MaskedLm { legacy: bool },
}

impl Head {
    /// The head a checkpoint carries, by `config.json` `architectures` and,
    /// for its size, the checkpoint's tensors: `rows(name)` is a tensor's
    /// first dim when it has it. A classifier has as many labels as its
    /// output layer has rows; a config with two labels need not list them
    /// (`id2label`). A masked-LM head's layout is the one whose tensors are
    /// there. A bare encoder gives [`Head::None`]; ask for
    /// [`Head::ReplacedTokenDetection`] or a [`Self::masked_lm`] head
    /// explicitly.
    pub fn detect(cfg: &DebertaConfig, rows: impl Fn(&str) -> Option<usize>) -> Result<Self> {
        let arch = cfg.architecture.as_str();
        let labels = |layer: &str| -> Result<usize> {
            let Some(rows) = rows(&format!("{layer}.bias")) else {
                bail!("deberta: {arch} without `{layer}.bias`");
            };
            if !cfg.labels.is_empty() && cfg.labels.len() != rows {
                bail!(
                    "deberta: id2label has {} labels, `{layer}` {rows}",
                    cfg.labels.len()
                );
            }
            Ok(rows)
        };
        Ok(if arch.ends_with("ForSequenceClassification") {
            Self::SequenceClassification {
                labels: labels("classifier")?,
            }
        } else if arch.ends_with("ForTokenClassification") {
            Self::TokenClassification {
                labels: labels("classifier")?,
            }
        } else if arch.ends_with("ForQuestionAnswering") {
            Self::QuestionAnswering {
                labels: labels("qa_outputs")?,
            }
        } else if arch.ends_with("ForMultipleChoice") {
            if rows("classifier.bias") != Some(1) {
                bail!("deberta: {arch} needs a 1-wide `classifier`");
            }
            Self::MultipleChoice
        } else if arch.ends_with("ForMaskedLM") {
            Self::masked_lm(&rows)
                .ok_or_else(|| anyhow!("deberta: {arch} without a masked-LM head"))?
        } else {
            Self::None
        })
    }

    /// The masked-LM head whose tensors the checkpoint has, if any.
    pub fn masked_lm(rows: impl Fn(&str) -> Option<usize>) -> Option<Self> {
        if rows("cls.predictions.bias").is_some() {
            Some(Self::MaskedLm { legacy: true })
        } else if rows("lm_predictions.lm_head.bias").is_some() {
            Some(Self::MaskedLm { legacy: false })
        } else {
            None
        }
    }

    /// The name of the graph's output.
    pub fn output(self) -> &'static str {
        match self {
            Self::None => "hidden_states",
            _ => "logits",
        }
    }

    /// The head's tensors and shapes, `labels` as the checkpoint has them.
    pub fn tensors(self, cfg: &DebertaConfig) -> Vec<(String, Vec<usize>)> {
        let h = cfg.hidden_size;
        let lin = |n: &str, o: usize, i: usize| {
            vec![
                (format!("{n}.weight"), vec![o, i]),
                (format!("{n}.bias"), vec![o]),
            ]
        };
        match self {
            Self::None => Vec::new(),
            Self::SequenceClassification { labels } => {
                let p = cfg.pooler_hidden_size;
                let mut t = lin("pooler.dense", p, h);
                t.extend(lin("classifier", labels, p));
                t
            }
            Self::TokenClassification { labels } => lin("classifier", labels, h),
            Self::QuestionAnswering { labels } => lin("qa_outputs", labels, h),
            Self::MultipleChoice => {
                let p = cfg.pooler_hidden_size;
                let mut t = lin("pooler.dense", p, h);
                t.extend(lin("classifier", 1, p));
                t
            }
            Self::MaskedLm { legacy } => {
                // The decoder is the word table (tied), listed with the encoder.
                let (prefix, width) = if legacy {
                    ("cls.predictions.transform", cfg.embedding_size)
                } else {
                    ("lm_predictions.lm_head", h)
                };
                let mut t = lin(&format!("{prefix}.dense"), width, h);
                t.push((format!("{prefix}.LayerNorm.weight"), vec![width]));
                t.push((format!("{prefix}.LayerNorm.bias"), vec![width]));
                let bias = if legacy {
                    "cls.predictions.bias"
                } else {
                    "lm_predictions.lm_head.bias"
                };
                t.push((bias.to_string(), vec![cfg.vocab_size]));
                t
            }
            Self::ReplacedTokenDetection => {
                let mut t = vec![
                    ("rtd_head.layer_norm.weight".to_string(), vec![h]),
                    ("rtd_head.layer_norm.bias".to_string(), vec![h]),
                ];
                t.extend(lin("rtd_head.dense", h, h));
                t.extend(lin("rtd_head.classifier", 1, h));
                t
            }
        }
    }
}

/// What one compiled graph is: its batch and padded length, how attention
/// and the position skew are emitted, and the head on top.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Build {
    pub batch: usize,
    pub seq: usize,
    pub attention: Attention,
    pub skew: Skew,
    pub head: Head,
    /// Training dropout: each [`dropout_sites`] site multiplies by its mask
    /// input (`dropout.<site>`; 0, or `1/(1 − p)` to keep). Forces explicit
    /// attention (the dropout is on the probabilities).
    pub dropout: bool,
    /// A masked-LM head over only these many rows of the `B·S` tokens,
    /// picked by [`INPUT_MLM_ROWS`]: `logits` `[rows, vocab]`. Training
    /// computes the vocabulary-wide decoder for the labelled tokens alone.
    pub mlm_rows: Option<usize>,
}

impl Build {
    /// One sequence of `seq` tokens, fused attention, reshape skew, no head.
    pub fn new(seq: usize) -> Self {
        Self {
            batch: 1,
            seq,
            attention: Attention::Fused,
            skew: Skew::Reshape,
            head: Head::None,
            dropout: false,
            mlm_rows: None,
        }
    }
}

/// `[rows]` flat `B·S` row indices (f32) a [`Build::mlm_rows`] head reads.
pub const INPUT_MLM_ROWS: &str = "mlm_rows";

/// One dropout of a training graph: its input `dropout.<name>`, the mask's
/// shape, and the drop probability.
#[derive(Debug, Clone, PartialEq)]
pub struct DropoutSite {
    pub name: String,
    pub shape: Vec<usize>,
    pub p: f32,
}

impl DropoutSite {
    pub fn input(&self) -> String {
        format!("dropout.{}", self.name)
    }
}

/// Every dropout `b`'s graph applies (`b.dropout`), as the reference's
/// `nn.Dropout`s are placed: the embeddings' output, per block the
/// relative table (`[2·att_span, H]`, the whole table), the attention
/// probabilities (`[B·heads, S, S]`), the attention and FFN outputs before
/// their residuals, the conv before its activation, and a head's pooler and
/// classifier input. Sites with `p = 0` are left out.
pub fn dropout_sites(cfg: &DebertaConfig, b: &Build) -> Vec<DropoutSite> {
    if !b.dropout {
        return Vec::new();
    }
    let (bs, s, h) = (b.batch, b.seq, cfg.hidden_size);
    let mut out = Vec::new();
    let mut site = |name: String, shape: Vec<usize>, p: f32| {
        if p > 0.0 {
            out.push(DropoutSite { name, shape, p });
        }
    };
    let (ph, pa) = (cfg.hidden_dropout, cfg.attention_dropout);
    site("embeddings".into(), vec![bs, s, h], ph);
    for i in 0..cfg.num_hidden_layers {
        if cfg.has_position_terms() {
            site(format!("layer{i}.rel"), vec![2 * cfg.att_span(), h], ph);
        }
        site(
            format!("layer{i}.attention"),
            vec![bs * cfg.num_attention_heads, s, s],
            pa,
        );
        site(format!("layer{i}.attention_output"), vec![bs, s, h], ph);
        site(format!("layer{i}.output"), vec![bs, s, h], ph);
    }
    if cfg.conv.is_some() {
        site("conv".into(), vec![bs, s, h], ph);
    }
    match b.head {
        Head::SequenceClassification { .. } | Head::MultipleChoice => {
            site("pooler".into(), vec![bs, h], cfg.pooler_dropout);
            site(
                "classifier".into(),
                vec![bs, cfg.pooler_hidden_size],
                cfg.cls_dropout,
            );
        }
        Head::TokenClassification { .. } => site("classifier".into(), vec![bs, s, h], ph),
        _ => {}
    }
    out
}

/// `x · mask` for a [`dropout_sites`] site, when the graph has it.
fn dropout(emit: &mut Emit<'_>, on: bool, name: &str, x: HirNodeId) -> Result<HirNodeId> {
    if !on {
        return Ok(x);
    }
    let input = format!("dropout.{name}");
    let Ok(mask) = emit.flow_input(&input) else {
        return Ok(x); // p = 0 for this site
    };
    let mask = mask.hir_id();
    Ok(HirMut::new(emit.hir()).mul(x, mask))
}

/// Whether the builder reads checkpoint tensor `name` (of rank `rank`)
/// transposed (`[in, out]` for a `[out, in]` linear weight). A trained
/// graph's parameters are written back the other way.
pub fn transposed_on_load(name: &str, rank: usize) -> bool {
    rank == 2 && !name.ends_with("embeddings.weight")
}

/// The RTD head's LayerNorm epsilon: `nn.LayerNorm`'s default. The
/// checkpoint's code is not published; its config's `layer_norm_eps`
/// (1e-7) changes the logits by under 1e-5.
const RTD_LN_EPS: f32 = 1e-5;

/// How the attention itself (after the position bias is built) is emitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Attention {
    /// One fused `Op::Attention` with the bias as an additive mask.
    #[default]
    Fused,
    /// `softmax(q·kᵀ + bias) · v` as two batched matmuls and a softmax.
    Explicit,
}

impl Attention {
    /// `fused` / `explicit`.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "fused" => Some(Self::Fused),
            "explicit" => Some(Self::Explicit),
            _ => None,
        }
    }

    /// The faster form on `device` for a `seq`-token graph, as measured on
    /// EdgeCoder (crate README). CUDA: fused at every length, now that
    /// rlx-cuda runs it on Tensor-Core kernels (split f16 hi + lo operands
    /// below batch · heads · tokens = 12288, f16 above), all faster than
    /// explicit (1024 tokens: 18.5 → 16.8 ms; 2048: 64.2 → 55.7 ms). Metal:
    /// explicit from 1024 tokens (1024: 138 → 66 ms, 2048: 3–3.6×). Below that
    /// the A/B was inconclusive on a loaded machine, so it stays fused. CPU,
    /// MLX (a tie) and wgpu: fused.
    pub fn for_device(device: rlx_runtime::Device, seq: usize) -> Self {
        match device {
            rlx_runtime::Device::Metal if seq >= 1024 => Self::Explicit,
            _ => Self::Fused,
        }
    }
}

/// How the `[L, S, 2S − 1]` position products become `[L, S, S]` (the
/// diagonal skew in the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Skew {
    /// Reshape and two `Narrow`s; p2c then needs a `Transpose`.
    #[default]
    Reshape,
    /// One `Gather` per term from a constant `[S, S]` table of flat offsets
    /// (shared by every head and sequence), p2c's transpose folded into its
    /// table: one pass over each product instead of three. The offsets are
    /// f32, so this needs `S · (2S − 1) < 2²⁴` (`S` ≤ 2896); longer graphs
    /// use [`Skew::Reshape`].
    Gather,
}

impl Skew {
    /// `reshape` / `gather`.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "reshape" => Some(Self::Reshape),
            "gather" => Some(Self::Gather),
            _ => None,
        }
    }

    /// The faster form on `device`, as measured on EdgeCoder (crate README).
    pub fn for_device(device: rlx_runtime::Device) -> Self {
        match device {
            rlx_runtime::Device::Cuda => Self::Gather,
            _ => Self::Reshape,
        }
    }

    /// The form a `seq`-token graph actually uses.
    fn at(self, seq: usize) -> Self {
        match self {
            Self::Gather if seq * (2 * seq - 1) < 1 << 24 => Self::Gather,
            _ => Self::Reshape,
        }
    }
}

/// Tensor names under the checkpoint's prefix: `""` for a bare `DebertaV2Model`,
/// `"deberta."` for a task / pre-training checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DebertaKeys {
    pub prefix: String,
}

impl DebertaKeys {
    const PROBE: &'static str = "embeddings.word_embeddings.weight";

    /// The prefix under which `has` finds the token table.
    pub fn detect(has: impl Fn(&str) -> bool) -> Result<Self> {
        for prefix in ["", "deberta."] {
            if has(&format!("{prefix}{}", Self::PROBE)) {
                return Ok(Self {
                    prefix: prefix.to_string(),
                });
            }
        }
        Err(anyhow!(
            "deberta: no `{}` (bare or under `deberta.`) in the checkpoint",
            Self::PROBE
        ))
    }

    pub fn key(&self, suffix: &str) -> String {
        format!("{}{suffix}", self.prefix)
    }

    pub fn word_embeddings(&self) -> String {
        self.key(Self::PROBE)
    }

    pub fn layer(&self, i: usize, suffix: &str) -> String {
        format!("{}encoder.layer.{i}.{suffix}", self.prefix)
    }

    /// Every tensor the encoder reads, with its shape, for `cfg`. The token,
    /// position and token-type tables are gathered on the host and included;
    /// everything else is a graph parameter.
    pub fn tensors(&self, cfg: &DebertaConfig) -> Vec<(String, Vec<usize>)> {
        let (h, e, f) = (cfg.hidden_size, cfg.embedding_size, cfg.intermediate_size);
        let all = cfg.num_attention_heads * cfg.head_dim;
        let mut t = vec![(self.word_embeddings(), vec![cfg.vocab_size, e])];
        if cfg.position_biased_input {
            t.push((
                self.key("embeddings.position_embeddings.weight"),
                vec![cfg.max_position_embeddings, e],
            ));
        }
        if cfg.type_vocab_size > 0 {
            t.push((
                self.key("embeddings.token_type_embeddings.weight"),
                vec![cfg.type_vocab_size, e],
            ));
        }
        if e != h {
            t.push((self.key("embeddings.embed_proj.weight"), vec![h, e]));
        }
        t.push((self.key("embeddings.LayerNorm.weight"), vec![h]));
        t.push((self.key("embeddings.LayerNorm.bias"), vec![h]));
        if cfg.relative_attention {
            t.push((
                self.key("encoder.rel_embeddings.weight"),
                vec![2 * cfg.att_span(), h],
            ));
            if cfg.norm_rel_ebd {
                t.push((self.key("encoder.LayerNorm.weight"), vec![h]));
                t.push((self.key("encoder.LayerNorm.bias"), vec![h]));
            }
        }
        let linear = |t: &mut Vec<_>, name: String, out: usize, inp: usize| {
            t.push((format!("{name}.weight"), vec![out, inp]));
            t.push((format!("{name}.bias"), vec![out]));
        };
        if let Some(conv) = cfg.conv {
            t.push((
                self.key("encoder.conv.conv.weight"),
                vec![h, h / conv.groups, conv.kernel],
            ));
            t.push((self.key("encoder.conv.conv.bias"), vec![h]));
            t.push((self.key("encoder.conv.LayerNorm.weight"), vec![h]));
            t.push((self.key("encoder.conv.LayerNorm.bias"), vec![h]));
        }
        for i in 0..cfg.num_hidden_layers {
            let attn = |p: &str| self.layer(i, &format!("attention.self.{p}"));
            match cfg.version {
                Version::V2 => {
                    for p in ["query_proj", "key_proj", "value_proj"] {
                        linear(&mut t, attn(p), all, h);
                    }
                    if cfg.relative_attention && !cfg.share_att_key {
                        if cfg.c2p {
                            linear(&mut t, attn("pos_key_proj"), all, h);
                        }
                        if cfg.p2c {
                            linear(&mut t, attn("pos_query_proj"), all, h);
                        }
                    }
                }
                Version::V1 => {
                    t.push((attn("in_proj.weight"), vec![3 * all, h]));
                    t.push((attn("q_bias"), vec![all]));
                    t.push((attn("v_bias"), vec![all]));
                    if cfg.relative_attention && cfg.c2p {
                        t.push((attn("pos_proj.weight"), vec![all, h]));
                    }
                    if cfg.relative_attention && cfg.p2c {
                        linear(&mut t, attn("pos_q_proj"), all, h);
                    }
                    if cfg.talking_head {
                        let nh = cfg.num_attention_heads;
                        t.push((attn("head_logits_proj.weight"), vec![nh, nh]));
                        t.push((attn("head_weights_proj.weight"), vec![nh, nh]));
                    }
                }
            }
            linear(&mut t, self.layer(i, "attention.output.dense"), h, all);
            t.push((self.layer(i, "attention.output.LayerNorm.weight"), vec![h]));
            t.push((self.layer(i, "attention.output.LayerNorm.bias"), vec![h]));
            linear(&mut t, self.layer(i, "intermediate.dense"), f, h);
            linear(&mut t, self.layer(i, "output.dense"), h, f);
            t.push((self.layer(i, "output.LayerNorm.weight"), vec![h]));
            t.push((self.layer(i, "output.LayerNorm.bias"), vec![h]));
        }
        t
    }
}

/// The encoder for one sequence of `seq` tokens: [`INPUT_EMBEDS`] (token rows,
/// plus position / token-type rows when the config has them, summed on the
/// host), [`INPUT_KEY_BIAS`], [`INPUT_C2P_ROWS`] and [`INPUT_P2C_ROWS`] in;
/// `hidden_states` `[1, seq, hidden]` out.
pub fn build_encoder(
    cfg: &DebertaConfig,
    keys: &DebertaKeys,
    weights: &mut dyn WeightSource,
    seq: usize,
) -> Result<BuiltModel> {
    build_encoder_with(cfg, keys, weights, 1, seq, Attention::Fused, Skew::Reshape)
}

/// [`build_encoder`] for `batch` sequences padded to `seq` tokens, with the
/// attention emitted as `attention` and the position products skewed as
/// `skew`. [`INPUT_EMBEDS`] is `[batch, seq, E]` and
/// [`INPUT_KEY_BIAS`] `[batch, 1, 1, seq]` (each sequence its own padding);
/// the relative rows are shared, since every sequence has the same positions.
pub fn build_encoder_with(
    cfg: &DebertaConfig,
    keys: &DebertaKeys,
    weights: &mut dyn WeightSource,
    batch: usize,
    seq: usize,
    attention: Attention,
    skew: Skew,
) -> Result<BuiltModel> {
    let b = Build {
        batch,
        seq,
        attention,
        skew,
        ..Build::new(seq)
    };
    build(cfg, keys, weights, &b)
}

/// The graph `b` describes: the inputs of [`build_encoder_with`], and its
/// head's output ([`Head::output`]).
pub fn build(
    cfg: &DebertaConfig,
    keys: &DebertaKeys,
    weights: &mut dyn WeightSource,
    b: &Build,
) -> Result<BuiltModel> {
    let f = DType::F32;
    let Build {
        batch, seq, head, ..
    } = *b;
    // Talking heads mix the heads between the score matmul and the softmax,
    // which only the explicit form has.
    let attention = if cfg.talking_head || b.dropout {
        Attention::Explicit
    } else {
        b.attention
    };
    let drop = b.dropout;
    let skew = b.skew.at(seq);
    let rel = cfg.has_position_terms().then(|| RelIndex::new(cfg, seq));
    let mut flow = ModelFlow::new("deberta")
        .with_profile(CompileProfile::encoder())
        .input(
            INPUT_EMBEDS,
            Shape::new(&[batch, seq, cfg.embedding_size], f),
        )
        .input(INPUT_KEY_BIAS, Shape::new(&[batch, 1, 1, seq], f));
    if rel.is_some() {
        flow = flow
            .input(INPUT_C2P_ROWS, Shape::new(&[2 * seq - 1], f))
            .input(INPUT_P2C_ROWS, Shape::new(&[2 * seq - 1], f));
    }
    for site in dropout_sites(cfg, b) {
        flow = flow.input(site.input(), Shape::new(&site.shape, f));
    }
    if let Some(rows) = b.mlm_rows {
        flow = flow.input(INPUT_MLM_ROWS, Shape::new(&[rows], f));
    }
    let mlm_rows = b.mlm_rows;

    let hs = Shape::new(&[batch, seq, cfg.hidden_size], f);
    {
        let (cfg, keys, hs, rel) = (cfg.clone(), keys.clone(), hs.clone(), rel.clone());
        flow = flow.plugin_named("embeddings", move |emit, _| {
            let mut x = emit.flow_input(INPUT_EMBEDS)?.hir_id();
            if cfg.embedding_size != cfg.hidden_size {
                let w = emit.load_param(&keys.key("embeddings.embed_proj.weight"), true)?;
                x = HirMut::new(emit.hir()).mm(x, w);
            }
            let x = layer_norm(
                emit,
                &keys.key("embeddings.LayerNorm"),
                x,
                cfg.layer_norm_eps,
            )?;
            if let Some(rel) = &rel {
                emit_rel_table(emit, &cfg, &keys, rel)?;
                if skew == Skew::Gather {
                    emit_skew_tables(emit, seq);
                }
            }
            let x = dropout(emit, drop, "embeddings", x)?;
            Ok(Some(emit.wrap(x, hs.clone())))
        });
    }
    for i in 0..cfg.num_hidden_layers {
        let (cfg, keys, hs) = (cfg.clone(), keys.clone(), hs.clone());
        let rel = rel.is_some();
        flow = flow.plugin_named(format!("layer{i}"), move |emit, prev| {
            let x = prev
                .ok_or_else(|| anyhow!("deberta layer{i} needs a hidden input"))?
                .hir_id();
            let dims = Dims { batch, seq };
            let form = Form {
                attention,
                skew,
                dropout: drop,
            };
            let mut out = emit_layer(emit, &cfg, &keys, i, x, dims, rel, form)?;
            if i == 0
                && let Some(conv) = cfg.conv
            {
                out = emit_conv(emit, &cfg, &keys, conv, x, out, dims, drop)?;
            }
            Ok(Some(emit.wrap(out, hs.clone())))
        });
    }
    if head != Head::None {
        let (cfg, keys) = (cfg.clone(), keys.clone());
        let out = match head {
            Head::SequenceClassification { labels } => Shape::new(&[batch, labels], f),
            Head::TokenClassification { labels } => Shape::new(&[batch, seq, labels], f),
            Head::ReplacedTokenDetection => Shape::new(&[batch, seq], f),
            Head::QuestionAnswering { labels } => Shape::new(&[batch, seq, labels], f),
            Head::MultipleChoice => Shape::new(&[batch], f),
            Head::MaskedLm { .. } => match mlm_rows {
                Some(rows) => Shape::new(&[rows, cfg.vocab_size], f),
                None => Shape::new(&[batch, seq, cfg.vocab_size], f),
            },
            Head::None => unreachable!("no head"),
        };
        flow = flow.plugin_named("head", move |emit, prev| {
            let x = prev
                .ok_or_else(|| anyhow!("deberta head needs a hidden input"))?
                .hir_id();
            let dims = Dims { batch, seq };
            let y = emit_head(emit, &cfg, &keys, head, x, dims, drop, mlm_rows)?;
            Ok(Some(emit.wrap(y, out.clone())))
        });
    }
    flow.output(head.output()).build(weights)
}

/// Named handle the layers share, set by [`emit_rel_table`].
const REL_TABLE: &str = "deberta.rel_table";

/// The normalized relative-table rows the sequence reaches.
fn emit_rel_table(
    emit: &mut Emit<'_>,
    cfg: &DebertaConfig,
    keys: &DebertaKeys,
    rel: &RelIndex,
) -> Result<()> {
    let table = emit.load_param(&keys.key("encoder.rel_embeddings.weight"), false)?;
    let rows = HirMut::new(emit.hir()).narrow_(table, 0, rel.lo, rel.rows);
    let rows = if cfg.norm_rel_ebd {
        layer_norm(
            emit,
            &keys.key("encoder.LayerNorm"),
            rows,
            cfg.layer_norm_eps,
        )?
    } else {
        rows
    };
    emit.set_named(REL_TABLE, rows);
    Ok(())
}

/// Named handles of the [`Skew::Gather`] offset tables.
const SKEW_C2P: &str = "deberta.skew_c2p";
const SKEW_P2C: &str = "deberta.skew_p2c";

/// The two `[S, S]` [`Skew::Gather`] tables, as constant parameters.
fn emit_skew_tables(emit: &mut Emit<'_>, seq: usize) {
    let (c2p, p2c) = skew_offsets(seq);
    let shape = Shape::new(&[seq, seq], DType::F32);
    for (name, data) in [(SKEW_C2P, c2p), (SKEW_P2C, p2c)] {
        let id = emit.synth_param(name, data, shape.clone());
        emit.set_named(name, id);
    }
}

/// Offsets into one flattened `[S, 2S − 1]` product: of [`skew`]'s output
/// (`c2p`) and of its transpose (`p2c`).
fn skew_offsets(s: usize) -> (Vec<f32>, Vec<f32>) {
    let w = 2 * s - 1;
    let mut c2p = Vec::with_capacity(s * s);
    let mut p2c = Vec::with_capacity(s * s);
    for i in 0..s {
        for j in 0..s {
            c2p.push((i * w + s - 1 - i + j) as f32);
            p2c.push((j * w + s - 1 - j + i) as f32);
        }
    }
    (c2p, p2c)
}

/// [`skew`] (or its transpose, by `table`) as one `Gather` over each block's
/// flattened product.
fn skew_gather(
    emit: &mut Emit<'_>,
    x: HirNodeId,
    lead: usize,
    s: usize,
    table: &str,
) -> Result<HirNodeId> {
    let idx = emit.named(table)?;
    let mut gb = HirMut::new(emit.hir());
    let flat = gb.reshape_(x, vec![lead as i64, (s * (2 * s - 1)) as i64]);
    Ok(gb.gather_(flat, idx, 1))
}

/// Batch and padded length of one compiled graph.
#[derive(Debug, Clone, Copy)]
struct Dims {
    batch: usize,
    seq: usize,
}

/// How a block is emitted.
#[derive(Debug, Clone, Copy)]
struct Form {
    attention: Attention,
    skew: Skew,
    dropout: bool,
}

#[allow(clippy::too_many_arguments)]
fn emit_layer(
    emit: &mut Emit<'_>,
    cfg: &DebertaConfig,
    keys: &DebertaKeys,
    i: usize,
    x: HirNodeId,
    dims: Dims,
    rel: bool,
    form: Form,
) -> Result<HirNodeId> {
    let Form {
        attention,
        skew,
        dropout: drop,
    } = form;
    let (nh, d) = (cfg.num_attention_heads, cfg.head_dim);
    let all = nh * d;
    let Dims { batch, seq } = dims;
    // Batch and heads fold into one leading axis for every batched product.
    let lead = batch * nh;
    let (b, h, s) = (batch as i64, nh as i64, seq as i64);
    let attn_key = |p: &str| keys.layer(i, &format!("attention.self.{p}"));
    let (q, k, v) = match cfg.version {
        Version::V2 => (
            linear(emit, &attn_key("query_proj"), x)?,
            linear(emit, &attn_key("key_proj"), x)?,
            linear(emit, &attn_key("value_proj"), x)?,
        ),
        Version::V1 => {
            // One `[H, 3·H·d]` product, head-major: head `h` holds its q, k
            // and v in columns `[h·3d, (h + 1)·3d)` (the reference splits
            // `transpose_for_scores(qp)` into thirds).
            let w = emit.load_param(&attn_key("in_proj.weight"), true)?;
            let qb = emit.load_param(&attn_key("q_bias"), false)?;
            let vb = emit.load_param(&attn_key("v_bias"), false)?;
            let mut gb = HirMut::new(emit.hir());
            let y = gb.mm(x, w);
            let y = gb.reshape_(y, vec![b, s, h, 3, d as i64]);
            let mut part = |j: usize| {
                let t = gb.narrow_(y, 3, j, 1);
                gb.reshape_(t, vec![b, s, all as i64])
            };
            let (q, k, v) = (part(0), part(1), part(2));
            (gb.add(q, qb), k, gb.add(v, vb))
        }
    };
    let inv_scale = 1.0 / ((d * cfg.scale_factor) as f32).sqrt();
    let key_bias = emit.flow_input(INPUT_KEY_BIAS)?.hir_id();

    // The relative-position scores `[B, H, S, S]`, apart from the key mask.
    let position = match rel {
        true => {
            let mut table = emit.named(REL_TABLE)?;
            if drop && let Ok(mask) = emit.flow_input(&format!("dropout.layer{i}.rel")) {
                // The reference drops out the whole table; these are its rows
                // the sequence reaches.
                let index = RelIndex::new(cfg, seq);
                let mask = mask.hir_id();
                let mut gb = HirMut::new(emit.hir());
                let rows = gb.narrow_(mask, 0, index.lo, index.rows);
                table = gb.mul(table, rows);
            }
            // (prefix, has a bias) of the c2p key and p2c query projections.
            let (pk_key, pq_key) = match cfg.version {
                Version::V1 => (
                    (attn_key("pos_proj"), false),
                    (attn_key("pos_q_proj"), true),
                ),
                Version::V2 if cfg.share_att_key => {
                    ((attn_key("key_proj"), true), (attn_key("query_proj"), true))
                }
                Version::V2 => (
                    (attn_key("pos_key_proj"), true),
                    (attn_key("pos_query_proj"), true),
                ),
            };
            // The 1/√(3d) scale goes on the [2S − 1, H·d] gathered rows, not on
            // the [H, S, S] sum: one pass over the small tensor instead of the big one.
            let scale = emit.synth_param(
                &format!("deberta.layer{i}.pos_scale"),
                vec![inv_scale],
                Shape::new(&[1], DType::F32),
            );
            let mut terms = Vec::new();
            if cfg.c2p {
                let pk = linear_with(emit, &pk_key.0, pk_key.1, table)?;
                let order = emit.flow_input(INPUT_C2P_ROWS)?.hir_id();
                let mut gb = HirMut::new(emit.hir());
                let qh = heads_first(&mut gb, q, dims, nh, d);
                let pk = gb.gather_(pk, order, 0);
                let pk = gb.mul(pk, scale);
                let pk = positions_last(&mut gb, pk, dims, nh, d);
                let scores = gb.mm(qh, pk);
                terms.push(match skew {
                    Skew::Reshape => self::skew(&mut gb, scores, lead, seq),
                    Skew::Gather => skew_gather(emit, scores, lead, seq, SKEW_C2P)?,
                });
            }
            if cfg.p2c {
                let pq = linear_with(emit, &pq_key.0, pq_key.1, table)?;
                let order = emit.flow_input(INPUT_P2C_ROWS)?.hir_id();
                let mut gb = HirMut::new(emit.hir());
                let kh = heads_first(&mut gb, k, dims, nh, d);
                let pq = gb.gather_(pq, order, 0);
                let pq = gb.mul(pq, scale);
                let pq = positions_last(&mut gb, pq, dims, nh, d);
                let scores = gb.mm(kh, pq);
                terms.push(match skew {
                    Skew::Reshape => {
                        let g = self::skew(&mut gb, scores, lead, seq);
                        gb.transpose_(g, vec![0, 2, 1])
                    }
                    Skew::Gather => skew_gather(emit, scores, lead, seq, SKEW_P2C)?,
                });
            }
            let mut gb = HirMut::new(emit.hir());
            let mut sum = terms[0];
            for &t in &terms[1..] {
                sum = gb.add(sum, t);
            }
            Some(gb.reshape_(sum, vec![b, h, s, s]))
        }
        false => None,
    };
    let bias = {
        let mut gb = HirMut::new(emit.hir());
        match position {
            Some(p) => gb.add(p, key_bias),
            None => gb.expand_(key_bias, vec![b, h, s, s]),
        }
    };

    let ctx = match attention {
        Attention::Fused => emit.hir().mir(
            Op::Attention {
                num_heads: nh,
                head_dim: d,
                v_head_dim: None,
                mask_kind: MaskKind::Bias,
                score_scale: Some(inv_scale),
                attn_logit_softcap: None,
            },
            vec![q, k, v, bias],
            Shape::new(&[batch, seq, all], DType::F32),
        ),
        Attention::Explicit => {
            let scale = emit.synth_param(
                &format!("deberta.layer{i}.qk_scale"),
                vec![inv_scale],
                Shape::new(&[1], DType::F32),
            );
            let mixers = if cfg.talking_head {
                let attn = |p: &str| keys.layer(i, &format!("attention.self.{p}.weight"));
                Some((
                    emit.load_param(&attn("head_logits_proj"), true)?,
                    emit.load_param(&attn("head_weights_proj"), true)?,
                ))
            } else {
                None
            };
            let attn_drop = drop
                .then(|| emit.flow_input(&format!("dropout.layer{i}.attention")).ok())
                .flatten()
                .map(|m| m.hir_id());
            let mut gb = HirMut::new(emit.hir());
            // The scale on q ([B, S, H·d]) rather than on the scores.
            let qs = gb.mul(q, scale);
            let qh = heads_first(&mut gb, qs, dims, nh, d);
            let kh = heads_first(&mut gb, k, dims, nh, d);
            let kt = gb.transpose_(kh, vec![0, 2, 1]);
            let scores = gb.mm(qh, kt);
            let probs = match mixers {
                None => {
                    let bias = gb.reshape_(bias, vec![lead as i64, s, s]);
                    let scores = gb.add(scores, bias);
                    let probs = gb.sm(scores, -1);
                    match attn_drop {
                        Some(m) => gb.mul(probs, m),
                        None => probs,
                    }
                }
                Some((logits_w, weights_w)) => {
                    // Mix the heads' scores (with their position terms), mask
                    // the keys, softmax, mix the probabilities.
                    let scores = match position {
                        Some(p) => {
                            let p = gb.reshape_(p, vec![lead as i64, s, s]);
                            gb.add(scores, p)
                        }
                        None => scores,
                    };
                    let scores = mix_heads(&mut gb, scores, logits_w, dims, nh);
                    let scores = gb.reshape_(scores, vec![b, h, s, s]);
                    let scores = gb.add(scores, key_bias);
                    let scores = gb.reshape_(scores, vec![lead as i64, s, s]);
                    let probs = gb.sm(scores, -1);
                    let probs = match attn_drop {
                        Some(m) => gb.mul(probs, m),
                        None => probs,
                    };
                    mix_heads(&mut gb, probs, weights_w, dims, nh)
                }
            };
            let vh = heads_first(&mut gb, v, dims, nh, d);
            let ctx = gb.mm(probs, vh);
            let ctx = gb.reshape_(ctx, vec![b, h, s, d as i64]);
            let ctx = gb.transpose_(ctx, vec![0, 2, 1, 3]);
            gb.reshape_(ctx, vec![b, s, all as i64])
        }
    };
    let o = linear(emit, &keys.layer(i, "attention.output.dense"), ctx)?;
    let o = dropout(emit, drop, &format!("layer{i}.attention_output"), o)?;
    let h1 = HirMut::new(emit.hir()).add(o, x);
    let h1 = layer_norm(
        emit,
        &keys.layer(i, "attention.output.LayerNorm"),
        h1,
        cfg.layer_norm_eps,
    )?;
    let up = linear(emit, &keys.layer(i, "intermediate.dense"), h1)?;
    let act = activation(emit, up, cfg.hidden_act);
    let down = linear(emit, &keys.layer(i, "output.dense"), act)?;
    let down = dropout(emit, drop, &format!("layer{i}.output"), down)?;
    let h2 = HirMut::new(emit.hir()).add(down, h1);
    layer_norm(
        emit,
        &keys.layer(i, "output.LayerNorm"),
        h2,
        cfg.layer_norm_eps,
    )
}

/// The conv layer after block 0 (`ConvLayer`): a same-length conv over the
/// embeddings `emb` (padding rows zeroed, as the reference's embeddings are),
/// padding rows of its output zeroed, `act`, added to the block's output
/// `residual`, `encoder.conv.LayerNorm`, padding rows zeroed again. The conv
/// is one matmul over the `kernel` shifted copies of the zero-padded input.
#[allow(clippy::too_many_arguments)]
fn emit_conv(
    emit: &mut Emit<'_>,
    cfg: &DebertaConfig,
    keys: &DebertaKeys,
    conv: crate::config::ConvConfig,
    emb: HirNodeId,
    residual: HirNodeId,
    dims: Dims,
    drop: bool,
) -> Result<HirNodeId> {
    let crate::config::ConvConfig {
        kernel,
        groups,
        act,
    } = conv;
    let (h, p) = (cfg.hidden_size as i64, (kernel - 1) / 2);
    let mask = row_mask(emit, dims)?;
    // `[out, in, k]`, read as stored.
    let w = emit.load_param(&keys.key("encoder.conv.conv.weight"), false)?;
    let bias = emit.load_param(&keys.key("encoder.conv.conv.bias"), false)?;
    let mut gb = HirMut::new(emit.hir());
    let x = gb.mul(emb, mask);
    let x = gb.pad_(x, vec![[0, 0], [p, p], [0, 0]], PadMode::Constant(0.0));
    // Per group: its `c` input channels' `k` shifted copies `[B, S, k·c]`,
    // tap-major, against its `c` output rows of the weight as `[k·c, c]`.
    let c = h as usize / groups;
    let outs = (0..groups)
        .map(|gi| {
            let xg = gb.narrow_(x, 2, gi * c, c);
            let taps = (0..kernel)
                .map(|t| gb.narrow_(xg, 1, t, dims.seq))
                .collect();
            let xg = gb.concat_(taps, 2);
            let wg = gb.narrow_(w, 0, gi * c, c);
            let wg = gb.transpose_(wg, vec![0, 2, 1]);
            let wg = gb.reshape_(wg, vec![c as i64, (kernel * c) as i64]);
            let wg = gb.transpose_(wg, vec![1, 0]);
            gb.mm(xg, wg)
        })
        .collect::<Vec<_>>();
    let y = if groups == 1 {
        outs[0]
    } else {
        gb.concat_(outs, 2)
    };
    let y = gb.add(y, bias);
    let y = gb.mul(y, mask);
    let y = dropout(emit, drop, "conv", y)?;
    let y = activation(emit, y, act);
    let z = HirMut::new(emit.hir()).add(residual, y);
    let z = layer_norm(
        emit,
        &keys.key("encoder.conv.LayerNorm"),
        z,
        cfg.layer_norm_eps,
    )?;
    Ok(HirMut::new(emit.hir()).mul(z, mask))
}

/// `head` on the encoder's last hidden state `x`. Head tensors sit at the
/// checkpoint's top level (`pooler.*`, `classifier.*`, `rtd_head.*`).
fn emit_head(
    emit: &mut Emit<'_>,
    cfg: &DebertaConfig,
    keys: &DebertaKeys,
    head: Head,
    x: HirNodeId,
    dims: Dims,
    drop: bool,
    mlm_rows: Option<usize>,
) -> Result<HirNodeId> {
    let (b, s) = (dims.batch as i64, dims.seq as i64);
    match head {
        Head::None => Ok(x),
        Head::SequenceClassification { .. } | Head::MultipleChoice => {
            // `ContextPooler`: the first token, its dropout, dense,
            // activation; the classifier's dropout, the classifier.
            let mut gb = HirMut::new(emit.hir());
            let first = gb.narrow_(x, 1, 0, 1);
            let first = gb.reshape_(first, vec![b, cfg.hidden_size as i64]);
            let first = dropout(emit, drop, "pooler", first)?;
            let pooled = linear(emit, "pooler.dense", first)?;
            let pooled = activation(emit, pooled, cfg.pooler_hidden_act);
            let pooled = dropout(emit, drop, "classifier", pooled)?;
            let y = linear(emit, "classifier", pooled)?;
            Ok(match head {
                Head::MultipleChoice => HirMut::new(emit.hir()).reshape_(y, vec![b]),
                _ => y,
            })
        }
        Head::TokenClassification { .. } => {
            let x = dropout(emit, drop, "classifier", x)?;
            linear(emit, "classifier", x)
        }
        Head::QuestionAnswering { .. } => linear(emit, "qa_outputs", x),
        Head::MaskedLm { legacy } => {
            let (prefix, bias) = if legacy {
                ("cls.predictions.transform", "cls.predictions.bias")
            } else {
                ("lm_predictions.lm_head", "lm_predictions.lm_head.bias")
            };
            // Only the asked-for rows of the `B·S` tokens, when given.
            let x = match mlm_rows {
                Some(_) => {
                    let rows = emit.flow_input(INPUT_MLM_ROWS)?.hir_id();
                    let mut gb = HirMut::new(emit.hir());
                    let flat = gb.reshape_(x, vec![b * s, cfg.hidden_size as i64]);
                    gb.gather_(flat, rows, 0)
                }
                None => x,
            };
            let y = linear(emit, &format!("{prefix}.dense"), x)?;
            let y = activation(emit, y, cfg.hidden_act);
            let y = layer_norm(emit, &format!("{prefix}.LayerNorm"), y, cfg.layer_norm_eps)?;
            // The word table as stored (`[vocab, E]`), the same param a
            // training graph gathers from, so the tie holds there too.
            let table = emit.load_param(&keys.word_embeddings(), false)?;
            let bias = emit.load_param(bias, false)?;
            let mut gb = HirMut::new(emit.hir());
            let t = gb.transpose_(table, vec![1, 0]);
            let y = gb.mm(y, t);
            Ok(gb.add(y, bias))
        }
        Head::ReplacedTokenDetection => {
            let y = layer_norm(emit, "rtd_head.layer_norm", x, RTD_LN_EPS)?;
            let y = linear(emit, "rtd_head.dense", y)?;
            let y = activation(emit, y, Act::Gelu);
            let y = linear(emit, "rtd_head.classifier", y)?;
            Ok(HirMut::new(emit.hir()).reshape_(y, vec![b, s]))
        }
    }
}

/// `x [B·H, S, S]` with the heads mixed by a bias-free `[H, H]` linear read
/// transposed (`w = Wᵀ`): `y[b, h'] = Σ_h W[h', h] · x[b, h]`.
fn mix_heads(gb: &mut HirMut<'_>, x: HirNodeId, w: HirNodeId, dims: Dims, h: usize) -> HirNodeId {
    let (b, s, h) = (dims.batch as i64, dims.seq as i64, h as i64);
    let x = gb.reshape_(x, vec![b, h, s * s]);
    let x = gb.transpose_(x, vec![0, 2, 1]);
    let x = gb.mm(x, w);
    let x = gb.transpose_(x, vec![0, 2, 1]);
    gb.reshape_(x, vec![b * h, s, s])
}

/// `[B, S, H·d]` → `[B·H, S, d]`.
fn heads_first(gb: &mut HirMut<'_>, x: HirNodeId, dims: Dims, h: usize, d: usize) -> HirNodeId {
    let (b, s) = (dims.batch as i64, dims.seq as i64);
    let x = gb.reshape_(x, vec![b, s, h as i64, d as i64]);
    let x = gb.transpose_(x, vec![0, 2, 1, 3]);
    gb.reshape_(x, vec![b * h as i64, s, d as i64])
}

/// Projected table rows `[2S − 1, H·d]` → `[B·H, d, 2S − 1]`, the right
/// operand of `[B·H, S, d] · [B·H, d, 2S − 1]`. The rows are the same for
/// every sequence; with `B > 1` they are expanded across the batch.
fn positions_last(gb: &mut HirMut<'_>, x: HirNodeId, dims: Dims, h: usize, d: usize) -> HirNodeId {
    let r = (2 * dims.seq - 1) as i64;
    let (hi, di) = (h as i64, d as i64);
    let x = gb.reshape_(x, vec![r, hi, di]);
    let x = gb.transpose_(x, vec![1, 2, 0]);
    if dims.batch == 1 {
        return x;
    }
    let b = dims.batch as i64;
    let x = gb.reshape_(x, vec![1, hi, di, r]);
    let x = gb.expand_(x, vec![b, hi, di, r]);
    gb.reshape_(x, vec![b * hi, di, r])
}

/// `x [L, S, 2S − 1]` with `x[l, i, m]` at distance `S−1−m` → `[L, S, S]`,
/// `y[l, i, j] = x[l, i, S−1−i+j]`: drop `S − 1` leading elements of each
/// block's flattened rows and re-read them with row stride `2S − 2`.
fn skew(gb: &mut HirMut<'_>, x: HirNodeId, lead: usize, s: usize) -> HirNodeId {
    if s == 1 {
        return x;
    }
    let w = 2 * s - 1;
    let (hi, si) = (lead as i64, s as i64);
    let flat = gb.reshape_(x, vec![hi, (s * w) as i64]);
    let flat = gb.narrow_(flat, 1, s - 1, s * (w - 1));
    let rows = gb.reshape_(flat, vec![hi, si, (w - 1) as i64]);
    gb.narrow_(rows, 2, 0, s)
}

fn linear(emit: &mut Emit<'_>, prefix: &str, x: HirNodeId) -> Result<HirNodeId> {
    linear_with(emit, prefix, true, x)
}

/// `x · Wᵀ (+ b)` for the `[out, in]` weight `{prefix}.weight`.
fn linear_with(emit: &mut Emit<'_>, prefix: &str, bias: bool, x: HirNodeId) -> Result<HirNodeId> {
    let w = emit.load_param(&format!("{prefix}.weight"), true)?;
    let b = bias
        .then(|| emit.load_param(&format!("{prefix}.bias"), false))
        .transpose()?;
    let mut gb = HirMut::new(emit.hir());
    let y = gb.mm(x, w);
    Ok(match b {
        Some(b) => gb.add(y, b),
        None => y,
    })
}

/// A scalar constant the graph reuses, by name.
fn scalar(emit: &mut Emit<'_>, name: &str, value: f32) -> HirNodeId {
    if let Ok(id) = emit.named(name) {
        return id;
    }
    let id = emit.synth_param(name, vec![value], Shape::new(&[1], DType::F32));
    emit.set_named(name, id);
    id
}

/// `a(x)` for a Hugging Face activation.
fn activation(emit: &mut Emit<'_>, x: HirNodeId, a: Act) -> HirNodeId {
    let shape = HirMut::new(emit.hir()).shape(x).clone();
    let one = |emit: &mut Emit<'_>, op: Activation, x: HirNodeId| {
        HirMut::new(emit.hir()).activation(op, x, shape.clone())
    };
    match a {
        Act::Gelu => one(emit, Activation::Gelu, x),
        Act::GeluTanh => one(emit, Activation::GeluApprox, x),
        Act::Relu => one(emit, Activation::Relu, x),
        Act::Silu => one(emit, Activation::Silu, x),
        Act::Tanh => one(emit, Activation::Tanh, x),
        Act::Sigmoid => one(emit, Activation::Sigmoid, x),
        Act::Linear => x,
        Act::QuickGelu => {
            let k = scalar(emit, "deberta.quick_gelu_k", 1.702);
            let kx = HirMut::new(emit.hir()).mul(x, k);
            let g = one(emit, Activation::Sigmoid, kx);
            HirMut::new(emit.hir()).mul(x, g)
        }
        Act::Mish => {
            let sp = one(emit, Activation::Softplus, x);
            let t = one(emit, Activation::Tanh, sp);
            HirMut::new(emit.hir()).mul(x, t)
        }
    }
}

/// `[B, S, 1]`: 1 for a real token, 0 for padding, from the key bias
/// (`0` / [`MASKED`]; `MASKED / MASKED` is exactly 1).
fn row_mask(emit: &mut Emit<'_>, dims: Dims) -> Result<HirNodeId> {
    let key_bias = emit.flow_input(INPUT_KEY_BIAS)?.hir_id();
    let masked = scalar(emit, "deberta.masked", MASKED);
    let one = scalar(emit, "deberta.one", 1.0);
    let mut gb = HirMut::new(emit.hir());
    let pad = gb.div(key_bias, masked);
    let keep = gb.sub(one, pad);
    Ok(gb.reshape_(keep, vec![dims.batch as i64, dims.seq as i64, 1]))
}

fn layer_norm(emit: &mut Emit<'_>, prefix: &str, x: HirNodeId, eps: f32) -> Result<HirNodeId> {
    let g = emit.load_param(&format!("{prefix}.weight"), false)?;
    let b = emit.load_param(&format!("{prefix}.bias"), false)?;
    Ok(HirMut::new(emit.hir()).ln(x, g, b, eps))
}

#[cfg(test)]
mod tests {
    use super::{Attention, Skew};
    use rlx_runtime::Device;

    #[test]
    fn skew_form_per_device_and_length() {
        assert_eq!(Skew::for_device(Device::Cuda), Skew::Gather);
        assert_eq!(Skew::for_device(Device::Cpu), Skew::Reshape);
        // f32 offsets are exact below 2²⁴: 2880 tokens fit, the next bucket does not.
        assert_eq!(Skew::Gather.at(2880), Skew::Gather);
        assert_eq!(Skew::Gather.at(2944), Skew::Reshape);
        assert_eq!(Skew::Reshape.at(16), Skew::Reshape);
    }

    #[test]
    fn skew_offsets_match_the_reshape_skew() {
        // y[i, j] = x[i, S−1−i+j] (c2p) and its transpose (p2c), on a 5 × 9 product.
        let s = 5;
        let (c2p, p2c) = super::skew_offsets(s);
        let w = 2 * s - 1;
        for i in 0..s {
            for j in 0..s {
                assert_eq!(c2p[i * s + j] as usize, i * w + s - 1 - i + j);
                assert_eq!(p2c[i * s + j], c2p[j * s + i]);
            }
        }
    }

    #[test]
    fn attention_form_per_device_and_length() {
        for s in [16, 128, 1024, 2048] {
            assert_eq!(Attention::for_device(Device::Cuda, s), Attention::Fused);
        }
        assert_eq!(Attention::for_device(Device::Metal, 960), Attention::Fused);
        assert_eq!(
            Attention::for_device(Device::Metal, 1024),
            Attention::Explicit
        );
        assert_eq!(Attention::for_device(Device::Cpu, 2048), Attention::Fused);
        assert_eq!(Attention::parse("explicit"), Some(Attention::Explicit));
        assert_eq!(Attention::parse("fast"), None);
    }
}
