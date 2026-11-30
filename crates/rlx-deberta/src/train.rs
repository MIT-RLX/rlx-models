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

//! Fine-tuning a DeBERTa / DeBERTa-v2 checkpoint (feature `train`) for
//! sequence classification, token classification, extractive question
//! answering, multiple choice or masked language modelling ([`Task`]).
//!
//! The graph is the encoder and the task's head ([`flow::build`] with
//! explicit attention and the reshape skew, which have backward passes
//! everywhere) plus the reference's loss: a softmax cross-entropy over the
//! labelled rows (classes, tokens, a question's choices, masked tokens; a
//! question-answering example's start and end, averaged), padding and
//! unlabelled rows (Hugging Face's `-100`) carrying none, the sum divided by
//! how many do. One difference: a question-answering span's softmax runs
//! over the real tokens only, where the reference's also covers its padding.
//! `rlx-tune` differentiates it and runs AdamW (decoupled weight decay, as
//! `torch`).
//!
//! Every checkpoint tensor the model reads trains, the token, position and
//! token-type tables included ([`TrainOptions::train_tables`]): the training
//! graph gathers their rows itself, where inference gathers them on the
//! host. The tables are most of a small encoder's parameters (32M of
//! EdgeCoder-Multilingual's 61M); freezing them saves their gradient and
//! Adam moments, 12 bytes a value. A masked-LM head's decoder is that token
//! table, tied, so it trains through both uses.
//!
//! Dropout ([`TrainOptions::dropout`], on by default) sits where the
//! reference's `nn.Dropout`s do, at the config's rates
//! ([`flow::dropout_sites`]). Each mask is drawn on the host by
//! [`dropout_mask`], a counter-based generator over (seed, step, site), so a
//! run is reproducible and an outside reference can draw the same masks.
//!
//! A checkpoint with no head for the task (a bare encoder, or another task's
//! head) gets a new one initialized as the reference does: weights normal
//! with `initializer_range` (0.02 by default) deviation, biases zero,
//! LayerNorm weights one. [`FineTune::save`] writes the reference's task
//! layout (`*ForSequenceClassification`, …; encoder under `deberta.`),
//! which `transformers` and [`crate::Deberta`] both load.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use rlx_core::flow_bridge::WeightLoaderSource;
use rlx_flow::WeightSource;
use rlx_ir::infer::GraphExt;
use rlx_ir::{DType, Graph, NodeId, Op, Shape};
use rlx_runtime::Device;
use rlx_tune::{DpConfig, ParamSlot, StepMetrics, Trainer};
use serde_json::{Value, json};

use crate::config::Version;
use crate::flow::{self, Attention, Build, DropoutSite, Head, Skew, transposed_on_load};
use crate::{Deberta, DebertaConfig, Encoded, MASKED, padded_len};

/// What to fine-tune for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Task {
    /// Label names by class id.
    SequenceClassification { labels: Vec<String> },
    /// Label names by class id.
    TokenClassification { labels: Vec<String> },
    /// Extractive QA: each example a (question, context) sequence and its
    /// answer's token span.
    QuestionAnswering,
    /// Each example `choices` (prompt, choice) sequences and the right one
    /// (v2 only: the reference has no v1 multiple-choice model).
    MultipleChoice { choices: usize },
    /// Masked-LM: each example a sequence with some tokens masked and, for
    /// those, the original token.
    MaskedLm,
}

impl Task {
    /// The classifier's labels (empty for the other tasks).
    pub fn labels(&self) -> &[String] {
        match self {
            Self::SequenceClassification { labels } | Self::TokenClassification { labels } => {
                labels
            }
            _ => &[],
        }
    }

    /// The head this task trains on `model`: a masked-LM task keeps the
    /// layout the checkpoint has (the reference's `legacy` one otherwise).
    fn head(&self, model: &Deberta) -> Head {
        let labels = self.labels().len();
        match self {
            Self::SequenceClassification { .. } => Head::SequenceClassification { labels },
            Self::TokenClassification { .. } => Head::TokenClassification { labels },
            Self::QuestionAnswering => Head::QuestionAnswering { labels: 2 },
            Self::MultipleChoice { .. } => Head::MultipleChoice,
            Self::MaskedLm => model.masked_lm().unwrap_or(Head::MaskedLm { legacy: true }),
        }
    }

    /// Sequences per example.
    fn sequences(&self) -> usize {
        match self {
            Self::MultipleChoice { choices } => *choices,
            _ => 1,
        }
    }

    /// `DebertaV2ForSequenceClassification` and the like.
    fn architecture(&self, version: Version) -> String {
        let base = match version {
            Version::V1 => "Deberta",
            Version::V2 => "DebertaV2",
        };
        let kind = match self {
            Self::SequenceClassification { .. } => "SequenceClassification",
            Self::TokenClassification { .. } => "TokenClassification",
            Self::QuestionAnswering => "QuestionAnswering",
            Self::MultipleChoice { .. } => "MultipleChoice",
            Self::MaskedLm => "MaskedLM",
        };
        format!("{base}For{kind}")
    }
}

/// One training example's target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Target {
    /// A sequence's class, or the index of a multiple-choice question's
    /// right choice.
    Class(usize),
    /// Each token's class, or for a masked-LM example the original token at
    /// each masked position; `None` carries no loss (special tokens, the
    /// continuation pieces of a word, unmasked tokens: Hugging Face's `-100`).
    Tokens(Vec<Option<usize>>),
    /// An extractive answer's first and last token, inclusive. A span past
    /// the cut-off length carries no loss.
    Span { start: usize, end: usize },
}

/// One training example: its sequence (a multiple-choice question: one per
/// choice) and target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Example {
    pub inputs: Vec<Encoded>,
    pub target: Target,
}

impl Example {
    /// A one-sequence example.
    pub fn new(input: impl Into<Encoded>, target: Target) -> Self {
        Self {
            inputs: vec![input.into()],
            target,
        }
    }
}

/// Fine-tuning settings.
#[derive(Debug, Clone)]
pub struct TrainOptions {
    pub lr: f32,
    /// Optimizer steps.
    pub steps: usize,
    /// Examples per step.
    pub batch: usize,
    /// Tokens per sequence; longer examples are cut (and their token labels
    /// with them). Rounded up to the crate's bucket ([`padded_len`]).
    pub max_len: usize,
    /// Linear warmup steps, then linear decay to 0 (the `transformers`
    /// `Trainer` default schedule). `None` keeps `lr` constant.
    pub warmup: Option<usize>,
    pub weight_decay: f32,
    pub device: Device,
    /// Seeds a new head's initialization and the dropout masks.
    pub seed: u64,
    /// Train the token / position / token-type tables too (default). Off,
    /// they keep their values and their rows are gathered on the host.
    pub train_tables: bool,
    /// Dropout at the config's rates (default; the reference trains with
    /// it). Off, every step is the same function of the weights.
    pub dropout: bool,
    /// Masked-LM: at most this many labelled tokens a step; the decoder runs
    /// for them alone. `None`: a quarter of `batch × max_len`.
    pub mlm_tokens: Option<usize>,
}

impl Default for TrainOptions {
    fn default() -> Self {
        Self {
            lr: 5e-5,
            steps: 100,
            batch: 16,
            max_len: 128,
            warmup: Some(10),
            weight_decay: 0.01,
            device: Device::Cpu,
            seed: 0,
            train_tables: true,
            dropout: true,
            mlm_tokens: None,
        }
    }
}

/// Graph inputs of the in-graph table gathers (`[B·S]`, ids as f32).
const INPUT_IDS: &str = "input_ids";
const POSITION_IDS: &str = "position_ids";
const TOKEN_TYPE_IDS: &str = "token_type_ids";

/// Graph inputs the loss adds: class ids (f32) and 1 = counts, per row; a
/// span's end has its own pair; `[1]` 1 / how many rows count in total.
const LABELS: &str = "labels";
const LABEL_MASK: &str = "label_mask";
const END_LABELS: &str = "end_labels";
const END_MASK: &str = "end_mask";
const INV_COUNT: &str = "inv_count";
/// `[B, S]` a span's additive mask over positions: 0 real, [`MASKED`] padding.
const SPAN_BIAS: &str = "span_bias";

/// SplitMix64's output function of `x`.
fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// FNV-1a of `s`.
fn fnv1a(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3)
    })
}

/// The dropout mask of `site` at `step`: `n` values, 0 (dropped) or
/// `1 / (1 − p)`. Element `i` is kept when `u_i ≥ p`, with
/// `u_i = (splitmix64(key + i) >> 11) / 2⁵³` and
/// `key = splitmix64(seed ^ fnv1a(site) ^ step · 0x9E3779B97F4A7C15)` (all
/// wrapping u64): counter-based, so any element of any step is drawn
/// directly, and another implementation draws the same masks
/// (`scripts/deberta_finetune_reference.py`).
pub fn dropout_mask(seed: u64, step: usize, site: &str, n: usize, p: f32) -> Vec<f32> {
    let key = splitmix64(seed ^ fnv1a(site) ^ (step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let keep = 1.0f32 / (1.0 - p);
    (0..n as u64)
        .map(|i| {
            let u = (splitmix64(key.wrapping_add(i)) >> 11) as f64 / (1u64 << 53) as f64;
            if u >= f64::from(p) { keep } else { 0.0 }
        })
        .collect()
}

/// BERT's masking of `ids` for a masked-LM example: each token not in
/// `special` is picked with probability 0.15; a picked one becomes `mask`
/// 80 % of the time, a random token below `vocab` 10 %, itself 10 %, and is
/// labelled with its original id. Seeded by `(seed, index)` through the
/// same counter-based generator as [`dropout_mask`].
pub fn mask_tokens(
    ids: &[u32],
    mask: u32,
    vocab: usize,
    special: &HashSet<u32>,
    seed: u64,
    index: usize,
) -> Example {
    let key = splitmix64(seed ^ fnv1a("mlm") ^ (index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let draw = |i: usize, k: u64| {
        (splitmix64(key.wrapping_add(3 * i as u64 + k)) >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut input = ids.to_vec();
    let mut labels = vec![None; ids.len()];
    for (i, &t) in ids.iter().enumerate() {
        if special.contains(&t) || draw(i, 0) >= 0.15 {
            continue;
        }
        labels[i] = Some(t as usize);
        let r = draw(i, 1);
        if r < 0.8 {
            input[i] = mask;
        } else if r < 0.9 {
            input[i] = (draw(i, 2) * vocab as f64) as u32;
        }
    }
    Example::new(input, Target::Tokens(labels))
}

/// A fine-tuning run: the training graph compiled once at
/// `batch × max_len`, its trainer, and what [`Self::save`] needs.
pub struct FineTune {
    model: Deberta,
    dir: PathBuf,
    task: Task,
    head: Head,
    batch: usize,
    seq: usize,
    train_tables: bool,
    mlm_rows: Option<usize>,
    sites: Vec<DropoutSite>,
    seed: u64,
    step: usize,
    trainer: Trainer<'static>,
    /// Head tensors the checkpoint did not have, as initialized.
    new_head: HashMap<String, (Vec<f32>, Vec<usize>)>,
}

/// A [`WeightSource`] with some tensors supplied in memory ahead of it.
struct WithExtra<'a> {
    inner: &'a mut dyn WeightSource,
    extra: &'a HashMap<String, (Vec<f32>, Vec<usize>)>,
}

impl WeightSource for WithExtra<'_> {
    fn take(&mut self, key: &str, transpose: bool) -> Result<(Vec<f32>, Vec<usize>)> {
        let Some((data, shape)) = self.extra.get(key) else {
            return self.inner.take(key, transpose);
        };
        if !transpose {
            return Ok((data.clone(), shape.clone()));
        }
        let [r, c] = shape[..] else {
            bail!("{key}: transposing a {shape:?} tensor");
        };
        let mut t = vec![0f32; r * c];
        for i in 0..r {
            for j in 0..c {
                t[j * r + i] = data[i * c + j];
            }
        }
        Ok((t, vec![c, r]))
    }

    fn has(&self, key: &str) -> bool {
        self.extra.contains_key(key) || self.inner.has(key)
    }
}

/// Normal deviates (Box–Muller over a 64-bit LCG): reproducible by seed.
fn normal(n: usize, std: f32, seed: u64) -> Vec<f32> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut uniform = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            let (u, v) = (uniform(), uniform());
            ((-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()) as f32 * std
        })
        .collect()
}

/// How a training graph is built: its head and shape, and what it adds.
#[derive(Debug, Clone, Copy)]
pub struct TrainGraph {
    pub head: Head,
    /// Sequences in the graph (a multiple-choice step: examples × choices).
    pub batch: usize,
    pub seq: usize,
    /// Gather the token / position / token-type rows in the graph.
    pub tables: bool,
    pub dropout: bool,
    /// Masked-LM: labelled tokens a step.
    pub mlm_rows: Option<usize>,
    /// Multiple choice: sequences per example (1 otherwise).
    pub choices: usize,
}

/// `Σ` over rows of `ce(logits, labels) · mask`, `logits [rows, classes]`.
fn ce_sum(g: &mut Graph, logits: NodeId, labels: &str, mask: &str) -> NodeId {
    let rows = g.shape(logits).dims()[0].unwrap_static();
    let f = DType::F32;
    let ids = g.input(labels, Shape::new(&[rows], f));
    let m = g.input(mask, Shape::new(&[rows], f));
    let per_row = g.softmax_cross_entropy_with_logits(logits, ids);
    let counted = g.mul(per_row, m);
    g.sum(counted, vec![0], true)
}

/// The training graph `t` describes, with `extra` tensors ahead of the
/// checkpoint's: the model and head, then the task's mean cross-entropy as
/// the one output. Its inputs are the encoder's ([`flow::INPUT_EMBEDS`] —
/// or, with `t.tables`, [`INPUT_IDS`] / [`POSITION_IDS`] /
/// [`TOKEN_TYPE_IDS`] for the graph's own gathers — the key bias, the
/// relative rows, each dropout site's mask, [`flow::INPUT_MLM_ROWS`]) plus
/// [`LABELS`] / [`LABEL_MASK`] (a span's start; [`END_LABELS`] /
/// [`END_MASK`] its end, [`SPAN_BIAS`] its positions) and [`INV_COUNT`].
pub fn training_graph(
    model: &Deberta,
    t: &TrainGraph,
    extra: &HashMap<String, (Vec<f32>, Vec<usize>)>,
) -> Result<(Graph, HashMap<String, Vec<f32>>)> {
    let TrainGraph {
        head, batch, seq, ..
    } = *t;
    let mut loader = model.weights.loader()?;
    let mut inner = WeightLoaderSource(&mut *loader);
    let mut source = WithExtra {
        inner: &mut inner,
        extra,
    };
    let b = Build {
        batch,
        seq,
        attention: Attention::Explicit,
        skew: Skew::Reshape,
        head,
        dropout: t.dropout,
        mlm_rows: t.mlm_rows,
    };
    let built = flow::build(&model.cfg, &model.keys, &mut source, &b)?;
    let (encoder, mut params) = rlx_core::flow_util::graph_from_built(built)?;
    let f = DType::F32;
    let (mut g, logits) = if t.tables {
        let cfg = &model.cfg;
        let (n, e) = (batch * seq, cfg.embedding_size);
        let mut g = Graph::new("deberta_train");
        let rows = Shape::new(&[n, e], f);
        // A table the encoder already holds (a masked-LM head's tied
        // decoder) is that same param, not a second read of the checkpoint.
        let mut table = |g: &mut Graph, name: String, input: &str, len: usize| -> Result<NodeId> {
            if !params.contains_key(&name) {
                let (data, _) = loader.take(&name)?;
                params.insert(name.clone(), data);
            }
            let ids = g.input(input, Shape::new(&[n], f));
            let t = g.param(name, Shape::new(&[len, e], f));
            Ok(g.gather(t, ids, 0, rows.clone()))
        };
        let mut x = table(
            &mut g,
            model.keys.word_embeddings(),
            INPUT_IDS,
            cfg.vocab_size,
        )?;
        if cfg.position_biased_input {
            let name = model.keys.key("embeddings.position_embeddings.weight");
            let p = table(&mut g, name, POSITION_IDS, cfg.max_position_embeddings)?;
            x = g.add(x, p);
        }
        if cfg.type_vocab_size > 0 {
            let name = model.keys.key("embeddings.token_type_embeddings.weight");
            let t = table(&mut g, name, TOKEN_TYPE_IDS, cfg.type_vocab_size)?;
            x = g.add(x, t);
        }
        let embeds = g.reshape(
            x,
            vec![batch as i64, seq as i64, e as i64],
            Shape::new(&[batch, seq, e], f),
        );
        // The token table param is shared by name with a masked-LM head's
        // decoder inside the encoder: the tie holds.
        let spliced = g
            .splice(
                &encoder,
                &rlx_ir::Splice::new().bind(flow::INPUT_EMBEDS, embeds),
            )
            .map_err(|e| anyhow::anyhow!("deberta: splicing the encoder: {e}"))?;
        let out = *spliced.outputs.first().context("the graph has no output")?;
        (g, out)
    } else {
        let out = *encoder.outputs.first().context("the graph has no output")?;
        (encoder, out)
    };
    let flat = |g: &mut Graph, x: NodeId, rows: usize, cols: usize| {
        g.reshape(
            x,
            vec![rows as i64, cols as i64],
            Shape::new(&[rows, cols], f),
        )
    };
    let total = match head {
        Head::SequenceClassification { labels } => {
            let l = flat(&mut g, logits, batch, labels);
            ce_sum(&mut g, l, LABELS, LABEL_MASK)
        }
        Head::TokenClassification { labels } => {
            let l = flat(&mut g, logits, batch * seq, labels);
            ce_sum(&mut g, l, LABELS, LABEL_MASK)
        }
        Head::MultipleChoice => {
            let choices = t.choices.max(1);
            let l = flat(&mut g, logits, batch / choices, choices);
            ce_sum(&mut g, l, LABELS, LABEL_MASK)
        }
        Head::MaskedLm { .. } => {
            let rows = t
                .mlm_rows
                .context("a masked-LM training graph needs mlm_rows")?;
            let l = flat(&mut g, logits, rows, model.cfg.vocab_size);
            ce_sum(&mut g, l, LABELS, LABEL_MASK)
        }
        Head::QuestionAnswering { labels: 2 } => {
            // `[B, S, 2]` → start and end `[B, S]`, padding positions out.
            let bias = g.input(SPAN_BIAS, Shape::new(&[batch, seq], f));
            let side = |g: &mut Graph, k: usize, labels: &str, mask: &str| {
                let x = g.add_node(
                    Op::Narrow {
                        axis: 2,
                        start: k,
                        len: 1,
                    },
                    vec![logits],
                    Shape::new(&[batch, seq, 1], f),
                );
                let x = flat(g, x, batch, seq);
                let x = g.add(x, bias);
                ce_sum(g, x, labels, mask)
            };
            let s = side(&mut g, 0, LABELS, LABEL_MASK);
            let e = side(&mut g, 1, END_LABELS, END_MASK);
            g.add(s, e)
        }
        other => bail!("deberta: no training loss for head {other:?}"),
    };
    let inv = g.input(INV_COUNT, Shape::new(&[1], f));
    let loss = g.mul(total, inv);
    g.set_outputs(vec![loss]);
    Ok((g, params))
}

/// The graph's parameter nodes by name.
fn param_nodes(g: &Graph) -> HashMap<String, NodeId> {
    g.nodes()
        .iter()
        .filter_map(|n| match &n.op {
            Op::Param { name } => Some((name.clone(), n.id)),
            _ => None,
        })
        .collect()
}

/// `head`'s tensors, initialized as the reference initializes a new module.
fn init_head(
    cfg: &DebertaConfig,
    head: Head,
    seed: u64,
) -> HashMap<String, (Vec<f32>, Vec<usize>)> {
    head.tensors(cfg)
        .into_iter()
        .enumerate()
        .map(|(k, (name, shape))| {
            let n = shape.iter().product();
            let data = if name.ends_with(".bias") {
                vec![0.0; n]
            } else if name.ends_with("LayerNorm.weight") || name.ends_with("layer_norm.weight") {
                vec![1.0; n]
            } else {
                normal(n, cfg.initializer_range, seed.wrapping_add(k as u64))
            };
            (name, (data, shape))
        })
        .collect()
}

impl FineTune {
    /// Fine-tune the checkpoint in `dir` for `task`.
    pub fn new(dir: impl Into<PathBuf>, task: Task, opts: &TrainOptions) -> Result<Self> {
        let dir = dir.into();
        let classifier = matches!(
            task,
            Task::SequenceClassification { .. } | Task::TokenClassification { .. }
        );
        if classifier && task.labels().is_empty() {
            bail!("deberta: a classifier task needs at least one label");
        }
        let model = Deberta::open(&dir, opts.device)?;
        let cfg = model.config().clone();
        if matches!(task, Task::MultipleChoice { .. }) && cfg.version == Version::V1 {
            bail!("deberta: the reference has no v1 multiple-choice model");
        }
        let head = task.head(&model);
        // The checkpoint's own head when it has this one's tensors (a
        // classifier with as many labels), else a new one.
        let has_all = head
            .tensors(&cfg)
            .iter()
            .all(|(n, _)| model.names.contains(n));
        let same = model.head() == head || matches!(head, Head::MaskedLm { .. });
        let new_head = if has_all && same {
            HashMap::new()
        } else {
            init_head(&cfg, head, opts.seed)
        };

        let (batch, seq) = (opts.batch.max(1), padded_len(opts.max_len.max(1)));
        let choices = task.sequences();
        let mlm_rows = matches!(head, Head::MaskedLm { .. })
            .then(|| opts.mlm_tokens.unwrap_or((batch * seq).div_ceil(4)).max(1));
        let t = TrainGraph {
            head,
            batch: batch * choices,
            seq,
            tables: opts.train_tables,
            dropout: opts.dropout,
            mlm_rows,
            choices,
        };
        let (graph, params) = training_graph(&model, &t, &new_head)?;
        let sites = flow::dropout_sites(
            &cfg,
            &Build {
                batch: t.batch,
                seq,
                head,
                dropout: opts.dropout,
                ..Build::new(seq)
            },
        );
        // Every checkpoint (or new-head) tensor in the graph trains; the
        // builder's own constants (scales, the skew's shapes) do not.
        let trainable: HashSet<&str> = model
            .names
            .iter()
            .map(String::as_str)
            .chain(new_head.keys().map(String::as_str))
            .collect();
        let mut wrt: Vec<ParamSlot> = param_nodes(&graph)
            .into_iter()
            .filter(|(name, _)| trainable.contains(name.as_str()))
            .map(|(name, node)| ParamSlot { name, node })
            .collect();
        wrt.sort_by(|a, b| a.name.cmp(&b.name));
        let mut cfg_dp = DpConfig::new(opts.lr)
            .device(opts.device)
            .weight_decay(opts.weight_decay);
        if let Some(w) = opts.warmup {
            cfg_dp = cfg_dp.warmup(w).linear_decay(0.0);
        }
        let trainer = Trainer::new(graph, &wrt, &params, opts.steps.max(1), None, &cfg_dp)?;
        Ok(Self {
            model,
            dir,
            task,
            head,
            batch,
            seq,
            train_tables: opts.train_tables,
            mlm_rows,
            sites,
            seed: opts.seed,
            step: 0,
            trainer,
            new_head,
        })
    }

    /// The tokenizing, embedding-gathering model this run trains.
    pub fn model(&self) -> &Deberta {
        &self.model
    }

    /// Examples per step and their padded length.
    pub fn shape(&self) -> (usize, usize) {
        (self.batch, self.seq)
    }

    /// The dropout sites the graph has (empty without dropout).
    pub fn dropout_sites(&self) -> &[DropoutSite] {
        &self.sites
    }

    /// One optimizer step on up to `batch` examples (cut to the length).
    pub fn step(&mut self, examples: &[Example]) -> Result<StepMetrics> {
        let mut inputs = self.batch_inputs(examples)?;
        for site in &self.sites {
            let n = site.shape.iter().product();
            let mask = dropout_mask(self.seed, self.step, &site.name, n, site.p);
            inputs.push((site.input(), mask));
        }
        self.step += 1;
        let mut feed = Some(inputs);
        self.trainer
            .step(&mut |_, _| feed.take().expect("one micro-batch per step"))
    }

    /// The step's graph inputs for `examples` (no dropout masks).
    fn batch_inputs(&self, examples: &[Example]) -> Result<Vec<(String, Vec<f32>)>> {
        let t = TrainGraph {
            head: self.head,
            batch: self.batch * self.task.sequences(),
            seq: self.seq,
            tables: self.train_tables,
            dropout: false,
            mlm_rows: self.mlm_rows,
            choices: self.task.sequences(),
        };
        Self::inputs_for(&self.model, examples, &t)
    }

    /// [`training_graph`]'s inputs for up to `t.batch / t.choices` examples,
    /// dropout masks aside.
    fn inputs_for(
        model: &Deberta,
        examples: &[Example],
        t: &TrainGraph,
    ) -> Result<Vec<(String, Vec<f32>)>> {
        let (seq, choices) = (t.seq, t.choices.max(1));
        let batch = t.batch / choices;
        if examples.is_empty() || examples.len() > batch {
            bail!(
                "deberta: a step takes 1 to {batch} examples, not {}",
                examples.len()
            );
        }
        // Rows of the loss and each row's (label, counts) — a span's end too.
        let rows = match t.head {
            Head::TokenClassification { .. } => batch * choices * seq,
            Head::MaskedLm { .. } => t.mlm_rows.context("masked-LM rows")?,
            _ => batch,
        };
        let (mut ids, mut mask) = (vec![0f32; rows], vec![0f32; rows]);
        let (mut end_ids, mut end_mask) = (vec![0f32; batch], vec![0f32; batch]);
        let mut mlm_pick = vec![0f32; t.mlm_rows.unwrap_or(0)];
        let mut picked = 0usize;
        let class_limit = match t.head {
            Head::SequenceClassification { labels } | Head::TokenClassification { labels } => {
                labels
            }
            Head::MultipleChoice => choices,
            Head::MaskedLm { .. } => model.cfg.vocab_size,
            _ => seq,
        };
        let class = |c: usize| -> Result<f32> {
            if c >= class_limit {
                bail!("deberta: label {c} of {class_limit}");
            }
            Ok(c as f32)
        };
        let mut cut: Vec<Encoded> = Vec::with_capacity(examples.len() * choices);
        for (r, ex) in examples.iter().enumerate() {
            if ex.inputs.len() != choices {
                bail!(
                    "deberta: an example with {} sequences, the task takes {choices}",
                    ex.inputs.len()
                );
            }
            for input in &ex.inputs {
                let n = input.ids.len().min(seq);
                let mut input = input.clone();
                input.ids.truncate(n);
                input.token_types.truncate(n);
                cut.push(input);
            }
            let n = cut[r * choices].ids.len();
            match (&ex.target, t.head) {
                (Target::Class(c), Head::SequenceClassification { .. } | Head::MultipleChoice) => {
                    ids[r] = class(*c)?;
                    mask[r] = 1.0;
                }
                (
                    Target::Tokens(labels),
                    Head::TokenClassification { .. } | Head::MaskedLm { .. },
                ) => {
                    if labels.len() != ex.inputs[0].ids.len() {
                        bail!(
                            "deberta: {} token labels for {} tokens",
                            labels.len(),
                            ex.inputs[0].ids.len()
                        );
                    }
                    for (i, c) in labels.iter().take(n).enumerate() {
                        let Some(c) = c else { continue };
                        let row = match t.head {
                            Head::MaskedLm { .. } => {
                                if picked == rows {
                                    bail!(
                                        "deberta: more than {rows} masked tokens in a step \
                                         (TrainOptions::mlm_tokens)"
                                    );
                                }
                                mlm_pick[picked] = (r * seq + i) as f32;
                                picked += 1;
                                picked - 1
                            }
                            _ => r * seq + i,
                        };
                        ids[row] = class(*c)?;
                        mask[row] = 1.0;
                    }
                }
                (Target::Span { start, end }, Head::QuestionAnswering { .. }) => {
                    // A span cut off by the length carries no loss, as the
                    // reference's out-of-range positions.
                    if *start < n && *end < n && start <= end {
                        ids[r] = *start as f32;
                        mask[r] = 1.0;
                        end_ids[r] = *end as f32;
                        end_mask[r] = 1.0;
                    }
                }
                (target, head) => bail!("deberta: a {target:?} target for head {head:?}"),
            }
        }
        let count = mask.iter().sum::<f32>();
        if count == 0.0 {
            bail!("deberta: no example in the batch carries a label");
        }
        let group: Vec<&Encoded> = cut.iter().collect();
        let mut inputs: Vec<(String, Vec<f32>)> = model
            .inputs(&group, batch * choices, seq)?
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect();
        if t.tables {
            // Ids for the graph's own gathers instead of gathered rows;
            // padding rows read the pad token, at positions 0..S.
            inputs.retain(|(k, _)| k != flow::INPUT_EMBEDS);
            let n = batch * choices * seq;
            let pad = model.cfg.pad_token_id as f32;
            let (mut tok, mut types) = (vec![pad; n], vec![0f32; n]);
            for (r, e) in cut.iter().enumerate() {
                for (i, &x) in e.ids.iter().enumerate() {
                    tok[r * seq + i] = x as f32;
                }
                for (i, &x) in e.token_types.iter().enumerate() {
                    types[r * seq + i] = x as f32;
                }
            }
            let pos = (0..n).map(|i| (i % seq) as f32).collect();
            inputs.push((INPUT_IDS.into(), tok));
            if model.cfg.position_biased_input {
                inputs.push((POSITION_IDS.into(), pos));
            }
            if model.cfg.type_vocab_size > 0 {
                inputs.push((TOKEN_TYPE_IDS.into(), types));
            }
        }
        let mut inv = 1.0 / count;
        if let Head::QuestionAnswering { .. } = t.head {
            let mut bias = vec![MASKED; batch * seq];
            for (r, e) in cut.iter().enumerate() {
                bias[r * seq..r * seq + e.ids.len()].fill(0.0);
            }
            inputs.push((SPAN_BIAS.into(), bias));
            inputs.push((END_LABELS.into(), end_ids));
            inputs.push((END_MASK.into(), end_mask));
            // The reference averages the start and end losses.
            inv *= 0.5;
        }
        if t.mlm_rows.is_some() {
            inputs.push((flow::INPUT_MLM_ROWS.into(), mlm_pick));
        }
        inputs.push((LABELS.into(), ids));
        inputs.push((LABEL_MASK.into(), mask));
        inputs.push((INV_COUNT.into(), vec![inv]));
        Ok(inputs)
    }

    /// Write the fine-tuned checkpoint to `out` in the reference's layout:
    /// `model.safetensors` (f32; the encoder under `deberta.`, the trained
    /// tensors as trained, the rest as they were), `config.json` with the
    /// task's `architectures` (and labels, or the masked-LM layout), and the
    /// tokenizer files beside the checkpoint.
    pub fn save(&self, out: &Path) -> Result<()> {
        std::fs::create_dir_all(out)?;
        let trained = self.trainer.params();
        let cfg = self.model.config();
        let mut tensors: Vec<(String, Vec<f32>, Vec<usize>)> = Vec::new();
        let mut loader = self.model.weights.loader()?;
        let mut wanted = self.model.keys.tensors(cfg);
        wanted.extend(self.head.tensors(cfg));
        for (name, shape) in wanted {
            let data = match trained.get(&name) {
                Some(t) if transposed_on_load(&name, shape.len()) => {
                    let [r, c] = shape[..] else {
                        unreachable!("rank 2")
                    };
                    let mut back = vec![0f32; r * c];
                    for i in 0..r {
                        for j in 0..c {
                            back[i * c + j] = t[j * r + i];
                        }
                    }
                    back
                }
                Some(t) => t.clone(),
                None => match self.new_head.get(&name) {
                    Some((d, _)) => d.clone(),
                    None => loader.take(&name)?.0,
                },
            };
            if data.len() != shape.iter().product::<usize>() {
                bail!("deberta: {name} has {} values for {shape:?}", data.len());
            }
            // The reference's task models keep the encoder under `deberta.`.
            let is_head = [
                "pooler.",
                "classifier.",
                "qa_outputs.",
                "cls.",
                "lm_predictions.",
                "rtd_head.",
            ]
            .iter()
            .any(|p| name.starts_with(p));
            let key = if is_head || name.starts_with("deberta.") {
                name
            } else {
                format!("deberta.{name}")
            };
            tensors.push((key, data, shape));
        }
        std::fs::write(
            out.join("model.safetensors"),
            crate::safetensors_bytes(&tensors)?,
        )?;

        let mut config: Value =
            serde_json::from_slice(&std::fs::read(self.dir.join("config.json"))?)?;
        config["architectures"] = json!([self.task.architecture(cfg.version)]);
        let labels = self.task.labels();
        if !labels.is_empty() {
            config["id2label"] = labels
                .iter()
                .enumerate()
                .map(|(i, l)| (i.to_string(), json!(l)))
                .collect::<serde_json::Map<_, _>>()
                .into();
            config["label2id"] = labels
                .iter()
                .enumerate()
                .map(|(i, l)| (l.clone(), json!(i)))
                .collect::<serde_json::Map<_, _>>()
                .into();
        }
        if let Head::MaskedLm { legacy } = self.head {
            config["legacy"] = json!(legacy);
            if !legacy {
                // `transformers` 5.3 fails to tie this layout's decoder; it
                // reads the token table at forward time and needs no tie.
                config["tie_word_embeddings"] = json!(false);
            }
        }
        config["torch_dtype"] = json!("float32");
        std::fs::write(out.join("config.json"), serde_json::to_vec_pretty(&config)?)?;
        for f in [
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "spm.model",
            "vocab.json",
            "merges.txt",
        ] {
            let src = self.dir.join(f);
            if src.is_file() {
                std::fs::copy(&src, out.join(f))?;
            }
        }
        Ok(())
    }
}

/// `steps` optimizer steps over `data` (cycled in order, `batch` at a time),
/// then [`FineTune::save`] to `out`. Returns each step's loss.
pub fn fine_tune(
    dir: impl Into<PathBuf>,
    out: &Path,
    task: Task,
    data: &[Example],
    opts: &TrainOptions,
) -> Result<Vec<f32>> {
    if data.is_empty() {
        bail!("deberta: no training examples");
    }
    let mut run = FineTune::new(dir, task, opts)?;
    let (batch, _) = run.shape();
    let mut losses = Vec::with_capacity(opts.steps);
    for step in 0..opts.steps {
        let start = (step * batch) % data.len();
        let examples: Vec<Example> = (0..batch.min(data.len()))
            .map(|k| data[(start + k) % data.len()].clone())
            .collect();
        losses.push(run.step(&examples)?.loss);
    }
    run.save(out)?;
    Ok(losses)
}
#[cfg(test)]
mod tests {
    use super::*;
    use rlx_runtime::Session;

    /// A random tiny checkpoint of `config` (plus `head`'s tensors) in a
    /// temp dir.
    fn checkpoint(config: Value, head: Head, seed: u64) -> tempfile::TempDir {
        let cfg = crate::DebertaConfig::from_value(&config).unwrap();
        let keys = crate::DebertaKeys {
            prefix: String::new(),
        };
        let mut tensors = keys.tensors(&cfg);
        tensors.extend(head.tensors(&cfg));
        let tensors: Vec<(String, Vec<f32>, Vec<usize>)> = tensors
            .into_iter()
            .enumerate()
            .map(|(k, (name, shape))| {
                let n = shape.iter().product();
                let data =
                    if name.ends_with("LayerNorm.weight") || name.ends_with("layer_norm.weight") {
                        normal(n, 0.1, seed + k as u64)
                            .iter()
                            .map(|x| 1.0 + x)
                            .collect()
                    } else {
                        normal(n, 0.3, seed + k as u64)
                    };
                (name, data, shape)
            })
            .collect();
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("model.safetensors"),
            crate::safetensors_bytes(&tensors).unwrap(),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&config).unwrap(),
        )
        .unwrap();
        dir
    }

    fn v2(extra: Value) -> Value {
        let mut c = json!({
            "model_type": "deberta-v2", "vocab_size": 40, "hidden_size": 16,
            "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 24,
            "max_position_embeddings": 64, "relative_attention": true, "position_buckets": 4,
            "max_relative_positions": 16, "pos_att_type": ["p2c", "c2p"], "share_att_key": true,
            "norm_rel_ebd": "layer_norm", "position_biased_input": false, "type_vocab_size": 0,
        });
        c.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        c
    }

    fn v1(extra: Value) -> Value {
        let mut c = json!({
            "model_type": "deberta", "vocab_size": 40, "hidden_size": 16,
            "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 24,
            "max_position_embeddings": 32, "relative_attention": true,
            "pos_att_type": "c2p|p2c", "position_biased_input": true, "type_vocab_size": 2,
        });
        c.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        c
    }

    /// Two padded examples (11 and 7 tokens) with targets for `head`; a
    /// multiple-choice example has three sequences.
    fn batch(head: Head) -> Vec<Example> {
        let ids = |n: usize, k: u32| -> Vec<u32> {
            (0..n as u32).map(|i| 3 + (i * 7 + k) % 37).collect()
        };
        let (a, b) = (ids(11, 1), ids(7, 5));
        let typed = Encoded {
            ids: a.clone(),
            token_types: vec![0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
        };
        let tokens = |n: usize, labels: usize| -> Vec<Option<usize>> {
            (0..n)
                .map(|i| (i % 3 != 2).then_some((i * 5) % labels))
                .collect()
        };
        match head {
            Head::SequenceClassification { .. } => vec![
                Example::new(a, Target::Class(1)),
                Example::new(b, Target::Class(0)),
            ],
            Head::TokenClassification { labels } => vec![
                Example::new(typed, Target::Tokens(tokens(11, labels))),
                Example::new(b, Target::Tokens(tokens(7, labels))),
            ],
            Head::QuestionAnswering { .. } => vec![
                Example::new(typed, Target::Span { start: 6, end: 8 }),
                Example::new(b, Target::Span { start: 2, end: 2 }),
            ],
            Head::MultipleChoice => (0..2)
                .map(|q| Example {
                    inputs: (0..3)
                        .map(|c| ids(9 + q * 2 + c, (q * 3 + c) as u32).into())
                        .collect(),
                    target: Target::Class(q * 2),
                })
                .collect(),
            Head::MaskedLm { .. } => vec![
                Example::new(
                    a,
                    Target::Tokens((0..11).map(|i| (i % 4 == 1).then_some(i + 3)).collect()),
                ),
                Example::new(
                    b,
                    Target::Tokens((0..7).map(|i| (i % 3 == 0).then_some(i + 9)).collect()),
                ),
            ],
            _ => unreachable!(),
        }
    }

    /// The backward graph's gradients against central differences of the
    /// loss, for a few elements of tensors across the graph. With `dropout`
    /// the step's masks are fixed (step 0), the same for every difference.
    fn gradients_match(config: Value, head: Head, tables: bool, dropout: bool, probes: &[&str]) {
        let dir = checkpoint(config, head, 3);
        let model = Deberta::open(dir.path(), Device::Cpu).unwrap();
        let (b, s) = (2, 16);
        let choices = if head == Head::MultipleChoice { 3 } else { 1 };
        let mlm_rows = matches!(head, Head::MaskedLm { .. }).then_some(8);
        let t = TrainGraph {
            head,
            batch: b * choices,
            seq: s,
            tables,
            dropout,
            mlm_rows,
            choices,
        };
        let (g, params) = training_graph(&model, &t, &HashMap::new()).unwrap();
        let nodes = param_nodes(&g);
        let wrt: Vec<(String, NodeId)> = probes
            .iter()
            .map(|p| {
                (
                    p.to_string(),
                    *nodes.get(*p).unwrap_or_else(|| panic!("no param {p}")),
                )
            })
            .collect();
        let back = rlx_autodiff::grad_with_loss(&g, &wrt.iter().map(|w| w.1).collect::<Vec<_>>());
        let mut back = Session::new(Device::Cpu).compile(back);
        let mut fwd = Session::new(Device::Cpu).compile(g);
        for (k, v) in &params {
            back.set_param(k, v);
            fwd.set_param(k, v);
        }
        let mut run = FineTune::inputs_for(&model, &batch(head), &t).unwrap();
        let build = Build {
            batch: t.batch,
            seq: s,
            head,
            dropout,
            ..Build::new(s)
        };
        let sites = flow::dropout_sites(model.config(), &build);
        assert_eq!(sites.is_empty(), !dropout);
        for site in &sites {
            let n = site.shape.iter().product();
            run.push((site.input(), dropout_mask(7, 0, &site.name, n, site.p)));
        }
        let mut inputs: Vec<(&str, &[f32])> = run
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_slice()))
            .collect();
        let seed = [1f32];
        inputs.push(("d_output", &seed));
        let outs = back.run(&inputs);
        inputs.pop();
        let loss = |fwd: &mut rlx_runtime::CompiledGraph| fwd.run(&inputs)[0][0] as f64;
        let base = loss(&mut fwd);
        assert!(base.is_finite() && base > 0.0, "loss {base}");
        for (i, (name, _)) in wrt.iter().enumerate() {
            let grad = &outs[1 + i];
            let p0 = params[name].clone();
            // The two largest gradient elements and one other.
            let mut idx: Vec<usize> = (0..grad.len()).collect();
            idx.sort_by(|&a, &c| grad[c].abs().total_cmp(&grad[a].abs()));
            for &e in [idx[0], idx[1], idx[grad.len() / 2]].iter() {
                let fd = |h: f32, fwd: &mut rlx_runtime::CompiledGraph| {
                    let mut p = p0.clone();
                    p[e] += h;
                    fwd.set_param(name, &p);
                    let up = loss(fwd);
                    p[e] -= 2.0 * h;
                    fwd.set_param(name, &p);
                    let dn = loss(fwd);
                    fwd.set_param(name, &p0);
                    (up - dn) / (2.0 * h as f64)
                };
                // Two step sizes; how far apart they are is the differences'
                // own uncertainty (f32 loss rounding, an ill-conditioned norm),
                // which the tolerance allows on top of 2 % of the gradient.
                let (d1, d2) = (fd(1e-2, &mut fwd), fd(3e-3, &mut fwd));
                let a = grad[e] as f64;
                let scale = a.abs().max(d2.abs()).max(1e-3);
                let err = (a - d2).abs() / scale;
                eprintln!(
                    "{name}[{e}]: backward {a:+.5e}, differences {d1:+.5e} / {d2:+.5e}, rel {err:.1e}"
                );
                assert!(
                    (a - d2).abs() < 2e-2 * scale + 2.0 * (d1 - d2).abs(),
                    "{name}[{e}]: {a} vs {d2}"
                );
            }
        }
    }

    #[test]
    fn v2_sequence_classification_gradients() {
        gradients_match(
            v2(json!({"architectures": ["DebertaV2Model"], "pooler_hidden_size": 16})),
            Head::SequenceClassification { labels: 3 },
            false,
            false,
            &[
                "encoder.layer.0.attention.self.query_proj.weight",
                "encoder.layer.1.attention.self.key_proj.bias",
                "encoder.rel_embeddings.weight",
                "encoder.LayerNorm.weight",
                "embeddings.LayerNorm.bias",
                "pooler.dense.weight",
                "classifier.weight",
            ],
        );
    }

    #[test]
    fn v1_token_classification_gradients() {
        gradients_match(
            v1(
                json!({"architectures": ["DebertaModel"], "hidden_act": "gelu_new", "talking_head": true}),
            ),
            Head::TokenClassification { labels: 4 },
            true,
            false,
            &[
                "embeddings.word_embeddings.weight",
                "embeddings.position_embeddings.weight",
                "embeddings.token_type_embeddings.weight",
                "encoder.layer.0.attention.self.head_logits_proj.weight",
                "encoder.layer.1.attention.self.head_weights_proj.weight",
                "encoder.layer.0.attention.self.in_proj.weight",
                "encoder.layer.0.attention.self.q_bias",
                "encoder.layer.1.attention.self.pos_proj.weight",
                "encoder.layer.1.attention.self.pos_q_proj.bias",
                "encoder.rel_embeddings.weight",
                "classifier.weight",
            ],
        );
    }

    #[test]
    fn v2_conv_layer_gradients() {
        gradients_match(
            v2(
                json!({"architectures": ["DebertaV2Model"], "conv_kernel_size": 3, "conv_groups": 2, "share_att_key": false}),
            ),
            Head::TokenClassification { labels: 3 },
            true,
            false,
            &[
                "embeddings.word_embeddings.weight",
                "encoder.conv.conv.weight",
                "encoder.conv.LayerNorm.weight",
                "encoder.layer.0.attention.self.pos_key_proj.weight",
                "encoder.layer.0.intermediate.dense.weight",
            ],
        );
    }

    #[test]
    fn v1_question_answering_gradients() {
        gradients_match(
            v1(json!({"architectures": ["DebertaModel"]})),
            Head::QuestionAnswering { labels: 2 },
            true,
            false,
            &[
                "qa_outputs.weight",
                "qa_outputs.bias",
                "encoder.layer.1.output.dense.weight",
                "embeddings.word_embeddings.weight",
            ],
        );
    }

    #[test]
    fn v2_multiple_choice_gradients() {
        gradients_match(
            v2(json!({"architectures": ["DebertaV2Model"], "pooler_hidden_act": "tanh"})),
            Head::MultipleChoice,
            true,
            false,
            &[
                "classifier.weight",
                "pooler.dense.weight",
                "encoder.layer.0.attention.self.value_proj.weight",
            ],
        );
    }

    /// The decoder is the token table: its gradient sums the input gather's
    /// and the decoder's.
    #[test]
    fn masked_lm_gradients_through_the_tied_table() {
        for legacy in [true, false] {
            gradients_match(
                v2(
                    json!({"architectures": ["DebertaV2Model"], "embedding_size": if legacy { 8 } else { 16 }}),
                ),
                Head::MaskedLm { legacy },
                true,
                false,
                &if legacy {
                    [
                        "embeddings.word_embeddings.weight",
                        "cls.predictions.transform.dense.weight",
                        "cls.predictions.bias",
                    ]
                } else {
                    [
                        "embeddings.word_embeddings.weight",
                        "lm_predictions.lm_head.dense.weight",
                        "lm_predictions.lm_head.bias",
                    ]
                },
            );
        }
    }

    /// Dropout everywhere (every site at the config's rates, masks fixed for
    /// the step): the gradients are still the loss's.
    #[test]
    fn gradients_with_dropout() {
        gradients_match(
            v2(
                json!({"architectures": ["DebertaV2Model"], "conv_kernel_size": 3,
                       "hidden_dropout_prob": 0.2, "attention_probs_dropout_prob": 0.3,
                       "pooler_dropout": 0.1}),
            ),
            Head::SequenceClassification { labels: 3 },
            true,
            true,
            &[
                "embeddings.word_embeddings.weight",
                "encoder.rel_embeddings.weight",
                "encoder.layer.0.attention.self.query_proj.weight",
                "encoder.conv.conv.weight",
                "pooler.dense.weight",
                "classifier.weight",
            ],
        );
    }

    /// Masks keep the expected share and scale by `1 / (1 − p)`; another
    /// step, site or seed draws another mask.
    #[test]
    fn dropout_masks() {
        let m = dropout_mask(3, 5, "layer0.attention", 100_000, 0.1);
        let kept = m.iter().filter(|&&x| x > 0.0).count() as f64 / m.len() as f64;
        assert!((kept - 0.9).abs() < 0.005, "kept {kept}");
        assert!(m.iter().all(|&x| x == 0.0 || x == 1.0 / 0.9));
        assert_ne!(m, dropout_mask(3, 6, "layer0.attention", 100_000, 0.1));
        assert_ne!(m, dropout_mask(3, 5, "layer1.attention", 100_000, 0.1));
        assert_ne!(m, dropout_mask(4, 5, "layer0.attention", 100_000, 0.1));
        assert_eq!(m, dropout_mask(3, 5, "layer0.attention", 100_000, 0.1));
    }

    /// The generator `scripts/deberta_finetune_reference.py` reimplements
    /// draws these masks too.
    #[test]
    fn dropout_masks_match_the_reference_generator() {
        let m = dropout_mask(3, 5, "layer0.attention", 64, 0.1);
        let dropped: Vec<usize> = (0..64).filter(|&i| m[i] == 0.0).collect();
        assert_eq!(dropped, [9, 15, 23, 35, 36, 40, 53, 63]);
        assert_eq!(m[0], 1.0 / 0.9f32);
        let m = dropout_mask(0, 11, "embeddings", 1000, 0.25);
        assert_eq!(m.iter().filter(|&&x| x == 0.0).count(), 266);
    }

    /// A task the tiny model can learn (does token 9 occur?): the loss
    /// falls, and the saved checkpoint reloads as a classifier that gets the
    /// training set right.
    #[test]
    fn fine_tune_learns_and_saves_a_classifier() {
        let dir = checkpoint(
            v2(json!({"architectures": ["DebertaV2Model"]})),
            Head::None,
            5,
        );
        let mut data = Vec::new();
        for k in 0..32u32 {
            let mut ids: Vec<u32> = (0..6 + k % 7)
                .map(|i| 3 + (i * 5 + k * 3) % 30)
                .filter(|&t| t != 9)
                .collect();
            let has = k % 2 == 0;
            if has {
                let at = (k as usize) % ids.len();
                ids[at] = 9;
            }
            data.push(Example::new(ids, Target::Class(usize::from(has))));
        }
        let task = Task::SequenceClassification {
            labels: vec!["absent".into(), "present".into()],
        };
        let opts = TrainOptions {
            lr: 3e-3,
            steps: 120,
            batch: 8,
            max_len: 16,
            warmup: Some(10),
            weight_decay: 0.0,
            ..Default::default()
        };
        let out = tempfile::tempdir().unwrap();
        let losses = fine_tune(dir.path(), out.path(), task, &data, &opts).unwrap();
        let (first, last) = (
            losses[..4].iter().sum::<f32>() / 4.0,
            losses[losses.len() - 4..].iter().sum::<f32>() / 4.0,
        );
        eprintln!("loss {first:.4} → {last:.4}");
        assert!(last < 0.1 * first, "loss {first} → {last}");

        let mut m = Deberta::open(out.path(), Device::Cpu).unwrap();
        assert_eq!(m.head(), Head::SequenceClassification { labels: 2 });
        assert_eq!(m.labels(), ["absent", "present"]);
        let inputs: Vec<Encoded> = data.iter().map(|e| e.inputs[0].clone()).collect();
        let logits = m.classify_batch(&inputs).unwrap();
        let right = data
            .iter()
            .zip(&logits)
            .filter(|(e, l)| Target::Class(usize::from(l[1] > l[0])) == e.target)
            .count();
        assert_eq!(right, data.len(), "training accuracy");
    }
}
