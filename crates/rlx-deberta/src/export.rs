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

//! A DeBERTa / DeBERTa-v2 checkpoint as an `.rlxp` package rlx runs with no
//! rlx-models code (feature `export`), whatever its head.
//!
//! Every package has, per sequence length, a `pipeline` entry (`hidden_64`,
//! `logits_64`, …): `input_ids` and `attention_mask` (plus `position_ids`
//! and `token_type_ids` where the config uses them) `[texts, seq]` in, the
//! head's whole output out — the last hidden state, a classifier's logits,
//! a QA model's start / end logits, a multiple-choice model's score per
//! (prompt, choice) sequence, masked-LM logits. Where a task-shaped entry
//! fits it is there too, choosing the length itself: `embed` for an encoder
//! (mean-pooled, L2-normalized, as the EdgeCoder card pools) and `score` for
//! a sequence classifier (one logit per text pair). The metadata names the
//! head, its labels and the lengths.
//!
//! Inference here gathers the token rows on the host; a package has no host
//! code, so its graph gathers itself, turns `attention_mask` into the key
//! bias, and holds each length's relative-row indices as constants. Weights
//! are referenced from `model.safetensors`; a checkpoint with only
//! `pytorch_model.bin` has them held in the package.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use rlx_core::SafetensorsSource;
use rlx_core::export::{Checkpoint, Package};
use rlx_core::flow_bridge::WeightLoaderSource;
use rlx_ir::infer::GraphExt;
use rlx_ir::op::BinaryOp;
use rlx_ir::{DType, Graph, NodeId, Op, Shape};
use serde_json::{Value, json};

pub use rlx_core::export::{ExportOptions, ExportReport};

use crate::flow::{self, Attention, Build, Head, MASKED, Skew};
use crate::{DebertaConfig, DebertaKeys, RelIndex};

/// Sequence lengths built when the options list none.
const DEFAULT_SEQS: [usize; 6] = [16, 32, 64, 128, 256, 512];

fn f32s(d: &[usize]) -> Shape {
    Shape::new(d, DType::F32)
}

fn constant(g: &mut Graph, values: &[f32]) -> NodeId {
    let data = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    g.add_node(Op::Constant { data }, vec![], f32s(&[values.len()]))
}

/// The model at `batch × seq` with `head`, taking token ids and a mask.
fn encode(
    src: &SafetensorsSource,
    cfg: &DebertaConfig,
    keys: &DebertaKeys,
    head: Head,
    batch: usize,
    seq: usize,
) -> Result<(Graph, HashMap<String, Vec<f32>>)> {
    let mut loader = src.loader()?;
    let b = Build {
        batch,
        seq,
        attention: Attention::Fused,
        skew: Skew::Reshape,
        head,
        ..Build::new(seq)
    };
    let built = flow::build(cfg, keys, &mut WeightLoaderSource(&mut *loader), &b)?;
    let (encoder, mut params) = rlx_core::flow_util::graph_from_built(built)?;

    let (n, e) = (batch * seq, cfg.embedding_size);
    let mut g = Graph::new(format!("encode_{seq}"));
    let ids_shape = Shape::new(&[batch, seq], DType::I32);
    let flat = Shape::new(&[n], DType::I32);
    // A table the encoder already holds (a masked-LM head's tied decoder)
    // is that same param.
    let mut table = |g: &mut Graph, name: String, input: &str, len: usize| -> Result<NodeId> {
        if !params.contains_key(&name) {
            params.insert(name.clone(), loader.take(&name)?.0);
        }
        let ids = g.input(input, ids_shape.clone());
        let ids = g.reshape(ids, vec![n as i64], flat.clone());
        let t = g.param(name, f32s(&[len, e]));
        Ok(g.gather(t, ids, 0, f32s(&[n, e])))
    };
    let mut x = table(&mut g, keys.word_embeddings(), "input_ids", cfg.vocab_size)?;
    if cfg.position_biased_input {
        let name = keys.key("embeddings.position_embeddings.weight");
        let p = table(&mut g, name, "position_ids", cfg.max_position_embeddings)?;
        x = g.add(x, p);
    }
    if cfg.type_vocab_size > 0 {
        let name = keys.key("embeddings.token_type_embeddings.weight");
        let t = table(&mut g, name, "token_type_ids", cfg.type_vocab_size)?;
        x = g.add(x, t);
    }
    let embeds = g.reshape(
        x,
        vec![batch as i64, seq as i64, e as i64],
        f32s(&[batch, seq, e]),
    );
    // `(mask − 1) · 1e9`: 0 for a real key, −1e9 for padding.
    let mask = g.input("attention_mask", f32s(&[batch, seq]));
    let one = constant(&mut g, &[1.0]);
    let big = constant(&mut g, &[-MASKED]);
    let off = g.binary(BinaryOp::Sub, mask, one, f32s(&[batch, seq]));
    let bias = g.binary(BinaryOp::Mul, off, big, f32s(&[batch, seq]));
    let bias = g.reshape(
        bias,
        vec![batch as i64, 1, 1, seq as i64],
        f32s(&[batch, 1, 1, seq]),
    );
    let mut splice = rlx_ir::Splice::new()
        .bind(flow::INPUT_EMBEDS, embeds)
        .bind(flow::INPUT_KEY_BIAS, bias);
    if cfg.has_position_terms() {
        let rel = RelIndex::new(cfg, seq);
        let c2p = constant(&mut g, &rel.c2p_rows);
        let p2c = constant(&mut g, &rel.p2c_rows);
        splice = splice
            .bind(flow::INPUT_C2P_ROWS, c2p)
            .bind(flow::INPUT_P2C_ROWS, p2c);
    }
    let spliced = g
        .splice(&encoder, &splice)
        .map_err(|e| anyhow::anyhow!("deberta: splicing the encoder: {e}"))?;
    let out = *spliced
        .outputs
        .first()
        .context("the encoder has no output")?;
    g.node_mut(out).name = Some(head.output().into());
    g.set_outputs(vec![out]);
    Ok((g, params))
}

/// The task-shaped entries' input roles for `cfg`'s graph.
fn roles(cfg: &DebertaConfig, pairs: bool) -> Value {
    let mut i = json!({"input_ids": "token_ids", "attention_mask": "attention_mask"});
    if cfg.position_biased_input {
        i["position_ids"] = json!("positions");
    }
    if cfg.type_vocab_size > 0 {
        i["token_type_ids"] = json!(if pairs { "token_types" } else { "zeros" });
    }
    i
}

/// The graph inputs, in the order a pipeline lists them.
fn graph_inputs(cfg: &DebertaConfig) -> Vec<&'static str> {
    let mut v = vec!["input_ids", "attention_mask"];
    if cfg.position_biased_input {
        v.push("position_ids");
    }
    if cfg.type_vocab_size > 0 {
        v.push("token_type_ids");
    }
    v
}

/// A head's pipeline-entry stem and its package task.
fn naming(head: Head) -> (&'static str, &'static str) {
    match head {
        Head::None => ("hidden", "embedding"),
        Head::SequenceClassification { .. } => ("logits", "text-classification"),
        Head::TokenClassification { .. } => ("logits", "token-classification"),
        Head::QuestionAnswering { .. } => ("start_end", "question-answering"),
        Head::MultipleChoice => ("choices", "multiple-choice"),
        Head::MaskedLm { .. } => ("mlm", "fill-mask"),
        Head::ReplacedTokenDetection => ("rtd", "token-classification"),
    }
}

/// The checkpoint's weights: `model.safetensors` (referenced from the
/// package), else `pytorch_model.bin` read into memory (held in it).
fn weights(dir: &Path) -> Result<(SafetensorsSource, bool)> {
    let file = dir.join("model.safetensors");
    if file.is_file() {
        return Ok((SafetensorsSource::File(file), true));
    }
    if dir.join("pytorch_model.bin").is_file() {
        let src = rlx_core::AssetSource::dir(dir.to_path_buf());
        return Ok((crate::torch_checkpoint(&src)?, false));
    }
    bail!(
        "deberta export: no model.safetensors or pytorch_model.bin in {}",
        dir.display()
    )
}

fn export(dir: &Path, out: &Path, opts: &ExportOptions, scorer: bool) -> Result<ExportReport> {
    let ck = Checkpoint::open(dir)?;
    let cfg = DebertaConfig::from_value(&ck.config)?;
    let (src, referencable) = weights(dir)?;
    let names = src.loader()?.remaining_keys();
    let keys = DebertaKeys::detect(|k| names.iter().any(|n| n == k))?;
    let rows = |name: &str| -> Option<usize> {
        if !names.iter().any(|n| n == name) {
            return None;
        }
        src.loader()
            .ok()?
            .take(name)
            .ok()
            .map(|(_, shape)| shape[0])
    };
    // The checkpoint's head; `--variant rtd` / `mlm` the pre-training head a
    // bare checkpoint ships.
    let variant = opts.variant.as_deref().filter(|v| !v.is_empty());
    let head = match variant {
        Some("rtd") if rows("rtd_head.classifier.bias").is_some() => Head::ReplacedTokenDetection,
        Some("mlm") => Head::masked_lm(rows).context("the checkpoint has no masked-LM head")?,
        _ => Head::detect(&cfg, rows)?,
    };
    if scorer && !matches!(head, Head::SequenceClassification { .. }) {
        bail!("deberta export: a score package needs a sequence classifier, not {head:?}");
    }
    let batch = opts.texts.max(1);
    let seqs: Vec<usize> = opts
        .seqs_or(&DEFAULT_SEQS)
        .into_iter()
        .filter(|&s| !cfg.position_biased_input || s <= cfg.max_position_embeddings)
        .collect();
    if seqs.is_empty() {
        bail!("deberta export: no sequence length fits the position table");
    }
    let family = if cfg.version == crate::Version::V1 {
        "deberta"
    } else {
        "deberta-v2"
    };
    let (stem, head_task) = naming(head);
    let task = if scorer { "text-ranking" } else { head_task };
    let mut pkg = Package::for_checkpoint(&ck, opts, family, task, "rlx-deberta");
    let mut functions = Vec::new();
    let mut all_params: HashMap<String, Vec<f32>> = HashMap::new();
    for &seq in &seqs {
        let (g, params) = encode(&src, &cfg, &keys, head, batch, seq)
            .with_context(|| format!("the model at {seq} tokens"))?;
        all_params.extend(params);
        functions.push(g.name.clone());
        pkg.function(g);
    }
    if referencable {
        let mut refr = ck.referencer(opts.embed_weights)?;
        refr.take(all_params)?;
        pkg.reference(refr, out)?;
    } else {
        let dims = pkg.param_dims();
        for (name, values) in &all_params {
            let shape = dims
                .get(name)
                .cloned()
                .unwrap_or_else(|| vec![values.len()]);
            pkg.hold_f32(name.clone(), shape, values);
        }
    }

    // A pipeline per length: the head's whole output for padded ids.
    let ins = graph_inputs(&cfg);
    for (f, &seq) in functions.iter().zip(&seqs) {
        let stage_inputs: serde_json::Map<String, Value> =
            ins.iter().map(|i| (i.to_string(), json!(i))).collect();
        let contracts: Vec<Value> = ins
            .iter()
            .map(|&i| {
                let dtype = if i == "attention_mask" { "f32" } else { "i32" };
                json!({"name": i, "dtype": dtype, "shape": [batch, seq]})
            })
            .collect();
        pkg.entry(
            &format!("{stem}_{seq}"),
            json!({
                "kind": "pipeline",
                "task": head_task,
                "inputs": contracts,
                "stages": [{"function": f, "inputs": stage_inputs, "outputs": [head.output()]}],
                "outputs": [head.output()],
            }),
        );
    }
    // The task-shaped entry, where there is one and a tokenizer for it.
    let tokenizer = if dir.join("tokenizer.json").is_file() {
        Some(pkg.tokenizer(&ck, None)?)
    } else {
        None
    };
    match (head, &tokenizer) {
        (Head::None, Some(tok)) => pkg.entry(
            "embed",
            json!({
                "functions": functions,
                "tokenizer": tok,
                "inputs": roles(&cfg, false),
                "pooling": opts.pooling.as_deref().unwrap_or("mean"),
                "normalize": true,
            }),
        ),
        (Head::SequenceClassification { .. }, Some(tok)) => {
            // The logit scored: `opts.variant` by name, else entailment when
            // the labels name it (an NLI model), else label 0.
            let label = match variant {
                Some(v) if v != "rtd" && v != "mlm" => cfg
                    .labels
                    .iter()
                    .position(|l| l == v)
                    .with_context(|| format!("no label {v:?} in {:?}", cfg.labels))?,
                _ => cfg
                    .labels
                    .iter()
                    .position(|l| l.eq_ignore_ascii_case("entailment"))
                    .unwrap_or(0),
            };
            pkg.entry(
                "score",
                json!({
                    "functions": functions,
                    "tokenizer": tok,
                    "inputs": roles(&cfg, true),
                    "label": label,
                }),
            );
        }
        (_, None) if scorer => bail!("deberta export: a score package needs tokenizer.json"),
        _ => {}
    }
    pkg.metadata("head", json!(format!("{head:?}")));
    pkg.metadata("labels", json!(cfg.labels));
    pkg.metadata("seqs", json!(seqs));
    pkg.metadata("texts", json!(batch));
    pkg.metadata("pad_token_id", json!(cfg.pad_token_id));
    pkg.metadata("hidden_size", json!(cfg.hidden_size));
    pkg.write(out, opts)
}

/// Export the checkpoint in `dir` (`config.json`, `model.safetensors` or
/// `pytorch_model.bin`, `tokenizer.json` for the task-shaped entry) with its
/// head: `embed` + `hidden_<S>` for an encoder, `logits_<S>` /
/// `start_end_<S>` / `choices_<S>` / `mlm_<S>` pipelines for a head
/// (`opts.variant`: `rtd` or `mlm` for a bare checkpoint's pre-training
/// head).
pub fn export_rlxp(dir: &Path, out: &Path, opts: &ExportOptions) -> Result<ExportReport> {
    export(dir, out, opts, false)
}

/// Export a `*ForSequenceClassification` checkpoint with a `score` entry
/// (each (query, passage) pair, one logit: `opts.variant` by label name,
/// else entailment for an NLI model, else label 0) beside its
/// `logits_<S>` pipelines.
pub fn export_score_rlxp(dir: &Path, out: &Path, opts: &ExportOptions) -> Result<ExportReport> {
    export(dir, out, opts, true)
}

/// Register this crate's exporters ([`rlx_core::export::register_exporter`]).
pub fn register() {
    use rlx_core::export::{Exporter, register_exporter};
    register_exporter(
        Exporter::new("deberta", "embedding", export_rlxp).claims(&["deberta-v2", "deberta"]),
    );
    register_exporter(
        Exporter::new("deberta-score", "text-ranking", export_score_rlxp).architectures(&[
            "DebertaV2ForSequenceClassification",
            "DebertaForSequenceClassification",
        ]),
    );
}
