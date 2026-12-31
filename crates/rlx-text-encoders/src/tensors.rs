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

//! Which tensors a model reads, under the names its checkpoint uses.

use anyhow::{Result, bail, ensure};
use rlx_core::weight_map::WeightMap;

use crate::config::{Family, TextEncoderConfig};

/// What the graph computes on top of the encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Task {
    /// The last hidden state, `[batch, seq, hidden]`.
    HiddenStates,
    /// `*ForMaskedLM`: `[batch, seq, vocab]` logits.
    MaskedLm,
    /// `*ForSequenceClassification`: `[batch, labels]` logits.
    SequenceClassification { labels: usize },
    /// `*ForTokenClassification`: `[batch, seq, labels]` logits.
    TokenClassification { labels: usize },
}

impl Task {
    /// The task a checkpoint was saved for: by `architectures`, provided the
    /// head's tensors are there. all-mpnet-base-v2 says `MPNetForMaskedLM`
    /// but holds the encoder alone; a classifier without its layer is an error.
    pub fn detect(cfg: &TextEncoderConfig, w: &WeightMap) -> Result<Self> {
        let is = |suffix: &str| cfg.architectures.iter().any(|a| a.ends_with(suffix));
        let labels = |key: &str| -> Result<usize> {
            let Some((_, shape)) = w.get(key) else {
                bail!("{:?} without {key}", cfg.architectures);
            };
            let n = shape[0];
            ensure!(
                cfg.labels.is_empty() || cfg.labels.len() == n,
                "id2label has {} labels, {key} {n}",
                cfg.labels.len()
            );
            Ok(n)
        };
        let names = Names::detect(cfg.family, w)?;
        Ok(if is("ForSequenceClassification") {
            Self::SequenceClassification {
                labels: labels(match cfg.family {
                    Family::MpNet => "classifier.out_proj.weight",
                    _ => "classifier.weight",
                })?,
            }
        } else if is("ForTokenClassification") {
            Self::TokenClassification {
                labels: labels("classifier.weight")?,
            }
        } else if is("ForMaskedLM") && w.has(&format!("{}.weight", names.lm_dense())) {
            Self::MaskedLm
        } else {
            Self::HiddenStates
        })
    }

    /// The graph output's name.
    pub fn output(self) -> &'static str {
        match self {
            Self::HiddenStates => "hidden_states",
            _ => "logits",
        }
    }
}

/// Names of one layer's modules.
pub(crate) struct LayerNames {
    /// Separate query, key, value projections, or one fused in that order.
    pub qkv: Vec<String>,
    pub out: String,
    /// `None` where ModernBERT has an identity (its first layer).
    pub attn_norm: Option<String>,
    pub ffn_in: String,
    pub ffn_out: String,
    pub ffn_norm: String,
}

/// Tensor names of a checkpoint: the family's, below the prefix it uses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Names {
    family: Family,
    prefix: &'static str,
    lm_norm: &'static str,
    lm_bias: &'static str,
}

impl Names {
    /// Finds the prefix by the word table.
    pub fn detect(family: Family, w: &WeightMap) -> Result<Self> {
        let table = family.word_table();
        let Some(prefix) = family
            .prefixes()
            .iter()
            .find(|p| w.has(&format!("{p}{table}")))
        else {
            bail!(
                "no {table} (bare or below {:?}) in the checkpoint",
                family.prefixes()
            );
        };
        let lm_norm = match family {
            Family::MpNet => "lm_head.layer_norm",
            Family::DistilBert => "vocab_layer_norm",
            Family::ModernBert => "head.norm",
            Family::Gte if w.has("lm_head.layer_norm.weight") => "lm_head.layer_norm",
            Family::Gte => "lm_head.norm",
        };
        let lm_bias = match family {
            // mpnet-base holds both, with different values; the reference adds the decoder's
            Family::MpNet if !w.has("lm_head.decoder.bias") => "lm_head.bias",
            Family::MpNet | Family::Gte => "lm_head.decoder.bias",
            Family::DistilBert => "vocab_projector.bias",
            Family::ModernBert => "decoder.bias",
        };
        Ok(Self {
            family,
            prefix,
            lm_norm,
            lm_bias,
        })
    }

    pub(crate) fn key(&self, name: &str) -> String {
        format!("{}{name}", self.prefix)
    }

    pub(crate) fn word_table(&self) -> String {
        self.key(self.family.word_table())
    }

    pub(crate) fn embed_norm(&self) -> String {
        self.key(match self.family {
            Family::ModernBert => "embeddings.norm",
            _ => "embeddings.LayerNorm",
        })
    }

    pub(crate) fn layer(&self, i: usize) -> LayerNames {
        let each =
            |base: &str, names: [&str; 3]| names.map(|n| self.key(&format!("{base}.{n}"))).to_vec();
        let of = |base: &str, n: &str| self.key(&format!("{base}.{n}"));
        match self.family {
            Family::MpNet => {
                let l = format!("encoder.layer.{i}");
                LayerNames {
                    qkv: each(&format!("{l}.attention.attn"), ["q", "k", "v"]),
                    out: of(&l, "attention.attn.o"),
                    attn_norm: Some(of(&l, "attention.LayerNorm")),
                    ffn_in: of(&l, "intermediate.dense"),
                    ffn_out: of(&l, "output.dense"),
                    ffn_norm: of(&l, "output.LayerNorm"),
                }
            }
            Family::DistilBert => {
                let l = format!("transformer.layer.{i}");
                LayerNames {
                    qkv: each(&format!("{l}.attention"), ["q_lin", "k_lin", "v_lin"]),
                    out: of(&l, "attention.out_lin"),
                    attn_norm: Some(of(&l, "sa_layer_norm")),
                    ffn_in: of(&l, "ffn.lin1"),
                    ffn_out: of(&l, "ffn.lin2"),
                    ffn_norm: of(&l, "output_layer_norm"),
                }
            }
            Family::ModernBert => {
                let l = format!("layers.{i}");
                LayerNames {
                    qkv: vec![of(&l, "attn.Wqkv")],
                    out: of(&l, "attn.Wo"),
                    attn_norm: (i > 0).then(|| of(&l, "attn_norm")),
                    ffn_in: of(&l, "mlp.Wi"),
                    ffn_out: of(&l, "mlp.Wo"),
                    ffn_norm: of(&l, "mlp_norm"),
                }
            }
            Family::Gte => {
                let l = format!("encoder.layer.{i}");
                LayerNames {
                    qkv: vec![of(&l, "attention.qkv_proj")],
                    out: of(&l, "attention.o_proj"),
                    attn_norm: Some(of(&l, "attn_ln")),
                    ffn_in: of(&l, "mlp.up_gate_proj"),
                    ffn_out: of(&l, "mlp.down_proj"),
                    ffn_norm: of(&l, "mlp_ln"),
                }
            }
        }
    }

    pub(crate) fn lm_dense(&self) -> &'static str {
        match self.family {
            Family::MpNet | Family::Gte => "lm_head.dense",
            Family::DistilBert => "vocab_transform",
            Family::ModernBert => "head.dense",
        }
    }

    pub(crate) fn lm_norm(&self) -> &'static str {
        self.lm_norm
    }

    /// The masked-LM decoder's weight, tied to the word table or its own.
    pub(crate) fn lm_decoder(&self) -> &'static str {
        match self.family {
            Family::MpNet | Family::Gte => "lm_head.decoder.weight",
            Family::DistilBert => "vocab_projector.weight",
            Family::ModernBert => "decoder.weight",
        }
    }

    pub(crate) fn lm_bias(&self) -> &'static str {
        self.lm_bias
    }

    /// Every tensor the graph for `task` reads, with its shape.
    pub fn tensors(&self, cfg: &TextEncoderConfig, task: Task) -> Vec<(String, Vec<usize>)> {
        let (h, f) = (cfg.hidden_size, cfg.intermediate_size);
        let glu = matches!(self.family, Family::ModernBert | Family::Gte);
        let mut t: Vec<(String, Vec<usize>)> = vec![(self.word_table(), vec![cfg.vocab_size, h])];
        let linear = |t: &mut Vec<_>, n: &str, o: usize, i: usize, bias: bool| {
            t.push((format!("{n}.weight"), vec![o, i]));
            if bias {
                t.push((format!("{n}.bias"), vec![o]));
            }
        };
        let norm = |t: &mut Vec<_>, n: &str| {
            t.push((format!("{n}.weight"), vec![h]));
            if cfg.norm_bias {
                t.push((format!("{n}.bias"), vec![h]));
            }
        };
        if cfg.rope.is_none() {
            let shape = vec![cfg.max_position_embeddings, h];
            t.push((self.key("embeddings.position_embeddings.weight"), shape));
        }
        if cfg.type_vocab_size > 0 {
            let shape = vec![cfg.type_vocab_size, h];
            t.push((self.key("embeddings.token_type_embeddings.weight"), shape));
        }
        norm(&mut t, &self.embed_norm());
        if self.family == Family::MpNet {
            let shape = vec![crate::flow::MPNET_BUCKETS, cfg.num_attention_heads];
            t.push((self.key("encoder.relative_attention_bias.weight"), shape));
        }
        for i in 0..cfg.num_hidden_layers {
            let l = self.layer(i);
            for q in &l.qkv {
                linear(&mut t, q, 3 / l.qkv.len() * h, h, cfg.attention_bias);
            }
            linear(&mut t, &l.out, h, h, cfg.attention_bias);
            if let Some(n) = &l.attn_norm {
                norm(&mut t, n);
            }
            linear(
                &mut t,
                &l.ffn_in,
                if glu { 2 * f } else { f },
                h,
                ffn_in_bias(cfg),
            );
            linear(&mut t, &l.ffn_out, h, f, cfg.mlp_bias);
            norm(&mut t, &l.ffn_norm);
        }
        if self.family == Family::ModernBert {
            norm(&mut t, &self.key("final_norm"));
        }
        match task {
            Task::HiddenStates => {}
            Task::MaskedLm => {
                linear(&mut t, self.lm_dense(), h, h, cfg.head_bias);
                norm(&mut t, self.lm_norm);
                if !cfg.tie_word_embeddings {
                    t.push((self.lm_decoder().into(), vec![cfg.vocab_size, h]));
                }
                if cfg.decoder_bias {
                    t.push((self.lm_bias().into(), vec![cfg.vocab_size]));
                }
            }
            Task::SequenceClassification { labels } => {
                let classifier = match self.family {
                    Family::MpNet => {
                        linear(&mut t, "classifier.dense", h, h, true);
                        "classifier.out_proj"
                    }
                    Family::DistilBert => {
                        linear(&mut t, "pre_classifier", h, h, true);
                        "classifier"
                    }
                    Family::Gte => {
                        linear(&mut t, &self.key("pooler.dense"), h, h, true);
                        "classifier"
                    }
                    Family::ModernBert => {
                        linear(&mut t, "head.dense", h, h, cfg.head_bias);
                        norm(&mut t, "head.norm");
                        "classifier"
                    }
                };
                linear(&mut t, classifier, labels, h, true);
            }
            Task::TokenClassification { labels } => {
                if self.family == Family::ModernBert {
                    linear(&mut t, "head.dense", h, h, cfg.head_bias);
                    norm(&mut t, "head.norm");
                }
                linear(&mut t, "classifier", labels, h, true);
            }
        }
        t
    }

    /// Checks the checkpoint against [`Self::tensors`] in both directions:
    /// each must be there with its shape, and any other tensor must have a
    /// reason to go unread. Returns those, with the reason.
    pub fn check(
        &self,
        cfg: &TextEncoderConfig,
        task: Task,
        w: &WeightMap,
    ) -> Result<Vec<(String, &'static str)>> {
        let read = self.tensors(cfg, task);
        for (name, shape) in &read {
            match w.get(name) {
                None => bail!("the checkpoint has no {name} {shape:?}"),
                Some((_, got)) => ensure!(got == shape, "{name} is {got:?}, expected {shape:?}"),
            }
        }
        let read: std::collections::HashSet<&str> = read.iter().map(|(n, _)| n.as_str()).collect();
        let (mut unread, mut unknown) = (Vec::new(), Vec::new());
        for name in w.keys().filter(|k| !read.contains(k)) {
            match self.why_unread(cfg, name) {
                Some(why) => unread.push((name.to_string(), why)),
                None => unknown.push(name),
            }
        }
        unknown.sort_unstable();
        ensure!(
            unknown.is_empty(),
            "{} tensors do not belong to a {:?} model, e.g. {:?}",
            unknown.len(),
            self.family,
            &unknown[..unknown.len().min(4)]
        );
        let (copy, of) = (self.lm_decoder(), self.word_table());
        if task == Task::MaskedLm && unread.iter().any(|(n, _)| n == copy) {
            ensure!(
                w.get(copy) == w.get(&of),
                "{copy} is tied to {of} but differs from it"
            );
        }
        unread.sort_unstable();
        Ok(unread)
    }

    fn why_unread(&self, cfg: &TextEncoderConfig, name: &str) -> Option<&'static str> {
        if let Some(rest) = name.strip_prefix(self.prefix) {
            if rest == "embeddings.position_ids" || rest.ends_with("rotary_emb.inv_freq") {
                return Some("a buffer, recomputed");
            }
            if rest.starts_with("pooler.dense.") && self.family != Family::ModernBert {
                return Some("the pooler, which this task does not use");
            }
        }
        if name == self.lm_decoder() && cfg.tie_word_embeddings {
            return Some("a copy of the word table");
        }
        if name == "lm_head.bias" && self.lm_bias != name {
            return Some("superseded by lm_head.decoder.bias");
        }
        let heads: &[&str] = match self.family {
            Family::MpNet | Family::Gte => &["lm_head.", "classifier.", "qa_outputs."],
            Family::DistilBert => &["vocab_", "pre_classifier.", "classifier.", "qa_outputs."],
            Family::ModernBert => &["head.", "decoder.", "classifier.", "qa_outputs."],
        };
        heads
            .iter()
            .any(|p| name.starts_with(p))
            .then_some("the head of another task")
    }
}

/// GTE's gated up-projection has no bias although its down-projection has.
pub(crate) fn ffn_in_bias(cfg: &TextEncoderConfig) -> bool {
    cfg.mlp_bias && cfg.family != Family::Gte
}
