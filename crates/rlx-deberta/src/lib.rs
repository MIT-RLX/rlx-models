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

//! DeBERTa-v2 / v3 encoders (`model_type: deberta-v2`) on RLX — e.g.
//! `knowledgator/EdgeCoder-31M` and `knowledgator/EdgeCoder-Multilingual-61M`.
//!
//! ```text
//!   tokens ─► table rows (host gather; + position / type rows if present)
//!          ─► embed_proj (factorized tables) ─► LayerNorm
//!          ─► L × [ disentangled self-attention ─► LN ─► GELU FFN ─► LN ]
//!          ─► last hidden state  [n, hidden]   (mean pool → feature vector)
//! ```
//!
//! Disentangled attention adds two relative-position terms to the content
//! score, content→position and position→content, read from one shared table
//! through log-bucketed distances ([`rel_pos`]). The graph is
//! [`flow::build_encoder`].
//!
//! Both checkpoint layouts load: a bare `DebertaV2Model` and a pre-training /
//! task checkpoint whose encoder sits under `deberta.` (EdgeCoder-Multilingual
//! also ships its ELECTRA generator, RTD head and window head; they are not
//! read).

#[cfg(feature = "tokenizer")]
pub mod cli;
pub mod config;
#[cfg(feature = "export")]
pub mod export;
pub mod flow;
pub mod rel_pos;
#[cfg(feature = "train")]
pub mod train;

use std::collections::HashMap;
use std::path::PathBuf;

use anyhow::{Result, anyhow, bail};
use rlx_core::flow_bridge::WeightLoaderSource;
use rlx_core::{AssetSource, SafetensorsSource, TensorRows};
use rlx_runtime::{CompiledGraph, Device};

pub use config::{Act, DebertaConfig, Version};
pub use flow::{
    Attention, Build, DebertaKeys, Head, MASKED, Skew, build, build_encoder, build_encoder_with,
};
pub use rel_pos::{RelIndex, log_bucket_position, relative_position};

/// Above this many tokens, sequences pad to a multiple of it; at or below,
/// to 16, 32 or 64 ([`padded_len`]). A range of lengths shares one graph.
pub const SEQ_BUCKET: usize = 64;

/// The compiled length `tokens` runs at: 16, 32 or 64, then the next
/// multiple of [`SEQ_BUCKET`]. Short inputs are the common case for an
/// encoder, and padding them to 64 doubled the work at 32 tokens (a 32 × 32
/// batch ran at 0.64× HF's speed on x86 CPU, HF padding only to 32).
pub fn padded_len(tokens: usize) -> usize {
    match tokens {
        0..=16 => 16,
        17..=32 => 32,
        _ => tokens.div_ceil(SEQ_BUCKET) * SEQ_BUCKET,
    }
}

/// Default most sequences in one forward pass ([`Deberta::with_max_batch`]).
pub const MAX_BATCH: usize = 32;

/// Default most padded tokens (`batch · seq`) in one forward pass
/// ([`Deberta::with_batch_tokens`]). The position products are
/// `[B·H, S, 2S − 1]`, so long sequences batch less: 32 × 128, 8 × 512 or
/// 2 × 2048.
pub const BATCH_TOKENS: usize = 4096;

/// One input sequence: token ids and each token's segment (`token_types`;
/// empty = all 0). The segments matter only for a checkpoint with a
/// token-type table (`type_vocab_size > 0`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Encoded {
    pub ids: Vec<u32>,
    pub token_types: Vec<u32>,
}

impl From<Vec<u32>> for Encoded {
    fn from(ids: Vec<u32>) -> Self {
        Self {
            ids,
            token_types: Vec::new(),
        }
    }
}

/// A loaded DeBERTa / DeBERTa-v2 encoder, with its task head if it has one.
pub struct Deberta {
    weights: SafetensorsSource,
    keys: DebertaKeys,
    /// Token table, gathered on the host so the vocabulary (most of a small
    /// encoder's weights: 32M of EdgeCoder-Multilingual's 61M) is in no
    /// compiled graph.
    embed: TensorRows,
    positions: Option<TensorRows>,
    /// Token-type table, when the checkpoint has one.
    token_types: Option<TensorRows>,
    /// The checkpoint's own head ([`Head::detect`]).
    head: Head,
    /// Its masked-LM head, whatever its `architectures` ([`Head::masked_lm`]).
    masked_lm: Option<Head>,
    /// Every tensor name in the checkpoint.
    names: std::collections::HashSet<String>,
    cfg: DebertaConfig,
    device: Device,
    /// `None`: [`Attention::for_device`] per compiled length.
    attention: Option<Attention>,
    /// `None`: [`Skew::for_device`].
    skew: Option<Skew>,
    max_batch: usize,
    batch_tokens: usize,
    /// Keyed by (head, batch, padded length).
    compiled: HashMap<(Head, usize, usize), CompiledGraph>,
    /// `None` when the checkpoint has no `tokenizer.json`.
    #[cfg(feature = "tokenizer")]
    tokenizer: Option<tokenizers::Tokenizer>,
}

impl Deberta {
    /// Open a checkpoint directory (`config.json`, `model.safetensors`,
    /// `tokenizer.json`).
    pub fn open(dir: impl Into<PathBuf>, device: Device) -> Result<Self> {
        Self::open_source(&AssetSource::dir(dir.into()), device)
    }

    /// Open from any [`AssetSource`] under the checkpoint's own file names.
    pub fn open_source(src: &AssetSource, device: Device) -> Result<Self> {
        let cfg = DebertaConfig::from_json_str(&src.read_to_string("config.json")?)?;
        let weights = if src.exists("model.safetensors") || !src.exists("pytorch_model.bin") {
            SafetensorsSource::from_asset(src, "model.safetensors")?
        } else {
            torch_checkpoint(src)?
        };
        let names = weights.loader()?.remaining_keys();
        let keys = DebertaKeys::detect(|k| names.iter().any(|n| n == k))?;
        let positions = cfg
            .position_biased_input
            .then(|| TensorRows::open(&weights, &keys.key("embeddings.position_embeddings.weight")))
            .transpose()?;
        let token_types = (cfg.type_vocab_size > 0)
            .then(|| {
                TensorRows::open(
                    &weights,
                    &keys.key("embeddings.token_type_embeddings.weight"),
                )
            })
            .transpose()?;
        let names: std::collections::HashSet<String> = names.into_iter().collect();
        let rows = |name: &str| -> Option<usize> {
            if !names.contains(name) {
                return None;
            }
            weights
                .loader()
                .ok()?
                .take(name)
                .ok()
                .map(|(_, shape)| shape[0])
        };
        let head = Head::detect(&cfg, rows)?;
        let masked_lm = Head::masked_lm(rows);
        #[cfg(feature = "tokenizer")]
        let tokenizer = match src.read("tokenizer.json") {
            Ok(bytes) => {
                let mut t = tokenizers::Tokenizer::from_bytes(bytes)
                    .map_err(|e| anyhow!("deberta: load tokenizer.json: {e}"))?;
                // `transformers` pads and truncates per call, not as the file
                // says (a SQuAD checkpoint's pads every text to 384).
                t.with_padding(None);
                t.with_truncation(None)
                    .map_err(|e| anyhow!("deberta: tokenizer.json truncation: {e}"))?;
                Some(t)
            }
            Err(_) => None,
        };
        Ok(Self {
            embed: TensorRows::open(&weights, &keys.word_embeddings())?,
            weights,
            keys,
            positions,
            token_types,
            head,
            masked_lm,
            names,
            cfg,
            device,
            attention: None,
            skew: None,
            max_batch: MAX_BATCH,
            batch_tokens: BATCH_TOKENS,
            compiled: HashMap::new(),
            #[cfg(feature = "tokenizer")]
            tokenizer,
        })
    }

    /// Emit the attention as `attention` at every length instead of the
    /// device's default ([`Attention::for_device`]). Graphs compiled so far
    /// are dropped.
    pub fn with_attention(mut self, attention: Attention) -> Self {
        self.attention = Some(attention);
        self.compiled.clear();
        self
    }

    /// Skew the position products as `skew` instead of the device's default
    /// ([`Skew::for_device`]). Graphs compiled so far are dropped.
    pub fn with_skew(mut self, skew: Skew) -> Self {
        self.skew = Some(skew);
        self.compiled.clear();
        self
    }

    /// At most `n` sequences per forward pass (rounded down to a power of two;
    /// 1 runs every sequence alone). Graphs compiled so far are dropped.
    pub fn with_max_batch(mut self, n: usize) -> Self {
        self.max_batch = 1 << n.max(1).ilog2();
        self.compiled.clear();
        self
    }

    /// At most `tokens` padded tokens (`batch · seq`) per forward pass. A
    /// sequence longer than that still runs, alone.
    pub fn with_batch_tokens(mut self, tokens: usize) -> Self {
        self.batch_tokens = tokens.max(1);
        self
    }

    /// Compile now the graph a pass of `sequences` sequences of up to
    /// `tokens` tokens with `head` uses, so the first such call does not
    /// wait for it. Compiling dominates a short text's first call (200-400
    /// ms for EdgeCoder, against 6-30 ms a pass), and every (head, batch
    /// bucket, length bucket) is its own graph.
    pub fn warm(&mut self, head: Head, sequences: usize, tokens: usize) -> Result<()> {
        let key = (
            head,
            batch_bucket(sequences.max(1), self.max_batch),
            Self::padded(tokens.max(1)),
        );
        if !self.compiled.contains_key(&key) {
            let compiled = self.compile(key.0, key.1, key.2)?;
            self.compiled.insert(key, compiled);
        }
        Ok(())
    }

    /// The attention form a graph for `tokens` tokens uses.
    pub fn attention_for(&self, tokens: usize) -> Attention {
        self.attention
            .unwrap_or_else(|| Attention::for_device(self.device, Self::padded(tokens)))
    }

    /// The skew form asked for ([`Skew::Gather`] still falls back to
    /// [`Skew::Reshape`] past 2896 tokens).
    pub fn skew(&self) -> Skew {
        self.skew.unwrap_or_else(|| Skew::for_device(self.device))
    }

    /// `tokens` rounded up to the compiled bucket.
    fn padded(tokens: usize) -> usize {
        padded_len(tokens)
    }

    pub fn config(&self) -> &DebertaConfig {
        &self.cfg
    }

    /// Hidden width of the output states.
    pub fn dim(&self) -> usize {
        self.cfg.hidden_size
    }

    /// Last hidden state, `[ids.len() · hidden]` row-major.
    pub fn hidden_states(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        Ok(self.hidden_states_batch(&[ids])?.remove(0))
    }

    /// [`Self::hidden_states`] of every sequence, in input order. Sequences
    /// are sorted by length and run in groups of up to
    /// [`Self::with_max_batch`] and [`Self::with_batch_tokens`], each padded
    /// to its longest member's bucket, so short texts do not pay for long ones.
    pub fn hidden_states_batch<S: AsRef<[u32]>>(&mut self, seqs: &[S]) -> Result<Vec<Vec<f32>>> {
        self.forward(&encoded(seqs), Head::None)
    }

    /// The head the checkpoint carries ([`Head::detect`]): a sequence or
    /// token classifier, or [`Head::None`].
    pub fn head(&self) -> Head {
        self.head
    }

    /// The label names (`id2label`) of a classifier, by index.
    pub fn labels(&self) -> &[String] {
        &self.cfg.labels
    }

    /// The checkpoint has the replaced-token-detection head
    /// ([`Head::ReplacedTokenDetection`], e.g. EdgeCoder-Multilingual-61M).
    pub fn has_rtd_head(&self) -> bool {
        self.names.contains("rtd_head.classifier.weight")
    }

    /// Sequence-classification logits `[labels]` of every sequence, for a
    /// `*ForSequenceClassification` checkpoint.
    pub fn classify_batch(&mut self, seqs: &[Encoded]) -> Result<Vec<Vec<f32>>> {
        match self.head {
            Head::SequenceClassification { .. } => self.forward(seqs, self.head),
            other => bail!("deberta: not a sequence classifier (head {other:?})"),
        }
    }

    /// Token-classification logits of every sequence, `[n · labels]`
    /// row-major, for a `*ForTokenClassification` checkpoint.
    pub fn tag_batch(&mut self, seqs: &[Encoded]) -> Result<Vec<Vec<f32>>> {
        match self.head {
            Head::TokenClassification { .. } => self.forward(seqs, self.head),
            other => bail!("deberta: not a token classifier (head {other:?})"),
        }
    }

    /// Replaced-token-detection logits `[n]` of every sequence: positive
    /// means the head takes the token for a replacement. Needs the
    /// `rtd_head.*` tensors ([`Self::has_rtd_head`]).
    pub fn replaced_token_logits_batch<S: AsRef<[u32]>>(
        &mut self,
        seqs: &[S],
    ) -> Result<Vec<Vec<f32>>> {
        if !self.has_rtd_head() {
            bail!("deberta: the checkpoint has no replaced-token-detection head (rtd_head.*)");
        }
        self.forward(&encoded(seqs), Head::ReplacedTokenDetection)
    }

    /// Start and end logits `[n]` of every sequence, for a
    /// `*ForQuestionAnswering` checkpoint (`qa_outputs` with 2 labels).
    pub fn answer_batch(&mut self, seqs: &[Encoded]) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
        let Head::QuestionAnswering { labels: 2 } = self.head else {
            bail!(
                "deberta: not a 2-label question-answering model (head {:?})",
                self.head
            );
        };
        Ok(self
            .forward(seqs, self.head)?
            .into_iter()
            .map(|y| {
                (
                    y.iter().step_by(2).copied().collect(),
                    y.iter().skip(1).step_by(2).copied().collect(),
                )
            })
            .collect())
    }

    /// One logit per choice of every question, for a `*ForMultipleChoice`
    /// checkpoint. Each question gives its (prompt, choice) sequences.
    pub fn choose_batch(&mut self, questions: &[Vec<Encoded>]) -> Result<Vec<Vec<f32>>> {
        if self.head != Head::MultipleChoice {
            bail!(
                "deberta: not a multiple-choice model (head {:?})",
                self.head
            );
        }
        let flat: Vec<Encoded> = questions.iter().flatten().cloned().collect();
        let mut scores = self
            .forward(&flat, Head::MultipleChoice)?
            .into_iter()
            .map(|v| v[0]);
        Ok(questions
            .iter()
            .map(|q| scores.by_ref().take(q.len()).collect())
            .collect())
    }

    /// The masked-LM head the checkpoint has (`cls.predictions.*` or
    /// `lm_predictions.lm_head.*`), whatever its `architectures` say:
    /// `microsoft/deberta-base` ships one under a bare `DebertaModel`.
    pub fn masked_lm(&self) -> Option<Head> {
        self.masked_lm
    }

    /// Masked-LM logits `[n · vocab]` of every sequence ([`Self::masked_lm`]).
    pub fn masked_lm_logits_batch<S: AsRef<[u32]>>(&mut self, seqs: &[S]) -> Result<Vec<Vec<f32>>> {
        let head = self
            .masked_lm
            .ok_or_else(|| anyhow!("deberta: the checkpoint has no masked-LM head"))?;
        self.forward(&encoded(seqs), head)
    }

    /// `head`'s output for every sequence, in input order, batched as
    /// [`Self::hidden_states_batch`]: per sequence `[n · hidden]`
    /// ([`Head::None`]), `[labels]`, `[n · labels]` or `[n]`.
    pub fn forward(&mut self, seqs: &[Encoded], head: Head) -> Result<Vec<Vec<f32>>> {
        let mut out: Vec<Vec<f32>> = vec![Vec::new(); seqs.len()];
        for group in self.groups(seqs)? {
            let members: Vec<&Encoded> = group.iter().map(|&i| &seqs[i]).collect();
            let (key, inputs) = self.prepare(&members, head)?;
            let refs: Vec<(&str, &[f32])> =
                inputs.iter().map(|(k, v)| (*k, v.as_slice())).collect();
            let compiled = self.compiled.get_mut(&key).expect("compiled by prepare");
            let y = compiled.run(&refs);
            self.finish(y, &members, &group, key, &mut out)?;
        }
        Ok(out)
    }

    /// [`Self::forward`] with each pass read back asynchronously (wasm32
    /// only): required on WebGPU in a browser, where a synchronous readback
    /// cannot complete; works on every browser backend.
    #[cfg(target_family = "wasm")]
    pub async fn forward_async(&mut self, seqs: &[Encoded], head: Head) -> Result<Vec<Vec<f32>>> {
        let mut out: Vec<Vec<f32>> = vec![Vec::new(); seqs.len()];
        for group in self.groups(seqs)? {
            let members: Vec<&Encoded> = group.iter().map(|&i| &seqs[i]).collect();
            let (key, inputs) = self.prepare(&members, head)?;
            let refs: Vec<(&str, &[f32])> =
                inputs.iter().map(|(k, v)| (*k, v.as_slice())).collect();
            let compiled = self.compiled.get_mut(&key).expect("compiled by prepare");
            let y = compiled
                .run_async(&refs)
                .await
                .map_err(|e| anyhow!("deberta: {e}"))?;
            self.finish(y, &members, &group, key, &mut out)?;
        }
        Ok(out)
    }

    /// [`Self::embed_batch`] through [`Self::forward_async`] (wasm32 only).
    #[cfg(target_family = "wasm")]
    pub async fn embed_batch_async<S: AsRef<[u32]>>(
        &mut self,
        seqs: &[S],
    ) -> Result<Vec<Vec<f32>>> {
        let h = self.cfg.hidden_size;
        Ok(self
            .forward_async(&encoded(seqs), Head::None)
            .await?
            .into_iter()
            .map(|hidden| {
                let mut v = mean_pool(&hidden, h);
                l2_normalize(&mut v);
                v
            })
            .collect())
    }

    /// The forward passes for `seqs`: sequence indices, each group sorted by
    /// length and as large as the batch budgets allow.
    fn groups(&self, seqs: &[Encoded]) -> Result<Vec<Vec<usize>>> {
        for (i, s) in seqs.iter().enumerate() {
            let n = s.ids.len();
            if n == 0 {
                bail!("deberta: sequence {i} is empty");
            }
            if !s.token_types.is_empty() && s.token_types.len() != n {
                bail!(
                    "deberta: sequence {i} has {n} ids and {} token types",
                    s.token_types.len()
                );
            }
            if self.cfg.position_biased_input && n > self.cfg.max_position_embeddings {
                bail!(
                    "deberta: sequence {i} has {n} tokens, past max_position_embeddings {} \
                     (absolute positions)",
                    self.cfg.max_position_embeddings
                );
            }
        }
        let mut order: Vec<usize> = (0..seqs.len()).collect();
        order.sort_by_key(|&i| seqs[i].ids.len());
        let mut groups = Vec::new();
        let mut start = 0;
        while start < order.len() {
            // Grow the group while its padded batch still fits the budgets;
            // sorted ascending, so the last member sets the length.
            let mut end = start + 1;
            while end < order.len() {
                let rows = batch_bucket(end + 1 - start, self.max_batch);
                let seq = Self::padded(seqs[order[end]].ids.len());
                if end + 1 - start > self.max_batch || rows * seq > self.batch_tokens {
                    break;
                }
                end += 1;
            }
            groups.push(order[start..end].to_vec());
            start = end;
        }
        Ok(groups)
    }

    /// One pass's graph (compiled if new) and inputs, for `group` (ascending
    /// length).
    #[allow(clippy::type_complexity)]
    fn prepare(
        &mut self,
        group: &[&Encoded],
        head: Head,
    ) -> Result<((Head, usize, usize), Vec<(&'static str, Vec<f32>)>)> {
        let seq = Self::padded(group.iter().map(|s| s.ids.len()).max().unwrap_or(1));
        let rows = batch_bucket(group.len(), self.max_batch);
        let inputs = self.inputs(group, rows, seq)?;
        let key = (head, rows, seq);
        if !self.compiled.contains_key(&key) {
            let compiled = self.compile(head, rows, seq)?;
            self.compiled.insert(key, compiled);
        }
        Ok((key, inputs))
    }

    /// Split a pass's output `y` into its sequences' rows, into `out` at
    /// their input positions `at`.
    fn finish(
        &self,
        y: Vec<Vec<f32>>,
        group: &[&Encoded],
        at: &[usize],
        (head, _, seq): (Head, usize, usize),
        out: &mut [Vec<f32>],
    ) -> Result<()> {
        let y = y
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("deberta: graph produced no output"))?;
        // Per-token width of the output, or the whole row for a sequence head.
        let per_token = match head {
            Head::None => self.cfg.hidden_size,
            Head::TokenClassification { labels } | Head::QuestionAnswering { labels } => labels,
            Head::ReplacedTokenDetection => 1,
            Head::MaskedLm { .. } => self.cfg.vocab_size,
            Head::SequenceClassification { labels } => {
                for (r, &i) in at.iter().enumerate() {
                    out[i] = y[r * labels..(r + 1) * labels].to_vec();
                }
                return Ok(());
            }
            Head::MultipleChoice => {
                for (r, &i) in at.iter().enumerate() {
                    out[i] = vec![y[r]];
                }
                return Ok(());
            }
        };
        for (r, (s, &i)) in group.iter().zip(at).enumerate() {
            out[i] = y[r * seq * per_token..(r * seq + s.ids.len()) * per_token].to_vec();
        }
        Ok(())
    }

    /// Mean of the last hidden state over the tokens, L2-normalized — the
    /// pooling the EdgeCoder card uses for its embedding fine-tunes. The base
    /// checkpoints are not trained as embedders.
    pub fn embed_ids(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        Ok(self.embed_batch(&[ids])?.remove(0))
    }

    /// [`Self::embed_ids`] of every sequence, batched as
    /// [`Self::hidden_states_batch`].
    pub fn embed_batch<S: AsRef<[u32]>>(&mut self, seqs: &[S]) -> Result<Vec<Vec<f32>>> {
        let h = self.cfg.hidden_size;
        Ok(self
            .hidden_states_batch(seqs)?
            .into_iter()
            .map(|hidden| {
                let mut v = mean_pool(&hidden, h);
                l2_normalize(&mut v);
                v
            })
            .collect())
    }

    #[cfg(feature = "tokenizer")]
    fn tokenizer(&self) -> Result<&tokenizers::Tokenizer> {
        self.tokenizer
            .as_ref()
            .ok_or_else(|| anyhow!("deberta: the checkpoint has no tokenizer.json"))
    }

    /// Token ids as the HF tokenizer produces them (`[CLS] … [SEP]`).
    #[cfg(feature = "tokenizer")]
    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .tokenizer()?
            .encode(text, true)
            .map_err(|e| anyhow!("deberta: tokenize: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    /// The id of token `piece` in the vocabulary.
    #[cfg(feature = "tokenizer")]
    pub fn token_id(&self, piece: &str) -> Option<u32> {
        self.tokenizer.as_ref()?.token_to_id(piece)
    }

    /// The token `id`'s piece in the vocabulary.
    #[cfg(feature = "tokenizer")]
    pub fn token_text(&self, id: u32) -> Option<String> {
        self.tokenizer.as_ref()?.id_to_token(id)
    }

    /// A text pair as the HF tokenizer joins it (`[CLS] a [SEP] b [SEP]`),
    /// with its segments: what a cross-encoder or an NLI classifier takes.
    #[cfg(feature = "tokenizer")]
    pub fn tokenize_pair(&self, a: &str, b: &str) -> Result<Encoded> {
        let enc = self
            .tokenizer()?
            .encode((a, b), true)
            .map_err(|e| anyhow!("deberta: tokenize: {e}"))?;
        Ok(Encoded {
            ids: enc.get_ids().to_vec(),
            token_types: enc.get_type_ids().to_vec(),
        })
    }

    /// A SQuAD-style example: `(question, context)` tokenized as a pair,
    /// and the token span of the answer at character `answer_start` of the
    /// context, `answer_len` characters long (`None` when no context token
    /// covers it).
    #[cfg(feature = "tokenizer")]
    pub fn answer_span(
        &self,
        question: &str,
        context: &str,
        answer_start: usize,
        answer_len: usize,
    ) -> Result<(Encoded, Option<(usize, usize)>)> {
        let enc = self
            .tokenizer()?
            .encode((question, context), true)
            .map_err(|e| anyhow!("deberta: tokenize: {e}"))?;
        // Character offsets → byte offsets, as the tokenizer reports them.
        let byte = |c: usize| {
            context
                .char_indices()
                .nth(c)
                .map_or(context.len(), |(b, _)| b)
        };
        let (first, last) = (
            byte(answer_start),
            byte(answer_start + answer_len.max(1)) - 1,
        );
        let (mut start, mut end) = (None, None);
        for (i, (seq, &(a, b))) in enc
            .get_sequence_ids()
            .iter()
            .zip(enc.get_offsets())
            .enumerate()
        {
            if *seq != Some(1) || a == b {
                continue;
            }
            if start.is_none() && b > first {
                start = Some(i);
            }
            if a <= last {
                end = Some(i);
            }
        }
        let encoded = Encoded {
            ids: enc.get_ids().to_vec(),
            token_types: enc.get_type_ids().to_vec(),
        };
        Ok((encoded, start.zip(end).filter(|(s, e)| s <= e)))
    }

    /// [`Self::classify_batch`] of every text.
    #[cfg(feature = "tokenizer")]
    pub fn classify_texts<T: AsRef<str>>(&mut self, texts: &[T]) -> Result<Vec<Vec<f32>>> {
        let seqs = texts
            .iter()
            .map(|t| Ok(self.tokenize(t.as_ref())?.into()))
            .collect::<Result<Vec<Encoded>>>()?;
        self.classify_batch(&seqs)
    }

    /// [`Self::classify_batch`] of every `(text, text_pair)`.
    #[cfg(feature = "tokenizer")]
    pub fn classify_pairs<A: AsRef<str>, B: AsRef<str>>(
        &mut self,
        pairs: &[(A, B)],
    ) -> Result<Vec<Vec<f32>>> {
        let seqs = pairs
            .iter()
            .map(|(a, b)| self.tokenize_pair(a.as_ref(), b.as_ref()))
            .collect::<Result<Vec<_>>>()?;
        self.classify_batch(&seqs)
    }

    /// The `top` likeliest tokens `(text, probability)` at each mask token
    /// of every text ([`Self::masked_lm_logits_batch`]).
    #[cfg(feature = "tokenizer")]
    pub fn fill_mask<T: AsRef<str>>(
        &mut self,
        texts: &[T],
        top: usize,
    ) -> Result<Vec<Vec<Vec<(String, f32)>>>> {
        let tok = self.tokenizer()?;
        let mask = tok
            .token_to_id("[MASK]")
            .ok_or_else(|| anyhow!("deberta: the tokenizer has no [MASK] token"))?;
        let ids = texts
            .iter()
            .map(|t| self.tokenize(t.as_ref()))
            .collect::<Result<Vec<_>>>()?;
        let logits = self.masked_lm_logits_batch(&ids)?;
        let v = self.cfg.vocab_size;
        let mut out = Vec::new();
        for (ids, l) in ids.iter().zip(&logits) {
            let mut at = Vec::new();
            for (i, _) in ids.iter().enumerate().filter(|&(_, &t)| t == mask) {
                let row = &l[i * v..(i + 1) * v];
                let m = row.iter().cloned().fold(f32::MIN, f32::max);
                let z: f32 = row.iter().map(|x| (x - m).exp()).sum();
                let mut idx: Vec<usize> = (0..v).collect();
                idx.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
                at.push(
                    idx.into_iter()
                        .take(top)
                        .map(|t| {
                            let text = self
                                .tokenizer()?
                                .decode(&[t as u32], true)
                                .unwrap_or_default();
                            Ok((text, (row[t] - m).exp() / z))
                        })
                        .collect::<Result<Vec<_>>>()?,
                );
            }
            out.push(at);
        }
        Ok(out)
    }

    /// The likeliest answer span of every (question, context) pair:
    /// `(text, start token, end token, score)` with `start ≤ end` within
    /// `max_tokens` and inside the context (the second segment).
    #[cfg(feature = "tokenizer")]
    pub fn answer_texts<Q: AsRef<str>, C: AsRef<str>>(
        &mut self,
        pairs: &[(Q, C)],
        max_tokens: usize,
    ) -> Result<Vec<(String, usize, usize, f32)>> {
        let seqs = pairs
            .iter()
            .map(|(q, c)| self.tokenize_pair(q.as_ref(), c.as_ref()))
            .collect::<Result<Vec<_>>>()?;
        let logits = self.answer_batch(&seqs)?;
        let mut out = Vec::new();
        for (s, (start, end)) in seqs.iter().zip(&logits) {
            // The context: after the first separator, before the last token.
            let sep = self.tokenizer()?.token_to_id("[SEP]");
            let first = s
                .ids
                .iter()
                .position(|&t| Some(t) == sep)
                .map_or(1, |p| p + 1);
            let last = s.ids.len().saturating_sub(1);
            let mut best = (first, first, f32::MIN);
            for i in first..last {
                for j in i..last.min(i + max_tokens) {
                    let score = start[i] + end[j];
                    if score > best.2 {
                        best = (i, j, score);
                    }
                }
            }
            let text = self
                .tokenizer()?
                .decode(&s.ids[best.0..=best.1], true)
                .map_err(|e| anyhow!("deberta: decode: {e}"))?;
            out.push((text.trim().to_string(), best.0, best.1, best.2));
        }
        Ok(out)
    }

    /// [`Self::tag_batch`] of every text, with each text's token ids.
    #[cfg(feature = "tokenizer")]
    pub fn tag_texts<T: AsRef<str>>(&mut self, texts: &[T]) -> Result<Vec<(Vec<u32>, Vec<f32>)>> {
        let seqs = texts
            .iter()
            .map(|t| Ok(self.tokenize(t.as_ref())?.into()))
            .collect::<Result<Vec<Encoded>>>()?;
        let logits = self.tag_batch(&seqs)?;
        Ok(seqs.into_iter().map(|s| s.ids).zip(logits).collect())
    }

    #[cfg(feature = "tokenizer")]
    pub fn embed_text(&mut self, text: &str) -> Result<Vec<f32>> {
        let ids = self.tokenize(text)?;
        self.embed_ids(&ids)
    }

    /// [`Self::embed_text`] of every text, batched.
    #[cfg(feature = "tokenizer")]
    pub fn embed_texts<T: AsRef<str>>(&mut self, texts: &[T]) -> Result<Vec<Vec<f32>>> {
        let ids = texts
            .iter()
            .map(|t| self.tokenize(t.as_ref()))
            .collect::<Result<Vec<_>>>()?;
        self.embed_batch(&ids)
    }

    /// Graph inputs for `group` in a `rows × seq` graph. Rows past the group
    /// are all padding (zero embeddings, every key masked); their outputs are
    /// never read.
    fn inputs(
        &self,
        group: &[&Encoded],
        rows: usize,
        seq: usize,
    ) -> Result<Vec<(&'static str, Vec<f32>)>> {
        let e = self.cfg.embedding_size;
        let mut embeds = vec![0f32; rows * seq * e];
        let mut key_bias = vec![MASKED; rows * seq];
        for (r, s) in group.iter().enumerate() {
            let n = s.ids.len();
            let row = &mut embeds[r * seq * e..(r * seq + n) * e];
            row.copy_from_slice(&self.embed.gather(&s.ids)?);
            if let Some(pos) = &self.positions {
                let pids: Vec<u32> = (0..n as u32).collect();
                for (x, p) in row.iter_mut().zip(pos.gather(&pids)?) {
                    *x += p;
                }
            }
            if let Some(table) = &self.token_types {
                let types = if s.token_types.is_empty() {
                    vec![0; n]
                } else {
                    s.token_types.clone()
                };
                for (x, t) in row.iter_mut().zip(table.gather(&types)?) {
                    *x += t;
                }
            }
            key_bias[r * seq..r * seq + n].fill(0.0);
        }
        let mut inputs = vec![
            (flow::INPUT_EMBEDS, embeds),
            (flow::INPUT_KEY_BIAS, key_bias),
        ];
        if self.cfg.has_position_terms() {
            let rel = RelIndex::new(&self.cfg, seq);
            inputs.push((flow::INPUT_C2P_ROWS, rel.c2p_rows));
            inputs.push((flow::INPUT_P2C_ROWS, rel.p2c_rows));
        }
        Ok(inputs)
    }

    fn compile(&self, head: Head, rows: usize, seq: usize) -> Result<CompiledGraph> {
        let mut loader = self.weights.loader()?;
        let b = Build {
            batch: rows,
            seq,
            attention: self.attention_for(seq),
            skew: self.skew(),
            head,
            ..Build::new(seq)
        };
        let built = flow::build(
            &self.cfg,
            &self.keys,
            &mut WeightLoaderSource(&mut *loader),
            &b,
        )?;
        rlx_core::flow_util::compile_built(built, self.device)
    }
}

/// `pytorch_model.bin` (read with `rlx-torch-ckpt`, no pickle code run) as
/// an in-memory f32 safetensors image, so the rest of the crate reads one
/// format. `microsoft/deberta-base` and its fine-tunes ship only this.
pub(crate) fn torch_checkpoint(src: &AssetSource) -> Result<SafetensorsSource> {
    let pt = rlx_torch_ckpt::PtModel::from_bytes(src.read_vec("pytorch_model.bin")?)
        .map_err(|e| anyhow!("deberta: pytorch_model.bin: {e}"))?;
    let tensors = pt
        .names()
        .into_iter()
        .map(|name| {
            let t = pt
                .tensor(&name)
                .map_err(|e| anyhow!("deberta: pytorch_model.bin {name}: {e}"))?;
            Ok((name, t.data, t.shape))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(SafetensorsSource::Bytes(
        safetensors_bytes(&tensors)?.into(),
    ))
}

/// `(name, f32 data, shape)` tensors as a safetensors file's bytes.
pub(crate) fn safetensors_bytes(tensors: &[(String, Vec<f32>, Vec<usize>)]) -> Result<Vec<u8>> {
    let mut header = serde_json::Map::new();
    let mut body: Vec<u8> = Vec::new();
    for (name, data, shape) in tensors {
        let start = body.len();
        body.extend(data.iter().flat_map(|x| x.to_le_bytes()));
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, body.len()]}),
        );
    }
    let mut head = serde_json::to_vec(&header)?;
    head.resize(head.len().div_ceil(8) * 8, b' ');
    let mut file = Vec::with_capacity(8 + head.len() + body.len());
    file.extend((head.len() as u64).to_le_bytes());
    file.extend(head);
    file.extend(body);
    Ok(file)
}

/// Id-only sequences as [`Encoded`].
fn encoded<S: AsRef<[u32]>>(seqs: &[S]) -> Vec<Encoded> {
    seqs.iter().map(|s| s.as_ref().to_vec().into()).collect()
}

/// `n` rounded up to a power of two, at most `max` (itself a power of two):
/// a handful of batch sizes cover every group.
fn batch_bucket(n: usize, max: usize) -> usize {
    n.next_power_of_two().min(max)
}

/// Mean over the rows of `[n · width]`.
pub fn mean_pool(hidden: &[f32], width: usize) -> Vec<f32> {
    let n = hidden.len() / width;
    let mut v = vec![0f32; width];
    for row in hidden.chunks(width) {
        v.iter_mut().zip(row).for_each(|(a, b)| *a += b);
    }
    v.iter_mut().for_each(|x| *x /= n.max(1) as f32);
    v
}

/// Cosine similarity of two unit vectors.
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn l2_normalize(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    v.iter_mut().for_each(|x| *x /= n);
}

#[cfg(test)]
mod tests {
    use super::{batch_bucket, padded_len};

    #[test]
    fn buckets() {
        let lens: Vec<usize> = [1, 16, 17, 32, 33, 64, 65, 128, 129, 819]
            .iter()
            .map(|&n| padded_len(n))
            .collect();
        assert_eq!(lens, [16, 16, 32, 32, 64, 64, 128, 128, 192, 832]);
        assert_eq!(
            [1, 2, 3, 5, 31, 32, 33].map(|n| batch_bucket(n, 32)),
            [1, 2, 4, 8, 32, 32, 32]
        );
    }
}
