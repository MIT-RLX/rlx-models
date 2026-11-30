# rlx-deberta

DeBERTa (`model_type: deberta`) and DeBERTa-v2 / v3 (`deberta-v2`) encoders
on RLX, with disentangled relative attention, their task heads, fine-tuning
and `.rlxp` export.

| Checkpoint | Kind | Verified |
|---|---|---|
| [`knowledgator/EdgeCoder-Multilingual-61M`](https://huggingface.co/knowledgator/EdgeCoder-Multilingual-61M) | v3 encoder (16 layers, 251k mDeBERTa-v3 SPM vocab) under `deberta.`, plus an RTD head (read), ELECTRA generator and window head (not read) | hidden states, RTD logits |
| [`knowledgator/EdgeCoder-31M`](https://huggingface.co/knowledgator/EdgeCoder-31M) | bare v3 `DebertaV2Model` (8 layers, 128k vocab) | hidden states, fine-tuning |
| [`cross-encoder/nli-deberta-v3-xsmall`](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall) | v3 `DebertaV2ForSequenceClassification`, 3 NLI labels | logits on text pairs, `score` package |
| [`mukuls9971/pii-deberta-v3-xsmall`](https://huggingface.co/mukuls9971/pii-deberta-v3-xsmall) | v3 `DebertaV2ForTokenClassification`, 71 PII tags | token logits, fine-tuning |
| [`nlpconnect/deberta-v3-xsmall-squad2`](https://huggingface.co/nlpconnect/deberta-v3-xsmall-squad2) | v3 `DebertaV2ForQuestionAnswering` (`pytorch_model.bin` only) | start / end logits, answers, fine-tuning, package |
| [`Peppizza/deberta_v3_finetune_hellaswag`](https://huggingface.co/Peppizza/deberta_v3_finetune_hellaswag) | v3 base `DebertaV2ForMultipleChoice` | choice logits, fine-tuning, package |
| [`microsoft/deberta-base`](https://huggingface.co/microsoft/deberta-base) | v1 `DebertaModel` (`pytorch_model.bin` only) with an `lm_predictions` masked-LM head | hidden states, masked-LM logits, fine-tuning, package |
| [`microsoft/deberta-base-mnli`](https://huggingface.co/microsoft/deberta-base-mnli) | v1 `DebertaForSequenceClassification` | logits on text pairs |

Beyond those, a tiny random checkpoint of every variant (below) is checked
against `transformers`: v1 talking heads, the v2 conv layer (plain and
grouped), every activation listed under "How it maps", absolute positions,
token types, no relative attention, unbucketed distances, separate position
projections.

## Run

```sh
just fetch-edgecoder multilingual-61m        # or 31m
just deberta --weights weights/embed/edgecoder-multilingual-61m \
    --text "The cat sits on the mat." --text "Die Katze sitzt auf der Matte."
just deberta classify --weights weights/cls/nli-deberta-v3-xsmall \
    --text "A man is playing a guitar." --pair "Someone makes music."
just deberta tag --weights weights/cls/pii-deberta-v3-xsmall \
    --text "My name is Anna Kowalska, email anna.k@example.com"
just deberta qa --weights weights/cls/deberta-v3-xsmall-squad2 \
    --text "Who wrote the report?" --pair "The report, written by Maria Lopez, was published."
just deberta choose --weights weights/cls/deberta-v3-hellaswag \
    --text "A woman fills a kettle with water. She" \
    --choice "puts it on the stove to boil." --choice "plants it in the garden."
just deberta fill --weights weights/embed/deberta-base --text "The capital of France is [MASK]."
just deberta rtd --weights weights/embed/edgecoder-multilingual-61m \
    --text "The cat sat on the banana mat."
just features=train deberta finetune --weights weights/embed/edgecoder-31m \
    --task sequence --data train.jsonl --out weights/cls/my-classifier --steps 300
```

The same subcommands run as `rlx-run deberta …` (facade feature `deberta`).

- **`embed`** (the default) prints one mean-pooled, L2-normalized vector per
  text (all texts in one batched call), then the cosine matrix; `--hidden`
  prints the full last hidden state. These are pre-trained encoders
  (replaced-token detection), not embedding models. Mean pooling is how the
  EdgeCoder card fine-tunes them into embedders. On the base checkpoint the
  raw similarities are anisotropic (0.92 between unrelated sentences).
- **`classify`** prints a sequence classifier's label and probabilities per
  text, or per text pair (`--pair` after its `--text`).
- **`tag`** prints a token classifier's label for every token.
- **`rtd`** prints each token's probability of being a replacement, from the
  replaced-token-detection head EdgeCoder-Multilingual-61M ships.
- **`qa`** prints a question-answering model's answer span in each
  context (`--text` the question, `--pair` the context).
- **`choose`** prints a multiple-choice model's likeliest `--choice` for each
  `--text` (the prompt).
- **`fill`** prints the five likeliest tokens at each `[MASK]`, from a
  masked-LM head (`*ForMaskedLM`, or one a bare checkpoint ships).
- **`finetune`** trains any of those heads (see "Fine-tuning") from JSON
  lines, one format per `--task`:
  - `sequence`: `{"text", "text_pair"?, "label"}`
  - `token`: `{"text", "labels": [one per token, null = no loss]}`
  - `qa`: SQuAD's `{"question", "context", "answer_start", "answer_text"}`
    (character offsets), or `{"ids", "start", "end"}` in tokens
  - `choice`: `{"prompt", "choices": […], "label"}`
  - `mlm`: `{"text"}`, masked BERT-style (15 %, 80/10/10, seeded), or
    `{"ids", "labels"}`

  Any row can give `{"ids", "token_types"?}` in place of text.

`--device metal|mlx|gpu|cuda|…` needs the matching feature
(`just features=metal deberta …`). A checkpoint with only
`pytorch_model.bin` (`microsoft/deberta-base`) is read with `rlx-torch-ckpt`
(no pickle code runs). Text input needs a `tokenizer.json`:
`scripts/deberta_heads_reference.py` saves one beside a checkpoint that has
only `vocab.json` / `merges.txt`.

Library:

```rust
use rlx_deberta::{Deberta, Encoded, Head};
let mut m = Deberta::open("weights/embed/edgecoder-31m", rlx_runtime::Device::Cpu)?;
let ids = m.tokenize("Hello")?;          // [CLS] … [SEP], as the HF tokenizer
let hidden = m.hidden_states(&ids)?;     // [ids.len() · 384]
let v = m.embed_ids(&ids)?;              // mean pool + L2
// Many texts: sorted by length, grouped, padded per group, results in input order.
let vs = m.embed_texts(&["first text", "a second, longer text"])?;
let hs = m.hidden_states_batch(&[ids.clone(), m.tokenize("more")?])?;

// A classifier's head comes from `architectures` (`m.head()`, `m.labels()`).
let mut nli = Deberta::open("weights/cls/nli-deberta-v3-xsmall", rlx_runtime::Device::Cpu)?;
let logits = nli.classify_pairs(&[("A man plays.", "Someone makes music.")])?; // [labels] each
let tags = Deberta::open("weights/cls/pii-deberta-v3-xsmall", rlx_runtime::Device::Cpu)?
    .tag_texts(&["Call Anna on 555 0100."])?;                                  // (ids, [n · labels])
let rtd = m.replaced_token_logits_batch(&[ids.clone()])?;  // needs rtd_head.* (the 61M)
let mut squad = Deberta::open("weights/cls/deberta-v3-xsmall-squad2", rlx_runtime::Device::Cpu)?;
let (answer, ..) = squad.answer_texts(&[("Who wrote it?", "Maria Lopez wrote it.")], 30)?.remove(0);
let mut base = Deberta::open("weights/embed/deberta-base", rlx_runtime::Device::Cpu)?;
let fills = base.fill_mask(&["The capital of France is [MASK]."], 5)?;      // (token, p) per mask
// choose_batch(&[vec![choice_a, choice_b]]) scores a multiple-choice model's choices.
// Lowest level: any head over token ids with segments.
let y = m.forward(&[Encoded { ids: vec![1, 2], token_types: vec![] }], Head::None)?;
```

A pass holds at most 32 sequences and 4096 padded tokens by default
(`with_max_batch`, `with_batch_tokens`). The position products are
`[B·H, S, 2S − 1]`, so long inputs batch less: 32 × 128, 8 × 512, 2 × 2048.
Batch sizes round up to powers of two, so a few compiled graphs cover any mix
of inputs. Batched results equal one-at-a-time results bit for bit on CPU,
Metal, wgpu and CUDA, and within 6e-6 on MLX (a different matmul shape
changes the summation order).

## Example: EdgeCoder, natively and in the browser

`examples/edgecoder.rs` uses either EdgeCoder checkpoint the two ways its
card suggests for a base RTD encoder:

```sh
just fetch-edgecoder multilingual-61m && just edgecoder multilingual-61m
just fetch-edgecoder 31m && just edgecoder 31m
```

1. **Few-shot topics from features.** Four labelled sentences per topic
   (sport, cooking, computing, weather) make one centroid each; a sentence
   takes the nearest. The features are the mean-pooled last hidden state,
   with each dimension standardized by the examples' mean and spread. The
   raw vectors share one large direction (every cosine is about 0.97). The
   61M classifies German, French, Spanish and Russian sentences against the
   English examples. On the example data:

   | features | 61M (8 sentences) | 31M (4 English) |
   |---|---|---|
   | raw | 7 | 3 |
   | centred | 6 | 4 |
   | standardized (used) | 8 | 4 |

   `transformers` gives the same counts. Too few sentences to rank models
   by: it shows that the features carry topic, not how well.
2. **Which word was replaced** (61M only; the 31M ships no RTD head). In
   "The cat sat on the banana mat." the head scores *banana* highest (0.30,
   next 0.17), and likewise *shoe* 0.18, *Germany* 0.32 and *Spanien* 0.46
   in the other sentences. Those scores are below 0.5: the head was
   trained on its generator's subtler swaps, so the example marks the
   highest-scoring token instead of thresholding.

The same steps run in the browser: `just web-models-serve`, then open
<http://127.0.0.1:8787/crates/rlx-models-web/web/edgecoder.html>. It loads
either model from the Hugging Face Hub, runs on wasm SIMD or WebGPU, and
classifies or scores your own sentences (`rlx_models_web::DebertaEncoder`).
`just edgecoder-web-selftest [multilingual-61m|31m] [cpu|webgpu]` compares
the page with the native run: same topics and words, values within 4.4e-5.
The page fetches only the tensors the encoder reads (139 of the 61M's 300
MB) and splits batches across Web Workers; see the web crate's README.
`Deberta::warm` compiles a batch shape ahead of its first call, which is
otherwise mostly compiling.

## How it maps to the reference

`modeling_deberta_v2.py` (and `modeling_deberta.py` for v1), for one
sequence:

- **Embeddings.** Token rows are gathered on the host, so the 251k × 128
  table is in no compiled graph. Position and token-type rows are added there
  too when a config has them. The graph runs `embed_proj` then LayerNorm.
- **Relative table.** `rel_embeddings` → `encoder.LayerNorm` (`norm_rel_ebd`),
  then each layer's `query_proj` / `key_proj` with bias (`share_att_key`), or
  `pos_query_proj` / `pos_key_proj` otherwise.
- **Scores.** `(q·kᵀ + c2p + p2c) / √(d · 3)`. The content term goes through
  the fused attention op's score scale. The position terms plus the
  key-padding bias are its additive bias. Both terms read
  `idx(i, j) = clamp(bucket(i − j) + 512, 0, 1023)`:
  `c2p[i, j] = q_i · Pk[idx]` and `p2c[i, j] = k_j · Pq[idx]`. The second is
  the reference's `−r_pos` gather plus transpose, rewritten using
  `bucket(−r) = −bucket(r)`.
- **No per-pair gather.** `idx` depends on `i − j` only. So the projected
  rows are gathered once per distance (`2S − 1` rows), multiplied in one
  `[H, S, 2S − 1]` matmul, and turned into `[H, S, S]` by a reshape-only
  diagonal skew (Transformer-XL's relative shift). The first version used a
  `GatherElements` over `[H, S, S]` instead. That op took 83 % of a
  2048-token CPU forward; the skew makes that forward 3.9× faster (3.72 s →
  0.96 s on the x86 machine below). The `1/√(3d)` scale is applied to the
  `[2S − 1, H·d]` rows rather than to the `[H, S, S]` sum.
- **Only the table rows used are projected.** For `S` tokens at most `2S − 1`
  distinct rows are read, so a 64-token bucket projects 127 of the 1024 rows.
- **Buckets** are computed on the host in the reference's f32 arithmetic.
  They match HF's `make_log_bucket_position` at every distance up to 8191.
- Sequences pad to 16, 32 or 64 tokens, then to multiples of 64 (one
  compiled graph per bucket and batch size). Padding is masked as keys and
  dropped from the output. In a batch, each sequence has its own key mask;
  the relative-position rows are shared.
- **Attention form** (`flow::Attention`). `Fused` is one `Op::Attention` with
  the position bias as its additive mask. `Explicit` is
  `softmax(q·kᵀ + bias)·v` as two batched matmuls and a softmax. The default,
  `Attention::for_device`, picks whichever measured faster: explicit on
  Metal from 1024 tokens, fused everywhere else (CUDA at every length).
  `Deberta::with_attention` or `rlx-deberta --attention` overrides it. Both
  forms are tested against the host reference and hold HF parity.
- **Skew form** (`flow::Skew`). `Reshape` is the reshape-only skew above.
  As kernels it is two `Narrow` copies per term, plus a `Transpose` for p2c.
  `Gather` reads each term's `[L, S, 2S − 1]` product once through a
  constant `[S, S]` table of flat offsets shared by all heads and sequences,
  with p2c's transpose folded into its table. That is one pass instead of
  three. The default, `Skew::for_device`, is gather on CUDA and reshape
  elsewhere. On x86 CPU gather was 1.1–2.4× slower; on MLX it was slower at
  512–1024 tokens; Metal and wgpu were inconclusive under load. The offsets
  are f32, so graphs over 2896 tokens use reshape. `Deberta::with_skew` or
  `rlx-deberta --skew` overrides it.
- **DeBERTa v1.** One `in_proj` `[3·H·d, H]` without bias, head-major: head
  `h`'s q, k and v are rows `[h·3d, (h + 1)·3d)`; `q_bias` and `v_bias` are
  added after it. The c2p key projection is `pos_proj` (no bias), the p2c
  query projection `pos_q_proj`. Distances are not bucketed, so the row of
  `i − j` is `max_relative_positions + (i − j)` (the same gather and skew, an
  identity bucket); the table has no LayerNorm. The scale counts every
  `pos_att_type` entry, v2 only `c2p` and `p2c`, and both count them with
  `relative_attention` off.
- **Talking heads** (v1 `talking_head`). `head_logits_proj` mixes the heads'
  scores (position terms included) before the key mask and softmax,
  `head_weights_proj` their probabilities after it, as `[B·S·S, H] · Wᵀ`.
  This needs the explicit attention form, which such a config always gets.
- **Conv layer** (v2 `conv_kernel_size > 0`, e.g. `deberta-v2-xlarge`).
  After block 0, a same-length 1-D conv over the embeddings (padding rows
  zeroed, as the reference's embeddings are), its padding rows zeroed,
  `conv_act`, added to block 0's output, `encoder.conv.LayerNorm`, padding
  rows zeroed again. It is one matmul over the `kernel` shifted copies of
  the zero-padded input, one per channel group with `conv_groups > 1`.
- **Activations** (`hidden_act`, `pooler_hidden_act`, `conv_act`): `gelu`,
  `gelu_new` / `gelu_pytorch_tanh` / `gelu_fast` (tanh form), `quick_gelu`,
  `relu`, `silu` / `swish`, `tanh`, `sigmoid`, `mish`, `linear`.
- **Heads** (`flow::Head`, chosen from `architectures`, label count from
  `classifier`'s rows since a two-label config lists none).
  `*ForSequenceClassification`: the first token through `pooler.dense` and
  `pooler_hidden_act`, then `classifier`. `*ForTokenClassification`:
  `classifier` on every token. `*ForQuestionAnswering`: `qa_outputs` on
  every token (start, end). `*ForMultipleChoice`: each (prompt, choice)
  sequence through the pooler and a 1-wide `classifier`; a question's
  choices are consecutive rows. Masked LM: dense, `hidden_act`, LayerNorm,
  the token table (tied) and a vocabulary bias, in either layout the
  reference has. `cls.predictions.*` (`legacy`) maps hidden →
  `embedding_size`; `lm_predictions.lm_head.*` maps hidden → hidden and is
  what the original checkpoints ship. The layout is picked by which tensors
  are present, since `microsoft/deberta-base`'s config does not say. The RTD
  head (`rtd_head.*`, asked for explicitly): LayerNorm, dense, GELU, a 1-wide classifier, as the EdgeCoder
  paper (arXiv:2611.31495, §3.3) gives it. Knowledgator's training code is
  not published; that order also has the lowest loss of seven orders on
  replacements the checkpoint's own generator makes. Its LayerNorm epsilon
  is `nn.LayerNorm`'s default (1e-5); the config's 1e-7 changes the logits
  by under 1e-5.

## Fine-tuning

`train::FineTune` (feature `train`, `rlx-deberta finetune`) trains a
sequence classifier, token classifier, extractive QA head, multiple-choice
head or masked-LM head (`train::Task`). The graph is the model and its head
with explicit attention and the reshape skew, then the reference's loss: a
softmax cross-entropy over the labelled rows (classes, tokens, a question's
choices, masked tokens; a QA example's start and end, averaged). Padding
and `None` / `null` rows (Hugging Face's `-100`) carry no loss, and the sum
is divided by the count. A masked-LM step runs the vocabulary-wide decoder
for its labelled tokens alone (`--mlm-tokens`, default a quarter of the
batch's tokens), not for every position. One deliberate difference: a QA
span's softmax covers the real tokens only, where the reference's also
covers padding, which is never an answer. `rlx-tune` differentiates it and
runs AdamW (decoupled weight decay, as `torch.optim.AdamW`), with linear
warmup and decay or a constant rate.

- **What trains.** Every tensor the model reads, the token, position and
  token-type tables included: the training graph gathers their rows itself.
  A masked-LM head's decoder is that same token-table parameter, so the tie
  holds and its gradient sums both uses. `--freeze-tables`
  (`TrainOptions::train_tables = false`) keeps the tables, saving their
  gradient and moments, 12 bytes a value (most of a small model: 32M of
  the 61M's parameters).
- **Dropout** (on by default, `--no-dropout` off) is applied at every place
  the reference has an `nn.Dropout`, at the config's rates
  (`flow::dropout_sites`):
  - the embeddings' output;
  - per block: the relative table, the attention probabilities, and the
    attention and FFN outputs;
  - the conv;
  - a pooler's first token and the classifier input.

  The masks are drawn on the host by `train::dropout_mask`, a counter-based
  generator over (seed, step, site). A run is reproducible, and an outside
  implementation can draw the same masks; the torch reference does.
- **A new head.** A checkpoint without the task's head gets one initialized
  as the reference does: weights normal with `initializer_range`
  deviation, biases zero, LayerNorm weights one.
- **Output.** `FineTune::save` writes the reference's task layout: encoder
  under `deberta.`, `architectures`, `id2label`, the masked-LM `legacy` flag,
  and the tokenizer files. `transformers` and `Deberta::open` both load it.

Checked three ways:

- **Gradients** (`cargo test -p rlx-deberta --features train`): the backward
  graph against central differences of the loss for every head. That covers
  v2 sequence classification, v1 token classification with talking heads,
  a grouped conv, v1 QA, v2 multiple choice, and both masked-LM layouts
  through the tied table. A run with dropout at every site (masks fixed for
  the step) is checked the same way. Probed: attention and position
  projections, `in_proj`, `q_bias`, the relative table, norms, the conv
  weight, the head mixers, all three tables and every head's weights. Every
  probe agrees within 2 % plus the differences' own spread (mostly 1e-4 to
  1e-5). The mask generator is pinned to the Python reimplementation's
  output.
- **Against torch** (`just test-deberta-finetune`,
  `scripts/deberta_finetune_reference.py`): `rlx-deberta finetune
  --save-init` writes the starting checkpoint, new head included. The
  script runs the same batches in the same order through `transformers` and
  `torch.optim.AdamW`, then compares each step's loss and the whole update
  (final − initial weights). With dropout, torch is in `train()` with each
  `nn.Dropout` replaced by the mask rlx drew for that site and step.

  | run | dropout | steps | worst loss difference | update difference ‖Δ_rlx − Δ_torch‖ / ‖Δ_torch‖ |
  |---|---|---|---|---|
  | EdgeCoder-31M, new 2-label sequence head | off | 10 | 2.9e-6 | 9.5e-5 |
  | EdgeCoder-31M, new 2-label sequence head | on | 8 | 6.2e-7 | 1.1e-4 |
  | pii-deberta-v3-xsmall, its 71-label token head | off | 8 | 2.9e-6 | 5.6e-4 |
  | deberta-v3-xsmall-squad2, its QA head (`.bin`) | on | 6 | 4.6e-6 | 6.3e-4 |
  | deberta-v3-hellaswag (base), its 4-choice head | on | 4 | 3.9e-5 | 8.8e-4 |
  | microsoft/deberta-base, its v1 MLM head (`.bin`) | on | 5 | 6.3e-4 (8e-6 absolute, on a loss of 0.013) | 4.3e-3 |
  | EdgeCoder-31M, new legacy MLM head (tied 128k table) | off | 5 | 2.7e-6 | 1.4e-4 |

  Element by element the largest gap is in rarely seen rows of the token
  table. There Adam steps a weight with a near-zero gradient by about `lr`
  in the direction of `m/√v`, and last-bit differences can flip it.
- **Devices**: the same comparisons on Metal, MLX and wgpu (31M with
  dropout, QA with dropout, the new MLM head) and on CUDA (RTX 3080 Ti, TF32
  off; the 31M runs too) all pass, losses within 1.7e-5 of torch.

## Export

`export::export_rlxp` / `export_score_rlxp` (feature `export`; facade
`rlx_models::export`) write a checkpoint with any head as an `.rlxp`
package that rlx runs with no rlx-models code.

- **Pipelines, every head.** For each exported length there is a
  `pipeline` entry. It takes `input_ids`, `attention_mask` (plus
  `position_ids` / `token_type_ids` where the config has them)
  `[texts, seq]` and returns the head's whole output:
  - `hidden_<S>`: the last hidden state;
  - `logits_<S>`: a sequence or token classifier;
  - `start_end_<S>`: QA;
  - `choices_<S>`: one score per (prompt, choice) sequence;
  - `mlm_<S>`: masked-LM logits;
  - `rtd_<S>`: replaced-token logits.

  Callers pad to the length and pick the entry (`{"entry": "logits_64"}`).
  The metadata names the head, its labels and the lengths. `--variant rtd`
  or `mlm` exports a bare checkpoint's pre-training head.
- **Task-shaped entries** where the runtime has one. They tokenize and pick
  the length themselves: `embed` for an encoder (mean-pooled,
  L2-normalized) and `score` for a sequence classifier. `score` gives one
  logit per (query, passage) pair: entailment for an NLI model (by
  `id2label`), else label 0, or `--variant <label>`.
- **Weights** are referenced from `model.safetensors`, bf16 included. A
  checkpoint with only `pytorch_model.bin` (`microsoft/deberta-base`, the
  SQuAD model) has them held in the package instead.
- **Graph.** It gathers the table rows itself, turns the mask into the key
  bias and holds each length's relative-row indices as constants; a
  masked-LM head shares its decoder with the token table.

Checked by `tests/export_live.rs` on seven checkpoints:
- the 64-token pipeline, fed padded ids as a caller would, equals
  `Deberta::forward` bit for bit for every head: hidden states, NLI logits,
  71 PII tags, SQuAD start/end (`.bin`), HellaSwag choices, deberta-base MLM
  (`.bin`) and the 61M's RTD head;
- `embed` matches `embed_texts` within 6e-8, and `score` matches
  `classify_pairs` within 3e-7.

## Tests

| Command | What it checks |
|---|---|
| `just test-deberta` | No weights. Both real `config.json`s and safetensors manifests: every tensor read exists with the expected shape, and every tensor present is read or is a known training head. HF's bucket table (committed change points) at all distances ≤ 8191. A tiny random model (12 tokens over 8 buckets, so log buckets and the edge clamp are hit) against a direct host transcription of the reference, for shared and separate position projections and c2p-only / p2c-only. Padded == exact length. |
| `just test-deberta-parity [multilingual-61m\|31m] [DEVICE]` | Last hidden state vs HF `DebertaV2Model` in f32 (`scripts/deberta_reference.py`; torch + transformers, e.g. `REF_PY=.venv-trocr/bin/python`). Token ids identical, then 5 texts in en/uk/es/ja plus a 674 / 819-token text past the 256-distance log boundary; batched == one at a time; the 61M's RTD logits vs the paper's head. |
| `just test-deberta-variants [DEVICE]` | 23 tiny random checkpoints, one per variant, saved by `transformers` (`scripts/deberta_variants_reference.py`): the tensors read are exactly the checkpoint's, the head is the one `architectures` names, and the output on a padded two-sequence batch (a multiple-choice model: two questions of three choices) matches HF on every real token, within 1e-4 and 1e-5 of the output's largest value. v1 and v2, talking heads, plain and grouped conv, each activation, absolute positions and token types, no relative attention, unbucketed distances, and every head: sequence and token classification, QA, multiple choice, both masked-LM layouts (one with a factorized table). Head and talking-head weights are scaled up from the 0.02 init so the heads matter. |
| `just test-deberta-heads DIR [DEVICE]` | A real checkpoint's head vs HF (`scripts/deberta_heads_reference.py`): token ids (pairs with segments) identical, every logit or hidden value, the same top prediction (label, choice, answer span, masked token). |
| `cargo test -p rlx-deberta --features train` | Gradients vs finite differences, a toy task learned and saved / reloaded (see "Fine-tuning"). |
| `RLX_DEBERTA_DIR=… cargo test -p rlx-deberta --features export --test export_live` | A package vs the crate (see "Export"). |

Measured parity on the current graph (max \|d\| over all tokens of all
reference texts; min per-token cosine ≥ 0.999999 everywhere):

| | CPU (arm64 / x86-64) | Metal | MLX | wgpu | CUDA (RTX 3080 Ti) |
|---|---|---|---|---|---|
| EdgeCoder-31M | 8.9e-6 / 1.3e-5 | 1.6e-5 | 1.8e-5 | 1.2e-5 | 9.3e-6 |
| EdgeCoder-Multilingual-61M | 1.8e-5 / 1.4e-5 | 1.0e-5 | 1.4e-5 | 1.5e-5 | 9.4e-6 |

Heads, DeBERTa v1 and the variants (max \|d\| of logits, or of hidden states
for an encoder; every predicted NLI label equals HF's; "—" not run):

| | CPU (arm64) | Metal | MLX | wgpu | CUDA (RTX 3080 Ti) |
|---|---|---|---|---|---|
| nli-deberta-v3-xsmall (pairs) | 2.4e-6 | 1.4e-6 | 2.4e-6 | 1.4e-6 | 2.2e-6 |
| pii-deberta-v3-xsmall (71 tags) | 8.1e-6 | 7.5e-6 | 9.2e-6 | 8.1e-6 | 8.6e-6 |
| microsoft/deberta-base (v1, `.bin`) | 1.5e-5 | — | — | — | — |
| microsoft/deberta-base-mnli (v1, pairs) | 5.3e-6 | 2.4e-6 | 2.9e-6 | 6.2e-6 | — |
| deberta-v3-xsmall-squad2 (QA, `.bin`; same answers) | 6.8e-6 | 6.7e-6 | 1.1e-5 | 9.5e-6 | — |
| deberta-v3-hellaswag (4 choices; same picks) | 4.8e-6 | 5.0e-6 | 8.0e-6 | 4.5e-6 | — |
| microsoft/deberta-base MLM (`.bin`, logits up to 24) | 8.9e-5 | 1.0e-4 | 1.1e-4 | 6.3e-5 | — |
| EdgeCoder-Multilingual-61M RTD logits | 9.5e-6 | — | — | — | — |
| 23 tiny variants, worst | 2.9e-6 | 2.9e-6 | 2.9e-6 | 2.9e-6 | 4.8e-6 |

Each variant check also fails when broken on purpose: v1 `in_proj` read as
contiguous thirds (2.4e-2), the pooler activation ignored (4.8e-3), the
conv input left unmasked (2.3e-2), conv groups given the wrong weight rows
(0.45), either talking-head mixer untransposed (7.9e-4 / 0.22), the masked-LM
transform's activation swapped (2.0e-5 of the output) or its bias dropped
(0.56).

CUDA numbers are with TF32 off, which the parity test sets itself
(`RLX_CUDA_NO_TF32=1`). With TF32 on (the backend default) the error is
4.5e-3 / 6.6e-3 at cosine 0.999999. That is fine for features, but it is
above the test tolerance.

The tolerance (1e-4) sits between that noise and the smallest defect
measured. tanh GELU instead of erf gives 3.0e-3, and its cosine (0.999999)
would pass a cosine-only check. Reading p2c through the untransposed index,
shifting the index by one row, or dropping p2c are all O(0.5–5).

## Benchmarks

Every case runs in its own process under `/usr/bin/time`, against HF
`transformers` 5.3 / torch 2.15 (eager f32 `DebertaV2Model`, `no_grad`) on
the same token ids. Times are the median of 10 warm calls after one first
call (`just bench-deberta`, `scripts/deberta_bench.py`; throughput rows:
`--batch N` on both sides). The rlx first call includes compiling the graph
for that bucket: 0.09–0.3 s at 128 tokens, 1.2–2.3 s at 2048 on CPU.

### Speed: x86-64 + RTX 3080 Ti Laptop (Linux, 20 CPUs)

Median ms per call of `tokens × batch`; in brackets, HF time / rlx time
(> 1 means rlx is faster). rlx uses `hidden_states_batch`, HF one
`[batch, tokens]` call. CUDA uses its default TF32 matmuls on both sides.
1-minute load average: CUDA rows 4.0–6.0, CPU rows 2.3–9.4
(another job). Each rlx / HF pair ran back to back, so the ratios hold;
absolute CPU times in the later rows are a little high. The CUDA columns are
a later run, with the current defaults (gather skew; attention form per
`Attention::for_device`).

| model | tokens × batch | rlx CPU | HF CPU | rlx CUDA | HF CUDA |
|---|---|---|---|---|---|
| 31M | 16 × 1 | 4.70 (3.49×) | 16.4 | 1.19 (4.16×) | 4.94 |
| 31M | 32 × 1 | 9.84 (2.41×) | 23.7 | 1.45 (3.15×) | 4.56 |
| 31M | 128 × 1 | 17.0 (2.26×) | 38.5 | 2.01 (3.15×) | 6.34 |
| 31M | 32 × 32 | 62.6 (3.33×) | 208.6 | 5.28 (2.79×) | 14.8 |
| 31M | 128 × 8 | 71.8 (1.84×) | 131.8 | 5.27 (2.00×) | 10.5 |
| 31M | 128 × 32 | 288.1 (2.34×) | 675.2 | 18.4 (1.95×) | 35.8 |
| 31M | 512 × 8 | 582.8 (1.75×) | 1019.5 | 33.0 (1.53×) | 50.5 |
| Multilingual-61M | 16 × 1 | 9.96 (3.28×) | 32.6 | 1.84 (4.92×) | 9.07 |
| Multilingual-61M | 32 × 1 | 19.6 (1.88×) | 36.8 | 2.70 (3.56×) | 9.63 |
| Multilingual-61M | 128 × 1 | 36.6 (1.75×) | 64.0 | 3.19 (2.93×) | 9.34 |
| Multilingual-61M | 32 × 32 | 128.2 (3.59×) | 460.3 | 9.36 (3.17×) | 29.6 |
| Multilingual-61M | 128 × 8 | 147.4 (1.81×) | 267.5 | 10.3 (2.02×) | 20.8 |
| Multilingual-61M | 128 × 32 | 590.5 (2.28×) | 1345.8 | 35.8 (2.02×) | 72.5 |
| Multilingual-61M | 512 × 8 | 1166.7 (1.67×) | 1950.6 | 65.3 (1.58×) | 103.2 |

One 2048-token sequence (CPU: an earlier run, load ≤ 3; CUDA: with the
CUDA columns above):

| model | rlx CPU | HF CPU | rlx CUDA | HF CUDA |
|---|---|---|---|---|
| 31M | 955.5 (1.42×) | 1356.0 | 50.2 (1.40×) | 70.4 |
| Multilingual-61M | 1966.6 (1.35×) | 2655.5 | 101.1 (1.39×) | 140.4 |

- **Batching:** many texts per call raises throughput 1.9–8.8× over one at a
  time (31M on CUDA at 128 tokens: 64k → 223k tok/s; at 32 tokens: 22k →
  194k). Batched rlx stays 1.8–3.6× ahead of batched HF up to 128 tokens.
- **Short inputs:** lengths pad to 16, 32 or 64, then to multiples of 64
  (`padded_len`). Padding everything to 64 doubled the work at 32 tokens:
  32 × 32 ran at 0.64× HF on CPU and 11.5 ms on CUDA, now 3.3× and 5.8 ms.
- **x86 CPU masked attention:** x86's exp used to clamp at −87.3, so a masked
  score gave ~1e-38 rather than 0. The normalized probabilities were then
  subnormal, and P·V on subnormals runs in x86 microcode: the attention op
  took 25 ms on a 64-row graph with 48 masked keys, against 0.9 ms
  unmasked. `avx2_exp8`, its wasm/riscv mirror and the scalar `exp_poly` now
  return exactly 0 below the clamp (rlx-cpu test
  `masked_softmax_rows_have_no_subnormals`). Every padded or masked attention
  on x86 CPU benefits.
- **CUDA attention:** rlx-cuda's Tensor-Core attention kernel used to take
  only no mask or a causal one, so this model's additive bias ran the f32
  scalar kernel (6.2 ms per layer at 2048 tokens). It is now rewritten in
  the FlashAttention-2 layout, takes every mask kind, and comes in two
  operand precisions (rlx-cuda test `attention_wmma_masks`):
  - f16 operands, 1.0 ms per layer at 2048 tokens. rlx-cuda uses it from
    batch · heads · tokens = 12288 (2048 tokens, or 16+ sequences of 128).
    Max |d| vs HF 3.1e-3 / 4.0e-3, cosine ≥ 0.9999984, like TF32 matmuls.
  - split f16 hi + lo operands, f32-class accuracy at a few percent more
    time. rlx-cuda uses it below that, where it used the f32 scalar kernel.
    Max |d| vs HF 2.7e-5 / 2.1e-5, against 9.3e-6 / 9.5e-6 for the scalar
    kernel; the parity test runs on it.

  Either is faster than explicit attention at every length from 32 tokens
  (fused / explicit, ms, 31M: 1024 tokens 16.8 / 18.5, 2048 tokens 55.7 /
  64.2 under load 16), and below 32 the scalar kernel is, so CUDA runs fused
  everywhere. `RLX_CUDA_ATTENTION=precise` keeps the split kernel above the
  threshold too (2048 tokens: 57.7 against 55.7 ms), `wmma` forces f16.
- **CUDA at 2048 tokens:** 1.40× ahead of HF, from 3–5 % behind: the fused
  attention above, and before it the gather skew
  replaced the skew's `Narrow` and `Transpose` copies (28 ms of GPU time on
  31M) with one 12 ms `Gather`: 72.8 → 58.8 ms on 31M, 146 → 125 ms on 61M,
  and 512 × 8 48.2 → 40.6 ms, in a same-session A/B. It also needs 64 MB
  less GPU memory at 2048 tokens; host RSS grows 7 MB for the two 16 MB
  offset tables.

Peak RSS, 128 tokens × 32 (MB):

| model | rlx CPU | HF CPU | rlx CUDA | HF CUDA |
|---|---|---|---|---|
| 31M | 366 | 1741 | 556 | 1885 |
| Multilingual-61M | 677 | 2075 | 771 | 2029 |

### Peak memory (MB; 128 / 2048 tokens)

Linux: peak RSS. macOS: peak `phys_footprint`, which counts the GPU buffers
and compressed pages that RSS misses.

| model | rlx CPU | HF CPU | rlx CUDA | HF CUDA |
|---|---|---|---|---|
| 31M | 332 / 867 | 1403 / 2018 | 549 / 552 | 1903 / 1885 |
| Multilingual-61M | 627 / 1173 | 1638 / 2293 | 765 / 768 | 2048 / 2029 |

| model (Apple M-series) | rlx CPU | rlx Metal | rlx MLX | rlx wgpu | HF CPU | HF MPS |
|---|---|---|---|---|---|---|
| 31M | 315 / 903 | 413 / 1517 | 505 / 2778 | 608 / — | 485 / 1283 | 1609 / 1600 |
| Multilingual-61M | 600 / 1194 | 696 / 1874 | 859 / 3058 | 1032 / — | 819 / 1573 | 1959 / 1948 |

rlx uses 2.0–4.2× less memory than HF on Linux CPU and 2.6–3.5× less on CUDA.
On Apple GPUs (Metal vs MPS) it uses 2.8–3.9× less at 128 tokens. At 2048
tokens it uses about the same (1.04–1.05× less), because Metal there runs the
explicit attention, whose `[H, S, S]` scores cost about 600 MB. The fused form
needs 0.9–1.25 GB but takes 2.9–3.6× the time. MLX keeps about 2.8–3.1 GB
resident at 2048 tokens. The 61M model's token table (251k × 128) is about
128 MB of f32 on the host and is in no graph.

### Speed on Apple silicon (under heavy load; indicative only)

These ran with a 1-minute load average of 165–274 from other jobs, so they
are noisy (p10–p90 often spans 2×). HF on CPU was unusable under that load
(seconds per pass) and is left out. Median ms. Metal at 2048 tokens runs the
explicit attention, measured in a later run under the same load; the fused
form read 431 / 779 ms in the suite run. Shorter Metal rows are fused.

| model | tokens | rlx Metal | rlx MLX | rlx wgpu | HF MPS |
|---|---|---|---|---|---|
| 31M | 128 | 48 | 55 | 66 | 69 |
| 31M | 512 | 98 | 65 | 119 | 105 |
| 31M | 2048 | 111 | 156 | — | 710 |
| Multilingual-61M | 128 | 41 | 29 | 59 | 76 |
| Multilingual-61M | 512 | 127 | 56 | 141 | 173 |
| Multilingual-61M | 2048 | 254 | 263 | — | 1362 |

### Precision by number format

`RLX_NUMBER_FORMAT` against HF f32, over all reference texts (8–819
tokens): min per-token cosine, and max per-token relative L2 error in
brackets. Ranges cover CPU, Metal, MLX, wgpu (31M only for ≤ 16-bit
formats, see above) and CUDA.

| format | EdgeCoder-31M | EdgeCoder-Multilingual-61M |
|---|---|---|
| f32 (CUDA TF32 on) | 0.999998 (1.6e-3) | 0.999997 (2.4e-3) |
| f32, CUDA split-operand attention (TF32 off; the default below 12288) | 0.9999993 (8.3e-6) | 0.9999996 (5.6e-6) |
| f32, CUDA f16-operand attention (TF32 off; the default from 12288) | 0.9999984 (6.4e-4) | 0.9999992 (7.4e-4) |
| f16 | ≥ 0.999997 (≤ 2.3e-3) | ≥ 0.999993 (≤ 3.8e-3) |
| bf16 | ≥ 0.99978 (≤ 2.1e-2) | ≥ 0.99892 (≤ 4.7e-2) |
| f8 weights, f32 activations (`f8/f32`) | 0.9935 (0.11) | 0.9904 (0.14) |
| f8 | 0.957–0.986 (≤ 0.29) | 0.90–0.97 (≤ 0.44) |
| f4 | ≤ 0.13 — unusable without QAT | ≤ 0.10 |

f16 is effectively lossless here. f8 was unusable (cosine ≈ 0) until an
upstream fix in `rlx-compile`. The number-format pass keeps a softmax's
inputs in f32, but it did not treat a fused attention's additive bias as one.
So the in-graph `c2p + p2c + key mask` bias was block-scaled to 8 bits, and
the `-1e9` mask entries flushed every real score in their block to zero
(`emulate_format::softmax_feeds`, test
`attention_bias_stays_f32_but_qkv_round`).

## Status / not done

- ROCm and Vulkan are wired (features forward to `rlx-runtime`) but not run.
  CoreML is not wired.
- Long inputs work (there are no absolute positions; the card says up to 8192
  tokens), but the position products are materialized per layer
  (`[H, S, 2S − 1]`, about 200 MB at 2048 tokens). Parity is measured up to
  819 tokens; speed and memory up to 2048. Nothing has run above 2048.
- wgpu stops at 1024 tokens in f32: from 1536 the activation arena would need
  12+ GiB, and rlx-wgpu refuses rather than stripe it (striped arenas give
  wrong results on that backend). With a ≤ 16-bit number format the 61M
  model already hits the cap at its 819-token reference text. CPU, Metal,
  MLX and CUDA run 2048 tokens in under 3.1 GB.
- Registered with `rlx-run` (`rlx-run deberta …`) and the model registry:
  `auto_runner` on a DeBERTa checkpoint says to use this crate, since it is
  an encoder and not an `LmRunner`.
- Not supported: regression (`num_labels = 1` with `problem_type:
  regression`) runs as a 1-label classifier and has no training loss. The
  v1 multiple-choice model does not exist in the reference either. The conv
  layer needs an odd kernel (an even one changes the sequence length in the
  reference too).
- Fine-tuning compiles one fixed `batch × max_len` graph. It runs the
  explicit attention and reshape skew forms, which have backward passes on
  every backend. ROCm and Vulkan training are not run.
- A package's pipelines take padded ids at fixed lengths: callers tokenize
  (the package carries `tokenizer.json` when the checkpoint does) and pick
  the length. Only `embed` and `score` choose the length for you, as the
  runtime has no QA, tagging, multiple-choice or fill-mask entry kinds yet.
  A masked-LM pipeline returns every position's logits (`[texts, S,
  vocab]`: 64 MB for one 128-token text with a 128k vocabulary).
- The RTD head's op order comes from the EdgeCoder paper, not from code; its
  LayerNorm epsilon is assumed (see "How it maps").
