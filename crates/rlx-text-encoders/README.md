# rlx-text-encoders

MPNet, DistilBERT, ModernBERT and GTE text encoders for RLX: token ids in,
hidden states or head logits out. [`rlx-embed`](../rlx-embed) adds the
tokenizer, pooling and labels, and picks this crate by `model_type`.

| `model_type` | What sets it apart | Checkpoints compared with `transformers` |
|---|---|---|
| `mpnet` | relative-position bias shared by all layers, no token types | `all-mpnet-base-v2`, `paraphrase-mpnet-base-v2`, `microsoft/mpnet-base` |
| `distilbert` | BERT without token types or pooler | `distilbert-base-uncased`, `distilbert-base-uncased-finetuned-sst-2-english` |
| `modernbert` | pre-norm, rotary, GLU, local attention in most layers | `ModernBERT-base`, `granite-embedding-small-english-r2`, `gte-reranker-modernbert-base` |
| `gte`, `new` | rotary, GLU, fused qkv | `gte-multilingual-base`, `gte-multilingual-reranker-base`, `gte-large-en-v1.5` |

Each has its masked-LM, sequence-classification and token-classification head.
The task comes from `architectures` and the tensors present; `.task(...)`
overrides it.

## Usage

```rust,ignore
use rlx_text_encoders::{TextEncoder, Tokens};

let mut m = TextEncoder::builder().weights("all-mpnet-base-v2").build()?;
let hidden = m.run(Tokens { ids: &ids, mask: &mask, types: None, seq })?; // [rows, seq, 768]
```

`build_flow` returns the graph alone. Missing, misshapen and unknown tensors are
errors; `unread_tensors()` lists those left unread (another task's head, an unused
pooler, tied copies) with the reason. Unsupported config options are errors.

ModernBERT's local layers run in blocks once a text is longer than three
half-windows (192 tokens), so their memory grows with the length, not its square.

## Parity and speed

Against `transformers` 5.27 in float32 on the CPU, three texts padded together.
Error is relative L2 per token. Seconds are for one pass over the whole batch, without compiling, on a
shared 16-core machine without a tuned BLAS; expect them to vary.

| Checkpoint | Batch | Worst token, hidden states | Head, worst | Seconds |
|---|---|---|---|---|
| `all-mpnet-base-v2` | 3 x 258 | 4.9e-6 |  | 2.3 |
| `paraphrase-mpnet-base-v2` | 3 x 258 | 1.6e-5 |  | 1.2 |
| `mpnet-base` | 3 x 258 | 2.9e-6 | masked-LM, 3.2e-6 | 1.2 |
| `distilbert-base-uncased` | 3 x 258 | 2.3e-6 | masked-LM, 1.4e-6 | 0.5 |
| `distilbert…sst-2-english` | 3 x 258 | 2.4e-6 | labels, 3.8e-6 absolute | 0.6 |
| `ModernBERT-base` | 3 x 260 | 6.1e-6 | masked-LM, 8.6e-6 | 1.9 |
| `granite-embedding-small-english-r2` | 3 x 260 | 6.7e-6 |  | 0.7 |
| `gte-reranker-modernbert-base` | 3 x 260 | 8.1e-7 | score, 2.6e-6 absolute | 1.7 |
| `gte-multilingual-base` | 3 x 354 | 6.8e-5 (median 1.8e-6) |  | 1.1 |
| `gte-multilingual-reranker-base` | 3 x 354 | 8.0e-6 | score, 6.3e-6 absolute | 2.1 |
| `gte-large-en-v1.5` | 3 x 258 | 2.2e-5 |  | 1.4 |

Each text alone, unpadded, is held to the padded reference within 2e-4.

```sh
cargo test --release -p rlx-text-encoders              # tiny random models, no download
python scripts/text_encoders_dump_reference.py real models/all-mpnet-base-v2 ...
RLX_TEST_TEXT_ENCODERS=models cargo test --release -p rlx-text-encoders --test parity -- --nocapture
```

## Status

- Run on the CPU only; the other backends are selectable but untested.
- Weights are read from `model.safetensors`; no sharded files, `.bin` or GGUF.
- A graph is compiled per batch size and length (lengths are rounded up), and the
  last one is kept.
- Tested up to 354 tokens on real checkpoints, not at the 8192 that ModernBERT and
  GTE allow.
- Not supported: `new` configs without rotary positions, with `logn_attention_scale`,
  unpacked qkv or RMS norm, or with `mixed_b` scaling; ModernBERT `rope_scaling`;
  question-answering and multiple-choice heads; training.
- Masked-LM on GTE and token classification on all four are checked on tiny random
  models only.
