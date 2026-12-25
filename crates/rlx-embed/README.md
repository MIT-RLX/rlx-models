# rlx-embed

Text + image **embedding runtime** for RLX. This is the crate that turns the encoder *graph builders* ([`rlx-bert`](../rlx-bert), [`rlx-nomic`](../rlx-nomic), [`rlx-vision`](../rlx-vision)) into a working pipeline: **tokenize → compile → run → pool → normalize → vectors**. (Migrated from `burnembed`.)

## Quickstart

```rust
use rlx_models::embed::{Pooling, RlxBertModel, BertTokenizer, embed_with_rlx};

let tok = BertTokenizer::from_dir(model_dir, 512)?;
let mut model = RlxBertModel::load(&config, &weights)?;
let vecs = embed_with_rlx(&mut model, &tok, &["hello", "world"], Pooling::Mean)?;
// vecs: Vec<Vec<f32>> — one embedding per input
# anyhow::Ok(())
```

A sentence-transformers folder, with the pooling, normalization, length limit and
default prompt its files declare; a classifier; a masked-LM:

```rust,ignore
let mut m = SentenceEncoder::from_dir("all-mpnet-base-v2".as_ref(), Device::Cpu)?;
let vecs = m.embed(&["hello", "world"])?;

let mut c = TextClassifier::from_dir("distilbert-base-uncased-finetuned-sst-2-english".as_ref(), Device::Cpu)?;
let p = c.classify("A fine film.")?; // one probability per c.labels()

let mut f = MaskFiller::from_dir("ModernBERT-base".as_ref(), Device::Cpu)?;
let top = f.fill("The capital of France is [MASK].", 3)?;
```

`RlxReranker` scores (query, passage) pairs. Compared with `transformers` on two
pairs, largest difference of the logits:

| Cross-encoder | Architecture | Difference |
|---|---|---|
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | BERT | 2.1e-6 |
| `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | XLM-RoBERTa | 1.5e-5 |
| `BAAI/bge-reranker-v2-m3` | XLM-RoBERTa | 5.3e-6 |
| `Alibaba-NLP/gte-reranker-modernbert-base` | ModernBERT | 1.2e-6 |
| `Alibaba-NLP/gte-multilingual-reranker-base` | GTE | 2.6e-6 |

bge-reranker-v2-m3 took 4.7 GB of memory to load and score single pairs. `rerank`
compiles for its batch while the previous graph is alive, so it needs more.

## Supported models

Auto-detected via `detect_arch` (from `config.json` / GGUF metadata) into `Bert`, `NomicBert`, `NomicVision`, or by `model_type` a family of [`rlx-text-encoders`](../rlx-text-encoders):

| Model | Arch | Notes |
|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2`, `-L12-v2` | Bert | mean pooling |
| `BAAI/bge-{small,base,large}-en-v1.5`, `bge-small-zh-v1.5` | Bert | CLS pooling |
| `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | Bert | XLM-RoBERTa despite its name; mean pooling |
| `sentence-transformers/{all,paraphrase}-mpnet-base-v2` | MPNet | mean pooling |
| `ibm-granite/granite-embedding-small-english-r2` | ModernBERT | CLS pooling |
| `Alibaba-NLP/gte-multilingual-base`, `gte-large-en-v1.5` | GTE | CLS pooling |
| `nomic-ai/nomic-embed-text-v1.5` | NomicBert | 768-dim, RoPE + SwiGLU, mean pooling |
| `nomic-ai/nomic-embed-vision-v1.5` | NomicVision | 768-dim ViT, 224px, CLS pooling |

`EmbeddingModel::list_supported()` / `models_map()` enumerate the built-in registry (HF repo + weight file + pooling).

## How it works

1. **Tokenize** — `BertTokenizer::encode_batch` → `input_ids` / `attention_mask` / `token_type_ids` (`TokenizedBatch`).
2. **Compile** — `RlxBertModel` / `RlxNomicModel` / `RlxVisionModel` build the encoder graph (via the sibling builder crate) and compile it for a `Device`; the compiled graph is cached per `batch`×`seq` (`recompile` on a new shape).
3. **Run** — inputs are marshaled to `f32` and fed to the compiled graph → `hidden_states` `[B, S, H]`.
4. **Pool** — `Pooling::{Mean, Cls, None}` (`pool_embeddings`), then optional `l2_normalize_in_place`.

Lower-level entry points: `RlxEmbed`, `compile_model` / `compile_model_cpu`, `assemble_vision_hidden`.

## Features

`embed` (tokenizers, **default**) · `hf-download` (Hub fetch) · `export` (`.rlxp` packages) · backends `metal` / `mlx` / `cuda` / `rocm` / `gpu` / `vulkan` / `coreml` (+ `all-backends`, `macos-gpu`, …).

```sh
cargo test -p rlx-embed
cargo build -p rlx-embed --features macos-gpu --release
```

`RLX_TEXT_ENCODERS=<folder of checkpoints>` makes `--test text_encoders` compare
tokens, embeddings, labels, reranker scores and filled masks with `transformers`
(references from `scripts/text_encoders_dump_reference.py real`).

Limits: `SentenceEncoder` runs CLS and mean pooling and no dense modules, and
`export` does not cover the `rlx-text-encoders` families.

## Export as an `.rlxp` package

`export` writes a checkpoint as a package that rlx runs with no rlx-models
code. `Model.open("e5.rlxp").embed(texts)` then works from any rlx language
binding:

```rust,ignore
rlx_embed::export::export_rlxp("multilingual-e5-base".as_ref(), "e5.rlxp".as_ref(), &Default::default())?;
```

The package holds the encoder graph at sequence lengths 16 to 512, an `embed`
entry, the tokenizer, and the `README.md` as its model card, with the
card's `license`. Weights that equal a checkpoint tensor, directly or
transposed, are referenced from `model.safetensors`, and the derived ones
(the fused attention weights) are embedded. multilingual-e5-base becomes an
89 MB package. To check it against `embed_with_rlx`:
`RLX_TEST_EMBED=<checkpoint dir> cargo test -p rlx-embed --features export --test export_rlxp`.

## License

GPL-3.0-only. © 2026 RLX contributors.
