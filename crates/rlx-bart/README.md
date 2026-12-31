# rlx-bart

BART and mBART encoder-decoders for RLX, in the HuggingFace layouts
`BartForConditionalGeneration`, `BartForSequenceClassification` and
`MBartForConditionalGeneration`: summarisation, zero-shot classification,
translation.

- BART: layer norm after each residual sum. mBART: before each sub-layer, plus
  one after each stack.
- Learned positions (position `p` is row `p + 2`), `scale_embedding`,
  `final_logits_bias`, tied or own `lm_head`. A stored `lm_head.weight` is
  always used, as in transformers 5. relu, gelu, gelu_new and silu.
- KV-cached decoder; cross-attention K/V are computed once per source.
- Greedy and beam search following transformers' `generate`: forced first and
  last tokens, `decoder_start_token_id`, length penalty, the three
  `early_stopping` modes, `no_repeat_ngram_size`, `min_length`. The settings
  come from `generation_config.json` or `config.json`.
- Zero-shot classification over an MNLI checkpoint, with the templates, scores
  and truncation of transformers' `zero-shot-classification` pipeline.
- Tokenizers: `tokenizer.json`; `vocab.json` with `merges.txt`; or
  `sentencepiece.bpe.model` with the language codes of mBART-25 or mBART-50.

Weights come from `*.safetensors` (one file or shards) or
`pytorch_model.bin`, the pre-1.6 format included. Every tensor must be expected
by the config or be on a short list of known leftovers
(`BartModel::unused_tensors`); anything missing, misshapen or unknown is an
error. So is a config or generation setting the crate does not implement.

## Usage

```sh
hf download sshleifer/distilbart-cnn-6-6 --local-dir weights/distilbart-cnn-6-6

rlx-bart --model-dir weights/distilbart-cnn-6-6 --file article.txt

rlx-bart --model-dir weights/distilbart-mnli-12-3 \
  --text "one day I will see the world" --labels travel,cooking,dancing
# 0.9854  travel
# 0.0074  dancing
# 0.0072  cooking

rlx-bart --model-dir weights/distilbart-mnli-12-3 \
  --text "A soccer game with multiple males playing." \
  --hypothesis "Some men are playing a sport."

rlx-bart --model-dir weights/mbart-large-50-many-to-many-mmt \
  --src-lang en_XX --tgt-lang de_DE --text "Where is the nearest train station?"
# Wo ist der nächstgelegene Bahnhof?
```

Repeat `--text` for a batch. `--task summarization` takes the settings from
`task_specific_params`, which transformers' `generate` does not do by itself.
`--help` lists the rest.

```rust
use rlx_bart::{BartClassifier, BartModel, BartTokenizer, DEFAULT_TEMPLATE, GenerateConfig, TokenBatch};

let mut model = BartModel::load(dir, Device::Cpu)?;
let tokenizer = BartTokenizer::load(dir, model.config())?;
let batch = TokenBatch::pad(&[tokenizer.encode(article)?], model.config().pad_token_id)?;
let out = model.generate(&batch, &GenerateConfig::from_dir(dir)?)?;
println!("{}", tokenizer.decode(&out[0])?);

let mut nli = BartClassifier::load(mnli_dir, Device::Cpu)?;
let tokenizer = BartTokenizer::load(mnli_dir, nli.config())?;
let scores = nli.zero_shot(&tokenizer, text, &labels, DEFAULT_TEMPLATE, false)?;
```

For translation call `set_source_language`, and put `lang_id(target)` into
`forced_bos_token_id` (mBART-50) or `decoder_start_token_id` (mBART-25).

## Parity

Against transformers 5.27 / torch 2.16 on CPU, three inputs each (two for
barthez, four pairs for the classifiers). The error is the largest absolute
difference over the largest reference value, on attended tokens; the reference
is double precision. "torch" is torch's own float32 pass against it.

| Checkpoint | encoder hidden (torch) | logits (torch) |
|---|---|---|
| `sshleifer/distilbart-cnn-6-6` | 7.6e-7 (1.2e-6) | 1.1e-6 (1.4e-6) |
| `sshleifer/distilbart-cnn-12-6` | 3.4e-6 (1.3e-5) | 9.2e-7 (7.5e-7) |
| `facebook/bart-base` | 7.0e-7 (5.4e-7) | 1.1e-6 (1.0e-6) |
| `facebook/bart-large-cnn` | 3.4e-6 (1.3e-5) | 2.1e-6 (2.4e-6) |
| `valhalla/distilbart-mnli-12-3` | | 3.4e-6 (1.1e-6) |
| `facebook/bart-large-mnli` | | 1.5e-6 (3.8e-7) |
| `moussaKam/barthez-orangesum-abstract` (mBART) | 2.3e-7 (2.2e-7) | 7.4e-7 (7.6e-7) |
| `facebook/mbart-large-en-ro` | 5.2e-7 * | 2.3e-5 * (3.3e-5) |
| `facebook/mbart-large-50-many-to-many-mmt` | 3.2e-7 * | 1.2e-5 * (1.1e-5) |

\* Against a float32 reference, to keep memory down. mBART's logits are that
sensitive in torch too: its float32 decoder lands as far from double precision.

The test allows 1e-5, or three times torch's own error where that is more, and
3e-5 against a float32 reference.

Generated tokens are identical for every input with the checkpoint's own
settings (four or five beams for all but barthez), greedy, and either
`--task summarization` or three beams with `early_stopping: "never"`; one
input at a time and as one padded batch. Tokenizer ids and decoded text are
identical on nine awkward strings per checkpoint. Zero-shot scores are within
2e-6 of the pipeline's, a text over 1024 tokens included.

```sh
cargo test --release -p rlx-bart      # tiny random models, no downloads

python scripts/bart_dump_reference.py real weights/bart-base /tmp/bart.safetensors
RLX_BART_MODEL=weights/bart-base RLX_BART_REFERENCE=/tmp/bart.safetensors \
  cargo test --release -p rlx-bart --test real_parity -- --nocapture
```

Without those two variables `real_parity` prints `SKIP` and passes. The tiny
fixtures cover BART, its classifier and mBART (scaled embeddings, own head):
encoder up to the last position, full and cached decoder over 80 tokens, and
five generation settings, at a relative tolerance of 1e-5.

## Speed and memory

CPU only, on a 16-vCPU machine that other jobs kept busy (load 12 to 16), with
the pure-Rust BLAS fallback; treat these as upper bounds. distilbart-cnn-6-6:
encoding 190 tokens takes 126 ms at best and 170 ms median, a decoder step 22 /
39 ms greedy and 92 / 128 ms with four beams. Graphs are built on first use,
when the decoder cache doubles, and when the batch size, the beam count or the
length bucket changes.

Graphs of one model share weight pages and a tied embedding exists once.
Peak memory with everything built: 2.4 GB for distilbart-cnn-6-6, 3.4 GB for
distilbart-cnn-12-6, 3.5 GB for bart-large-cnn, 3.2 GB for mbart-large-en-ro and
3.6 GB for mBART-50 (PSS; RSS counts shared pages once per graph and shows up
to 6.2 GB).

## Status

- Only the CPU backend has been run. The other backend features only forward to
  `rlx-runtime`. The self-attention cache goes through host memory every step,
  which will be slow on a GPU.
- Weights are held as f32, whatever the checkpoint stores.
- Sources longer than `max_position_embeddings` are an error in the API; the
  CLI cuts them and says so. There is no chunking of long documents.
- A list of several `forced_eos_token_id`s gives them equal scores; the lowest
  id wins here, while transformers' beam search leaves it to `torch.topk`.
- Not implemented: sampling, group and constrained beam search, repetition
  penalty, a decoder attention mask, decoder prompts in `generate`, GGUF,
  `BartForQuestionAnswering`, `BartForCausalLM`,
  `MBartForSequenceClassification`.
- Checkpoints whose encoder and decoder embeddings differ from
  `shared.weight` are refused.
