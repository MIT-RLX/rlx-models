# rlx-t5

T5 encoder-decoder text-to-text models for RLX: T5, Flan-T5 (T5 v1.1), mT5 and
UMT5, in the HuggingFace `T5ForConditionalGeneration` layout, plus the encoder
on its own (`T5EncoderModel`), as diffusion models use it.

- Relative position buckets (bidirectional encoder, causal decoder), one table
  per stack for T5 / mT5 and one per layer for UMT5.
- `relu`, `gated-gelu` and the other `ACT` / `gated-ACT` feed-forwards with
  relu, gelu, gelu_new or silu; `d_kv * num_heads` may differ from `d_model`.
- Tied head with the `d_model^-0.5` scale, or a separate `lm_head`. A stored
  `lm_head.weight` is always used, as in transformers 5.
- Padded batches with attention masks, on either side.
- KV-cached decoder; cross-attention K/V are computed once per source.
- Greedy and beam search following transformers' `generate`: length penalty,
  the three `early_stopping` modes, `no_repeat_ngram_size`, `min_length`.
- `tokenizer.json`, or `spiece.model` when there is no other (mT5).

Weights come from `*.safetensors` (one file or shards) or
`pytorch_model.bin`. Every tensor must be expected by the config or be on a
short list of known leftovers (`T5Model::unused_tensors`); anything missing,
misshapen or unknown is an error. So is a config or generation setting the
crate does not implement.

## Usage

```sh
hf download google-t5/t5-small --local-dir weights/t5-small

rlx-t5 --model-dir weights/t5-small --task translation_en_to_de \
  --text "The house is wonderful."
# Das Haus ist wunderbar.

rlx-t5 --model-dir weights/flan-t5-small --beams 4 \
  --text "Answer the question: what color is the sky?"

# Encoder hidden states only
rlx-t5 --model-dir weights/t5-small --text "a photo of a cat" --encode out.safetensors
```

`--task` reads the prefix and settings from `task_specific_params` in
`config.json`. Repeat `--text` for a batch; `--help` lists the rest.

```rust
use rlx_t5::{GenerateConfig, T5Encoder, T5Model, T5Tokenizer, TokenBatch};

let tokenizer = T5Tokenizer::load(dir)?;
let ids = tokenizer.encode("translate English to German: The house is wonderful.")?;
let batch = TokenBatch::pad(&[ids], 0)?;

let mut model = T5Model::load(dir, Device::Cpu)?;
let out = model.generate(&batch, &GenerateConfig { num_beams: 4, ..Default::default() })?;
println!("{}", tokenizer.decode(&out[0])?);

// [batch, len, d_model]; also loads encoder-only checkpoints
let hidden = T5Encoder::load(dir, Device::Cpu)?.encode(&batch)?;
```

`TokenBatch::unmasked` lets pad tokens be attended, which is what FLUX does.

## Parity

Against transformers 5.27 / torch 2.16 on CPU: six prompts for T5 and Flan-T5,
three for mT5 and UMT5. The error is the largest absolute difference over the
largest reference value; the reference is double precision. "torch" is torch's
own float32 pass against the same reference.

| Checkpoint | encoder hidden (torch) | decoder logits (torch) |
|---|---|---|
| `google-t5/t5-small` | 2.8e-6 (1.8e-6) | 4.5e-6 (2.8e-6) |
| `google/flan-t5-small` | 2.3e-6 (1.6e-6) | 1.2e-6 (6.8e-7) |
| `google/mt5-small` | 1.3e-6 (1.7e-6) | 8.7e-6 (4.7e-6) |
| `google/umt5-small` | 1.4e-6 (3.9e-6) | 3.0e-5 (2.1e-5) |

The test allows 1e-5, or three times torch's own error where that is more.

Generated tokens are identical for every prompt with greedy, beam 4, and beam 3
with `length_penalty` 2, `early_stopping`, `no_repeat_ngram_size` 2 and
`min_length` 5, one prompt at a time and as one padded batch. Tokenizer ids and
decoded text are identical too.

```sh
cargo test --release -p rlx-t5        # tiny random models, no downloads

python scripts/t5_dump_reference.py real weights/t5-small /tmp/t5.safetensors
RLX_T5_MODEL=weights/t5-small RLX_T5_REFERENCE=/tmp/t5.safetensors \
  cargo test --release -p rlx-t5 --test real_parity -- --nocapture
```

Without those two variables `real_parity` prints `SKIP` and passes. The tiny
fixtures cover all four variants: encoder (right, left and no padding, and a
source longer than `relative_attention_max_distance`), full and cached decoder,
and four generation settings, at a relative tolerance of 1e-5.

## Speed

CPU only, on a 16-vCPU machine that other jobs kept busy (load 30), with the
pure-Rust BLAS fallback; treat these as upper bounds. t5-small: 7 ms at best and
12 ms median per greedy token, 20 / 40 ms per step with four beams, 25 ms to
encode a short prompt. Graphs are built on first use and again when the batch
size, the beam count or the power-of-two length bucket changes.

## Status

- Run with real weights: the four small checkpoints above. The base and larger
  sizes use the same graphs but have not been run.
- Only the CPU backend has been run. The other backend features only forward to
  `rlx-runtime`. The self-attention cache goes through host memory every step,
  which will be slow on a GPU.
- Weights are held as f32. For XL / XXL encoders `rlx-flux1` has a chunked,
  quantized path.
- The token embedding table is kept on the host in addition to the head in the
  step graph.
- Not implemented: sampling, group and constrained beam search, repetition
  penalty, a decoder attention mask, decoder prompts in `generate`, GGUF,
  LongT5 and Switch Transformers, classification heads.
- With `spiece.model` only the `<extra_id_N>` sentinels are recognised as
  special tokens in the input text.
- Checkpoints whose encoder and decoder embeddings differ from
  `shared.weight` are refused.
