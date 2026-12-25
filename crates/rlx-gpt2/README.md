# rlx-gpt2

GPT-2, DistilGPT2 and OPT as causal language models on RLX. Both families are one
pre- or post-norm decoder with learned positions, so they share a graph; the crate
reads either checkpoint layout.

## Supported

| Family | `model_type` | Run with real weights | Same layout, not run |
|---|---|---|---|
| GPT-2 | `gpt2` | `openai-community/gpt2`, `distilbert/distilgpt2` | gpt2-medium, -large, -xl |
| OPT | `opt` | `facebook/opt-125m`, `facebook/opt-350m` | opt-1.3b and larger |

- Weights: `model.safetensors` or `pytorch_model.bin`, with or without the
  `transformer.` / `model.` prefix.
- GPT-2: Conv1D weights, tied or separate head, `scale_attn_weights`,
  `scale_attn_by_inverse_layer_idx`.
- OPT: `do_layer_norm_before` true and false, `word_embed_proj_dim` different from
  `hidden_size` (opt-350m), `enable_bias`, `layer_norm_elementwise_affine`,
  `_remove_final_layer_norm`.
- Tokenizer: `tokenizer.json`, or `vocab.json` with `merges.txt`. OPT prompts start
  with `</s>`.
- A missing or misshapen tensor is an error. Tensors that are not needed (the causal
  mask buffers, a stored copy of the tied head) are listed by
  `Gpt2Model::unused_tensors` with the reason.
- Quantized checkpoints, pruned heads and cross-attention are rejected.

## Library

```rust
use rlx_gpt2::{GenerateOptions, Gpt2Model, Gpt2Tokenizer};

let dir = std::path::Path::new("weights/gpt2");
let mut model = Gpt2Model::open(dir, rlx_runtime::Device::Cpu)?;
let tokenizer = Gpt2Tokenizer::from_dir(dir, model.config().arch)?;
let prompt = tokenizer.encode("The capital of France is")?;

let opts = GenerateOptions::sampled(64, 0.8, 1).top_k(40).top_p(0.95); // or greedy(64)
let out = model.generate_with(&prompt, &opts, &mut |_token| true)?;
println!("{}", tokenizer.decode(&out.tokens)?);
```

`Gpt2Model::logits` returns the logits at every position. `Gpt2Model` also implements
`rlx_runtime::LmRunner`; its `generate` uses the KV cache and stops at the end token,
which is part of the output. `rlx_gpt2::register()` adds the `gpt2` runner to
`lm_registry`.

The prompt is read in chunks of 64 tokens. A prompt that starts with the cached tokens
only runs its new part. Graphs are compiled for 128 positions and then for twice as
many each time the sequence outgrows them, so those steps are slower.

## Command line

```sh
cargo run --release -p rlx-gpt2 -- --weights weights/gpt2 --prompt "The capital of France is"
cargo run --release -p rlx-gpt2 -- --weights weights/opt-125m --prompt "The weather today" \
  --max-new-tokens 40 --temperature 0.8 --top-k 40 --top-p 0.95 --seed 1
cargo run --release -p rlx-gpt2 -- --weights weights/gpt2 --info
```

## Parity

Against `transformers` in float64, on the CPU. The error is the largest difference at a
position over that position's largest logit. Full and cached runs are compared at every
position of a prompt of about 100 tokens, the chunked prompt at its last position.

| Checkpoint | Full | Cached, token by token | Chunked prompt | PyTorch float32 | Greedy tokens equal |
|---|---|---|---|---|---|
| gpt2 | 6.9e-6 | 6.1e-6 | 1.7e-6 | 6.9e-6 | 128 of 128 |
| distilgpt2 | 2.2e-6 | 8.1e-6 | 1.6e-6 | 1.9e-6 | 128 of 128 |
| opt-125m | 2.2e-6 | 4.4e-6 | 9.0e-7 | 2.4e-6 | 128 of 128 |
| opt-350m | 2.0e-6 | 2.2e-6 | 2.0e-6 | 1.2e-6 | 128 of 128 |

The likeliest token is the same at every position.

```sh
cargo test --release -p rlx-gpt2                       # tiny random models, offline
python scripts/gpt2_dump_reference.py real weights/gpt2 /tmp/gpt2.safetensors
RLX_GPT2_PARITY=weights/gpt2=/tmp/gpt2.safetensors \
  cargo test --release -p rlx-gpt2 --test parity -- --nocapture
```

Without `RLX_GPT2_PARITY` the second test prints SKIP and passes.
`scripts/gpt2_dump_reference.py tiny crates/rlx-gpt2/tests/fixtures` regenerates the
offline fixtures.

## Speed

Greedy decoding in the parity run above, float32, CPU, without OpenBLAS. The machine
was shared and heavily loaded, and repeated runs differed by more than a factor of two,
so these are not a benchmark.

| Checkpoint | Median ms/token | Fastest ms/token |
|---|---|---|
| gpt2 | 136 | 45 |
| distilgpt2 | 41 | 16 |
| opt-125m | 93 | 47 |
| opt-350m | 222 | 81 |

## Status

- Only the CPU backend was run. `--device` accepts others; they are untested.
- One sequence at a time: no batches, no left padding.
- No GGUF, no quantized weights, no `.rlxp` export, no saving or restoring of the cache.
- Unknown `config.json` keys are ignored without a warning.
