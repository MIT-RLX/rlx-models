# rlx-muse

Meta's Muse models on RLX: text, images, video and (Muse Spark) audio in, text
out.

| checkpoint | format | runs with |
|---|---|---|
| [`Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B), [`-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | BF16 safetensors | this crate |
| `Muse-Glimmer-1.5-30B-INT4`, `-NVFP4` | safetensors, kept packed | this crate |
| `Muse-Glimmer-30B-GGUF`, `Muse-Glimmer-1.5-30B-GGUF` | GGUF + `mmproj-*` + `dflash-*` | this crate; text alone also on [`rlx-llama32`](../rlx-llama32) |
| [`Muse-Spark-Open-816B-A42B`](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B), `-NVFP4` (gated) | safetensors | this crate, experts paged from disk |
| Muse Spark GGUFs (e.g. `unsloth/Muse-Spark-Open-816B-A42B-GGUF`) | split GGUF + `mmproj-*` | this crate, experts paged from disk |

The ExecuTorch repositories (`.pte`) are not read.

```bash
just fetch-muse-glimmer                       # 1.5 INT4 GGUF, mmproj, drafter: 19 GB
just features=metal muse --weights weights/lm/muse-glimmer-1.5-gguf \
    --prompt "What is in this picture?" --image photo.jpg --device metal
# a clip as frames, a drafter, sampling
… --frames frames/ --fps 24
… --draft weights/lm/muse-glimmer-1.5-gguf/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
… --temperature 1 --top-p 0.95 --top-k 64 --effort low
# Muse Spark: audio, experts read from disk through a 32 GB cache
just features=metal muse --weights DIR --audio clip.wav --prompt "Transcribe." \
    --experts paged --cache-gb 32 --device metal
```

```rust
use rlx_muse::{Encoders, Image, MuseModel, MuseOptions, Prompt};

let mut enc = Encoders::open(Encoders::find(weights)?, device)?;
let img = enc.image(&Image::open("photo.jpg")?)?;     // `placeholder()` text and `rows()`
let mut m = MuseModel::open(weights, MuseOptions::new(device))?;
let out = m.step(&Prompt { ids, rows: img.rows().to_vec() }, false)?;
```

`rlx_models::run::auto_runner` opens the safetensors releases and Muse Spark
GGUFs with runner `muse` (facade feature `muse`, text only); a Muse Glimmer
GGUF goes to `rlx-llama32`.

## Model

Muse Glimmer: 52 layers, three with a 2048-token sliding window and rotary
positions for each global one without any. Queries and keys are RMS-normalized
per head and scaled by 3.87; the attention output is multiplied by a sigmoid of
a projection of the layer's input; both residual branches are normalized after
the block too; logits are scaled and capped with `20·tanh(x/20)`.

Muse Spark adds a norm on the attention output, learned residual gates, and
256 experts (top 8, sigmoid router with a bias on the selection) that work in a
4096-wide latent space.

Details that are easy to get wrong:

- Token embeddings are RMS-normalized, image / video / audio rows are not
  normalized again, and the drafter gets the embeddings *without* the norm.
- Glimmer 1.0 and Spark read the vision tower's position table with rows and
  columns exchanged; 1.5 (`use_ij_pos_encoding`) does not, and averages video
  patches 2×2.
- The global layers of Spark are 1, 5, …, 61, not every fourth from 3.
- A GGUF folds the query scale and the residual-gate temperature into its
  tensors.

## Weight formats

INT4 language-model tensors (groups of 256, scale and fractional offset) are
rewritten as `Q4_K` blocks, group-32 INT4 as `Q4_1`, INT8 as `Q8_0`, NVFP4 as
ggml's `NVFP4` with the outer scale in the graph. BF16 stays packed on Metal;
elsewhere, linear layers widen to f32 (about 4 bytes a weight: use a quantized
release for the 30B).

## Checked

Against transformers' `MuseGlimmer` / `MuseSpark` classes in float64
(`scripts/muse_reference.py`, small random checkpoints in the release's tensor
names), largest error over the logits' RMS, on CPU, Metal, MLX, wgpu, CUDA (RTX 3080 Ti),
ROCm (Radeon 780M) and Vulkan (both GPUs):

| | largest error |
|---|---|
| layer outputs and logits, past the window, prefill and token by token | 1.1e-4 |
| rollback and re-verification | 5e-5 |
| paged experts, BF16 and NVFP4, with a cache of about two experts | 8e-5 |
| image, video and audio rows | 8e-6 |
| logits with media in the prompt | 1.5e-4 |

transformers has no Glimmer 1.5 vision code; that reference follows llama.cpp's
`mtmd`.

On released weights: the first four layers of Muse-Glimmer-1.5-30B-INT4 with a
4096-token slice of the vocabulary, from the safetensors and from the Q4_K
GGUF, against transformers in float32: the same argmax at all 40 positions
(largest logit error 5.7e-4 of their RMS on every backend above). The two releases hold the same 4-bit codes but not the same
layer norms: the GGUF stores `1 + w` rounded to bf16, which moves its logits by
1.5e-2 of their RMS, so it is compared with a reference rounded the same way.
The headers of all nine Muse text checkpoints above and their
mmproj files resolve to every tensor the graphs read. The GGUF tokenizer
equals `tokenizer.json` on mixed-script text.

The complete Muse-Glimmer-1.5-30B-INT4 Q4_K GGUF runs on a 20-thread laptop CPU
(i9-12900H) and on a 16 GB RTX 3080 Ti Laptop (CUDA), with the same 48 greedy
tokens on both. Text and photo questions are answered correctly, and a code word
placed before an 8453-token document is recalled at each context below.

| | memory | per token | prompt |
|---|---|---|---|
| CPU | 16 GB, and 14.6 GB of file cache the system can take back | 0.34 s | 164 tokens in 23 s |
| CUDA, context 1024 | 14.4 GiB | 0.07 s | 164 tokens in 4 s, upload included |
| CUDA, context 16384 | 15.1 GiB | 0.08 s | 8453 tokens in 82 s |
| CUDA, context 32768 | 15.4 GiB | 0.10 s | 8453 tokens in 98 s |
| CUDA, context 65536 | 15.5 GiB + host | 0.25 s | 8453 tokens in 155 s |

What makes it fit: every graph maps one copy of the weights (`rlx-muse` turns
`RLX_CUDA_SHARED_PARAMS` on for its own compiles; set it to 0 to opt out) and only
one executable exists at a time (`MuseOptions::one_graph`, a compile at each
switch). Prompt runs take up to 512 tokens where they fit (`--prefill-chunk`
overrides). When the weights do not fit next to the context, their tail stays in
host memory and is read over the bus (`MuseModel::host_weights`; the CLI says how
much): that is what a 64K context costs time for.

Drafting (`--draft`) does not pay on this machine: the same 48 tokens, prompt
included, take 45 s against 41 s on the CPU, and 12.3 s against 7.2 s on the card
with the drafter on the CPU (`--draft-device cpu`; it has no room beside the
model). 28% of the drafts are kept, 5.2 tokens per target run.

CUDA matmuls default to TF32, which moves logits by up
to 4e-2 of their RMS on the small checkpoints; the tests set
`RLX_CUDA_NO_TF32=1`.

Not run: Muse Spark's released weights, the complete Glimmer on a GPU other than
that one, and Glimmer 1.0's. Tool definitions and tool calls are not rendered by `chat`. Video
takes frames as image files; nothing here decodes a container.

```bash
just test-muse                 # no downloads
just test-muse-parity PY metal # tiny references; PY has torch + transformers >= 5.28
just test-muse-headers         # real headers in sparse files (0.7 GB)
just test-muse-prefix PY metal # 2.2 GB of released weights
```
