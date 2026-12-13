# rlx-inkling

[Inkling](https://huggingface.co/thinkingmachines/Inkling) ([thinkingmachines/Inkling](https://huggingface.co/thinkingmachines/Inkling)) — natively multimodal decoder-only MoE (text / image / audio → text) — and **Inkling 2 Mini** (below).

| Property | Value |
|----------|--------|
| Arch tag | `inkling_mm_model` / `InklingForConditionalGeneration` |
| Inkling (released) | ~975B total / ~41B active (66 layers, 256 routed + 2 shared, top-6) |
| Inkling-Small | ~276B / ~12B active — [thinkingmachines/Inkling-Small](https://huggingface.co/thinkingmachines/Inkling-Small), BF16, 42 layers (35 sliding + 7 global), hidden 4096, 32 heads / 8 KV, 2 dense + 40 MoE layers, expert width 2048, 8 MTP heads (`InklingVariant::Small`) |
| Context | up to 1M tokens (full) |
| Attention | hybrid sliding-window + global; **relative** logits (not RoPE); short causal convs |
| MoE | sigmoid router, shared-expert sink (joint normalize with selected experts) |

## Inkling 2 (Mini) — `rlx_inkling::inkling2`

[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
(26.4B total / 3.4B active; text and images) — a different network from Inkling 1:
24 layers whose middle 12 run three times (48 applications), attention
residuals over 6-layer blocks instead of a plain residual stream, clipped
value-normalized attention with per-query sinks and an output gate, relative
position bias (no RoPE), input-dependent K/V convolution taps on the 4 full
layers, and a 128-expert top-8 sigmoid MoE with softcapped SwiGLU. Images go
through a 23-layer ViT ([`vision`](src/inkling2/vision.rs)) that gives one
language-model embedding per 40 × 40 pixel tile.

```bash
just fetch-inkling2-mini UD-Q4_K_M          # 16.6 GB GGUF + tokenizer.json
just features=metal inkling2 --weights weights/lm/inkling-2-mini-gguf --prompt "…" --device metal [--effort low] [--timing]
just fetch-inkling2-mini UD-Q4_K_M F32      # + mmproj-F32.gguf (1.3 GB; BF16 / F16: 0.64 GB)
just features=metal inkling2 --weights weights/lm/inkling-2-mini-gguf --image photo.png --prompt "What is in this picture?" --device metal
just test-inkling2                          # RLX_TEST_DEVICE=metal|mlx|ane with features=metal|mlx|coreml
```

Images: `--image` (repeatable) puts each image ahead of the text in the user
turn as the chat template does (`<|content_image|>` + one `<|unused_200054|>`
per tile). The tower is read from `--mmproj`, else an `mmproj-*.gguf` beside the
weights, else the HF checkpoint directory (`model.visual.*`). Preprocessing is
the released processor's: pad to whole tiles with −1 on the 0–255 scale,
scale to [−1, 1], alpha composited onto the 8-px 204 / 153 checkerboard.
Library: `VisionTower::open(path, device)?.encode(&Image::open(png)?)`, then
`expand_image_tokens` on the prompt ids and `Inkling2Model::feed_with_images`.
Image rows enter the trunk as they are; only token rows get the embedding norm.

| Reads | Notes |
|---|---|
| `unsloth/Inkling-2-Mini-GGUF` top-level files | `general.architecture = inkling2` from llama.cpp PR #32695: `block_count` counts applications, global `loop_res_query` / `loop_kv_res_query`, `loop_{attn,k,v,mlp}_*` controllers |
| `Mainline_Support/` copies (were `Shard_Rewrite/`), `ggml-org/Inkling-2-Mini-GGUF` | `inkling2_loop` (llama.cpp master): per-layer `loop_msg_query`, `loop_{q,k,v,ffn}_ctrl_*`. Those files end in `.gguf_file`; pass the file itself or rename it |
| The released safetensors | raw `model.llm.*` names; ModelOpt NVFP4 experts (layers 0–19) and MXFP8 experts (20–23) both kept packed and exact (`Mxfp8Banks::Dense` widens the MXFP8 ones to f32) |

Quants: all ten Unsloth files (IQ1_S … Q8_K_XL). The low-bit ones carry ggml's
`Q2_0` (type 42, 64-value blocks, `GgufQ2_0G64`) and one MXFP4 tensor; rlx reads
both since the layout fixes listed below.

How it runs: one graph per chunk size, written with the `rlx!` expression DSL
([`flow`](src/inkling2/flow.rs)); `t` new tokens on top of the cached state,
so prefill (chunks of 32, padded) and decode (`t = 1`) are the same code. Each
of the 48 applications owns a cache slot (K/V rows + four 3-row convolution
tails, [`session`](src/inkling2/session.rs)); sliding-window slots are
1024-row rings. All slots' K rows form one tensor and the V rows another;
where rlx keeps persistent handles (`device_supports_resident_kv_row_feed`:
CPU, Metal, MLX, CUDA, ROCm, wgpu, Vulkan — run here on the first three) they
stay in the executable
(`bind_gpu_handle`) and a run copies only its new rows into them
(`feed_kv_row`, one per slot and token), so nothing cache-sized crosses to the
host per step. CoreML, and `resident_kv: false` / `RLX_DISABLE_GPU_KV=1`, keep
them on the host. Attention groups the query heads by KV head and scores the
cache and the new rows apart, so the cache is never concatenated or repeated
per head. GGUF NVFP4 banks pass through as
stored (rlx's `GgufNVFP4` is ggml's `block_nvfp4`); ModelOpt's NVFP4 is
rewritten losslessly into those blocks, and its MXFP8 banks run as
`MlxMxfp8` codes with decoded group scales. Per-expert factors (`.scale`, or
ModelOpt's `amax / outer_scale_denominator`) are applied after each expert
matmul.
`auto_runner` builds it as runner `inkling2` (facade feature `inkling`).

Verified (tiny random checkpoints in the raw HF layout, 8 layers, core [2, 6)
× 3, 14 tokens past the 5-token window and 6-token relative extent, log
scaling and clips active):

| Test | Result |
|---|---|
| vs `scripts/inkling2_reference.py` (plain torch, f64: transformers' `modular_inkling2.py` layers + llama.cpp's loop) — float, NVFP4 + MXFP8 experts | ≤ 2e-5 relative on CPU, Metal, MLX, CoreML (tolerance 1e-4; f32 reduction order alone ≈ 2e-5) |
| Both GGUF layouts written from the HF fixture vs the HF run | same tolerance; NVFP4 written in ggml's layout with `.scale = amax/den` |
| One **real** NVFP4 expert (`blk.0.ffn_down_exps`, expert 0) range-fetched from Unsloth's `UD-Q4_K_M` (both layouts) and the released safetensors (`scripts/inkling2_fetch_expert.py`, 4.4 MB; `RLX_INKLING2_PROBE_DIR=… cargo test -p rlx-inkling --release --test inkling2_real_expert`) | bit-identical (max \|Δ\| = 0): `.scale` equals `amax / den` |
| Prefill in padded chunks, then one token at a time, through ring wrap-around | == one-shot run |
| Sabotage: τ dropped from the relative states / forget gate dropped / K,V message queries swapped / ring slot or conv tail off by one | 0.55 / 1.13 / 1.42 / 1.55 / 1.22 relative — all caught |
| Variable-pass loop (`is_varloop` / `loop.varying`): the float fixture is one; run at 1 and 2 passes (`Inkling2Options::passes`, `--passes`) vs the reference (`run … --passes N`), and through an `inkling2_loop` GGUF | ≤ 4e-6 relative; a fixed loop (the quantized fixture, like the released Mini) refuses another count |
| Resident K/V vs host K/V over a conversation switching prefill ↔ decode executables four times through the ring wrap | identical (0) on CPU, Metal, MLX (CoreML stays on the host); a resident row written one off is 1.03 relative. Query heads put in the wrong KV group: 1.24 |
| **Real weights**, first 6 layers of the released safetensors (one attention-residual block incl. full-attention layer 5, real NVFP4 experts, 201k embedding + LM head; `just fetch-inkling2-prefix`, 5.6 GB range-fetched), 36-token chat prompt, `just test-inkling2-real` | ≤ 1.8e-6 relative over all 36 × 200058 logits on CPU, Metal, MLX, top-1 equal on every row; chunked + stepped ≤ 1.5e-6 |
| **Real vision**: the released 23-layer ViT + projector (`fetch … --vision`, 0.64 GB) on a 320 × 240 photo (48 tiles), spliced into that prefix in the chat template with a question (74 tokens; `run … --image-file`) | features ≤ 1.8e-6, logits ≤ 5.3e-6 relative on CPU, Metal, MLX, top-1 equal on all 74 rows; chunked (image across a chunk boundary) ≤ 1.8e-6 |
| Contract: published `config.json`, the 1244-tensor safetensors manifest and both Q4_K_M headers (range-fetched) | every tensor read, every read tensor present with its shape, both ways |
| Vision (`tests/inkling2_vision.rs`): a 20 × 21 image padded to 3 × 3 tiles, 2 ViT layers, the 3 × 3 position table resampled to 6 × 6, through the projector and spliced into the trunk, vs the reference (`run … --image`) | features ≤ 4e-7, logits ≤ 6e-5 relative on CPU, Metal, MLX, CoreML; chunked prefill splitting the image == one run. Sabotage: RoPE axes swapped 0.15 relative |
| Vision on the **real** files: every non-layer tensor and all of layer 0 of `mmproj-BF16.gguf` vs the released safetensors (range-fetched, ~70 MB), patch embedding read in rlx's (row, col, channel) order | bit-identical (the square position table included) |
| Image prompt vs the released `tokenizer.json` (`RLX_INKLING2_TOKENIZER=…`) | same ids as HF `tokenizers`; placeholder = 200054 |

Decode cost of the cache, Mini geometry (48 slots of 8 × 128, ctx 4096) on a
tiny trunk — `make-tiny DIR --bench-cache`, then `--example
inkling2_kv_bench -- DIR --device D`, on a loaded M-series Mac (numbers move
±20% run to run): Metal 147–159 ms/token with host K/V and the old
per-head-repeated attention → 100–122 resident with grouped attention; CPU
156–198 → 144–151. What is left on Metal is per-step graph dispatch, about the
same at ctx 256. On the CPU the 4096-row slots still cost ~100 ms more than
1024-row ones (the cache transposes inside attention).

**Full model, Metal** (`UD-Q4_K_M` + `mmproj-F32`, loaded M-series Mac):
coherent chat ("The capital of France is Paris.") and image answers ("Two
cats."), **~8–9 tokens/s decode** (0.11 s/token; it started at ~3 s), 26-token
prefill ~4 s warm. What got it there:
- packed weights read straight from the GGUF mmap at upload, once
  (`PackedBytes`), and shared by the prefill and decode executables in
  rlx-metal's weight buffer (Q8_0 / NVFP4 / MXFP4 / Q5_K): footprint 45 → 26 GB;
- expert matmuls routed on the GPU (`*_mv_routed_f32`: the expert of each row
  is read in the kernel) — no host sync per call, zero syncs per decode step;
  NVFP4 / Q5_K experts never dequantized to f32;
- one gate/up and one down expert matmul per layer over all 8 routed slots
  (was 8 of each);
- K/V cache stored head-major (`[kv, cap, hd]` per slot), so attention reads
  it without a transpose;
- the LM head's decode GEMV no longer reserves the 1.85 GB f32 dequant
  scratch it never uses, in each executable (Q4_K_M 27.0 → 23.3 GB peak,
  IQ1_M 15.4 GB), and `Q8_K_XL`'s BF16 projections and LM head stay packed
  on Metal (`Inkling2Source::with_bf16_linears`): 37.6 → 29.0 GB.
A cold first prefill is bound by reading 16.6 GB off the disk (~1 GB/s on a
USB SSD).

Decode on the real 6-layer prefix (warm, ctx 4096, `inkling2_kv_bench` on that
directory; a loaded M-series Mac): Metal 60 ms/token, MLX ~240 (its GGUF
grouped matmul is a host kernel; it used to copy every expert bank off the
device per call, 2.35 s/token), CPU ~170 with the dequant cache off. The full
model runs 8× the layer applications through the same LM head.

Memory on the CPU (that 6-layer prefix): every weight lives once in the
scope's shared pages (5.95 GB, all 43 large params; projections reading one
input are concatenated by the builder, `lin_many`, because the compiler's own
sibling-matmul concat made a private copy per executable). macOS `footprint`
still charges a shared page once per mapping, so it shows 5.7 GB for the first
executable and ~3.7 GB more per further one (prefill / decode / all-logits
shapes) that is not physically there. `ps` adds ~8 GB more: macOS malloc's
large-allocation cache holding the freed build-time weight copies
(`MallocLargeCache=0` shows the real figure; the cache empties under memory
pressure). The CPU dequant cache adds f32 copies of the experts it has used,
up to its budget (`RLX_DEQUANT_CACHE_MAX_BYTES`).

**Not yet:** the whole real model end to end — the 6-layer prefix and the
real vision tower above are the real-weight checks; nothing has been compared
with llama.cpp or generated from the full released checkpoint. The MTP draft heads
(`mtp.safetensors`: a 3-layer block drafter fed by target layers 5 / 23 / 41 /
48, `mask_embed`, block 8, a "Markov" RNN head) have no public implementation
— transformers drops them and llama.cpp's converter skips their tensors — so
there is nothing to port against. The ViT attends over every
patch at once, so a 1920 × 1080 photo (1296 tiles, 5185 patches) needs
≈ 1.7 GB of attention scores; llama.cpp caps an image at 4096 tiles. K/V state lives on the host and is copied into every run, which is
simple but costs bandwidth at long contexts.

### Majorana 1 (1.716 bits per weight)

[`SyzygyResearch/Majorana-1`](https://huggingface.co/SyzygyResearch/Majorana-1) is Inkling-2-Mini's
26 B text parameters in 5.6 GB (`inkling_packed_v1`). `inkling2::majorana::materialize` decodes it into
the stock checkpoint this crate runs — experts as MXFP8, everything else BF16, no vision tower or MTP
block — transcribing `decode.py materialize` (read, not run):

```bash
just fetch-majorana                    # 5.6 GB → weights/lm/majorana-1
just majorana-materialize              # → weights/lm/majorana-1-decoded (27 GB, ~3 min, 11 GB peak)
just features=metal inkling2 --weights weights/lm/majorana-1-decoded --prompt "…" --device metal
```

The format is a trellis code: each 16 × 16 tile is a bit stream read as overlapping 16-bit states,
each state indexes a computed codebook (1- or 4-wide), tiles along an anti-diagonal share a gain, and
incoherence processing is undone — randomized Hadamard transforms (radix 2, 12 or 20) with stored signs
on both sides. The embedding adds an orthonormal DCT across 9 blocks; the head is row-sorted with
per-row and per-group scales.

Checked against the **base model's own weights** (range-fetched): attention projections cos 0.996, the
embedding and head 0.97–0.98, and the experts' fidelity rises with the rate each was given — layer 20
`down`: 1.00 bpw 0.82, 1.50 bpw 0.91, 2.50 bpw 0.976, 3 bpw 0.989 — the signature of a correct decode
(a wrong head order or rotation gives ~0 everywhere). Primitives are unit-tested (Hadamard and DCT
orthogonality, state windows vs bit reads, the E4M3 encoder vs its definition over every tie). The
decoded model reasons and answers correctly on Metal.

## Inkling 1 status

Scaffold + synthetic text forward + **header-only** shape probes. Inkling-Small's
published `config.json` and full 1048-tensor manifest (names, dtypes, shapes,
including the MTP heads and both towers) are committed under
`tests/fixtures/small/` and checked in both directions by
`cargo test -p rlx-inkling --test small_manifest`; regenerate with
`python3 -I crates/rlx-inkling/scripts/fetch_small_manifest.py DIR` (safetensors
headers over HTTP Range, no weight bytes).

- HF `config.json` parse (text / vision / audio / MTP)
- Checkpoint weight-name map (HF `wq_du` / `w13_dn` layout → transformers-style names)
- Chat helpers (`reasoning_effort`, role / content special tokens)
- Tiny eager CPU text forward (dense + MoE layers) for shape / unit checks
- Safetensors **header** probing (KB of I/O — never downloads full shards)

**Compiled text graph (CPU):** `rlx_inkling::graph` builds the text-trunk prefill
as an `rlx-flow` graph — relative-position bias via `GatherElements`, additive
sliding/causal masks, sconv as pad + shifted multiplies, sigmoid router with
`TopK` + `GroupedMatMul` experts, shared-expert sink, log scaling on global
layers, last-row unembed. `forward_logits_compiled(cfg, weights, ids, device)`
runs it; `tests/graph_parity.rs` compares it with the eager forward on seeded
noise weights (4 layers, window 4, relative extent 6, 12 tokens, log scaling and
mup on, padded vocab) and fails under each of four deliberate breakages.
`weights::text_weights_from_hf` turns HF-named tensors into the eager schema,
including the interleaved gate/up de-interleave (`gate = even rows`,
`up = odd rows`), and `hf_text_plan` is checked against Small's real manifest.

**Corrected against transformers:** logits are `lm_head(hidden / mup)` cut to
`unpadded_vocab_size` (the eager path used to multiply, invisible while the
fixtures use `mup = 1`), and global layers scale queries and relative bias by
`1 + alpha·ln(max(1, (pos+1)/n_floor))` (1.0 below 128k tokens).

**Not yet:**
- Generation on real weights. Small is ~550 GB in BF16; nothing here has run on
  it. The graph is checked against the eager reference, which is checked against
  transformers only on the tiny fixture (where `mup = 1` and no log scaling).
- No KV cache or decode graph (`InklingRunner` still recomputes), no
  `auto_runner` registration, no streaming/paged experts, no quantised weights.
- The graph is verified on CPU only; `GatherElements` may not lower elsewhere.
- Vision HMLP, audio dMel encode, MTP draft heads, GGUF.

## Verification without the 1.9 TB download

| Tier | What it proves | Cost |
|------|----------------|------|
| `just test-inkling` | Config parse, renames, eager math, fixture headers | CPU seconds, no HF |
| `just test-inkling-parity` | Eager text logits vs transformers dump (tiny) | fixture in-repo; regenerate needs `transformers>=5.14` |
| `--probe-remote` (`hf-probe`) | Real Hub safetensors **shapes** vs config | config+index + a few header Range GETs |
| `--probe-gguf-remote` (`hf-probe`) | Unsloth GGUF names/dtypes/shapes for the RLX loader | meta shard (~13 MB) + weight-shard **prefix** (~tens of KB) |
| Local `--model-dir DIR --probe` | Same, against shards already on disk (headers only) | disk seeks |
| Full Unsloth GGUF on disk | Actual generation | ≥~270 GB IQ1_S — later |

Do **not** put full BF16 in CI. Even one shard is ~tens of GB; headers are enough to catch layout / dim bugs.

```bash
# Always-on gate (includes hf_tiny_parity vs checked-in transformers dump)
just test-inkling
just test-inkling-parity

# Regenerate the tiny HF dump (optional; needs transformers>=5.14 + torch)
#   python crates/rlx-inkling/scripts/dump_hf_tiny_parity.py

# Real HF shapes (network; no weight payload)
cargo run -p rlx-inkling --features hf-probe --release -- --probe-remote

# Unsloth GGUF layout for the RLX loader (Range headers only)
just inkling-probe-gguf
#   just inkling-probe-gguf -- --quant UD-IQ1_S --write-json /tmp/inkling-gguf-sniff.json

# If you already have a partial snapshot with some .safetensors files:
just inkling -- --model-dir DIR --probe
```

Inference stays on **RLX**. [unsloth/inkling-GGUF](https://huggingface.co/unsloth/inkling-GGUF) is the weight format (~270 GB 1-bit) — not a llama.cpp runtime dependency.

## CLI

```bash
just inkling -- --synth
just test-inkling
just inkling -- --model-dir /path/to/thinkingmachines/Inkling --probe
```

```bash
cargo run -p rlx-inkling --features hf-probe --release -- --probe-remote
cargo test -p rlx-inkling
```

## Public API

```rust
use rlx_inkling::{InklingConfig, chat, eager, synth};

let cfg = InklingConfig::from_json_path("config.json")?;
let prompt = chat::format_user_turn("Hello", chat::ReasoningEffort::High);
let tiny = synth::tiny_cfg();
let w = synth::synthetic_text_weights(&tiny);
let logits = eager::forward_logits(&tiny, &w, &[1, 2, 3])?;
# anyhow::Ok(())
```

## How it fits

Unique pieces vs Llama / Qwen MoE trunks (relative attention, sconv residual branches, shared-expert sink) need first-class ops before a compiled runner can match transformers / SGLang. This crate holds the config + name map + reference eager path while that lands.
