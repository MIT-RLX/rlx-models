# rlx-kimi-k3

Kimi-K3 (Moonshot AI) for RLX — a multimodal MoE model.

**Text backbone (`KimiLinear`, 93 layers, hidden 7168):**
- **KDA** (Kimi Delta Attention) — gated delta-net linear attention (short causal
  conv on q/k/v + silu, L2-normed keys, gated-RMSNorm output) via `Op::GatedDeltaNet`.
- **MLA** (NoPE) — DeepSeek-style multi-head latent attention, **no** rotary
  embedding, optional sigmoid output gate. Interleaved with KDA per `linear_attn_config`.
- **LatentMoE** — 896 routed experts (16 active, MXFP4-packed) + shared latent
  up/down projection + 2 shared experts; sigmoid `noaux_tc` grouped-topk router.
- **situ** activation (custom GLU), **Attention Residuals** every `attn_res_block_size`.

**Vision:** ViT tower (patch 14, RMSNorm, gelu-tanh, video-aware pos-emb) + a
patch-merger projector, spliced into the text stream at the media placeholder token.

## Status
Matches llama.cpp's independent Kimi-K3 and Kimi-K3.1 ports (`kimi-k3.cpp`,
`kimi-k31.cpp`) on synthetic checkpoints in the real tensor layout: prefill logits
at every position within 1.1e-3 (max |logit| ≈ 3) and the same greedy tokens
through decode (`tests/llama_reference.rs`). The comparison found three KDA
mismatches, now fixed: the decay gate with `gate_lower_bound` is
`lb · sigmoid(exp(A_log) · x)`, not a clamp; `A_log` is one value per head (the
checkpoint pads it); and the output norm normalizes before the sigmoid gate.
The remaining difference is llama.cpp's own f32 error in its delta-net scan (a
float64 recomputation agrees with rlx to 4.5e-7 and with llama.cpp to 4.7e-5).
The full 93-layer real checkpoint has not been compared against anything: it is
~1.6 TB and is no longer on the machines used. Training, the activation/weight
dumps and the distributed pipeline are verified on synthetic checkpoints only.

## Command line

```bash
just kimi-synth /tmp/kimi-synth            # small checkpoint, real tensor layout
just kimi -- info /tmp/kimi-synth
just kimi -- help                          # every subcommand
```

`rlx-kimi-k3 synth --out DIR` writes a checkpoint with Kimi-K3's exact names,
`nn.Linear` layouts and dtypes (bf16 matrices, f32 conv / `A_log` / `dt_bias`,
MXFP4 experts) at toy size — every command below accepts it in place of the real
model.

## Decode speed

```bash
cargo run -p rlx-kimi-k3 --release --example decode_bench -- \
    --hidden 1024 --layers 6 --experts 16 --expert-cache-mb 512 [--dense bf16]
# Kimi-K3's per-layer dimensions, 4 layers (3 KDA + 1 MLA), 16 of 32 experts:
cargo run -p rlx-kimi-k3 --release --features metal --example decode_bench -- \
    --real --dense bf16 --device metal --tokens 4 --rounds 1
```

At the real per-layer dimensions (`--real`, Mac mini M4 Pro, 64 GB; synthetic
weights, experts already in the page cache, so no disk reads), per decode
token for the 4 layers with every cache on:

| Device | wall | ×93/4 (full depth, excl. head and expert reads) | peak RSS |
|--------|------|------------------------------------------------|----------|
| Metal | 425 ms | ≈ 9.9 s | 29.5 GB |
| CPU | 1.82 s | ≈ 42 s | 37.3 GB |

Same greedy tokens on both. This is compute and runtime overhead only. The
4 layers read ≈ 6 GB of weights per token (bf16 dense, MXFP4 experts), ≈ 30 ms
at this machine's memory bandwidth, so Metal is ≈ 14× off that bound. The full
model also does not fit one 64 GB node (114 GB bf16 backbone, 1.45 TB experts):
on one Mac its time per token is set by disk reads.

- **Layer caches** (`runner::LayerCache`, on by default): resident layer
  weights, compiled KDA decode graphs, and per MoE layer the dense MoE weights
  plus compiled router and experts graphs (experts graphs keyed by compact-bank
  size rounded to a power of two). Without the MoE part every token re-read and
  re-transposed each MoE layer's router / latent / shared weights (~760 MB as
  f32 on the real model) and compiled two graphs. `RLX_KIMI_NO_MOE_CACHE`
  turns it off; `RLX_KIMI_EXPERT_CACHE=<MB>` adds an LRU of dequantized experts.
  On the benchmark above, per decode token (CPU time, interleaved runs, CPU
  device): 128 ms with the previous caches → 87 ms with the MoE cache → 64 ms
  with resident KDA state → 50 ms with a 512 MB expert LRU. Bit-identical
  (tests `moe_decode_cache`, `resident_kda`). On GPU devices the cache also
  keeps the packed-MXFP4 experts graphs (by expert count rounded up to a power
  of two): ~110 → ~26 ms CPU per token on Metal, bit-identical
  (`moe_decode_cache_packed`). `RLX_KIMI_EXPERTS_DEVICE=<device>` runs only the
  experts graph elsewhere — how CoreML, which cannot run the KDA trunk, is
  checked against CPU (`RLX_TEST_EXPERTS_DEVICE=coreml`, test
  `packed_experts_device`).
- **Resident KDA state** (on by default, `RLX_KIMI_NO_RESIDENT_KDA` turns it
  off): each KDA layer's `scan` matrix stays in its cached decode graph's input
  buffer between tokens — the carry op updates it in place — instead of being
  passed in and read back every token (6.3 MB per layer each way on the real
  model, ~0.9 GB per token over the 69 KDA layers). Works on CPU, Metal, CUDA,
  ROCm, MLX and Vulkan (wgpu keeps the host path); `tests/device_decode_parity.rs`
  (`RLX_TEST_DEVICE=…`) checks every step against CPU — it found the state
  carried wrong on CUDA, ROCm, MLX and Vulkan, now fixed upstream. Several sequences can share
  one cache: a displaced sequence's state is parked on the host and restored.
  `DecodeState` host copies go stale while resident;
  `LayerCache::sync_kda_state` refreshes them (state-log snapshots do this).
  Bit-identical on CPU and Metal (test `resident_kda`, `RLX_TEST_DEVICE=metal`).
  On the benchmark: CPU 86.6 → 63.6 ms per token; on Metal no measurable change
  at this size (2 MB of state per token on unified memory) — the transfer it
  removes only matters at real scale, which was not measured.
- On GPU devices the routed experts take the packed-MXFP4 path; the MoE decode
  cache covers it too (see above).
- **Dense residency** (`--dense f32|bf16|int8` on `generate` / `worker`,
  `common::set_dense_residency`): bf16 holds the checkpoint's exact values at
  half the bytes; int8 a quarter, lossy. They cut memory and, at real scale,
  bandwidth. On CPU at benchmark size their dequant-on-the-fly kernels cost more
  CPU time than f32 (42 / 57 / 79 ms for f32 / bf16 / int8), so f32 stays the
  default. bf16 needs an rlx-cpu with the 2-byte `Concat` fix (rlx CHANGELOG,
  Unreleased); before it, bf16 residency computed garbage on CPU.

## Training

Next-token cross-entropy, **full-weight** or **LoRA** (default targets: every
attention / shared-expert / dense-FFN projection; `--target` to choose). Two engines:

| `--engine` | What it does | For |
|---|---|---|
| `stream` (default) | One layer resident at a time: the forward keeps each layer's input, the backward rebuilds each layer and takes its vector–Jacobian product. MoE layers pick their experts with the model's own gate op, then run over a compact bank of only the picked experts. | The real checkpoint |
| `whole` | The whole decoder as one graph through `rlx_tune::Trainer` (ZeRO-1, clipping, LR schedules). | Models that fit in memory |

```bash
# LoRA, streamed, with a merged checkpoint at the end
rlx-kimi-k3 train --model-dir DIR --text corpus.txt --mode lora --rank 16 \
    --seq 512 --steps 1000 --lr 2e-4 --warmup 50 --cosine 0.1 --out runs/a --merge
# resume
rlx-kimi-k3 train … --steps 2000 --out runs/b --resume runs/a
# data-parallel on one machine (RANK/WORLD/PEERS across machines)
rlx-kimi-k3 train … --nnodes 4
```

Outputs under `--out`: `adapter/` (PEFT layout: `adapter_model.safetensors` +
`adapter_config.json`), `checkpoint/` (full mode, or LoRA with `--merge`), `state/`
(trained values + AdamW moments, for `--resume`). An exported checkpoint writes
only the changed tensors to `model-trained.safetensors` and **symlinks** every
other shard from the source, so it costs the size of the update, not 1.6 TB.

What trains: every checkpoint weight except the routed experts and the router's
score-correction bias (full); `--freeze` / `--only` substrings narrow it (e.g.
`--only l92.`); `--train-embed` adds the embedding table. The router trains: its
routing weights are a differentiable gather of its sigmoid scores (the selection
itself stays non-differentiable, as in the reference).

Training graphs use **canonical params** (`common::CanonicalParams`): one graph
param per checkpoint tensor, with the fusions the inference builders do on the
host (KDA's fused input projection, per-tap conv vectors, the AttnRes query)
done in-graph. `export::hf_name` maps each param back to its tensor.

Verification (`just test-kimi-train`):
- the streamed forward reproduces the inference graph's logits;
- streamed layer-by-layer gradients equal whole-graph autodiff gradients for every
  trained param, full and LoRA;
- whole-graph gradients agree with central finite differences on one element of
  each kind of weight;
- both engines reduce the loss;
- reusing compiled graphs across steps (`--cache-layers`) is bit-identical to
  rebuilding them;
- an export with untrained values reproduces the checkpoint through the loader,
  and a merged LoRA checkpoint reproduces the adapted model.

`--cache-layers` keeps each layer's weights **and its compiled route / forward /
backward graphs** across steps, re-uploading only trained values, adapters and
the compact expert bank (2–3× faster on small models). It holds roughly three
copies of every layer's weights, so leave it off for the real checkpoint, where
disk paging dominates anyway.

Library: `train::{TrainSpec, build_train_graph, WholeTrainer}`,
`train_stream::{StreamTrainer, Stage}`, `layer_exec` (per-layer forward / VJP),
`export::{export_full, save_lora_adapter, load_lora_adapter}`,
`source::{CheckpointSource, MemorySource}`, `synth::write_synthetic_checkpoint`.

Known limits: rlx-autodiff has no backward for asymmetric-V attention, so
training/trace graphs run MLA with V zero-padded to the QK width (same value,
more compute). Gradient checkpointing inside a layer does not exist; a layer's
activations at the chosen `batch × seq` must fit.

## Inspecting weights and activations

```bash
rlx-kimi-k3 weights --model-dir DIR                         # every tensor, grouped
rlx-kimi-k3 weights --model-dir DIR --layers 10..12 --stats # per-tensor statistics
rlx-kimi-k3 weights --model-dir DIR --match experts.7.w1 --dump out/  # f32 safetensors
rlx-kimi-k3 trace   --model-dir DIR --tokens 1,42,7 --out trace/ --grads
rlx-kimi-k3 graph   --model-dir DIR --layer 3 --full        # one layer's op graph
```

- `weights` reads headers only unless asked for statistics or a dump; both go one
  tensor at a time. MXFP4 experts appear (and dump, dequantized) under their
  logical `….w1.weight` name. `--max-gb` caps a dump.
- `trace` runs the prompt one layer at a time and records **every named
  intermediate**: layer input, both Attention-Residual mixes, attention input and
  output, KDA q/k/v/decay/beta/scan/gates, MLA q/k/v/attention/gate, router
  scores, expert picks and weights, expert latents, shared experts, FFN input and
  output, final norm, logits. `--grads` adds each layer's input cotangent of the
  next-token loss. Output: `layer-NNN.safetensors`, `head.safetensors`,
  `grad-layer-NNN.safetensors`, `manifest.json` (shape and statistics of every
  entry, experts per layer, top-5 next tokens). `--match` filters, `--stats-only`
  skips tensors, `--layers N` stops early.

Library: `inspect::{inventory, weight_stats, dump_weights, trace, layer_graph_text}`.

## KDA state log (feature `state-log`)

Every KDA recurrent state of a greedy generation, exactly recoverable, without
storing ~465 MB per token. The next scan state is a pure function of the previous
one and four per-token inputs (`k`, `v`, `decay`, `beta`), and the conv windows
are the last three raw q/k/v projections. So the log keeps those inputs per token
plus a full snapshot every *k* tokens, and rebuilds any state by stepping the same
`gated_delta_net_carry_pc` op from the nearest snapshot.

```bash
cargo build -p rlx-kimi-k3 --release --features state-log
rlx-kimi-k3 generate --model-dir DIR --tokens 1,42,7 --max-tokens 256 \
    --state-log log/ --snapshot-every 64 --stepwise-prefill
rlx-kimi-k3 kda-state --log log/ --verify                       # every snapshot, bit for bit
rlx-kimi-k3 kda-state --log log/ --position 100 --dump s.safetensors
```

| Real model (69 KDA layers, f32) | Per token |
|---|---|
| every state stored | 465 MB |
| log inputs (`--no-conv`) | 10.2 MB + 465 MB / *k* |
| log inputs + raw projections (default) | 20.4 MB + 465 MB / *k* |

Layout: `kda_inputs.bin` (fixed-size records, token *t* at `t × record_bytes`),
`snapshots/state_<p>.bin`, `manifest.json` (dims, layout, snapshot positions,
step sizes, tokens, device, config fingerprint, numerics-relevant env flags).
Writes go through a background thread with a few tokens in flight.

- Rebuilt on the device that generated the log, states are bit-identical to the
  ones the generation held (test `state_log`; `kda-state --verify` checks a log).
  Rebuild on the logged device: another backend can differ at ~1e-7.
- A chunked prefill computes the whole prompt in one step, so the states at
  positions inside the prompt never existed; `--stepwise-prefill` makes every
  position's state the run's own (the prompt-end state is always snapshotted).
- Capture costs nothing without a logger: the KDA decode step names its inputs as
  taps, and only a logged run exposes them as graph outputs. Without the feature
  none of this is compiled.
- Single-node generation only for now; pipeline workers do not log.

Library: `state_log::{generate_logged, StateLog}` (`state_at`, `state_from`,
`snapshot`, `record`, `verify`).

## Kimi-K3.1 (DSA)

A config with `dsa_config` (Kimi-K3.1) gives each listed MLA layer a lightning
indexer (`self_attn.indexer.{wq_b, wk, k_norm, weights_proj}`): each query keeps
its `index_topk` highest-scoring visible keys,
`score = Σ_h weights_proj(x)_h / √(d·n_h) · relu(wq_b(q_latent)_h · LayerNorm(wk(x)))`,
and attends only to those. When every query sees at most `index_topk` keys the
selection is the identity and plain causal attention runs. Decode caches the
indexer keys next to K/V. `rlx-kimi-k3 synth --spec '{"dsa_topk": 2}'` writes a
synthetic K3.1 checkpoint. Not supported: `index_topk_freq > 1` (shared
selections; vLLM and llama.cpp implement only 1) and the DSpark / MTP draft models.

## Serving

`serve::KimiRunner` implements `LmRunner`, registered as runner `kimi-k3` for
`model_type` `kimi_k3` / `kimi_k31`, so `rlx_models::run::auto_runner(dir)` (facade
feature `kimi-k3`, part of `runner`) and `rlx-run` load a checkpoint directory. It
keeps one sequence's state; a prompt extending the previous one only runs the new
tokens. `KimiRunner::with_tp` is one rank of a tensor-parallel group.

```bash
rlx-openai --engine kimi-k3 --weights /path/to/Kimi-K3 --model-id kimi   # feature kimi-k3
```

- Tokenizer: the checkpoint's `tiktoken.model` (no `tokenizer.json`) loads through
  `rlx_text::load_tokenizer` as Kimi's TikToken BPE (`rlx_text::tiktoken`; the same
  ids as OpenAI's `tiktoken` on 18 test strings with the real vocabulary).
- Chat template: K3 ships its renderer as Python (`encoding_k3.py`), so
  `rlx_text::builtin_chat_template("kimi_k3")` supplies one (llama.cpp's
  `Kimi-K3.jinja`, `developer` messages rendered as `system`); it renders vLLM's
  five `encoding_k3` reference requests identically. Template kwargs (`thinking`,
  `thinking_effort`, `tool_choice`) go through `ChatRenderOptions::extra`.
- Replies: `rlx_text::kimi_k3::split` separates the think channel, the response
  channel and the XTML tool calls; `rlx-serve` returns them as
  `reasoning_content`, `content` and `tool_calls`, streamed or not
  (`rlx_text::kimi_k3::KimiStream` holds back a marker until it is complete, so
  none reaches a delta; tool calls arrive whole in the last chunk).

## Long contexts: latent MLA cache and decode context parallelism

Decode caches the compressed MLA latent — `kv_lora + rope` = 576 floats per token
per MLA layer, 55 KB per token for the model instead of 2.9 MB of per-head K/V —
with `kv_b_proj` absorbed into the query and output (`mla::build_mla_decode_step_latent`,
equal to the per-head path within 2.4e-7, DSA included). `RLX_KIMI_MLA_FULL_KV=1`
restores the per-head cache.

`generate --tp N --dcp` (library `tp::generate_opts(.., dcp = true, ..)`,
`TpScope::with_dcp`) also splits that cache by token over the group: rank `r`
keeps the tokens `t ≡ r (mod N)`, each rank scores all heads (queries
all-gathered) against its own keys, and the partial softmaxes merge exactly
(max all-reduce, then summed numerators and denominators) — within 7.2e-7 of one
rank (`tests/mla_latent.rs`), same tokens through the runner. DSA (K3.1)
layers select across the group: each rank scores its own indexer keys, the
scores travel in the same all-gather as the queries, and every rank runs the
same top-k (K3.1 on two ranks gives llama.cpp's tokens, `tests/serve_runner.rs`).
Each rank's cache keeps a masked row 0 so it is never empty.

## Reference fixtures

```bash
target/debug/rlx-kimi-k3 synth --out /tmp/kimi-synth            # or --spec '{"dsa_topk": 2}'
PY=/path/to/venv/bin/python                                    # torch + numpy
$PY scripts/kimi_k3_llama_reference.py --llama-cpp LLAMA_CPP [--llama-lib BUILD/bin] \
    --model /tmp/kimi-synth --tokens 3,17,40,8,22 --gen 6 \
    --out crates/rlx-kimi-k3/tests/fixtures/llama_reference.json
```

The script converts with llama.cpp's own converter, then runs
`scripts/kimi_k3_logits.c` against libllama (token ids in, logits out; Metal by
default, since llama.cpp's CPU path quantizes activations before MXFP4 matmuls).
`KIMI_DUMP=1` (`KIMI_DUMP_ALL=1`) on that harness prints every named tensor, to
compare with `rlx-kimi-k3 trace`. llama.cpp needs at least one KDA and one MLA
layer. `RLX_KIMI_LLAMA_FIXTURE=path` points the test at another fixture.

## Tensor parallelism

Every layer split over a group of ranks — attention by head, dense MLP and
shared experts by channel, the output head by vocabulary — with an all-reduce
after each sublayer ([`src/tp.rs`](src/tp.rs) has the full split table). The
ranks can be on different devices.

```bash
# ranks as threads of one process, one per device; work split by measured speed
rlx-kimi-k3 generate --model-dir DIR --tokens 1,42 --tp 3 --tp-devices cpu,metal,mlx --tp-shares auto
# one process per rank (same peer list everywhere, a different --tp-rank each);
# with --features nccl / rccl, GPU-to-GPU collectives between CUDA / ROCm ranks
CUDA_VISIBLE_DEVICES=0 rlx-kimi-k3 generate --model-dir DIR --tokens 1,42 \
    --tp-peers a:29500,b:29500 --tp-rank 0 --device cuda --tp-device-collectives
```

- **Uneven shares** (`--tp-shares even|auto|1,3`, library `TpShares`,
  `TpGroup::set_shares`): heads, channels, vocabulary and fired experts split in
  proportion, so a fast GPU is not held to a slow one's pace, and group sizes
  that do not divide the head counts work. `auto` times a `[64, 2048] × [2048,
  2048]` matmul on each rank's device. Context-parallel gathers pad every rank
  to the largest head count.
- **Output head** split by vocabulary: each rank holds `1 / world` of `lm_head`
  (2.35 GB bf16 on the real model) and computes its slice; one all-gather
  assembles the logits.
- **Routed experts** (expert parallelism): the fired experts go to ranks by
  (row, slot) load per share — a hot expert costs its pair count — and each
  rank pages its experts and computes only its pairs.
- **Expert banks are capped** (`runner::set_expert_bank_bytes`, 8 GiB by
  default): fired experts past the cap run in several graphs whose partial
  latents add up. One expert is 132 MB in f32 at the real widths. A long
  prompt fires most of them, so a rank's bank could pass the 16 GiB that a
  CUDA / ROCm arena addresses with 32-bit f32 indices. That holds on one GPU
  too, where the bank is MXFP4. The arena would then refuse the graph
  instead of running it. Verified at one expert per graph: one rank, and 2
  ranks with sequence parallelism on and off, give the uncapped prefill and
  tokens.
- **Sequence-parallel prefill** (default; `--tp-no-seq-parallel` /
  `tp::set_seq_parallel(false)` turns it off): with at least as many prompt
  rows as ranks, each rank routes only its rows of every MoE layer
  (`TpGroup::rows`: by share, else as even as possible), and the routing is
  all-gathered so the experts see every row. The routed latent partials are
  reduce-scattered back to the rows' owners, and each rank runs the latent
  norm, up-projection and shared experts on its rows only. The finished rows
  are all-gathered for the next layer (`TpGroup::reduce_scatter_rows_host` /
  `all_gather_rows_host`: ring collectives, each rank's rows padded into the
  chunk it owns). Without it, the router, tail and shared experts — a dense
  FFN about two routed experts wide — run on every rank for every row, and
  rank 0's routing is broadcast. Decode (one row) keeps the replicated path.
  The attention body still takes the whole sequence on every rank. Verified:
  2 ranks and 3 at shares 1:2:3 give the single-rank prefill (≤ 9e-6) and
  tokens with it on and off, and a per-thread counter
  (`tp::seq_parallel_layers`) confirms which path ran. Measured with
  `RLX_KIMI_BENCH=1` on a synthetic checkpoint at the real widths (hidden
  7168, latent 3584, expert width 3072, 2 shared experts; 4 layers, 32
  experts, top 8), with a 512-token prompt on 2 CPU ranks sharing one Mac. The
  router and the tail's compute fall about 30–45% per rank (0.3–0.5 s of about
  8 s). End to end is within the run-to-run noise of a shared machine, since
  expert paging (about 3.3 s) and expert compute (about 2 s) dominate. On
  separate GPUs the saved work is each rank's own.
- **Wire precision** (`--tp-wire f32|bf16|f16`, `TpGroup::set_wire`): bf16 / f16
  all-reduces send half the bytes (each hop accumulates in f64, as NCCL's bf16
  all-reduce does). Gathers stay f32: they carry DSA scores and logits, where a
  rounded near-tie could change the selection.
- **Device collectives** (`--tp-device-collectives`, features `nccl` / `rccl`,
  `rlx_runtime::device_collectives::init`): when every rank is on CUDA (or
  every rank on ROCm), all-reduce and all-gather run GPU-to-GPU; a mixed group
  keeps the host collectives. One GPU per process, as `torchrun` does. rlx-cuda
  opens `libnccl.so.2` itself — the name NCCL's runtime package and NVIDIA's
  `nvidia-nccl-cu12` wheel ship — where cudarc's loader looked only for
  `libnccl.so` and failed on runtime-only installs. Checked on one GPU each
  (`rlx-runtime` example `device_collectives_one_rank`, exact): NCCL 2.32.6 on
  an RTX 3080 Ti, RCCL on a Radeon 780M. NCCL and RCCL refuse two ranks on one
  device, so two GPUs have not run here; on a multi-GPU machine run
  `just kimi-tp-gpus cuda 8` (or `rocm`). It runs one process per GPU and
  passes when every rank's tokens equal a single GPU's and rank 0 reports the
  device backend. `just kimi-tp-gpus cpu 2` checks the script itself.
- **A rank that fails fails the group**: in-process ranks abort the shared
  transport (the others' collectives return the first rank's error instead of
  waiting), and `RLX_COLLECTIVE_TIMEOUT` (seconds) bounds every collective wait
  on any transport.
- **Training**: `train [--engine stream|whole] [--mode full|lora] --tp-devices
  cpu,metal [--tp-shares …] [--nnodes N]` trains each rank's shard on the same
  batches and exports one merged checkpoint or adapter. `TpScope::training`
  marks where replicated values enter sharded computation (Megatron's `f`; the
  all-reduces are `g`).
  - **Where each value lives**: `tp::TpLayout` maps each local element to the
    unsharded param. Its global index is carried through the same sharding and
    graph build as the weights, so there is no per-split inverse to go stale.
  - **Streamed engine** (one layer resident, the path for the real
    checkpoint): `tp::TpSource` wraps the weight source and shards each layer
    and each compact expert bank as it is read. On a layer's first read it
    traces that layer's `TpLayout::for_layer` (graph builds only), and
    `tp::merge_streamed` rebuilds the layouts one layer at a time for the
    export. The host-routed MoE builder runs each rank's slice of every
    expert's channels, like the in-graph one. Each rank saves and resumes its
    own state (`state/tp<r>`).
  - **Data parallel × TP**: with `--nnodes N` (or RANK / WORLD / PEERS) each
    process is one replica running TP over its `--tp-devices`.
    `rlx_tune::share_grad_comm` gives each TP thread a handle on the process's
    data-parallel comm. One collective per step averages thread `t`'s bucket
    with thread `t` of every other replica, over the concatenation of all
    threads' buckets.
  - **LoRA**: an adapter on a row-split weight splits `A` and keeps `B` whole;
    on a column-split weight, `B` splits and `A` stays whole. The whole factor
    is read through `f`, so its partial gradients are summed. The adapters
    start as the single-rank run's, sharded, so both runs train the same
    adapters.
  - **Clipping**: the gradient-norm clip (`--clip`, on by default) sums the
    split params' squares over the ranks and counts whole params once
    (`rlx_tune::Trainer::tensor_parallel`, `StreamTrainer::tensor_parallel`).
    Before, each rank clipped by its own partial norm, so the ranks used
    different scales.
  - **Verified** (`tests/tensor_parallel_train.rs`, `just test-kimi-tp`):
    - Gradients equal the single-rank ones per param, on 2 ranks and on 3 at
      uneven shares.
    - Merging untrained shards restores the weights bit for bit.
    - 3 clipped Adam steps of full and LoRA training merge to the single-rank
      params on 2 ranks and on 3 uneven: whole engine within 1.2e-2·lr,
      streamed engine within 1.2e-2·lr. Controls without the norm completion
      or the LoRA marker are off by 1.4–5.8·lr.
    - 2 replicas × 2 and × 3 uneven TP ranks equal one rank accumulating both
      replicas' batches (within 1.4e-2·lr), and the replicas agree.
    - CLI, 2 CPU ranks at shares 1:2, LoRA: the whole engine's adapter matches
      the one-rank run to 8e-7 and the streamed engine's to 7e-7, with the
      loss and gradient norm matching. A streamed run resumed at step 2
      finishes bit-identical to an uninterrupted one. `--nnodes 2` × 2 TP
      threads runs on both engines.
    - A CPU + Metal full run's export generates the same tokens as the
      single-rank one's.
- KDA state and the MLA KV cache are per head, so each rank holds only its own
  heads' state.
- Verified: `tests/tensor_parallel.rs` (prefill on 2 and 4 ranks; KDA and MLA
  decode steps; max |Δ| ≤ 7e-6), `tests/tensor_parallel_runner.rs` (synthetic
  checkpoint with the real layout; 2 ranks, and 3 ranks at shares 1:2:3 with and
  without context parallelism, K3 and K3.1), CPU + Metal + MLX ranks at every
  wire precision give the single-rank tokens. Not run on the real checkpoint.
- Not combined yet with `--state-log` or the expert-offload cluster (the CLI
  refuses those mixes). Under TP the runner pages f32 experts (no packed MXFP4,
  no expert LRU), and prequantized int8 loading is refused.
- Library: `tp::{generate, generate_local, generate_local_with}`; graph
  builders: `tp::{shard_flow, local_config, TpScope, enter}`.

## Distributed pipeline

Each worker serves a contiguous layer range from its own checkpoint copy; the
coordinator embeds, relays the boundary state (hidden + every AttnRes snapshot)
and applies the head.

```bash
# on each node
rlx-kimi-k3 worker --addr 0.0.0.0:7000 --model-dir /nvme/kimi --device metal
# coordinator
rlx-kimi-k3 ping       --model-dir DIR --workers a:7000,b:7000,c:7000 --split w:64,24,24
rlx-kimi-k3 generate   --model-dir DIR --workers a:7000,b:7000 --tokens 1,42 --max-tokens 32
rlx-kimi-k3 train-dist --model-dir DIR --workers a:7000,b:7000 --mode lora --accum 8 … --out runs/p
```

- Pipeline across nodes, tensor parallelism inside each: `worker --tp-devices
  cuda,cuda [--dcp]` runs that worker's layer range sharded over its local
  devices (one rank thread each, kinds may differ); the coordinator is
  unchanged. Inference only (`tests/dist_pipeline.rs`: same tokens as one node).
- One worker process handles everything: stateless prefix forwards, stateful
  O(1)/token decode (state per sequence id), and training its range.
- `generate --prompts-file` (library `dist::generate_batch`) pipelines several
  sequences through the stages at once — one thread per stage, so `n` stages
  serve up to `n` sequences in the time one takes alone; each sequence's tokens
  equal its single-node greedy output. Each in-flight sequence holds its KDA
  state and MLA cache on every worker until it finishes. Each connection has its own thread,
  so a health probe is never stuck behind an idle coordinator.
- Busy workers send heartbeat frames every 5 s, so the coordinator bounds every
  read (`--timeout`, default 60 s): an unplugged or sleeping node becomes an error
  naming it rather than a hang, while a layer range that takes minutes keeps the
  connection alive. Worker-side errors and panics come back as messages and the
  worker keeps serving.
- Before any work the coordinator checks every worker runs the same model config
  and that the ranges tile `0..num_layers` (a gap or overlap otherwise runs some
  layers twice and others never, with every shape still agreeing).
- `--split` gives layer counts (`30,33,30`) or relative weights (`w:64,24,24`, e.g.
  RAM); `--stages host:port:start:end,…` sets ranges explicitly.
- `train-dist` pipelines micro-batches GPipe-style (one thread per stage): later
  micro-batches go forward while earlier ones come back. Gradients and AdamW
  state stay on the worker that owns each layer, with one global-norm clip across
  all stages. One step matches single-node streamed training (test
  `dist_pipeline`). State saves per stage (`state/stage-SSS-EEE/` on each worker's
  disk, `state/head/` on the coordinator) and resumes with `--resume`.

The `kimi_k3_cluster` example (`--features cluster`) builds again: its placement
planner now gets a full `ModelCost` (expert active fraction, per-layer KV from the
config — recurrent state for KDA, K/V for MLA — and a parameter count).

The transport is `rlx_distributed::rpc` (heartbeat-framed request / reply) and
stage planning `rlx_distributed::stages` (on `LayerSplit`); the sizing roofline
is `rlx_distributed::cluster::sizing`; these need an rlx release that contains
them.

Library: `dist::{serve, Cluster, PipelineTrainer, plan_stages}`. The older
`serve_worker` / `run_distributed_generate` entry points still work on the new
protocol.

## Sizing a cluster

`rlx-kimi-k3 size` estimates how many machines a workload needs and how fast it
runs, per resource: memory (RAM + VRAM), storage, disk reads, network, compute.

```bash
rlx-kimi-k3 size                                   # Kimi-K3 reference dims, Mac mini M4 Pro nodes
rlx-kimi-k3 size --list-nodes                      # presets
rlx-kimi-k3 size --compare --experts resident      # one row per preset
rlx-kimi-k3 size --node pc-rtx4090-128 --ram-gb 256 --disk-gbs 12   # override any field
rlx-kimi-k3 size --parallel expert --target-tps 0.5                  # add nodes until 0.5 tok/s
rlx-kimi-k3 size --mode lora --context 2048 --node server-8xh100-2tb --experts resident
rlx-kimi-k3 size --model-dir DIR --json            # from a config / checkpoint (exact bytes)
```

- **Footprint** (`sizing::Footprint`): every parameter counted from the config.
  For the reference dims that is ≈ 2.78 T parameters: 55.6 B dense, 1.17 B
  embedding, 2.72 T routed experts, of which 104 B are active per token. Stored,
  that is 114 GB of bf16 backbone and 1.45 TB of MXFP4 experts, matching the
  checkpoint as it was on disk. Per sequence: 465 MB of KDA state and 2.9 MB of
  MLA KV per token, as this crate caches it. A test checks the counts against
  the elements a checkpoint stores.
- **Workload:** `--mode infer|lora|full`, experts `paged` (read from disk each
  step, optional `--expert-cache-gb`) or `resident`, `--parallel pipeline|expert`,
  dense precision `bf16|int8|f32`, `--context`, `--batch`.
- **Node count:** the largest count any single resource forces, memory or
  storage, or more for a `--target-tps`. Per-token rates (disk read, network,
  FLOPs) are reported alongside.
- **Speed:** a roofline estimate. Each stage's time is its slowest resource at
  nominal rate × `--efficiency` (default 0.5). A pipeline with *m* = min(batch,
  nodes) micro-batches in flight; expert parallelism spreads expert reads and
  compute across every node, with all-to-all dispatch and combine. A pipeline
  never shortens one sequence's token time; only concurrency or expert
  parallelism does, and the tool says so when a target is out of reach.

It is a model, not a measurement. Preset specs are approximate public figures
(FP32 vector rates; matrix units are faster), routing is assumed uniform (real
skew helps a cache), and the runtime's compile and dequant overheads are not
included. The single-node real-weight runs recorded earlier were well above
these floors for exactly those reasons.

## Cluster inference & expert-compute performance
The disaggregated expert-parallel path (recurrent backbone on one node; stateless MoE
experts fanned out to workers over TCP, one rank per compute engine) and its optimized
MXFP4 expert kernels — parallel paging, fused CPU decode-matmul, and **native CUDA/HIP
register-decode GEMM** — are documented in
[`docs/MOE_EXPERT_OPTIMIZATION.md`](docs/MOE_EXPERT_OPTIMIZATION.md). Fleet launch/measure
tooling is in [`scripts/`](scripts/README.md).
