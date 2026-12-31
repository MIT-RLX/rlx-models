# rlx-lastkv

[*Last Layer KV Cache is All You Need*](https://github.com/Zefan-Cai/LastKV) in RLX:

* the language model [`ZefanCai/LastKV-LLM-8B-Base`](https://huggingface.co/ZefanCai/LastKV-LLM-8B-Base),
  both the `main` (8K) and `256k-step-001209` revisions
  (`CustomRecurrentMarinAKV254ReuseKVForCausalLM`);
* the novel-view-synthesis models `ZefanCai/LastKV-NVS-DL3DV` (512²) and
  `-Objaverse` (1024²), in [`nvs`](src/nvs/mod.rs);
* the video generator `AKV2541ReuseKVCausalWanModel` (causal Wan 2.1 with the
  LastKV cache) with UMT5-XXL, the Wan 2.1 VAE and UniPC, in [`video`](src/video/mod.rs).

As of 2026-12-29 the authors' collection lists only the two NVS checkpoints:
`LastKV-LLM-8B-Base` (checked below from a copy downloaded on 2026-12-28) and
`LastKV-Wan-1.3B` / `-14B` return 401, so the video checks use the public
Wan 2.1 weights in the LastKV architecture.

```rust
use rlx_lastkv::{LastKvRunner, RunnerOptions};
use rlx_runtime::Device;

let mut run = LastKvRunner::open("LastKV-LLM-8B-Base", RunnerOptions::new(Device::Cpu))?;
let ids = run.generate_greedy(&[128000, 791, 1401], 16, |_| true)?;
# anyhow::Ok(())
```

`rlx-models` with the `lastkv` feature routes a checkpoint directory here through
`auto_runner` (sniffed from `model_type`).

## Architecture

A Llama-3 8B trunk (GQA 32/8 × 128, SwiGLU, RMSNorm, Llama-3 RoPE scaling) with
per-head q/k RMSNorm applied **after** RoPE. The KV cache is a recurrence over
1024-token chunks:

| keys/values a layer `l` attends over | source |
|---|---|
| chunks older than the previous one | the **final layer's** K/V, one shared copy; values × `deep_v_scale[l]` |
| the previous chunk | `α·final + (1−α)·own[l]`, `α = σ(prev_chunk_alphas[l])` per KV head |
| the current chunk | layer `l`'s own K/V |

Layer 0 of chunk *c* reads final-layer outputs of earlier chunks, so chunks run
strictly in sequence. History costs one layer's K/V per token (4 KiB in BF16)
instead of 32 layers' (128 KiB).

## How it runs

* **One step graph** ([`step`](src/step.rs)) advances `step` tokens of a single chunk. The four key segments sit in one fixed-capacity, masked key axis, so the same compiled graph serves every position; a second graph variant would hold the weights twice.
* **Host cache** ([`cache`](src/cache.rs)) is the reference `LastKVCache` in fixed buffers. Each step's new K/V rows come back in the packed output and are stored on the host; at a boundary the final layer's chunk moves into the deep history.
* **`RunnerOptions::prefill_step`** above 1 compiles a second graph that takes that many prompt tokens per run (right-padded at chunk ends). This holds the weights twice.
* **`WeightStorage::Auto`** (the default) keeps BF16 projections in BF16.

## Tests

* `tests/parity.rs` compares every logit row against `tests/common`, an eager f64 transcription of the reference `forward`. The transcription has its own RoPE, its own growing `deep` tensor, and takes the prompt in one call. The tests cover token-by-token decode, chunked prefill with padding (step 3, chunk 4), and calls ending mid-chunk, on a boundary and across two boundaries. The measured max |Δ| is 1.1e-6.
  * The recurrence pieces move the logits by 6e-2 (norm before RoPE) to 1.7 (no blend), which a test also asserts.
  * Removing the blend, the deep value scale, or the causal mask in `step.rs` turns the parity tests red (checked by hand).
* `tests/checkpoint_dir.rs` covers `LastKvRunner::open` on a two-shard directory with an index. Opening the directory matches building from memory bit-for-bit. A BF16 checkpoint (kept in BF16) matches the reference on the rounded weights to 1.3e-6. Missing or unexpected tensors are refused.
* `tests/nvs_parity.rs` renders with a random 2-layer NVS model in both KV modes against the reference `NVSModel.render` (fixtures from `scripts/nvs_reference.py tiny`): max |Δ| 1.8e-7, with spare history capacity too. Targets are independent, and dropping a context view moves the render by 4.8e-2.
* `tests/video_parity.rs` covers each video stage against the reference code on small random models (`scripts/wan_reference.py tiny`):
  * `generate_latents` over three blocks with a 3-row own prefix that splits a frame, at 1 and 3 UniPC steps: 4.1e-6;
  * UMT5: 7.2e-7, with the relative-position bucket table equal to torch's for every offset in ±600;
  * VAE decode of three latent frames: 6.6e-6.
  * The same tests pass on Metal.
  * Moving the own prefix (everything own, or one row) or zeroing the blend alphas moves the latents by 0.13–0.67, so every history path is in play.
* `tests/contract.rs` checks both revisions' `config.json` verbatim and the 419-tensor manifest (name, dtype, shape) from the real safetensors headers. It also checks that the graph reads every tensor the config names and nothing more.

## Novel-view synthesis

[`NvsRenderer`](src/nvs/render.rs) opens the released `model.pt` (a training checkpoint;
only its `model` state dict is read, strictly) and renders target cameras from
posed context images. [`nvs::manifest`](src/nvs/manifest.rs) reads the
reference's `scene.json`.

```rust
use rlx_lastkv::nvs::{NvsConfig, manifest::load_manifest, render::NvsRenderer};
let cfg = NvsConfig::for_domain("dl3dv")?;
let scene = load_manifest("scene.json", cfg.image_size)?;
let mut r = NvsRenderer::open("LastKV-NVS-DL3DV", cfg, rlx_runtime::Device::Metal, scene.context.len())?;
let images = r.render(&scene.context, &scene.targets)?; // [3, H, W] each, in [0, 1]
# anyhow::Ok(())
```

One compiled graph runs any view: the history (one shared K/V pair from the
last block, or the per-layer features for `KvMode::PerLayer`) is a masked,
fixed-capacity graph input that the host extends after each context view.

## Video generation

Latent frames are generated three at a time. Each block is denoised by UniPC
(classifier-free guidance, separate histories for the two prompts) against the
committed history; then a zero-timestep pass commits the block's K/V. For layer
`l`, history row `j` holds layer `l`'s own K/V when `j < 1560`
(`force_first_local_kv_tokens`). Older blocks use the final layer's K/V, one
shared copy. The previous block uses `α·final + (1−α)·own[l]`.

| stage | module | how it runs |
|---|---|---|
| text | [`umt5`](src/video/umt5.rs) | UMT5-XXL, BF16 weights, one graph at 512 tokens with a key mask |
| generator | [`dit`](src/video/dit.rs) | one graph for every block; the history is a fixed-capacity, masked key axis `[own prefix \| shared final-layer \| blended previous block \| this block]` fed from the host |
| sampler | [`unipc`](src/video/unipc.rs) | `FlowUniPCMultistepScheduler` (bh2, order 2), with the reference's f32 scalar arithmetic and integer timesteps |
| video | [`vae`](src/video/vae.rs) | one latent frame per run; each causal 3-D conv is a 2-D conv over its stacked taps, and its last two input frames go to the next run |

```rust
use rlx_lastkv::video::{WanConfig, pipeline::{VideoRequest, generate}};
let cfg = WanConfig::from_file("LastKV-Wan-1.3B/config.json")?;
let ckpt = rlx_core::safetensors_checkpoint::SafetensorsCheckpoint::open(std::path::Path::new("LastKV-Wan-1.3B"))?;
let mut weights = rlx_lastkv::source::CheckpointSource::new(&ckpt);
let video = generate(std::path::Path::new("Wan2.1-T2V-1.3B"), &cfg, &mut weights,
                     &VideoRequest::new("A red ball rolling on a table."), rlx_runtime::Device::Metal, |_, _| {})?;
# anyhow::Ok(())
```

## Real-checkpoint checks

Both run against the authors' PyTorch code (`lastkv` package) in f32.

**LLM, KV recurrence** (`examples/real_check.rs`, `scripts/torch_reference.py`,
`scripts/compare.py`). A 2200-token prompt crosses two chunk boundaries. Metal,
BF16 weights, step-256 graph:

| | chunk 0 | chunk 1 | chunk 2 |
|---|---|---|---|
| max \|Δ logit\| at probed rows | 1.7e-4 | 4.3e-3 | 8.9e-3 |
| argmax agreement, all rows | 1.0000 | 1.0000 | 1.0000 |

The 16 greedy tokens after the prompt are identical (max |Δ logit| 1.2e-2).
Feeding the prompt one token at a time through the step-1 graph gives the same
picture: argmax agreement 1.0000 in every chunk, the same greedy tokens, and
max |Δ logit| 8.9e-3 at the probed rows.

The cache stays in the step graphs between runs (`LastKvRunner::cache_on_device`):
each graph binds it once per chunk boundary, the only point where the
final-layer history and the previous chunks change, and otherwise receives only
the new rows of the current chunk (8 KiB per token per layer, through
`update_gpu_handle_slice`). Before, every run fed all 528 MiB. Both runs above
were repeated this way with the same results: argmax agreement 1.0000, the
same greedy tokens, max |Δ logit| 1.2e-2. On this M4 Pro the saving is small:
feeding the cache costs about a 528 MiB memory copy (4 ms at full memory
bandwidth, 80 ms measured with other jobs running), against a floor of about
60 ms per token for reading 16 GB of weights. In-process A/B rounds of
resident against fed were within the noise of a shared GPU (217–487 ms per
token). Against a cache per layer, LastKV holds 528 MiB instead of 768 MiB at
this 3072-position capacity, 568 instead of 2048 MiB at 8192 positions, and
grows by one layer's K/V per token instead of 32.
The error grows by about 25× once the recurrence is in play, as expected: chunk
*c* reads final-layer outputs of chunk *c−1*. Timing: open + compile 145 s,
prefill 50.9 tok/s, 21.3 GB peak RSS.

**NVS** (`examples/nvs_check.rs`, `scripts/nvs_reference.py real`; both take
the domain, `dl3dv` or `objaverse`). Two context views and two targets on Metal:

| checkpoint | size | max \|Δ\| | mean \|Δ\| | 8-bit pixels equal | render |
|---|---|---|---|---|---|
| `LastKV-NVS-DL3DV` | 512² | 3.1e-5 | 1.0e-6 | | 10.8 s |
| `LastKV-NVS-Objaverse` | 1024² | 3.3e-4 | 3.5e-6 | 99.91% (none off by more than one level) | 104 s |

At 1024² the context is 32k tokens, four times as many keys per attention row
as at 512²; the Objaverse error is spread over the image (median 1.4e-6,
99.99th percentile 1.5e-4) rather than concentrated anywhere. It has not been
checked against a float64 reference.

**Video** (`examples/wan_check.rs`, `scripts/wan_reference.py`,
`scripts/wan_compare.py`). The trained LastKV-Wan weights are not published:
`ZefanCai/LastKV-Wan-1.3B` and `-14B` return 404. The check therefore loads
the public `Wan-AI/Wan2.1-T2V-1.3B` weights into the LastKV architecture, with
fixed per-head `prev_block_alphas = 1.5·sin(0.7·i)`, in both implementations.
The run is 320×320 with 45 frames (12 latent frames, 4 blocks), 4 UniPC steps
and guidance 5. With a 1560-row own prefix, block 3 is the first to read the
shared final-layer history. Metal; each stage runs on the reference's inputs:

| stage | max \|Δ\| | mean \|Δ\| |
|---|---|---|
| tokenizer ids (both prompts) | identical | |
| UMT5-XXL encodings | 3.8e-6 | 2.1e-7 |
| rollout latents | 1.2e-2 | 5.8e-5 |
| VAE decode (pixels in [0, 1]) | 2.0e-5 (99.994% of 8-bit pixels equal) | 2.1e-7 |
| whole chain on rlx outputs (video; run before `sdpa_prefill_fa2m`, below) | 9.4e-4 (99.75% of 8-bit pixels equal, none off by more than one level) | 1.0e-5 |

The rollout error grows by block (max 4.7e-5, 2.8e-4, 3.9e-4, 1.2e-2) because
each block attends to the history the earlier blocks committed. Against a
float64 run of the same reference (`wan_reference.py rollout64`), PyTorch's own
f32 rollout is off by up to 1.1e-2 (mean 5.0e-5), and the rlx rollout by up to
4.7e-3 (mean 2.7e-5). rlx is closer to float64 in every block, so the remaining
difference is f32 rounding. (With the earlier attention kernels, which sum in
another order, rlx was 5.9e-3 from float64 and 8.1e-3 from PyTorch.) Timing:
the rollout took 102 s on Metal (171 s before the kernel work below) and 451 s
for PyTorch on CPU; UMT5 opens and compiles in 88 s, at 19.7 GB peak RSS.

At the release resolution, 480×832 with 33 frames (9 latent frames, 3 blocks; one
frame is exactly the 1560-row own prefix, so block 2 reads the shared history),
with 3 UniPC steps: rollout latents max |Δ| 2.9e-4, mean 8.7e-6, and the
per-block maximum stays flat (1.9e-4, 2.9e-4, 2.4e-4). VAE decode max |Δ| 2.9e-5,
with 99.995% of 8-bit pixels equal and none off by more than one level. Peak
RSS was 29 GB. Timings from that run (76 s per generator call on Metal, 41 s
for PyTorch on CPU) are not comparable: they ran at different times on a
shared, swapping machine.

Every call attends the full fixed key axis (20 280 rows at 480×832), most of
it masked in early blocks. The Metal FA2 prefill kernel skips 32-key tiles a
padding mask covers entirely, with bit-identical output. Back to back on the
same machine, a 2-layer call (`examples/wan_bench.rs`) went from 2.5 s to
1.1 s for block 0 and 1.7 s for block 1; block 2 stays at 2.4 s.

At head_dim 128 the FA2 kernel itself ran at about 0.3 TFLOPS f32. Its
replacement, `sdpa_prefill_fa2w` in rlx-metal, holds Q and O in registers and
shares each staged K/V tile across 8 simdgroups. It computes the same sums in
the same order as FA2 (the 320×320 rollout errors were unchanged digit for
digit) and runs 2.5× faster in the kernel benchmark. A full 30-layer block-2
call at 480×832 went from 47–54 s to 21–25 s, back to back on the same
machine. `RLX_METAL_PREFILL_FA2W=0` restores FA2.

The head_dim 128 default is now `sdpa_prefill_fa2m`, which follows MLX's f32
attention layout on this GPU: Q staged once, 16-key tiles, scores and
probabilities kept in registers, and fully unrolled fragment loops.
MLX's own f32 kernel ran at about 1.9 TFLOPS on these shapes, against 1.1 for
`sdpa_prefill_fa2w`; `sdpa_prefill_fa2m` reaches 1.5–1.7 in the kernel
benchmark. A full 30-layer block-2 call at 480×832 went from 27–30 s to 17 s,
back to back. `RLX_METAL_PREFILL_FA2M=0` restores `sdpa_prefill_fa2w`.

Later changes to `sdpa_prefill_fa2m`: K is now stored row-major. Full tiles load
without bounds checks, and full tiles that need no mask skip the per-score
checks. Measured on GPU time against MLX's own kernel on the same buffers, the
new kernel is level with it at this model's attention shape (4680 queries ×
14040 keys, 12 heads: 140 ms, against 142 for MLX and 179 before these changes).
At 2×24 heads of 1664 tokens it takes 20 ms, against 16 for MLX and 30 before.
The 30-layer call still took 17.5 s, on a machine with load around 45.
Tiles whose keys are all live under the padding mask now skip the mask checks
too (130 ms against 160 at this model's padded key axis).

The block graph now returns the flow and each layer's K/V as separate outputs,
and denoising calls (`WanDit::run_flow`) read back only the flow; the commit
pass (`WanDit::run`) reads the K/V too. The packed output had copied all
layers' K/V into one tensor on the GPU and read about 1.7 GB back on every
call. A 30-layer call went from 21–25 s to 14.5–16 s, alternating the two
builds.

The history inputs (about 2.5 GB) now stay on the GPU between calls:
`compile_dit` compiles a second copy of the block graph that shares the first
one's weight buffer, one copy per prompt (the conditional and unconditional
histories alternate every step), and a copy uploads a history only after a
commit changes it (`History` carries a stamp). Measured on a 30-layer call:
12.0-12.1 s against 14.0-15.8 s with the history fed, with bit-identical
latents (the 320×320 rollout, fed vs resident: max difference 0). The
rollout took 55.8 s at 20.5 GB peak (other jobs were sharing the GPU, so
the times are not comparable to the 102 s above). Storing the matmul weights
as f16 (`RLX_WEIGHT_STORAGE=f16`) was no faster on the 30-layer call
(10.7-17.7 s against 8.4-25 s for f32 on the same loaded GPU) and changes the
flow, so the weights stay f32.

## Status

* **Validated on CPU and Metal.** CUDA/MLX/wgpu are untested; no backend-specific code is involved.
* **Performance is a first cut:**
  * every step attends over the full context capacity (masked), not the live prefix;
  * every step feeds the whole cache through graph I/O. For the 8B model that is about 32 layers × 2 chunks × 2 × 4 MiB = 512 MiB per step, plus the deep history.
  * GPU-resident caches (`KvAppend`) are the next step.
* Only unpadded single-sequence inference, as in the reference release. There is no tokenizer in this crate and no `.rlxp` exporter.
* Video: the trained LastKV-Wan checkpoints are unpublished, so the release generator weights have never been run. 14B (same architecture at width 5120) has not been run.
* Video performance is a first cut. Attention over the history still dominates a call (57% of GPU time, about 3 TFLOPS f32 in the kernel at this shape, against roughly 3–4 TFLOPS of f32 matrix throughput on an M4 Pro); the matrix multiplies are 31%. Each block call feeds every layer's own prefix and previous block through graph I/O (about 2.5 GB at 480×832). Cross-attention K/V are recomputed on every call instead of cached per prompt (about 145 GFLOP per 30-layer call).
* `seeded_noise` is not torch's CUDA generator, so `generate` reproduces a reference video only when given the reference's noise.
* NVS renders views one at a time (the reference batches targets) and runs in f32.
