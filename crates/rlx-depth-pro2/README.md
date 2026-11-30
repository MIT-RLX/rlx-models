# rlx-depth-pro2

Native RLX port of Apple's **Depth Pro 2**: metric monocular depth for a photo, a clip or a video
([apple/DepthPro2](https://huggingface.co/apple/DepthPro2),
[code](https://github.com/apple-aiml-research/ml-depth-pro-2), arXiv:2611.26603).
The weights are released for research use only (Apple Machine Learning Research Model license).

| Size | Repository | Trunk | MLP |
|---|---|---|---|
| S | `apple/DepthPro2-S` | DINOv3 ViT-S/16, 12 blocks × 384 | GELU |
| B | `apple/DepthPro2-B` | ViT-B/16, 12 × 768 | GELU |
| L | `apple/DepthPro2-L` | ViT-L/16, 24 × 1024 | GELU |
| H+ | `apple/DepthPro2-H` | ViT-H+/16, 32 × 1280 | SwiGLU |

All sizes share the focal-length estimator `apple/DepthPro2-focal` (ViT-S/16 trunk + a two-block
attention head).

## Usage

```bash
just fetch-depth-pro2 S        # weights/depth/depthpro2-s + depthpro2-focal
just depth-pro2 -- --weights weights/depth/depthpro2-s --fov weights/depth/depthpro2-focal \
    --image photo.jpg --out inv.png [--dump-depth depth.f32] [--device metal]
# A clip: repeat --image for each frame (same size); frames attend to each other.

# A video, as a directory of frames (.png / .jpg, name order), streamed:
just depth-pro2 -- --weights weights/depth/depthpro2-s --fov weights/depth/depthpro2-focal \
    --frames frames/ --video buffered [--window 16 --overlap 4] --out out/inv.png
just depth-pro2 -- … --frames frames/ --video unbuffered [--window 16] --out out/inv.png
```

```rust
use rlx_depth_pro2::DepthPro2;
use rlx_runtime::Device;

let mut model = DepthPro2::open("weights/depth/depthpro2-s", Device::Cpu)?
    .with_fov("weights/depth/depthpro2-focal")?;
// rgb: HWC u8 frames, concatenated; f_px: Some(focal) skips the estimator.
let pred = model.infer_rgb(&rgb, frames, height, width, None)?;
// pred.inverse_depth / pred.depth: [frames, height, width]; pred.focal_px

// Video: one prediction per frame, in order, never revised.
use rlx_depth_pro2::VideoMode;
let mut stream = model.stream(16, 4, None, VideoMode::Buffered)?; // or Unbuffered (overlap ignored)
for frame in &video {                       // normalized CHW, preprocess::normalize_rgb
    for p in stream.step(frame, height, width)? { /* p.inverse_depth, p.depth, p.focal_px */ }
}
for p in stream.flush()? { /* the rest */ }
// Or all at once (focal estimated from the first window, as for a file):
let preds = model.infer_video(&x, frames, height, width, 16, 4, None, VideoMode::Buffered)?;
```

Also `rlx_models::depth_pro2` behind the facade feature `depth-pro2`.

## What is ported

- **Trunk**: timm `Eva` DINOv3 blocks under timm's names (`encoder.blocks.N.attn.qkv`, `gamma_1`,
  `mlp.fc1` / `fc1_g` + `fc1_x`). 2-D axial RoPE with `normalize_coords = "max"` (coordinates
  divided by the longer grid side), built by `rlx_dinov3::rope_tables_timm` in timm's f32 order.
- **Cross-frame blocks** (`cross_frame_blocks` in `config.json`): the frames' patch tokens join one
  sequence behind the frame-mean of their class and register tokens, and each frame keeps its own
  input prefix. Done in-graph (`narrow` / `mean` / `concat`), one graph per frame count and padded
  size.
- **Reassemble + DPT decoder + head**: 1/16 tokens → 1/4, 1/8, 1/16, 1/32 maps, fused low → high,
  inverse depth at full resolution. Inputs are replicate-padded to a multiple of 32 and cropped
  back, as `predict_inverse_depth` does.
- **Video** (`DepthStream`, `infer_video`):
  - *buffered* — clips of `window` frames overlapping by `overlap`, through the clip graph; the
    overlapping frames are cross-faded with `linspace(1, 0, n + 2)[1:-1]` (no scale fit); at the
    end the last clip is pulled back to a full window (or, without overlap, is just the leftover
    frames).
  - *unbuffered* — one graph per frame size. The key–value cache is a set of rolling buffers per
    cross-frame block (previous frames' patch keys / values and prefix tokens, oldest first):
    each run attends over `[pooled prefix, past frames, current frame]` with not-yet-filled slots
    masked, and outputs the next buffers (oldest dropped, current appended — static shapes, no
    indexed writes). The runner binds them as device-resident handles and feeds each output back
    into its input on the device, so per frame only the image, a mask and a count go in and only
    the depth map comes out. Backends without resident handles round-trip the same buffers through
    the host (`set_resident_cache(false)`, CLI `--host-cache`).
  - focal length: given, or the running median of every frame's estimate, kept once `window`
    estimates are in; `infer_video` estimates once from the first window.
- **Focal estimator**: antialiased bilinear resize to a short side ≤ 512, centre crop beyond
  16:9, trunk with prefix-frozen blocks, the attention head, then on the host the sigmoid, the crop
  correction and the lower-median focal length. `depth = f_px / (width · inverse_depth)`.

## Tests

`just test-depth-pro2` runs everything that needs no weights or reference (unit tests and the
manifest contract) and, once `just fetch-depth-pro2 S` has run, the real-weight equivalences;
`DEPTH_PRO2_DEVICE=metal|mlx|wgpu|…` picks the backend (build with that feature). The parity
tests need fixtures from Apple's code: `just test-depth-pro2-parity REPO IMAGE [s|b|l|h]`, with
`REPO` a checkout of `apple-aiml-research/ml-depth-pro-2` and a Python that has torch and timm
1.0.x (`PYTHON=…`).

| Test | What it checks |
|---|---|
| `tests/contract.rs` | the four published `config.json`s and every tensor name and shape of all five checkpoints (from the safetensors headers, committed under `tests/fixtures/`): each graph reads exactly the checkpoint, both ways; a wrong shape fails and an extra tensor is reported |
| `real_weights::joint_block_equals_host_assembled_sequence` | the in-graph cross-frame block vs the same block over a sequence assembled on the host (4.9e-7); one-frame Joint == FrozenPrefix exactly; frames of a clip interact. Breaking the prefix mean makes it fail (1.6e-2) |
| `real_weights::one_frame_equals_frame_zero_of_a_batch` | batch independence of a per-frame block |
| `real_weights::unbuffered_first_frame_equals_one_frame` | unbuffered frame 0 (empty cache) == the one-frame clip graph: exact at `window = 1`, 8e-7 with masked slots. It caught a second read of a weight becoming a second, unfilled param (1.3e-1) |
| `real_weights::parity_*` | inverse depth, the four taps, FoV angles and focal length vs `scripts/depth_pro2_reference.py` (Apple's code, f32 CPU) — `just test-depth-pro2-parity REPO IMAGE [s\|b\|l\|h]` |
| `real_weights::resident_cache_equals_host_cache` | the device-resident cache and the host round trip, bit-identical on 6 frames through window 3 (fill-up and wrap), the cache confirmed on the device on CPU, Metal, MLX and wgpu, a second stream starting empty, and the cache changing the result (1.7e-1). Feeding each buffer from its neighbour's output fails it |
| `real_weights::parity_video_*` | every frame's inverse depth, depth and focal length vs `infer_video` / `stream` on a 7-frame 120×150 pan: buffered with overlap 1 and 2 and none (short last clip), unbuffered, and both as a live feed (running-median focal length). A constant cross-fade weight fails it (8.8e-3), so does a cache that forgets (7.1e-2) |

## Parity vs Apple's PyTorch code (all four sizes + focal, f32)

Fixtures: a 250×330 photo, a 2-frame clip of it (both padded to 256×352), and the focal estimator
on a plain frame, a frame wider than 16:9 (crop path) and a 3-frame clip (lower median).
Worst gap per backend, inverse depth / tapped tokens (relative):

| size | CPU | Metal | MLX | wgpu | peak RSS |
|---|---|---|---|---|---|
| S | 1.8e-6 / 4.0e-5 | 1.5e-6 / 3.9e-5 | 2.1e-6 / 3.6e-5 | 1.3e-6 / 4.0e-5 | 0.9 GB |
| B | 1.8e-5 / 2.0e-5 | 1.7e-5 / 2.0e-5 | 2.3e-5 / 2.9e-5 | 5.7e-6 / 9.6e-6 | 1.3–1.7 GB |
| L | 1.5e-5 / 1.1e-5 | 1.3e-5 / 1.6e-5 | 1.5e-5 / 1.6e-5 | 1.2e-5 / 1.5e-5 | 4.1–4.4 GB |
| H+ | 2.8e-6 / 3.6e-6 | 7.3e-6 / 7.7e-6 | 6.2e-6 / 7.6e-6 | 8.5e-6 / 9.3e-6 | 8.9–10.3 GB |

Focal estimator (shared): FoV ≤ 1.2e-4° CPU, 1.9e-4° Metal, 2.3e-4° MLX, 1.5e-4° wgpu; focal
length ≤ 1.9e-6 relative.

Tolerances: taps 4e-4, inverse depth 2e-4, FoV 2e-3°, focal 2e-5 — about 10× above the worst
measured gap across sizes and backends. For scale, normalizing the RoPE coordinates per axis
(timm's default) instead of by the longer side moves the taps 8e-2 and the FoV 0.4–2.7°.

Video (all six cases, every size, every backend): inverse depth ≤ 1.7e-5 (L, wgpu), per-frame
focal length equal to the reference's to 2e-5, including the live feed's changing first estimates.

Backends (S, real weights): CPU, Metal, MLX and wgpu run every real-weight test; inverse depth of
a 336×448 photo agrees with CPU to ≤ 2.7e-6 of its range on all three GPU backends.

Speed (S, 24 frames of 360×480 from `--frames`, window 16, compiles included): CPU buffered
4.6 s / unbuffered 4.5 s, Metal 3.0 s / 2.8 s; peak RSS 4.6 / 1.6 GB on CPU, 2.1 / 1.1 GB on Metal.

Unbuffered at 720p (S, 20 frames, window 16, `--f-px` given), device-resident vs host cache —
outputs bit-identical on every backend:

| | resident | host round trip |
|---|---|---|
| Metal | 19.4 s, 2.3 GB | 20.2 s, 3.6 GB |
| MLX | 10.6 s, 1.4 GB | 11.2 s, 3.4 GB |
| wgpu | 69.6 s, 1.9 GB (was 211 s) | not re-measured |
| CPU | 53.7 s, 6.6 GB | 53.9 s, 6.7 GB |

Residency mainly saves memory (and ~0.7 GB of transfers per frame); time is dominated by the
attention over ~59k keys. On the CPU the "device" is host memory, so both paths are the same.
wgpu's attention was ~20× slower than MLX's here: its per-row kernel walked every key from device
memory with spilled 512-wide private arrays. rlx-wgpu now has a tiled kernel (`attention_tiled.wgsl`:
64 rows per workgroup sharing staged K/V tiles, `vec4` loads, constant-bounded register arrays),
which took this run from 211 s to 69.6 s and the attention itself 4.6× faster; it is also closer to
the CPU (4e-5 vs 3e-4 on this video, its softmax rescaling once per tile instead of per key). At
59k keys it is still ~5× MLX's attention.

## Status

- Parity is measured on all four sizes (S, B, L, H+) and the focal estimator. Peak RSS in the
  table is for one image graph + one 2-frame clip graph; Apple's reference peaks at 7.3 GB on
  H+ with the same inputs.
- CUDA, ROCm and Vulkan are wired through the features but not run.
- The unbuffered cache is device-resident on CPU, Metal, MLX and wgpu (checked). CUDA, ROCm and
  Vulkan implement the same handle calls but are not run; a backend that refuses them falls back
  to the host round trip automatically.
- Long joint attention (buffered, 16 frames) runs in query chunks once the score matrix would pass
  1 GiB (`nn::ATTN_SCORE_BUDGET`); exact, but more ops.
- Video has no reader: frames come as image files (`--frames DIR`) or from the library API.
- f32 only; the reference runs bfloat16 on GPUs.
- Each new frame count or padded size compiles a new graph (cached per runner); the graph builder
  copies the weights once per compile, so peak host memory is 2.5–3× the checkpoint during a
  compile.
