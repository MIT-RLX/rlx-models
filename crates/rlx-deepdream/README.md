# rlx-deepdream

DeepDream ([Mordvintsev, Olah & Tyka, 2015](https://research.google/blog/inceptionism-going-deeper-into-neural-networks/))
on RLX: gradient ascent on an image to amplify what a layer of a vision
network already sees in it. It works with the original GoogLeNet and with
modern vision transformers.

| Model | Checkpoint (Hugging Face layout) | Layers |
|---|---|---|
| GoogLeNet (Inception v1) | torchvision `googlenet-1378be20.pth`, or [`lucid-dl/googlenet`](https://huggingface.co/lucid-dl/googlenet) safetensors | `conv1` … `inception5b` |
| DINOv2, ± registers | [`facebook/dinov2-small`](https://huggingface.co/facebook/dinov2-small), [`…-with-registers-small`](https://huggingface.co/facebook/dinov2-with-registers-small), any size | `block0` … |
| DINOv3 ViT | `facebook/dinov3-vits16-pretrain-lvd1689m` (gated; [ungated mirror](https://huggingface.co/Tooony133/dinov3-vits16-pretrain-lvd1689m)), plain or gated MLP | `block0` … |
| SigLIP / SigLIP 2 (fixed resolution) | [`google/siglip2-base-patch16-224`](https://huggingface.co/google/siglip2-base-patch16-224) | `block0` … |
| CLIP vision | `CLIPVisionModel` / `CLIPModel` checkpoints | `block0` … |
| ViT, DINO v1 | `ViTModel` checkpoints | `block0` … |

- **Graph.** Each network is an `rlx_ir::Graph` that starts at the pixels:
  normalization and patch embedding are part of the graph. It is cut at the
  deepest layer an objective reads.
  - GoogLeNet: BatchNorm is folded into each conv.
  - ViTs: one pre-LayerNorm block (`vit.rs`) serves every family. Learned
    position embeddings are bicubic-resized per shape the way transformers
    does it, and DINOv3 gets 2-D RoPE.
- **Gradient.** `rlx_autodiff::grad_with_loss_wrt` with respect to the image,
  compiled once per tile shape on any RLX device.
- **Loop.** The original recipe: an octave pyramid, random jitter, steps
  scaled by `mean|g|`, and detail carried between octaves. Large images are
  split into equal tiles that share one compiled graph. Sides that aren't a
  multiple of a ViT's patch size are edge-padded.
- **Loading.** `load(path)` detects the family from tensor names. Safetensors
  are read one tensor at a time (header + seeks), so SigLIP 2's 1.4 GB file
  costs only its 327 MB image tower.

## Run

```sh
just fetch-deepdream-models              # GoogLeNet + DINOv2 (±reg) + DINOv3 + SigLIP 2 → weights/vision/
just deepdream --image photo.jpg --out dream.png        # GoogLeNet
just features=metal deepdream --weights weights/vision/dinov3-vits16 \
    --image photo.jpg --out dream.png --device metal --layers block10 --steps 20 --step 3
rlx-deepdream --weights weights/vision/siglip2-base-patch16-224 --list-layers
```

| Flag | Default | |
|---|---|---|
| `--weights` | — | a weights file or a Hugging Face directory (`config.json` + `preprocessor_config.json` beside it) |
| `--layers` | the model's | comma list of `layer[:channel][*weight]`; objective = Σ weight · mean(act²) (ViTs: over the patch tokens) |
| `--list-layers` | | print the layers and their channel counts |
| `--octaves` / `--octave-scale` | 4 / 1.4 | pyramid |
| `--steps` | 10 | steps per octave |
| `--step` | 1.5 | step in 0–255 pixel units, after normalizing by `mean|g|` |
| `--jitter` | 32 | random roll per step, pixels |
| `--tile` | 384 | gradient tile side (0 = whole image) |
| `--max-size` | off | downscale the input first |
| `--zoom N` / `--zoom-scale` | 0 / 1.05 | feed the result back N times, zooming in (writes `out_0000.png`, …) |
| `--device` | `cpu` | `cpu`, `metal`, `mlx`, `cuda`, `rocm`, `gpu`, `vulkan` |
| `--timing` | | compile / run / host time |

What the layers bring out:
- **GoogLeNet:** low layers give strokes and textures. `inception4*` gives
  the familiar eyes, scales and animal parts. One channel
  (`inception4d:97`) repeats one motif everywhere.
- **ViTs:** middle blocks give textures and parts. Late blocks give objects
  and scenes: DINOv2 turns a dahlia into a rose with leaves, DINOv3 grows
  ferns and gothic towers, and SigLIP 2 dreams in text and circuit boards.
- **Step size:** the notebook defaults are subtle, so `--steps 20 --step 3`
  is a good start.

Wall time for 640×427 with GoogLeNet, 4 octaves × 20 steps, including
compiling the four octave graphs (M-series Mac, idle): CPU 10.5 s, Metal
8.9 s, MLX 5.7 s, wgpu 8.7 s.

### Metal demos, one per model

```sh
just deepdream-metal-demo                       # all five, one after another
just deepdream-metal-demo dinov3 --image photo.jpg
cargo run -p rlx-deepdream --release --features metal --example metal_siglip2 -- --no-open
```

The examples are `metal_googlenet`, `metal_dinov2`,
`metal_dinov2_registers`, `metal_dinov3` and `metal_siglip2`. Each one:
- dreams a photo (`--image`), or smooth noise by default, which shows what
  each layer sees on its own;
- uses five characteristic layers of its model on the Mac's GPU;
- writes `/tmp/deepdream-<model>.png` (input first, then the layers) plus one
  image per layer, and opens the sheet in Preview (`--no-open` to skip).

Other options are in `examples/common/mod.rs`.

### Example: one image, every depth

`examples/layers.rs` does the same through the library API on any device and
model: GoogLeNet's classic five layers, or five blocks spread over a ViT.

```sh
just deepdream-layers --image photo.jpg --out-dir /tmp/deepdream-layers
just features=mlx deepdream-layers --device mlx --weights weights/vision/dinov2-small
```

In the browser (wasm, CPU or WebGPU, model picker):
[`rlx-deepdream-web`](../rlx-deepdream-web/README.md), `just deepdream-web-serve`.

## Library

```rust,no_run
use rlx_deepdream::{DreamConfig, Dreamer, Objective, Planar};
# fn main() -> anyhow::Result<()> {
let net = rlx_deepdream::load("weights/vision/dinov2-small")?; // any supported model
let objectives = Objective::parse_list(&net.default_objective())?;
let mut dreamer = Dreamer::shared(net, objectives, rlx_runtime::Device::Cpu)?;
let out = dreamer.dream(&Planar::open("photo.jpg")?, &DreamConfig::default(), |_| {})?;
out.save("dream.png")?;
# Ok(()) }
```

- **`Backbone`** is the trait a network implements: layers, channels, patch
  multiple, and graph build. `load` / `load_from` / `load_bytes` return one.
  `source::Tensors` is where the tensors come from (a file, bytes, a
  byte-range reader).
- **`Dreamer::gradient` / `tiled_gradient`** return the objective and
  ∂objective/∂image directly, for other ascent loops (feature visualization,
  guided dreams).
- **`DreamRun`** is the loop one step at a time, which is how the browser
  drives it.

## Port notes

- **GoogLeNet:**
  - `transform_input=True` is baked in: the graph feeds `2x − 1` for `x` in
    `[0, 1]`.
  - Branch 3 is torchvision's 3×3; kernel sizes come from the weights.
  - `ceil_mode` max pools are explicit zero pads, which is exact because every
    pool reads a ReLU output.
  - torchvision's `.pth` is a legacy pre-1.6 torch file that `rlx-torch-ckpt`
    decodes whole (~140 MB resident at load). The safetensors copy loads in a
    43 MB baseline.
- **DINOv2 with registers:** its positions resize with `antialias=True`
  (PIL-style bicubic, a = −0.5). Every other family uses plain bicubic
  (a = −0.75).
- **DINOv3:** RoPE rotates only the patch tokens. Patch centres are in
  `[-1, 1]`, frequencies are `θ^(-4j/d)` with y before x, using rotate-half.
- **SigLIP / CLIP:** both full image-text checkpoints and vision-only ones
  load; for full ones, `vision_config` is read from `config.json`.

## Tests

```sh
just test-deepdream                   # no weights
just test-deepdream-parity [DEVICE]   # GoogLeNet vs torchvision; torch + torchvision
just test-deepdream-vit-parity [DEVICE]   # every ViT family + the downloaded checkpoints; transformers
just test-deepdream-weights           # .pth == Hub safetensors, bit for bit
```

- **`tests/gradient.rs`:** a synthetic GoogLeNet. Checks directional finite
  differences, tiling against the whole image, and that the dream raises the
  objective.
- **`tests/parity.rs` (GoogLeNet vs torchvision autograd):** at 150×211,
  160×160 and 224×224, the objective agrees to ≤ 1.2e-6. The gradient is
  ~1e-8 from the BN-folded network. Stock torchvision is within ≤ 0.5% of
  max|g| in one patch, where BN folding flips a near-tied max-pool window in
  torch itself.
- **`tests/parity_vit.rs` (vs transformers autograd, float64 reference):**
  - Tiny random DINOv2, DINOv2+registers, DINOv3 (plain and gated), SigLIP,
    CLIP and ViT at a non-native 10×13 patch grid, plus the real DINOv2-S,
    DINOv2-S+registers, DINOv3-S and SigLIP 2-B at 112×224.
  - Losses agree to ≤ 1.1e-5 and gradient cosines are ≥ 0.9999997.
  - For real DINOv3, torch's own float32 gradient is only 0.9995 from
    float64 (activations reach |243|). rlx is closer, so the test asks for
    torch-f32-level agreement or better.
  - Passes on CPU, Metal, MLX and wgpu. wgpu needed an upstream fix in
    `rlx-wgpu`: `AttentionBackward` misread rank-3 `[B, S, H·D]` inputs as
    head-folded, which made every multi-head gradient wrong. The regression
    test is `rlx-wgpu/tests/attention_backward_multihead.rs`.
  - CUDA, ROCm and Vulkan are not run.

## License

GPL-3.0-only. © 2026 Eugene Hauptmann, Nataliya Kosmyna.
