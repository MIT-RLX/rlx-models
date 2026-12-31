# rlx-depth-anything

Depth Anything V1, V2 and V2 metric on RLX: a depth map from one photo. Reads
Hugging Face `DepthAnythingForDepthEstimation` folders (`config.json`,
`preprocessor_config.json`, `model.safetensors`): a DINOv2 encoder, four of its hidden
states, the DPT neck and the relative or metric head.

| checkpoints | encoder states read | output |
|---|---|---|
| `LiheYoung/depth-anything-{small,base,large}-hf` (V1) | last four | relative, larger is nearer |
| `depth-anything/Depth-Anything-V2-{Small,Base,Large}-hf` | spread over the depth | relative, larger is nearer |
| `depth-anything/Depth-Anything-V2-Metric-{Indoor,Outdoor}-*-hf` | spread over the depth | metres |

These are the families the config covers; the ones run with real weights are under Parity.
Check each checkpoint's licence, it differs by size.

## Use

```bash
hf download depth-anything/Depth-Anything-V2-Small-hf config.json preprocessor_config.json \
  model.safetensors --local-dir weights/da2
cargo run -p rlx-depth-anything --release -- --model-dir weights/da2 --image a.jpg \
  --out depth.png --raw depth.f32
```

```rust
use rlx_depth_anything::{DepthAnything, image};

let mut m = DepthAnything::builder().model_dir("weights/da2").build()?;
let depth = m.predict(&image::open("a.jpg")?)?;   // at the photo's size
println!("{}x{} {:?}", depth.width, depth.height, depth.range());
depth.to_luma16(0.0, 1000.0).save("depth.png")?;  // (value - 0) * 1000
```

- `--out` is a 16-bit grey PNG. Relative depth is stretched from its minimum to its
  maximum. Metric depth is in millimetres, or in 1/256 m when `max_depth` is over 65 m;
  `--png-scale` sets another scale and `--normalize` stretches it. The scale and offset
  used are printed.
- `--raw` is the `f32` values, little-endian, row by row, no header.
- Photos of any shape work: as the checkpoint's processor does, the sides are scaled
  together to about 518 and rounded to multiples of 14, the position table is resized
  bicubically to that grid, and the result is resized bicubically to the photo.
- `--resize` picks whose 8-bit resize to reproduce: `torchvision` (default, what
  transformers runs when it is installed) or `pillow`.
- A graph is compiled per input size. The last three sizes are kept, each with its own
  copy of the weights.
- `run_pixels` takes a batch of normalised inputs of one size and returns the network's own
  maps.

An unknown option in the config, or a missing, misshapen or unknown tensor, is an error.
These tensors are skipped on purpose: the mask token (pretraining only), the first fusion
block's `residual_layer1` (it has no second input), and whatever lies behind the last
encoder state or fusion block that is read.

## Parity

Against transformers 5.27 in float32 on CPU, from the same decoded pixels. Three inputs
each: a 640x480 photo (network input 686x518), a portrait crop (308x518) and a square one
(518x518). Errors are the largest difference over the largest reference value, worst of
the three. "torch" is how far PyTorch's own depth moves with oneDNN off.

| checkpoint | depth | at the photo's size | torch | ms at 686x518, median (best) |
|---|--:|--:|--:|--:|
| `depth-anything/Depth-Anything-V2-Small-hf` | 5.4e-6 | 3.6e-6 | 3.5e-6 | 2707 (2552) |
| `LiheYoung/depth-anything-small-hf` | 1.7e-6 | 2.0e-6 | 1.4e-6 | 3679 (3123) |
| `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` | 2.0e-6 | 2.6e-6 | 1.9e-6 | 3641 (3004) |
| `depth-anything/Depth-Anything-V2-Base-hf` | 6.9e-6 | 4.5e-6 | 4.0e-6 | 9119 (8457) |

Preprocessed pixels are within 9e-8. Times are the network alone over 5 runs on a 16-vCPU
machine at a load of about 50, without OpenBLAS (rlx-cpu's pure-Rust fallback): rough
upper bounds. There is no fair PyTorch time from that machine.

```bash
cargo test --release -p rlx-depth-anything      # tiny random models, no network
python3 scripts/depth_anything_dump_reference.py real models/da2-small --images a.jpg
RLX_DEPTH_ANYTHING_MODELS=$PWD/models cargo test --release -p rlx-depth-anything --test parity -- --nocapture
```

The parity test prints SKIP and passes when `RLX_DEPTH_ANYTHING_MODELS` is unset. rlx
prints a note that it does not know the variable; that is harmless.

## Status

- Run on CPU only. The other backends have feature flags and have not been tried.
- Run with real weights: the four checkpoints above, on one photo and two crops of it.
  The Large sizes, V1 Base and the outdoor metric models have not been run.
- The SwiGLU encoder (DINOv2 giant) is checked on a tiny random model only.
- The JPEG decoder is not Pillow's. From the JPEG file instead of the decoded pixels, the
  test photo's depth differs from transformers' by up to 0.6% of the maximum (V2 Small).

Not done:

- the original `.pth` checkpoints and `pytorch_model.bin`: safetensors only
- Prompt Depth Anything, Depth Anything 3, Video Depth Anything
- timm or other non-DINOv2 backbones, DINOv2 with registers
- the processor's `do_pad`, and Lanczos resizing
- training
