# rlx-loopmap

**LoopMap** — *Structure-from-Motion by Looping a Feedforward Transformer*
(Pan, Rota Bulò, Keetha, Zauss, Zhang, Lopez-Antequera, Hedman, Kontschieder,
Schönberger; Meta Reality Labs / CMU, 2026;
[paper](https://facebookresearch.github.io/loopmap/assets/loopmap.pdf),
[code](https://github.com/facebookresearch/loopmap),
[weights](https://huggingface.co/facebook/loopmap)) on RLX: inference with
adaptive stopping, incremental / merged reconstruction, random-depth detached
post-training with the paper's loss, and the controlled ring study.

LoopMap turns the feedforward VGGT-Ω into a looped latent optimizer. The
images are encoded once into `x₀` (DINOv3 ViT-L patch tokens behind a camera
token and 16 register tokens per view). Every pass fuses the previous latent
state with `x₀` through one linear layer (`A = W_X x₀ + W_Z z + b`,
initialized to `A = x₀`) and runs the whole 24-layer frame / global
aggregator again. The loop stops once the latent state settles: the camera
tokens' mean per-token RMS change plus the patch tokens' falls below 0.2, at
most 32 passes. The camera head (4 blocks over camera + register tokens) and
the DPT dense head decode poses and depth only for the passes asked for.

Weight names are the released checkpoint's own; nothing is converted offline.

## Status

| | |
|---|---|
| Per-pass parity vs the released PyTorch code (`x₀`, latent state, δ, poses, depth, stop step) | ≤ 1.1e-6 relative on CPU, Metal, MLX, wgpu — a random model built with the released modules (`scripts/loopmap_reference.py tiny`) and the same model on photo crops |
| Released architecture | every graph builds against the 1411-tensor / 1.146 B-value manifest of `LoopMap()` and reads every tensor (`tests/contract.rs`) |
| Released weights | **not run here**: `facebook/loopmap` is gated (FAIR Noncommercial Research License) and this machine has no Hub token. `just test-loopmap-parity cpu weights/3d/loopmap a.jpg b.jpg` runs the same per-pass check on them |
| Image loading | Pillow-exact bicubic resize (0 difference on PNG); JPEG decoding differs from Pillow's libjpeg by up to 2/255 per pixel |
| Training | in-graph loss = host `f64` loss (1e-7); loss and model gradients (encoder, aggregator, fusion, both heads, special tokens) = central differences; RDD steps cut a synthetic scene's loss 10–14× at k = 1, 2, 3; CPU and Metal trajectories agree; exported checkpoints reproduce the trainer exactly |

The release ships inference code only; training here follows the paper (Sec.
3.4, App. A, App. B) and the choices it leaves open are listed below.

## Run

```sh
just fetch-loopmap        # accept the license on the Hub, `hf auth login` first
just features=metal loopmap -- --weights weights/3d/loopmap \
    --image a.jpg --image b.jpg --image c.jpg --device metal --out recon/
```

`--frames DIR` takes every image in a folder. `--long-side` (512) sets the
resize, `--cutoff` / `--max-steps` / `--patience` the stopping rule, and
`--fixed K` runs exactly K passes. `--decode-steps 1,4` also decodes those
passes. `recon/` gets `cameras.json` (camera-to-world relative to the first
view, intrinsics, pose encodings, the stop pass and the latent changes),
`depth.f32` (`[F, H, W]` little-endian) and a colored `points.ply`.

```rust
use rlx_loopmap::{Geometry, LoopMap, Stopping};

let mut lm = LoopMap::open("weights/3d/loopmap", rlx_runtime::Device::Cpu)?;
let (pixels, h, w) = rlx_loopmap::preprocess::load_images(&["a.jpg", "b.jpg"], 512, 16)?;
let g = Geometry { frames: 2, height: h, width: w };
let out = lm.run(&pixels, g, Stopping::default(), &[])?;
let cams = out.cameras()?; // poses, intrinsics, world points
# anyhow::Ok(())
```

`LoopMap::encode` / `step` / `decode` drive the loop by hand. `LoopState` is
everything a loop needs to continue:

- **incremental** — `append_views(&mut state, images, n)` encodes further
  views. They take their first pass on the next step while the others refine.
- **hierarchical / multi-session** — `merge(&a, &b)` concatenates two solved
  states. `b`'s first view stops being a reference, so the merged frame is `a`'s.

Both work because the fusion has a per-view gate: `A = x₀ + g·(fusion([x₀ ‖ z]) − x₀)`,
with `g = 0` (the released first pass, exactly `x₀`) or `g = 1`.

### Graphs

Four shape-specialized graphs per image-set geometry, compiled on first use:

| graph | in | out |
|---|---|---|
| `encode` | images `[F, 3, H, W]` | `x₀` `[F, T, C]` |
| `pass` | `x₀`, `z`, gate `[F]` | `z'`, δ `[1]` |
| `final` | `x₀`, `z`, gate | poses `[F, 9]`, the four cached layers' patch tokens `[F, N, 2C]` |
| `dense` | four layers of ≤ 8 views | depth `[8, H, W]` |

Heads never run on passes that are not decoded. A decoded pass is run again
through `final` from the state before it, which gives the same numbers and
costs one aggregator pass per decode instead of keeping every pass's cached
layers. The latent state goes through the host between passes.

## Train (random-depth detached, Sec. 3.4)

```sh
# Post-train the released checkpoint on your samples:
just features=metal loopmap -- train --weights weights/3d/loopmap --data samples/ \
    --steps 70000 --lr 1e-5 --k-train 4 --warmup 3500 --decay 14000 --device metal --out trained/
# The mechanics end to end, no download: a small random model on ray-cast scenes.
just loopmap-train-synthetic -- --steps 200 --lr 1e-3 --warmup 0
```

Each step draws `k ~ U{1, …, K_train}`. It runs the first `k − 1` passes
forward only, through the inference graphs synced to the current weights, and
back-propagates through pass `k` alone. The training graph takes the detached
state `Z^(k−1)` as a plain input, so its activation memory is that of one
forward pass for any `k`. The encoder is inside the training graph (trained
through the last pass's use of `x₀`) unless `--freeze-encoder`.

**Loss (App. A):**

```text
10·point + 10·relative + ray + translation + rotation + 0.1·normal + 0.1·quaternion
```

The point maps, relative point maps, rays, relative translations and the
geodesic relative rotation, the normals of the four triangles per 2×2 patch,
the quaternion-norm penalty and the mean-distance normalization are graph
ops. The stop-gradient parts are computed on the host from a forward decode
of pass `k` with the same weights:

- the median depth ratio `s`;
- the trimmed pixel sets `Ω′` (5 % largest errors dropped per view / pair);
- the ≤ 1024 ordered camera pairs and the `N` relative-point pairs;
- the pairs dropped for a quaternion shorter than 0.5.

**Optimizer:** AdamW (β = 0.9, 0.95, weight decay 0.05, clip 1) with
warmup–stable–decay (`DpConfig::warmup_stable_decay`, added to `rlx-tune`
for this). `--muon` uses Muon on matrices.

**View counts:** samples of different view counts or sizes each get their
own backward graph. The Adam state moves between them
(`Trainer::checkpoint` / `restore`); Muon's does not, so `--muon` trains one
geometry per run.

**Export:** `--out` writes `model.safetensors` + `config.json` under the
released names, which `LoopMap::open` and the PyTorch release both load.

**Data:** a directory of `*.safetensors` samples, each with:

- `images` `[F, 3, H, W]` in `[0, 1]`;
- `depth` `[F, H, W]` (0 = none);
- `intrinsics` `[F, 3, 3]`;
- `cam_from_world` `[F, 3, 4]` (OpenCV axes).

`rlx-loopmap make-samples` writes procedural ones (`rlx_loopmap::synthetic`:
textured boxes, ground and wall, ray-cast from cameras on an arc; depth and
poses exact).

**Choices the paper leaves open, as implemented:**

- predicted translations are normalized by the predicted mean point
  distance, ground truth by its own;
- a 2×2 patch spans a depth discontinuity when its ground-truth depths
  differ by more than 5 %;
- a triangle's degeneracy is twice its area over its longest edge squared;
- the quaternion penalty averages over views;
- `arccos` is evaluated as `atan2(sin, cos)` (finite gradients at 0 and π);
- one learning rate for every parameter (the paper halves the patch
  embedding's).

Post-training at the paper's scale (790 M images, ~40 K H100-hours) is out of
reach here; the trainer, its gradients and its checkpoints are what is
verified.

## Controlled study (Sec. 5.1, App. H)

```sh
just loopmap-study -- --layers 2 --width 128 --heads 4 --steps 6000 --lr 1e-3 \
    --max-views 9 --eval-views 17 --loop-steps 3000 --k-max 8 --detached
```

The model is a pixel-free miniature VGGT with alternating frame and global
attention. Each view is a camera token and 12 patch tokens:

- views that overlap on a ring share one landmark patch: the same random
  32-d descriptor in both views, plus the relative rotation from the view
  holding it to the other;
- every other patch is clutter.

Rotations come from the 60-element icosahedral group. A linear head
classifies each view's rotation relative to the reference, so posing a view
`r` hops away means chaining `r` relative rotations. `--loop-steps` then adds
LoopMap's zero-initialized fusion and trains the looped model: fully
unrolled, as the paper does at this size, or random-depth detached with
`--detached`. The report gives the per-hop accuracy and the radius posed
(every hop `1..=r` ≥ 90 %) after each pass.

The paper's setting is width 256, `L ∈ {2, 4, 8, 16}`, 100 k steps on rings
of 3–65 views. Results at the scale run here:

No complete run yet. A reduced run (width 128, `L = 2`, rings of up to 9 views, lr 1e-3) brought the loss from 4.09 (chance) to 3.45 in 4,500 steps; the paper trains 100 k steps.

## Tests

| | |
|---|---|
| `just test-loopmap` | no weights: loss vs host, gradients vs differences, RDD fit + export round trip, released-manifest contract, icosahedral group |
| `just test-loopmap-parity [DEVICE]` | per-pass parity vs the released code on a random model (builds `.venv-loopmap` fixtures on first use) |
| `just test-loopmap-parity DEVICE weights/3d/loopmap a.jpg b.jpg` | the same on the released checkpoint |
| `LOOPMAP_FIXTURE_IMAGES=a.png,b.png LOOPMAP_LONG_SIDE=512` | adds the image-loading parity test to a `real` fixture |

Reference environment:

```sh
uv venv .venv-loopmap --python 3.12
uv pip install --python .venv-loopmap/bin/python torch numpy einops pillow safetensors \
    opencv-python-headless scipy huggingface_hub
uv pip install --python .venv-loopmap/bin/python --no-deps git+https://github.com/facebookresearch/loopmap
```

## License note

This crate is GPL-3.0 like the rest of rlx-models. The LoopMap weights (and
Meta's code) are under the FAIR Noncommercial Research License; using the
weights through this crate is bound by that license.
