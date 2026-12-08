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

**Data — real scenes** (`rlx_loopmap::dataset`): pass scenes as
`--scene KIND:PATH[?key=value&…]` (repeat, or `--scenes LIST` with one per
line). Every step draws a fresh sample.

| kind | layout |
|---|---|
| `scene` | `PATH/scene.json`: frames with `image`, `depth` (+ `depth_scale`), `K`, `cam_from_world` (OpenCV, integer pixel centers) — the target for converting any other dataset |
| `colmap` | a COLMAP sparse model (`sparse/0`, `sparse` or the root; `model=`), images in `images/` (`images=`), depth in `depth/`, `depths/` or `stereo/depth_maps/` (`depth=`), matched by image name; distorted cameras are refused (run `colmap image_undistorter`) |
| `nerf` | Instant-NGP / nerfstudio `transforms.json` (`fl_x` or `camera_angle_x`, OpenGL camera-to-world, `depth_file_path`, `depth_unit_scale_factor`) |
| `tum` | TUM RGB-D (`rgb.txt`, `depth.txt`, `groundtruth.txt`, associated within 20 ms; Freiburg 1/2/3 intrinsics from the folder name or `fx=…&fy=…&cx=…&cy=…`) |

Depth is read by extension: 16-bit PNG (× `depth_scale`, default 1e-3,
TUM 1/5000), `.npy` (f16 / f32 / f64 / u16), `.pfm`, or COLMAP dense `.bin`.
Every kind takes `stride=N` (every N-th view).

Each scene gets a covisibility graph. The directed overlap of view `i`
with `j` is the fraction of `i`'s depth points (on a 32-px grid) landing in
`j` within 5 % of `j`'s depth. Two views are covisible when the geometric
mean of both directions is at least 0.25; the 64 nearest camera centers are
the candidates.

A sample's views are a randomized depth-first walk, a breadth-first growth
or random views (0.4 / 0.4 / 0.2, as App. B). Scenes are drawn ∝ √views.
`--views 2,4,8` picks the view count per sample (one training graph each).
Views are scaled with Pillow bicubic (depth: nearest) to cover `--size HxW`
and cropped at random (`--no-jitter`: centered), with the intrinsics
following. Samples with under 5 % of pixels with depth are redrawn.

```sh
rlx-loopmap dataset-info --scene colmap:/data/eth3d/courtyard --scene tum:/data/tum/rgbd_dataset_freiburg1_desk
rlx-loopmap train --weights weights/3d/loopmap --scenes scenes.txt --views 2,4,8 --size 224x320 --device metal --out trained/
rlx-loopmap make-scene --out /tmp/demo-scene   # a procedural scene in the scene.json layout
```

`dataset-info` also checks each scene's geometry. It samples 16 views,
pairs each with its widest-baseline covisible neighbor, reprojects the
first view's depth into the second, and reports how much lands within 5 %
of the second view's depth. Occlusions keep this below 100 % even with
exact geometry: 81–83 % on the procedural scenes.

On TUM fr1 desk / xyz (`just fetch-tum-rgbd`) it is 81 % / 87 %. With the
focal length deliberately 20 % off it drops to 75 % / 79 %. A reversed
pose convention would break these pairs outright.

**Validation:** `--eval-scene SPEC` (repeatable) takes held-out scenes. At
the start, every `--eval-every` steps and at the end, `train` reports the
loss (and its point and rotation terms) after 1…`--eval-passes` passes, on
`--eval-count` fixed center-cropped samples.

`just loopmap-train-tum [WEIGHTS]` trains on fr1 desk and validates on
fr1 xyz.

**A run on real data.** The small random model (`--random-init`; the
released weights are gated) was trained from scratch on TUM fr1 desk and
validated on fr1 xyz, which it never saw: `just loopmap-train-tum --
--steps 4000 --lr 1e-3 --warmup 200 --decay 800 --eval-every 500`, 2- and
4-view samples at 96×128, about 15 min on a Mac CPU. Held-out loss after k
passes (rotation error in parentheses):

| step | k = 1 | k = 4 | point term |
|---|---|---|---|
| 0 | 11.05 (76.0°) | 6.20 (33.2°) | 0.148 |
| 500 | 2.40 (5.9°) | 2.50 (5.2°) | 0.068 |
| 1500 | 2.34 (8.8°) | 2.13 (6.8°) | 0.065 |
| 2500 | **1.88** (7.7°) | 1.97 (8.5°) | 0.043 |
| 4000 | 2.34 (11.8°) | 2.57 (13.9°) | 0.046 |

The pipeline learns real geometry: held-out loss falls 6× and the
held-out rotation error goes from 76° to 6–8°. Mid-run, extra passes help
on unseen data (step 1500: 2.34 → 2.13, 8.8° → 6.8°).

It then overfits. Training loss keeps falling to ~1.0, while held-out
loss is best at step 2500. Held-out rotation error doubles by the end, and
extra passes start to hurt. That is what one 596-frame sequence does to a
from-scratch model. More scenes (`--scenes LIST`), starting from the
released checkpoint (`--weights`), or stopping at the held-out minimum are
the remedies. `--out` now does the last: with `--eval-scene` it keeps the
checkpoint with the lowest held-out loss.

**COLMAP binary models** are cross-checked against
[colmap-rs](../../../colmap-rs). With `COLMAP_RS_BIN` set to its `colmap`
binary, a test has it convert a text model to `.bin` and reads that back.
The reader itself stays a dependency-free module in `rlx_core::colmap`:
`colmap-rs` is not on crates.io and pulls SQLite and nalgebra, which loading
cameras and poses does not need.

**Data — fixed samples:** `--data DIR` takes `*.safetensors` samples,
each with:

- `images` `[F, 3, H, W]` in `[0, 1]`;
- `depth` `[F, H, W]` (0 = none);
- `intrinsics` `[F, 3, 3]`;
- `cam_from_world` `[F, 3, 4]` (OpenCV axes).

`rlx-loopmap make-samples` writes them, from `--scene` or procedural
(`--synthetic`). The procedural scenes (`rlx_loopmap::synthetic`) are
textured boxes, a ground and a wall, ray-cast from cameras on an arc, with
exact depth and poses.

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

Width 128, 4 heads, batch 32, lr 1e-3. Training rings have 3–9 views
(overlap 1–4, so at most 4 hops). Evaluation uses 256 rings of 17 views
with overlap 1 (up to 8 hops). Per-hop accuracy is in %; chance is 1.7 %.
The radius is the largest `r` with every hop `1..=r` ≥ 90 %.

| model | global layers | radius | hop 1 | 2 | 3 | 4 | 5–8 |
|---|---|---|---|---|---|---|---|
| single pass, L = 2 (20 k steps) | 2 | 1 | 100 | 60 | 1 | 1 | ≤ 3 |
| single pass, L = 4 (20 k steps) | 4 | 2 | 100 | 94 | 1 | 2 | ≤ 2 |
| looped L = 2, pass 1 (+10 k detached steps, k ≤ 8) | 2 | 1 | 99 | 70 | 1 | 2 | ≤ 2 |
| looped, pass 2 | 4 | 2 | 100 | 92 | 10 | 1 | ≤ 3 |
| looped, pass 3 | 6 | 2 | 100 | 95 | 47 | 2 | ≤ 3 |
| looped, pass 4 | 8 | 2 | 100 | 95 | 61 | 11 | ≤ 2 |
| looped, passes 5–8 | 10–16 | 2 | 99 | 95 | 57–59 | 18–20 | ≤ 4 |

**What reproduces:**

- A single pass reaches about one hop per global layer: radius 1 at
  `L = 2`, 2 at `L = 4`, with chance beyond.
- Looping the 2-layer model matches the 4-layer single pass at equal
  depth (pass 2: radius 2).
- More passes then pose hops no single pass reaches: hop 3 at 61 % vs the
  4-layer model's 1 %, with half its parameters.
- The first pass is not hurt by adding the loop.

**What does not reproduce at this scale:** the paper's looped model
extends the radius by about 2.4 hops per pass, without a plateau. Here
gains stop after pass 4, with hop 3 near 60 % and hop 4 near 20 %.

Differences from the paper's run:

- width 128 vs 256;
- 20 k + 10 k steps vs 100 k + 45 k;
- looping from `L = 2` vs `L = 4`;
- training rings of at most 4 hops vs 32;
- detached instead of fully unrolled looped training.

A fully unrolled loop (omit `--detached`) trained from the same
single-pass model **collapsed to chance** within 500 steps when the
gradient is not clipped: loss 0.20 → 4.08, where ln 60 = 4.09. The
detached run, also unclipped, stayed at 0.4–0.8 over the same steps.
Back-propagating through up to 8 passes at lr 1e-3 is unstable without
clipping; the detached history avoids it by construction.

The study now clips at 1.0 by default (`--clip`). `--save-single` /
`--load-single` share one single-pass model between loop runs.

With clipping at 1.0, from the same saved base, 4 k loop steps each:

| pass | unrolled hop 1 / 2 | detached hop 1 / 2 |
|---|---|---|
| single pass | 100 / 60 | 100 / 60 |
| 1 | 100 / 41 | 100 / 54 |
| 3–5 | 100 / 76–77 | 100 / 49–53 |
| 6–8 | 99 / 73–75 | 100 / 44–47 |

Hop 3 stays at chance for both. Unrolled training learns to use the extra
passes; detached training does not at this length, and it also reaches a
higher loss (0.60 vs 0.45).

The unclipped 10 k-step detached run above did reach hop 3 at 61 %. Its
loss at step 4 k (0.44) was already below the clipped detached run's (0.60):
clipping slows detached learning, and 4 k steps is too short to settle
whether either variant breaks the radius-2 plateau.

Command: `rlx-loopmap study --layers 2 --width 128 --heads 4 --steps 20000
--lr 1e-3 --batch 32 --max-views 9 --eval-views 17 --eval-rings 256
--loop-steps 10000 --k-max 8 --detached --eval-passes 8`. The L = 4 row uses
`--layers 4` without `--loop-steps`. About 2 h each on a shared Mac CPU.

## The looped set transformer (`looped`)

The study's model is generic: `rlx_loopmap::looped::LoopedSet`. It takes
any task whose input is a set of views (groups of tokens) and whose output
is a class per view.

- **Configuration:** input width, tokens per view, classes and
  parameter-name prefix.
- **Recipe:** frame and global attention, LoopMap's zero-initialized
  fusion, unrolled or random-depth detached training with clipping, and
  per-pass accuracy per bucket.
- **Data:** a sampler closure returning `Batch`es.

The ring study is one user (`study::Study`, unchanged numbers). The EEG
state-tracking experiments in [`../eeg-loopmap`](../../../eeg-loopmap) are
another.

## Tests

| | |
|---|---|
| `just test-loopmap` | no weights: loss vs host, gradients vs differences, RDD fit + export round trip, released-manifest contract, icosahedral group, every dataset reader on a scene with exact geometry (read-back, cropped-view consistency, covisibility) |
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
