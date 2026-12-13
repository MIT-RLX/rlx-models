# rlx-orthoslam

OrthoSLAM on RLX: georeferenced camera poses and sparse 3D landmarks from
drone video, onboard IMU, relative altitude and a digital orthophoto (DOP),
without a surface model.

A Rust port of [OrthoSLAM](https://github.com/tum-vision/OrthoSLAM)
("Aerial Localization and Mapping without a Surface Model", Dhaouadi, Muhle,
Hübner, Gross, Cremers; arXiv:2612.04261). Its three networks run as RLX
graphs, read natively from their PyTorch checkpoints:

- [FlexGlue](https://github.com/cvg/FlexGlue), the image-to-orthophoto matcher;
- [RoMa v2](https://github.com/Parskatt/RoMaV2) (with its DINOv3 ViT-L/16
  descriptor), which verifies retrieved map tiles and fits the prior-free
  first pose;
- DINOv2 ViT-L/14, whose value facet indexes the orthophoto for retrieval.

The estimator (tracking, orthophoto solvers, sliding-window bundle
adjustment, IMU preintegration, marginalization, the delayed start, the
background optimization and the worker-thread API), the evaluation and
experiment scripts, the dataset preparation and the paper's baselines are
native Rust.

| Module | Port of | Role |
|---|---|---|
| `flexglue` | FlexGlue `flexglue.py`, `descriptor.py`, `modules.py`, `ops.py` | DINOv3-ConvNeXt descriptor, 9-layer transformer and head on RLX; entmax readout, cycle gating and KDE sampling on the host |
| `romav2`, `vit` | RoMa v2 `romav2.py`, `matcher.py`, `dpt.py`, `refiner.py`, `vit/`, `local_correlation.py`; DINOv3 `vision_transformer.py` | DINOv3 descriptor, multi-view ViT, DPT head, VGG19-BN features and refiners on RLX; grid sampling, local correlation and balanced sampling on the host |
| `retrieval` | `retrieval/index.py`, `verify.py`, `initialize.py`, `config.py` | DINOv2 value-facet VLAD index of the orthophoto, rotated queries, RoMa v2 + homography verification (in place of OpenCV's MAGSAC) |
| `startup` | `retrieval/startup.py`, `pose.py` | Two-pass crop, first pose from the most precise matches and a precision-weighted refinement |
| `ortho` | `ortho.cpp` | Ortho-epipolar geometry, 8-point and known-vertical RANSAC, refinements (prior, weighted) |
| `tracker`, `image` | `tracker.cpp`, Basalt `patch.h`, `image_pyr.h` | Patch flow, FAST corners, min-eigenvalue texture gate |
| `imu` | Basalt `preintegration.h`, `imu_types.h` | Preintegration, first-estimate states |
| `backend` | `backend.cpp`, `linearization.cpp`, `landmark_block.h`, Basalt `marg_helper.cpp`, `startup/src/backend.cpp` | Landmark QR elimination, LM, square-root marginalization, gauge change |
| `system`, `system_async` | `system.cpp`, `startup/src/system.cpp` | Per-frame estimator; background matching and BA snapshots; prior-free VIO start with velocity bootstrap and map alignment; worker thread (`startAsync`, `pushFrame`, `popOutput`, `nextRequest`, `addResult`, `finishAsync`) |
| `pipeline` | `pose_estimator.py`, `queued_replay.py`, `retrieval/delayed.py` | Synchronous runs, live replay (`--async`), delayed start |
| `scene`, `surface`, `rectify`, `video`, `dji` | `input.py`, `images.py`, `reference_maps.py`, `sensor_stream.py`, `dji.py` | Prepared scenes, DSM, lens rectification, video frames (FFmpeg), DJI bag / CSV / subtitle sensors |
| `visualization`, `cli` | `visualization.py`, `scripts/inference/run.py` | `trajectory.png`, `map.ply`, the command line |
| `evaluation`, `experiments`, `tools` | `evaluation.py`, `scripts/evaluation/`, `scripts/experiments/` | Scores, height metrics, orientation and runtime summaries; the paper's experiments, studies and startup runs; the subcommands |
| `datasets` | `datasets/` | Map and sensor preparation, MultiFly geodesy, tiles and historical orthophotos, scene assembly and verification |
| `baselines` | `baselines/`, `orthoslam/reconstruction.py`, `scripts/experiments/{reconstruction,runtime}.py` | COLMAP (CLI) SfM, triangulation and MVS; render-to-map and image-to-map alignment; Larsson et al. six-point registration; Kume et al. verification and bundle adjustment; Mao et al. pose graph; ORB-SLAM3, VINS-Mono, DROID-SLAM, DPVO, VGGT-SLAM, VidMap and OrthoTrack adapters; OpenCV-compatible SIFT; numpy's `default_rng` |

## Run

Weights (all read natively, no PyTorch; default location
`~/.cache/rlx-orthoslam/`):

| File | For | Source |
|---|---|---|
| `flexglue.pth` | map matching (always) | [FlexGlue v0.1](https://github.com/cvg/FlexGlue/releases/download/v0.1/flexglue.pth), sha256 `d7371f74…0068` |
| `dinov2_vitl14_pretrain.pth` | `--agl-range` | [DINOv2](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth), sha256 `d5383ea8…f428` |
| `romav2.pt` | `--agl-range` | [RoMa v2](https://github.com/Parskatt/RoMaV2/releases/download/weights/romav2.pt), sha256 `3516ccdb…79bc` |

```sh
cargo build -p rlx-orthoslam --release --features metal   # or cuda, vulkan, … (CPU without features)
rlx-orthoslam data/my-flight --first-pose first_pose.json --output out/my-flight --device metal
```

Inputs follow OrthoSLAM's two forms:

- a prepared scene directory (`meta.json` with `dops`, `intrinsics.json`,
  `sensors.npz`, `images/NNNNNN.{jpg,png}` or `video.mp4`, optional
  `rectification.json`);
- individual files: `--video FILE` (decoded with the `ffmpeg` executable) or
  `--images DIR`, `--intrinsics camera.json`, `--dop map.tif` (north-up
  GeoTIFF, or any image with `--dop-bounds L B R T --dop-gsd G`), optional
  `--rectification`, and either `--sensors sensors.npz` or raw sensors:
  `--dji-bag FILE` (ROS1 bag of the DJI Onboard SDK; topics `--imu-topic`,
  `--altitude-topic`) or `--imu-csv FILE`, with `--imu-calibration FILE`,
  `--camera-times FILE` or `--video-start-time T`, and optionally
  `--dji-srt FILE` (subtitle `rel_alt`, `--subtitle-offset S`).

Start (one of):

- `--first-pose FILE` (`R`, `C`, `agl`); heights are reported in `C`'s reference;
- `--prior FILE` (`R`, `xy`, `agl`; `--prior-tilt` uses its tilt) or
  `--xy X Y --heading DEG --agl M`;
- `--agl-range LO HI`: no prior. The orthophoto is indexed once per map and
  camera (`--index DIR`, default `OUTPUT/dop_index`), the first frame is
  retrieved and verified, and its pose fitted with RoMa v2.
  `--retrieval-strategy delayed` instead starts visual-inertial odometry and
  aligns it once two keyframe searches agree.

Other options: `--dsm FILE` with `--camera-elevation M` (or a known first
pose), `--async` (live replay at the camera rate), `--start/--end`,
`--altitude-sigma`, `--no-imu`, `--map-constraints
joint|pose|landmarks|startup`, `--seed`, `--device`, `--size`, `--quiet`.

Outputs in `--output`: `trajectory.npz` with OrthoSLAM's keys (so
`scripts/evaluation/score.py` reads it), `trajectory.csv` (causal and refined
poses, quaternions `w x y z`), `trajectory.png` (causal path on the
orthophoto), `map.ply` with `map_origin.json` (landmarks in orthophoto
colours, camera path and frusta), `timing.json` and the estimator log
`log.jsonl`.

Subcommands (`rlx-orthoslam SUBCOMMAND --help`, full list in `rlx-orthoslam
--help`): `score`, `height`, `orientation`, `runtime-summary` (evaluation);
`experiment`, `study`, `startup`, `check-geometry` (paper experiments, flights
from `configs/`); `prepare-map`, `prepare-sensors`, `assemble`, `verify`,
`multifly-prepare`, `multifly-history` (datasets); `baseline METHOD`
(baselines and their studies).

Baselines (`rlx-orthoslam baseline --help`) write OrthoSLAM's outputs
(`trajectory.npz`, `dop_matches.npz`, `aligned_cloud.npz`,
`registration.json`, `timing.json`). The geometry, registration and
optimization run in Rust; the upstream systems run as installed programs:

| Method | Runs | Rust |
|---|---|---|
| `colmap [--registration dop\|larsson\|gcp]`, `reconstruction` | `colmap` CLI (features, matching, mapper, `point_triangulator`, undistortion, PatchMatch, fusion) | model and PLY I/O, render-to-map (`dop`) and image-to-map alignment, Larsson six-point registration, DSM control points |
| `vggt`, `vidmap` | their checkouts (`scripts/baselines/vggt_slam/`, `python -m vidmap.run`) | frame export, map alignment |
| `kume` | — | gravity rectification, SIFT, local verification, sampled and final bundle adjustment |
| `mao` | VINS-Mono under ROS (`scripts/baselines/vins_mono/`) | VINS inputs and configuration; SIFT orthophoto index, geopose, pose-graph fusion |
| `orbslam3` | the C++ runner (`scripts/baselines/orbslam3/`, built against ORB-SLAM3) | config, stdin stream, IMU-propagated prior, crop search, 5-DoF map pose |
| `droid-slam`, `dpvo` | their checkouts (`scripts/baselines/odometry.py`) | frame export, two-anchor segment alignment |
| `orthotrack` | its checkout (`scripts/run_tracking.py`) | GeoTIFF inputs, keyframe export |
| `runtime resources\|compare` | `taskset`, CUDA MPS (Linux) | the timed runs and summaries |

`--engine colmap-rs` runs the SfM steps with the Rust COLMAP port
([colmap-rs](../../../colmap-rs)) instead of COLMAP: feature extraction,
exhaustive matching and the mapper, with the benchmark's settings (fixed
PINHOLE intrinsics, one camera, 8192 features). Built with
colmap-rs linked in (below) it runs in-process, through colmap-rs's library and its
plain-array `SparseModel`; otherwise `--colmap PATH` names colmap-rs's binary.
Fixed-pose triangulation, dense MVS and vocabulary-tree loop detection
(flights over 300 views) are not in colmap-rs yet and stop with a message;
they need `--engine colmap`. colmap-rs is not published yet and a path
dependency on a sibling checkout would stop every other clone from loading
the workspace, so linking it in is a local step: with `../colmap-rs` next to
this repo, uncomment the `colmap_rs` line in this crate's `Cargo.toml` and
build with `RUSTFLAGS="--cfg rlx_colmap_rs"`. On the rendered flight of `tests/baseline_registration.rs` both
engines register all 7 views (746 points, 0.055 px), within 0.23 m and 0.38°
of the flown poses after a similarity, in about 1 s (in-process: five of five
runs; binary: with `COLMAP_RS_BIN`).

In-process, `--device metal` (or another RLX GPU) runs colmap-rs's descriptor
matching on the GPU (`baselines::rlx_matcher`, colmap-rs's
`SimilarityBackend`, only indices come back). On Metal the GEMM, the
per-row top-2 and the per-column best match run as one fused kernel
(`baselines::metal_nn`, an `Op::Custom` registered through RLX's
`MetalGpuKernel` seam), so the `n x m` similarity matrix is never stored;
other devices use GEMM + top-k + argmax graphs. At the benchmark's 8192
features per view one pair takes about 8 ms on Metal (best of 10; the
unfused graph 9-11 ms, colmap-rs's CPU GEMM 60-90 ms), with nearest
neighbours identical to the CPU's (`colmap_rs_matcher_backends`).
`rlx_matching_cost_breakdown` times the pieces. `colmap_rs_stage_timings`
times extraction, matching and mapping on a 36-view survey.

## Verification

Parity tests compare against PyTorch dumps written by the scripts in
[`scripts/`](scripts); they are env-gated (see each test's header).

- **FlexGlue** (`tests/flexglue_parity.rs`): fp32 PyTorch at 256 and 640 px,
  CPU and Metal: every stage at cosine 1.0000000 (max abs error ≤ 3e-4),
  every dense correspondence within 0.5 px, identical match counts (836, 4097).
- **RoMa v2** (`tests/romav2_parity.rs`): eager fp32 PyTorch (autocast off;
  RoMa's own `bfloat16` RoPE tables and arithmetic emulated bit-exactly) at
  the `turbo` and `fast` settings: DINOv3 layers at cosine 1.0000000, the
  multi-view features at 0.999995, the DPT warp at 0.9999996, and the final
  warp within 0.026 px (max) on every cell RoMa sees as overlapping
  (overlap > 0.5). The remaining differences are `bfloat16` rounding ties.
  The `precise` setting (second pass at 1280 px, both directions) on Metal:
  forward warp max 0.18 px, backward max 0.27 px, backward overlap cosine
  1.0000000, precision cosine 0.9999936 on overlapping cells.
- **DINOv2** (`tests/dinov2_parity.rs`): the block-18 value facet at 448 px,
  worst patch-token cosine 0.9999986.
- **Media and sensors** (`tests/media.rs`, `tests/dji_bag.rs`): rectification
  and video frames identical to OpenCV's `initUndistortRectifyMap` + `remap`
  and `VideoCapture` (max difference 0, with forward and backward seeks);
  ROS1 bags written by `rosbags` (bz2 and lz4 chunks) and the calibrated
  stream identical to OrthoSLAM's `dji.sensor_stream` (bag altitude and
  subtitles).
- **Estimator** (`tests/synthetic_flight.rs`): rendered flights with exact
  orthophoto correspondences: synchronous with and without the IMU (< 0.2 m,
  < 0.2°), background matching and BA (13 background solves committed,
  worst causal error 4 cm), the prior-free delayed start with a 50°
  heading error (velocity bootstrap, two agreeing map candidates, aligned at
  frame 12, worst error afterwards 3 cm), and the worker thread with
  caller-served map requests (19 requests, worst causal error 7 cm, no
  dropped frames).
- **Evaluation and experiments**: scores identical to `evaluation.py` within
  6e-14 (causal and final streams, NaN-gapped and interpolated runs);
  orientation summaries identical; `check-geometry` gives the original's
  ranks and altitude error. Map resampling and the MultiFly UTM projection
  match the originals.
- **Baselines** (unit tests, `tests/baseline_cli.rs`,
  `tests/baseline_alignment.rs`), against the Python and OpenCV originals:
  numpy's `default_rng` draws are bit-identical (`choice`, `random`), so
  seeded RANSACs sample the same sets; SIFT keypoints (position, size,
  angle, octave) within 1e-3 px and descriptors identical to OpenCV's;
  gravity rectification identical to `warpPerspective` (homography, mask,
  pixels); Kume's local verification picks the original's similarity;
  Larsson's six-point solver recovers exact similarities and its RANSAC runs
  the original's 16 trials to the same 51 inliers; ORB-SLAM3's map pose
  equals `first_pose` to 3e-8 m and its IMU preintegration (increments,
  covariance, bias Jacobians) to 1e-12. End to end, the render-to-map
  alignment with RoMa v2 places a synthetic reconstruction (scale 2.7, yaw
  4° and 5 m off in the prior) within 0.28 m and 0.19° (Metal, 13 s); the
  VINS-Mono inputs, the OrthoTrack GeoTIFFs and the ORB-SLAM3 stdin protocol
  (against a stand-in runner) are checked on a prepared scene.
  On a rendered flight (`tests/baseline_registration.rs`: seven 320x240
  views 80 m over textured terrain, a reconstruction in a scale-2.7 frame):
  image-to-map alignment with RoMa v2 places every camera within 3 cm
  (fixed tilt) or 24 cm (free); Kume et al. with SIFT registers all seven
  views from 2 m GPS noise within 0.93 m and 0.65°, the adjusted points
  centred on the map controls (the angular and horizontal-control objective
  leaves the global tilt nearly free over gentle relief, so it stays near
  the GPS similarity's); Mao et al. fuses the VINS keyframes within 9 cm
  horizontally. Larsson et al. on the same rays fits them as well as the
  true similarity does (median ray distance 0.1443 m vs 0.1443 m) and lands
  within 0.84 m: near-nadir rays leave its tilt weakly observed.
- **Units**: Jacobians of every BA factor and of the IMU residual against
  finite differences, RANSAC solvers, window BA and marginalization, the
  bootstrap velocity of an accelerating flight, patch flow, homography
  estimation, VLAD / k-means, OpenCV-style resampling.
- **Against the original** (C++/Python OrthoSLAM at `653613b`) on a synthetic
  prepared scene (procedural orthophoto, relief ±5 m, 120 frames at
  1280x720, 200 Hz IMU, barometric altitude), Apple M4 Pro:

  | run | causal xy median | refined xy median | rotation median | R@5m,5° | s / map match | processing |
  |---|---:|---:|---:|---:|---:|---:|
  | original, known first pose (FlexGlue fp32, CPU) | 1.92 m | 1.62 m | 1.86° | 100% | 6.66 | 241 s |
  | rlx-orthoslam, known first pose, CPU | 1.49 m | 1.38 m | 1.59° | 100% | 4.49 | 179 s |
  | rlx-orthoslam, known first pose, Metal (5 runs) | 0.92–2.09 m | 0.72–1.27 m | 1.0–1.9° | 100% | 1.86 | 84 s |
  | rlx-orthoslam, known first pose + DSM, Metal | 0.10 m | 0.08 m | 0.08° | 100% | | |
  | rlx-orthoslam, `--async`, Metal | 1.36 m | 0.67 m | 1.20° | 82% causal, 100% refined | | 63% of frames dropped |
  | rlx-orthoslam, `--agl-range 40 120` (no prior), Metal | 1.23 m | 1.05 m | 1.22° | (heights relative) | | index 586 s |
  | rlx-orthoslam, `--agl-range 40 120 --retrieval-strategy delayed`, Metal (from frame 45) | 3.98 m | 3.95 m | 3.78° | (heights relative) | | 98 s |
  | rlx-orthoslam, `--video` + `--dji-bag` + `--dji-srt` (raw inputs), Metal | 1.46 m | 1.45 m | 1.50° | 100% | | |

  The estimator is not deterministic run to run (parallel floating-point
  reductions), and this scene's error (a tilt with a matching horizontal
  offset, expected over low relief) amplifies small differences; the Metal
  range is five identical runs. A surface model removes that ambiguity. In
  `--async` the blocking relocalization matches (2-4 s here) make the replay
  drop frames; the original's live mode assumes matching in about 0.1 s.
  Prior-free first pose on the same scene and height range: both index the
  same 2961 tiles (port 586 s on Metal, original 727 s on MPS) and verify the
  correct tile; the port's first pose is 0.91 m / 0.85° off, the original's
  4.37 m / 4.31° (one run each, different random draws). In the delayed run
  the velocity bootstrap found too few coplanarity equations on this scene
  (29 of the 40 required) and gave up after 4 s, as the C++ does; the map
  candidates of frames 40 and 43 agreed and the window aligned at frame 45.
  With enough free features (`tests/synthetic_flight.rs`) the bootstrap and
  alignment are centimetre-accurate.
  The 8-point orthophoto RANSAC reaches 1 m on 23/50 seeds versus 24/50 for
  the C++ solver on identical correspondences (`tests/scene_matches.rs`).

## Differences from the original

- Homography verification uses a RANSAC with local optimization instead of
  OpenCV's `USAC_MAGSAC`. The estimator's k-means, sampling and RANSAC draw
  from Rust's RNG; the baselines draw from numpy's `default_rng` (ported),
  while PyTorch and OpenCV streams (network sampling, `solvePnPRansac`) are
  not reproduced.
- The retrieval index is cached in its own format (`database.npz`).
- Networks run in f32 where the originals use `bfloat16` autocast. RLX's
  mixed-precision compile was tried: it left CPU output unchanged and
  produced NaN on Metal, so no `bfloat16` option is offered.
- Video is decoded by the `ffmpeg` executable, not OpenCV.
- Baselines: COLMAP runs as the `colmap` program (not `pycolmap`; models are
  read in COLMAP's binary or text format, the dense model is not recentred);
  Ceres (Kume) and SciPy's `least_squares` (Larsson, Mao, ORB-SLAM3 map pose,
  `fit_dop`) are replaced by Levenberg-Marquardt solvers on the same
  objectives (SciPy's bounds are not imposed, Huber where the original uses
  it); `solvePnPRansac` samples are refined from the guess instead of
  OpenCV's EPnP kernel; FLANN's approximate SIFT matching is exact nearest
  neighbour; JPEG frames are decoded to gray from RGB. The upstream systems
  and their Python and C++ glue (`scripts/baselines/`) are not reimplemented,
  and their runs were not reproduced here: COLMAP, ORB-SLAM3, ROS VINS-Mono,
  CUDA checkouts and the paper's datasets are not installed on this machine.

## License

GPL-3.0-only, like the rest of this workspace. Ported code keeps the notices of
its sources: OrthoSLAM (BSD-3-Clause, © 2026 OrthoSLAM contributors), Basalt
(BSD-3-Clause, © 2019 Vladyslav Usenko and Nikolaus Demmel), FlexGlue (MIT,
© 2026 Computer Vision and Geometry Lab), RoMa v2 (MIT, © 2025 Johan Edstedt),
DINOv2 (Apache-2.0, © Meta Platforms) and DINOv3 (DINOv3 License, © Meta
Platforms; its weights are distributed under that license).
