# rlx-svreg

SVReg and Slow SVReg JEPA world models on RLX, from

> Mengye Ren, Ying Wang, Christopher Hoang, Yilun Kuang, Yann LeCun.
> *The Content–Geometry Tradeoff in World Models: When JEPA Learns Latent Maps.*
> Agentic Learning AI Lab technical report AGL-TR-2026-04, 2026.
> [doi:10.5281/zenodo.24356797](https://doi.org/10.5281/zenodo.24356797) ·
> [project page](https://agenticlearning.ai/content-geometry-tradeoff/)

A latent world model that plans needs **geometry** (latent distance tracks
progress to the goal, smooth motion gives a smooth latent path) and
**content** (task factors such as a pushed object stay readable). The paper
finds that a stop-gradient (SG) target keeps content but gives jagged latent
paths, while training *without* SG under **SVReg** gives smooth latent maps
but can drop slow, hard-to-predict factors. **Slow SVReg** keeps both.

## What is here

| Piece | Paper | Code |
|---|---|---|
| SVReg: `E_u max(0, 1 − std_t(z_t·u))²`, `u ~ Unif(S^{r−1})`, fresh slices every step | Eq. 1 | `loss::svreg` |
| Element-wise floor (SVReg on the coordinate axes) | §5.6 ablation | `loss::variance_floor` |
| Slowness `E‖b_{t+1} − b_t‖² / (2 tr Var b)` on the last channels | Eq. 2 | `loss::slowness` |
| Gated residual predictor `ẑ_{t+1} = z_t + c ⊙ f(z_{≤t}, a_{≤t})`, `c₀ = 0.1` | Eq. 3 | `model` (`pred_gate`) |
| Predictor over the last `history` frames (paper: 3) | Table 6 | `WorldModelConfig::history`, `Cem::plan_from` |
| Straightening curvature penalty | Eq. 6 | `loss::curvature` |
| VICReg variance + covariance | §5.1 | `loss::vicreg` |
| SIGReg-BN: Epps–Pulley Gaussianity on random slices after a BatchNorm MLP projector, pooled or per-frame statistics | §5.1, App. C.4 | `loss::sigreg`, `Regularizer::SigregBn` |
| Target: online (no SG), stop-gradient, or EMA target encoder | §2, §5.1 | `Target` |
| Two-stage: SG trunk, then a frozen trunk with a Linear–GELU–Linear head trained with SVReg | Table 6 | `WorldModelConfig::head`, `TrainOptions::{init, frozen}` |
| Switching objectives mid-training | App. F | `TrainOptions::init` |
| Every objective and ablation of Tables 3–4 | §3, §5 | `Objective` (fields compose) |
| Adam on the encoder, AdamW on the predictor | Table 6 | `train::optimizer`; `TrainOptions::{encoder,predictor}_optimizer` pick Adam, Muon or Lion per part |
| Readout R² (ridge, α = 1), readout AUC, jaggedness (9-step average), participation ratio, distance rank correlation, 10-NN overlap | §3, App. C.5 | `metrics` |
| Content acquired during training | Fig. 5b | `train_with` (probe callback) |
| Linear circle world (`d = 32`, `σ = 0.3`) | §4, App. B | `worlds::CircleWorld` |
| Arm + contact-driven object under limited latent size, with distractors | App. B, Fig. 7 | `worlds::ArmObjectWorld` |
| Walled mazes (U, Medium) with geodesic distance; place-cell, top-down image and first-person raycast views; CNN encoder | §5, Tables 1–2 | `maze`, `Net::Cnn` |
| CEM model-predictive control in latent space | §5.1, App. C.3 | `plan::Cem` |
| Per-method sweep and selection on a separate goal set | App. C.4 | `examples/maze.rs` |

Also: per-term loss logging (`TrainOptions::log_every`), checkpoints
(`WorldModel::save` / `load`) and parallel training runs (`par_map`).

Every objective term is a plain `rlx_tensor::Tensor` expression, so autodiff,
the optimizers and all RLX backends come for free. Whether gradients reach
the target is the one switch the paper turns: `target = z_next` (online),
`z_next.stop_gradient()` (SG) or a stop-gradient EMA copy of the encoder.

```rust
use rlx_svreg::{CircleWorld, Net, Objective, Rng, TrainOptions, WorldModelConfig, train};

let world = CircleWorld::new(0.3, 7);
let data = world.episode(1000, &mut Rng::new(1));
// λ = 10, 1 slow channel, β = 1/λ, c₀ = 0.1
let cfg = WorldModelConfig::new(32, 0, 4, Net::Linear, Net::Linear, Objective::slow_svreg(10.0, 1));
let model = train(&cfg, &[data.traj], &TrainOptions::default())?.model;
let z = model.encode(&world.episode(200, &mut Rng::new(2)).traj.obs);
```

Ablations are field edits, e.g. Table 3's "+ GR" column or a 3-frame
predictor:

```rust
let gr_only = Objective { gated_residual: Some(0.1), ..Objective::svreg(10.0) };
let cfg3 = WorldModelConfig { history: 3, ..cfg };
```

Variance control beyond the paper (`Objective::with_variance`,
`VarianceTarget { first, count, decay, weight, kind }`): `Floor`,
`Covariance`, `WindowCovariance`, `GroupCovariance` (within subjects),
`Domains` / `SplitDomains` / `MatchedDomains` (datasets; batches from
`TrainOptions::{groups, group_windows, group_cycle}`).
`WorldModelConfig::anchor` fixes the first dimensions to a linear map given as
`enc_anchor` in `TrainOptions::init` (`anchor_residual` adds it to the encoder
output, which then starts at zero); `hard_whiten` whitens the output.

## Commands

```bash
just test-svreg                        # all tests (CPU)
just test-svreg-backends               # GPU training == CPU, MLP and CNN (features=apple-silicon by default)
just svreg-circle -- --len 250,1000 --omega 0.05,0.3,1 --seeds 8
just svreg-content -- --seeds 20 --steps 4000 [--distractors 3]
just svreg-content-dynamics -- --seeds 20 --steps 8000 --every 1000 --switch 4000
just features=metal svreg-nav -- --seeds 6 --episodes 40 --device metal
just svreg-maze -- --layout medium --view place --sweep full --seeds 6 --episodes 20
just features=metal svreg-maze -- --view firstperson --sweep lr --steps 10000 --device metal --plan-device cpu
```

`svreg-maze` views: `place` (place cells that do not fire through walls),
`place-euclidean` (cells that do), `topdown` (image, CNN), `firstperson`
(raycast image, CNN). `--history 3` gives the predictor three frames.

## Verified

**Each term vs an f64 reference** (`tests/loss_terms.rs`): SVReg, element-wise
floor, VICReg, SIGReg, slowness and curvature agree with host implementations
to 1e-4 or better, and their autodiff gradients agree with central finite
differences. Slowness is scale-invariant; SIGReg is near zero for Gaussian
samples and large for a collapsed latent.

**Appendix A.5 in closed form** (`tests/equilibrium.rs`). A scalar AR(1)
mode (`φ = 0.8`, so `δ = 0.36`) trained with SVReg weight `λ` should settle
at latent std `c = λ/(λ+δ)` without SG, and stay at the floor with SG. This
checks that gradients do, and do not, flow through the target:

| | measured `c` | prediction |
|---|---|---|
| SVReg, λ = 0.5 | 0.593 | 0.581 |
| SVReg, λ = 2 | 0.853 | 0.848 |
| SG + SVReg, λ = 0.5 | 1.062 | ≥ 1 |

**Protocols** (`tests/protocols.rs`):
- The EMA target at momentum 0 matches plain SG step for step; at momentum 1
  the run diverges from SG.
- Frozen parameters do not move, and warm starts are used.
- Checkpoints round-trip exactly.
- The four logged loss terms sum to the loss.
- The history predictor, its training loss and CEM with history match host
  computations.
- The mazes are connected, agents never enter walls, exploration covers the
  free space, wall-aware place cells do not fire through walls, and scripted
  routes follow the shortest path.
- Parallel training runs equal sequential ones.

**Backends** (`tests/backends.rs`): training on Metal and MLX follows CPU to
a relative loss gap below 4e-7 and encoder outputs below 1.1e-6, for an MLP
model (100 steps) and a CNN encoder on first-person maze images (30 steps).

## Results

One machine (Apple Silicon). These are this port's numbers on its own
worlds, not the paper's visual-control results. Mean ± s.d. over seeds
throughout.

### Circle, §4 / Fig. 3

`just svreg-circle -- --seeds 8`: held-out probe R², 8 seeds as in the
paper, latent 4, λ = 10; the readout ceiling from raw observations is
about 0.84.

| T | ω | SG | SG + SVReg | SVReg | Slow SVReg c₀=0.1 | Slow SVReg c₀=1 |
|---|---|---|---|---|---|---|
| 250 | 0.05 | 0.614±0.252 | 0.820±0.008 | 0.815±0.008 | 0.816±0.009 | 0.816±0.008 |
| 250 | 0.3 | 0.712±0.252 | 0.819±0.010 | 0.813±0.009 | 0.815±0.008 | 0.815±0.007 |
| 250 | 1 | 0.688±0.243 | 0.820±0.011 | 0.814±0.009 | 0.814±0.009 | 0.814±0.008 |
| 1000 | 0.05 | 0.700±0.277 | 0.837±0.007 | 0.825±0.031 | 0.837±0.007 | 0.838±0.007 |
| 1000 | 0.3 | 0.736±0.268 | 0.839±0.005 | 0.840±0.005 | 0.839±0.005 | 0.840±0.005 |
| 1000 | 1 | 0.765±0.197 | 0.843±0.006 | 0.844±0.006 | 0.844±0.006 | 0.844±0.006 |

Every objective with a variance floor stays within 0.03 of the ceiling,
with a seed-to-seed s.d. of at most 0.03. SG is the one that fails: some
seeds read the circle and some do not (s.d. 0.20–0.28 in every cell). SG
also does better on the longer trajectory, as the paper's finite-data
argument predicts. Unlike Fig. 3, SG's failure here does not concentrate
at fast frequencies, and it does not reach the paper's negative R².
Slow SVReg at `c₀ = 0.1` keeps the fastest signal (ω = 1), where the paper
loses it at T = 250.

### Arm + object, App. B / Fig. 7

`just svreg-content -- --seeds 20`: 20 runs as in the paper, latent 3,
λ = 0.3, 4,000 steps; "kept" means held-out object R² ≥ 0.7.

| objective | object kept | object R² | arm ρ |
|---|---|---|---|
| SG | 3/20 | 0.488±0.164 | 0.176±0.094 |
| SG + SVReg | 5/20 | 0.598±0.137 | 0.308±0.149 |
| SVReg | 0/20 | 0.368±0.161 | 0.419±0.187 |
| Slow SVReg β=3 | 9/20 | 0.677±0.112 | 0.658±0.080 |
| Slow SVReg β=30 | 9/20 | 0.681±0.116 | 0.681±0.091 |
| Slow SVReg β=3, c₀=0.01 | 9/20 | 0.682±0.116 | 0.647±0.086 |

SVReg never keeps the object and SG has the worst arm geometry. Slow SVReg
keeps the object most often (9/20) and also has the best arm geometry, with
the smallest spread on both. The paper has SVReg dropping the object in
about half its runs; ours drops it in all of them. The paper does not give
the arm step, contact radius or noise. Ours (step 0.2, radius 0.3, σ = 0.1,
20k-frame trajectory) give about 90 contacts per trajectory; at step 0.1
the object moved only 6 times in 5k frames, too few to learn.

**With distractors** (`--distractors 3` / `6`): independent 2-D AR(1)
processes no action controls, added to the observation.

| objective | kept, 3 distractors | kept, 6 | object R², 3 / 6 | arm ρ, 3 / 6 |
|---|---|---|---|---|
| SG | 2/20 | 1/20 | 0.428 / 0.430 | 0.262 / 0.260 |
| SG (EMA 0.99) | 1/20 | 1/20 | 0.374 / 0.348 | 0.268 / 0.217 |
| SG + SVReg | 3/20 | 5/20 | 0.520 / 0.538 | 0.306 / 0.264 |
| SVReg | 0/20 | 0/20 | 0.288 / 0.274 | 0.447 / 0.437 |
| Slow SVReg β=3 | 8/20 | 8/20 | 0.681 / 0.646 | 0.680 / 0.649 |
| Slow SVReg β=30 | 7/20 | 8/20 | 0.672 / 0.645 | 0.701 / 0.659 |
| Slow SVReg β=3, c₀=0.01 | 8/20 | 7/20 | 0.672 / 0.632 | 0.687 / 0.656 |

Slow SVReg's advantage survives the distractors, on content and on arm
geometry. The EMA target does not help SG. The example also prints a
contact AUC; it is about 0.5 for every method, so it measures nothing here:
"arm near object" is a distance threshold, which a linear readout cannot
express. (The paper's gripper–cube contact is a visible state.)

### Content over training and switching objectives, §5.5 / Fig. 5b / App. F

`just svreg-content-dynamics -- --seeds 20 --steps 8000 --every 1000
--switch 4000`: object readout R² during training, mean over 20 seeds.

| step | 0 | 1000 | 2000 | 3000 | 4000 | 6000 | 8000 |
|---|---|---|---|---|---|---|---|
| SG | 0.549 | 0.316 | 0.384 | 0.440 | 0.488 | 0.499 | 0.515 |
| SVReg | 0.549 | 0.141 | 0.232 | 0.301 | 0.368 | 0.393 | 0.396 |
| Slow SVReg β=30 | 0.549 | 0.776 | 0.735 | 0.694 | 0.681 | 0.671 | 0.668 |

Content is decided early, as the paper says. The random encoder reads part
of the object (0.55). In the first few hundred steps SG and SVReg discard
most of it (0.30 and 0.12 at step 500) and win some back slowly, while
Slow SVReg climbs to 0.81 and stays highest throughout. Unlike the paper,
the initial readout does not predict which SVReg runs end low: the Spearman
correlation between step-0 and final R² is −0.19 (SG −0.06, Slow SVReg 0.02).

Switching after 4,000 SG steps:

| run (8,000 steps) | object kept | object R² | arm ρ |
|---|---|---|---|
| SG | 4/20 | 0.515±0.182 | 0.231±0.132 |
| SVReg | 0/20 | 0.396±0.143 | 0.422±0.190 |
| SG → SVReg | 0/20 | 0.420±0.135 | 0.447±0.173 |

The switched run gains SVReg's arm geometry but loses most of the object
SG had: it ends barely above SVReg alone. This does not reproduce App. F,
where content acquired under SG survives the switch. In this world SG only
partly learns the object (0.49 at the switch; 4/20 runs ever pass 0.7), so
the test asks whether SVReg keeps partial content, and it mostly does not.
Switching after 1,000 steps gives the same picture (0/20 kept, R² 0.386).

### Point navigation in an open box

`just features=metal svreg-nav -- --seeds 6 --episodes 40 --device metal`:
6 training seeds on one dataset, the same 40 start/goal pairs for every
model; MLP encoder and predictor, latent 16, λ = 10; start-to-goal distance
> 1, success within 0.1 in 60 steps; "jag" is the jaggedness of a straight
scripted route. Trained on Metal, which matches CPU training to 4e-7. Every
method runs at one untuned setting.

| objective | success % | pos R² | dist ρ | jag | eff dim |
|---|---|---|---|---|---|
| SG | 45.4±9.3 | 0.881±0.026 | 0.513±0.089 | 1.35±0.05 | 5.0±0.6 |
| SG + straightening | 23.8±7.7 | 0.802±0.031 | 0.272±0.024 | 1.12±0.02 | 2.9±0.3 |
| SG + SVReg | 72.1±9.3 | 0.941±0.013 | 0.641±0.040 | 1.14±0.01 | 3.3±0.2 |
| VICReg | 43.8±10.0 | 0.951±0.006 | 0.498±0.017 | 1.21±0.02 | 6.3±0.2 |
| SVReg | 72.5±9.1 | 0.942±0.006 | 0.667±0.028 | 1.13±0.01 | 3.6±0.2 |
| Slow SVReg | 74.6±5.8 | 0.956±0.004 | 0.658±0.013 | 1.13±0.01 | 4.2±0.1 |

The three objectives with a sliced floor plan alike (72–75%, within one
s.d.); Slow SVReg is the most consistent and reads position best. SG has
the most jagged route (1.35). An open box cannot test whether latent
distance follows walls; the mazes below do.

### Walled mazes, Tables 1–2

`just svreg-maze -- --layout medium --view place --sweep full --seeds 6
--episodes 20`. Point agent in the 8×8 Medium maze, 20k-frame exploration
trajectory (actions held 10 frames), 64 place cells that **do not fire
through walls** (response falls off with shortest-path distance), MLP
encoder and predictor, latent 16, 3,000 steps.

Selection follows App. C.4: each method's grid (encoder learning rate
{1e-4, 5e-4, 1e-3} × its weights) is trained on 2 selection seeds and
scored by planning success on a separate goal set; ties go to the lower
learning rate, then the smaller weight. The selected setting is retrained
on 6 fresh seeds and scored on fresh goals. Easy goals are 1–2.5 cells away
along the maze, hard goals at least 3; success is reaching within 0.4
cells in 100 steps (CEM: 128 samples, 16 elites, 8 iterations, horizon 5
easy / 10 hard). Geodesic ρ is the Spearman correlation of latent distance
with shortest-path distance over held-out frame pairs; local ρ the same for
pairs at most one cell apart; jaggedness is averaged over five scripted
shortest routes.

| method | selected | easy % | hard % | geodesic ρ | local ρ | jag | eff dim |
|---|---|---|---|---|---|---|---|
| SG | lr 5e-4 | 53.3±13.1 | 4.2±5.3 | 0.518±0.039 | 0.839±0.054 | 1.68±0.03 | 5.1±0.5 |
| SG (EMA 0.99) | lr 1e-4 | 71.7±14.0 | 1.7±2.4 | 0.461±0.044 | 0.829±0.030 | 1.73±0.02 | 5.8±0.5 |
| SG + straightening | lr 1e-3, w 0.01 | 50.0±17.6 | 2.5±3.8 | 0.478±0.113 | 0.786±0.069 | 1.60±0.05 | 3.6±1.3 |
| SG + SVReg | lr 5e-4, λ 100 | 56.7±8.5 | 2.5±3.8 | 0.519±0.026 | 0.685±0.018 | 1.47±0.02 | 3.2±0.1 |
| VICReg | lr 5e-4, w 1 | 65.0±11.5 | 6.7±4.7 | 0.724±0.032 | 0.791±0.056 | 1.52±0.02 | 3.5±0.5 |
| SIGReg-BN | lr 1e-3, w 30 per-frame | 53.3±7.5 | 1.7±2.4 | 0.283±0.053 | 0.915±0.008 | 2.24±0.04 | 9.2±0.5 |
| Two-stage | lr 1e-3, head λ 10 | 75.0±9.1 | 12.5±4.8 | 0.744±0.061 | 0.822±0.046 | 1.52±0.03 | 3.7±0.3 |
| SVReg | lr 1e-3, λ 10 | 80.0±8.7 | **22.5±6.3** | 0.855±0.019 | 0.793±0.062 | 1.46±0.01 | 3.5±0.2 |
| Slow SVReg | lr 1e-3, λ 1 | **86.7±3.7** | 19.2±6.7 | **0.880±0.003** | 0.812±0.003 | **1.34±0.02** | 2.8±0.1 |

The two no-SG sliced objectives lead on both columns of planning and on
geometry: their latent distances follow the maze (geodesic ρ 0.86–0.88,
against 0.46–0.52 for the SG variants), and Slow SVReg has the smoothest
routes and the smallest seed-to-seed spread. Two-stage, an SVReg head on a
frozen SG trunk, recovers part of the gap. All of this matches the
direction of Table 1. Hard goals stay hard for everyone (≤ 22.5%) in this
maze: they need long detours within a 100-step budget.

On the smaller U-maze at default settings (2 seeds, 10 goals each),
SVReg and Slow SVReg reach every hard goal (100%, geodesic ρ 0.98) while
SG reaches none (geodesic ρ 0.38).

**Wall-blind place cells** (`--view place-euclidean`, same protocol and
selection): the cells respond to straight-line distance, so positions on
either side of a wall look alike.

| method | selected | easy % | hard % | geodesic ρ | local ρ | jag | eff dim |
|---|---|---|---|---|---|---|---|
| SG | lr 5e-4 | 63.3±10.3 | 0.8±1.9 | 0.426±0.104 | 0.710±0.022 | 1.48±0.02 | 5.0±0.6 |
| SG (EMA 0.99) | lr 1e-4 | 70.0±5.8 | 0.8±1.9 | 0.424±0.046 | 0.715±0.022 | 1.53±0.02 | 5.9±0.6 |
| SG + straightening | lr 1e-4, w 0.01 | 75.0±4.1 | 5.8±6.7 | 0.311±0.018 | 0.711±0.016 | 1.43±0.02 | 4.8±0.3 |
| SG + SVReg | lr 1e-3, λ 10 | 68.3±7.5 | 3.3±3.7 | 0.530±0.022 | 0.656±0.034 | 1.35±0.01 | 3.3±0.3 |
| VICReg | lr 5e-4, w 1 | 66.7±5.5 | 3.3±3.7 | 0.516±0.042 | 0.666±0.042 | 1.35±0.02 | 4.6±0.6 |
| SIGReg-BN | lr 1e-4, w 3 per-frame | 33.3±11.8 | 2.5±2.5 | 0.221±0.041 | 0.749±0.021 | 2.60±0.12 | 7.9±0.3 |
| Two-stage | lr 1e-3, head λ 10 | 60.8±10.2 | 4.2±3.4 | 0.482±0.066 | 0.657±0.073 | 1.38±0.04 | 3.8±0.3 |
| SVReg | lr 5e-4, λ 1 | 60.8±8.4 | 8.3±3.7 | 0.558±0.047 | 0.483±0.043 | **1.24±0.01** | 2.3±0.1 |
| Slow SVReg | lr 5e-4, λ 10 | **79.2±7.9** | **15.0±4.1** | **0.581±0.010** | 0.653±0.010 | 1.29±0.00 | 4.3±0.1 |

Most of the maze-shaped geometry comes from the observations: with
wall-blind cells, SVReg and Slow SVReg fall from geodesic ρ 0.86–0.88 to
0.56–0.58 and SVReg's hard-goal success from 22.5% to 8.3%. The ordering
holds, though. The no-SG sliced objectives still have the smoothest routes
and the highest geodesic ρ, and Slow SVReg still plans best (79.2% easy,
15.0% hard), losing least when the walls disappear from the observation.

The latent is laid out by distance along the corridors, so a linear
readout of straight-line `(x, y)` fits it poorly (held-out R² below zero
for SVReg and Slow SVReg); this is a property of the map, not lost
content.

**First-person view** (`just features=metal svreg-maze -- --view
firstperson --sweep lr --sel-seeds 1 --steps 10000 --device metal
--plan-device cpu`): a unicycle agent sees a 3×16×32 raycast of the
corridor ahead (one colour per wall cell) through a CNN encoder; learning
rate selected on one seed, 6 evaluation seeds, trained on Metal.

| method | selected | easy % | hard % | geodesic ρ | local ρ | jag | eff dim |
|---|---|---|---|---|---|---|---|
| SG | lr 1e-4 | 10.0±5.8 | 0.0±0.0 | 0.088±0.083 | 0.025±0.036 | 3.25±0.18 | 6.7±0.8 |
| SG (EMA 0.99) | lr 1e-4 | 5.0±2.9 | 0.0±0.0 | 0.113±0.074 | 0.033±0.064 | 3.27±0.09 | 6.8±0.7 |
| SG + straightening | lr 5e-4, w 1 | 10.8±3.4 | 0.8±1.9 | 0.173±0.016 | 0.064±0.029 | 2.61±0.26 | 1.5±0.3 |
| SG + SVReg | lr 1e-4, λ 10 | 10.0±6.5 | 0.8±1.9 | 0.232±0.051 | 0.047±0.011 | 2.71±0.14 | 1.7±0.3 |
| VICReg | lr 1e-4, w 1 | 10.8±4.5 | 0.8±1.9 | 0.215±0.011 | 0.049±0.017 | 2.77±0.15 | 1.2±0.3 |
| SIGReg-BN | lr 1e-4, w 3 | 15.8±4.5 | 0.0±0.0 | −0.062±0.011 | 0.102±0.025 | 6.91±0.19 | 13.0±0.6 |
| Two-stage | lr 1e-3, head λ 10 | 8.3±6.9 | 0.8±1.9 | 0.190±0.026 | 0.053±0.012 | 2.82±0.28 | 1.6±0.4 |
| SVReg | lr 1e-4, λ 10 | 12.5±6.9 | 1.7±2.4 | 0.266±0.007 | 0.066±0.007 | 2.70±0.03 | 2.1±0.1 |
| Slow SVReg | lr 1e-4, λ 10 | 10.8±3.4 | 0.8±1.9 | **0.280±0.008** | 0.052±0.004 | 2.64±0.05 | 2.8±0.3 |

This does not reproduce Table 2: every method fails to plan (≤ 16% easy,
≤ 2% hard). The geometry ordering is the paper's — SVReg and Slow SVReg
have the highest geodesic ρ with the smallest spread, SG and its EMA
variant the lowest — but no latent here is a usable map. The encoder sees
one frame, which from inside a corridor mostly shows heading, and a
3-frame predictor (`--history 3`) did not change this in a U-maze check
(geodesic ρ ≤ 0.2 for every method, one seed). The paper's ResNet and ViT
with far more training are the likely difference; this was not tested.

## Differences from the paper

- **Networks.** The paper uses a ResNet encoder and a block-causal ViT
  predictor with a 3-frame history on images. Here the encoder is linear,
  a one-hidden-layer MLP or a three-layer strided CNN, and the predictor a
  linear map or MLP. The predictor history defaults to 1 frame;
  `history: 3` gives the paper's setting.
- **Worlds.** The visual tasks (PointMaze, Reacher, OGBench-Cube, PushT,
  Wanderland) need their simulators and are not included. The mazes are
  this crate's own layouts, sized like the paper's U-maze (5×5) and Medium
  (8×8). Place cells stand in for top-down renders; first-person views are
  a raycast with one colour per wall cell.
- **Goals.** Easy and hard maze goals are defined by shortest-path distance
  (1–2.5 and ≥ 3 cells) rather than by steps along an exploration
  rollout. Selection scores planning on a mixed goal set (≥ 1 cell).
- **SG target.** `Target::StopGradient` uses the online encoder behind a
  stop-gradient (SimSiam-style); `Target::Ema` is the EMA target encoder.
- **SIGReg scale.** The Epps–Pulley statistic is not multiplied by the
  sample count (17-point trapezoid on `t ∈ [0, 3]`); its weight is swept.
- **Slice count.** The paper does not give the number of random directions;
  `DEFAULT_DIRECTIONS = 64`.
- **CEM cost.** `Σ_t (t+1)‖ẑ_t − z_goal‖²`. The paper weights later steps
  more; the exact weights are not legible in the text we read.
- **Std guard.** Every std is `sqrt(var + 1e-4)`, so the gradient stays
  finite at a collapsed direction.
