# rlx-autohebb

**AutoHebb** on RLX. These are self-modifying feedforward networks that learn inside an episode through a neuromodulated 3-factor Hebbian rule, with no gradient descent at that stage. Gradient descent appears only in the outer meta-learning loop, which finds the fixed weights that make the rule work.

Paper: Levine, van Dijk & Kay, *AutoHebb: Self-Modifying Neural Networks that Zero-Shot Infer and Continually Learn*, [arXiv:2610.40757](https://arxiv.org/abs/2610.40757).

Unpublished workspace crate (`publish = false`).

## Model

Per trial, for a batch of `B` episodes ([`graph.rs`](src/graph.rs)), with `L` plastic hidden layers and `h_0 = x`:

```text
h_l = tanh(h_{l-1}·W_l + b_l + (A_l ⊙ P_l)·h_{l-1})   # plastic hidden layers
z   = h_L·Wo + bo + (Ao ⊙ Po)·h_L                     # plastic readout (logit)
φ   = 1 if sign(z) matches the target else 0          # external feedback
m   = tanh(tanh([h_L, φ]·Wc1 + bc1)·Wc2 + bc2)        # control network
P_l ← P_l + η_l·m·h_l·h_{l-1}ᵀ                        # 3-factor Hebbian rule
Po  ← Po + ηo·m·sign(z)·h_Lᵀ                          # sign(z) = the response
```

- **Fixed (meta-learned):** `W, b, A`, the readout, the control network, and `η`. As in the paper, `λ = 1`; `decay: true` meta-learns `λ = σ(λ_raw)` instead.
- **Plastic:** `P_l` and `Po`. All start at zero in every episode and change only through the rule above.
- **AH-1NM:** one neuromodulator drives every plastic layer. **AH-2NM:** one neuromodulator for the hidden layers and one for the readout.
- **Updates run on training trials only.** Test trials see the plastic weights frozen at the end of training, which is the paper's zero-shot protocol.
- **Feedback carries no gradient.** It passes through `sign`, so it acts as a reward signal rather than a target.

Meta-training ([`train.rs`](src/train.rs)) follows the paper's App. E:
- Training-phase lengths are sampled from {20, 40, 60, 80, 100}, with one compiled gradient graph per length.
- 32 episodes per step, test pairs 75% non-adjacent.
- Adam with eps 1e-6 (lr 1e-3 here), gradients clipped elementwise to [−2, 2].

## Task

Transitive inference ([`task.rs`](src/task.rs)), in the paper's setting:
- 8 items, each a random ±1 vector of length 100, drawn fresh every episode.
- Training trials are adjacent pairs. Each of the 2(N−1) adjacent trial types (each pair in both left/right orders) is shown once in random order, then random adjacent trials fill the rest (App. C.1).
- 10 test trials.

Evaluation uses **critical** pairs: non-adjacent pairs that exclude the first and last items.

**Coverage matters.** With 20 *independent* random trials, some link is often never shown, and even a Bayes-optimal learner tops out at 0.934. `TrainSchedule::Random` keeps that variant.

## Results

Hidden=100 with one plastic hidden layer, 1500 outer steps on CPU, one seed per variant (the paper averages 6 runs). Accuracy is on critical pairs, 32 batches × 32 episodes per length:

| Training trials | 20 | 40 | 60 | 80 | 100 | **mean** | paper |
|---|---|---|---|---|---|---|---|
| AH-2NM | 0.946 | 0.988 | 0.998 | 0.999 | 1.000 | **0.986** | 0.986 |
| AH-1NM | 0.774 | 0.906 | 0.951 | 0.961 | 0.967 | **0.912** | 0.904 |

The paper doesn't state its evaluation length, so the mean over its 20–100 meta-training lengths is the comparable number.

For reference, idealized error-driven scalar-rank rules (perceptron, passive-aggressive) reach only about 0.74 at 20 trials and need about 100 trials to reach 0.99. AH-2NM's 0.946 at 20 trials is well above that.

### Differences from the paper

- **Readout post-synaptic factor.** It is the binary response `sign(z)`. The graded logit (`ReadoutPost::Logit`, the paper's minimal network) stayed at chance in this setup. Updates vanish near the decision boundary, which is exactly where errors happen.
- **Network size.** One hidden layer of 100 units rather than the paper's 3 × 200. `layers` and `hidden` are configurable.
- **Unrolled episodes.** Episodes are unrolled into plain graph ops rather than an `Op::Scan`. Test trials then simply have no update nodes, and the gradient takes the well-covered elementwise/matmul VJP path.

## Run

```sh
cargo run --release -p rlx-autohebb --example meta_train_ti -- steps=1500 nm=2 save=/tmp/ah2.bin
# options: steps nm hidden layers ctrl decay post=response|logit lr batch clip seed lengths=20,40,... eval_every save
cargo test -p rlx-autohebb
```

Two tests:
- [`tests/grad_check.rs`](tests/grad_check.rs) checks the autodiff gradient through the unrolled Hebbian updates against central differences of the episode loss, for every fixed tensor (2 plastic layers, learned decay, both neuromodulators).
- [`tests/meta_learning.rs`](tests/meta_learning.rs) meta-trains a reduced setting for 200 steps and requires critical-pair accuracy above 0.8. It reaches 0.981 in about 9 s in release.
