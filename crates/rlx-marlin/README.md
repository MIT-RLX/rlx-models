# rlx-marlin

[Marlin](https://github.com/simeronAI/marlin) (SimeronAI,
[arXiv:2612.39723](https://arxiv.org/abs/2612.39723)) on RLX. Marlin gives a
looped language model a working memory without new parameters: the logits of a
step are projected back onto the input embeddings and written into K/V slots
that later positions attend to.

| checkpoint | what it is | runs on |
|---|---|---|
| [`Marlin-4B-Dory`](https://huggingface.co/SimeronAI/Marlin-4B-Dory) | NVIDIA Dory 2.0 4B (`dory2`), a looped hybrid | this crate |
| [`Marlin-4B`](https://huggingface.co/SimeronAI/Marlin-4B), `Marlin-9B` | stock Qwen3.5 fine-tunes | [`rlx-qwen35`](../rlx-qwen35/README.md) |

```bash
just fetch-marlin-dory                 # 8.2 GB bf16
just features=metal marlin-dory --prompt "What is 17 * 23?" --device metal

just fetch-marlin                      # Marlin-4B, Q4_K_M (2.7 GB)
just features=metal marlin "What is 17 * 23?" metal
```

```rust
use rlx_marlin::{Dory2, Marlin, SilentOptions};

let mut m = Marlin::new(Dory2::open("weights/lm/marlin-4b-dory", device)?);
let out = m.generate_silent(&prompt_ids, &SilentOptions::new(13), 256, &mut |_| true)?;
```

## Modes

- **silent** (`Marlin::generate_silent`, `--mode silent`): the prompt ends in an
  open `<think>` block. Up to `budget` (512) slots each feed back the mix of
  the top `k` (8) tokens' embeddings, weighted by their probabilities and
  rescaled to the embedding table's RMS; nothing is emitted. The block closes
  when `</think>` is the top token or the budget is spent, then the answer is
  decoded greedily. `k = 1` feeds plain tokens.
- **plain** (`Marlin::generate_greedy`, `--mode plain`, `Dory2Runner`): token by
  token, reasoning included.
- **commit** (`Marlin::generate_committed`, `--mode commit`): the paper's two
  phases. `M` (4) slots are rolled out after the prompt, then
  `[BOS, z₁…z_M, x₂…x_T]` is read from scratch and answered.

`ops` has the `marlin-kv` operations on their own: `soft_decode_topk`,
`inject_virtual_prefix`, `overwrite_register_slots`, `find_subspan_tokens`.
Not ported: `DifferentiableLoopCache` and `make_causal_4d_mask` (training
helpers for transformers models) and the training code.

The repository publishes results of the silent mode (`marlin_k8_B512_K2`) but
not the evaluation code. What its result files give away:

- A block the model closes at the first slot counts as 0 slots, and that is
  common: `mean slots = unclosed · budget / n` holds to the last digit on
  HumanEval and MBPP (budget 384) and IFEval (256). MATH-500 and GPQA use 512.
- GPQA answers are 5.0 tokens and MATH-500 answers 8.6: a bare `\boxed{…}`
  (5 and 8.67). GSM8K's 4.3 is `#### N` (4.28).
- No system prompt. The one in the authors' demo makes the model reason on
  IFEval prompts where the published run did not.

How often the first slot is `</think>`, two loops:

| prompt | here | published |
|---|---|---|
| IFEval, as is | 27 / 29 | 97.8 % |
| HumanEval, as is | 16 / 58 | 23.2 % |
| MBPP, five wordings tried | 34 / 49 to 30 / 30 | 84.8 % |

So a question without a format request is often answered with no reasoning at
all. Ask for the short form the model was tuned on ("Put your final answer
within \boxed{}.") to get the reasoning. `scripts/marlin_eval.py` builds these
prompts for the `batch` example and prints a run beside the published numbers.

## Dory 2.0

```text
52 layers = 14 input + 24 recurrent (× K loops) + 14 output
layer:  h = rms(x);  h = (1+γ(c))·h + β(c);  h += up(a(c)·down(h));  x + (1+gate(c))·mix(h)
        (γ, β, a, gate from the recurrent block on; c depends on the loop and K)
mix:    gated delta product | attention (24 heads, 8 K/V, no positions) | down(relu(up h)²)
loop t: entry = s + h_in;  x₀ = entry (t = 0) or (1+γ)·rms(entry) + β + mix·h_in
        s += exit(c)·σ(W entry)·softplus(α)·(x − s)
delta:  S ← e^g S;  three times S += k (β (v − Sᵀk))ᵀ;  read Sᵀq
```

Each loop keeps its own K/V, convolution and delta state. One graph per
`(rows, loops, cache rows)`: prompts run in padded 64-row chunks, everything
else in one-row steps, both on the same weights (stored bf16, uploaded once
where the backend can share them). The conditioning depends only on the loop,
so its heads are evaluated on the host and enter as constants.

A one-row step does the three updates against the decayed state `S₀` at once:
`d_s = β_s (v_s − S₀ᵀk_s − Σ_{r<s} (k_s·k_r) d_r)`, `S = S₀ + KᵀD`. Chunks use
`Op::GatedDeltaNet` with three virtual steps per token.

## Verification

- `just test-marlin [DEVICE]`, no downloads: NeMo Automodel's float64 Dory 2.0
  fixture (tiny, 9 layers, 1 and 3 loops) within 3e-5 absolute on CPU, Metal,
  MLX and wgpu — whole, split, token by token, with state on the device and on
  the host; the two Marlin phases against their definition; `k = 1` silent
  slots against plain decoding; the release's config and all 774 tensors.
- `just test-marlin-dory-parity PY [DEVICE]`, released weights against a
  float64 PyTorch reference
  ([`scripts/marlin_dory_reference.py`](../../scripts/marlin_dory_reference.py),
  itself equal to that fixture), 31-token prompt, worst position's relative
  error over 1, 2 and 4 loops:

  | CPU | Metal | MLX |
  |---|---|---|
  | 1.5e-5 | 1.0e-5 | 7.7e-6 |

  The top token is the same at every position.
- Marlin-4B Q4_K_M answers coherently on Metal through `rlx-qwen35`; it has no
  logit comparison against another runtime here. Marlin-9B was not run.

The benchmark scores of the model cards were not reproduced.

## Speed and memory

`cargo run -p rlx-marlin --release --features metal --example bench -- --weights … --device metal`
measures prefill and decode. On an M4 Pro whose CPU and GPU were busy with
other jobs, Metal ran 25–39 prompt tokens/s and 1–4.6 generated tokens/s at two
loops (an idle machine was not available), with an 11.5 GB peak footprint and
about 10 s to the first token. A step is one command buffer. The prompt speed
needs the 64-wide simdgroup `GatedDeltaNet` kernel in upstream `rlx-metal`
(0.2.20, unreleased); without it a chunk is slower than one-row steps.

MLX keeps a weight copy per graph, and every backend rewrites the whole K/V
cache per step, so long contexts cost more than they need to.

## Licenses

Marlin's code is under its repository's license; the Marlin-4B-Dory weights are
OpenMDW-1.1. `tests/fixtures/dory2_tiny` is converted from NVIDIA NeMo
Automodel (Apache-2.0).
