# rlx-flung

[FLUNG](https://huggingface.co/black-forest-labs/flung-8b) (Black Forest Labs,
`model_type: flung`): a flow-map text diffusion model — a FLUX-style DiT that
denoises normalized token embeddings, decoded semi-autoregressively in
128-token blocks.

```bash
just fetch-flung                      # 18 GB bf16
just features=metal flung --prompt "What is 17 * 23?" --device metal
```

## Model

```text
x = self_cond_proj([x_t ‖ hint])                       embedding space (3584)
c = time_mlp(sin t) + ref_time_mlp(sin t_ref)·[t ≠ 0]   per row
34 × block:  shift, scale, gate = mod(silu c)
             h += gate · proj(attn(rope(rms q), rope(rms k), v))   on (1+scale)·LN(h)+shift
             h += gate₂ · W₂(silu a · b)                           (a, b) = W₁(…), width 9600
logits = head(LN(LN h)),   flow velocity r = W_r(LN h)
```

RoPE pairs adjacent dims (FLUX `EmbedND`, `RopeStyle::GptJ`). Attention is
unmasked over the cached clean past plus the current block.

## Sampler

`Flung::generate` follows the release's `generation_flung.py`:

- the prompt sits on the 128-token block grid (left offset `-len % 128`) and is
  cached chunk by chunk as clean tokens (`t = 0`, self-conditioned on
  themselves);
- each reply block starts from Gaussian noise; over `t = 1 → 0.01` (linear,
  `steps` levels): SDE backtrack with fresh noise (γ = 5), one flow-map forward
  to `t_next`, clean estimate `x̂₀ = E[embedding]` under
  `softmax(top_p(logits / T))`, re-noise to `t_next`; the argmax is committed
  at the last step or once unchanged for `stable_stop` steps;
- decoding stops after the block holding `<|im_end|>`.

Defaults: 64 steps, stable-stop 4, T 0.3, top-p 0.9. Gaussian draws come from
a `Noise` source (`SeededNoise` by default — not torch's generator, so the
same seed gives different text than the release).

Graphs: one per past-capacity bucket (0, then powers of two from 128), 128
query rows, past K/V as fixed-size inputs behind an additive key mask; a
"commit" variant also returns the block's K/V. Weights stay bf16 on the
device (`RLX_WEIGHT_STORAGE` overrides).

## Verification

- `just test-flung-parity PY` — [`scripts/flung_reference.py`](../../scripts/flung_reference.py),
  a torch transcription of the release's modeling and sampling code (read,
  never run) on a tiny random model: one denoiser forward after a cached past
  within 3e-7 (logits, flow velocity, K/V); a whole generation — prefill on
  the block grid, two reply blocks — token-identical when replaying the
  reference's Gaussian draws. The Euler branch is unreachable with the
  release's fixed `t_min = 0.01 > eps_min = 0.001` and is untested.
- `tests/flung_8b_contract.rs` — the real config and all 287 tensors: read
  exactly, shapes as the config implies.
- Real flung-8b on Metal (M-series, bf16 weights): "What is 17 * 23?" →
  "17 * 23 = 391"; one 128-token block in 203 s, 14.7 GB peak RSS.
