# rlx-zaya

[ZAYA](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion) (Zyphra,
`model_type: zaya`) on RLX: ZAYA1-8B and ZAYA1.5-8B-Diffusion, decoded
autoregressively. The release states its self-speculative diffusion modes
sample the same distribution as autoregressive decoding — the draft heads
(`diffusion_*`, 0.67 B) only make it faster — so they are not read.

```bash
just fetch-zaya                       # 19 GB bf16 (draft heads skipped)
just zaya --prompt "Write a prime check in Python." [--think]
```

## Layer

```text
x̂ = rms(x)
q, k = W_q x̂, W_k x̂
CCA:   c = grouped_conv(depthwise_conv(pad₂([q ‖ k])))      causal, kernels 2 and 2
       q_res = (q + repeat_kv k)/2,  k_res = mean of q_res over each KV group
       query = c_q + q_res,  key = c_k + k_res
       value = [W_vc x̂_t ‖ W_vd x̂_{t−1}]                   second half from the previous token
query, key → √d · ℓ₂-normalized per head;  key · temp[kv head];  RoPE on the first half (NeoX)
x = (W_o attn + b_h)·s_h + (x + b_r)·s_r                    residual scaling
router: r = W_down rms(x) (+ r_prev · s from layer 1 on) → rms → gelu fc1 → gelu fc2 → 17 classes
        top-1 of softmax + balancing bias; class 16 = skip (weight 0); weight = its softmax prob
x = (p · expert(rms x) + b_h)·s_h + (x + b_r)·s_r            experts: SwiGLU, GroupedMatMul
```

Graphs: one per `(rows, past capacity)`. A prompt runs at its own length;
each generated token is a one-row step. The cached K/V are fixed-size inputs
behind an additive key mask; every step returns its K/V rows, the last two raw
`qk` rows (the convolution state) and the last delayed value.

## Verification

- `just test-zaya-parity PY [DEVICE]` — transformers' own
  `ZayaForCausalLM`, tiny and random, built from the release config, with the
  identity/zero-initialized parameters (key temperature, residual and router
  scales, balancing biases) randomized
  ([`scripts/zaya_reference.py`](../../scripts/zaya_reference.py)): logits at
  every position within 2.8e-7 on CPU and 1.8e-7 on Metal, the same after a
  5-token prompt and one-token steps, greedy continuation identical.
- `tests/zaya1_5_contract.rs` — the real config and all 1286 tensors (42 shard
  headers): every tensor but the three draft-head ones is read, shapes as the
  config implies.

Not run on the released weights: the expert banks are widened to f32
(~35 GB with the rest).

Note for graph writers: a `Compare` result is Bool; the CPU backend reads a
Bool operand of an f32 `Mul`/`Sub` as f32 bits (1 → a denormal) without
complaint, while Metal converts. The router `cast`s its one-hot and skip
masks to f32 first.
