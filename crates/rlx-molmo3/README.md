# rlx-molmo3

[Molmo3](https://huggingface.co/allenai/Molmo3-8B) (AI2; 4B and 8B,
`model_type: molmo3`) on RLX — **text prompts only** for now.

```bash
just fetch-molmo3 4B                  # f32 checkpoint (4B ≈ 18 GB, 8B ≈ 33 GB)
just molmo3 --prompt "What is 17 * 23?"
```

## What runs

Molmo3's language model is Qwen3 — per-head q/k RMSNorm (`qk_norm_type:
"qwen3"`), SwiGLU, untied head — stored in OLMo's layout. `Molmo3Text::open`
serves it to `rlx_qwen3::Qwen3Generator` under Qwen3's names, the same map
transformers applies at load (`conversion_mapping["molmo3"]`):

| checkpoint (`model.transformer.…`) | Qwen3 |
|---|---|
| `wte.embedding` ‖ `wte.new_embedding` (151 936 + 128 rows) | `model.embed_tokens.weight` |
| `blocks.N.att_proj` | `q_proj` ‖ `k_proj` ‖ `v_proj`, by rows |
| `blocks.N.ff_proj` | `up_proj` ‖ `gate_proj`, by rows — **up first** |
| `attn_out`, `ff_out` | `o_proj`, `down_proj` |
| `attn_norm`, `ff_norm`, `q_norm`, `k_norm` | `input_layernorm`, `post_attention_layernorm`, `self_attn.{q,k}_norm` |
| `ln_f` | `model.norm.weight` |

Prompt: `<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n` (the
checkpoint's chat template for a text turn); replies end at `<|im_end|>`.
Only LM tensors are read, so the vision tower and grounding heads cost no
memory.

## Verification

- `just test-molmo3-parity PY` — transformers' own
  `Molmo3ForConditionalGeneration`, tiny and random, built from the release's
  `config.json` and written back in the release layout
  ([`scripts/molmo3_reference.py`](../../scripts/molmo3_reference.py)):
  logits after every prefix and on the cached decode within 4.4e-7, greedy
  reply identical.
- `tests/molmo3_8b_contract.rs` — the real Molmo3-8B config and all 733
  tensor names/shapes (from the shard headers): the text path reads exactly
  the release's 292 LM tensors.

The released weights have not been run here (f32 only: ~33 GB for 8B).

## Not wired

- **Images and video.** ViT (25 layers, 1152, patch 14 at 378², features of
  layers 24 and 18 concatenated, learned positions), a sinusoidal
  `(t, row, col)` patch embedding, the adapter (one mean query per 2×2 / 3×3
  window attending to its patches, no output projection, SwiGLU to the LM
  width) and Molmo2's multi-crop processor (≤ 8 overlapping crops + a low-res
  view, `<im_patch>` / `<im_col>` layout).
- **Pointing and segmentation** (`patch_q` / `subpatch_*` / `mask_*` heads).
