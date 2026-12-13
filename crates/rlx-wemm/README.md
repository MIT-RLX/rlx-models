# rlx-wemm

[WeMM-Embedding-Omni](https://huggingface.co/collections/tencent/wemm-embedding)
(Tencent WeChat Vision) dense checkpoints — 0.9B, 3B, 5B, 9B, `model_type:
qwen3_5` — as text embedders on RLX.

```bash
just fetch-wemm                       # 0.9B, 1.9 GB bf16
just wemm --dim 256 "How do you cook mapo tofu?" "Mapo tofu is a Sichuan dish…"
```

```rust
let mut m = rlx_wemm::Wemm::open(dir, Device::Cpu)?;
let ids = tokenizer.encode(rlx_wemm::text_prompt(instruction, text), true)?; // special tokens on
let v = m.embed_ids(ids.get_ids(), Some(256))?;   // L2-normalized, 256 wide
```

## What the model computes

- **Input.** One user turn, `<|im_start|>user\n{instruction}\n{text}<|im_end|>\n`
  (instruction and text joined by a newline, an empty one dropped), tokenized
  with special tokens on: the tokenizer's post-processor appends
  `<embedding>` (248077). There is no system turn.
- **Model.** The Qwen3.5 language model (`model.language_model.*`, read by
  `rlx_qwen35::hf::hf_text_model`), causal, text M-RoPE positions.
- **Embedding.** The final-norm hidden state at `<embedding>`, pooled as
  `embedding_inference.pooling_normalization` says: `bf16_prefix` (0.9B:
  round to bf16, keep the leading `dim` values, normalize in bf16) or
  `bf16_full_then_fp32_mrl` (normalize the full bf16 vector, then cut and
  normalize in f32). Widths: `matryoshka_dimensions` (64 … 1024 for 0.9B).
- `logit_scale` (a scalar the release ships) is not used for embeddings.

## Verification

`just test-wemm-parity PY [WEIGHTS]` runs
[`scripts/wemm_reference.py`](../../scripts/wemm_reference.py) — transformers'
own `Qwen3_5TextModel` in f32 on the release's tensors; the checkpoint's
remote code is never imported — then compares, per text: the token ids
(prompt format and `<embedding>`), the hidden row, and the pooled vector at
every width. Real 0.9B on CPU and Metal: hidden 1.7–3.1e-5 relative, pooled cosine
> 0.9999, ids identical.

## Not wired

- **Images and video.** The tower is a Qwen3.5 vision encoder
  (`model.visual.*`, which `rlx_qwen35::MmProjWeights::from_hf_visual`
  reads); `Wemm::hidden_from_embeds` already takes spliced rows with M-RoPE
  positions. Missing: the release processor's resize (`Qwen2VLImageProcessorFast`,
  `min_pixels` 64·32², `max_pixels` 8192·32² per image; video ≤ 64 frames at
  1 fps) and a check against it. pplx-decider's `vision` module has the same
  `smart_resize` and position rule and should move into rlx-qwen35 for both.
- **Audio.** Whisper-small encoder (80 mel bins, whole 30 s windows) →
  BLIP-2 Q-Former (2 BERT layers, one learned query per 0.2 s window of 10
  frames) → `audio_proj` (768 → 1024): 150 rows per 30 s. The processor
  trims to the clip's length and groups standalone audio in 5 s pieces with
  timestamp text; that layout is not reproduced yet.
- **35B-A3B** (`qwen3_5_moe`) is refused at load.
