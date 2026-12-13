# rlx-odesa

[SperoAI/odesa-1-pro](https://huggingface.co/SperoAI/odesa-1-pro)
(`sovereignai_transcribe`) speech to text for RLX. The model is three stock
parts, and this crate only joins them:

| Part | Tensors | Runs on |
|------|---------|---------|
| Whisper-large-v3 encoder, one 30 s window at a time → `[1500, 1280]` | `model.audio_tower.*` | `rlx-whisper` encoder graph |
| Projector: 4 frames → one row, `linear_1` (5120 → 2816), erf GELU, `linear_2`, no biases | `model.embed_audio.*` | host GEMM |
| Gemma-4-26B-A4B (128 experts, top 8), tied head | `model.language_model.*` | `rlx-gemma` `GemmaGenerator` |

```bash
just fetch-odesa                      # ~52 GB bf16
just odesa --wav clip16k.wav [--device metal] [--prompt "…"]
```

Library:

```rust
let mut m = rlx_odesa::Odesa::open(dir, Device::Cpu)?;
let rows = m.audio_rows(&pcm_16k)?;              // 375 rows per 30 s window
let ids = m.prompt(&prefix_ids, rows.len() / m.config().text.hidden_size, &suffix_ids);
let text_ids = m.generate(&ids, &rows, 448)?;   // greedy, stops at an end token
```

## What the model does

- **Features.** Whisper log-mel (128 bins) of the clip zero-padded to whole
  30 s windows, computed over the whole padded clip — the `max − 8` clamp
  spans all windows — then cut into 3000-frame windows. The encoder takes
  only whole windows (no attention mask).
- **Prompt** (the checkpoint's chat template, transcription request):
  `<bos><|turn>user\n{instruction}<|audio>` + `<|audio|>` × 375·windows +
  `<audio|><turn|>\n<|turn>model\n<|channel>thought\n<channel|>`. The default
  instruction is "Transcribe the audio verbatim, outputting only spoken words
  in sequence." Splitting the prompt around the audio tokens tokenizes
  identically to the whole template.
- **Splice.** Token rows are scaled by √2816; each `<|audio|>` row is replaced
  by a projected audio row, unscaled (`masked_scatter`).
- **Attention is causal everywhere.** The text config says
  `use_bidirectional_attention: "vision"`, which only concerns image spans;
  odesa has none, so the crate clears it.
- **End tokens** come from `generation_config.json` (`1`, `<turn|>` = 106,
  `50`) as well as `config.json`.

The LM tensors are served to rlx-gemma as `model.*` with norm gains as
`w − 1` (Gemma 4 norms multiply by `w`; the rlx Gemma stages apply `1 + w`).

## Verification

`just test-odesa-parity PY [DEVICE]` builds a tiny random checkpoint from
odesa's own `config.json` (sizes shrunk, every switch kept: MoE,
`attention_k_eq_v`, global head dim, proportional partial RoPE, sliding +
full layers with a window shorter than the prompt, final softcap, 1500
encoder positions, two windows of audio) with transformers' `WhisperEncoder`,
`Gemma4TextModel` and `WhisperFeatureExtractor` —
[`scripts/odesa_reference.py`](../../scripts/odesa_reference.py), which
never imports the checkpoint's own modeling code. Checked: the log-mel, every
projected audio row (1e-5 relative), the logits after the prompt and after
each greedy token, teacher-forced (1.3e-5 on CPU, 1.2e-5 on Metal), and the
cached greedy decode (identical tokens).

Building that check surfaced four silent Gemma 4 bugs in rlx-gemma, fixed
there (see the CHANGELOG): proportional RoPE rotated the wrong dimension
pairs on full-attention layers, `gemma4_text`-only configs were read as
Gemma 1, `enable_moe_block` was ignored, and an all-full stack used the
sliding RoPE table.

## Limits

- **Not run on the real checkpoint.** Every tensor is read to f32, about
  110 GB; the packed rlx-gemma builders have no MoE layer yet.
- Only `projector_hidden_act = "gelu"`, `encoder_ffn_dim = 4 · d_model` and
  `scale_embedding = false` are wired (all three hold for the release); other
  values are refused at load.
- The release's serving pipeline (VAD, diarization, arbiters, fusion) is not
  part of the model and is not ported.
