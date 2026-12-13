# rlx-magenta-rt

[Magenta RealTime 3](https://huggingface.co/google/magenta-realtime-3) (Google
DeepMind; live accompaniment, 48 kHz stereo) on RLX: style model, codec and
generator, streamed one 40 ms frame at a time. Every network matches the
release's own code (`magenta_rt.mlx`, LiteRT for the TFLite style model).

| Part | Parity (vs the release's code, float32) |
|---|---|
| **MusicCoCa** (`musiccoca`), read from the release's `.tflite` files: SentencePiece text encoder, log-mel music encoder (16 kHz, 10 s clips), the text → audio mapper, 12-level RVQ tokenizer | text encoder 8e-7, mapper 1.8e-6 (CPU) / 3.4e-6 (Metal), log-mel 4e-8, music encoder 9e-7, tokens 7 / 7 rows equal, numpy mapper noise bit-identical |
| **SpectroStream** (`spectrostream`): STFT → conv encoder → 64-level RVQ → conv decoder → iSTFT | STFT 2.6e-7, embeddings 2.2e-4 (MLX's own GPU vs CPU: 1.6e-4), codes 480 / 480, decoder spectrum 1.2e-5, iSTFT 3.6e-7 |
| **Depthformer** (`depthformer`, 2.3 B): 10-layer encoder, 10-layer temporal decoder with cross-attention, 6-layer depth decoder over 12 RVQ levels | whole clip: encoder 2.0e-6, temporal 8.9e-7, logits 9.8e-7; **streaming** (per-frame steps, 50-frame K/V caches, one level per depth step), teacher-forced over 70 frames: temporal ≤ 2.5e-6, logits ≤ 8.1e-7 (Metal) |
| **Accompaniment** (`a2a`): per-frame conditioning (style, input audio, role, guidance tokens) and sampling (top-k 40, temperature 1.3) | sampling uses its own RNG (upstream draws from MLX's); generated audio checked with MusicCoCa below |

```bash
just fetch-magenta-rt        # musiccoca 0.96 GB, spectrostream 0.31 GB, mrt3_base 9.5 GB
# text → music (input masked), 10 s
just magenta-accompany --text "funk bass with slap" --frames 250 --out funk.wav --device metal
# accompany a track: a bass part in the given style
just magenta-accompany --input song.wav --role bass --text "warm jazz upright bass" --out bass.wav --device metal
# style tokens and cosine similarities of texts / audio
just magenta-musiccoca --text "solo piano" --wav clip.wav --mapper-seed 0
```

Library: `MusicCoCa::{embed_text, embed_audio, tokenize}`,
`SpectroStream::{embed, quantize, decode}`, `Depthformer::{stream, step}` and
`a2a::{Conditioning, accompany}`. Options of `accompany`: `--role` (one of
`bass drums other bass+drums bass+other drums+other bass+drums+other`),
`--style-wav` (audio style instead of text), `--no-mapper`, `--style-levels`
(6), `--cfg-style / --cfg-audio / --cfg-role` (3 / 1 / 2), `--temperature`,
`--top-k`, `--seed`.

**Speed and memory** (M-series, Metal, f32 weights): 120–130 ms per 40 ms
frame, so about 3× slower than real time; 17.6 GB peak RSS (the f32 weights
plus the checkpoint's mapped pages). The release runs the generator in
bfloat16 through MLX for real time.

**Generated audio, scored by MusicCoCa** (`examples/musiccoca.rs`; cosine of
the audio embedding of the output with each prompt's embedding):

| Output (10 s, Metal) | own prompt | other prompt |
|---|---|---|
| text "solo classical piano, gentle and slow" | 0.822 | 0.176 |
| text "aggressive heavy metal with distorted guitars and fast drums" | 0.630 | 0.066 |
| role `bass`, "warm jazz upright bass", over the piano clip | 0.637 | 0.156 (piano) |

## Model details that are easy to miss

- **Conditioning**: 24 tokens per frame — 12 MusicCoCa style tokens (only
  the first 6 kept by default), 8 input SpectroStream levels, role, and the
  three guidance scales binned into tokens (style and role −1 … 4 in steps
  of 0.2, audio 0 … 2 in steps of 0.1). All offset by 7 (6 = masked); the
  guidance tokens by 6. The released model is guidance-conditioned: one
  batch row per frame, no negative prompts.
- **Depthformer** blocks are `x + post_rms(f(pre_rms x))`. Attention: NeoX
  RoPE (base 10⁴) at each stream's own time index, `q/√128`, keys `t−50 … t`,
  a learned **sink scalar** per head (one extra logit, zero value). The
  temporal self-attention also multiplies its probabilities at inference by
  `1 − max(0, 0.999 − 0.9^distance)` without renormalizing
  (`DistanceAwareDropout`); leaving it out drifts the output by 10 % within
  50 frames. Logits are soft-capped at 30; output audio is scaled by 0.5.
- **MusicCoCa**: the text and music encoders cap attention logits at
  `50 · tanh(x / 50)` and use exact GELU; the mapper uses tanh GELU, caps at
  30, and its sink logit uses the *unscaled* query. The mapper's output is
  its prediction alone (`n − 1 · (n − f(n))`). Weights are read straight
  from the TFLite flatbuffers (`rlx-gemini-nano`'s reader), by the op that
  consumes them.
- **SpectroStream** convolutions are pre-activated (ELU), time-semicausal
  (left pad `max(k − s, 0)`, the rest on the right) and frequency-centered.
  Transposed convolutions run uncropped and drop `k − s` frames on the right;
  the decoder drops its first 4 STFT frames (lookahead).
- The release's `load_weights` rounds the depthformer to bfloat16; the
  reference script turns that off to compare against float32.

## Verification

Reference scripts run the release's code (`pip install
"magenta-rt[mlx] @ git+https://github.com/magenta/magenta-realtime"` into
`.venv-mrt3`); `just test-magenta-rt-parity [DEVICE]` runs all four tests:

```bash
.venv-mrt3/bin/python -I scripts/musiccoca_reference.py --resources …/resources/musiccoca --out mc.safetensors
.venv-mrt3/bin/python -I scripts/spectrostream_reference.py --weights …/resources/spectrostream --out ss.safetensors
.venv-mrt3/bin/python -I scripts/mrt3_reference.py --checkpoint …/mrt3_base.safetensors --out df.safetensors
# tests/musiccoca_reference.rs, spectrostream_reference.rs,
#       depthformer_reference.rs (whole clip), depthformer_stream.rs (per frame)
```
