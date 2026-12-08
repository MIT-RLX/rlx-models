# rlx-cohere-asr

Cohere Transcribe 2 (`model_type: cohere_asr_v2`) on RLX —
[`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano),
a 450M-parameter speech recognizer for 14 languages (ar de el en es fr it ja ko
nl pl pt vi zh) with language detection and verbatim / clean transcripts.

```sh
just fetch-cohere-asr                      # 0.9 GB (bf16 safetensors + tokenizers + test clips)
just cohere-asr --wav clip.wav             # language detected
just cohere-asr --wav clip.wav --language de --mode clean
just features=metal cohere-asr --wav clip.wav --device metal
```

```rust
use rlx_cohere_asr::{CohereAsr, TranscribeOptions};

let mut model = CohereAsr::open("weights/asr/cohere-transcribe-2.0-nano", rlx_runtime::Device::Cpu)?;
let text = model.transcribe(&pcm_16k, &TranscribeOptions {
    language: Some("en".into()),
    ..Default::default()
})?;
```

Lower level: `encode` → `Encoded` (encoder output, cross-attention K / V, the
two blocks the timestamp heads read), `generate(&enc, &prompt_ids, max_length)`
(greedy, KV-cached), `alignment_logits(&enc)` (word timestamp CTC logits per
80 ms frame and word-start / word-end logits per 10 ms spectrogram frame).

## Architecture

```text
16 kHz PCM ─► pre-emphasis 0.97 ─► STFT (512, hop 160, symmetric Hann 400) ─► 128 Slaney mels
  ─► ln(x + 2⁻²⁴) ─► per-bin mean / std over the clip's frames                  (host)
  ─► Conv2d k3 s2 ─► SiLU ─► 2 × [depthwise Conv2d k3 s2 ─► pointwise ─► SiLU] ─► linear 4096→768
  ─► 24 × Conformer: ½ SwiGLU ─► MHSA (per-head QK RMSNorm, RoPE) ─► conv module
     (GLU, depthwise k9, BatchNorm, SiLU) ─► ½ SwiGLU, all pre-RMSNorm ─► RMSNorm
  ─► bridge 768→1024 ─► 4 × decoder [RoPE GQA self-attn (8 q / 4 kv heads, QK norm)
     ─► cross-attn (QK norm) ─► SwiGLU] ─► RMSNorm ─► tied LM head (16384)
```

- The decoder prompt is `▁ <|startofcontext|> <|startoftranscript|> <|pnc|>
  <|verbatim or clean|> <|language or unklang|>`; `<|unklang|>` lets the model
  detect the language.
- Audio over 35 s is split into chunks of at most 35 s, each ending at the
  quietest 0.1 s window of its last 5 s, as the feature extractor does; chunk
  texts are joined with a space, without one for Chinese and Japanese.
- Encoder graphs are compiled per mel-frame bucket (5 / 10 / 20 / 35 s) with
  the padding masked exactly as transformers masks a padded batch row; graphs
  share weight pages. The cross-attention K / V of all decoder layers come out
  of the encoder graph and are bound to the single decode-step graph as
  parameters once per utterance.
- The checkpoint keeps NeMo's tensor names (`encoder.pre_encode.*`,
  `transf_decoder._decoder.*`, `aux_ctc.*`); transformers renames them on load,
  this crate reads them as stored. `preprocessor.featurizer.*` (NeMo's bf16
  filterbank / window) is not used: the frontend is computed in f32 as
  transformers computes it.
- No dither: transformers adds `1e-5 · N(0, 1)` seeded per clip; NeMo, which
  the checkpoint comes from, does not at inference.

Not done yet: word timestamps / forced alignment from the head logits (the
processor's `align_word_timestamps`: CTC forced alignment + boundary
refinement), beam search, batching several clips per graph.

## Tests

| What | Command | Needs |
|---|---|---|
| Config + 939-tensor manifest contract (every tensor read, shapes infer), frontend, buckets | `just test-cohere-asr` | nothing |
| Stage-by-stage parity vs transformers (features, encoder, both tapped blocks, greedy tokens, teacher-forced logits through the full and the KV-cached decoder, both head outputs) | `just test-cohere-asr-parity [cpu\|metal\|mlx]` | weights, `REF_PY` with transformers from main |
| The checkpoint's `tests/samples.json`: 28 FLEURS clips × 2 modes vs NeMo's transcripts | `just test-cohere-asr-samples` | weights |

Measured (two English clips, float32 reference, eager attention):

| | CPU | Metal | MLX |
|---|---|---|---|
| greedy tokens | identical | identical | identical |
| encoder on the reference features | ≤ 4.5e-5 | ≤ 2.9e-5 | ≤ 2.3e-6 |
| teacher-forced logits (step path) | ≤ 4.3e-6 | ≤ 4.8e-6 | ≤ 4.6e-6 |
| CTC / boundary logits | ≤ 8.5e-6 / 2.7e-5 | ≤ 9.0e-6 / 8.8e-5 | ≤ 8.8e-6 / 2.7e-5 |

(max abs error over max |reference|). The features differ by ≤ 3.3e-5 —
torch's f32 STFT rounding; an f64 STFT here does not move it — which the
encoder carries to ≤ 1.4e-4 on its output. On CPU, all 56 sample transcripts
are identical to NeMo's.
