# rlx-cohere-asr

Cohere Transcribe 2 (`model_type: cohere_asr_v2`) on RLX — speech recognition
for 14 languages (ar de el en es fr it ja ko nl pl pt vi zh) with language
detection and verbatim / clean transcripts. One code path serves both releases:

| Checkpoint | Params | Encoder | Decoder | bf16 file |
|---|--:|---|---|--:|
| [`cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | 450M | 24 × 768 | 4 × 1024 | 0.9 GB |
| [`cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | 2.1B | 48 × 1280 | 8 × 1024 | 4.3 GB |

```sh
just fetch-cohere-asr                      # nano: bf16 safetensors + tokenizers + test clips
just fetch-cohere-asr cohere-transcribe-2.0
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
  ─► Conv2d k3 s2 ─► SiLU ─► 2 × [depthwise Conv2d k3 s2 ─► pointwise ─► SiLU] ─► linear 4096→d
  ─► N × Conformer: ½ SwiGLU ─► MHSA (per-head QK RMSNorm, RoPE) ─► conv module
     (GLU, depthwise k9, BatchNorm, SiLU) ─► ½ SwiGLU, all pre-RMSNorm ─► RMSNorm
  ─► bridge d→1024 ─► M × decoder [RoPE GQA self-attn (8 q / 4 kv heads, QK norm)
     ─► cross-attn (QK norm) ─► SwiGLU] ─► RMSNorm ─► tied LM head (16384)
```

- The decoder prompt is `▁ <|startofcontext|> <|startoftranscript|> <|pnc|>
  <|verbatim or clean|> <|language or unklang|>`; `<|unklang|>` lets the model
  detect the language.
- Audio over 35 s is split into chunks of at most 35 s, each ending at the
  quietest 0.1 s window of its last 5 s, as the feature extractor does; chunk
  texts are joined with a space, without one for Chinese and Japanese.
- Encoder graphs are compiled per mel-frame bucket (every ~5 s up to 35 s,
  ~2 s to compile each the first time) with the padding masked exactly as
  transformers masks a padded batch row. The cross-attention K / V of all
  decoder layers come out of the encoder graph and are bound to the single
  decode-step graph as parameters once per utterance; the tied LM head runs
  in that graph too.
- On Apple GPUs `--device metal` runs the encoder on MLX when the build has
  it (`--encoder-device` overrides): MLX ran the encoder (long matmuls over
  every frame) 3–4× faster than Metal, Metal the decode step (one token, many
  small ops) ~5× faster than MLX. The stages exchange only host vectors.
- Memory: the checkpoint is memory-mapped, never copied whole. Graphs are
  built with their matmul weights' shapes only, compiled, and then each weight
  is read from the mapping, transposed and uploaded on its own; matmul weights
  stay bf16 (`RLX_WEIGHT_STORAGE=auto`, lossless for this bf16 checkpoint;
  every backend widens and computes in f32). `RLX_WEIGHT_STORAGE=f32` widens
  them; an x86 CPU defaults to f32 (OpenBLAS half-weight matmul trouble seen in
  `rlx-lfm3-audio`).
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
| Both checkpoints' config + tensor-manifest contracts (939 / 1827 tensors: every one read, shapes infer), frontend, buckets | `just test-cohere-asr` | nothing |
| Stage-by-stage parity vs transformers (features, encoder, both tapped blocks, greedy tokens, teacher-forced logits through the full and the KV-cached decoder, both head outputs) | `just test-cohere-asr-parity [cpu\|metal\|mlx] [MODEL]` | weights, `REF_PY` with transformers from main |
| The checkpoint's `tests/samples.json`: 28 FLEURS clips × 2 modes vs NeMo's transcripts | `just test-cohere-asr-samples [DEVICE] [MODEL]` | weights |

Measured (two English clips, float32 reference, eager attention):

| | CPU | Metal | MLX |
|---|---|---|---|
| greedy tokens | identical | identical | identical |
| encoder on the reference features | ≤ 4.5e-5 | ≤ 2.9e-5 | ≤ 2.3e-6 |
| teacher-forced logits (step path) | ≤ 4.3e-6 | ≤ 4.8e-6 | ≤ 4.6e-6 |
| CTC / boundary logits | ≤ 8.5e-6 / 2.7e-5 | ≤ 9.0e-6 / 8.8e-5 | ≤ 8.8e-6 / 2.7e-5 |

(max abs error over max |reference|; nano, bf16 weights — the 2.0 model
matches as closely: tokens identical, logits ≤ 9.6e-6 on CPU and Metal). The features differ by ≤ 3.3e-5 —
torch's f32 STFT rounding; an f64 STFT here does not move it — which the
encoder carries to ≤ 1.4e-4 on its output. On CPU, all 56 sample transcripts
are identical to NeMo's.

## Memory and speed

One 25.7 s FLEURS clip, warm, M-series Mac shared with other jobs (speeds
indicative). Real time includes rlx's CPU frontend; torch's is from
precomputed features. Peak = `/usr/bin/time -l` peak memory footprint.

| | rlx `--device metal` (encoder on MLX) | rlx `--device metal --encoder-device metal` | torch MPS (f32) |
|---|--:|--:|--:|
| nano | **30–68×** real time, 4.1 GB | 11–28×, **1.7 GB** | 55–61×, 3.7 GB |
| 2.0 | **27×**, 11.3 GB | 7–14×, **5.1 GB** | 27–28×, 11.1 GB |

(Ranges are the spread over the session's load; back to back on a quieter
host rlx and torch measured nano 67× vs 55–61× and 2.0 27× vs 27–28×.)

Per stage on the nano clip: frontend ~45 ms, encoder 105–130 ms, decode
3.4 ms per token. The MLX encoder is the fast one but MLX promotes each bf16
weight to f32 inside its matmul, which is where its memory goes; Metal reads
bf16 weights directly. On CPU: nano 1.5 GB, 2.0 5.0 GB.

What closed the gap to torch MPS, in order of effect: the encoder on MLX
(Metal's encoder ran 3–5× slower than MLX on these graphs), the tied LM head
inside the decode-step graph (it had read the 64 MB table on the host every
token), finer encoder buckets (this clip ran 438 encoder frames for its 321,
now 384), and one MLX weight copy shared by all encoder buckets (2.0 with
two buckets resident: 20 → 11.8 GB).
Before mapping the checkpoint and streaming bf16 weights into the graphs, peak
memory was 4.6 / 5.0 GB (nano) and 18.5 / 24.2 GB (2.0). `cargo run -p
rlx-cohere-asr --release --example bench -- DIR [DEVICE] WAV…` prints encode
and per-token decode times.
