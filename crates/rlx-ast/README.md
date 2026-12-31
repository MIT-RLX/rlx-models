# rlx-ast

Audio Spectrogram Transformer (Hugging Face `ASTForAudioClassification`) on RLX: WAV file → top-k
labels. The network runs as one rlx graph.

| checkpoint | layers | window | classes |
|---|---|:--:|:--:|
| [`MIT/ast-finetuned-audioset-10-10-0.4593`](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) | 12 × 768, 1214 tokens | 10.24 s | 527 |
| [`MIT/ast-finetuned-speech-commands-v2`](https://huggingface.co/MIT/ast-finetuned-speech-commands-v2) | 12 × 768, 146 tokens | 1.28 s | 35 |

## Use

```bash
hf download MIT/ast-finetuned-audioset-10-10-0.4593 --local-dir weights/ast
cargo run -p rlx-ast --release -- --model-dir weights/ast --audio dog.wav --top-k 3
```

```text
dog.wav
  0.1866  Bark
  0.1855  Animal
  0.1005  Dog
```

`--audio` may be repeated. Scores are what `transformers`' pipeline gives, softmax for these
checkpoints; AudioSet labels are not exclusive, and `--scores sigmoid` rates each on its own.

```rust
use rlx_ast::{AudioClassifier, load_wav};

let mut m = AudioClassifier::builder().model_dir("weights/ast").batch(4).build()?;
let clip = load_wav("dog.wav", m.sampling_rate())?;   // mono, 16 kHz
let best = m.classify(&[clip], 5)?;                   // best[clip][k].{label, score, class}
```

`logits`, `logits_from_features` and `feature_extractor().extract` give the steps in between.

- **Audio**: 16-bit PCM or 32-bit float WAV, channels averaged, resampled as
  `torchaudio.functional.resample` does by default. A clip longer than the window is cut, a shorter one
  padded; one below 25 ms is an error.
- **Weights**: `model.safetensors`, its sharded form, or `pytorch_model.bin` (no pickle code is run).
  Every tensor is read; a missing, misshapen or unknown one is an error.

## Parity and speed

Against `transformers` 5.27 / torch 2.16 / torchaudio 2.11 on 6 WAV files (four environmental sounds at
44.1 kHz, speech at 16 and 24 kHz). Largest error relative to the largest value:

| | AudioSet | speech commands |
|---|:--:|:--:|
| logits, same features | 1.4e-6 | 1.4e-6 |
| features from the WAV file, reference in float64 | 9.3e-8 | 9.5e-8 |
| logits from the WAV file, reference in float64 up to the network | 1.5e-6 | 1.2e-6 |
| logits from the WAV file, reference as shipped | 5.1e-5 | 2.7e-4 |

`ASTFeatureExtractor` uses torchaudio in float32 when it is installed, and numpy in float64 otherwise;
this crate computes in float64. In float32, resampling and the mel filters are off by about 1e-6 of full
scale, which the logarithm turns into up to 2% in nearly silent bins of digitally quiet recordings.
That is the last row. PyTorch's network in float32 is itself 8e-7 from float64.

CPU, a shared machine with other jobs running, so noisy: features 0.15 s per clip; network 3.0 to 3.5 s
per 10 s clip (AudioSet), 0.4 to 0.65 s (speech commands); loading 1 to 5 s, once 32 s.

## Tests

`tests/fixtures.rs` needs no download: tiny random models (the published form, and one with unequal
strides, no query/key/value bias and ReLU), the feature extractor on short, long, quiet and silent
clips, WAV reading and resampling, the tensor list of the AudioSet checkpoint, bad configs and
checkpoints. `tests/parity.rs` is the comparison above. It prints `SKIP` and passes unless
`RLX_AST_MODELS` names a folder of model folders:

```bash
python3 scripts/ast_dump_reference.py real weights/ast-models/audioset a.wav b.wav
RLX_AST_MODELS=$PWD/weights/ast-models cargo test -p rlx-ast --release --test parity -- --nocapture
```

## Status

- **Run on CPU only.** The backend features build the same graph; none was tried.
- `pytorch_model.bin` and sharded weights go through shared loaders and were not run here: both
  checkpoints ship `model.safetensors`.
- Other AST checkpoints (different strides or windows) should load by their config but were not run.
- Not supported: `ASTModel` without its classifier, quantized checkpoints, WAV files of other sample
  formats, windows sliding over long recordings, training.
