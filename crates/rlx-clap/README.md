# rlx-clap

CLAP (Hugging Face `ClapModel`) on RLX: an HTSAT Swin audio encoder and a RoBERTa text encoder with a
shared embedding space, and zero-shot classification of WAV files. Both towers run as rlx graphs.

| checkpoint | audio tower | long clips | weights |
|---|---|---|---|
| [`laion/clap-htsat-unfused`](https://huggingface.co/laion/clap-htsat-unfused) | stages of 2, 2, 6, 2 blocks, 96 to 768 wide | one 10 s window | `.bin` |
| [`laion/clap-htsat-fused`](https://huggingface.co/laion/clap-htsat-fused) | the same, with feature fusion | the whole clip shrunk, and three windows | `.safetensors` |
| [`laion/larger_clap_general`](https://huggingface.co/laion/larger_clap_general) | 2, 2, 12, 2 blocks, 128 to 1024 wide | one 10 s window | `.bin` |

The text tower is 12 × 768 and the embeddings have 512 dimensions in all three.

## Use

```bash
hf download laion/clap-htsat-unfused --local-dir weights/clap
cargo run -p rlx-clap --release -- --model-dir weights/clap \
  --audio dog.wav --labels "a dog,rain,a man speaking"
```

```text
dog.wav
  0.9926    9.7592  a dog
  0.0072    4.8289  a man speaking
  0.0002    1.2574  rain
```

The columns are the softmax over the labels and the logit. `--audio` and `--labels` may be repeated.
Each label is put into `--template`, by default `This is a sound of {}.` as in `transformers`'
pipeline. With only files, or only labels, it prints their cosine similarities.

```rust
use rlx_clap::{Clap, Crop, load_wav};

let mut m = Clap::builder().model_dir("weights/clap").text_batch(8).build()?;
let clip = load_wav("dog.wav", m.sampling_rate()?)?;                      // mono, 48 kHz
let z = m.zero_shot(&[&clip], &["a dog", "rain"], "This is a sound of {}.")?;  // z.probs[clip][label]

let a = m.encode_audio(&[&clip])?;                          // [n, 512], unit length
let a = m.encode_audio_at(&[&clip], Crop::Fraction(0.5))?;  // the middle of a long clip
let t = m.encode_texts(&["rain on a roof"])?;
let z = m.classify(&a, &t)?;
```

- **Long clips.** The reference reads random windows of clips over 10 s. Here the caller picks them:
  `Crop::Fraction` (0 to 1 of the range that the reference draws from), `Crop::Samples`, or
  `Crop::Frames` for the three windows of a fusion model. The default is `Fraction(0.0)`: the start of
  the clip, or of each third of the range. `--crop` sets it on the command line.
- **Short clips** are repeated and zero-padded, only repeated, or only padded, as
  `preprocessor_config.json` says.
- **Fusion of short clips.** `ClapFeatureExtractor` marks one random clip as long when a batch has no
  long one, so a clip on its own is always fused. This crate treats every clip that way, whatever its
  batch; set `Features::longer` and call `encode_features` for other behaviour.
- **Texts**: the graph has a fixed length, `text_len`, 64 tokens unless set (up to 512). A longer text is
  an error. The command line picks the length from its labels.
- **Audio**: 16-bit PCM or 32-bit float WAV, channels averaged, resampled as
  `torchaudio.functional.resample` does by default.
- **Weights**: `model.safetensors`, its sharded form, or `pytorch_model.bin` (no pickle code is run).
  Every tensor's name and shape is checked. Not read: stored position numbers, zero token types,
  window index tables, and batch-norm step counters (`weights::unused_reason`).

## Parity and speed

Against `transformers` 5.27 / torch 2.16 with the network in float64, on 6 WAV files (four environmental
sounds of 5 s, two speech clips, one of them 11 s), two window positions and 7 captions. Largest error
relative to the largest value:

| checkpoint | audio embeddings | text embeddings | logits | PyTorch's float32 audio embeddings | logits of the float32 pipeline |
|---|:--:|:--:|:--:|:--:|:--:|
| clap-htsat-unfused | 1.3e-6 | 1.6e-6 | 1.3e-6 | 7.6e-6 | 3.6e-4 |
| clap-htsat-fused | 1.3e-6 | 2.3e-6 | 1.1e-6 | 8.6e-6 | 5.5e-4 |
| larger_clap_general | 1.2e-6 | 1.0e-6 | 5.4e-7 | 1.1e-5 | 2.6e-3 |

The spectrograms are within 7.6e-8, and token ids are equal, on accents, CJK, emoji, special tokens and
truncation too. The fifth column is PyTorch's float32 against its float64. The last is this crate against
the reference as pipelines run it: torchaudio resamples in float32, and its rounding moves nearly silent
mel bins by up to 1.4%.

CPU, a shared machine with other jobs running, so noisy: features 0.03 to 0.11 s and network 0.14 to 0.5 s
per clip; 0.08 to 0.24 s per caption (one at a time, 16 tokens). Loading took 1 to 7 s when the
machine was quiet and up to 65 s when it was not.

## Tests

`tests/fixtures.rs` needs no download: tiny random models (plain, fused, and one with overlapping patches
and every other option changed), texts padded to several lengths, single towers, the feature extractor
on every path and crop position, the tensor list of `clap-htsat-fused`, the tokenizer's truncation, bad
configs and checkpoints. `tests/parity.rs` is the comparison above. It prints `SKIP` and passes unless
`RLX_CLAP_MODELS` names a folder of model folders:

```bash
python3 scripts/clap_dump_reference.py real weights/clap-models/unfused a.wav b.wav
RLX_CLAP_MODELS=$PWD/weights/clap-models cargo test -p rlx-clap --release --test parity -- --nocapture
```

## Status

- **Run on CPU only.** The backend features build the same graphs; none was tried.
- Other CLAP checkpoints (`larger_clap_music`, ...) should load by their config but were not run, nor were
  sharded weights.
- Not supported: `fusion_type` other than `aff_2d`, token grids that the windows do not tile, single-tower
  checkpoints (`ClapTextModelWithProjection`, `ClapAudioModelWithProjection`), `top_db`, a tokenizer
  without `tokenizer.json`, quantized checkpoints, WAV files of other sample formats, training.
