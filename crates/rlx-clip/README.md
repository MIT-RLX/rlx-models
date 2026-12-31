# rlx-clip

OpenAI / LAION CLIP image + text encoders (Hugging Face `CLIPModel` layout) and zero-shot
classification, for RLX. Both towers run as rlx graphs.

| checkpoint | image tower | text tower | activation | dim | weights |
|---|---|---|---|:--:|---|
| [`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32) | 12 × 768, 50 tokens | 12 × 512 | quick GELU | 512 | `.bin` |
| [`openai/clip-vit-base-patch16`](https://huggingface.co/openai/clip-vit-base-patch16) | 12 × 768, 197 tokens | 12 × 512 | quick GELU | 512 | `.bin` |
| [`openai/clip-vit-large-patch14`](https://huggingface.co/openai/clip-vit-large-patch14) | 24 × 1024, 257 tokens | 12 × 768 | quick GELU | 768 | `.safetensors` |
| [`openai/clip-vit-large-patch14-336`](https://huggingface.co/openai/clip-vit-large-patch14-336) | 24 × 1024, 577 tokens | 12 × 768 | quick GELU | 768 | `.bin` |
| [`laion/CLIP-ViT-B-32-laion2B-s34B-b79K`](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K) | 12 × 768, 50 tokens | 12 × 512 | exact GELU | 512 | `.safetensors` |

`CLIPTextModelWithProjection` and `CLIPVisionModelWithProjection` checkpoints load too, as one
tower. OpenCLIP's own file layout is [`rlx-bioclip2`](../rlx-bioclip2/README.md); hidden states of
a vision tower are [`rlx-openclip`](../rlx-openclip/README.md).

## Use

```bash
hf download openai/clip-vit-base-patch32 --local-dir weights/clip-b32
cargo run -p rlx-clip --release -- --model-dir weights/clip-b32 \
  --image photo.png --labels "two cats on a couch,a cat in the snow,parrots,a dog"
```

```text
photo.png
  0.9998   29.2625  two cats on a couch
  0.0001   19.7981  a dog
  ...
```

`--image` and `--labels` may be repeated. Each label is put into `--template`, by default
`This is a photo of {}.` as in `transformers`' pipeline; `--template "{}"` takes labels as complete
captions. With only images, or only labels, it prints their cosine similarities.

```rust
use rlx_clip::{Clip, Towers};

let mut m = Clip::builder().model_dir("weights/clip-b32").image_batch(8).text_batch(8).build()?;
let z = m.zero_shot(&images, &["a cat", "a dog"], "a photo of {}")?;  // z.probs[image][label]

let i = m.encode_images(&images)?;               // [n, 512], not normalised
let t = m.encode_texts(&["a photo of a cat"])?;  // or encode_ids, encode_pixels
let z = m.classify(&i, &t)?;                     // logits_per_image and probabilities

// a text encoder alone, its tokenizer in another folder, for texts of up to 32 tokens
let mut te = Clip::builder()
    .model_dir("sdxl/text_encoder_2").tokenizer("sdxl/tokenizer_2")
    .towers(Towers::Text).text_len(32)
    .build()?;
```

- **Weights**: `model.safetensors`, its sharded form, or `pytorch_model.bin` (no pickle code is
  run). Every tensor's name and shape is checked against the config. The only tensors not read are
  `{text,vision}_model.embeddings.position_ids`, a stored `0..n`.
- **Text pooling** follows `transformers`: at the first `eos_token_id`, or, when the config has the
  legacy value 2, at the highest id. A sequence without its end token is an error
  (`transformers` pools position 0).
- **Tokenizer**: `tokenizer.json`, or `vocab.json` + `merges.txt`. Texts are cut to 77 tokens, the
  end token kept.
- **Images** are processed as by `CLIPImageProcessorPil` with the folder's
  `preprocessor_config.json`, including transparency over white.

## Parity and speed

Against `transformers` 5.27 / torch 2.16 / Pillow 13, float32, on the real weights: 9 images (three
pictures and two odd-sized crops of each) and 13 texts (empty, truncated, accents, CJK, emoji, special
tokens). Token ids and pixel values are identical. Largest error relative to the largest value:

| checkpoint | image embeddings | text embeddings | logits | probabilities (absolute) |
|---|:--:|:--:|:--:|:--:|
| clip-vit-base-patch32 | 8.7e-7 | 7.1e-7 | 1.1e-6 | 8.3e-6 |
| CLIP-ViT-B-32-laion2B-s34B-b79K | 3.2e-6 | 1.4e-6 | 2.0e-6 | 3.8e-6 |
| clip-vit-base-patch16 | 1.0e-6 | 6.9e-7 | 6.3e-7 | 3.8e-6 |
| clip-vit-large-patch14 | 1.5e-6 | 6.7e-7 | 1.2e-6 | 3.6e-6 |
| clip-vit-large-patch14-336 | 2.0e-6 | 8.8e-7 | 9.9e-7 | 6.6e-6 |

PyTorch's own float32 is 2e-7 to 1.2e-6 from float64 on the three base models.

Time on a shared 16-vCPU machine without a tuned BLAS, while other jobs ran; treat it as an upper bound:

| checkpoint | 9 images, batch 4 | 13 texts, batch 5, 77 tokens | peak memory |
|---|:--:|:--:|:--:|
| clip-vit-base-patch32 | 2.5 s | 2.9 s | 1.0 GB |
| CLIP-ViT-B-32-laion2B-s34B-b79K | 3.3 s | 2.5 s | 1.2 GB |
| clip-vit-base-patch16 | 4.8 s | 2.4 s | 1.0 GB |
| clip-vit-large-patch14 | 39 s | 5.4 s | 3.4 GB |
| clip-vit-large-patch14-336 | 22 s | 1.8 s | 2.9 GB |

(The last row does 2.2 times the tokens of the one before it in less time: the load of the machine changed.)

## Tests

`tests/tiny.rs` needs no download: tiny random models of every variant (both activations, both pooling
rules, single towers), preprocessing and tokenizer against `transformers` outputs stored in
`tests/fixtures`; padded against unpadded texts; the published tensor list of
`clip-vit-large-patch14`; bad files. `tests/parity.rs` is the comparison above. It prints `SKIP` and
passes unless both variables are set:

```bash
python3 scripts/clip_dump_reference.py real weights/clip-b32 /tmp/clip_ref photo1.png photo2.jpg
RLX_CLIP_MODEL=$PWD/weights/clip-b32 RLX_CLIP_FIXTURE=/tmp/clip_ref \
  cargo test -p rlx-clip --release --test parity -- --nocapture
```

## Status

- **Run on CPU only.** The backend features build the same graphs; none was tried.
- **JPEG decoding differs from Pillow's.** The `image` crate is not libjpeg-turbo: on one photo the
  best label's logit was 30.47 here and 30.16 in Python, with the same ranking. Pass PNG, or pixels
  decoded elsewhere, for identical results. EXIF rotation is not applied.
- **Resizing follows Pillow 13**, which resizes some tall images height first; older versions differ from
  it by a few levels on images taller than about 2:1. The torchvision-backed `CLIPImageProcessor`,
  `transformers`' default when torchvision is installed, resizes differently and is not reproduced.
- 16-bit greyscale images are an error (Pillow clips them to white).
- The text tower alone was run as `clip-vit-base-patch32`, `-patch16`, `-large-patch14` and the LAION
  model re-saved by `transformers`, not on a published text-only checkpoint such as SDXL's. A lone
  vision tower was run only as a tiny random model.
- Not supported: `interpolate_pos_encoding`, non-square inputs, quantized checkpoints,
  `CLIPTextModel` without its projection, hidden states as outputs, training.
- No `.rlxp` exporter.
