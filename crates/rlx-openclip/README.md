# rlx-openclip

OpenCLIP **ViT-H/14** (LAION-2B) image encoder on RLX, in the `transformers`
`CLIPVisionModelWithProjection` layout — the file IP-Adapter ships as
[`h94/IP-Adapter`](https://huggingface.co/h94/IP-Adapter) `models/image_encoder`.

| layers | width | heads | MLP | input | tokens | output |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 32 | 1280 | 16 | 5120, exact GELU | 224 px, patch 14 | 257 | 1024 |

It returns the image embedding and, on request, the hidden states of any layers.
Other sizes of the same layout load from their `config.json` if their activation is
`gelu` (not run). There is no text tower: the file has none. OpenCLIP's own file
layout with a text tower is [`rlx-bioclip2`](../rlx-bioclip2/README.md).

## Use

```bash
hf download h94/IP-Adapter --include 'models/image_encoder/*' --local-dir weights/ip-adapter
cargo run -p rlx-openclip --release -- --weights weights/ip-adapter/models/image_encoder \
  --image a.jpg --image b.jpg --layers 8,24 --out features.safetensors
```

```rust
use rlx_openclip::OpenClipVision;

let mut enc = OpenClipVision::builder()
    .weights("weights/ip-adapter/models/image_encoder")
    .hidden_layers(&[8, 24])   // numbered as output_hidden_states: 0 = before layer 1
    .projection(false)         // skip the embedding and layers 25-32
    .batch(8)
    .build()?;
let y = enc.encode(&images)?;               // or encode_pixels(&nchw)
let (side, grid) = y.patch_grid(24, 2)?;    // [n, 8, 8, 1280], 2 x 2 patch means
```

## Status

`tests/parity.rs` compares with `transformers` on the real weights, float32, for two
photos and two odd-sized crops of each. Preprocessing (`CLIPImageProcessor`, PIL) is
identical. Relative error per token:

| | median | worst |
|---|---|---|
| hidden states 0, 8, 11, 16, 24, 32 | ≤ 7e-6 | 2e-6, 2e-5, 4e-5, 3e-4, 1.3e-3, 2.5e-3 |
| image embedding | 1e-5 | 2e-5 |

This is float32 rounding: against a float64 run, the median at layer 32 is 6e-6 here and
3e-6 for PyTorch's own float32, and the worst token is the same one in both (2e-3 here,
5e-4 in PyTorch).

```bash
RLX_OPENCLIP_MODEL=… RLX_OPENCLIP_FIXTURE=/tmp/openclip_fixture \
  python3 scripts/openclip_dump_reference.py photo1.jpg photo2.jpg
RLX_OPENCLIP_MODEL=… RLX_OPENCLIP_FIXTURE=/tmp/openclip_fixture \
  cargo test -p rlx-openclip --release --test parity -- --nocapture
```

- **Run on CPU only.** The backend features build the same graph; none was tried.
- **JPEG decoding differs from Pillow's.** `encode` takes decoded images, and the
  `image` crate's JPEG decoder is not libjpeg-turbo. On two photos the embedding kept a
  cosine of 0.9996, but single patch tokens of deep layers changed much more (lowest
  cosine 0.29, mean 0.98). For features that must match a Python pipeline, decode with
  libjpeg-turbo or pass PNG.
- No `.rlxp` exporter.
