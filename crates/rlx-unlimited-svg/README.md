# rlx-unlimited-svg

[baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) on RLX — redraws an
image as a structured, editable SVG. A DeepSeek-OCR derivative: SAM-ViT-B + CLIP-L/14
DeepEncoder (one 2048 × 2048 view → 1024 vision tokens), a linear `2048 → 1280`
projector and a 3B / ~0.5B-active DeepSeek-V2 MoE decoder.

It is the same architecture under the same 2710 tensor names as
[`rlx-unlimited-ocr`](../rlx-unlimited-ocr/README.md), so the towers, projector,
expert packing and compiled MoE decoder come from that crate. This one pins what
differs — each is silent when wrong:

| | Unlimited-OCR | Unlimited-SVG |
|---|---|---|
| attention | rolling window, 128 | **full causal** (no `sliding_window` key; `mha_eager` = `LlamaAttention`) |
| view | 1024 global + 640 tiles | **one 2048 global view**, 32 × 33 + 1 = 1057 image tokens |
| prompt | `<image>document parsing.` | `<image> SVG:` (BOS, plain template) |
| decode | n-gram guard 35 / 128 | greedy, no guard, 30 000 new tokens |
| input | RGB | alpha **composited onto white** (PIL `paste` arithmetic) |

## Setup and run

```bash
just fetch-unlimited-svg          # 6.7 GB bf16 → weights/ocr/unlimited-svg
just features=metal unlimited-svg -- --image in.png --out out.svg --device metal
```

| Flag | Default | Notes |
|------|---------|-------|
| `--weights` | `$RLX_UNLIMITED_SVG_DIR`, then `weights/ocr/unlimited-svg` | dir or Hub id |
| `--image` | | any format `image` reads; EXIF orientation applied |
| `--out` / `--raw-out` | stdout / — | SVG (first complete `<svg…</svg>`) / raw generated text |
| `--device` | `auto` | `cpu`, `metal`, `mlx`, `cuda`, … |
| `--lm-precision` | `q8_0` | `f32` \| `f16` \| `bf16` \| `q8_0` \| `q4_0` \| `auto` — see Cost |
| `--max-tokens` | 30000 | |
| `--temperature` | 0 | card: 0–0.3 diagrams/CAD, 0.5–0.8 photos |
| `--stream` | off | echo the SVG to stderr while it is generated |

Library: `UnlimitedSvgRunner::open(dir, device)`, `preprocess_path`, then
`generate` / `generate_streaming(image, &opts, |id, text| …)` → `SvgOutput { svg, raw_text, … }`.

## Parity

Reference: the checkpoint's own modeling code under transformers 4.46.3
(`scripts/unlimited_svg_reference.py`, float32; `--device auto|cpu|mps|cuda` — the
modeling code's hardcoded `.cuda()` calls are routed to the chosen device).

```bash
uv venv .venv-unlimited-svg --python 3.12
uv pip install --python .venv-unlimited-svg/bin/python torch==2.6.0 torchvision==0.21.0 \
  transformers==4.46.3 tokenizers==0.20.3 safetensors pillow einops==0.8.2 addict==2.4.0 \
  easydict==1.14 accelerate
just features=metal test-unlimited-svg-parity in.png metal 48
```

On the card's logo (`assets/logo.png`): pixels exact; SAM max |diff| 4e-5, CLIP 4e-4,
projected vision pack 3e-3 (all cos 1.0000000); prompt ids identical; greedy tokens
48/48 identical on CPU (f16) and on Metal at f16 and q8_0.

The shard has no safetensors metadata, which transformers 4.46 rejects; the script
passes the state dict itself, as the card's example does.

## What 2048 needed in the shared crate

* **Position-embedding resize.** DeepEncoder resizes SAM's 64 × 64 and CLIP's 16 × 16
  position grids with `F.interpolate(mode="bicubic", antialias=True)`: Keys `a = −0.5`,
  border taps renormalized. `nn::bicubic_resize_hwc` was plain bicubic (`a = −0.75`,
  clamped) — exact at 1024 where no resize happens, wrong at 2048 (CLIP cos 0.998) and
  for Unlimited-OCR's 640 tiles.
* **Attention on GEMMs.** SAM's global layers attend over 16 384 tokens at 2048; the
  scalar loops are now BLAS, in 64 MiB query blocks (1 GiB per head before).
* **Streaming.** `UnlimitedOcrRunner::generate_from_ids_streaming` reports each token.

And one upstream fix in `rlx-metal` (`backend/weight_packs.rs`): nested weight concats
(`Concat(router, Concat(shared_gate, shared_up))`) left the inner pack's parts writing a
pack nothing read, so the shared expert's columns stayed zero on Metal at f32/f16
(q8_0/q4_0 never concatenate). Every MoE with a fused router + shared expert was
affected.

## Cost

Measured on a shared M-series Mac (load average ~90, so host numbers are pessimistic):

| Stage | Time | Notes |
|---|---|---|
| vision (host) | 20-30 s | ≈ 6 TFLOP for one 2048 view; SAM's 4 global layers are half |
| prefill, 1060 tokens | 5 s cold, 1 s warm | Metal, q8_0 |
| decode | ≈ 42 tok/s | Metal, q8_0; peak footprint 14 GB at 1500 tokens |

The default precision is `q8_0`, not the shared crate's `auto`: f32 and f16 both widen
to f32 parameters on the device (~11 GB), use ~3× the memory, and decode several times
slower, which dominates at 10 000-30 000 tokens per document.

Full-causal decode compiles one graph per 256-token KV bucket. All of them share one
copy of the weights (`with_param_sharing_scope`), and a bucket's graph — with its
resident K/V — is dropped once the past outgrows it; kept, those buffers would grow
quadratically (~200 GB over a 30 000-token document). The host K/V mirror is
`12 layers × 2 × 1280 × 4 B` per token: 3.7 GB at 30 000 tokens.

License: MIT (model card).
