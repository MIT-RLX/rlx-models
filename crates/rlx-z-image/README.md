# rlx-z-image

Text to image with [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)
(Tongyi-MAI, Apache-2.0): a 6B single-stream diffusion transformer that needs 8
steps, with Qwen3-4B as text encoder and the FLUX.1 autoencoder. The three networks
run as rlx graphs.

## What it does

- Text to image at any multiple of 16 pixels up to 8192 on a side, limited by memory.
- Several prompts and several seeds per run. A seed gives the noise it gives in
  diffusers with a CPU generator.
- Image to image, as diffusers' `ZImageImg2ImgPipeline`. The command line turns a
  picture as its EXIF data say, like diffusers' `load_image`.
- Classifier-free guidance with a negative prompt, norm limit and truncation, for
  Z-Image models trained for it. Turbo is not: it runs at guidance 0, where a
  negative prompt is an error because it would do nothing.
- Prompts of up to 512 tokens including the chat template, as the published
  pipeline. Longer ones are cut, with a message.
- Matrices stay in the precision they are stored in, except f16: it is held in f32,
  or in bf16 with `--bf16`. Text encoder, transformer and autoencoder are loaded one
  after another.
- Pictures are decoded and written one at a time. Until then each takes the memory of
  its latent image, 1 MB at 1024x1024.

## Checkpoints

Each part is a directory in the diffusers layout or a single file.

| Files | Revision | Formats |
|---|---|---|
| [`Tongyi-MAI/Z-Image-Turbo`](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | `f332072aa78be7aecdf3ee76d5c247082da564a6` | all parts; transformer f32, encoder bf16 |
| [`unsloth/Z-Image-Turbo-GGUF`](https://huggingface.co/unsloth/Z-Image-Turbo-GGUF) | `b40f712c569ecfff42f2307dcc43399ae1d71318` | transformer, Q2_K to Q8_0 |
| [`unsloth/Qwen3-4B-GGUF`](https://huggingface.co/unsloth/Qwen3-4B-GGUF) | `22c9fc8a8c7700b76a1789366280a6a5a1ad1120` | text encoder with its vocabulary |
| [`Comfy-Org/z_image_turbo`](https://huggingface.co/Comfy-Org/z_image_turbo) | `6fc90a3b1b653e935a0d175e260736de25b84df5` | bf16, int8 (convrot), nvfp4; encoder also fp8; `ae.safetensors` |

The ComfyUI formats read are `float8_e4m3fn` (scaled or not), `nvfp4` and
`int8_tensorwise` with or without rotation. Any other is an error that names it.

The transformer of the original repository is stored in f32 and takes 25 GB of
memory; `--bf16` halves that. A file in f16 (12 GB) also takes 25 GB without
`--bf16`. For small machines use the GGUF files.

## Usage

```bash
# GGUF files and the original autoencoder
rlx-z-image --transformer z-image-turbo-Q3_K_M.gguf --text-encoder Qwen3-4B-Q4_K_M.gguf \
  --vae Z-Image-Turbo/vae --prompt "a red fox in the snow" \
  --width 512 --height 512 --seed 42 --output fox.png

# the original repository, two pictures
rlx-z-image --model-dir Z-Image-Turbo --bf16 --prompt "a red fox in the snow" \
  --count 2 --output fox.png

# image to image
rlx-z-image --model-dir Z-Image-Turbo --bf16 --image photo.jpg --strength 0.6 \
  --prompt "an oil painting" --output painting.png
```

```rust
use rlx_runtime::Device;
use rlx_z_image::{Files, Request, ZImage};

let model = ZImage::open(Files::in_dir("Z-Image-Turbo".as_ref()), Device::Cpu)?;
let request = Request {
    prompts: vec!["a red fox in the snow".into()],
    width: 512,
    height: 512,
    ..Request::default()
};
let pictures = model.generate(&request, &mut |line| eprintln!("{line}"))?;
```

## Results

All on the CPU backend. The errors are the largest difference over the largest value
of the reference, and the root mean square of the difference over that of the
reference.

Published weights at 256x256 with a prompt of 29 tokens. The reference is the code of
transformers and diffusers, run in f32 on the dequantized values of the same files.

| Part | File | Largest | RMS |
|---|---|---|---|
| Text encoder | `Qwen3-4B-Q4_K_M.gguf` | 3.6e-7 | 4.2e-7 |
| Transformer, one step | `z-image-turbo-Q3_K_M.gguf` | 7.8e-6 | 2.6e-6 |
| Transformer, latent image after 8 steps | the same | 7.9e-5 | 1.1e-5 |
| Autoencoder, decoding those latents | `Z-Image-Turbo/vae` | 2.0e-6 | 5.7e-7 |
| Autoencoder, encoding | the same | 6.5e-6 | 5.1e-7 |

The decoded picture is within one level of 255 of the reference everywhere. The ids of
the published tokenizer are those of transformers for all prompts tried.

From prompt to picture with the command line, 256x256, seed 42, "A red fox sitting in fresh snow
next to a wooden sign that reads "RLX", soft morning light": the picture shows just that, and is
within one level of 255 of the one from diffusers, with 0.1 % of the values different. It took
184 s and 2.7 GB at the peak with 8 threads on a machine with other work: text 13 s, loading the
transformer 11 s, a step 16 to 26 s, decoding 6 s.

Time and peak memory of the tests of the parts, single runs on a machine shared with other heavy
jobs and without a tuned BLAS, so upper bounds: text encoder 53 s and 2.1 GB; one step
with loading 392 s and 2.7 GB, and at a quieter time 88 s together with the
autoencoder's tests and 3.3 GB; one step and then 8 more 955 s and 2.7 GB.

Small random models of every part, their pipelines (plain, guided, image to image) and
one layer in each ComfyUI format agree with diffusers, transformers and comfy-kitchen
to 1e-5, and the pictures to one level of 255.

```bash
cargo test --release -p rlx-z-image    # small models, no downloads

RLX_Z_IMAGE_DIR=DIR cargo test --release -p rlx-z-image --test checkpoint -- --nocapture
```

`tests/checkpoint.rs` says which files `DIR` holds; `scripts/z_image_dump_reference.py`
writes the reference. Tests whose files are not there print a note and pass.

## Gaps

- One prompt has been run from text to picture with the published weights, at 256x256.
  Image to image and guidance were run with the small models only.
- Of the files above, only those in the table have been run. The ComfyUI formats are
  tested on single layers and, for `float8_e4m3fn`, on a small transformer.
- 1024x1024 has not been measured, neither time nor memory.
- Only the CPU backend has been run. The other backend features only forward to
  `rlx-runtime`.
