# rlx-qwen-image

Text to image and picture editing with [Qwen-Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1)
and [2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo): a single-stream diffusion
transformer of 32 layers, with Qwen3-VL-8B as text and vision encoder and an autoencoder for
pictures with transparency. The networks run as rlx graphs.

The weights are under the Qwen Research License: non-commercial research and evaluation only.

## What it does

- Text to image at multiples of 32 pixels. Pictures are RGBA; ask for a transparent background
  in the prompt.
- Editing: the prompt can be about one or more given pictures (`--image`), also transparent ones.
- Several prompts and several seeds per run. A seed gives the noise it gives in diffusers with a
  CPU generator.
- Classifier-free guidance with a negative prompt. It is off by default and doubles the time of a
  step.
- The part of the sequence that does not change between steps, the text and the given pictures,
  goes through the transformer once.
- Pictures above 1536x1536 pixels are decoded in overlapping tiles.
- Text encoder, transformer and autoencoder are loaded one after another. Matrices stay in the
  precision they are stored in, except f16: it is held in f32, or in bf16 with `--bf16`.

## Checkpoints

Each part is a directory in the diffusers layout or a single file.

| Files | Revision | Formats |
|---|---|---|
| [`Qwen/Qwen-Image-2.1`](https://huggingface.co/Qwen/Qwen-Image-2.1) | `d26bb61231c349cf6b7896fa83353113880e1ba3` | all parts |
| [`Qwen/Qwen-Image-2.1-Turbo`](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) | `fc13ba1986fcb905854dc8de2f52eee395f49b5b` | all parts |
| [`unsloth/Qwen-Image-2.1-Turbo-GGUF`](https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-GGUF) | `bd53e520a64472adaff780da0b2f2d7eb1605e30` | transformer |
| [`unsloth/Qwen-Image-2.1-GGUF`](https://huggingface.co/unsloth/Qwen-Image-2.1-GGUF) | `2c31ccd392b367a6637841a143813320a02dff55` | transformer |
| [`Qwen/Qwen3-VL-8B-Instruct-GGUF`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF) | `f982a07559d4a2f6c8744d840bf6fccab30eea96` | text encoder with its vocabulary; the `mmproj` file is the vision tower |
| [`Comfy-Org/Qwen-Image-2.1`](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) | `aacf31a6d48e707f352ecba714cee0680da3479b` | bf16 and int8 (convrot); the `w4a8` encoders, LoRAs and ControlNets are not read |

Turbo needs 8 steps and has its own schedule. It is taken from `--model-dir`, or used when the
file name of `--transformer` contains "turbo"; `--schedule` sets it.

## Usage

```bash
# GGUF files and the original autoencoder
rlx-qwen-image --transformer qwen-image-2.1-turbo-Q4_K_M.gguf \
  --text-encoder Qwen3VL-8B-Instruct-Q4_K_M.gguf --vae Qwen-Image-2.1-Turbo/vae \
  --prompt "a red fox in the snow" --width 512 --height 512 --output fox.png

# the original repository
rlx-qwen-image --model-dir Qwen-Image-2.1-Turbo --prompt "a red fox in the snow" --output fox.png

# editing; a GGUF text encoder needs its vision tower
rlx-qwen-image --transformer qwen-image-2.1-turbo-Q4_K_M.gguf \
  --text-encoder Qwen3VL-8B-Instruct-Q4_K_M.gguf --vision mmproj-Qwen3VL-8B-Instruct-F16.gguf \
  --vae Qwen-Image-2.1-Turbo/vae --image fox.png --image-size 512 \
  --prompt "put a blue hat on the fox" --output hat.png
```

```rust
use rlx_qwen_image::{Files, QwenImage, Request};
use rlx_runtime::Device;

let model = QwenImage::open(Files::in_dir("Qwen-Image-2.1-Turbo".as_ref()), Device::Cpu)?;
let request = Request {
    prompts: vec!["a red fox in the snow".into()],
    size: Some([512, 512]),
    ..Request::default()
};
let pictures = model.generate(&request, &mut |line| eprintln!("{line}"))?;
```

## Results

All on the CPU backend. The errors are the largest difference over the largest value of the
reference, and the root mean square of the difference over that of the reference.

Published weights at 256x256. The reference is the code of transformers and diffusers, run in f32
on the dequantized values of the same files: Turbo and Qwen3-VL-8B in Q4_K_M, the published
autoencoder.

| Part | Largest | RMS |
|---|---|---|
| Text encoder | 2.8e-6 | 1.8e-6 |
| Transformer, one step | 1.4e-6 | 8.7e-7 |
| Transformer, latent image after 8 steps | 1.2e-4 | 4.1e-5 |
| The same for an edit, one step | 2.7e-6 | 1.4e-6 |
| The same for an edit, after 8 steps | 1.3e-5 | 5.0e-6 |
| Autoencoder, decoding | 7.7e-6 | 4.5e-7 |

From prompt to picture with the command line, a fox with a sign and an edit of that picture (a hat,
another word on the sign) are within one level of 255 of the ones from diffusers. A picture of
1280x1280 decoded in tiles differs from the whole by 0.1 levels on average and 10 at most.

Time and peak memory with those files, single runs in a VM with 16 virtual CPUs, other work and
no tuned BLAS:

| | A step | Decoding | In all, with loading | Peak memory |
|---|---|---|---|---|
| 256x256 | 5 to 6 s | 3 to 4 s | 189 s | 4.2 GB |
| 256x256, edit of one picture | 5.6 to 7.8 s, the first 14 s | 10 s | 205 s | 4.7 GB |
| 512x512 | 20 to 38 s | 13 s | 289 s | 4.5 GB |
| 1024x1024 | 111 to 152 s | 55 s | 1171 s | 6.6 GB |
| 256x256, base model in Q4_K_M, 40 steps, guidance 4 | 10 to 16 s | 6 s | 523 s | 4.2 GB |
| 256x256, ComfyUI's int8 Turbo and its autoencoder | 8 s, the first 31 s | 5 s | 337 s | 7.5 GB |

The last three were judged by eye only: they show what the prompt says, with the right words on
the sign.

Small random models of every part and their pipelines (Turbo, base, guided, several prompts, edits
with one and two pictures) agree with diffusers and transformers, the pictures to one level of 255.

```bash
cargo test --release -p rlx-qwen-image    # small models, no downloads

RLX_QWEN_IMAGE_DIR=DIR cargo test --release -p rlx-qwen-image --test checkpoint -- --nocapture
```

`tests/checkpoint.rs` says which files `DIR` holds; `scripts/qwen_image_dump_reference.py` writes
the reference. Tests whose files are not there print a note and pass.

## Differences from diffusers

- Prompts of different length in one run each give the picture they give alone. diffusers pads the
  shorter ones, and the padding moves the position of the picture.
- One step uses the noise levels 1 and 0; the published schedule gives NaN there.

## Gaps

- Of the files above, the Turbo, base and Qwen3-VL Q4_K_M files, the F16 `mmproj`, the published
  autoencoder, and ComfyUI's int8 Turbo and autoencoder have been run. ComfyUI's int8 text encoder
  was compared by names and shapes only, and its bf16 transformers and encoder not at all.
- Only Turbo at 256x256 was compared with diffusers on published weights. Edits with several
  pictures were run with small models only.
- Only the CPU backend has been run. The other backend features only forward to `rlx-runtime`.
