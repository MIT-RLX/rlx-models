# rlx-moss-image

Text to image with [MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT)
(OpenMOSS-Team, Apache-2.0), in its Base and SFT versions: a single-stream diffusion
transformer of 42 blocks, with Qwen3.5-9B as text encoder and the FLUX.2
autoencoder. The three networks run as rlx graphs.

## What it does

- Text to image at multiples of 16 pixels. A seed gives the noise it gives in torch
  with a CPU generator. Several prompts and seeds per run.
- The schedule and guidance of the published pipeline, which are the same for Base and
  SFT: 50 steps, shift 5, guidance 3 with a negative prompt (empty by default) for
  which block 22 is left out. Leaving out blocks for the prompt (`--skip`) is there too.
- Editing with the edit LoRA of `Comfy-Org/MOSS-Image`: one or more pictures and an
  instruction. As in ComfyUI with this LoRA, the text encoder does not see the pictures.
- Colour and depth maps with the control LoRA: either or both, with a strength and a
  part of the schedule.
- Prompts of up to 4096 tokens including the chat template. Longer ones are cut, with
  a message.
- Matrices stay in the precision they are stored in, except f16, which is held in f32,
  or in bf16 with `--bf16`. Adapters are computed next to the matrices, so those stay
  packed. Text encoder, transformer and autoencoder are loaded one after another.

## Checkpoints

Each part is a directory of the original repository or a single file.

| Files | Revision | What is read |
|---|---|---|
| [`OpenMOSS-Team/MOSS-Image-SFT`](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) | `f972bd4b4b9e3852133cc5da954d87bc32cd8fb9` | all parts |
| [`OpenMOSS-Team/MOSS-Image-Base`](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) | `85975793d8b3d432f1b6e27f352abaa4c2a4c0d3` | all parts |
| [`Comfy-Org/MOSS-Image`](https://huggingface.co/Comfy-Org/MOSS-Image) | `2929efe3cdd506c0a430bcfca70a9a8d805cc095` | transformers in bf16 and int8 (convrot), `flux2-vae.safetensors`, the edit LoRA, the colour and depth LoRA |
| [`unsloth/MOSS-Image-SFT-GGUF`](https://huggingface.co/unsloth/MOSS-Image-SFT-GGUF) | `40d3b35cea314e6069cd09bd5ac9a4005760b3b1` | transformer |
| [`unsloth/Qwen3.5-9B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) | `3885219b6810b007914f3a7950a8d1b469d598a5` | text encoder with its vocabulary |

The autoencoder of the original repositories has a narrower decoder than the full
FLUX.2 one of `Comfy-Org/MOSS-Image`. Both are read.

## Usage

```bash
# GGUF files and the original autoencoder
rlx-moss-image --transformer MOSS-Image-SFT-UD-Q3_K_XL.gguf \
  --text-encoder Qwen3.5-9B-Q3_K_S.gguf --vae MOSS-Image-SFT/vae \
  --prompt "a red fox in the snow" --width 512 --height 512 --seed 42 --output fox.png

# the original repository
rlx-moss-image --model-dir MOSS-Image-SFT --prompt "a red fox in the snow" --output fox.png

# editing
rlx-moss-image --model-dir MOSS-Image-SFT --lora moss_image_edit_lora_rank_64_bf16.safetensors \
  --image fox.png --guidance 4 --prompt "Change the color of the fox to blue." --output blue.png

# colour and depth maps
rlx-moss-image --model-dir MOSS-Image-Base --lora moss_image_color_depth_control.safetensors \
  --color-map color.png --depth-map depth.png --prompt "a red ball on a table" --output ball.png
```

```rust
use rlx_moss_image::{Files, MossImage, Request};
use rlx_runtime::Device;

let model = MossImage::open(Files::in_dir("MOSS-Image-SFT".as_ref()), Device::Cpu)?;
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

Published weights at 256x256. The reference runs in f32 on the dequantized values of
the same files: the text encoder with transformers, the autoencoder with diffusers, the
transformer with a transcription in `scripts/moss_image_dump_reference.py`. On a small
random model the transcription equals the published pipeline bit for bit, and ComfyUI's
model, also with references and maps, to 9e-6.

| Part | File | Largest | RMS |
|---|---|---|---|
| Text encoder | `Qwen3.5-9B-Q3_K_S.gguf` | 1.0e-6 | 1.4e-6 |
| Text encoder | `Qwen3.5-9B-UD-IQ2_XXS.gguf` | 3.7e-6 | 4.8e-6 |
| Transformer, one step | `MOSS-Image-SFT-UD-Q3_K_XL.gguf` | 3.0e-6 | 1.3e-6 |
| Transformer, latent image after 10 steps | the same | 1.0e-4 | 4.5e-5 |
| With the edit LoRA, after 8 steps | the same | 7.6e-6 | 5.2e-6 |
| With the control LoRA, after 8 steps | the same | 7.5e-5 | 9.8e-6 |
| Autoencoder of MOSS-Image, decoding / encoding | `vae` | 2.7e-6 / 6.5e-7 | 4.5e-7 / 5.8e-7 |
| Full autoencoder, decoding / encoding | `flux2-vae.safetensors` | 2.3e-6 / 5.2e-7 | 5.3e-7 / 5.7e-7 |
| One block, after 4 steps | `moss_image_sft_bf16.safetensors` | 8.9e-6 | 7.3e-6 |
| One block, after 4 steps | `moss_image_sft_int8_convrot.safetensors` | 9.3e-6 | 7.3e-6 |

"One block" is the published file cut to its embedders and the first of the 42 blocks.

From prompt to picture with the command line, seed 42, 256x256, with a negative prompt and the
GGUF files above, on a machine shared with other heavy jobs, 6 threads and no tuned BLAS:

| Run | Largest pixel difference | Values that differ | Time per step | Peak memory |
|---|---|---|---|---|
| 10 steps, "A red fox sitting in fresh snow next to a wooden sign that reads "RLX", soft morning light" | 1 of 255 | 0.16 % | 11 to 19 s | 3.0 GB |
| Edit of that picture, 8 steps, "Change the color of the fox to bright blue. ..." | 1 of 255 | 0.013 % | 16 to 21 s | 4.6 GB |
| Colour and depth map of a ball, 8 steps | 1 of 255 | 0.025 % | 16 to 49 s | 3.9 GB |

The pictures show what was asked for, the sign with its letters, and the ball where the
maps have it. The first run took 303 s: text 118 s, loading the transformer 25 s, decoding 3 s.

The same prompt at 512x512 with 20 steps took 1166 s and 3.0 GB: text 88 s, loading 56 s, a step 38
to 75 s, decoding 8 s. The picture is right to the eye; it was not compared with the reference.

The keys and values of the reference pictures are kept for all blocks: 4.2 GB for each at the default
size of 1024x1024 pixels, less with `--image-size`. With one of 864x864 and the edit LoRA, a step of
a 256x256 picture peaked at 6.9 GB.

The ids of the published tokenizer and of the vocabulary in the GGUF are those of transformers
for all prompts tried.

```bash
cargo test --release -p rlx-moss-image    # small models, no downloads

RLX_MOSS_IMAGE_DIR=DIR cargo test --release -p rlx-moss-image --test checkpoint -- --nocapture
```

`tests/checkpoint.rs` says which files `DIR` holds. Tests whose files are not there print a note
and pass.

## Gaps

- ComfyUI also knows edit LoRAs made with ai-toolkit, for which the text encoder sees the
  pictures and the positions differ. Editing with one is refused if the file's metadata names
  ai-toolkit; with a LoRA that does not say it is for editing, a line in the log says so.
- The transformers of the original repositories and the whole ComfyUI files have not been run, only
  the first block of the ComfyUI files. The original layout is tested with small models.
- MOSS-Image-Base has not been run, and the control LoRA, made for Base, was run on SFT.
- The published setting of 50 steps at 1024x1024 has not been run.
- The control LoRA comes with no code of its authors that could be read; ComfyUI is the reference.
- The text encoder graph is this crate's own, because `rlx-qwen35` has no way to get the hidden
  states from packed weights; only its settings are used.
- Only the CPU backend has been run. The other backend features only forward to `rlx-runtime`.
