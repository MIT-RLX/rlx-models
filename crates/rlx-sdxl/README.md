# rlx-sdxl

Stable Diffusion XL: text to image and image to image, on [RLX](https://github.com/MIT-RLX/rlx).
The reference is `StableDiffusionXLPipeline` and its image-to-image sibling in diffusers 0.43.

- the UNet of the base model and of the refiner, told the size and the crop of the picture
- both text encoders (CLIP ViT-L, OpenCLIP bigG), prompts for each, `clip_skip`
- the autoencoder in f32, the original one or the one fixed for f16
- Euler, Euler ancestral, DPM-Solver++ 2M (with Karras' noise levels or without) and LCM; leading,
  trailing and even spacing; models that predict noise, velocity or the image; zero terminal SNR
- classifier-free guidance, negative prompts, guidance rescale
- LoRA files of kohya's trainer (with the block names of diffusers or of the original code), of
  diffusers with PEFT and before it, for the UNet and the text encoders, with convolutions
- the few-step models: SDXL-Lightning, LCM-LoRA, SDXL-Turbo
- repositories in the diffusers layout and single files; f16 weights stay f16 in memory

## Use

```sh
# A repository in the diffusers layout. .safetensors only; with fp16 and full files the full are read.
rlx-sdxl --model stable-diffusion-xl-base-1.0 --prompt "a red fox in fresh snow" --output fox.png

# A single file. These have no tokenizer: name a directory with CLIP's vocab.json and merges.txt.
rlx-sdxl --model sd_xl_base_1.0.safetensors --tokenizer tokenizer \
    --scheduler dpm++2m --karras --steps 25 --guidance 6 \
    --prompt "a red fox in fresh snow" --negative-prompt "blurry" --output fox.png

# SDXL-Lightning: the number of steps is that of the file.
rlx-sdxl --model sd_xl_base_1.0.safetensors --tokenizer tokenizer \
    --lora sdxl_lightning_4step_lora.safetensors --scheduler euler --spacing trailing \
    --steps 4 --guidance 1 --prompt "a red fox in fresh snow" --output fox.png

# From a picture, and with the refiner for the last fifth of the way.
rlx-sdxl --model stable-diffusion-xl-base-1.0 --image in.jpg --strength 0.6 --prompt ... --output out.png
rlx-sdxl --model stable-diffusion-xl-base-1.0 --refiner stable-diffusion-xl-refiner-1.0 --prompt ... --output out.png
```

`rlx-sdxl --help` lists all options. In Rust:

```rust,no_run
use rlx_sdxl::{Files, Hold, Request, Sdxl};
# fn main() -> anyhow::Result<()> {
let files = Files {
    model: Some("stable-diffusion-xl-base-1.0".into()),
    ..Files::default()
};
let mut log = |line: &str| eprintln!("{line}");
let model = Sdxl::open(&files, None, Hold::Stored, rlx_runtime::Device::Cpu, &mut log)?;
let request = Request {
    prompts: vec!["a red fox in fresh snow".into()],
    steps: 30,
    ..Request::default()
};
let pictures = model.generate(&request, &mut log)?;
# Ok(())
# }
```

## Checkpoints

| Repository | Revision | Licence | Read |
|---|---|---|---|
| stabilityai/stable-diffusion-xl-base-1.0 | `4621659` | openrail++ | both layouts |
| stabilityai/stable-diffusion-xl-refiner-1.0 | `5d4cfe8` | openrail++ | both layouts |
| madebyollin/sdxl-vae-fp16-fix | `207b116` | MIT | both files, with `--vae` |
| ByteDance/SDXL-Lightning | `c9a24f4` | openrail++ | the LoRAs, the UNets with `--unet`, the single files |
| latent-consistency/lcm-lora-sdxl | `a18548d` | openrail++ | with `--lora` and `--scheduler lcm` |
| stabilityai/sdxl-turbo | `7115331` | non-commercial | the single file; Euler ancestral, trailing, no guidance |

## Measured

On a CPU with 6 threads, other jobs running beside it, against diffusers 0.43 (f32 arithmetic on the
same f16 weights). `sd_xl_base_1.0.safetensors`, the same seed for both. Errors are the largest
difference over the largest value.

| | A: 1024 x 1024 | B: 768 x 768 | C: 768 x 512 |
|---|---|---|---|
| | SDXL-Lightning LoRA, Euler, 4 steps, no guidance | DPM-Solver++ 2M Karras, 12 steps, guidance 6, negative prompt | from picture A, Euler, strength 0.5 of 8 steps, guidance 5, f16-fix autoencoder |
| text, pooled text | 2.2e-7, 5.6e-6 | 2.2e-7, 5.6e-6 | 2.2e-7, 5.6e-6 |
| first UNet call | 2.1e-5 | 2.0e-6 | 2.1e-6 |
| encoder | | | 1.9e-4 |
| decoder | 9.0e-6 | 9.3e-6 | 1.9e-5 |
| latent image after all steps | 4.0e-3 | 4.3e-3 | 1.6e-3 |
| largest pixel difference of 255 | 3 (99.5 % equal) | 4 (99.4 % equal) | 1 (99.9 % equal) |
| seconds per step | 27 to 86 | 33 to 81 (two UNet calls) | 25 to 41 (two UNet calls) |
| memory at most | 7.1 GB | 5.9 GB | 5.7 GB |

A took 447 s from start to end, of which 132 s for loading the UNet and merging the LoRA. diffusers
needed 20 to 42 s for each UNet call of A, 18 to 24 s for each pair of B. The times are of a shared
machine: a second run of B, while it was slowed down as a whole, took 67 to 651 s per step.

Of the refiner, SDXL-Turbo, the LCM-LoRA and the Lightning UNets only the names and shapes of the
published files were checked; their arithmetic and that of the other schedulers is compared on
small models. No backend but the CPU has been run.

## What is different

- A negative prompt without guidance is an error; diffusers passes over it.
- A negative prompt for the second text encoder alone is used, with an empty one for the first;
  diffusers then takes zeros for both and passes over it.
- With trailing spacing diffusers takes one step more than asked for some numbers of steps (such as
  61); here the number is always the one asked for.
- The refiner reads the hidden states of the base model's second text encoder. Both repositories
  have the same one.
- Karras' noise levels are for Euler and DPM-Solver++; the others ignore them, as in diffusers.

## Not here

Inpainting and instruction-editing UNets, ControlNet, IP-Adapter, textual inversion, prompt weights
and prompts of more than 77 tokens (the rest is cut, with a message), separate size conditions for
the negative prompt, LoHa, LoKr and DoRA files, EDM models such as Playground 2.5, `.ckpt` files, and
other schedulers. Wrong settings, missing or unknown tensors and layers of a LoRA without a place
are errors. One picture is computed at a time.

## Tests

`cargo test -p rlx-sdxl --release` compares small random models with diffusers and transformers: the
fixtures are from `scripts/sdxl_dump_reference.py tiny`. With published weights:

```sh
python scripts/sdxl_dump_reference.py real ref.safetensors sd_xl_base_1.0.safetensors CONFIG_DIR --steps 20
SDXL_REFERENCE=ref.safetensors cargo test -p rlx-sdxl --release --test real -- --nocapture
```
