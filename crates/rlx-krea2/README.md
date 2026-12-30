# rlx-krea2

Text to image with [Krea 2](https://huggingface.co/krea/Krea-2-Turbo), Turbo and Raw: a
single-stream diffusion transformer of 28 layers (12.9 billion parameters), with Qwen3-VL-4B as
text encoder and the autoencoder of Qwen-Image. With LoRAs, one of which draws in the style of
given pictures. The networks run as rlx graphs.

The weights are under the
[Krea 2 Community License](https://huggingface.co/krea/Krea-2-Turbo/blob/main/LICENSE.pdf): it
allows commercial use only to companies below 1 million US dollars of yearly revenue, others need
a licence from Krea. Every user must keep to Krea's acceptable use policy and filter content; this
crate has no filter. Who passes the model on, or offers something that contains it, must also include
the licence and its notice and begin the name of the model with "Krea".

## What it does

- Text to image at multiples of 16 pixels.
- The schedules of Turbo (8 steps, no guidance) and Raw (28 steps, guidance 4.5), with a negative
  prompt. The guidance scale is Krea's: 0 is off, and it is one less than that of most models.
- LoRA files in the names of ComfyUI, AI-Toolkit and diffusers, with changes of biases. They are
  added to the outputs of the layers, so the transformer stays quantized.
- Reference pictures (`--reference`), for a LoRA that is trained with them, such as
  [`krea2_style_reference`](https://huggingface.co/ostris/krea2_turbo_style_reference).
- Several prompts and several seeds per run. A seed gives the noise it gives in diffusers with a
  CPU generator.
- Text encoder, transformer and autoencoder are loaded one after another. Matrices stay in the
  precision they are stored in, except f16: it is held in f32, or in bf16 with `--bf16`.

## Checkpoints

Each part is a directory in the diffusers layout or a single file.

| Files | Revision | Formats |
|---|---|---|
| [`Comfy-Org/Krea-2`](https://huggingface.co/Comfy-Org/Krea-2) | `588feaf955b08b9ac4723eeb751752ab045dba71` | all parts and the LoRAs: bf16, fp8, fp8_scaled, int8_convrot, nvfp4; `mxfp8` is an error |
| [`vantagewithai/Krea-2-Turbo-GGUF`](https://huggingface.co/vantagewithai/Krea-2-Turbo-GGUF) | `390847e2835c16bdf82303731e3d35b874760d89` | transformer |
| [`Qwen/Qwen3-VL-4B-Instruct-GGUF`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF) | `1cd86afb9a95c410a6038ab3b40d8b578c892266` | text encoder with its vocabulary; the `mmproj` file is the vision tower |
| [`krea/Krea-2-Turbo`](https://huggingface.co/krea/Krea-2-Turbo) and [`Krea-2-Raw`](https://huggingface.co/krea/Krea-2-Raw) | `98e0fe11`, `6b0ece7f` | diffusers layout; one must accept the licence on their pages |

The schedule is taken from `--model-dir`, or it is that of Turbo when the file name of
`--transformer` contains "turbo"; `--schedule` sets it. A text encoder that is not a GGUF needs
`--tokenizer`, the `tokenizer.json` of
[`Qwen/Qwen3-VL-4B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct).

## Usage

```bash
rlx-krea2 --transformer krea2_turbo-Q2_K.gguf --text-encoder Qwen3VL-4B-Instruct-Q4_K_M.gguf \
  --vae qwen_image_vae.safetensors --prompt "a red fox in the snow" \
  --width 512 --height 512 --output fox.png

# with a LoRA
rlx-krea2 ... --lora krea2_darkbrush.safetensors --lora-strength 0.8 --prompt ... --output fox.png

# in the style of a picture
rlx-krea2 ... --vision mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf \
  --lora krea2_style_reference.safetensors --reference style.png --prompt ... --output fox.png

# a repository in the diffusers layout
rlx-krea2 --model-dir Krea-2-Turbo --prompt "a red fox in the snow" --output fox.png
```

```rust
use rlx_krea2::{Files, Krea2, Request};
use rlx_runtime::Device;

let model = Krea2::open(Files::in_dir("Krea-2-Turbo".as_ref())?, Device::Cpu)?;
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

Published weights at 256x256. The reference is the code of diffusers 0.43.0 and transformers, run
in f32 on the dequantized values of the same files: the transformer in Q2_K (Turbo, the smallest
open GGUF), Qwen3-VL-4B in Q4_K_M with the Q8_0 `mmproj`, and the autoencoder.

| Part | Largest | RMS |
|---|---|---|
| Text encoder | 9.1e-7 | 1.3e-6 |
| Vision tower | 9.7e-6 | 5.9e-6 |
| Text encoder, with a picture | 1.3e-6 | 4.8e-6 |
| Transformer, one step | 8.3e-5 | 8.3e-5 |
| Transformer, latent image after 8 steps | 4.0e-3 | 1.0e-3 |
| The same with `krea2_darkbrush` at 0.8, one step | 7.9e-5 | 4.4e-5 |
| The same with `krea2_darkbrush` at 0.8, after 8 steps | 9.2e-5 | 2.6e-5 |
| With `krea2_style_reference` and a picture, one step | 3.2e-5 | 2.2e-5 |
| With `krea2_style_reference` and a picture, after 8 steps | 2.2e-4 | 4.0e-5 |
| Autoencoder, decoding | 1.4e-5 | 4.9e-7 |
| Autoencoder, encoding | 7.3e-7 | 3.4e-7 |

The transformer enlarges rounding: in the reference, a relative change of 1e-7 in the noise changes
the velocity after the first three blocks by 1e-5.

The picture from the command line, a fox with a sign, differs from the one of diffusers by 0.07
levels of 255 on average and 16 at most, and one with `krea2_style_reference` by 1 at most. With
`krea2_darkbrush`, compared from the states of the text encoder on, it is 1 at most.

Time and peak memory with those files, single runs in a VM with 16 virtual CPUs and 6 threads,
other work and no tuned BLAS. The last one ran while the host was slowed down several times over,
so its times say little:

| | A step | Decoding | In all, with loading | Peak memory |
|---|---|---|---|---|
| 256x256 | 21 to 76 s | 3.9 s | 441 s | 4.6 GB |
| 512x512 | 55 to 72 s | 7.0 s | 597 s | 4.9 GB |
| 256x256, in the style of a picture | 292 to 392 s | 18.0 s | 3171 s | 6.4 GB |

Small random models of every part and their pipelines (Turbo, Raw with guidance and a negative
prompt, several prompts, references, a LoRA) agree with diffusers and transformers, the pictures to
one level of 255.

```bash
cargo test --release -p rlx-krea2    # small models, no downloads

RLX_KREA2_DIR=DIR cargo test --release -p rlx-krea2 --test checkpoint -- --nocapture
```

`tests/checkpoint.rs` says which files `DIR` holds; `scripts/krea2_dump_reference.py` writes the
reference. Tests whose files are not there print a note and pass.

## Differences from the published code

- Prompts are not padded to 512 tokens. diffusers pads them and masks the padding, which gives the
  same picture.
- References are encoded to the mean of the autoencoder's distribution, as the ComfyUI node for the
  style LoRA does; its diffusers pipeline draws a sample.

## Gaps

- The repositories of Krea were not downloaded, as they ask for an account and consent. That their
  directories open is tested with small models in the same layout only.
- No Raw weights have been run; the Raw schedule and guidance were compared on small models.
- Of ComfyUI's transformers and text encoders in bf16, fp8, int8 and nvfp4, the names, shapes and
  formats were tested, on the published headers with zeros for values and two of the 28 layers of
  the transformer. The weights themselves have not been run.
- LoRAs in kohya's names (`lora_unet_...`), DoRA and LoKr are errors. The other eight style LoRAs of
  `Comfy-Org/Krea-2` have the names and shapes of `krea2_darkbrush`; only that one and
  `krea2_style_reference` have been run, not the Turbo LoRA.
- The `kv_cache` mode of the style pipeline, which computes the references once, is not
  implemented.
- Only the CPU backend has been run. The other backend features only forward to `rlx-runtime`.
