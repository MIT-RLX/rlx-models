# rlx-wan

**Wan 2.1 and Wan 2.2** (Wan-AI, Apache-2.0) text-to-video and image-to-video for RLX, all native:
the UMT5-XXL text encoder, the video transformer, both causal video autoencoders, the UniPC and
Euler flow schedulers and classifier-free guidance. Clips are written as PNG frames or as an
uncompressed AVI, with no C library.

| model | task | transformer | autoencoder | state |
|---|---|---|---|---|
| Wan2.1-T2V-1.3B | text to video | one, 30 blocks of 1536 | 2.1: 16 channels, stride 4 x 8 x 8 | run on published weights |
| Wan2.1-T2V-14B | text to video | one, 40 blocks of 5120 | 2.1 | names and shapes checked, never run |
| Wan2.2-T2V-A14B | text to video | high-noise and low-noise experts | 2.1 | names and shapes checked, never run |
| Wan2.2-I2V-A14B | first frame and text to video | high-noise and low-noise experts | 2.1 | names and shapes checked, never run |
| Wan2.2-TI2V-5B | text, or first frame and text, to video | one, 30 blocks of 3072, a timestep per frame | 2.2: 48 channels, stride 4 x 16 x 16 | run on published weights, Q2_K only |

"Names and shapes checked" means every tensor of the published files was compared with the tensors
this crate expects, from the file headers alone. The architecture of every row is also compared with
diffusers on tiny random weights.

## Quick start

```bash
cargo run --release -p rlx-wan -- \
  --prompt "A red fox walks through a snowy pine forest" \
  --transformer Wan2.1-T2V-1.3B-Q4_K_M.gguf \
  --text-encoder umt5-xxl-encoder-Q3_K_S.gguf \
  --vae wan_2.1_vae.safetensors \
  --width 832 --height 480 --frames 33 -o fox.avi

# A14B: both experts; --image for the image-to-video pair
cargo run --release -p rlx-wan -- --prompt "..." --image first.png \
  --transformer wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors \
  --transformer-low wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors \
  --text-encoder umt5_xxl_fp8_e4m3fn_scaled.safetensors \
  --vae wan_2.1_vae.safetensors -o clip.avi

# a diffusers directory
cargo run --release -p rlx-wan -- --model-dir Wan2.2-TI2V-5B-Diffusers --prompt "..." -o frames/
```

`-o` takes `.avi` (uncompressed RGB, 4 GB at most), a directory (one PNG per frame) or, for one
frame, `.png`. Whether the outputs can be written is checked before sampling; a directory with frames
of a longer clip is refused. `--help` lists every flag. The number of frames is a multiple of 4 plus 1; width and
height are multiples of 16 (32 for the 5B model), 832x480 by default whatever the shape of `--image`.
The picture is turned as its EXIF data say, scaled to cover the size and cropped to its middle; a log
line says so when something is cut off.

```rust
use rlx_wan::{Options, Request, WanPaths, WanPipeline};

let paths = WanPaths {
    transformer: "Wan2.1-T2V-1.3B-Q4_K_M.gguf".into(),
    text_encoder: "umt5-xxl-encoder-Q3_K_S.gguf".into(),
    vae: "wan_2.1_vae.safetensors".into(),
    ..WanPaths::default()
};
let pipe = WanPipeline::open(paths, Options::default())?;
let request = Request {
    prompt: "a red fox walking through snow".into(),
    frames: 33,
    ..Request::default()
};
let video = pipe.generate(&request, &mut |line| eprintln!("{line}"))?;
video.save_avi("fox.avi".as_ref())?;
```

What a request leaves open comes from `scheduler_config.json` and `model_index.json` of a model
directory, else from the settings of the original repository:

| | steps | shift | guidance | boundary | fps |
|---|---|---|---|---|---|
| Wan 2.1 T2V | 50 | 3 up to 832x480, else 5 | 5 | | 16 |
| T2V-A14B | 40 | 12 | 4 high, 3 low | 0.875 | 16 |
| I2V-A14B | 40 | 5 | 3.5 | 0.9 | 16 |
| TI2V-5B | 50 | 5 | 5 | | 24 |

A seed gives the noise of a PyTorch CPU generator.

## Files

Both the diffusers layout and the single-file layout (Comfy-Org, GGUF) are read, for each component.
A tensor that is missing, unexpected or misshapen is an error that names it.

| file | repository | revision |
|---|---|---|
| `Wan2.1-T2V-1.3B-Q4_K_M.gguf` | samuelchristlie/Wan2.1-T2V-1.3B-GGUF | 5a512b15fc35d1b67a074cfe55a591be9e9ef9b5 |
| `umt5-xxl-encoder-Q3_K_S.gguf` | city96/umt5-xxl-encoder-gguf | b535255bee98c2b0a59ea7c0ae2dcd0c6657b3b7 |
| `split_files/vae/wan_2.1_vae.safetensors` | Comfy-Org/Wan_2.2_ComfyUI_Repackaged | 5df3a4a3ed0628002308022198249dbbbd045d09 |
| `split_files/vae/wan2.2_vae.safetensors` | Comfy-Org/Wan_2.2_ComfyUI_Repackaged | 5df3a4a3ed0628002308022198249dbbbd045d09 |
| `Wan2.2-TI2V-5B-Q2_K.gguf` | QuantStack/Wan2.2-TI2V-5B-GGUF | 57437632ddd08bdcbd1508c866aa22e126ed51d2 |

Number formats: F32, F16, BF16, `fp8_e4m3fn`, Comfy's `fp8_scaled`, and the GGUF block formats rlx
reads. Weights stay in their stored format in memory. `int8_convrot`, `int8_tensorwise` and nvfp4
files are refused: use the GGUF or fp8_scaled file of the same model.

A GGUF text encoder and the safetensors files of Comfy-Org bring their tokenizer. For any other give
`--tokenizer` a `spiece.model` or `tokenizer.json`.

## Memory

The scores of an attention op are computed for as many tokens at a time as fit 1 GB, because rlx's CPU
backend holds them all at once: a clip of 832x480 and 81 frames has 32760 tokens, whose scores would
take 51 GB with the 12 heads of the 1.3B model. With a tiny random model of 2 heads at 832x480, one step
and the decoding of 57 frames peaked at 1.1 GB instead of 4.2 GB, with equal latents, and 81 frames at
1.1 GB. This 1 GB comes on top of the weights and activations of a step.

The text encoder, the transformer and the autoencoder are loaded one after another, and so are the two
experts of an A14B pair. The text encoder runs in groups of layers (`--text-mb`, 1024 by default), so
its weights are never all in memory. The transformer is a chain of graphs of at most `--graph-mb` of
weights each (2048 by default); smaller graphs lower the peak while loading.

On the CPU the command line turns off rlx's f32 copies of packed weights unless
`RLX_DEQUANT_CACHE` or `RLX_DEQUANT_CACHE_MAX_BYTES` is set: 5.6 GB for the 1.3B model, and not faster
at video token counts. A program that uses the library sets the variable itself.

The autoencoder works through the clip a latent frame at a time, one residual block per graph, with a
cache of the frames its causal convolutions still need. Its memory grows with the frame size, not with
the length of the clip; the finished 8-bit frames are held until they are written. There is no spatial
tiling. Decoding with the Wan 2.1 autoencoder
peaked at 2 GB for 416x240 and 8.8 GB for 832x480.

## Measured

CPU backend, 4 threads of an x86-64 machine that was running other jobs (load 40 to 60 on 16 cores), so
the times are upper bounds. Errors are the largest difference divided by the largest reference value.

End to end, from the prompt with the command line: Wan2.1-T2V-1.3B Q4_K_M, UMT5-XXL Q3_K_S, 416x240, 5
frames, 12 UniPC steps, guidance 5, shift 3, seed 0, `--text-mb 512 --graph-mb 256`. It shows the fox of
the prompt walking in snow. Against the same run in diffusers the final latents differ by 2.7e-4 (2.2e-5
in RMS) and the frames by at most one level of 255, in 0.05 % of the values.

| stage | time |
|---|---|
| text encoder, 21 + 126 tokens | 99 s |
| loading the transformer | 34 s |
| a step (2 forward passes of 780 tokens) | 43 to 100 s |
| decoding | 75 s |
| all | 1018 s, 2.4 GB peak resident memory |

| published weights | compared with | size | largest error |
|---|---|---|---|
| UMT5-XXL Q3_K_S, prompt and negative prompt | transformers, dequantized layers | 21 and 126 tokens | 4.0e-6 |
| token ids from the GGUF, `spiece.model` and `tokenizer.json` | transformers | 8 texts | equal |
| 1.3B Q4_K_M, first step | diffusers, dequantized blocks | 780 tokens | 8.2e-7 |
| 1.3B Q4_K_M, 12 steps with guidance | diffusers | 416x240x5 | 2.1e-4 |
| Wan 2.1 autoencoder (BF16), decode | diffusers | 416x240x5 | 5.7e-6 |
| Wan 2.1 autoencoder (BF16), encode | diffusers | 416x240x5 | 7.6e-7 |
| Wan 2.2 autoencoder, decode | the original repository's `vae2_2.py` | 160x96x5 | 1.6e-6 |
| Wan 2.2 autoencoder, encode | the same | 160x96x5 | 1.0e-6 |
| TI2V-5B Q2_K, one pass with a timestep per frame | diffusers, dequantized blocks | 320x192x5 | 1.4e-5 |

The 5B model was also run whole, from ready-made text states: Q2_K, 512x320, 5 frames, 12 steps, 604 s,
6.4 GB peak. The picture is not usable: an orange blur over snow. diffusers makes the same one from this
file (latents 1.5e-2 apart, 6.2e-3 in RMS; frames 0.27 levels apart on average, 18 at most). Which of the
strong quantization and the small size is to blame was not tested, and no better file was tried. Part of
the distance is the model's own: moving the input of diffusers by 1e-6 moves one pass by 5.3e-6.

On tiny random weights, all five models: transformers 1.1e-6, autoencoders 3.2e-6, UMT5 1.6e-6, noise
schedules 3.0e-7, latents of whole pipelines 9.7e-6, pixels within one level. F16, BF16, fp8_scaled and
Q8_0 storage agree with the dequantized f32 weights to 6.6e-7.

## Tests

```bash
cargo test --release -p rlx-wan
```

needs no network. The fixtures (0.5 MB) come from diffusers 0.43.0, transformers 5.27.1 and the headers
of the published files, through `scripts/wan_dump_reference.py`.

The tests on published weights print SKIP unless `WAN_REAL_DIR` names a directory with the files under
these names: `t2v-1.3b.gguf`, `ti2v-5b.gguf`, `umt5.gguf`, `tokenizer/` (from
Wan-AI/Wan2.1-T2V-1.3B-Diffusers), `vae21.safetensors`, `vae22.safetensors`, and the outputs of the
reference script next to them:

```bash
S=scripts/wan_dump_reference.py
python $S text text_ref.safetensors umt5.gguf tokenizer "PROMPT" "NEGATIVE PROMPT"
python $S dit t2v_ref.safetensors text_ref.safetensors t2v-1.3b.gguf CONFIG.json \
  --size 416x240x5 --steps 12 --guidance 5 --shift 3 --stream
cp t2v_ref.safetensors vae21_in.safetensors      # decode what was sampled
python $S vae vae21_ref.safetensors vae21.safetensors vae21_in.safetensors
RLX_DEQUANT_CACHE=0 WAN_REAL_DIR=$PWD cargo test --release -p rlx-wan --test real_parity -- --nocapture
```

`CONFIG.json` is the transformer's `config.json` in the diffusers repository.

## Status

Proven on published weights: Wan2.1-T2V-1.3B from prompt to clip, and each part of Wan2.2-TI2V-5B.

Not proven on published weights:

- The 14B and A14B transformers. Their files were checked by name and shape only; the switch between the
  two experts, the image conditioning and the presets are compared with diffusers on tiny weights.
- A good picture from the 5B model, and its image-to-video route.
- Any device but the CPU. The graphs are ordinary rlx graphs, but no GPU was available.
- The published sizes: no clip of 480p or 81 frames was made. Expect hours on a CPU.

Not supported, and refused with an error:

- Wan2.2-Animate, S2V, VACE, Fun control, Fun camera and Fun inpaint of the 5B model. The Fun inpaint
  file of the A14B model has the same tensors as image-to-video and cannot be told apart.
- Wan 2.1 image-to-video and first-last-frame models, which need a CLIP image encoder.
- `int8_convrot`, `int8_tensorwise` and nvfp4 files.

Missing: tiled autoencoding, LoRA, several first frames, a flag to decode the file of `--save-latents`, ftfy's repair of wrongly decoded text and the
rarer HTML entities in prompts. HTML escapes nested more than 34 deep are not fully undone. A single expert of the A14B text-to-video pair has the shapes of Wan 2.1
14B and runs as that model, without a warning.
