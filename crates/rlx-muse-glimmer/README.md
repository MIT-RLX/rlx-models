# rlx-muse-glimmer

Muse Glimmer 1.0 and 1.5 (30B) on RLX: text, pictures and videos in, text and function calls out.

- Language model: 52 layers of width 6656. Three layers of four attend to the last 2048 tokens with
  rotary positions, the fourth to all tokens without positions.
- Encoder: a ViT of 50 layers with patches of 14 pixels and windows of 32 x 32 patches, then a
  projector that makes one token of 2 x 2 patches.
- Preprocessing: pictures up to 4096 tokens, videos at 2 frames per second in pairs of frames.
- Chat template and tokenizer of the release, with reasoning, functions and streaming.

## Files

| Release | Repository | Revision |
|---|---|---|
| 1.5 | `meta-models/Muse-Glimmer-1.5-30B` | `4bc2b405` |
| 1.5 GGUF | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `916bf4e6` |
| 1.5 GGUF, 2 bits | `magnitudedev/Muse-Glimmer-1.5-30B-GGUF` | `a0b873f5` |
| 1.0 | `meta-models/Muse-Glimmer-30B` | `1b461a26` |
| 1.0 GGUF | `meta-models/Muse-Glimmer-30B-GGUF` | `b44f1072` |

All are Apache-2.0. `--model` takes a repository (`config.json`, safetensors, `tokenizer.json`,
`chat_template.jinja`) or the GGUF file of the language model, which brings its own tokenizer and
template; `--mmproj` takes the GGUF file of the encoder. Weights stay in the precision of the file.

1.5 differs from 1.0 in the encoder: its position table is read at (row, column), and the patches of
a video are averaged 2 x 2, so a pair of frames takes a quarter of the tokens. The mmproj file of
1.0 holds the sum of the two patch embeddings and therefore takes pictures only.

## Use

```sh
rlx-muse-glimmer --model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf \
  --image cat.jpg --prompt "What is in this picture?" --max-image-tokens 512

rlx-muse-glimmer --model Muse-Glimmer-1.5-30B --chat --effort low
```

`--help` lists all options. A video is a directory of frames (`--video DIR --video-fps 24`), of
which only those the model sees are read.

```rust
let files = Files { model: "model.gguf".into(), vision: Some("mmproj.gguf".into()), ..Files::default() };
let mut chat = Chat::open(&files, Device::Cpu)?;
let question = Message::user(vec![
    Part::Picture(Picture::open("cat.jpg".as_ref())?),
    Part::Text("What is in this picture?".into()),
]);
let answer = chat.answer(&[question], &Options::default(), &mut |_to, text| {
    print!("{text}");
    true // false stops the model
})?;
```

`answer.message()` is the answer as a message for the next turn, with its reasoning and function calls.
`Vision` and `Text` are the two networks by themselves; `Text::read` takes embeddings.

## Checks

Reference: transformers 5.27.1, which implements 1.0. The two differences of 1.5 are added in
`scripts/muse_glimmer_dump_reference.py` after sglang (PR 59492) and llama.cpp (PR 35153).
Errors are relative to the largest reference value. CPU only.

Tiny random models (`cargo test -p rlx-muse-glimmer`):

| Part | Largest error |
|---|---|
| Encoder, 1.0, 1.5 and mmproj GGUF, three grids and a video | 5.5e-6 |
| Language model, 1.0, 1.5 and GGUF; whole prompts, token by token, uneven pieces | 1.3e-5 |
| Preprocessing: 400 sizes, 400 frame selections, 3 pictures | same sizes and pixels |
| Chat format: 6 conversations for each release | same text |
| Picture, video and question through everything, 24 greedy tokens | same tokens |

Published weights (`tests/real.rs`; its head says how to run it). Machine: Xeon W-2140B, 6 threads,
shared with other jobs, so times are rough. "Largest" is the largest error, "rms" the error of all
values together.

| Weights | Input | Largest | Rms | Time | Memory |
|---|---|---|---|---|---|
| Encoder 1.5, INT4 mmproj | 44 x 30 patches, 330 tokens | 7.2e-4 | 1.3e-4 | 11 to 19 s | 2.0 GB |
| | pair of frames, 48 x 32 patches, 96 tokens | 7.8e-4 | 2.1e-4 | 18 s | 2.0 GB |
| | 90 x 60 patches, 1350 tokens | 3.3e-3 | 2.0e-4 | 62 s | 3.4 GB |
| | 156 x 104 patches, 4056 tokens | not compared | | 16 min | 4.5 GB |
| Encoder 1.0, Q4_K_M mmproj | 44 x 30 patches | 1.4e-4 | 5.1e-5 | 15 s | 1.7 GB |
| Language model 1.5, Q4_K, first 4 layers | 2200 tokens, 9 places | 1.4e-5 | 1.1e-5 | see below | 2.6 GB |
| Language model 1.5, IQ2_XXS, first 8 layers | 2200 tokens, 11 places | 5.4e-6 | 5.2e-6 | see below | 2.5 GB |

The encoder errors are rounding: against transformers in 64-bit floats, the first picture is off by
6.2e-4 (rms 1.2e-4) here and by 2.0e-4 (rms 5.5e-5) in transformers with 32-bit floats. Loading and
compiling are not in the times. The time grows faster than the square of the patches for large pictures;
`--max-image-tokens` limits it.

The language model files were cut to their first layers and first 32768 tokens. With Q4_K the 4
layers read 1547 tokens in 28 s and then took 0.11 to 0.23 s for each token.

The whole 1.5 model, all 52 layers of the 8.6 GB IQ2_XXS file with the INT4 mmproj file, answered two
questions, without sampling. The answers are right; they were not compared with a reference.

| Question | Encoder | Prompt | Answer | Memory |
|---|---|---|---|---|
| The capital of France (stopped after 40 tokens, in its reasoning; CPU shared with a build) | | 164 tokens, 358 s | 6.5 s for a token | 14.9 GB |
| The two shapes in a drawn picture, and their colors | 12 s | 264 tokens, 181 s | 86 tokens, 2.8 s for each | 15.0 GB |

The tokenizer and template in the GGUF file of 1.5 gave the same tokens as `tokenizer.json` for 286
texts, among them every code point below U+3000.

## Not done

- The whole published language model was run with the IQ2_XXS file of 1.5 only, and its logits were
  compared with transformers for the first layers only. The 15.7 GB Q4_K file and the safetensors
  files were not run whole.
- Large and small grids of the real encoder were compared with a photograph and its enlargement
  only, and the 1.0 language model on tiny weights only.
- No GPU backend was run.
- Pictures are resized as transformers does it. The engines that serve 1.5 resize with Pillow, which
  can differ by a level or so.
- Videos come as frames; there is no decoder for video files. The patches of a whole video are in
  memory at once, by calculation 5.8 GB for the most 1.5 takes (600 frames of 256 tokens a pair).
- No speculative decoding with the assistant (DFlash) model.
