# rlx-caramel

Rust port of [Caramel-2](https://huggingface.co/naklecha/caramel-2), an expressive
English text-to-speech model of 1.1B parameters. Two language models steer a flow
transformer that makes 160 ms of latents at a time from noise, and a causal vocoder
turns them into 48 kHz audio. It runs as rlx graphs from quantized weights and hands
out audio while the rest is being made.

It has two voices, six tones, pause marks, streaming, and the choice of the best of
up to four takes, with the noise, the rules and the mastering of the published code.

## Checkpoint

From [`naklecha/caramel-2`](https://huggingface.co/naklecha/caramel-2), revision
`c9d3330b16626cbbf49339387c67386326aed792`:

| File | Bytes | |
|---|---|---|
| `config.json` | 4,171 | needed |
| `tokenizer.json` | 3,676,772 | needed |
| `voices.safetensors` | 1,789,343 | needed |
| `vocoder.safetensors` | 182,957,428 | needed |
| `model.safetensors` | 2,201,743,416 | needed, or one of the two below |
| `model.q8.gguf` | 1,193,665,920 | made by `--quantize q8` |
| `model.q4k.gguf` | 759,842,176 | made by `--quantize q4k` |

The first weights file found is used, in the order q8, q4k, safetensors.
`model.safetensors` is quantized to 8 bits when it is loaded. `--precision` q8, q4k or
float skips the files quantized otherwise, and quantizes `model.safetensors` to that or
keeps it in f32. A quantized file gives the same result as quantizing at load, and
with it the 2.2 GB are not needed: 1.38 GB in all with q8, 0.95 GB with q4k. The
quantized files are not published anywhere; make them once and host them.

The transformers' matrices and the embedding are quantized, and stay so in memory.
q4k has 4 bits, and 8 for the flow transformer.

## Usage

```bash
rlx-caramel --model caramel-2 --quantize q8
rlx-caramel --model caramel-2 --text "Hey, um... is this on? <p:500> Oh, good." --out out.wav
rlx-caramel --model caramel-2 --voice caramel-2-male --tone happy --text "You came!"
rlx-caramel --model caramel-2 --stream --text "One quick take."
```

```rust
use rlx_caramel::{Caramel, Options, Tone};
use rlx_core::AssetSource;
use rlx_runtime::Device;

let mut tts = Caramel::from_source(&AssetSource::from_path("caramel-2"), Device::Cpu)?;
// The best of four takes of 16 steps, mastered, like the published generate().
let opts = Options { tone: Tone::Serious, ..Options::default() };
let audio = tts.speak("The door is locked.", Some("caramel-2-male"), &opts)?;
// One take of 7 steps in blocks of 320 ms, like the published stream().
tts.speak_streaming("Hello there.", None, &mut |block| {
    play(block); // at tts.sample_rate()
    true         // false stops
})?;
```

- Tones: `normal`, `thinking`, `happy`, `excited`, `serious`, `shout`.
- Pauses: `<p:200>`, `<p:500>` and `<p:900>` in the text. By the model card they are
  hints, and the length varies.
- Write numbers out as words. The text is not normalized, as in the published code.
- A text over 100 tokens (`max_tokens`) is cut at sentences, then clauses, then words,
  and spoken piece by piece. A pause mark stays with the words before it, or at the start
  with those after it, even if that makes a piece longer. The published code speaks any text in one go, and its
  card advises to split. A shorter text is not touched.
- The published code sends finished audio through Opus when `ffmpeg` is installed.
  This crate does not.

## Parity

The published code is written for MLX, which runs on a Linux CPU too (`mlx[cpu]`
0.32.5), so the reference is the published `caramel.py` itself, commit
`f44268ee688ffb1d857c65905e0e35a5e5dd30f8` of its
[repository](https://github.com/naklecha/caramel-2), run in f32 instead of bf16.
`scripts/caramel_dump_reference.py` does that, with the linear layers handed to
OpenBLAS for speed. Errors are relative to the largest reference value.

| Published checkpoint, three texts | float | q8 | q4k |
|---|---|---|---|
| language models, given the reference's patches | 5.6e-7 | 4.6e-3 | 2.3e-2 |
| stop scores | 1.4e-6 | 5.5e-2 | 4.7e-1 |
| flow, given the reference's states | 1.3e-5 | 3.7e-1 | 3.7e-1 |
| vocoder, given the reference's latents | 6.3e-6 | 6.3e-6 | 6.3e-6 |
| patches made, the reference 22, 22 and 6 | 22, 22, 6 | 21, 22, 6 | 21, 21, 6 |

- With float weights, each patch feeding the next, the audio is within 1.2e-5 and
  1.9e-4 of the reference for two texts and 7.1e-2 for the third, where the error
  grows from 2e-6 at the first patch to 7e-2 at the sixteenth and then shrinks. A take
  of 16 steps stays within 8e-4.
- 5,000 random texts and the script's own give the published tokens.
- Tiny random models cover both voices, takes side by side, stopping, one and two key
  heads, and the long rope factors: latents within 4e-6, streamed audio within 3.4e-5.
  The noise is MLX's to the bit, and mastering and the choice of takes match.

Word error rate of `openai/whisper-base` on 12 sentences (148 words), one take of 7
steps each, as `speak_streaming` makes them:

| Published code, f32 | q8 | q4k |
|---|---|---|
| 8.8% | 8.8% | 12.2% |

Some errors are only spelling: "7.30" for "seven thirty", "seashells" for "sea
shells". Most others are an extra or wrong word at the start of a sentence, and the
published code makes them too ("Each she sells"). The best of four takes was tried
with q8 on three sentences only: one wrong word and one compound in 34 words.

```bash
cargo test --release -p rlx-caramel
RLX_CARAMEL_DIR=caramel-2 RLX_CARAMEL_REFERENCE=reference.safetensors \
  cargo test --release -p rlx-caramel published -- --nocapture
```

`RLX_CARAMEL_PRECISION` is `float` (6.8 GB of memory), `q8` or `q4k`, and
`RLX_CARAMEL_TEXT` checks tokens.

## Speed

Xeon W-2140B, 8 cores at 3.2 GHz, on a shared machine that was never idle, so the
numbers are noisy.

| | Speed | First audio | Memory |
|---|---|---|---|
| native, q8, one take of 7 steps | 0.20–0.23× real time | 1.6–1.9 s after loading | 2.6 GB |
| native, q4k, the same | 0.19× | 2.8 s | 1.75 GB |
| native, q8, the best of four takes of 16 steps | 0.03× | when finished | 3.1 GB |
| wasm in node, one thread, q4k, 7 steps | 0.02× | 18 s | 2.0 GB of wasm memory |

**It does not reach real time on this machine.** Under heavy load it was ten times
slower still. Most of the time goes to the flow transformer: 12 layers over 22 rows, six times for
each 160 ms.

In wasm the audio had the native length and differed by at most 4e-5 per sample
("Hello there." with q8 and with q4k), of which up to 1.5e-5 is the rounding of the
native WAV file. q8 took 3.1 GB of the 4 GB that wasm32 can address. A page would
fetch 0.95 GB with q4k and wait 46 s for each second of speech, so it works there but
is of no practical use.

## Status

- Run on the CPU only, natively and in node. No GPU backend and no browser was tried.
  The library type-checks for Android and iOS; it has not run on a phone.
- q4k keeps the flow transformer at 8 bits. With all of it at 4 bits, "Yes." came out
  three seconds long instead of one.
- English only, two voices, no voice cloning: the checkpoint has no more.
- A stream is one take and is not mastered, as published.

## Licences

This crate is GPL-3.0-only. It is a port of the inference code of Caramel-2 by
[Cloudy](https://cloudy.so), Apache-2.0 ([`LICENSE-caramel`](LICENSE-caramel),
[`NOTICE`](NOTICE)). The weights and voices are Apache-2.0 too, distilled from
VoxCPM2 by OpenBMB. Whoever passes them on, quantized or not, must keep the
`NOTICE` and credit Cloudy. No weights or voices are in this repository.
