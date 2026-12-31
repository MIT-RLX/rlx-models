# rlx-phonon

Rust port of [Phonon](https://huggingface.co/gradium/phonon-31m-en), an English
text-to-speech model of 31M parameters: a small transformer predicts one 80 ms
latent frame at a time with a flow-matching head, and the Mimi decoder turns each
frame into 24 kHz audio. It runs as rlx graphs and hands out audio while the rest
is being made. It is built for browsers and phones: every file comes through an
`AssetSource`, and nothing uses threads, a clock or C code.

## Checkpoint

From [`gradium/phonon-31m-en`](https://huggingface.co/gradium/phonon-31m-en),
revision `a924866d9e6e2ad91fc3c797d3ef28587f021026`:

| File | Bytes | |
|---|---|---|
| `config.json` | 4,634 | needed |
| `tokenizer.model` | 65,045 | needed |
| `model.q8.gguf` | 64,512,352 | the default |
| `model.q4k.gguf` | 55,075,168 | instead of q8, smaller |
| `model.safetensors` | 102,823,920 | instead of q8, unquantized |
| `default-voice.safetensors` | 256,136 | the voice `default` |

A page fetches the first three and the voice, 64.8 MB. The first weights file
found is used, in the order q8, q4k, safetensors.

More voices: put files from
[`gradium/phonon-voices`](https://huggingface.co/gradium/phonon-voices) in
`voices/`, and its `voices.jsonl` next to the model to use their names.

The quantized layers stay quantized in memory. The rest is stored as bf16 and
widened to f32, except the language model's in wasm32.

## Usage

```bash
rlx-phonon --model phonon-31m-en --text "It costs \$5.50 on 3/4/2025." --out out.wav
rlx-phonon --model phonon-31m-en --list-voices
rlx-phonon --model phonon-31m-en --voice Zoey --weights model.q4k.gguf --text "Hello."
```

```rust
use rlx_core::AssetSource;
use rlx_phonon::Phonon;
use rlx_runtime::Device;

let mut tts = Phonon::from_source(&AssetSource::from_path("phonon-31m-en"), Device::Cpu)?;
tts.speak_streaming("Hello there.", None, &mut |block| {
    play(block); // 80 ms at tts.sample_rate()
    true         // false stops
})?;
```

`speak_streaming_with` takes `Options`: the noise variance (0.3), the seed, the
tokens per chunk (50) and whether to normalize the text.

## Text

`normalize` spells out numbers, dates, times, prices, units and symbols by the
English rules of the authors' runtime. Whole sentences are grouped into chunks of
up to 50 tokens, and a longer sentence is cut, as the runtime does it.

## Parity

References: transformers 5.27 for the language model, recomputed without a cache,
and the authors' runtime, [`ptts` 0.10.1](https://github.com/gradium-ai/xn-ptts)
(commit `3b4ddd91ecbe79fe7b85de8564cad4bc15d2f6ad`), for text and whole audio.
`scripts/phonon_dump_reference.py` makes the fixtures and the reference values.
Errors are relative to the largest reference value.

| Published checkpoint, CPU | Largest error |
|---|---|
| language model, 24 frames, `model.safetensors` | 3.7e-6 |
| `model.q8.gguf` | 7.6e-6 |
| `model.q4k.gguf` | 2.2e-5 |
| audio, same seed, float weights, first 4 s of three texts | 1.1e-3 |
| normalized text, 20,024 texts | none differ |

- Each frame feeds the next, so rounding grows with length. In one text of 17.6 s
  the audio ends up different (error 0.96) towards the end of a 14 s chunk; the length
  is the same and the next chunk starts equal again.
- The runtime's quantized kernels round differently from rlx's, so quantized
  audio is not compared sample by sample with it.
- Tiny random models cover the options the published one does not use (grouped
  heads, separate widths, the drifting and pointwise heads): audio within 2e-5.
- With 60 random texts, a tiny model gave audio of the runtime's length every
  time. In two of them one chunk differed: two ways to split a word scored within
  5e-7, and the runtime adds scores in f64 where this crate, like SentencePiece,
  uses f32. With the published vocabulary, 2 of 227,799 words and lines are split
  differently (`Ffff` and `Ffffff`).

Word error rate of `openai/whisper-base` on 15 sentences (186 words): 3.2% (6) for
all of q8, q4k and float here, and the same for the runtime's q8 and float. All
six are compounds such as "riverbank" for "river bank".

```bash
cargo test --release -p rlx-phonon
RLX_PHONON_DIR=phonon-31m-en RLX_PHONON_REFERENCE=reference.safetensors \
  cargo test --release -p rlx-phonon published -- --nocapture
```

## Speed

`model.q8.gguf`, 7.28 s of audio, Xeon W-2140B at 3.2 GHz. The machine was shared
and busy, so the numbers are noisy.

| | Speed | First audio | Memory |
|---|---|---|---|
| native, CPU | 1.6–2.0× real time | 0.32–0.45 s after loading | |
| wasm in node, one thread | 0.7–1.1× real time | 1.0–1.4 s, then 0.3–0.5 s | 480–500 MB |

**In wasm this is about as fast as speech on that machine, with nothing to spare**: a
block of 80 ms took 72 ms at best and 79–117 ms in the median. A page has to buffer before
it plays. Browsers: [the table in `rlx-speech-web`](../rlx-speech-web/README.md#speed). Relaxed SIMD did not help. The wasm module with this model alone is 8.3 MB, 2.1 MB
gzipped.

The wasm audio has the native length. The largest sample difference was 1.5e-4 for
two texts, 1.3e-3 for another voice and 4.5e-2 (40 dB) for a third text.

## Status

- Run on the CPU only, natively, in node and in desktop browsers. No GPU backend was
  tried. The library type-checks for Android and iOS; it has not run on a phone.
- English only: the text rules are English whatever languages the config lists.
- No voice cloning: the published checkpoint has no encoder.
- No classifier-free guidance.
- The 40M Phonon models are gated and were not tried. They should load if they
  share this config layout. Options it lists that this crate lacks are errors.

## Licences

This crate is GPL-3.0-only. The text rules are derived from `ptts`, MIT or
Apache-2.0 ([`LICENSE-ptts`](LICENSE-ptts)). The model is Apache-2.0, and so are the
voices, by their model card. No weights or voices are in this repository.
