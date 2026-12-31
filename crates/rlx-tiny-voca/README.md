# rlx-tiny-voca

[tiny-voca](https://huggingface.co/n4ze3m/tiny-voca) English text-to-speech on RLX, for browsers
and phones: 4.5M parameters, 24 kHz, voices `F2` (default) and `M2`, with speed and pitch controls.

The network predicts durations, pitch and two sets of spectral coefficients; the crate turns them
into sound with a harmonic oscillator and filtered noise. The network runs as RLX graphs. The text
front end is a Rust port of [dizione](https://github.com/n4ze3m/dizione), without espeak and
without C code.

## Checkpoint

One file is enough. A folder is searched in this order:

| file | size | also needs |
|---|---|---|
| `tiny-voca-js.gguf` | 7,988,384 bytes | nothing |
| `tiny-voca-q8_0.gguf`, `-q4_0`, `-f16`, `-orig` | | nothing |
| `tiny-voca.pt` | | `config.json`, `phonemizer/` |

The GGUF files are also found under `gguf/`. Quantized weights are widened to `f32` in memory.
A missing, extra or misshapen tensor is an error. The ONNX files are not read.

The German finetunes Kartoffel-TinyVoca Nano and Small are not supported: they use a different
vocoder, front end and conditioning. Loading one is an error.

## Use

```rust
use rlx_core::AssetSource;
use rlx_runtime::Device;
use rlx_tiny_voca::TinyVoca;

let mut tts = TinyVoca::from_source(&AssetSource::dir("tiny-voca"), Device::Cpu)?;
tts.options.speed = 1.1;
tts.speak_streaming("Hello there. How are you?", Some("M2"), &mut |samples| {
    play(samples); // f32, 24 kHz, one sentence at a time
    true           // false stops
})?;
```

```sh
rlx-tiny-voca --model tiny-voca/ --text "Hello there." --out hello.wav --voice M2 --speed 1.1
rlx-tiny-voca --model tiny-voca/ --text "I live here." --phones
```

`{HH AH0 L OW1}` inside a text gives a pronunciation in ARPAbet. `--help` lists the other options.

## Accuracy

Reference: the authors' PyTorch code (tiny-voca `f553349`, dizione `8cd889e`) and the weights at
`5fe0664`, on the CPU.

| compared | result |
|---|---|
| phone and stress ids | 444 of 444 texts identical, with `tiny-voca.pt` and `tiny-voca-js.gguf` |
| phones of invented words | 3000 of 3000 identical |
| durations and pitch (7 utterances, both voices) | relative error up to 1.4e-6 |
| spectral coefficients | up to 1.7e-5 in one frame, median 4e-7 |
| audio, same noise | up to 4.2e-3: the phase adds up rounding of the pitch |
| audio from the reference's own frames | up to 1.2e-4 |

Word error rate of `openai/whisper-base` on 25 sentences (418 words) not used during the port:

| | F2 | M2 |
|---|---|---|
| authors' code | 14 (3.35%) | 15 (3.59%) |
| this crate, `tiny-voca.pt` | 14 (3.35%) | 15 (3.59%) |
| this crate, `tiny-voca-js.gguf` | 14 (3.35%) | 14 (3.35%) |

## Speed

Measured on a shared, busy 16-core machine, so the numbers move by a factor of two between runs.

| | |
|---|---|
| native CPU | 8 to 18 times real time |
| WebAssembly in node, one thread | 6 times real time (7.9 s of sound in 1.25 to 1.3 s) |
| first sentence in node | 0.8 to 1.0 s after the call, 0.57 s the second time |
| loading in node | 0.16 s |
| memory in node | 285 MB |
| `.wasm` with only this model | 9.07 MB, 2.32 MB gzipped |

Browsers: [the table in `rlx-speech-web`](../rlx-speech-web/README.md#speed).

The WebAssembly and native sounds differ by at most 48 of 32767 (rms 3.2). Texts and sounds are
padded to a few fixed lengths, and each length is compiled once.

## Tests

```sh
cargo test --release -p rlx-tiny-voca
```

runs without downloads, against a small random network made by the authors' classes. With the
checkpoint:

```sh
python scripts/tiny_voca_dump_reference.py --voca TINY_VOCA --dizione DIZIONE real CHECKPOINT OUT
TINY_VOCA_DIR=CHECKPOINT TINY_VOCA_REFERENCE=OUT cargo test --release -p rlx-tiny-voca
```

where the last two folders are clones of the authors' repositories. Without the variables these
tests print a note and pass.

## Differences from the reference

- Sound is limited in level per sentence, not over the whole text, because it is streamed.
- dizione's user dictionaries are not ported; use `{...}` instead.

## Status

Run on the CPU only, natively and as WebAssembly. The library compiles for
`aarch64-linux-android` and `aarch64-apple-ios` but has not run on a phone. No GPU was tried.

## Licences

Weights, tiny-voca and dizione: Apache-2.0 (`src/dizione/data/LICENSE` covers the rule tables taken
from dizione). The pronunciation dictionary inside the checkpoint comes from CMUdict, under its own
BSD-style licence; its homograph data is Apache-2.0. Neither is in this repository.
