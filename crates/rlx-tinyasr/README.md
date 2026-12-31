# rlx-tinyasr

[TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) speech recognition on RLX: 38 packs
of about 30 MB for 75 languages, with punctuation, capitals and word times. Runs live or over a
finished recording, in a browser, on a phone or on a desktop. Port of the authors' runtime,
[dkaraush/tinyasr](https://github.com/dkaraush/tinyasr).

A pack is a streaming transducer with 62 M weights in int4 and int8: a Zapformer encoder in the
newer packs and Zipformer2 in the older ones, a small decoder (some with an LSTM) and a joiner,
with TDT durations in most. Both encoders are here. The encoder, decoder, joiner, end-of-turn
head and Silero VAD run as RLX graphs; the search and the sentence logic are plain Rust.

## Files

| | |
|---|---|
| `models/<languages>.tzf.gz` | a pack, 32 to 37 MB: the default |
| `models/silero_vad.onnx.gz` | 1.9 MB, tells speech from silence |
| `checkpoints/float32/<name>/` | `config.json`, `tokens.json`, `model.safetensors` (258 MB), read too |
| `language.txt` | optional, yours: the code of the language to start with |

Give a directory (or files in memory) with one pack and the VAD. Without the VAD everything
counts as speech, and sentences then end only at a mark the model writes or after 20 s. A pack
recognises one language at a time, the first unless you set another.

A page fetches the pack, the VAD and the module: 35 MB for `en-ru-uk` and 8.3 MB of wasm
(2.1 MB gzipped) with this model alone.

## Use

```bash
cargo run --release -p rlx-tinyasr -- --model DIR --lang ru speech.wav
cargo run --release -p rlx-tinyasr -- --model DIR --live 80 --words speech.wav
```

```rust
use rlx_core::AssetSource;
use rlx_runtime::Device;
use rlx_tinyasr::TinyAsr;

let mut asr = TinyAsr::from_source(&AssetSource::from_path("DIR"), Device::Cpu)?;
asr.set_language("ru")?;
let text = asr.transcribe(&pcm)?; // 16 kHz mono; transcribe_words also gives times

for piece in mic {
    let (fixed, tentative) = asr.push(&piece)?; // push_events says what changed
}
let text = asr.finish()?;
```

- A recording is cut at the ends of sentences and each piece decoded with full context and beam
  search, 4 wide (`set_beam`; 1 is greedy).
- A live stream decodes the open sentence again with full context as it grows, and new words show
  then. A chunked pass that shows them sooner runs too, but stops at the first such decode of a
  second or more if that is taken to need over 0.45 of real time, as by default. The end-of-turn head, where a pack has one, says when a sentence is over.
- `set_pace` says how much of the time goes to those re-decodes. The default is the authors'
  `low_cpu` mode, taking one to need 0.5 of real time, so results repeat; a clock measures it
  instead. Their own default (0.1, without `low_cpu`) shows words sooner and needs more CPU.

The weights stay int4 and int8 in memory. The front end's convolutions, position tables and
rows that are no multiple of 32 are f32.

## Parity

Against the authors' runtime at commit 39021c5, on real packs widened to f32 there, since its
integer kernels also round the activations to int8 and RLX does not. Largest difference over the
largest value:

| model | encoder | live encoder |
|---|---|---|
| en-ru-uk pack (Zipformer2, TDT), English | 7.8e-7 | 1.6e-6 |
| en-ru-uk pack, Russian | 1.1e-6 | 1.4e-6 |
| en-es-it-pt pack (Zipformer2, RNN-T), Spanish | 1.5e-6 | 1.2e-6 |
| zh pack (Zipformer2, TDT) | 1.2e-6 | 2.3e-6 |
| el pack (Zapformer) | 1.7e-6 | 3.7e-6 |
| en-ru-uk float32 checkpoint | 7.3e-7 | 9.0e-7 |
| el float32 checkpoint | 1.9e-6 | 2.8e-6 |

Greedy, beam and live tokens, words, times and every live event, at both paces, are the same in
all of them, one recording each. Speech probabilities agree to 1.4e-4.

Error rates next to the authors' runtime with its own int8 kernels, same packs, beam 4 (lower
case, no punctuation; characters for Chinese):

| set | theirs | here | same text |
|---|---|---|---|
| LibriSpeech dev-clean, 73 utterances of the `hf-internal-testing` sample | 7.91 % | 7.91 % | 72 |
| the same, first 24, live | 8.06 % | 7.86 % | 23 |
| the same, first 24, live with their default pace | 8.06 % | 7.86 % | 23 |
| FLEURS Russian, first 40 | 5.93 % | 5.53 % | 37 |
| FLEURS Greek, first 40 | 7.70 % | 7.70 % | 39 |
| FLEURS Spanish, first 40 | 7.33 % | 7.12 % | 39 |
| FLEURS Chinese, first 40 | 5.75 % | 5.75 % | 40 |

All 38 packs load and run; on one English recording 33 give the authors' text exactly.

```bash
cargo test --release -p rlx-tinyasr
TINYASR_PARITY=DIR cargo test --release -p rlx-tinyasr real -- --nocapture
```

The first runs small random models of each kind from `tests/fixtures`.
`scripts/tinyasr_dump_reference.py` builds the reference, the fixtures and `DIR`.

## Speed

CPU only, on a machine busy with other work, so these are rough:

- Native, recordings: 0.14 to 0.36 of real time over the sets above. The authors' runtime took
  0.39 s for a 5.9 s recording on one thread, this 0.6 to 0.8 s.
- Native, live: 0.3 to 0.5 of real time by default, 1.4 to 2.9 times real time with the authors'
  pace, too slow to keep up.
- Node, one thread, simd128: an 11 s recording took 4.3 to 6.1 s, 500 to 770 MB for the
  process. The text was the native one, whole and live, on five recordings.
- Live in Node: 8.2 to 12.4 s for 11 s of speech.
  Most pushes take 2 ms, but the one that decodes an open sentence again takes 2.8 to 4.4 s, so a
  finished sentence can appear that long after it was said. Call it from a worker. The first words
  need 1.3 s of audio (0.9 s with the authors' pace).

RLX multiplies in f32; the authors' module does integer products and is many times faster by
their figures.

## Not done

- Language identification (`tinylid`), paragraphs (`tinypar`) and biasing towards given words.
- Phones: the library type-checks for `aarch64-linux-android` and `aarch64-apple-ios`, nothing
  was run on one. Desktop browsers: [the table in `rlx-speech-web`](../rlx-speech-web/README.md#speed).
- Other backends compile behind the usual features and are untested.

## Licence

GPL-3.0, as the authors' code and weights. Silero VAD is MIT. FLEURS and LibriSpeech, used for
the tables and not included, are CC-BY-4.0.
