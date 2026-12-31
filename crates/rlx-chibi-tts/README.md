# rlx-chibi-tts

[chibi-tts](https://huggingface.co/simulacra-inc/chibi-tts) Japanese text-to-speech on RLX, for
browsers and phones: 4.5M parameters, 24 kHz, voices `yamato` (default) and `mio`. The reading
model [chibi-yomi](https://huggingface.co/simulacra-inc/chibi-yomi) comes with it.

chibi-yomi reads a sentence into kana with accents, phrases and pauses. Rules turn those into
phonemes with a pitch each and whisper some vowels. chibi-tts predicts durations, pitch and two
filters, and the crate makes the sound with a pulse train and filtered noise. Both networks run as
RLX graphs.

## Files

Two weight files and the English word dictionary:

| kind | `chibi-tts` | `chibi-yomi` | with `words.tsv` |
|---|---|---|---|
| int4 (default) | `chibi-tts-int4.gguf` | `chibi-yomi-int4.gguf` | 10.06 MB |
| int8 | `chibi-tts-int8.gguf` | `chibi-yomi-int8.gguf` | 16.48 MB |
| float | `model.safetensors`, `config.json` | `model.safetensors`, `config.json` | 59.5 MB |

Each may be in the folder itself, in `chibi-tts/` or `chibi-yomi/`, or under `chibi-runtime/` as in
the published repositories; `words.tsv` in the folder or in `chibi-yomi/`. The first kind there is
of each model is used, so the two may differ. int4 and int8 weights stay packed in memory. A
missing, extra or misshapen tensor and an unknown setting are errors.

## Use

```rust
use rlx_chibi_tts::ChibiTts;
use rlx_core::AssetSource;
use rlx_runtime::Device;

let mut tts = ChibiTts::from_source(&AssetSource::dir("chibi"), Device::Cpu)?;
tts.options.speed = 1.1;
tts.reader().add_word("Simulacra", "シミュラークラ")?;
tts.speak_streaming("こんにちは。元気ですか？", Some("mio"), &mut |samples| {
    play(samples); // f32, 24 kHz, one sentence at a time
    true           // false stops
})?;
```

```sh
rlx-chibi-tts --model chibi/ --text "こんにちは。" --out hello.wav --voice mio --speed 1.1
rlx-chibi-tts --model chibi/ --text "橋の端を走る。" --reading
```

`--help` lists the other options.

## Accuracy

Reference: the authors' PyTorch code (chibi-tts `3434ee5`, chibi-yomi `ed5ebba`) and the weights
at `f1d9706` and `d76d99c`, on the CPU. For int4 and int8 the reference runs the same values
widened to float32.

| compared | int4 | int8 | float |
|---|---|---|---|
| sentences with the same text, kana, phonemes and pitch | 343 of 343 | 343 of 343 | 343 of 343 |
| logits of the reading model (7 sentences), relative | 4.4e-7 | 5.7e-7 | 5.8e-7 |
| pitch and filters (7 utterances, both voices), relative | 3.1e-6 | 5.6e-6 | 2.3e-6 |
| audio, worst signal to error | 63 dB | 61 dB | 54 dB |

The phase of the pulses adds up rounding of the pitch, which is what is left in the audio. Of the 343
sentences, 135 were written for this test (numbers, units, Latin words, symbols); 208 are the test
split of the chibi-tts corpus.

What packing changes, by the reference's own reading of those sentences: int8 reads 342 of 343 as
float does, int4 324, with other kana in 10. Most of these are odd inputs such as fractions and
single Latin words. An int8 `chibi-yomi` with an int4 `chibi-tts` costs 4.5 MB more than int4 alone.

Character error rate on 40 sentences of the corpus's test split. "Kana" compares the readings of
the sentence and of the transcript, so that another spelling of the same word is no error.

| `openai/whisper-base`, characters / kana | `yamato` | `mio` |
|---|---|---|
| authors' code, float | 12.69% / 2.55% | 15.09% / 4.96% |
| this crate, float | 12.69% / 2.55% | 15.09% / 4.96% |
| this crate, int8 | 12.87% / 2.48% | 14.35% / 4.37% |
| this crate, int4 | 13.06% / 2.48% | 15.09% / 4.74% |

## Speed

Measured on a shared 16-core machine with a load of 60 to 120, so these are the best of several runs
and still move by a factor of two.

| | |
|---|---|
| native CPU, int4 | 14 times real time (4.0 s of sound in 0.27 s) |
| WebAssembly in node, one thread, int4 | 4.5 times real time over 20 sentences (CPU time), 5.2 for two |
| first sentence (1.1 s of sound) in node | 0.7 s after the call, 0.2 s the second time |
| loading in node | 0.14 s |
| memory, int4, in node | 210 to 310 MB |
| peak memory, int4, native | 40 MB for 1 s of sound, 58 MB for 6 s, 200 MB for one sentence of 29 s, 372 MB for eight sentences, 195 s in all |
| `.wasm` with only this model | 8.28 MB, 2.11 MB gzipped |

The WebAssembly and native sounds have the same length and differ by at most 155 of 32767 (64 dB
signal to error or better). Lengths are padded by a few percent, and each padded length is compiled
once. Memory grows with the square of a sentence's length, for its attention, and the last six
lengths of each network stay compiled with their working memory.

## Tests

```sh
cargo test --release -p rlx-chibi-tts
```

runs without downloads, against small random networks made by the authors' classes. With the
checkpoints:

```sh
python scripts/chibi_tts_dump_reference.py --code CLONES real CHECKPOINTS OUT [TEXTS]
CHIBI_TTS_DIR=CHECKPOINTS CHIBI_TTS_REFERENCE=OUT cargo test --release -p rlx-chibi-tts
```

where `CLONES` has the authors' three repositories and `CHECKPOINTS` the two published ones. Without
the variables these tests print a note and pass.

## Differences from the reference

- A streamed sound is limited in level per sentence; `speak` limits the whole text at once, as the
  reference does.
- A sentence of more than 512 characters or 1024 moras is cut into pieces; the reference stops.
- When a sentence without commas is halved, a separate voiced mark (か and U+3099, or ｶﾞ) stays with
  its kana; the reference can cut between them.
- A ー with no vowel before it, and a small ヵ or ヶ in a reading, are left out; the reference stops.
- The authors' own browser runtime also rounds activations to int8. This crate computes them in
  float32.

## Status

Run on the CPU only, natively and as WebAssembly in node. The library compiles for
`aarch64-linux-android` and `aarch64-apple-ios` but has not run on a phone. No GPU was tried.
Japanese only: English is read through the dictionary or letter by letter.

## Licences

chibi-tts and chibi-yomi, code and weights: Apache-2.0. The kana and unit tables in `src/data` are
taken from chibi-yomi (`src/data/LICENSE`). `words.tsv` stays with the checkpoint.
