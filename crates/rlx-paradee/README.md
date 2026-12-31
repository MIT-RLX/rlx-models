# rlx-paradee

[Paradee-8M v1.3](https://huggingface.co/sahilmahendrakar/Paradee-8M-v1.3) text-to-speech on RLX,
for browsers and phones: 7.9M parameters distilled from Kokoro-82M, 24 kHz, eight voices in four
languages.

| voices | language | from text | from phonemes |
|---|---|---|---|
| `af_heart` (default), `am_puck` | American English | yes | yes |
| `bf_isabella`, `bm_fable` | British English | yes | yes |
| `hf_alpha`, `hm_omega` | Hindi | yes | yes |
| `ff_siwis` | French | yes | yes |
| `em_alex` | Spanish | yes | yes |

Two RLX graphs predict durations, then pitch and filters for every frame; the crate turns those into
sound with pulses and filtered noise. The text front end is a Rust port of the authors' own, without
eSpeak and without C code: misaki's rules and dictionaries for English, with spaCy's tokenizer and
tagger under them, and Paradee's small spelling network for the other languages and for English words
that are in no dictionary. Both small networks run as RLX graphs too.

## Files

A folder (or files in memory) with:

| file | bytes | for |
|---|---|---|
| `config.json` | 2,103 | everything |
| `paradee_int8.onnx`, or `paradee.onnx`; also under `onnx/` | 8,462,503 | everything |
| `g2p.json.gz`, `g2p.onnx` | 1,176,866 + 919,774 | text |
| `us_gold.json.gz`, `us_silver.json.gz` | 733,074 + 692,017 | American English text |
| `gb_gold.json.gz`, `gb_silver.json.gz` | 709,334 + 810,523 | British English text |
| `en_core_web_sm/`: `tokenizer`, `tok2vec/model`, `tagger/model`, `tagger/cfg`, `vocab/lookups.bin` | 6,436,920 | English text |

Everything together is 20.0 MB; one accent of English 18.4 MB; Hindi, French and Spanish 10.6 MB;
phonemes only 8.5 MB. Names ending in `.gz` may also be there uncompressed, and all but the first two
rows may be in a folder `g2p/`. The front end of a language is loaded when it is first used.

- The first two are in the [model repository](https://huggingface.co/sahilmahendrakar/Paradee-8M-v1.3).
- `g2p.*` are in `paradee/data` of [the code](https://github.com/sahilmahendrakar/paradee).
- The dictionaries are in `misaki/data` of [misaki](https://github.com/hexgrad/misaki) 0.9.4, there
  uncompressed (`gzip -9` gives the sizes above).
- `en_core_web_sm` is the folder inside spaCy's
  [en_core_web_sm 3.8.0](https://github.com/explosion/spacy-models/releases/tag/en_core_web_sm-3.8.0)
  that has these files.

Weights are widened to `f32` in memory. A missing, extra or misshapen tensor is an error, except that
the Fourier bases, windows and harmonic numbers in the ONNX files are computed here instead of read.
The files in `pytorch/` are not read, and older Paradee versions were not tried.

## Use

```rust
use rlx_core::AssetSource;
use rlx_paradee::Paradee;
use rlx_runtime::Device;

let mut tts = Paradee::from_source(&AssetSource::dir("paradee"), Device::Cpu)?;
tts.options.speed = 1.1;
tts.speak_streaming("Hello there. How are you?", Some("bf_isabella"), &mut |samples| {
    play(samples); // f32, 24 kHz, one sentence at a time
    true           // false stops
})?;
let sound = tts.speak_phonemes("bɔ̃ʒˈuʁ a tˈus.", Some("ff_siwis"))?;
```

```sh
rlx-paradee --model paradee/ --text "Hello there." --out hello.wav --speed 1.1
rlx-paradee --model paradee/ --voice em_alex --text "¿Dónde está?" --phones
rlx-paradee --model paradee/ --voice ff_siwis --phonemes "bɔ̃ʒˈuʁ a tˈus." --out bonjour.wav
```

`[word](/phonemes/)` inside a text gives a pronunciation, in every language. In English
`[word](-1)`, `[word](2)` and the like also move the stress, as in misaki. `--help` lists the other
options.

## Accuracy

Reference: the authors' code at `2de547e` with misaki 0.9.4 and en_core_web_sm 3.8.0, and the weights
at `b569f5e`, in ONNX Runtime on the CPU.

Phonemes, on 2531 texts (FLEURS test sentences, and for English 429 more with numbers, money,
abbreviations, formulas and rare names). The published `g2p.onnx` rounds its activations to 8 bits by a
scale that depends on the other words of the sentence; this crate runs it in floats.

| | same network in floats | published network |
|---|---|---|
| American English | 787 of 787 texts identical | 778 of 787 |
| British English | 787 of 787 | 776 of 787 |
| Hindi | 269 of 269 | 268 of 269 |
| French | 336 of 336 | 335 of 336 |
| Spanish | 352 of 352 | 350 of 352 |

Kokoro itself uses eSpeak NG for Hindi, French, Spanish and unknown English words. The authors report
that their replacement differs from it in 0.6 to 1.7% of the phoneme characters; that was not measured
again here.

Sound, for 9 phoneme strings over all voices at speeds from 0.7 to 1.3, with the same noise:

| compared | `paradee.onnx` | `paradee_int8.onnx` |
|---|---|---|
| durations | identical | identical |
| pitch, filters, bursts, relative error | up to 1.9e-6 | up to 2.0e-6 |
| sound from the reference's frames | up to 1.6e-5 | up to 1.7e-5 |
| sound end to end | up to 6.1e-4 | up to 7.5e-4 |

End to end the phase adds up rounding of the pitch. For the small file the reference has exact windows,
frequencies and harmonic numbers; the published file stores those in 16 bits, and against it unchanged
the sound differs by 1.3e-2 to 5.0e-2.

Word errors of `openai/whisper-base`, with `paradee_int8.onnx`, on 25 English sentences (418 words) and
12 sentences each of French (241) and Spanish (183):

| | af_heart | am_puck | bf_isabella | bm_fable | ff_siwis | em_alex |
|---|---|---|---|---|---|---|
| authors' code | 15 (3.6%) | 18 (4.3%) | 19 (4.5%) | 18 (4.3%) | 43 (17.8%) | 4 (2.2%) |
| this crate | 15 (3.6%) | 20 (4.8%) | 19 (4.5%) | 18 (4.3%) | 39 (16.2%) | 3 (1.6%) |

The two use different noise. In Hindi whisper-base gets nearly every word wrong for both (101%), so it
says nothing about these voices.

## Speed

Measured on a shared 16-core machine with a load of 45 to 70, so the numbers move a lot between runs.

| | |
|---|---|
| native CPU | 6 to 15 times real time |
| WebAssembly in node, one thread | 8 to 11 times real time (8.4 s of sound in 0.75 to 1.0 s) |
| first sentence in node | 0.7 s after the call, 0.34 to 0.46 s the second time |
| loading in node | 0.5 to 0.7 s, most of it the English front end |
| memory in node | 400 MB |
| `.wasm` with only this model | 8.61 MB, 2.20 MB gzipped |

Browsers: [the table in `rlx-speech-web`](../rlx-speech-web/README.md#speed).

The WebAssembly and native sounds differ by at most 7 of 32767. Phonemes and sounds are padded to a few
fixed lengths, and each length is compiled once while it is among the last eight used.

## Tests

```sh
cargo test --release -p rlx-paradee
```

runs without downloads, against small random networks: one written by the authors' export script, and
one read by the authors' spelling code. With the files above and both weight files:

```sh
python scripts/paradee_dump_reference.py --paradee PARADEE --misaki MISAKI real CHECKPOINT OUT TEXTS...
PARADEE_DIR=FOLDER PARADEE_REFERENCE=OUT cargo test --release -p rlx-paradee
```

where the first two folders are the authors' code and misaki, and each file of texts is named after its
language. Without the variables these tests print a note and pass.

## Differences from the reference

- With several spaces before a `[word](/phonemes/)` link, misaki gives the phonemes to a word after it;
  here they stay with the word.
- With `en_core_web_sm` 3.7.1, the version on the hub, 688 of 700 ordinary English sentences get the
  phonemes of 3.8.0, and 426 of 458 made of awkward cases. The other languages do not use it.
- Word timestamps are not ported.
- The noise in the sound comes from a seed.

## Status

Run on the CPU only, natively and as WebAssembly. The library compiles for `aarch64-linux-android` and
`aarch64-apple-ios` but has not run on a phone. No GPU was tried.

## Licences

Weights, Paradee's code and `g2p.*`: Apache-2.0. misaki and its dictionaries: Apache-2.0.
`en_core_web_sm`: MIT. None of these files is in this repository; a table of spaCy's normal forms of
punctuation (MIT) is part of the source.
