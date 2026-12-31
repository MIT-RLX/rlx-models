# rlx-miskal

[miskal](https://github.com/freyavoiceai/miskal) speech recognition on RLX: English in 5.9 MB,
Turkish in the same format, for browsers and phones. Port of the network, containers and search
that Freya, Inc. published under Apache-2.0.

The encoder applies the same two Conformer blocks 8 times, each time told what its CTC head hears
so far. A transducer that sees the last two tokens proposes texts, in English with the help of a
small language model, and every proposal is scored again over all its alignments. Text is
lowercase without punctuation.

## Files

| | bytes | |
|---|--:|---|
| `config.json` | | names the others and the language; optional, see below |
| `miskal-en.fry` | 5 854 208 | weights: ternary, 3 and 4 bits, entropy-coded |
| `spm-en-1024-v1.model` | 15 934 | SentencePiece |
| `miskal-en-lm.tlm` | 1 881 486 | optional: the language model |

A page fetches these 5.9 MB, or 7.8 MB with the language model, and the module: 8.1 MB of wasm
(2.0 MB gzipped) with this model alone.

| weights | revision | licence |
|---|---|---|
| [freyavoice/miskal-en](https://huggingface.co/freyavoice/miskal-en) | 498b314 | Apache-2.0 |
| [freyavoice/miskal-tr](https://huggingface.co/freyavoice/miskal-tr) | 7da9ec7 | Freya Community License 1.0 |

**The Turkish weights are not free for everyone.** Research, evaluation and other non-commercial
use is allowed; commercial use only for companies below the revenue, staff and funding limits in
their licence. Products have to show "Powered by Freya" with a link, and to credit "Speech
recognition by Miskal TR (Freya, Inc.)". Read the licence first. Nothing of them is in this
repository. That repository has two models (`miskal-tr.lct2`, and `miskal-tr-lm.lct2` with a
language model inside): `config.json` picks the first, a folder with only one of them picks that.

Without `config.json` files are found by their endings, and the language is taken for English if
there is a `*.tlm` or the weight file is named `*-en*`, else for Turkish. The two have different
search settings.

## Use

```bash
cargo run --release -p rlx-miskal -- --model DIR speech.wav
cargo run --release -p rlx-miskal -- --model DIR --live 80 speech.wav
```

`--thorough`, `--greedy`, `--beam N` (1 is `--greedy`), `--no-lm` and `--device` change the decoding.

```rust
use rlx_core::AssetSource;
use rlx_miskal::Miskal;
use rlx_runtime::Device;

let mut asr = Miskal::from_source(&AssetSource::from_path("DIR"), Device::Cpu)?;
let text = asr.transcribe(&pcm)?; // 16 kHz mono

for piece in mic {
    let (settled, tentative) = asr.push(&piece)?;
}
let text = asr.finish()?;
```

- The default is the authors' beam search, 8 wide with their weights, on one reading of the sound.
  Their scores use three readings, shifted by a third of a frame each:
  `asr.set_decoding(asr.decoding().clone().thorough())`, up to three times the work.
- `greedy()` instead is the fastest. All settings are fields of `Decoding`.
- Recordings over 40 s are cut at their quietest moments, after 25 to 40 s.
- The model hears whole utterances. A live stream decodes its open part greedily with 4 loops when
  it has grown by half, and settles it with the full search at a pause of 0.7 s or after at most
  20 s. Where it cuts does not depend on the size of the pushes. A pause is told by its loudness
  against the background; a background that gets louder is learnt at 1 dB a second, and until then
  its noise can hide pauses.
- If settling fails, that utterance is lost and `push` returns the error; the stream goes on.

## Accuracy

The reference is `scripts/miskal_dump_reference.py`: **our own transcription of the authors' code
to plain PyTorch, not a run of their engine**. A mistake in reading their code would be in both.

Largest root-mean-square error of the activations over that of the reference, real weights, 4
recordings in English and 2 in Turkish:

| | English | Turkish |
|---|--:|--:|
| encoder, rlx's float kernels | 9.1e-7 | 2.6e-6 |
| encoder, integer kernels | 1.0e-4 | 1.3e-4 |
| scores of the proposals, either | 3.9e-4 | 3.9e-4 |

Greedy tokens, final tokens and the sets of proposals are the same.

Word error rates, lower case without punctuation. LibriSpeech test-clean, 100 utterances (750 s,
1978 words):

| | reference | here | same text |
|---|--:|--:|--:|
| language model, three readings | 4.55 % | 4.55 % | 100 |
| language model (default) | | 4.65 % | |
| language model, live | | 4.70 % | |
| three readings | 5.36 % | 5.36 % | 100 |
| without the language model | | 5.92 % | |
| the same, live | | 6.12 % | |
| greedy (reference: 6 loops, here 8) | 6.27 % | 6.47 % | 89 |

FLEURS Turkish test, 40 utterances (469 s, 692 words):

| | reference | here | same text |
|---|--:|--:|--:|
| `miskal-tr`, three readings | 9.10 % | 9.10 % | 40 |
| `miskal-tr` (default) | | 9.54 % | |
| `miskal-tr-lm`, three readings | 6.94 % | 6.94 % | 40 |
| `miskal-tr-lm` (default) | | 8.09 % | |

These are small samples: the authors give 6.55 and 5.43 % for all of FLEURS Turkish.

## Speed

CPU only, on a machine busy with other work, so these are rough. An 11 s recording:

| | without language model | with it |
|---|--:|--:|
| native, best of 3 | 1.1 s | 2.1 s |
| Node, CPU time, best of 3 after the first | 3.0 s | 3.9 s |
| Node, live, CPU time, best of 3 after the first | 7.4 s | 9.3 s |
| Node, the first call, which also builds graphs | 8.2 s | 7.7 s |
| Node, memory of the process | 275 MB | 335 MB |

- Over 20 utterances of 3 to 19 s in Node: 0.46 of real time without and 0.51 with the language
  model, 0.85 live with it, 400 to 490 MB. The text was the native one in all of them.
- **Live only just keeps up in Node here.** Most pushes take no time, but one that decodes took up
  to 3.9 s of CPU time, so call it from a worker. Without the language model it is lighter.
- Loading takes 0.8 to 1.2 s of CPU time in Node.
- Native peak memory in three readings: 100 MB, 134 MB with the language model.

## Weights in memory

Ternary weights stay in 2 bits, 3 and 4-bit ones in 4. In WebAssembly they are multiplied like
that, by an op of this crate with activations rounded to 16 bits; on x86-64 so are the small
networks and the language model. Elsewhere rlx multiplies, and rlx-cpu widens the encoder's
weights to f32 once, about 88 MB. Embeddings, the CTC head where it feeds back, and the first
convolutions are always f32.

## Tests

```bash
cargo test --release -p rlx-miskal
MISKAL_REAL=DIR MISKAL_REFERENCE=FILE MISKAL_WAVS=DIR \
    cargo test --release -p rlx-miskal published_weights -- --nocapture
```

The first runs three small random models from `tests/fixtures`; the second needs real weights and
what `miskal_dump_reference.py dump` made of them.

## Not done

- A comparison with the authors' own engine, and their accuracy figures, which are for whole sets.
- Word times and confidence.
- Phones: the library type-checks for `aarch64-linux-android` and `aarch64-apple-ios`, nothing
  was run on one. No browser either, only Node.
- Other backends compile behind the usual features and are untested.

## Licence

GPL-3.0. The network, containers and search follow the authors' code, Apache-2.0, Copyright Freya,
Inc. LibriSpeech and FLEURS, used for the tables and not included, are CC-BY-4.0.
