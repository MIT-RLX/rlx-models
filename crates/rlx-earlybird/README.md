# rlx-earlybird

Rust port of [Earlybird](https://huggingface.co/sahilmahendrakar/Earlybird-29M)
([paper](https://arxiv.org/abs/2611.14421)), a streaming recogniser of English with
29M parameters in 17 MB. Every 80 ms it gives the transcript so far, the word being
spoken written in full, a probability per word and a guess of the next two words. It
is fine-tuned from Moonshine streaming tiny and runs as rlx graphs. It is built for
browsers and phones: files come through an `AssetSource`, and nothing uses threads,
a clock or C code.

## Checkpoint

From [`sahilmahendrakar/Earlybird-29M`](https://huggingface.co/sahilmahendrakar/Earlybird-29M),
revision `b24d6bd6b92ab2a0ef31e438b775662d495c0860`:

| File | Bytes |
|---|---|
| `earlybird.safetensors` | 16,786,038 |
| `tokenizer.json` | 820,443 |
| `config.json` | 1,537 |

A page fetches these three, 17.6 MB. Without `earlybird.safetensors` a float
`model.safetensors` (f32 or f16) with the same tensor names is read. None is
published; only tiny random ones were tried. Every tensor in the file is used, and
one that is missing, extra or misshapen is an error.

The file holds 4-bit codes, and 8-bit ones for the first layers. **It stays packed in
memory, but the graphs work on weights widened to f32**: rlx's quantized product
needs rows that are a multiple of the group size, and 320 is not one of 128.

## Usage

```bash
rlx-earlybird --weights Earlybird-29M --wav speech.wav
rlx-earlybird --weights Earlybird-29M --wav speech.wav --stream --confidence
```

```rust
use rlx_core::AssetSource;
use rlx_earlybird::Earlybird;
use rlx_runtime::Device;

let mut asr = Earlybird::from_source(&AssetSource::from_path("Earlybird-29M"), Device::Cpu)?;
let text = asr.transcribe(&pcm)?; // 16 kHz mono

while let Some(chunk) = microphone() {
    let (settled, rest) = asr.push(&chunk)?; // any length
    show(&settled, &rest);                   // rest follows settled directly
    for w in asr.words() { /* w.text, w.confidence, w.fixed */ }
    for w in asr.guess() { /* expected next */ }
}
let text = asr.finish()?; // the next push starts another stream
```

- The text is updated for every whole 80 ms received, once per call, so
  longer pushes cost less in total.
- `transcribe` is refused while a stream is in progress.
- `set_guess_words(n)` guesses more or fewer words, 0 for none.
- The model has positions for 81 s. From 30 s on it starts afresh at the next pause of
  0.3 s, and at 75 s without one. In a stream whose words settle this begins at 15 s. The
  reference has no such rule.

## Settled text

The reference never settles a word: every update checks the whole transcript again and
may change any of it. Here a word is settled once it has not changed for 6 s of audio,
and `push` never changes it after that. Words unchanged for 1 s are checked in turns,
8 tokens every second update, so the cost hardly grows with the transcript. `finish`
checks everything that is not settled. Updates in between can therefore differ from the
reference's, and a word settled too early stays wrong.

`set_fix_after(Some(seconds))` changes the 6 s. `set_fix_after(None)` gives the
reference's behaviour, update for update.

## Parity

Against the authors' `earlybird.py` and, for the network, also the stock transformers
5.27 model run whole. Errors are relative to the largest reference value.

| Released checkpoint, CPU | |
|---|---|
| encoder, as cross-attention keys and values, 3 recordings | 5.6e-6 |
| logits, 3 recordings | 1.6e-6 |
| updates of 100 LibriSpeech recordings, `set_fix_after(None)` | 9,420, all with equal tokens and guesses |
| probabilities in them | within 0.002 |
| final texts with words settling after 6 s | 92 of 100 equal |

The output layer is the largest matrix. It is skipped for a token when a bound on how
far the scores can have moved proves that the best one is the same. The token is then
certain; its probability may be off by up to 0.05 in theory, and the table has what
happened. While words settle, a bound of 0.3 times that is trusted until `finish`.

Word error rate on 100 evenly spaced utterances of LibriSpeech test-clean (1,978 words,
lower case, no punctuation):

| | WER |
|---|---|
| reference | 4.45% |
| this crate, `transcribe` or `set_fix_after(None)` | 4.45% (same texts) |
| this crate, streamed with the defaults | 4.55% |

```bash
cargo test --release -p rlx-earlybird
python scripts/earlybird_dump_reference.py real Earlybird-29M reference.safetensors a.wav b.wav
RLX_EARLYBIRD_DIR=Earlybird-29M RLX_EARLYBIRD_REFERENCE=reference.safetensors \
  cargo test --release -p rlx-earlybird released -- --nocapture
```

The first command runs offline on two tiny random models. Without the two variables the
test of the released checkpoint prints that it was skipped, and passes.

## Speed

An 11 s recording, Xeon W-2140B at 3.2 GHz with little else running.

| | Whole recording | Streamed, 80 ms a push | Median push | Slowest push |
|---|---|---|---|---|
| native, CPU | 0.7 s | 7.9 s | 53 ms | 182 ms |
| wasm in node, one thread | 2.0 to 2.1 s (5.4× real time) | 13.2 to 19.8 s | 88 to 135 ms | 335 to 525 ms |

**In wasm on that machine a stream does not keep up with pushes of 80 ms one by one**: the
encoder runs for each and the decoder more often when words change. A page that falls behind
should push what has gathered in one call, since the decoder then runs once; the page of
`rlx-speech-web` does, and followed speech from a microphone. `set_guess_words(0)` saves
passes too. Browsers: [the table in `rlx-speech-web`](../rlx-speech-web/README.md#speed).

The first word appeared after 0.48 s of audio in the median of the 100 recordings, any
silence at the start included, plus the time of that push. Loading takes 0.3 s in node, the
memory of the process was 490–540 MB, and the wasm module with this model alone is
8.0 MB, 2.0 MB gzipped. Texts in wasm, whole and streamed, equal the native ones on nine
recordings.

## Status

- Run on the CPU only, natively, in node and in desktop browsers. No GPU backend was tried.
  The library type-checks for Android and iOS; it has not run on a phone.
- English only, as the model.
- The tokenizer only decodes.

## Licences

This crate is GPL-3.0-only. The model and its reference code are MIT, by Sahil
Mahendrakar, and so is Moonshine, by Useful Sensors, which it is built on. No weights
are in this repository.
