# rlx-kirinki

[Kirinki-110M](https://huggingface.co/FeanorLabs/Kirinki-110M) English dictation on RLX: speech
to text with punctuation and capitals, then clean-up. Runs over a finished recording or live, in
a browser, on a phone or on a desktop.

Three steps, all of them ported:

1. Kirinki-110M, a FastConformer encoder (17 layers) with a TDT transducer and a CTC head, writes
   what was said.
2. Kirinki-Edit-14M, an ELECTRA-small tagger, takes out fillers and corrected phrases.
3. Rules write numbers, times, amounts, dates and web names in digits and signs.

| style | text |
|---|---|
| `Style::Raw` | Um, meet me at seven, actually eight thirty on v four point two. |
| `Style::Numbers` | Um, meet me at 7, actually 830 on v4.2. |
| `Style::Clean`, the default | meet me at 8:30 on v4.2. |

## Files

Give a directory or files in memory with one of these; the first that is there is used.

| | |
|---|---|
| `coreml/` | 84 MB, the default: `Preprocessor`, `Decoder`, `JointDecision` and `KirinkiEdit` `.mlmodelc`, each `model.mil` and `weights/weight.bin`, with `parakeet_vocab.json`, `kirinki_edit_vocab.txt` and `kirinki_edit_config.json` |
| `onnx/` | 219 MB, int8: `encoder.int8.onnx`, `decoder.onnx`, `joint_decision.onnx`, `kirinki_edit.int8.onnx` and the two vocabularies |
| `nemo/kirinki-110m.nemo`, `pytorch_edit/model.safetensors` | f32, from a directory only, with `kirinki_edit_vocab.txt` of one of the others; the only weights with the CTC head |

The Core ML files are read as plain weights (4 and 6 bit palettes, int8 for the decoder), so they
work everywhere, and they are the smallest set with the error rate of the f32 checkpoint. In
memory all matrices become int8 with a scale for every 32 values; `Options` keeps them in f32.

Without the `KirinkiEdit` files (7 MB) the text gets step 3 only.

A page fetches the `coreml` files and the module: 83.7 MB and 8.4 MB of wasm (2.2 MB gzipped)
with this model alone.

## Use

```bash
cargo run --release -p rlx-kirinki -- --model DIR speech.wav
cargo run --release -p rlx-kirinki -- --model DIR --live 100 --raw speech.wav
cargo run --release -p rlx-kirinki -- --model DIR --text "it costs um twenty five dollars"
```

```rust
use rlx_core::AssetSource;
use rlx_kirinki::{Device, Kirinki, Style};

let mut asr = Kirinki::from_source(&AssetSource::from_path("DIR"), Device::Cpu)?;
let text = asr.transcribe(&pcm)?; // 16 kHz mono
let words = asr.transcribe_words(&pcm)?; // as they were said, with times

asr.set_style(Style::Raw)?; // or set_clean(false)
for piece in mic {
    let (settled, tentative) = asr.push(&piece)?;
}
let text = asr.finish()?; // after an error call it again, or give the stream up with reset()
```

- The model takes 15 s at once. A longer recording is cut between two words where the gap is
  widest, and each part heard with 1.2 s of what comes before it. The authors cut every 13 s
  wherever that falls, which repeats and breaks words (see the table).
- A live stream recognises its open audio again as it grows. A sentence end with 0.64 s of
  silence, or 1.6 s of silence anywhere, settles the words; speech without a pause is cut like a
  long recording. At most 15 s of audio are kept, after an error also what is still to be gone
  through.
- With clean-up on, settled words stay tentative until the next ones show that they correct
  nothing ("at seven. Actually, eight.", with or without an "um" before it), or for 2 s of
  silence.
- `set_pace` says how often a stream listens again, `live_raw` gives its words as said.
- The text does not depend on how the audio is cut into pushes. So a caller that is late does not
  catch up by pushing more at once: all the audio is listened to as often as if it had come in
  time.

The tagger is the authors' and deletes real words at times: "ask not what your country can do for
you, ask what you can do for your country" loses its first "for you" with every set of weights,
here and in their code. `set_threshold` makes it more careful, `Style::Raw` leaves it out.

## Parity

The authors' own scripts (windows, search, tagging, number rules) are the reference, with NeMo
3.1 and transformers behind them for their Core ML calls. In f32, on four recordings of 5 to 17
s, largest difference over the largest value:

| | `.nemo` | Core ML files |
|---|---|---|
| features | 2.4e-5 | 2.4e-5 |
| encoder | 6.5e-6 | 1.9e-6 |
| CTC scores | 5.1e-6 | |
| tagger scores | 2.9e-6 | 1.5e-6 |

Tokens and their times are the same. So is every text, raw and cleaned, on 200 recordings with
either set of weights (100 of LibriSpeech test-clean, 100 of
[DisfluencySpeech](https://huggingface.co/datasets/amaai-lab/DisfluencySpeech) test). The number
rules give the authors' output on 200,000 made-up sentences.

Word error rate, normalised as the Open ASR leaderboard does, one run of the first 100 recordings
of each set:

| | reference, f32 | here, f32 | here, int8 (default) | here, live |
|---|---|---|---|---|
| LibriSpeech, raw, Core ML files | 3.27 % | 3.27 % | 3.32 % | 3.02 % |
| LibriSpeech, raw, `.nemo` | 3.32 % | 3.32 % | | |
| LibriSpeech, raw, ONNX files | 3.22 % | | 3.32 % | |
| LibriSpeech, cleaned, Core ML files | 3.73 % | 3.73 % | 3.83 % | |
| Disfluency, raw against the verbatim text | 5.45 % | 5.45 % | 5.40 % | 5.40 % |
| Disfluency, raw against the cleaned text | 10.79 % | 10.79 % | 10.74 % | |
| Disfluency, cleaned against the cleaned text | 8.82 % | 8.82 % | 8.77 % | 8.92 % |
| ten recordings of 43 to 113 s, raw | 5.34 % | | 2.82 % | 2.82 % |

The live column is from before the last change to the live stream. Its texts since then and before,
both scored with the normaliser of openai-whisper: 3.21 % (3.11 %) on LibriSpeech, 5.35 % (5.40 %)
and, cleaned, 8.80 % (8.90 %) on Disfluency, 2.71 % (2.81 %) on the long recordings.

The last row joins ten LibriSpeech recordings each, 0.2 s apart; there the reference is their
15 s windows. The CTC head, greedy, has 3.42 % on LibriSpeech. The ONNX reference is their int8
arithmetic in onnxruntime; here those weights are widened and rounded again.

```bash
cargo test --release -p rlx-kirinki
RLX_KIRINKI_MODEL=REPO RLX_KIRINKI_REF=REF.safetensors \
  cargo test --release -p rlx-kirinki real -- --nocapture
```

The first runs small random networks from `tests/fixtures`. `scripts/kirinki_dump_reference.py`
makes those, `REF.safetensors` and the reference texts.

## Speed

CPU only, 16 threads, on a machine busy with other work, where the same run took up to nine
times longer from one hour to the next. So these are bounds, not benchmarks:

- Native, recordings: 0.05 to 0.6 of real time over the sets above, at load averages of 20 to 60.
  An 11 s recording took 1.9 to 4 s at a load of 9, and 380 MB at the peak.
- Native, live in pushes of 0.1 s: 0.22 to 0.57 of real time over the sets above, at load averages
  of 16 to 42. That is an average over each set, not the longest wait for one push. Three such runs
  at once took 2.2 to 4.4. All graphs together need 470 MB.
- What makes live slow: at the default pace of 0.125 the network computes about 8 times the audio
  that comes in, by a count over 64 s of made-up speech without a pause; 4 times at 0.25, 2 times
  at 0.6 (the default in a browser), 1.3 times at 1. With a pause after every ten words it is 7,
  6, 3 and 4 times, because every pause is listened to before its words are settled.
- Node, one thread, simd128: 7 to 32 s of CPU time for the 11 s recording, 5 to 14 s for up to 6 s
  of audio, 780 MB for the process. The text is the native one on 20 short recordings and one of
  43 s.
- Live in Node: 36 to 41 s of CPU time for those 11 s, so it did not keep up on this machine.
  Most pushes only store audio, but one that listens again takes as long as a recording of that
  length. Call it from a worker, and use a larger `set_pace` on a slow device.

## Not done

- Phones: the library type-checks for `aarch64-linux-android` and `aarch64-apple-ios`, nothing
  was run on one. No browser was run either, only Node.
- Other backends compile behind the usual features and are untested.
- The zip of the Core ML files is not read; unpack it.

## Licence

This crate is GPL-3.0. The speech model is CC-BY-4.0 (Feanor Labs, from
`nvidia/parakeet-tdt_ctc-110m`); the tagger and the authors' scripts, from which `src/edit.rs`
and `src/itn.rs` are ported, are Apache-2.0. Pinned: revision
`1235d822bffaca1bba101d70e9e6ca458c9191cf`. LibriSpeech (CC-BY-4.0) and DisfluencySpeech
(Apache-2.0), used for the table, are not included.
