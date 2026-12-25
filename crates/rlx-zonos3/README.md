# rlx-zonos3

Rust port of [ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini), a text-to-speech
model for 43 languages. A language model of 11 layers writes ten codec tokens a frame, 15
frames a second: nine layers are Gated DeltaNet, two are attention, and all but the first
have a mixture of 64 experts of which each token asks two. A causal decoder with an inverse
STFT turns the frames into 44.1 kHz audio. Everything runs as rlx graphs, and audio is
handed out while the rest is being made.

**Text normalization is ported for English only.** Text in the other 42 languages is read
as written, with line breaks made spaces: spell numbers out. Zyphra's optional package has
rules for eight more (zh, ja, ko, de, es, fr, it, pt); the rest it passes through as well.

## Checkpoint

One of three, and the release's voices next to it:

| Files | Bytes | From |
|---|---|---|
| `ZONOS3-Mini-Q8_0.gguf` + `mmproj-ZONOS3-Mini-F32.gguf` | 854,726,208 + 1,142,502,880 | [`ggml-org/ZONOS3-Mini-GGUF`](https://huggingface.co/ggml-org/ZONOS3-Mini-GGUF) `932e429` |
| `backbone-ptq.gguf` (Q4_0 experts, Q8_0) + `zac-keep2.gguf` | 663,150,624 + 452,325,440 | [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini/tree/main/gguf) `8843977`, in `gguf/` |
| `model.safetensors`, `config.json`, `tokenizer.json` | 2,393,730,512 + 6,717 + 561,504 | [`Zyphra/ZONOS3-Mini-hf`](https://huggingface.co/Zyphra/ZONOS3-Mini-hf) `e39d30d` |
| `voices.safetensors`, `voices.json` | 239,960 + 3,064 | the same |

A Q8_0 GGUF pair is the default, then any other, then `model.safetensors`. The names have to
stay as they are: the second file of a pair is found by `mmproj` or `zac` in its name.
Without `voices.safetensors` only the ggml-org pair has voices, by their recordings.
`voices.json` is only for `--list-voices`. Nobody publishes a Q4_K_M file; GGUF tensors may be
F32, F16, BF16, Q8_0, Q4_0, Q4_K, Q5_K or Q6_K, and only Q8_0 and Zyphra's pair were run.

The speaker encoder is in the ggml-org pair and the transformers package, not in Zyphra's
pair.

## Usage

```bash
rlx-zonos3 --model ZONOS3-Mini-GGUF --text "It costs \$5.50." --out out.wav
rlx-zonos3 --model ZONOS3-Mini-GGUF --voice Liesel --language de --text "Guten Morgen."
rlx-zonos3 --model ZONOS3-Mini-GGUF --clip me.wav --condition speaking_rate=14 --text "Hello."
rlx-zonos3 --model ZONOS3-Mini-GGUF --lines texts.txt --out take.wav
```

```rust
use rlx_core::AssetSource;
use rlx_runtime::Device;
use rlx_zonos3::Zonos3;

let mut tts = Zonos3::from_source(&AssetSource::from_path("ZONOS3-Mini-GGUF"), Device::Cpu)?;
tts.speak_streaming("It costs $5.50.", Some("Imogen"), &mut |block| {
    play(block); // at tts.sample_rate()
    true         // false stops
})?;
```

`speak_streaming_with` takes `Options`: language, seed, sampling, loudness, bandwidth and
speaking rate, classifier-free guidance, silence before the speech, and a limit on the
length. The defaults are the release's; the seed is 0 unless given, and the same seed gives
the same speech. The limit is on frames of speech, 15 a second; the silence in front is not
counted. Speech that does not fit in the model's context is an error, after the audio that did
fit has been handed out.

`--lines` writes a file for each line that has text, numbered by its line: `take-000.wav` for
the first.

A voice is one of the 27 of the release, by its recording's codes (the default, the most
faithful) or by its embedding (a single row, so speech starts sooner; the default in
wasm32). `speak_as` takes codes, an embedding, or nobody, for a voice the model makes up.
`embed_speaker` makes an embedding of a clip. As in the transformers package, there is no
encoder from a clip to codes.

Markup such as `<laugh/>` or `<shouting>...</shouting>` goes to the model as it is.

## Parity

The reference is the transformers package's code in PyTorch, in f32, transcribed into
`scripts/zonos3_dump_reference.py`. Errors are relative to the largest reference value.

| Published weights, CPU, `model.safetensors` | Largest error |
|---|---|
| language model, 146 rows of four takes | 4.7e-6 |
| codes of the four takes (249 frames), same seeds | none differ |
| audio of the four takes | 4.3e-5 |
| speaker embedding of an 11 s clip | 2.7e-6 |
| ggml-org pair: codec audio, speaker embedding | 3.0e-5, 2.9e-6 |
| Zyphra pair: codec audio (stored as F16) | 3.9e-3 |
| token ids, 47,418 texts in all languages, three tokenizer files | none differ |
| normalized English, 33,924 texts, against `zyphra-textnorm` 0.4.3 | none differ |

- The takes are a voice by its recording, one by its embedding with loudness and speaking
  rate set, a German one, and one with guidance at 2.
- This crate leaves out the audio of the silence rows in front, 0.2 s, which the package's
  whole waveform has and Zyphra's streaming server leaves out too.
- Quantized language models give other codes than the unquantized one for the same seed, so
  their takes are judged by word error rate, not sample by sample.
- Tiny random models cover the graphs offline: rows one by one and in chunks, the codec
  whole and streamed, takes, both GGUF layouts, and the packed kernels.

Word error rate of `openai/whisper-base` on 15 English sentences (158 words), voice
Savannah: 2.5% (4 errors) for the Q8_0 pair, for Zyphra's pair and
for the reference. All four are "riverbank" and "rainforest" for two words each. Five German
sentences with Liesel, Zyphra's pair: one of 40 words, "10" for "zehn".

```bash
cargo test --release -p rlx-zonos3
RLX_ZONOS3_DIR=ZONOS3-Mini-hf RLX_ZONOS3_REFERENCE=real.safetensors \
  RLX_ZONOS3_TEXTS=texts.json RLX_ZONOS3_GGUF=ZONOS3-Mini-GGUF \
  cargo test --release -p rlx-zonos3 -- --nocapture
```

The published-weights test needs 10 GB of memory.

## Speed

**No quiet machine was at hand, and none of these runs was real time.** The Xeon W-2140B (8
cores) was shared with four other builds and slowed down by its host, by a factor that went up
and down by more than four between runs. Take these as upper limits on time, not as speeds.

| Zyphra's pair, 3.0 s of audio | Time | First audio | Memory |
|---|---|---|---|
| native, best of the runs | 11.4 s (0.3× real time) | 4.6 s | 2.6 GB, and 1.1 GB of mapped files |
| wasm in node, one thread | 289 s (0.01×) | 43 s, 125 s for the first text | 3.3 GB |

The Q8_0 pair took 3.2 GB and 2.0 GB of mapped files. A native run keeps experts it has used in
f32, up to a quarter of the machine's memory.

**In a browser this is not practical yet**: a page would fetch 1,116 MB (Zyphra's pair and
`voices.safetensors`), use most of wasm32's 4 GB, and wait far longer than the speech lasts.
The wasm module with this model alone is 11.8 MB, 3.2 MB gzipped. The one take compared has the
native length, and its largest sample difference is 4.7e-5.

## Status

- Run on the CPU only, natively and in node. No browser and no GPU backend was tried. The
  library type-checks for Android and iOS; it has not run on a phone.
- English normalization only, see above.
- English was checked by speech recognition on 15 sentences and German on five. No other
  language was.
- Phoneme input and the edit model of the release are not supported, and neither are its
  other decoder and its codec encoder.
- Speech is one take: long texts are not cut into parts. The model reads at most 32,768 rows,
  36 minutes with the prompt.

## Licences

This crate is GPL-3.0-only. The network follows Zyphra's transformers package, which is MIT
and has parts of AntSpeaker and Transformers (Apache-2.0) and torchaudio (BSD-2-Clause). The
English normalization in `src/textnorm/zyphra` is ported from
[`zyphra-textnorm`](https://github.com/Zyphra/zyphra-textnorm): MIT, with NeMo's grammars
(Apache-2.0), sacremoses (MIT) and Unicode data (Unicode-3.0); its
[licence](src/textnorm/zyphra/LICENSE), [notice](src/textnorm/zyphra/NOTICE) and the licence
texts are there. The weights and voices are Apache-2.0. None are in this repository.
