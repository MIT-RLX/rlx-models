# rlx-speech

Speech models, most of them small enough for browsers and phones, behind two traits: `Recognizer` (16 kHz mono in, text
out, whole or live) and `Synthesizer` (text in, samples out, whole or block by block).

| model | task | languages | files | licence of the weights |
|---|---|---|--:|---|
| [`earlybird`](../rlx-earlybird/README.md) | recognition, live first | English | 18 MB | MIT |
| [`tinyasr`](../rlx-tinyasr/README.md) | recognition, punctuation | 75, in 38 packs | 35 MB a pack | GPL-3.0 |
| [`miskal`](../rlx-miskal/README.md) | recognition, lower case without punctuation | English; Turkish | 8 MB | Apache-2.0; Turkish: Freya Community License |
| [`kirinki`](../rlx-kirinki/README.md) | dictation: leaves out fillers and corrected words | English | 84 MB | CC-BY-4.0 and Apache-2.0 |
| [`tiny-voca`](../rlx-tiny-voca/README.md) | speech | English, 2 voices | 8 MB | Apache-2.0 |
| [`paradee`](../rlx-paradee/README.md) | speech | English, Hindi, French, Spanish, 8 voices | 8 to 30 MB | Apache-2.0 |
| [`phonon`](../rlx-phonon/README.md) | speech, streams within a sentence | English | 65 MB | Apache-2.0 |
| [`chibi-tts`](../rlx-chibi-tts/README.md) | speech | Japanese, 2 voices | 10 MB | Apache-2.0 |
| [`caramel`](../rlx-caramel/README.md) | speech, 6 tones | English, 2 voices | 0.9 to 2.4 GB | Apache-2.0 |
| [`zonos3`](../rlx-zonos3/README.md) | speech, streams within a sentence | 43, 27 voices | 1.1 to 2.4 GB | Apache-2.0 |

```rust
use rlx_core::AssetSource;
use rlx_runtime::Device;

let mut asr = rlx_speech::recognizer("earlybird", &AssetSource::dir("earlybird"), Device::Cpu)?;
println!("{}", asr.transcribe(&pcm)?);

let mut tts = rlx_speech::synthesizer("paradee", &AssetSource::dir("paradee"), Device::Cpu)?;
let samples = tts.speak("Hello there.", Some("bf_isabella"))?;
```

Each model is a cargo feature; `asr` and `tts` group them, except `caramel` and `zonos3`, which are
too large and slow for pages and phones so far and have to be asked for. A model's own crate has more than the
traits do: languages, word times, confidence, speed. `node ../rlx-speech-web/web/fetch.mjs <model>
<dir>` downloads a model's files.

- Browsers: [`rlx-speech-web`](../rlx-speech-web/README.md)
- iOS and Android: [`rlx-speech-ffi`](../rlx-speech-ffi/README.md)

Run on the CPU and in WebAssembly only; no GPU backend was tried.
