# rlx-speech-web

The small speech models of [`rlx-speech`](../rlx-speech/README.md) in a page: recognition from the
microphone or a file, and speech, all on the visitor's device. WebAssembly with SIMD, one thread.

```bash
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.129   # Cargo.lock's version
crates/rlx-speech-web/build.sh                     # all eight models: 13.2 MB, 3.4 MB gzipped
crates/rlx-speech-web/build.sh earlybird           # one model: 8.0 MB, 2.0 MB gzipped
python3 -m http.server -d crates/rlx-speech-web    # then open /web/
```

`web/` is a demo page. [`web/speech.js`](web/speech.js) is the part to take over: a class that runs a
model in a worker, a microphone reader and a player.

```js
import { Speech, Player, microphone } from "./speech.js";

const asr = new Speech();
await asr.load("earlybird", (bytes) => progress(bytes));
const stop = await microphone(async (pcm) => {
  const [fixed, tentative] = await asr.call("push", { pcm }); // fixed text no longer changes
});
await stop(); // the last block has been pushed
const text = await asr.call("finish");

const tts = new Speech();
const { sampleRate, voices } = await tts.load("paradee");
const player = new Player(sampleRate);
await tts.call("speak", { text, voice: voices[0] }, ({ pcm }) => player.play(pcm));
```

A recognizer that is behind should get what has gathered in one `push`, as
[`web/main.js`](web/main.js) does. The files come from their hubs, at the revisions in
[`web/models.js`](web/models.js), and stay in the browser's cache; a page with visitors should host
its own copies.

## Speed

`web/selftest.mjs` in headless browsers on a Xeon W-2140B at 3.2 GHz, second call, one run each:

| | Chromium | Firefox | WebKit |
|---|--:|--:|--:|
| earlybird, 11 s recording | 1.8 s | 1.8 s | 1.9 s |
| earlybird live, a push of 80 ms: median / slowest | 87 / 383 ms | 95 / 382 ms | 93 / 407 ms |
| tinyasr, 11 s recording | 3.3 s | 3.4 s | 3.4 s |
| tinyasr live: median / slowest | 2 / 2795 ms | 2 / 2790 ms | 1 / 2864 ms |
| miskal, 11 s recording (1) | 2.2 s | 2.1 s | 1.9 s |
| kirinki, 11 s recording (1) | 2.7 s | 2.9 s | 2.7 s |
| tiny-voca, 2.8 s of speech | 0.35 s | 0.32 s | 0.33 s |
| paradee, 3.4 s | 0.28 s | 0.26 s | 0.25 s |
| chibi-tts, 3.1 s: first sound / all (1) | 0.20 / 0.40 s | 0.19 / 0.36 s | 0.18 / 0.35 s |
| phonon, 3.0 s: first sound / all | 0.18 / 2.6 s | 0.18 / 2.8 s | 0.19 / 2.8 s |

(1) Measured later, on a busier machine.

- **phonon only just keeps up with speech here**, and in Node fell to 0.7 times real time when the
  machine was busier. A page has to let it get ahead before playing, more so on a slower device. The first call of every model also builds its graphs.
- For earlybird live, 80 ms pushes one by one do not quite keep up here; gathered, they do.
- tinyasr's slowest pushes are those that decode a whole sentence again.

## Checks

```bash
npm i playwright && npx playwright install chromium firefox webkit
for m in earlybird tinyasr miskal kirinki tiny-voca paradee chibi-tts phonon; do
  node crates/rlx-speech-web/web/fetch.mjs $m weights/$m
done
node crates/rlx-speech-web/web/selftest.mjs weights speech.wav chromium firefox webkit
crates/rlx-speech-web/build.sh --node && node crates/rlx-speech-web/node/run.mjs \
  crates/rlx-speech-web/pkg asr earlybird weights/earlybird speech.wav
```

Not tried: phones' browsers, and the `webgl` backend.

For English, Paradee is verified with spaCy's model 3.8.0. The hub has 3.7.1, which the page uses:
688 of 700 ordinary sentences get the same phonemes, and 426 of 458 made of awkward cases.
