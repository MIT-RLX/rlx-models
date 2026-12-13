# rlx-qwen-svg

[Qwen-SVG](https://github.com/QwenLM/Qwen-SVG) (Qwen-Image team, December 2026)
generates images, video, text and sound as one SVG document. CodeImage covers
paths and gradients, CodeVideo uses `<animateTransform>` and CSS keyframes,
CodeLanguage uses `<text>` or glyph paths, and CodeAudio handles sound.

**What is released:** a README and a tech report. There is no checkpoint, no
inference code and no named base model (see [The model](#the-model) for what
is known and how it will plug in). This crate therefore implements what the
format pins down, which is CodeAudio, so that RLX can play, write and check
the audio of Qwen-SVG documents. The rest of an SVG renders in any browser.

## CodeAudio

```xml
<audio xmlns="urn:audio-mdct" profile="mdct-r16000-h512-q9-legacybg"
       rate="16000" samples="70400" duration="4.4s" noiseGain="0.5" peak="0.99">
  <g id="mdct-main">
    <g at="0s" gainDb="-32">                         <!-- 16 frames, base gain -->
      <cosine at="0.032s" gainOffsetDb="3" bins="18:-7 37:-8,-6"/>
    </g>
  </g>
  <g id="stochastic-background">                     <!-- 11 fixed bands -->
    <band lo="0" hi="10" knots="0s:-100 1.2s:-64 4.416s:-100"/>
  </g>
</audio>
```

- **Frames.** Frame `t` is an MDCT frame of `2·hop` samples with a sine
  window, starting at mix sample `t·hop`. The output drops the first hop.
- **Coefficients.** In `bins`, a run `k:q₀,q₁,…` gives up to 16 consecutive
  coefficients. A run never crosses `hop/16`, `hop/4` or `hop/2`. With
  `q ∈ −9…9`, the weight is `sgn(q)·10^(g/20)·(|q|/9)²`, where `g` is
  `gainDb + gainOffsetDb`.
- **Background.** Bins left at zero get uniform noise at their band's
  envelope level. The envelope is in dB, linear between knots, and silent at
  −100 or below. The noise comes from a single xorshift32 stream seeded
  73421.
- **Mix and peak.** Accumulation is in f32. If the peak exceeds `peak`, the
  whole track is scaled down.
- **Scenes.** A scene document with both visuals and sound stores its track as
  a separate SVG document inside the CDATA of
  `<metadata id="av-export-audio">`.

### The decoder

`codeaudio` is a port of the JavaScript decoder that Qwen-SVG embeds in every
document with sound. It keeps every validation rule, including timestamps
exactly on the hop grid, the integer grammar, run spans, segment and row
ordering, band edges, and knots covering the whole track. A document this
crate accepts therefore plays in a browser.

Synthesis follows the reference step by step:
- bases built by the same Chebyshev recurrence, not `cos` per tap;
- the same noise stream order (frame, then band, then bin);
- f64 weights and an f32 mix (`Math.fround`);
- the same peak scaling;
- V8's math, not the platform's (`fdlibm.rs`). `Math.sin` and `Math.cos` are
  fdlibm, and macOS `sin`/`cos` round differently on about 4% of the window
  and basis taps. `Math.pow` is the platform `pow`, but Rust folds
  `pow(10, x)` into `exp10`, which differs on 0.3% of gains, so the base is
  hidden from the optimizer.

V8's fdlibm is compiled with FMA contraction on arm64 (clang's default) and
without it on x86-64, so the reference itself differs between the two in the
last bit. The port follows arm64: Node 26 (V8 14.6) on Apple silicon matches
bit for bit on every `sin`/`cos` input a decode can reach (13,056 window
taps and 19,584 basis seeds over all ten hops) and on 3.2 million `pow`
inputs. Browsers differ again: Chrome builds V8 with glibc's `sin`/`cos`, and
Safari uses the system library.

Validation reads attributes the way the DOM hands them over. Line ends are
normalized, tabs and newlines in attribute values become spaces, and the
scene metadata is read as `textContent`. `Number()` accepts `0x`, `0o` and
`0b`. The reference's text guard against `<!DOCTYPE` and `<!ENTITY` runs
outside CDATA and comments, and a `<parsererror>` element anywhere refuses
the document.

```rust
let audio = rlx_qwen_svg::codeaudio::synthesize_file(&std::fs::read_to_string("scene.svg")?)?;
// audio.samples: Vec<f32>, audio.rate: 16000 | 24000
```

### The encoder

Qwen's encoder is not published, so `encode` is RLX's own. It writes
documents the reference decoder accepts:

1. MDCT analysis on the decoder's frame grid. Analysis and synthesis form a
   TDAC pair: unquantized and with every bin kept, the round trip is exact
   (test `analysis_and_synthesis_are_a_tdac_pair`).
2. The `--max-bins` largest coefficients in each frame. The frame gain is the
   smallest integer dB that covers the largest of them, and `q` inverts the
   q9 weight.
3. Dropped energy goes to the background, as per-band RMS in dB, simplified
   to linear knots within `--knot-db`.

Measured on a 3 s synthetic voiced signal (harmonics, vibrato, light noise) at
16 kHz, hop 512:

| `--max-bins` | document | SNR | SNR, `--no-background` |
|---:|---:|---:|---:|
| 8 | 11.0 KB | 5.6 dB | 8.0 dB |
| 24 | 16.9 KB | 10.2 dB | 12.6 dB |
| 64 | 33.3 KB | 15.0 dB | 16.6 dB |

The background lowers waveform SNR by design. It restores band energy with
random phase, which is what the format intends for noise-like content.
Decoding takes about 10 ms for a 3 s track.

## CLI

```bash
just qwen-svg decode doc.svg -o out.wav            # float WAV; --raw for bare f32
just qwen-svg encode in16k.wav -o track.svg --max-bins 24 [--hop 512]
just qwen-svg info doc.svg
```

Input must be 16 or 24 kHz mono, so resample first. Allowed hops are 128,
192, 256, 384, 512, 576, 768, 1024, 1152 and 1536. At 24 kHz, `hop / rate` must
also be a short decimal (192, 384, 576, 768, 1152 or 1536).

## Tests

- `just test-qwen-svg` needs no downloads. It checks the XML reader, the
  grammar and range rules, band edges against a published document, the
  noise stream, the recurrence against direct cosines, TDAC, and V8's
  `sin`/`cos`/`pow` results at inputs where the platform's differ. It
  round-trips every rate and hop combination. It also checks background
  energy, peak limiting, scene unwrapping, DOM attribute normalization, and
  19 malformed variants the reference also refuses.
- `just test-qwen-svg-parity a.svg:b.svg` checks sample-for-sample parity.
  The arguments are published Qwen-SVG documents with sound, for example the
  ones linked from the Qwen-SVG README. Their own decoder is extracted at run
  time from the first listed document that carries it, which keeps it out of
  this repository. It runs under Node in a
  `node:vm` context that sees only a small DOM shim: no `require`, `process`
  or file system. That shim is an XML reader independent of `xml.rs`. The test
  decodes each listed document plus three that this encoder writes (16 kHz
  hop 512 and 1024, 24 kHz hop 576, with noise fill and peak limiting), and
  requires identical f32 bits.

**Result (Node 26, V8 14.6, Apple silicon): identical f32 bits on every
sample.** That covers two published documents (a hop-1024 track of 120,150
samples and a hop-512 scene of 70,400) and the three encoder documents (16 kHz
hop 512 and 1024, 24 kHz hop 576), all with noise fill and peak limiting. The
track's output also correlates with Qwen's published MP3 at 0.9986 at lag 0,
close to the limit of a 40 kbps MP3.

## The model

**Status (checked 2026-12-10):** no weights. The
[QwenLM/Qwen-SVG](https://github.com/QwenLM/Qwen-SVG) repository holds the
README (English and Chinese) and the tech report, with no tagged release. The
`Qwen` organization on Hugging Face has no SVG model; its newest uploads are
Qwen4-35B-A3B (2026-12-03) and Qwen-Image-2.1. The report gives no parameter
count, base model or context length.

The report does fix the interface, and that determines most of what a
checkpoint must be:

- **Inputs:** text, or text and a reference image
  (NaturalLanguage-PixelImage-to-CodeVideo-CodeAudio). Image input needs a
  vision encoder, so the model is a vision-language model.
- **Output:** SVG text only, sound included. CodeAudio is coefficients written
  as attributes, so there is no audio codec, audio vocabulary or diffusion
  decoder: an ordinary text head over an ordinary tokenizer.
- **Output length:** with the Qwen tokenizer, and the player `<script>` left
  out (it is boilerplate, not model output), the published scene is
  21,048 tokens (8,607 of them audio) and the standalone track 14,915
  (14,052 audio). That needs at least a 32K context and a model that stays
  coherent over long outputs.

The expected release is a standard Hugging Face directory. It would hold
`config.json` with a text and a `vision_config`, sharded bf16 safetensors with
an index, `tokenizer.json`, a chat template and `preprocessor_config.json`.
That is an inference: a December 2026 Qwen release with image input most
likely starts from a current Qwen vision-language model.

When it lands:
1. Check whether the architecture is one RLX already runs (`rlx-qwen35`
   reads Qwen3.5/3.6 Hugging Face directories directly; Qwen3 goes through
   `rlx-qwen3`; Qwen4 through `rlx-qwen4exp`). A stock architecture should
   need no model code, only a fetch recipe and a parity check against the
   released reference.
2. Pipe the generated document through `rlx-qwen-svg decode` (or
   `synthesize_file`), which already plays exactly what Qwen's player plays.
3. Measure decode speed: a 20K-token document is minutes even at tens of
   tokens per second.

**Serve it with the native decode path.** `rlx-openai` falls back to
re-running the whole context for each token for families without native
prefill and decode, which is quadratic and not usable at these lengths.

Until then, community text-to-SVG fine-tunes of small Qwen models run on the
existing runners. They are not Qwen-SVG: none writes animation or CodeAudio.
For example, `thesantatitan/qwen3-0.6B-svg-sft` (Qwen3, f32 safetensors) runs
on `rlx-qwen3` at 40–60 tokens/s on Metal, with greedy tokens identical to
transformers. At that size it loops on most prompts.
