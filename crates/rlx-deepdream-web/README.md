# rlx-deepdream-web

DeepDream in the browser: [`rlx-deepdream`](../rlx-deepdream/README.md)
compiled to WebAssembly, on the CPU (wasm SIMD) or WebGPU. Everything runs
client-side: the network graph, its autodiff backward pass, and the octave /
jitter loop. Pick the network on the page:

| Model | Download | From |
|---|---|---|
| GoogLeNet (Inception v1) | 52 MB | [`lucid-dl/googlenet`](https://huggingface.co/lucid-dl/googlenet) (torchvision's weights) |
| DINOv2 ViT-S/14 | 84 MB | [`facebook/dinov2-small`](https://huggingface.co/facebook/dinov2-small) |
| DINOv2 ViT-S/14 + registers | 84 MB | [`facebook/dinov2-with-registers-small`](https://huggingface.co/facebook/dinov2-with-registers-small) |
| DINOv3 ViT-S/16 | 82 MB | [ungated mirror](https://huggingface.co/Tooony133/dinov3-vits16-pretrain-lvd1689m) of the gated `facebook/dinov3-vits16-pretrain-lvd1689m` (DINOv3 license) |
| SigLIP 2 B/16 | 327 MB | [`google/siglip2-base-patch16-224`](https://huggingface.co/google/siglip2-base-patch16-224): image tower only, by HTTP ranges, from a 1.4 GB file |

The list is `web/models.js`: Hub or local URLs, the presets, and the
self-test objectives. Each preset list is GoogLeNet's named layers, or five
blocks spread over a ViT's depth.

## Run

```sh
just deepdream-web-serve      # fetches the weights, builds, serves
# open http://127.0.0.1:8787/crates/rlx-deepdream-web/web/
```

Press **Load GoogLeNet**, open an image (or drop one on the canvas, or use
the test card / noise), pick what to dream, press **Dream**. The image is
redrawn after every step, so you watch it grow octave by octave. **Use result**
dreams again on what is on screen, and **Save PNG** downloads it.

**Weights.** By default the page downloads from the Hugging Face Hub. The Hub
sends CORS headers, so this works from any origin, including a static host.
- **Caching:** the worker keeps each download in Cache Storage, so it is
  fetched once, not on every visit.
- **ViTs:** `config.json` (head count) and `preprocessor_config.json` (pixel
  statistics) are fetched alongside the weights.
- **SigLIP 2:** the worker reads the safetensors header with one range
  request and fetches only the image tower's tensors. Neighbouring tensors are
  merged into one request, and the result is rebuilt as a compact safetensors
  file.
- **In wasm:** safetensors are read out of the JavaScript array one tensor at
  a time, so the file never enters the wasm heap whole (30 MB of wasm memory
  after loading GoogLeNet).
- **Other sources:** **This server** reads `weights/vision/…`
  (`just fetch-deepdream-models`), and **From files…** takes the weights plus,
  for a ViT, its two JSON files.
- **Address bar:** `?model=dinov3-vits16`, `?source=hub|server` and
  `?weights=URL` set these from the URL.

A 512×384 dream, 4 octaves × 10 steps, takes 4.0 s on WebGPU and 19 s on
the wasm CPU backend (headless Chrome, M-series Mac).

## Static website

```sh
just deepdream-web-dist [OUT]        # default target/deepdream-web
python3 -m http.server -d target/deepdream-web 8080   # or upload OUT anywhere
```

`OUT` holds only the runtime files: `index.html`, `main.js`, `worker.js`,
and `pkg/` with the wasm module and its loader (7.9 MB), plus a `.nojekyll` so
GitHub Pages serves the folder as is. It needs no server code: every path is
relative, the weights come from the Hugging Face Hub, and threads are not
used, so no cross-origin-isolation headers are needed. On a host without
`/weights/` the page disables the "This server" choice after a `HEAD` check.
The host should serve `.wasm` as `application/wasm` (GitHub Pages and
`python3 -m http.server` do). With another type the module still loads, just
without streaming compilation.

Checked by serving only `OUT` (`serve.py --root target/deepdream-web`) in
headless Chrome: 512×384, 4 octaves × 10 steps from the Hub weights took
3.5 s on WebGPU and 16.2 s on the wasm CPU backend.

## Layout

| | |
|---|---|
| `src/lib.rs` | `Session` (plain Rust: network, compiled graphs, the `DreamRun` in progress) and its `DeepDream` wasm-bindgen wrapper: `start(rgba, w, h, options)`, `stepAsync()`, `frame()`, `gradientAsync(…)` |
| `web/worker.js` | runs the model in a Web Worker, posts a frame per step |
| `web/main.js`, `index.html` | controls, image input, drawing |
| `web/selftest.sh`, `compare.py` | headless Chrome vs native |
| `examples/selftest_native.rs` | the self-test's run, natively |

Stepping is a Promise on every backend because WebGPU reads results back
asynchronously; the library side is `Dreamer::tiled_gradient_async`.
Compiled graphs are cached per tile shape, and kept while the layers stay the
same.

## Tests

```sh
just deepdream-web-selftest cpu      # or webgpu; MODEL=dinov3-vits16 …; SOURCE=hub fetches from the Hub
```

The script opens the page in headless Chrome with `?selftest=1&model=…` and
runs the same steps natively (`examples/selftest_native.rs`, same model from
`weights/vision/`). It compares two things:

- **The gradient on a fixed 160×120 test card** (each model's `selftest`
  objectives in `models.js`). This is the tight check: the objective agrees
  to ≤ 3e-6 relative, with gradient cosine 1.0 and max difference ≤ 1e-5 of
  max|g|.

  | Model | WebGPU | wasm CPU |
  |---|---|---|
  | GoogLeNet | 7e-9 of 1.2e-2 | 2.9e-8 of 1.2e-2 |
  | DINOv2-S | 5e-9 of 2.9e-4 | 2.2e-9 of 2.9e-4 |
  | DINOv2-S + registers | 1.7e-8 of 9.2e-4 | |
  | DINOv3-S | 2.5e-6 of 1.9e-1 | |
  | SigLIP 2 B/16 (from the Hub, image tower only) | 6e-6 of 2.3e-1 | |

- **A short dream** (2 octaves × 3 steps), checking the loop end to end. Only
  step 0, which has the same input in both runs, is compared (to 1e-5), and
  every objective must be finite. After that the trajectory is chaotic:
  normalized ascent amplifies rounding differences step by step. Even two
  native backends part ways: SigLIP 2 on CPU vs Metal reaches objectives of
  1.22 vs 1.33 after one step. With jitter, a ViT's objective need not even
  rise over three steps (it doesn't for DINOv2-S, in either run).

`?bench=1&backend=webgpu&layers=…&maxSize=…` dreams the test card with the
page's settings and POSTs the time and the result as a PNG.

## License

GPL-3.0-only. © 2026 Eugene Hauptmann, Nataliya Kosmyna.
