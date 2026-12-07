# rlx-dpdfnet

[DPDFNet](https://huggingface.co/Ceva-IP/DPDFNet) causal speech enhancement (Ceva;
DeepFilterNet2 with dual-path RNN blocks) on RLX, built the way
[fast-dpdfnet](https://github.com/suyash-singh101/fast-dpdfnet) runs it: one graph call
processes `T` 10 ms frames of `B` independent streams, instead of the upstream export's one
frame of one stream per call.

It removes background voices, traffic and horns from speech. All eight of Ceva's ONNX
exports run, read natively (protobuf, no ONNX Runtime), in f32 or fast-dpdfnet's INT8, and
each exports as an `.rlxp` package rlx runs on its own.

| model | rate | DPRNN blocks | layout |
|---|---|---|---|
| `baseline` | 16 kHz | 0 | 32-band ERB filterbank |
| `dpdfnet2`, `dpdfnet4`, `dpdfnet8` | 16 kHz | 2, 4, 8 | 32-band ERB filterbank |
| `dpdfnet2_8khz`, `dpdfnet8_8khz` | 8 kHz | 2, 8 | every bin, learned projections |
| `dpdfnet2_48khz_hr`, `dpdfnet8_48khz_hr` | 48 kHz | 2, 8 | every bin, learned projections |

(`layout::Layout` has the three families' sizes; they are read from each export's `profile`.)

```sh
just fetch-dpdfnet                                   # all eight (or name some)
just dpdfnet enhance noisy.wav clean.wav             # baseline, 8 or 16 kHz WAV
just dpdfnet enhance noisy48k.wav clean.wav --weights weights/audio/dpdfnet/dpdfnet8_48khz_hr.onnx
just dpdfnet enhance noisy.wav clean.wav --precision int8
just features=metal dpdfnet enhance noisy.wav clean.wav --device metal
just dpdfnet bench --weights weights/audio/dpdfnet/dpdfnet4.onnx --streams 1,8 --chunk-frames 1,4,10
just export-dpdfnet-rlxp                             # <model>-f32.rlxp, <model>-int8.rlxp for each
```

`just dpdfnet-demo` (`examples/demo.rs`) shows one model end to end. Pass `--weights` to
pick the model, `--wav` for your own clip and `--device` for a backend. Without `--wav` it
uses the fixture's real noisy speech.

1. **The model:** its rate, frame, DPRNN blocks, latency and weight size in f32 and INT8.
2. **Input → output:** `noisy.wav`, `enhanced-f32.wav` and `enhanced-int8.wav` in
   `--out`. Also the level change on the quietest and loudest fifth of the input's 10 ms
   frames, and how close INT8 is to f32. On the baseline fixture the quiet frames, mostly
   noise, drop 17.7 dB and the loud frames, mostly speech, drop 0.4 dB. INT8 is 52 dB
   from f32. There is no clean reference, so these are a guide, not a quality score.
3. **Streaming, 10 ms per call:** per-call time against the 10 ms budget, and a check that
   the result matches one call over the whole clip.
4. **Bench:** 1, 4 and 16 streams through shared calls, × real time.

```rust
use rlx_dpdfnet::{DpdfNet, Device};

let mut net = DpdfNet::load("weights/audio/dpdfnet/dpdfnet4.onnx".as_ref(), Device::Cpu)?;

// A whole recording, output time-aligned with the input.
let clean = net.enhance(&noisy, net.sample_rate(), net.sample_rate())?;

// Live streams: each owns its state, so streams join and leave between calls.
let (mut a, mut b) = (net.stream(), net.stream());
let out = net.process_batch(&[&pcm_a, &pcm_b], &mut [&mut a, &mut b], 16_000, 16_000)?;
```

Each model runs at its own rate; the 16 kHz models also take and return 8 kHz through a
streaming half-band resampler.

## What fast-dpdfnet changes, and how it lands here

| fast-dpdfnet | here |
|---|---|
| Rebuild the `T = 1, B = 1` export as a `[B, T]` graph: each ring buffer its own input/output | `graph::build_graph(b, t, …)`, every carried state (`graph::state_specs`) an input and output; compiled once per shape |
| Grouped linears (`Split → G × Gemm → Concat`) as one batched matmul | `[G, B·T, in] × [G, in, out]` |
| GRU: input projection for all frames at once, recurrence unrolled | same, for the five GRUCells and each DPRNN block's inter-chunk GRU (batch `B·bins`) |
| Fold `df_conv0` (two 1-channel 3×3 convs + 1×1) into one `[64, 2, 3, 3]` conv | done at load (`Weights::graph_params`) |
| Pad `df_convp` 5 → 8 channels per group for AVX2 `Nchwc` | not needed: no ONNX Runtime layout pass |
| Per-channel INT8 for the recurrent matrices (`quantize_dynamic`, QInt8) | `Precision::Int8`: the same int8 weights byte for byte, ONNX Runtime's `DynamicQuantizeLinear` → `MatMulInteger` arithmetic per row (see INT8) |
| Batched `[B, T]` runtime for the baseline only (the DPRNN models get its `T = 1` drop-in) | every model: the DPRNN blocks' bidirectional intra-chunk GRU is one `Op::Gru` over each frame's bins |
| ~150 KB state per stream | 123 KB for the baseline: the export's flat state keeps one spare frame per ring buffer |

The ERB / spectral features (with their running-mean normalizers), the Vorbis STFT and the
8 ↔ 16 kHz half-band resampler run on the host, as in fast-dpdfnet; everything from the
features to the enhanced spectrum is one RLX graph.

Details that differ from fast-dpdfnet on purpose:

- **Checkpoint layout.** The Hub files were re-exported since fast-dpdfnet was written: the
  baseline is now `onnx/baseline.onnx`, the grouped linears are packed `[G, in, out]`
  tensors and the anonymous initializers are numbered differently. fast-dpdfnet's batched
  exporter fails on it (`KeyError: 'onnx::Conv_1436'`). Here anonymous tensors are named from
  the node that reads them (`Conv`, the DPRNN `GRU`, `fc_intra`'s `MatMul`), and the load
  checks every tensor against `Arch::manifest` in both directions, plus the export's
  `n_fft`, `hop_length`, bins and `state_size` against the layout.
- **Latency.** End to end a model lags its input by five hops (800 samples at 16 kHz): one
  of STFT framing, two of mask look-ahead, two for the deep filter's centre tap, measured on
  the export itself. `enhance` removes exactly that (`Layout::latency`). fast-dpdfnet's
  `enhance` removes 320, so its output is 30 ms late (its own sample WAVs cross-correlate
  best at lag 480; Ceva's sample WAVs and this crate's output at lag 0). By the half-band
  filter's group delay, its 8 kHz crops are off as well (upsampled audio 2 samples late at
  16 kHz, downsampled audio 7.5 samples early at 8 kHz; derived, not measured). Here the
  offsets are 16, and 8 after one leading zero, so 16 kHz sample `2k` is 8 kHz sample `k`.

## Parity

Against each of Ceva's exports run frame by frame in ONNX Runtime 1.32
(`scripts/dpdfnet_reference.py`: one frame, one stream, the flat state threaded through),
3 s of real noisy speech (fast-dpdfnet's `scenario1_voices_1_noisy.wav`, resampled for the
8 and 48 kHz models), waveform after overlap-add, `T = 10`:

| model | f32 (max \|Δ\| / SNR) | INT8 vs ONNX Runtime INT8 | INT8 vs f32 |
|---|---|---|---|
| baseline | 9.5e-7 / 127.6 dB | 83.7 dB | 53.6 dB |
| dpdfnet2 | 3.6e-7 / 132.6 dB | 63.3 dB | 52.3 dB |
| dpdfnet4 | 3.8e-6 / 121.8 dB | 61.9 dB | 49.3 dB |
| dpdfnet8 | 4.2e-7 / 131.8 dB | 57.6 dB | 49.4 dB |
| dpdfnet2_8khz | 3.7e-7 / 134.6 dB | 65.6 dB | 52.4 dB |
| dpdfnet8_8khz | 4.5e-7 / 133.1 dB | 59.7 dB | 49.1 dB |
| dpdfnet2_48khz_hr | 3.0e-7 / 134.9 dB | 56.0 dB | 46.7 dB |
| dpdfnet8_48khz_hr | 3.0e-7 / 134.7 dB | 61.9 dB | 47.8 dB |

That is the CPU. Metal, MLX, wgpu, CUDA and ROCm pass the same tests (f32 within 1e-5 and
100 dB of the export at `T` = 1, 4, 10 on every model). CUDA does so with TF32 off, which
the tests set unless `RLX_CUDA_NO_TF32` is given; with TF32 on, f32 parity is ~96 dB. On ROCm the tests
run in parallel needed an rlx-rocm fix: executables driven from several threads at once had
interleaved their HIP calls. They are now serialized, and the suite passes run concurrently. fast-dpdfnet's own bar for "lossless" is 5e-5 and
105 dB. The same tests check that four streams batched with membership changing every call
match each stream run alone (to 1e-5), that `enhance` is time-aligned, and that the
half-band resampler matches fast-dpdfnet's `dsp.py` (to 1e-6).

```sh
just fetch-dpdfnet
just dpdfnet-fixtures .venv-dpdfnet/bin/python noisy16k.wav ../fast-dpdfnet   # numpy, onnxruntime, scipy (+ onnx)
just test-dpdfnet-parity cpu
just features=metal test-dpdfnet-parity metal
just test-dpdfnet                                   # unit tests (no weights) + parity if fixtures exist
```

## INT8

`--precision int8` / `Precision::Int8` is fast-dpdfnet's `qint8` model: every matrix its
quantizer touches — the five GRUCells, and in a DPRNN model each block's inter-chunk GRUCell
and `fc_inter` — quantized per output channel (symmetric, `[-127, 127]`), their inputs
quantized to uint8 at run time, integer products, one f32 rescale and the bias; everything
else f32.

- **Weights:** `weights::quantize_per_channel` reproduces ONNX Runtime's quantizer — every
  quantized matrix and its scales are byte-identical to fast-dpdfnet's `t1_qint8.onnx`, for
  all eight models.
- **Matmul:** the graph's `project` is one `Op::DynQuantMatMul`: `DynamicQuantizeLinear`
  (`scale = (max(x,0) − min(x,0)) / 255`, rounded zero point), `MatMulInteger` against the
  int8 levels (`[out, in]`), then `scale · w_scale` and the bias, checked element for
  element against ONNX Runtime's arithmetic. The CPU runs the products as integers: SME2
  `SMOPA` outer products for several rows on chips that have them (Apple M4 and later),
  NEON `SDOT` dot products otherwise. Metal, MLX, wgpu, CUDA and ROCm run the same arithmetic in f32,
  which is exact because the integer sums stay below 2²⁴.
- **Per row, not per call.** Each frame of each stream is quantized on its own, as the
  one-frame export sees it. fast-dpdfnet's batched INT8 model quantizes a whole `[B·T]`
  call with one scale, so one stream's level moves the others'.

End to end INT8 cannot be compared as tightly as f32: rounding activations to 256 levels is
discontinuous, so a one-ulp f32 difference upstream can tip a level and the GRUs carry it
on. ONNX Runtime's own INT8 model lands 44 dB from itself when its input is scaled by
`1 + 1e-7·N(0, 1)` (35 dB at 1e-6), where its f32 model stays at 111 dB, and its distance
from f32 moves over a 3.7 dB range across such seeds (dpdfnet4: 46.2–49.9 dB). The tests
ask for that band and for no more distance from f32 than ONNX Runtime's INT8.

INT8 gains less here than in ONNX Runtime. ONNX Runtime's f32 matmuls run on NEON, while
rlx's go through Accelerate on the M4's matrix unit. On the 16 kHz baseline, whose INT8
matmuls are single-row, INT8 is the faster precision. On the DPRNN models it is level with
f32. There most INT8 products have many short rows (`K` = 64), and quantizing and
rescaling the activations alone costs about as much as Accelerate's whole f32 product (see
Speed).

## `.rlxp` packages

`just export-dpdfnet-rlxp` (or `rlx-dpdfnet export OUT.rlxp --weights MODEL.onnx
--precision f32|int8`, or `rlx-export MODEL.onnx -o OUT.rlxp --family dpdfnet [--variant
int8]`) writes the whole of `enhance` at the model's rate as a package rlx runs with no
rlx-models code: a `pipeline` of three graphs symbolic in the input's 10 ms hops —

1. `frontend` (CPU): `enhance`'s reflect padding, framing, Vorbis window, DFT as two
   matmuls (the bases computed in the graph);
2. `enhance`: an `Op::Scan` over the frames — each step the ERB / spectral features and
   their running means, then the one-frame network spliced in;
3. `synthesis` (CPU): inverse DFT, window, overlap-add, the latency cut.

| model | f32 package | INT8 package | f32 vs `enhance` (200 hops) | INT8 vs `enhance` |
|---|---|---|---|---|
| baseline | 8.8 MB | 2.9 MB | 124.1 dB | 73.5 dB |
| dpdfnet2 | 10.3 MB | 4.1 MB | 122.1 dB | 64.6 dB |
| dpdfnet4 | 11.7 MB | 5.2 MB | 123.3 dB | 59.8 dB |
| dpdfnet8 | 14.7 MB | 7.5 MB | 125.2 dB | 57.2 dB |
| dpdfnet2_8khz | 10.2 MB | 4.1 MB | 130.3 dB | 65.3 dB |
| dpdfnet8_8khz | 14.6 MB | 7.5 MB | 127.3 dB | 59.1 dB |
| dpdfnet2_48khz_hr | 10.6 MB | 4.4 MB | 123.6 dB | 60.4 dB |
| dpdfnet8_48khz_hr | 15.1 MB | 7.9 MB | 123.9 dB | 62.2 dB |

(`cargo test -p rlx-dpdfnet --features export --test export_rlxp`, 6, 37 and 200 hops each;
`DPDFNET_DEVICE=metal|mlx|gpu|cuda|rocm` runs the packages there.) Input: mono f32 in [-1, 1] at the
model's rate, at least 6 whole hops; output as long, time-aligned. 8 kHz audio for a 16 kHz
model goes through `DpdfNet` (a package takes its own rate). INT8 packages hold the
quantized matrices as int8, which `Op::DynQuantMatMul` reads directly.

Getting the packages right took five fixes in `../rlx` (CHANGELOG, Unreleased): the CPU ran
a scan body's `Clamp` and strided `Slice` as nothing (the backend rewrite skipped control-flow
bodies); two same-name `Param` nodes left all but one zero; wgpu read an int8 param as f32s
in a `Cast`; `rlx-pkg` loaded held `i8` tensors as `u8` (MLX refused them) and `bf16` as `f16`.

## Speed

One CPU thread, Apple M4 Pro (`RAYON_NUM_THREADS=1`; user time ≈ wall time), synthetic
speech, 100 ms chunks, including STFT, features and overlap-add; × real time:

| model | f32, 1 stream | f32, 8 streams | INT8, 1 / 8 streams | Ceva's export in ONNX Runtime (network only) |
|---|---|---|---|---|
| baseline | 111 | 155 | 120 / 175 | 43 |
| dpdfnet2 | 46 | 57 | 46 / 59 | 18 |
| dpdfnet4 | 29 | 36 | 28 / 36 | 11 |
| dpdfnet8 | 17 | 21 | 17 / 20 | 6.1 |
| dpdfnet2_8khz | 43 | 56 | 44 / 58 | 17 |
| dpdfnet8_8khz | 16 | 21 | 17 / 21 | 6.5 |
| dpdfnet2_48khz_hr | 21 | 26 | 21 / 26 | 12 |
| dpdfnet8_48khz_hr | 9.6 | 11 | 9.7 / 11 | 4.5 |

Best of three interleaved runs; this machine is shared, and single runs move by ±10%.

`just dpdfnet-demo` gives the same view per backend: the baseline on the fixture's
3 s of noisy speech, `RAYON_NUM_THREADS=1`. All six produce the same audio. The quiet fifth of
frames, mostly noise, drops 17.7 dB; the loud fifth, mostly speech, 0.4 dB. INT8 is 52.1 dB
from f32.

| backend (machine) | whole clip, f32 / INT8 | 1 / 4 / 16 streams, f32 | 1 / 4 / 16 streams, INT8 | 10 ms call, f32 / INT8 |
|---|---|---|---|---|
| CPU (M4 Pro) | 82 / 95 | 92 / 123 / 144 | 98 / 132 / 160 | 0.33 / 0.32 ms |
| CUDA (RTX, Linux) | 48 / 26 | 64 / 153 / 350 | 26 / 80 / 230 | 0.58 / 1.10 ms |
| ROCm (Radeon 780M) | 22 / 14 | 23 / 79 / 158 | 14 / 50 / 114 | 1.37 / 2.15 ms |
| Metal (M4 Pro) | 33–36 / 8 | 38 / 98 / 191 | 7 / 25 / 78 | 0.9–1.2 / 5.9 ms |
| MLX (M4 Pro) | 26 / 18–25 | 28–43 / 94–110 / 209–236 | 14–19 / 33–47 / 110–191 | 1.3–1.4 / 1.5–2.5 ms |

Totals are × real time across all streams. The CUDA and ROCm machines were idle. The Mac was
shared with other work, which also loads its GPU. The Metal and MLX figures are the better
of two runs, or ranges; a second Metal run came out up to 5× slower. INT8 is slower than f32
on the GPUs: none has an integer kernel for `Op::DynQuantMatMul`, so it runs as f32
arithmetic with extra quantize and rescale steps. CUDA's default TF32 matmuls make 10 ms
streaming differ from one call by ~1e-4; `RLX_CUDA_NO_TF32=1` makes them agree exactly, and
cost a quarter of the f32 speed here (48× → 35× for the whole clip).

The largest 16 kHz model, `just dpdfnet-demo --weights weights/audio/dpdfnet/dpdfnet8.onnx`,
also gives the same audio on every backend (quiet frames −24.2 dB, loud −0.5 dB, INT8
~49 dB from f32). It streams 10 ms calls in real time only on the CPU:

| backend | whole clip, f32 | 1 / 4 / 16 streams, f32 | 1 / 4 / 16 streams, INT8 | 10 ms call, f32 |
|---|---|---|---|---|
| CPU (M4 Pro) | 12 | 12.5 / 14.3 / 13.8 | 12.0 / 15.1 / 16.7 | 1.8 ms |
| CUDA (RTX, Linux) | 4 | 3.6 / 13.6 / 31.1 | — | 22 ms |
| ROCm (Radeon 780M) | 4 | 3.8 / 10.2 / 13.0 | — | 17.5 ms |
| Metal (M4 Pro, shared) | 3 | 3.4 / 12.5 / 34.7 | — | 167 ms |
| MLX (M4 Pro) | 2 | 1.9 / 7.1 / 25.0 | — | 13 ms |

Ceva's exports in ONNX Runtime on the same core run one frame per call. fast-dpdfnet reports
149× for 8 baseline streams on Apple M-series.

## Microcontrollers and FPGAs

[`rlx-dpdfnet-core`](../rlx-dpdfnet-core) is the baseline and `dpdfnet2_8khz` in integers:
`no_std`, no allocator, no floating point, 52.9 / 52.7 dB from f32.
`src/embedded/reference.rs` is the per-frame f32 specification it follows, checked against
this crate's graph. `just dpdfnet-embedded-export` calibrates and writes
`weights/audio/dpdfnet/<model>.rdpf`.

- [`rlx-dpdfnet-mcu`](../rlx-dpdfnet-mcu): bare-metal firmware under QEMU (rv32imc,
  rv32imafc, Cortex-M55), bit-exact against the host. Instruction counts per frame:
  baseline 35.5 M on rv32imc and 13.4 M on Cortex-M55, so not yet real time on a
  microcontroller (`just dpdfnet-mcu`).
- [`rlx-dpdfnet-fpga`](../rlx-dpdfnet-fpga): Verilog for the matrix row engine and the
  tanh/sigmoid unit, bit-exact in simulation, with yosys ECP5 synthesis. The baseline's
  matrix work is 0.43 M cycles per frame with 8 lanes (`just dpdfnet-fpga`).

Upstream: DPDFNet — Rika, Sapir, Gus, *DPDFNet: Boosting DeepFilterNet2 via Dual-Path RNN*
(2025), Apache-2.0 weights and code by Ceva, Inc. fast-dpdfnet — Suyash Singh, Apache-2.0.
