# DPDFNet on embedded targets: how it runs, and how fast

DPDFNet speech enhancement in integers, on microcontrollers and as FPGA units. Every
figure below was measured, and the method sits next to it. The one projection, a clock
rate, is labelled.

| crate | what it is |
|---|---|
| [`rlx-dpdfnet-core`](../crates/rlx-dpdfnet-core) | the network and its DSP in integers: `no_std`, no allocator, no floating point |
| [`rlx-dpdfnet-mcu`](../crates/rlx-dpdfnet-mcu) | bare-metal firmware running the core under QEMU |
| [`rlx-dpdfnet-fpga`](../crates/rlx-dpdfnet-fpga) | Verilog for the core's two compute units, with simulation and synthesis |
| [`rlx-dpdfnet`](../crates/rlx-dpdfnet) | the f32 / INT8 model; `src/embedded/` holds the per-frame specification and the exporter |

Models: the 16 kHz `baseline` and the 8 kHz `dpdfnet2_8khz`. The larger exports have more
dual-path blocks and fit no current microcontroller.

## The short version

| target | baseline, per 10 ms frame | verdict | basis |
|---|---|---|---|
| integer core vs f32 | 52.9 dB SNR | close to ONNX Runtime's own INT8 (47–54 dB from f32) | measured, 3 s of noisy speech |
| Cortex-M55 | 13.4 M instructions | needs ~1.3 GHz: **not real time** on today's parts | measured, QEMU |
| rv32imc (ESP32-C3 class) | 35.5 M instructions | **not real time** | measured, QEMU |
| FPGA row engine, 8 lanes | 0.43 M cycles | 4.3 ms at 100 MHz: **real time for the matrix work** | cycles simulated; clock projected (no place and route) |

Every target computes the same bits. The firmware's output equals the host's sample for
sample, and the RTL's results equal the core's job for job.

## Accuracy

The f32 network streams the parity fixture's 3 s of noisy speech, and so does the core;
both get the same int16 PCM. SNR of the core's output against f32:

| model | model file | SNR |
|---|---|---|
| baseline | 2.46 MB | 52.9 dB |
| dpdfnet2_8khz | 3.23 MB | 52.7 dB |

What it took, in order of effect (28 dB to 53 dB):

1. ERB band powers at Q40, with the f32 model's 1e-10 floor carried as an integer.
2. A Q30 spectrum and windowed frame. The DFT accumulates in 64 bits.
3. int16 weights for every matrix under 64 k weights; the large GRU matrices stay int8.

Formats, per tensor: [`rlx-dpdfnet-core` README](../crates/rlx-dpdfnet-core/README.md#arithmetic).

```sh
just dpdfnet-embedded-export                     # calibrate, write weights/audio/dpdfnet/<model>.rdpf
cargo test -p rlx-dpdfnet --release --lib embedded
```

## Microcontrollers

Firmware for QEMU `virt` (rv32imc and rv32imafc) and `mps3-an547` (Cortex-M55). It runs 50
frames of the fixture and compares every output sample with the host core's: 0 of 8 000
differ (baseline) and 0 of 4 000 (8 kHz), on every target.

Instructions per 10 ms frame. These come from a QEMU plugin (`tools/insn.c`) and are
exact. QEMU's cycle counter follows the host clock.

| model | rv32imc | Cortex-M55 |
|---|---|---|
| baseline | 35.5 M | 13.4 M |
| dpdfnet2_8khz | 132 M | 44 M |

The 8 kHz model costs more despite the lower rate because its dual-path blocks run a GRU
per frequency bin.

Two things would close much of the gap, neither done yet:

- Helium (M-profile vector) kernels for the int16 dot products and the requantization.
- An FFT in place of the direct DFT, which is about a sixth of the baseline's cost.

`tools/hot.c` profiles by translation block.

```sh
just dpdfnet-mcu                                 # rv32imc
just dpdfnet-mcu m55 --features narrowband       # Cortex-M55, dpdfnet2_8khz
```

## FPGA

Two units, which the rest of the core (STFT, features, LayerNorm statistics, GRU gate
arithmetic, sequencing) drives from a CPU:

- `dpdf_row`: `net::row`, every multiply-accumulate in the network, int8 or int16 weights,
  requantization, ReLU, 8–32 lanes.
- `dpdf_act`: tanh and sigmoid from the model's table.

Verification: iverilog runs reference vectors built from the core's own activations on
speech, and every result matches the core:

| model | row jobs | activation jobs | mismatches |
|---|---|---|---|
| baseline | 169 | 12 288 | 0 |
| dpdfnet2_8khz | 341 | 14 336 | 0 |

Work per frame (core feature `tally`) and row-engine cycles. Each row costs
`ceil(k / lanes) + 1` cycles; the simulator measures the same plus a 5-cycle drain.

| model | rows | MACs | tanh / sigmoid | 8 lanes | 16 lanes | 32 lanes |
|---|---|---|---|---|---|---|
| baseline | 42 848 | 2.98 M | 4 832 | 0.43 M | 0.25 M | 0.15 M |
| dpdfnet2_8khz | 206 512 | 12.1 M | 62 320 | 1.76 M | 1.00 M | 0.63 M |

yosys `synth_ecp5` (before place and route):

| unit | LUT4 | FF | multipliers | BRAM |
|---|---|---|---|---|
| `dpdf_row`, 8 lanes | 1 623 | 740 | 16 | 0 |
| `dpdf_row`, 16 lanes | 1 780 | 739 | 24 | 0 |
| `dpdf_act` | 942 | 49 | 1 | 6 |

What is not there yet:

- **No timing:** no place and route and no timing figures, because `nextpnr-ecp5` was
  not available.
- **No integration:** no bus wrapper, soft core or memory controller.
- **Weights stay off chip:** the model files are 2.5–3.2 MB against at most 468 kB of
  ECP5 BRAM, so they stream from external memory.
  - With no caching, a baseline frame reads 4.0 MB (400 MB/s). An 8 kHz frame reads
    22 MB, which only works with its per-bin GRU weights held on chip.

```sh
just dpdfnet-fpga                                # vectors, iverilog, verilator, yosys
```

Needs `iverilog`, `verilator` (lint) and `yosys`.
