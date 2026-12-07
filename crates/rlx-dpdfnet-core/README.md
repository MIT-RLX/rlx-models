# rlx-dpdfnet-core

DPDFNet speech enhancement in integers: `no_std`, no allocator, no floating point. One
10 ms frame of int16 PCM in, one enhanced frame out, 5 frames (50 ms) late — the same
latency as the f32 model in [`rlx-dpdfnet`](../rlx-dpdfnet). Host, MCU and FPGA builds
compute the same bits.

Supported: the 16 kHz `baseline` and the 8 kHz `dpdfnet2_8khz` (two dual-path RNN blocks
per encoder stack).

```rust
let model = rlx_dpdfnet_core::model::Model::parse(&blob)?; // 4-byte aligned
let mut st = rlx_dpdfnet_core::net::State::new(&model);    // or State::reset on a zeroed static
rlx_dpdfnet_core::net::step(&model, &mut st, &pcm_in, &mut pcm_out);
```

## Arithmetic

The f32 per-frame specification is `rlx_dpdfnet::embedded::reference` (checked against the
compiled graph to 1e-5); this crate follows it op for op:

| | format |
|---|---|
| PCM, window, cosine table | int16 Q15 |
| windowed frame | Q30; the DFT accumulates in 64 bits |
| spectrum (STFT × 1/n) | int32 Q30; power Q60 in 64 bits |
| decibels | integer `log2` (leading zeros + mantissa table) in Q16 |
| deep-filter normalization | integer square root, one division per bin |
| GRU matrices (≥ 64 k weights) | int8 per output row, 32-bit accumulator |
| every other matrix | int16 per output row, 64-bit accumulator |
| activations | int16, power-of-two scale per tensor (calibrated on speech) |
| requantization | 31-bit multiplier, rounded shift, saturation (`fixed`) |
| sigmoid, tanh | one interpolated tanh table, Q15; GRU state Q15 |

## Accuracy

Against the f32 network streaming the parity fixture's noisy speech (3 s), both given the
same int16 PCM (`cargo test -p rlx-dpdfnet --lib embedded`):

| model | model file | SNR vs f32 |
|---|---|---|
| baseline | 2.46 MB | 52.9 dB |
| dpdfnet2_8khz | 3.23 MB | 52.7 dB |

For scale: ONNX Runtime's own INT8 model of each is 47–54 dB from f32.

## Model files

`cargo run -p rlx-dpdfnet --release --example embedded_export` calibrates on speech and
writes `weights/audio/dpdfnet/<model>.rdpf` (layout in `model`).

## Targets

Builds for bare metal as is (`thumbv7em-none-eabihf`, `thumbv8m.main-none-eabihf`,
`riscv32imc-unknown-none-elf`, …). Firmware and instruction counts:
[`rlx-dpdfnet-mcu`](../rlx-dpdfnet-mcu).
