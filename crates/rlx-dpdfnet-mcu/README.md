# rlx-dpdfnet-mcu

Bare-metal firmware running [`rlx-dpdfnet-core`](../rlx-dpdfnet-core) under QEMU: no OS, no
allocator, no floating point. Outside the workspace (its own targets, linker scripts and
profile).

```bash
cargo run -p rlx-dpdfnet --release --example embedded_export   # model files + vectors
cd crates/rlx-dpdfnet-mcu
cargo run --release                                         # rv32imc, QEMU virt
cargo run --release --target thumbv8m.main-none-eabihf      # Cortex-M55, QEMU mps3-an547
cargo run --release --features narrowband                   # dpdfnet2_8khz
```

The firmware embeds `weights/audio/dpdfnet/<model>.rdpf` and `data/<model>/` (0.5 s of int16
PCM and the host core's output for it) and counts output samples that differ:

| model | rv32imc (ESP32-C3 class) | Cortex-M55 |
|---|---|---|
| baseline | 0 of 8 000 differ | 0 of 8 000 differ |
| dpdfnet2_8khz | 0 of 4 000 differ | 0 of 4 000 differ |

## Cost

Instructions per 10 ms frame, from the QEMU plugin `tools/insn.c` (QEMU's cycle counter
follows the host clock, instruction counts are exact). A phase word picks what a run does:
1 runs the frames, 2 nothing; the difference over 50 frames is the cost.

```bash
cc -shared -fPIC -Wl,-undefined,dynamic_lookup $(pkg-config --cflags glib-2.0) \
   -I/opt/homebrew/include -o target/libinsn.dylib tools/insn.c
qemu-system-arm -machine mps3-an547 -nographic -semihosting-config enable=on,target=native \
  -plugin ./target/libinsn.dylib -device loader,addr=0x63F00000,data=1,data-len=4 \
  -kernel target/thumbv8m.main-none-eabihf/release/dpdfnet-mcu
```

(rv32: `-device loader,addr=0x83F00000,...`.)

| model | rv32imc | Cortex-M55 |
|---|---|---|
| baseline | 35.5 M insn/frame | 13.4 M insn/frame |
| dpdfnet2_8khz | 132 M | 44 M |

At one instruction per cycle, real time needs 1.3 GHz on a Cortex-M55 for the baseline,
so no current MCU runs it in real time yet; the 8 kHz model, whose dual-path blocks run
small GRUs per frequency bin, needs over 3 times more. What would close the gap: Helium
(M-profile vector) kernels for the int16 convolutions and the requantization, and an FFT in
place of the direct DFT (about a sixth of the baseline's cost). `tools/hot.c` profiles by
translation block; map its addresses with `llvm-addr2line` on a build with
`CARGO_PROFILE_RELEASE_DEBUG=line-tables-only`.
