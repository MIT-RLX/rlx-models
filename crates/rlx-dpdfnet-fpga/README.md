# rlx-dpdfnet-fpga

Verilog for the two compute units of integer DPDFNet
([`rlx-dpdfnet-core`](../rlx-dpdfnet-core)), each matching the core bit for bit:

| unit | core function | what it covers |
|---|---|---|
| `rtl/dpdf_row.v` | `net::row` | every multiply-accumulate in the network: convolutions, linear layers, GRU projections, LayerNorm affines; int8 and int16 weights, requantization, saturation, ReLU |
| `rtl/dpdf_act.v` | `fixed::tanh_q15`, `sigmoid_q15` | the GRU gates' nonlinearities, table + interpolation |

The rest of a frame (STFT and its inverse, ERB and deep-filter features, LayerNorm
statistics, the GRU gate arithmetic, sequencing) is the core's Rust code running on a CPU
next to them, giving the same bits. That CPU can be a soft core or the host MCU. This
directory holds the units and their verification. It is not a full SoC yet: no bus
wrapper, external memory controller, place-and-route or timing closure.

```bash
just dpdfnet-fpga                    # vectors, simulation, lint, synthesis (both models)
just dpdfnet-fpga baseline
```

That runs `cargo run -p rlx-dpdfnet --release --example fpga_vectors` (needs
`just dpdfnet-embedded-export` first), then `run.sh`: iverilog, verilator and yosys. Output
goes to `build/` (gitignored, about 1 MB).

## Verification

`fpga_vectors` runs the core on speech and takes the activations it produced as inputs. The
row jobs cover rows of every matrix in each model: first, last and two between, with ReLU on
some. The activation jobs cover every activation scale the model uses: a sweep of the int16
range plus wider GRU-gate sums, for both tanh and sigmoid. The testbenches feed the units
back to back and compare each result with the core's:

| model | `dpdf_row` (8 and 16 lanes) | `dpdf_act` |
|---|---|---|
| baseline | 169 rows, 0 differ | 12 288 jobs, 0 differ |
| dpdfnet2_8khz | 341 rows, 0 differ | 14 336 jobs, 0 differ |

Changing one expected value in either vector file makes the testbench report that job, so
the comparison is live. `verilator --lint-only -Wall` is clean.

## Throughput

`dpdf_row` takes `ceil(k / LANES)` cycles per row plus one to start the next. The
testbench measures exactly that, plus a 5-cycle drain at the end. `dpdf_act` takes one
job per cycle. Work per 10 ms frame, counted by the core (feature `tally`), and the row
engine's cycles for it:

| model | rows | MACs | tanh / sigmoid | 8 lanes | 16 lanes | 32 lanes |
|---|---|---|---|---|---|---|
| baseline | 42 848 | 2.98 M | 4 832 | 0.43 M cycles | 0.25 M | 0.15 M |
| dpdfnet2_8khz | 206 512 | 12.1 M | 62 320 | 1.76 M | 1.00 M | 0.63 M |

At 100 MHz the baseline's matrix work takes 4.3 ms of each 10 ms frame with 8 lanes. The
8 kHz model needs 16 lanes to fit (10.0 ms, no margin) or 32 lanes (6.3 ms). Its many short
rows (dual-path GRUs per frequency bin) make the per-row start cycle a large share. The
clock is an assumption: without `nextpnr-ecp5` (not installed here) there is no
place-and-route timing.

## Resources

yosys `synth_ecp5`, before place and route:

| unit | LUT4 | FF | CCU2C (carry) | MULT18X18D | DP16KD (BRAM) |
|---|---|---|---|---|---|
| `dpdf_row`, 8 lanes | 1 623 | 740 | 498 | 16 | 0 |
| `dpdf_row`, 16 lanes | 1 780 | 739 | 723 | 24 | 0 |
| `dpdf_act` | 942 | 49 | 157 | 1 | 6 |

That is a few percent of an LFE5U-85F (84 k LUTs, 156 multipliers, 208 BRAMs). Eight of
the row engine's multipliers form the 64 × 32-bit requantization product, the rest are lanes.

Weights do not fit on chip. The model files are 2.46 MB (baseline) and 3.23 MB, against
468 kB of BRAM in the largest ECP5, so they stream from external memory (HyperRAM, SDRAM
or QSPI flash). Read once per use with nothing cached, a frame reads 4.0 MB (baseline,
400 MB/s) or 22 MB (8 kHz model, 2.2 GB/s, beyond these memories). The 8 kHz model needs
its per-bin GRU weights cached on chip, since every bin reuses them.

## Interfaces

`dpdf_row`: pulse `start` with `k`, `wide` (int16 weights), `relu`, `shift`, `bias` (64-bit,
sign-extended for int8 rows), `mul` while `ready`. The unit reads beats `addr = 0 ..
ceil(k/LANES) - 1` from two synchronous memories, `LANES` 16-bit lanes each, one cycle
later. `done` / `y` give results in order. `dpdf_act`: `valid` with `x` (32-bit), `q` (its
scale), `sigmoid`; `done` / `y` 3 cycles later. The table is the model's `tanh.hex`
(`TANH_FILE`).
