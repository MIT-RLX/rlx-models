#!/usr/bin/env bash
# Simulate the RTL against the core's vectors (iverilog), lint it (verilator) and synthesize
# it for ECP5 (yosys). Vectors first: cargo run -p rlx-dpdfnet --release --example fpga_vectors
set -euo pipefail
cd "$(dirname "$0")"
[ $# -gt 0 ] && models=("$@") || models=(baseline dpdfnet2_8khz)
fail=0
for m in "${models[@]}"; do
  d=build/$m
  [ -f "$d/rows.hex" ] || { echo "$d/rows.hex missing: run the fpga_vectors example"; exit 1; }
  echo "## $m"
  for lanes in 8 16; do
    iverilog -g2005 -o "$d/row$lanes.vvp" -P "tb_row.LANES=$lanes" -P "tb_row.VECTORS=\"$d/rows.hex\"" \
      sim/tb_row.v rtl/dpdf_row.v
    vvp -n "$d/row$lanes.vvp" | grep '^dpdf\|^  job' | tee "$d/row$lanes.log"
    grep -q ' 0 differ' "$d/row$lanes.log" || fail=1
  done
  iverilog -g2005 -o "$d/act.vvp" -P "tb_act.VECTORS=\"$d/act.hex\"" -P "tb_act.TANH_FILE=\"$d/tanh.hex\"" \
    sim/tb_act.v rtl/dpdf_act.v
  vvp -n "$d/act.vvp" | grep '^dpdf\|^  job' | tee "$d/act.log"
  grep -q ' 0 differ' "$d/act.log" || fail=1
done

if command -v verilator >/dev/null; then
  verilator --lint-only -Wall -Wno-DECLFILENAME rtl/dpdf_row.v >/dev/null
  verilator --lint-only -Wall rtl/dpdf_act.v -GTANH_FILE='"tanh.hex"' >/dev/null
  echo "verilator -Wall: clean"
fi

echo "## yosys synth_ecp5"
cells='LUT4|TRELLIS_FF|CCU2C|MULT18X18D|DP16KD'
for lanes in 8 16; do
  yosys -q -p "read_verilog rtl/dpdf_row.v; chparam -set LANES $lanes dpdf_row; synth_ecp5 -top dpdf_row; tee -q -o build/row$lanes.stat stat"
  printf 'dpdf_row LANES=%-3s' "$lanes"; grep -E "^ +[0-9]+ +($cells)$" build/row$lanes.stat | awk '{printf "  %s %s", $1, $2}'; echo
done
yosys -q -p "read_verilog -defer rtl/dpdf_act.v; chparam -set TANH_FILE \"build/${models[0]}/tanh.hex\" dpdf_act; synth_ecp5 -top dpdf_act; tee -q -o build/act.stat stat"
printf 'dpdf_act          '; grep -E "^ +[0-9]+ +($cells)$" build/act.stat | awk '{printf "  %s %s", $1, $2}'; echo
exit $fail
