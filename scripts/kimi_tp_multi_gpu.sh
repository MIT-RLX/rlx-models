#!/usr/bin/env bash
# Kimi-K3 tensor parallelism on several GPUs of one machine: one process per
# GPU (each sees only its own device), ranks joined over loopback TCP, the
# all-reduces on the devices (NCCL on CUDA, RCCL on ROCm). Passes when every
# rank generates the single-GPU run's tokens AND rank 0 reports the device
# backend (not the host fallback).
#
#   scripts/kimi_tp_multi_gpu.sh cuda [N] [MODEL_DIR]   # N GPUs (default 2)
#   scripts/kimi_tp_multi_gpu.sh rocm [N] [MODEL_DIR]
#   scripts/kimi_tp_multi_gpu.sh cpu  [N]               # the script itself, host collectives
#
# Without MODEL_DIR a synthetic checkpoint with the real tensor layout is
# written to a temporary directory. libnccl / librccl must be loadable
# (LD_LIBRARY_PATH). Extra `generate` flags go in KIMI_TP_ARGS, e.g.
# KIMI_TP_ARGS="--tp-wire bf16" or "--dcp".
set -euo pipefail

backend=${1:?usage: $0 cuda|rocm|cpu [N] [MODEL_DIR]}
n=${2:-2}
model=${3:-}
tokens=${KIMI_TP_TOKENS:-3,17,40,8,22}
max_tokens=${KIMI_TP_MAX_TOKENS:-8}
extra=${KIMI_TP_ARGS:-}

case "$backend" in
  cuda) features=nccl; visible=CUDA_VISIBLE_DEVICES; want=Nccl ;;
  rocm) features=rccl; visible=HIP_VISIBLE_DEVICES; want=Rccl ;;
  cpu) features=""; visible=""; want="" ;;
  *) echo "backend must be cuda, rocm or cpu" >&2; exit 2 ;;
esac

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
cargo build -p rlx-kimi-k3 --release ${features:+--features $features} --bin rlx-kimi-k3
bin="$root/target/release/rlx-kimi-k3"

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
if [[ -z "$model" ]]; then
  "$bin" synth --out "$work/ck" >/dev/null
  model="$work/ck"
fi

# Run "$@" seeing only device $1 (nothing to hide on cpu).
on_device() {
  local dev=$1
  shift
  if [[ -n "$visible" ]]; then
    env "$visible=$dev" "$@"
  else
    "$@"
  fi
}

last_tokens() { grep -E '^\[' "$1" | tail -1 | sed 's/  (.*//'; }

echo "== single $backend device"
on_device 0 "$bin" generate --model-dir "$model" --tokens "$tokens" \
  --max-tokens "$max_tokens" --device "$backend" >"$work/ref.log" 2>&1 ||
  { cat "$work/ref.log"; exit 1; }
ref=$(last_tokens "$work/ref.log")
echo "reference: $ref"

ports=$(python3 -c "
import socket
ss=[socket.socket() for _ in range($n)]
for s in ss: s.bind(('127.0.0.1',0))
print(','.join('127.0.0.1:%d'%s.getsockname()[1] for s in ss))")

echo "== $n ranks, one $backend device each ($ports)"
pids=()
for ((r = 0; r < n; r++)); do
  # shellcheck disable=SC2086
  on_device "$r" "$bin" generate --model-dir "$model" --tokens "$tokens" \
    --max-tokens "$max_tokens" --device "$backend" --tp-rank "$r" --tp-peers "$ports" \
    ${want:+--tp-device-collectives} $extra >"$work/rank$r.log" 2>&1 &
  pids+=($!)
done
fail=0
for ((r = 0; r < n; r++)); do
  if ! wait "${pids[$r]}"; then
    echo "rank $r failed:"
    tail -20 "$work/rank$r.log"
    fail=1
  fi
done
[[ $fail == 0 ]] || exit 1

for ((r = 0; r < n; r++)); do
  got=$(last_tokens "$work/rank$r.log")
  if [[ "$got" != "$ref" ]]; then
    echo "rank $r: $got, want $ref"
    fail=1
  fi
done
if [[ -n "$want" ]] && ! grep -q "tensor-parallel collectives: $want" "$work/rank0.log"; then
  echo "rank 0 did not report the $want backend:"
  grep -i "collectives" "$work/rank0.log" || tail -20 "$work/rank0.log"
  fail=1
fi
[[ $fail == 0 ]] || exit 1
echo "ok: $n ranks match the single device${want:+, collectives on $want}"
