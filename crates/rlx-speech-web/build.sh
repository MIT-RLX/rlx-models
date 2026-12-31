#!/usr/bin/env bash
# Build the browser module into crates/rlx-speech-web/pkg.
#   build.sh [--node] [features, default asr,tts,webgl]     --node: for node/run.mjs
# Needs the wasm32-unknown-unknown target and wasm-bindgen-cli at Cargo.lock's version.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../.."
kind=web
[[ "${1:-}" == --node ]] && { kind=nodejs; shift; }
export RUSTFLAGS='--cfg getrandom_backend="wasm_js" -C target-feature=+simd128'
cargo build -p rlx-speech-web --lib --release --target wasm32-unknown-unknown \
  --no-default-features --features "${1:-asr,tts,webgl}"
"${WASM_BINDGEN:-wasm-bindgen}" --target $kind --no-typescript --out-dir "$here/pkg" \
  "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/rlx_speech_web.wasm"
ls -l "$here/pkg"
