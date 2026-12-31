#!/usr/bin/env bash
# Build librlx_speech_ffi.so for Android into android/src/main/jniLibs, for the Gradle
# library in android/. Needs the NDK and cargo-ndk.
#   build-android.sh [cargo options, e.g. --no-default-features --features earlybird]
#   ABIS="arm64-v8a x86_64" (default: arm64-v8a)
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
cd "$here/../.."
targets=()
for abi in ${ABIS:-arm64-v8a}; do targets+=(-t "$abi"); done
cargo ndk "${targets[@]}" --platform 26 -o "$here/android/src/main/jniLibs" \
  build -p rlx-speech-ffi --release "$@"
