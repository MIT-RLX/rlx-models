#!/usr/bin/env bash
# Build rlx-speech-ffi for iOS (device and simulator) and macOS and package it as
# swift/RlxSpeechFFI.xcframework for the Swift package. Needs Xcode. arm64 only: an app
# that also builds for x86_64 (Intel Macs and their simulators) must exclude it.
#   build-xcframework.sh [cargo options, e.g. --features metal]
#   IOS=0 leaves the iOS parts out.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
cd "$here/../.."
out="$here/swift/RlxSpeechFFI.xcframework"
lib=librlx_speech_ffi.a
target="${CARGO_TARGET_DIR:-target}"
opts=("$@")
args=()

build() { cargo rustc -p rlx-speech-ffi --lib --crate-type staticlib --release --target "$1" ${opts[@]+"${opts[@]}"}; }

build aarch64-apple-darwin
args+=(-library "$target/aarch64-apple-darwin/release/$lib" -headers "$here/include")
if [[ "${IOS:-1}" != 0 ]]; then
  build aarch64-apple-ios
  build aarch64-apple-ios-sim
  args+=(-library "$target/aarch64-apple-ios/release/$lib" -headers "$here/include")
  args+=(-library "$target/aarch64-apple-ios-sim/release/$lib" -headers "$here/include")
fi

rm -rf "$out"
xcodebuild -create-xcframework "${args[@]}" -output "$out"
echo "wrote $out"
