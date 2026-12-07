#!/usr/bin/env bash
set -euo pipefail
checkout="$(realpath "${1:?pass the built ORB-SLAM3 checkout}")"
output="${2:?pass the path for the stream executable}"
source="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/mono_inertial_stream.cc"
g++ -std=c++14 -O2 -I"$checkout" -I"$checkout/include" \
    -I"$checkout/include/CameraModels" -I"$checkout/Thirdparty/Sophus" \
    -I/usr/include/eigen3 "$source" -o "$output" \
    -L"$checkout/lib" -lORB_SLAM3 $(pkg-config --cflags --libs opencv4) \
    -Wl,-rpath,"$checkout/lib"
