#!/usr/bin/env bash
# Upstream Indra outputs for tests/indra_reference.rs (one .jsonl per image).
#
#   pip install indra-ocr==1.3.1
#   crates/rlx-indra/scripts/gen_reference.sh <upstream-model-dir> <out-dir> IMAGE...
#
# The model dir is a datalab-to/indra-ocr snapshot, v1.2.0 or v1.1.0 (the ONNX
# files). Use gray PNGs for an exact comparison (see "Not ported" in the README);
# math is off because it is not ported.
# run the test with INDRA_REFERENCE_DIR=<out-dir>.
set -euo pipefail
models="$1"; out="$2"; shift 2
mkdir -p "$out"
INDRA_OCR_MODEL_DIR="$models" indra-ocr "$@" --no-math --format json --cores 1 --out "$out"
