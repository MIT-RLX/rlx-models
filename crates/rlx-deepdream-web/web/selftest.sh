#!/usr/bin/env bash
# The page's self-test dream in headless Chrome vs the same dream run natively.
# usage (repo root): [MODEL=googlenet|dinov2-small|…] [SOURCE=server|hub] \
#   crates/rlx-deepdream-web/web/selftest.sh [cpu|webgpu] [timeout s]
# MODEL is a key of web/models.js (default googlenet); the native side reads
# the same model from weights/vision/ (`just fetch-deepdream-models`).
set -euo pipefail
backend=${1:-cpu}; limit=${2:-600}; port=${PORT:-8788}
here=crates/rlx-deepdream-web/web
model=${MODEL:-googlenet}
# The model's local weights and self-test objectives, from models.js.
read -r weights layers < <(node --input-type=module -e "
  import { MODELS, files } from '$PWD/$here/models.js';
  const m = MODELS['$model'];
  if (!m) { console.error('unknown MODEL $model'); process.exit(1); }
  const w = files('$model', 'server').weights;
  console.log('$PWD' + (w.endsWith('model.safetensors') && !m.hub ? w.replace('/model.safetensors', '') : w), m.selftest);
")
web=$(mktemp /tmp/deepdream-web.XXXX); native=$(mktemp /tmp/deepdream-native.XXXX)
python3 crates/rlx-models-web/web/serve.py --port "$port" --once > "$web" 2>/dev/null &
srv=$!
sleep 1
prof=$(mktemp -d /tmp/deepdream-prof.XXXX)
"${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}" --headless=new \
  --user-data-dir="$prof" --no-first-run --disable-extensions --enable-unsafe-webgpu \
  "http://127.0.0.1:$port/$here/?selftest=1&backend=$backend&model=$model&source=${SOURCE:-server}" >/dev/null 2>&1 &
pid=$!
for ((i = 0; i < limit; i++)); do kill -0 $srv 2>/dev/null || break; sleep 1; done
kill $pid $srv 2>/dev/null || true; pkill -f "$prof" 2>/dev/null || true; wait 2>/dev/null || true; rm -rf "$prof"
cargo run -q -p rlx-deepdream-web --release --example selftest_native -- "$weights" cpu "$layers" > "$native"
python3 "$here/compare.py" "$web" "$native"
rm -f "$web" "$native"
