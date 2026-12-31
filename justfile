# rlx-models — shortcuts for per-crate CLIs and common cargo tasks.
# Install: https://github.com/casey/just — `brew install just` or `cargo install just`
#
#   just                  # list recipes
#   just qwen3 -- --weights model.gguf --prompt-ids 1,2,3
#   just inspect weights/model.gguf

# `true` | `false` — e.g. `just release=false check`
release := "true"

# Compiler cache: every recipe builds through sccache when it is on PATH and
# RUSTC_WRAPPER is not already set (an empty value means no wrapper to cargo).
# `sccache --show-stats` for hit rates; `brew install sccache` to enable.
export RUSTC_WRAPPER := env("RUSTC_WRAPPER", `command -v sccache || true`)

# Bundled JFK reference audio (voice clone demos / eval WAV).
jfk_ref_wav := "assets/jfk/jfk_voice_clone.wav"

profile := if release == "true" { "--release" } else { "" }

# Optional cargo features (comma-separated), e.g. `just features=metal qwen3-metal -- …`
features := ""

feature_args := if features != "" { "--features " + features } else { "" }

# rlx-minicpm5 binary requires the `tokenizer` cargo feature (not a CLI flag).
minicpm5_feature_args := if features != "" { "--features " + features + ",tokenizer" } else { "--features tokenizer" }

# rlx-nanbeige binary requires the `tokenizer` cargo feature (not a CLI flag).
nanbeige_feature_args := if features != "" { "--features " + features + ",tokenizer" } else { "--features tokenizer" }

# rlx-tinyllama binary requires the `tokenizer` cargo feature (not a CLI flag).
tinyllama_feature_args := if features != "" { "--features " + features + ",tokenizer" } else { "--features tokenizer" }

# Run a per-crate binary (fast link). Pass CLI flags after `--`.
[private]
run-bin package bin *ARGS:
    cargo run -p {{package}} --bin {{bin}} {{profile}} {{feature_args}} -- {{ARGS}}

[private]
run-minicpm5 *ARGS:
    cargo run -p rlx-minicpm5 --bin rlx-minicpm5 {{profile}} {{minicpm5_feature_args}} -- {{ARGS}}

[private]
run-nanbeige *ARGS:
    cargo run -p rlx-nanbeige --bin rlx-nanbeige {{profile}} {{nanbeige_feature_args}} -- {{ARGS}}

[private]
run-tinyllama *ARGS:
    cargo run -p rlx-tinyllama --bin rlx-tinyllama {{profile}} {{tinyllama_feature_args}} -- {{ARGS}}

# Multiplexer (links all models). Subcommand is first arg after `--`.
[private]
run-rlx *ARGS:
    cargo run -p rlx-models --bin rlx-run {{profile}} {{feature_args}} -- {{ARGS}}

default:
    @just --list

# --- workspace ---

check:
    cargo check --workspace

# Auto-format the workspace.
# Workspace members only: `--all` also rewrites path dependencies outside the
# repo (`../colmap-rs`, `../threers` via `rlx-orthoslam`).
fmt:
    cargo fmt

# Fail if formatting drifts (same bar as CI / publish).
fmt-check:
    cargo fmt -- --check

# Clippy + rustdoc with warnings as errors (same bar as CI / publish).
lint:
    ./scripts/rust-lint-gate.sh --workspace

# Just the rustdoc half of `lint`: broken `[`intra-doc links`]`, public docs
# pointing at private items, redundant link targets. Nothing else in the repo
# runs rustdoc, so these warn silently and ship as literal brackets.
lint-docs *PKGS:
    #!/usr/bin/env bash
    set -euo pipefail
    if [ -z "{{PKGS}}" ]; then
      RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --keep-going
    else
      args=""
      for p in {{PKGS}}; do args="$args -p $p"; done
      # shellcheck disable=SC2086
      RUSTDOCFLAGS="-D warnings" cargo doc $args --no-deps --keep-going
    fi

# Lint a crate in its NON-default feature states — the class `lint` cannot see.
# `lint` builds default features only, so a field declared `#[cfg(feature =
# "x")]` and used without the gate compiles for whoever enabled x and breaks the
# build for everyone else. Checks each package with no features and with all of
# its own buildable ones (GPU-toolchain features are skipped, not failed).
#   just lint-features rlx-qwen3        # named packages
#   just lint-features --changed        # whatever you are editing
#   just lint-features --all            # every package with features
lint-features *ARGS:
    python3 scripts/check-feature-states.py {{ARGS}}

# Verify MODELS.md against cargo metadata (missing crates, stale backend
# cells, counts that no longer add up). Metadata only — no build.
check-catalog:
    python3 scripts/check-models-catalog.py

# Publish-blocking checks no cargo command catches (cross-package includes,
# gitignored compile-time inputs, versionless path deps, crate size, tiers).
check-publishable:
    python3 scripts/check-publishable.py

# fmt-check + clippy + rustdoc (-D warnings) + catalog/publish preflight.
lint-all: fmt-check lint check-catalog check-publishable

# Everything lint-all does, plus the two gates that only matter immediately
# before publishing: upstream pins resolve on crates.io, and the tree is clean.
# Expect this to fail during normal development — that is the point.
release-preflight: lint-all
    python3 scripts/check-publishable.py --release

# Point this clone at committed hooks under `.githooks/` (local git config only).
install-hooks:
    git config core.hooksPath .githooks
    @echo "core.hooksPath=.githooks (pre-commit runs scripts/rust-lint-gate.sh --staged)"

publish-list:
    ./scripts/publish.sh --list

publish-dry-run:
    ./scripts/publish.sh --dry-run --yes

test *ARGS:
    cargo test -p rlx-models {{ARGS}}

test-quick:
    cargo test -p rlx-models --features qwen3,qwen35 --test qwen35_forward_check --test compile_profile_quick_check
    cargo test -p rlx-models --features gemma,qwen3 --test gemma_backend_quick_check gemma_tiny --release
    cargo test -p rlx-gemma --test gemma4_lm_backend_parity legacy_gemma --release
    cargo test -p rlx-gemma --lib decode_matches_oneshot --release

# Qwen3 synthetic prefill + generator on each backend.
#   just features=all-backends test-qwen3-backends
# Use `just release=true …` for faster GPU kernels.
test-qwen3-backends *ARGS:
    cargo test -p rlx-models --test qwen3_backend_quick_check --test qwen3_gpu_backend_parity {{profile}} {{feature_args}} {{ARGS}}

# Synthetic tiny Qwen3.5 on each backend (cheap RAM). Prefer this for matrix coverage.
#   just features=all-backends,qwen35,qwen3 test-qwen35-backends
test-qwen35-backends *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    feats="${features:-all-backends}"
    case ",$feats," in
      *,qwen35,*) ;;
      *) feats="${feats},qwen35,qwen3" ;;
    esac
    echo "==> qwen35_backend_quick_check (features=$feats)"
    cargo test -p rlx-models --test qwen35_backend_quick_check --release --features "$feats" {{ARGS}}

# Gemma synthetic prefill + generator on each backend.
#   just features=all-backends test-gemma-backends
test-gemma-backends *ARGS:
    cargo test -p rlx-models --test gemma_backend_quick_check --test gemma_gpu_backend_parity {{profile}} {{feature_args}} {{ARGS}}

test-gemma-parity *ARGS:
    cargo test -p rlx-models --test gemma_parity --features parity-pytorch,gemma --release {{ARGS}}

test-parity *ARGS:
    cargo test -p rlx-models --features parity-pytorch {{ARGS}}

# RLX OCR vs upstream ocrs crate (`parity-ocrs` feature; pipeline needs models).
test-ocr-parity *ARGS:
    cargo test -p rlx-ocr --test ocr_parity --features parity-ocrs --release {{ARGS}}

test-ocr-parity-full *ARGS:
    OCR_PARITY_DOWNLOAD=1 just test-ocr-parity ocr_pipeline_matches_reference -- --nocapture {{ARGS}}

# Fail if rlx-ocr get_text is not ≥5% faster than ocrs on this machine (needs models).
test-ocr-perf-gate *ARGS:
    OCR_PERF_GATE=1 cargo test -p rlx-ocr --test ocr_perf_vs_reference --features parity-ocrs --release -- --nocapture {{ARGS}}

test-ocr-perf-gate-download *ARGS:
    OCR_PERF_GATE=1 OCR_PARITY_DOWNLOAD=1 just test-ocr-perf-gate {{ARGS}}

# Convert `.rten` → `.safetensors` in a model dir (or single file pair).
ocr-convert *ARGS:
    cargo run -p rlx-ocr --features convert-rten --bin rlx-ocr-convert --release -- {{ARGS}}

# Latency: native rlx-ocr vs upstream ocrs (`parity-ocrs` + `convert-rten`; needs models + test image).
bench-ocr *ARGS:
    cargo bench -p rlx-ocr --features "parity-ocrs,convert-rten" --bench ocr_vs_reference --release {{ARGS}}

bench-ocr-download *ARGS:
    OCR_PARITY_DOWNLOAD=1 just bench-ocr {{ARGS}}

# Native RLX detection + get_text latency (safetensors; auto-converts from .rten on download).
bench-ocr-rlx *ARGS:
    cargo test -p rlx-ocr --test ocr_backend_bench --features "rlx,convert-rten" --release ocr_bench_report -- --nocapture {{ARGS}}

# Same with Metal (`--features rlx-ocr/metal`).
bench-ocr-rlx-metal *ARGS:
    OCR_DEVICE=metal cargo test -p rlx-ocr --features "rlx,convert-rten,metal" --test ocr_backend_bench --release ocr_bench_report -- --nocapture {{ARGS}}

bench-ocr-rlx-cuda *ARGS:
    OCR_DEVICE=cuda cargo test -p rlx-ocr --features "rlx,convert-rten,cuda" --test ocr_backend_bench --release ocr_bench_report -- --nocapture {{ARGS}}

bench-ocr-rlx-download *ARGS:
    OCR_PARITY_DOWNLOAD=1 just bench-ocr-rlx {{ARGS}}

# Real-weight quick check (safetensors in OCR_MODEL_DIR).
test-ocr-batch *ARGS:
    cargo test -p rlx-ocr --test ocr_batch_quick_check --features rlx --release {{ARGS}}

# OCR detection + recognition + pipeline on each backend (needs OCR_MODEL_DIR).
#   just features=all-backends test-ocr-backends
test-ocr-backends *ARGS:
    cargo test -p rlx-ocr --test ocr_backend_quick_check --features "rlx,convert-rten" {{profile}} {{feature_args}} {{ARGS}}

test-ocr-backends-download *ARGS:
    OCR_PARITY_DOWNLOAD=1 just test-ocr-backends {{ARGS}}

bench-ocr-batch *ARGS:
    just bench-ocr-rlx {{ARGS}}

bench-ocr-batch-download *ARGS:
    just bench-ocr-rlx-download {{ARGS}}

# Resize test page to several WxH targets (`OCR_BENCH_SIZES`).
bench-ocr-sizes *ARGS:
    cargo test -p rlx-ocr --test ocr_backend_bench --features "rlx,convert-rten" --release ocr_bench_image_sizes -- --nocapture {{ARGS}}

bench-ocr-sizes-download *ARGS:
    OCR_PARITY_DOWNLOAD=1 just bench-ocr-sizes {{ARGS}}

# Legacy RTen graph inference bench (baseline only).
bench-ocr-rten *ARGS:
    cargo test -p rlx-ocr --test ocr_backend_bench --features "rlx,convert-rten,rten-inference" --release ocr_bench_report -- --nocapture {{ARGS}}

build:
    cargo build --workspace {{profile}}

# --- inspect ---

inspect PATH:
    cargo run -p rlx-cli --bin rlx-inspect {{profile}} -- {{PATH}}

# Scan LM Studio / Ollama / HF / Lemonade / RLX local caches for weight files.
# Extra args after `--`: e.g. `just weights-scan -- --query qwen --json`
weights-scan *ARGS:
    cargo run -p rlx-cli --bin rlx-inspect {{profile}} -- scan {{ARGS}}

# --- per-model CLIs (preferred) ---

qwen3 *ARGS:
    just run-bin rlx-qwen3 rlx-qwen3 {{ARGS}}

qwen35 *ARGS:
    just run-bin rlx-qwen35 rlx-qwen35 {{ARGS}}

# S1-mini by Superwhisper — ASR transcript text normalization (Qwen3-0.6B arch).
# `just fetch-s1` first, then e.g.
#   just s1 -- --weights .cache/s1-mini --transcript "so um send the report by uh friday"
#   just features=metal s1 -- --weights .cache/s1-mini --device metal --stdin < notes.txt
# FireRedAudio unified audio LM (ASR / understand E2E; TTS graphs next).
# `just fetch-fireredaudio` then e.g.
#   just fireredaudio -- --weights .cache/fireredaudio --task asr --audio clip16k.wav
#   just fireredaudio -- --show-prompt --task understand --prompt "how many speakers?"
fireredaudio *ARGS:
    just features={{features}} run-bin rlx-fireredaudio rlx-fireredaudio {{ARGS}}

# Synth FireRedAudio encoder on each available backend (no HF weights).
#   just features=all-backends test-fireredaudio-backends
test-fireredaudio-backends *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    feats="${features:-all-backends}"
    echo "==> rlx-fireredaudio encoder backends (features=$feats)"
    cargo test -p rlx-fireredaudio --release --features "$feats" encoder_ -- --nocapture {{ARGS}}

# FireRedTeam/FireRedAudio (~30GB shards + RedAE decoder). Use ONLY_META=1 for
# config/tokenizer/index only (dev without weights).
fetch-fireredaudio:
    #!/usr/bin/env bash
    set -euo pipefail
    dest=.cache/fireredaudio
    mkdir -p "$dest"
    if [ "${ONLY_META:-0}" = "1" ]; then
      hf download FireRedTeam/FireRedAudio \
        FireRedAudio/config.json \
        FireRedAudio/tokenizer.json \
        FireRedAudio/tokenizer_config.json \
        FireRedAudio/processor_config.json \
        FireRedAudio/model.safetensors.index.json \
        --local-dir "$dest"
    else
      hf download FireRedTeam/FireRedAudio --local-dir "$dest"
    fi
    ls -lh "$dest" "$dest/FireRedAudio" 2>/dev/null || ls -lh "$dest"

s1 *ARGS:
    just features={{features}} run-bin rlx-s1 rlx-s1 {{ARGS}}

# superwhisper/s1-mini (BF16 safetensors + tokenizer) → .cache/s1-mini.
# Add GGUF=1 to fetch superwhisper/s1-mini-GGUF into .cache/s1-mini-gguf instead.
fetch-s1:
    #!/usr/bin/env bash
    set -euo pipefail
    if [ "${GGUF:-0}" = "1" ]; then
      repo=superwhisper/s1-mini-GGUF; dest=.cache/s1-mini-gguf
    else
      repo=superwhisper/s1-mini; dest=.cache/s1-mini
    fi
    mkdir -p "$dest"
    hf download "$repo" --local-dir "$dest" --exclude "banner.jpg"
    ls -lh "$dest"

# HF parity for S1-mini: dump the transformers reference (float32 — bf16 flips
# near-tie argmaxes), then check prompt string / prompt ids / greedy tokens.
test-s1-parity *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    weights="${S1_WEIGHTS:-.cache/s1-mini}"
    ref="${S1_REFERENCE:-/tmp/s1_reference.json}"
    [ -s "$ref" ] || python3 scripts/s1_hf_reference.py --weights "$weights" --dtype float32 --out "$ref"
    S1_WEIGHTS="$weights" S1_REFERENCE="$ref" \
      cargo test -p rlx-s1 --test hf_parity --release -- --nocapture {{ARGS}}

# Microsoft Fara1.5 computer-use agent (Qwen3.5 multimodal safetensors).
fara *ARGS:
    just features={{features}} run-bin rlx-fara rlx-fara {{ARGS}}

fetch-fara-4b:
    #!/usr/bin/env bash
    set -euo pipefail
    local=".cache/fara/4b"
    mkdir -p "$local" .cache/fara
    if [ -f "$local/config.json" ] && ls "$local"/*.safetensors >/dev/null 2>&1; then
      echo ">> Fara1.5-4B already at $local"
      echo "$local" > .cache/fara/.rlx_fara_4b_snapshot
      exit 0
    fi
    if ! command -v hf >/dev/null 2>&1; then
      echo "error: need \`hf\` (pip install -U huggingface_hub[cli])" >&2
      exit 1
    fi
    echo ">> downloading microsoft/Fara1.5-4B → $local"
    hf download microsoft/Fara1.5-4B --local-dir "$local"
    echo "$local" > .cache/fara/.rlx_fara_4b_snapshot
    echo ">> ready: $local"

fetch-fara-9b:
    #!/usr/bin/env bash
    set -euo pipefail
    local=".cache/fara/9b"
    mkdir -p "$local" .cache/fara
    if [ -f "$local/config.json" ] && ls "$local"/*.safetensors >/dev/null 2>&1; then
      echo ">> Fara1.5-9B already at $local"
      echo "$local" > .cache/fara/.rlx_fara_9b_snapshot
      exit 0
    fi
    if ! command -v hf >/dev/null 2>&1; then
      echo "error: need \`hf\` (pip install -U huggingface_hub[cli])" >&2
      exit 1
    fi
    echo ">> downloading microsoft/Fara1.5-9B → $local"
    hf download microsoft/Fara1.5-9B --local-dir "$local"
    echo "$local" > .cache/fara/.rlx_fara_9b_snapshot
    echo ">> ready: $local"

fara-demo *ARGS:
    just fara --model-dir .cache/fara/4b --size 4b {{ARGS}}

# OpenBMB MiniCPM-V 4.7 / 4.6 (SigLIP + window merger, canvas M-RoPE, Qwen3.5 trunk).
# `just fetch-minicpm-v`, then `just minicpm-v -- --model-dir weights/vision/minicpm-v-4.7-1b --image photo.jpg --prompt "…"`.
minicpm-v *ARGS:
    just features={{features}} run-bin rlx-minicpm-v rlx-minicpm-v {{ARGS}}

# REPO: MiniCPM-V-4.7-1B (default), MiniCPM-V-4.6, … — any minicpmv4_6 / minicpmv4_7 checkpoint.
fetch-minicpm-v REPO="MiniCPM-V-4.7-1B":
    #!/usr/bin/env bash
    set -euo pipefail
    dir="weights/vision/$(echo {{REPO}} | tr '[:upper:]' '[:lower:]')"
    hf download openbmb/{{REPO}} --local-dir "$dir"

# OpenBMB MiniCPM-SALA 9B (sparse + Lightning attention). `just fetch-minicpm-sala` (~19 GB),
# then `just minicpm-sala -- --model-dir weights/lm/minicpm-sala --prompt "…"`.
minicpm-sala *ARGS:
    just features={{features}} run-bin rlx-minicpm-sala rlx-minicpm-sala {{ARGS}}

fetch-minicpm-sala:
    hf download openbmb/MiniCPM-SALA --local-dir weights/lm/minicpm-sala

# Parity vs OpenBMB's modeling code (needs `.venv-sala`: transformers==4.56.2, torch, einops).
# LAYERS=0 runs the whole 9B reference in f32 (~36 GB); the default 4 fits beside other work.
# InfLLM-v2 block-sparse attention (past dense_len = 8192 keys) vs OpenBMB's CUDA kernels.
# Make REF on a CUDA machine: `scripts/infllm_reference_env.sh` (adapts to the CUDA toolkit,
# host compiler and GPU it finds), then `scripts/minicpm_sala_reference.py sparse DIR REF --layers 2`.
test-minicpm-sala-sparse REF DEVICE="cpu":
    RLX_TEST_DEVICE={{DEVICE}} RLX_SALA_DIR="$PWD/weights/lm/minicpm-sala" RLX_SALA_SPARSE_REF="{{REF}}" \
        cargo test -p rlx-minicpm-sala --release {{feature_args}} --test reference_parity sparse -- --nocapture

# LAYERS=0 runs all 32 (reference peaks ~39 GB, rlx ~26 GB on Metal).
test-minicpm-sala-parity LAYERS="4" DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    py="${REF_PY:-.venv-sala/bin/python}"
    [ -f .cache/sala/tiny/reference.json ] || "$py" -I scripts/minicpm_sala_reference.py tiny .cache/sala/tiny
    ref=".cache/sala/real{{LAYERS}}"
    [ -f "$ref.json" ] || "$py" -I scripts/minicpm_sala_reference.py real weights/lm/minicpm-sala "$ref" --layers {{LAYERS}} \
        --dtype bfloat16 --widen
    RLX_TEST_DEVICE={{DEVICE}} RLX_SALA_TINY_DIR="$PWD/.cache/sala/tiny" RLX_SALA_DIR="$PWD/weights/lm/minicpm-sala" \
        RLX_SALA_REF="$PWD/$ref" cargo test -p rlx-minicpm-sala --release {{feature_args}} --test reference_parity -- --nocapture

# HF parity, stage by stage (needs `.venv-minicpmv`: transformers>=5.18, torch, pillow).
test-minicpm-v-parity DIR="weights/vision/minicpm-v-4.7-1b" IMAGE="crates/rlx-locateanything/fixtures/sample.jpg" DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p .cache/minicpmv
    ref="$PWD/.cache/minicpmv/$(basename {{DIR}})"
    [ -f "$ref.json" ] || "${REF_PY:-.venv-minicpmv/bin/python}" -I scripts/minicpmv_reference.py "{{DIR}}" "{{IMAGE}}" "$ref"
    # The GGUF test runs too when `{{DIR}}-gguf` holds the official GGUFs.
    gguf="$PWD/{{DIR}}-gguf"
    RLX_TEST_DEVICE={{DEVICE}} RLX_MINICPMV_DIR="$PWD/{{DIR}}" RLX_MINICPMV_REF="$ref" \
        RLX_MINICPMV_GGUF_DIR="$gguf" RLX_MINICPMV_GGUF_PREFER="${GGUF_PREFER:-F16}" \
        cargo test -p rlx-minicpm-v --release {{feature_args}} --test hf_parity_live -- --nocapture --test-threads 1

# Video parity: frames sampled and decoded with ffmpeg on both sides (needs ffmpeg + `.venv-minicpmv`).
test-minicpm-v-video-parity VIDEO DIR="weights/vision/minicpm-v-4.7-1b" FRAMES="16" DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p .cache/minicpmv
    ref="$PWD/.cache/minicpmv/video-$(basename {{DIR}})-{{FRAMES}}"
    [ -f "$ref.json" ] || "${REF_PY:-.venv-minicpmv/bin/python}" -I scripts/minicpmv_video_reference.py \
        "{{DIR}}" "{{VIDEO}}" "$ref" --max-num-frames {{FRAMES}}
    RLX_TEST_DEVICE={{DEVICE}} RLX_MINICPMV_DIR="$PWD/{{DIR}}" RLX_MINICPMV_VIDEO_REF="$ref" \
        cargo test -p rlx-minicpm-v --release {{feature_args}} --test hf_parity_live video -- --nocapture

# MiniCPM-V 4.0 / 4.5 (resampler generation) vs OpenBMB's remote code (needs `.venv-sala`:
# transformers 4.5x, torch, torchvision, pillow). `--widen` keeps the reference in bf16 storage.
test-minicpm-v-resampler-parity DIR="weights/vision/minicpm-v-4" IMAGE="crates/rlx-locateanything/fixtures/sample.jpg" DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p .cache/minicpmv
    ref="$PWD/.cache/minicpmv/$(basename {{DIR}})"
    [ -f "$ref.json" ] || "${REF_PY:-.venv-sala/bin/python}" -I scripts/minicpmv_legacy_reference.py \
        "{{DIR}}" "{{IMAGE}}" "$ref" --widen
    RLX_TEST_DEVICE={{DEVICE}} RLX_MINICPMV_V4_DIR="$PWD/{{DIR}}" RLX_MINICPMV_V4_REF="$ref" \
        cargo test -p rlx-minicpm-v --release {{feature_args}} --test hf_parity_live resampler -- --nocapture

# `just fetch-timestral 209M`, then `just timestral -- --weights .cache/timestral/209M --horizon 96`.
# Mistral Timestral time-series forecasting (5M / 28M / 123M / 209M)
timestral *ARGS:
    just features={{features}} run-bin rlx-timestral rlx-timestral {{ARGS}}

# Download mistralai/Timestral-SIZE (5M, 28M, 123M, 209M) into .cache/timestral/SIZE
fetch-timestral SIZE="209M":
    #!/usr/bin/env bash
    set -euo pipefail
    local=".cache/timestral/{{SIZE}}"
    if [ -f "$local/config.json" ] && [ -f "$local/model.safetensors" ]; then
      echo ">> Timestral-{{SIZE}} already at $local"; exit 0
    fi
    if ! command -v hf >/dev/null 2>&1; then
      echo "error: need \`hf\` (pip install -U huggingface_hub[cli])" >&2
      exit 1
    fi
    hf download mistralai/Timestral-{{SIZE}} config.json model.safetensors --local-dir "$local"
    echo ">> ready: $local"

# Unit tests + synthetic backend check (no download). Add `features=macos-gpu` / `all-backends`.
test-timestral:
    cargo test -p rlx-timestral --release {{feature_args}}

# Writes a reference file with scripts/timestral_reference_dump.py (needs torch; clones
# github.com/mistralai/timestral into TIMESTRAL_SRC), then compares on DEVICE.
# Timestral parity vs the upstream `timestral` package
test-timestral-parity SIZE="5M" DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    dir=".cache/timestral/{{SIZE}}"
    [ -f "$dir/model.safetensors" ] || just fetch-timestral {{SIZE}}
    src="${TIMESTRAL_SRC:-.cache/timestral/src}"
    [ -d "$src" ] || git clone --depth 1 https://github.com/mistralai/timestral "$src"
    ref=".cache/timestral/ref-{{SIZE}}.safetensors"
    [ -f "$ref" ] || PYTHONPATH="$src/src" python3 scripts/timestral_reference_dump.py --weights "$dir" --out "$ref"
    ref64=".cache/timestral/ref-{{SIZE}}-f64.safetensors"
    [ -f "$ref64" ] || PYTHONPATH="$src/src" python3 scripts/timestral_reference_dump.py --weights "$dir" --out "$ref64" --dtype float64
    # cargo runs the test from the crate directory: pass absolute paths.
    RLX_TIMESTRAL_DIR="$PWD/$dir" RLX_TIMESTRAL_REF="$PWD/$ref" RLX_TIMESTRAL_REF64="$PWD/$ref64" RLX_TIMESTRAL_DEVICE={{DEVICE}} \
      cargo test -p rlx-timestral --release {{feature_args}} --test reference_parity -- --nocapture

# Fara-4B text ChatML probe (top-1 must be HF id 760 "The").
# RAM-heavy: default DEVICES=cpu. One GPU at a time, e.g. `DEVICES=metal just test-fara-backends`.
# Full backend matrix without Fara weights: `just test-qwen35-backends`.
# Needs `.cache/fara/4b` (`just fetch-fara-4b`). Skips unavailable backends.
test-fara-backends *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    model="${FARA_MODEL_DIR:-.cache/fara/4b}"
    if [ ! -f "$model/config.json" ]; then
      echo "error: missing $model (just fetch-fara-4b)" >&2
      exit 1
    fi
    IFS=',' read -r -a devices <<< "${DEVICES:-cpu}"
    expect_id="${FARA_EXPECT_TOP1:-760}"
    fail=0
    ran=0
    feats="${features:-macos-gpu}"
    echo "==> building fara_text_probe (features=$feats)"
    echo "    note: Fara-4B is RAM-heavy; run one GPU device per invocation"
    cargo build -p rlx-qwen35 --example fara_text_probe --release --features "$feats"
    bin="target/release/examples/fara_text_probe"
    for d in "${devices[@]}"; do
      d="$(echo "$d" | tr -d '[:space:]')"
      [ -n "$d" ] || continue
      echo ""
      echo "==> fara text probe --device $d"
      log="/tmp/fara_probe_${d}.log"
      /usr/bin/purge >/dev/null 2>&1 || true
      set +e
      "$bin" --model-dir "$model" --device "$d" {{ARGS}} >"$log" 2>&1
      rc=$?
      set -e
      if [ "$rc" -ne 0 ]; then
        if rg -q "backend not available|not available" "$log"; then
          echo "  skip $d (unavailable)"
          continue
        fi
        if rg -q "Killed|Cannot allocate|out of memory|OOM" "$log" || [ "$rc" -eq 137 ]; then
          echo "  FAIL $d (OOM — free RAM and retry alone: DEVICES=$d just test-fara-backends)"
          fail=1
          continue
        fi
        echo "  FAIL $d (probe exited $rc)"
        tail -40 "$log"
        fail=1
        continue
      fi
      ran=$((ran + 1))
      top1="$(rg -o 'id=[0-9]+' "$log" | head -1 | cut -d= -f2 || true)"
      echo "  top1 id=${top1:-?} (expect $expect_id)"
      rg -n "top5:|id=" "$log" | head -8
      if [ "$top1" != "$expect_id" ]; then
        echo "  FAIL $d: top1=$top1 want $expect_id"
        fail=1
      else
        echo "  ok $d"
      fi
    done
    echo ""
    echo "==> fara backends: ran=$ran fail=$fail"
    [ "$ran" -gt 0 ] || { echo "error: no backends ran" >&2; exit 1; }
    [ "$fail" -eq 0 ]

# prism-ml/Bonsai-27B (qwen35 arch, Q1_0 packed). Downloads to weights/Bonsai-27B-gguf/.
fetch-bonsai27b:
    #!/usr/bin/env bash
    set -euo pipefail
    dest="{{real_weights_dir}}/Bonsai-27B-gguf"
    mkdir -p "$dest"
    gguf="$dest/Bonsai-27B-Q1_0.gguf"
    if [ ! -s "$gguf" ]; then
      echo ">> downloading Bonsai-27B-Q1_0.gguf → $gguf"
      curl -L -C - --retry 5 -o "$gguf" \
        "https://huggingface.co/prism-ml/Bonsai-27B-gguf/resolve/main/Bonsai-27B-Q1_0.gguf"
    fi
    ls -lh "$gguf"

# unsloth/Qwen3.6-27B-MTP-GGUF (qwen35 arch VLM: hybrid gated-DeltaNet +
# periodic attention + MTP head). Text GGUF (Q3_K_S ~11.7 GB) + CLIP mmproj
# (F16 ~0.9 GB). Then: just qwen35 -- --weights DEST/Qwen3.6-27B-Q3_K_S.gguf
# --device metal --packed --chat --prompt "..." [--mmproj DEST/mmproj-F16.gguf --image img.png]
fetch-qwen36-27b:
    #!/usr/bin/env bash
    set -euo pipefail
    dest="{{real_weights_dir}}/qwen3.6-27b-gguf"
    mkdir -p "$dest"
    base="https://huggingface.co/unsloth/Qwen3.6-27B-MTP-GGUF/resolve/main"
    for f in Qwen3.6-27B-Q3_K_S.gguf mmproj-F16.gguf; do
      if [ ! -s "$dest/$f" ]; then
        echo ">> downloading $f → $dest/$f"
        curl -L -C - --retry 5 -o "$dest/$f" "$base/$f"
      fi
    done
    ls -lh "$dest"

# unsloth/Qwen3.8-27B-GGUF (same qwen35 arch/topology as Qwen3.6-27B —
# identical 866-tensor layout, block_count 65 = 64 trunk + 1 MTP). Text GGUF
# (Q3_K_S ~12.6 GB) + CLIP mmproj (F16 ~0.9 GB). Then:
# just qwen35 -- --weights DEST/Qwen3.8-27B-Q3_K_S.gguf --device metal --packed
# --chat --prompt "..." [--mmproj DEST/mmproj-F16.gguf --image img.png]
fetch-qwen38-27b:
    #!/usr/bin/env bash
    set -euo pipefail
    dest="{{real_weights_dir}}/qwen3.8-27b-gguf"
    mkdir -p "$dest"
    base="https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main"
    # Q4_K_M is the speed pick on Metal: 36% larger than Q3_K_S but ~1.5x
    # faster to decode (Q3_K's GEMV is dequant-ALU bound at ~48 GB/s vs Q4_K
    # ~185). See crates/rlx-qwen35/src/BENCHMARKS.md.
    for f in Qwen3.8-27B-Q4_K_M.gguf Qwen3.8-27B-Q3_K_S.gguf mmproj-F16.gguf; do
      if [ ! -s "$dest/$f" ]; then
        echo ">> downloading $f → $dest/$f"
        curl -L -C - --retry 5 -o "$dest/$f" "$base/$f"
      fi
    done
    ls -lh "$dest"

# Doses-AI/Pestle-27B-Ternary-GGUF (qwen35 arch — Qwen3.6-27B with Pestle
# factorized ternary projections). One 7.9 GiB runnable text GGUF + an
# optional 0.9 GiB CLIP mmproj. Blocks 0..=62 are Q2_0 factor pairs, block
# 63 is dense BF16, embed/lm_head are G8_0. Then:
# just qwen35 -- --weights DEST/pestle-27b-ternary.gguf --device metal
# Build the reference runtime for Ternary Bonsai 2 parity checks.
#
# Stock llama.cpp cannot read these files — PTQ1_0/PQ2_0 and the
# `prism.hadamard` rotated basis only exist on the fork, whose DEFAULT branch
# is `prism`, not `master`. Lands on the external store because a session
# scratchpad does not survive, and every parity claim in PARITY.md is stated
# against this binary.
#
# `llama-cli` in this fork sits in interactive mode and ignores `-no-cnv`
# oddly; use `llama-completion`. `llama-eval-callback` dumps every graph node
# with values and is what found the `token_embd` inverse bug — build it too.
ref-prism-llama:
    #!/usr/bin/env bash
    set -euo pipefail
    dest="/Volumes/FOUR/ref/prism-llama"
    mkdir -p "$(dirname "$dest")"
    if [ ! -d "$dest/.git" ]; then
      git clone --depth 1 --branch prism https://github.com/PrismML-Eng/llama.cpp "$dest"
    fi
    cmake -S "$dest" -B "$dest/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
    cmake --build "$dest/build" -j8 --target llama-completion llama-eval-callback
    ls -la "$dest/build/bin/llama-completion" "$dest/build/bin/llama-eval-callback"
    @echo "greedy:  $dest/build/bin/llama-completion -m <gguf> -ngl 99 -c 512 --temp 0 -n 30 -no-cnv -p 'The capital of France is'"
    @echo "tensors: $dest/build/bin/llama-eval-callback -m <gguf> -ngl 0 -c 64 -n 1 -p '...'"

# prism-ml/Ternary-Bonsai-2-27B-gguf — the ternary Qwen3.8-27B. 5.95 GB for
# the PTQ1_0 pack (the smaller of the two); `just fetch-bonsai2-27b pq2` takes
# the 7.21 GB PQ2_0 pack instead. Weights land on the external store and are
# symlinked back, per the >=1 GB policy.
fetch-bonsai2-27b pack="ptq1":
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{pack}}" in
      ptq1) f="Ternary-Bonsai-2-27B-PTQ1_0.gguf" ;;
      pq2)  f="Ternary-Bonsai-2-27B-PQ2_0.gguf" ;;
      *) echo "unknown pack '{{pack}}' (want ptq1 | pq2)" >&2; exit 1 ;;
    esac
    store="/Volumes/FOUR/weights/lm/ternary-bonsai-2-27b-gguf"
    link="{{real_weights_dir}}/ternary-bonsai-2-27b-gguf"
    mkdir -p "$store"
    base="https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/main"
    for name in "$f" README.md LICENSE; do
      if [ ! -s "$store/$name" ]; then
        echo ">> downloading $name -> $store/$name"
        curl -L -C - --retry 5 -o "$store/$name" "$base/$name"
      fi
    done
    [ -e "$link" ] || ln -s "$store" "$link"
    ls -lh "$store"
    @echo "run: RLX_QWEN35_BONSAI2_GGUF={{real_weights_dir}}/ternary-bonsai-2-27b-gguf/$f cargo test -p rlx-qwen35 --test bonsai2_real_weights -- --nocapture"

# --packed --fast --prompt "..." [--mmproj DEST/mmproj-pestle-27b-ternary.gguf]
fetch-pestle-27b:
    #!/usr/bin/env bash
    set -euo pipefail
    dest="{{real_weights_dir}}/pestle-27b-ternary-gguf"
    mkdir -p "$dest"
    base="https://huggingface.co/Doses-AI/Pestle-27B-Ternary-GGUF/resolve/main"
    for f in pestle-27b-ternary.gguf mmproj-pestle-27b-ternary.gguf chat_template.jinja CHECKSUMS.sha256; do
      if [ ! -s "$dest/$f" ]; then
        echo ">> downloading $f → $dest/$f"
        curl -L -C - --retry 5 -o "$dest/$f" "$base/$f"
      fi
    done
    # The repo ships checksums; a truncated ternary GGUF still parses and
    # then decodes garbage, so verify rather than trust the byte count.
    (cd "$dest" && shasum -a 256 -c CHECKSUMS.sha256)
    ls -lh "$dest"

# unsloth/GLM-5.3-Flash-GGUF, but only the parts worth testing. The full model
# is 93 GB at its smallest quantization and its smallest text shard is 43.5 GB;
# a GGUF header carries every tensor's byte offset, so `blk.0` (KDA + dense FFN
# + mHC), `blk.3`'s attention/indexer/mHC, and 8 of its 288 routed experts come
# out of one shard via HTTP range requests as a valid ~400 MB single-file GGUF.
# (Each expert is a contiguous byte range, so 8 of 288 is ~60 MB, not 2.2 GB.)
# Then: just glm5next-real
fetch-glm5next-subset:
    #!/usr/bin/env bash
    set -euo pipefail
    dest="{{real_weights_dir}}/glm5next"
    mkdir -p "$dest"
    out="$dest/GLM-5.3-Flash-blk0-blk3-e8.gguf"
    if [ ! -s "$out" ]; then
      python3 scripts/glm5next_subset.py --experts 8 "$out"
    fi
    ls -lh "$dest"

# The rlx-glm5next real-weight tests against that subset: block numerics,
# decode-vs-prefill, and packed (no-dequant) vs dequantized.
glm5next-real: fetch-glm5next-subset
    RLX_GLM5NEXT_GGUF="{{real_weights_dir}}/glm5next/GLM-5.3-Flash-blk0-blk3-e8.gguf" \
      cargo test -p rlx-glm5next --test real_weights --test packed_weights -- --nocapture

# Tiny random checkpoint: sparse DSA, KV sharing, NoPE, shared indexers.
# Mistral Large 4 logits parity vs a torch port of modular_mistral_large4.py
test-mistral-large4-parity dir="/tmp/ml4-ref":
    python3 scripts/mistral_large4_reference.py "{{dir}}"
    RLX_ML4_REF_DIR="{{dir}}" cargo test -p rlx-mistral-large4 --release --test reference_parity --test contract -- --nocapture

# ~1.1 GB of range reads out of the 233 GB UD-IQ1_S split. Then: just mistral-large4-real
# Fetch Mistral Large 4 GGUF blocks 35, 38, 39 (6 of 128 experts) for real-weight tests
fetch-mistral-large4-subset:
    #!/usr/bin/env bash
    set -euo pipefail
    dest="{{real_weights_dir}}/mistral-large4"
    mkdir -p "$dest"
    out="$dest/ml4-35-38-39-e6.gguf"
    if [ ! -s "$out" ]; then
      python3 scripts/mistral_large4_subset.py --experts 6 "$out"
    fi
    ls -lh "$dest"

# PY needs `gguf` and `torch` (pip install gguf torch).
# Mistral Large 4 real-weight blocks vs gguf-py dequant + torch port (dense and packed)
mistral-large4-real py="python3": fetch-mistral-large4-subset
    {{py}} scripts/mistral_large4_reference.py --gguf "{{real_weights_dir}}/mistral-large4/ml4-35-38-39-e6.gguf" /tmp/ml4-real
    RLX_ML4_REAL_DIR=/tmp/ml4-real cargo test -p rlx-mistral-large4 --release --test real_weights -- --nocapture --test-threads=1
    {{py}} scripts/mistral_large4_reference.py --gguf "{{real_weights_dir}}/mistral-large4/ml4-35-38-39-e6.gguf" --topk 2048 /tmp/ml4-real-dense
    RLX_ML4_REAL_DENSE_DIR=/tmp/ml4-real-dense cargo test -p rlx-mistral-large4 --release --test paged -- --nocapture

# Mistral Large 4 whole model, experts paged from disk (pass --weights SHARD1 --prompt-ids … etc.)
mistral-large4 *args:
    cargo run -p rlx-mistral-large4 --release --features "{{features}}" -- {{args}}

# unsloth/Qwen3.8-Flash-Next-GGUF, but only the parts worth testing. The model
# is 512x56B; `per_layer_token_embd` alone — the 51-billion-weight n-gram table
# — is ~28 GB. A GGUF header carries every tensor's byte offset, so `blk.1`
# (GatedDeltaNet + the model's one PLE module), `blk.3` (gated attention + the
# QSA indexer), 8 of each block's 512 routed experts, and the three
# `output_hc_*` tensors come out of one shard via HTTP range requests as a valid
# ~186 MB single-file GGUF. The n-gram table is skipped on purpose: the crate
# gathers its rows on the host, so it is never a graph parameter.
# Then: just qwen4exp-real
fetch-qwen4exp-subset:
    #!/usr/bin/env bash
    set -euo pipefail
    dest="{{real_weights_dir}}/qwen38-flash-next-subset"
    mkdir -p "$dest"
    out="$dest/qwen4exp-blk1-blk3.gguf"
    if [ ! -s "$out" ]; then
      python3 scripts/qwen4exp_subset.py --experts 8 "$out"
    fi
    ls -lh "$dest"

# The rlx-qwen4exp real-weight tests against that subset: the converter's sign
# and offset conventions, both block kinds end to end, the QSA short-circuit
# against the selection machinery it skips, and decode reproducing prefill.
qwen4exp-real: fetch-qwen4exp-subset
    RLX_QWEN4EXP_GGUF="{{real_weights_dir}}/qwen38-flash-next-subset/qwen4exp-blk1-blk3.gguf" \
      cargo test -p rlx-qwen4exp --features vision --test real_weights -- --nocapture

# The vision tower on real weights, without the 904 MB mmproj: 3 of its 27
# blocks plus all the globals (patch embedding, the 2304-row position table,
# the merger), with `clip.vision.block_count` rewritten. ~172 MB.
fetch-qwen4exp-mmproj:
    #!/usr/bin/env bash
    set -euo pipefail
    dest="{{real_weights_dir}}/qwen38-flash-next-subset"
    mkdir -p "$dest"
    out="$dest/mmproj-3blk.gguf"
    if [ ! -s "$out" ]; then
      python3 scripts/qwen4exp_subset.py --mmproj 3 "$out"
    fi
    ls -lh "$dest"

# Everything rlx-qwen4exp can check without weights: both config readers, the
# PLE hash against the published constants, the tensor manifest and
# orientations for all 48 blocks, the MTP and mmproj contracts, the native ViT
# against rlx-qwen35's independent implementation of the same tower, and the
# three equivalences (decode == prefill, chunked == single-shot, padded state ==
# exact state).
qwen4exp-test:
    cargo test -p rlx-qwen4exp --features vision

# The vision tests with the real mmproj slice bound.
qwen4exp-vision-real: fetch-qwen4exp-mmproj
    RLX_QWEN4EXP_MMPROJ="{{real_weights_dir}}/qwen38-flash-next-subset/mmproj-3blk.gguf" \
      cargo test -p rlx-qwen4exp --features vision --test vision -- --nocapture

# unsloth/Qwen4-35B-A3B-GGUF, one quant (default UD-Q4_K_XL, 36 GB). Every
# quant is two files: shard 1 is the trunk + the MTP block (`blk.40`), shard 2
# is only the n-gram table, which `Qwen4ExpRunner::open` finds on its own and
# reads row by row from disk.
fetch-qwen4-35b quant="UD-Q4_K_XL":
    #!/usr/bin/env bash
    set -euo pipefail
    dest="{{real_weights_dir}}/qwen4-35b-a3b-gguf"
    mkdir -p "$dest"
    hf download unsloth/Qwen4-35B-A3B-GGUF --include "{{quant}}/*" --local-dir "$dest"
    ls -lh "$dest/{{quant}}"

# Contract checks against the published Qwen4-35B-A3B headers (no weights).
qwen4-35b-test:
    cargo test -p rlx-qwen4exp --test qwen4_35b_a3b_contract

# Greedy chat on the whole Qwen4-35B-A3B: pass --gguf SHARD1 [--device cpu|metal]
# [--prompt "…"] [--max-tokens N]. Example:
#   just features=metal qwen4-35b --gguf /tmp/rlx-weights/qwen4-35b-a3b-gguf/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --device metal
qwen4-35b *args:
    cargo run -p rlx-qwen4exp --release --features "{{features}}" --example qwen4_bench -- {{args}}

# Shard 1 is 11.9 / 15.5 GB. Shard 2 is Unsloth's n-gram table byte for byte
# (same sha256), so an existing `fetch-qwen4-35b` copy is linked instead of
# downloading 11.5 GB again. Run with `just qwen4-35b --gguf …-00001-of-00002.gguf`.
# Download oracomputing/Qwen4-35B-A3B-Ora-GGUF (quant = 2.6bpw | 3.5bpw).
fetch-qwen4-ora quant="2.6bpw":
    #!/usr/bin/env bash
    set -euo pipefail
    dest="{{real_weights_dir}}/qwen4-35b-a3b-ora-gguf"
    stem="Qwen4-35B-A3B-Ora-{{quant}}"
    mkdir -p "$dest"
    hf download oracomputing/Qwen4-35B-A3B-Ora-GGUF --include "$stem-00001-of-00002.gguf" --local-dir "$dest"
    table="$dest/$stem-00002-of-00002.gguf"
    if [ ! -e "$table" ]; then
      have=$(ls "{{real_weights_dir}}"/qwen4-35b-a3b-gguf/*/Qwen4-35B-A3B-*-00002-of-00002.gguf \
                "{{real_weights_dir}}"/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-*-00002-of-00002.gguf 2>/dev/null \
             | while read -r f; do [ "$(stat -f%z "$f" 2>/dev/null || stat -c%s "$f")" = 11520258240 ] && echo "$f"; done | head -1 || true)
      if [ -n "$have" ]; then
        ln -s "$have" "$table"
      else
        hf download oracomputing/Qwen4-35B-A3B-Ora-GGUF --include "$stem-00002-of-00002.gguf" --local-dir "$dest"
      fi
    fi
    ls -lh "$dest"

# A ~125 MB range-fetched subset of an Ora quant: the PLE linear block plus the
# attention block that together carry every quant type that file uses
# (2.6bpw: 1,27; 3.5bpw: 1,31), 8 experts per bank.
fetch-qwen4-ora-subset quant="2.6bpw" blocks="1,27":
    #!/usr/bin/env bash
    set -euo pipefail
    dest="{{real_weights_dir}}/qwen4-35b-a3b-ora-subset"
    out="$dest/ora-{{quant}}-blk$(echo {{blocks}} | sed 's/,/-blk/g').gguf"
    mkdir -p "$dest"
    [ -f "$out" ] || python3 -I scripts/qwen4exp_subset.py --repo oracomputing/Qwen4-35B-A3B-Ora-GGUF \
      --stem "Qwen4-35B-A3B-Ora-{{quant}}" --shards 2 --blocks "{{blocks}}" --experts 8 "$out"
    echo "$out"

# Packed (fused i-quant kernels) == dequantized on both Ora quants' subsets, on
# `device` (cpu | metal | mlx | …; build the backend with `features=`).
test-qwen4-ora-packed device="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    for qb in 2.6bpw:1,27 3.5bpw:1,31; do
      f=$(just fetch-qwen4-ora-subset "${qb%%:*}" "${qb##*:}" | tail -1)
      RLX_TEST_DEVICE={{device}} RLX_QWEN4EXP_SUBSET="$f" \
        cargo test -p rlx-qwen4exp --release --features "{{features}}" --test packed_real -- --nocapture
    done

# Whole-model parity vs transformers' qwen4_moe code on the same GGUF:
# rlx dumps per-position logits (every prompt position a decode step, then
# `gen` greedy tokens), scripts/qwen4exp_reference.py recomputes them from
# weights dequantized by gguf-py, one layer at a time (~11 GB RSS, ~90 s).
# Needs torch + transformers >= 5.28 in `py`, the checkpoint's config.json
# (`hf download Qwen/Qwen4-35B-A3B config.json`) and llama.cpp's gguf-py.
#   just features=metal test-qwen4-parity …/Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf \
#     config.json ../llama.cpp/gguf-py metal
test-qwen4-parity gguf config gguf_py device="metal" prompt="The capital of France is" gen="8" py="python3":
    #!/usr/bin/env bash
    set -euo pipefail
    out=$(mktemp -d)
    cargo run -p rlx-qwen4exp --release --features "{{features}}" --example qwen4_logits -- \
      --gguf "{{gguf}}" --device {{device}} --prompt "{{prompt}}" --gen {{gen}} --out "$out"
    HF_HUB_OFFLINE=1 {{py}} -I scripts/qwen4exp_reference.py --gguf "{{gguf}}" \
      --table "$(echo "{{gguf}}" | sed 's/-00001-of-/-00002-of-/')" \
      --config "{{config}}" --gguf-py "{{gguf_py}}" --rlx "$out"

# prism-ml/Ternary-Bonsai-27B (qwen35 arch, Q2_0_g128 packed). ~7.2 GB.
fetch-ternary-bonsai27b:
    #!/usr/bin/env bash
    set -euo pipefail
    dest="{{real_weights_dir}}/Ternary-Bonsai-27B-gguf"
    mkdir -p "$dest"
    gguf="$dest/Ternary-Bonsai-27B-Q2_0.gguf"
    if [ ! -s "$gguf" ]; then
      echo ">> downloading Ternary-Bonsai-27B-Q2_0.gguf → $gguf"
      curl -L -C - --retry 5 -o "$gguf" \
        "https://huggingface.co/prism-ml/Ternary-Bonsai-27B-gguf/resolve/main/Ternary-Bonsai-27B-Q2_0.gguf"
    fi
    ls -lh "$gguf"

# Dispatch CLI: sniffs GGUF arch (qwen35 → Qwen35Runner). Always pass --packed for 27B.
bonsai *ARGS:
    cargo run -p rlx-models --bin rlx-run {{profile}} \
      {{ if features != "" { "--features " + features + ",bonsai,qwen35,llama32" } else { "--features bonsai,qwen35,llama32" } }} \
      -- bonsai {{ARGS}}

# Real-weight header/config check (env RLX_BONSAI27B_GGUF or default path).
test-bonsai27b *ARGS:
    RLX_BONSAI27B_GGUF="${RLX_BONSAI27B_GGUF:-{{real_weights_dir}}/Bonsai-27B-gguf/Bonsai-27B-Q1_0.gguf}" \
      cargo test -p rlx-models --features "bonsai,qwen35" --test real_weights_bonsai27b {{profile}} {{ARGS}}

# Ternary Bonsai-27B header/config check (env RLX_TERNARY_BONSAI27B_GGUF or default).
test-ternary-bonsai27b *ARGS:
    RLX_TERNARY_BONSAI27B_GGUF="${RLX_TERNARY_BONSAI27B_GGUF:-{{real_weights_dir}}/Ternary-Bonsai-27B-gguf/Ternary-Bonsai-27B-Q2_0.gguf}" \
      cargo test -p rlx-models --features "bonsai,qwen35" --test real_weights_ternary_bonsai27b {{profile}} {{ARGS}}

llama32 *ARGS:
    just run-bin rlx-llama32 rlx-llama32 {{ARGS}}

minicpm5 *ARGS:
    just run-minicpm5 {{ARGS}}

nanbeige *ARGS:
    just run-nanbeige {{ARGS}}

tinyllama *ARGS:
    just run-tinyllama {{ARGS}}

# Transformers-style one-liner: text in / text out, auto-download, chat template.
#   just tinyllama-pipeline -- --prompt "What is the capital of France?"
#   just features=metal tinyllama-pipeline -- --model /path/to/ckpt --device metal --prompt "Hi"
tinyllama-pipeline *ARGS:
    cargo run -p rlx-tinyllama --bin rlx-tinyllama-pipeline {{profile}} {{ if features != "" { "--features " + features + ",pipeline" } else { "--features pipeline" } }} -- {{ARGS}}

phi *ARGS:
    just run-bin rlx-phi rlx-phi {{ARGS}}

# Carbon DNA language model (Llama backbone + hybrid Qwen3-BPE/DNA-6mer tokenizer).
# The `tokenizer` feature is always enabled so text/DNA prompts work.
#   just fetch-carbon
#   just carbon --model /tmp/rlx-weights/Carbon-500M --prompt ATGGCGACCTTTAGCGATCTG --max-tokens 64
#   just features=metal carbon --model DIR --device metal --prompt "<dna>ATCGATCG"
carbon *ARGS:
    cargo run -p rlx-carbon --bin rlx-carbon {{profile}} {{ if features != "" { "--features " + features + ",tokenizer" } else { "--features tokenizer" } }} -- {{ARGS}}

# LiquidAI LFM2 / LFM2.5 GGUF (hybrid ShortConv + attention). `tokenizer` always on.
#   just fetch-lfm25
#   just lfm --weights /tmp/rlx-weights/LFM2.5-2.6B-Q4_K_M.gguf --prompt "The capital of France is" --max-tokens 24
#   just features=metal lfm --weights FILE.gguf --device metal --prompt "Q: 2+2? A:"
lfm *ARGS:
    cargo run -p rlx-lfm --bin rlx-lfm {{profile}} {{ if features != "" { "--features " + features + ",tokenizer" } else { "--features tokenizer" } }} -- {{ARGS}}

# thinkingmachines/Inkling — multimodal MoE scaffold (config / weight map / synth text forward).
inkling *ARGS:
    just run-bin rlx-inkling rlx-inkling {{ARGS}}

test-inkling *ARGS:
    cargo test -p rlx-inkling {{profile}} {{ARGS}}

# Eager text forward vs checked-in transformers tiny dump (no Hub download).
test-inkling-parity *ARGS:
    cargo test -p rlx-inkling --test hf_tiny_parity {{profile}} {{ARGS}}

# Header-only shape probe against the Hub (config+index + Range GETs; no shard payload).
inkling-probe-remote *ARGS:
    cargo run -p rlx-inkling --features hf-probe {{profile}} -- --probe-remote {{ARGS}}

# Unsloth GGUF header sniff (meta + first weight shard; Range only — no IQ payload).
inkling-probe-gguf *ARGS:
    cargo run -p rlx-inkling --features hf-probe {{profile}} -- --probe-gguf-remote {{ARGS}}

# thinkingmachines/Inkling-2-Mini — looped MoE text model. QUANT: any Unsloth
# top-level file (UD-IQ1_S … UD-Q8_K_XL); the `Mainline_Support/` copies
# (llama.cpp master layout) load too. ~8-23 GB.
# MMPROJ = F32 | BF16 | F16 adds the vision tower (`--image`); empty = text only.
fetch-inkling2-mini QUANT="UD-Q4_K_M" MMPROJ="":
    hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-{{QUANT}}.gguf --local-dir weights/lm/inkling-2-mini-gguf
    hf download thinkingmachines/Inkling-2-Mini tokenizer.json --local-dir weights/lm/inkling-2-mini-gguf
    {{ if MMPROJ != "" { "hf download unsloth/Inkling-2-Mini-GGUF mmproj-" + MMPROJ + ".gguf --local-dir weights/lm/inkling-2-mini-gguf" } else { "" } }}

# `just features=metal inkling2 --weights weights/lm/inkling-2-mini-gguf --prompt "…" --device metal`
inkling2 *ARGS:
    cargo run -p rlx-inkling --bin rlx-inkling2 --release {{feature_args}} -- {{ARGS}}

# Real weights, first N layers of the released safetensors (N = 6: one attention-
# residual block incl. full-attention layer 5; 5.6 GB) + the vision tower
# (0.64 GB), range-fetched; then the reference on a 36-token chat prompt and on
# a 320x240 photo + question, and rlx against both. PY needs torch + Pillow.
fetch-inkling2-prefix DIR="/Volumes/FOUR/weights/lm/inkling-2-mini-prefix6" LAYERS="6":
    python3 -I crates/rlx-inkling/scripts/inkling2_fetch_prefix.py {{DIR}} --layers {{LAYERS}}
    python3 -I crates/rlx-inkling/scripts/inkling2_fetch_prefix.py {{DIR}} --vision

test-inkling2-real DIR="/Volumes/FOUR/weights/lm/inkling-2-mini-prefix6" PY="python3":
    {{PY}} -I crates/rlx-inkling/scripts/inkling2_reference.py run {{DIR}} --ids 200002,200004,34182,279,154554,150628,25,220,15,13,24,200010,200000,200004,3711,150011,156021,150081,151661,149876,158808,155974,152778,150450,149876,150580,11,149880,151661,151483,72428,150927,150682,13,200010,200001
    {{PY}} -c 'import sys; from PIL import Image; Image.open(sys.argv[1]).convert("RGB").save(sys.argv[2])' crates/rlx-pplx-decider/tests/fixtures/img/cats_320x240.jpg {{DIR}}/cats_320x240.png
    {{PY}} -I crates/rlx-inkling/scripts/inkling2_reference.py run {{DIR}} --image-file {{DIR}}/cats_320x240.png --out {{DIR}}/reference_image.json --ids 200002,200004,34182,279,154554,150628,25,220,15,13,24,200010,200000,200005,200054,200010,200000,200004,1775,157462,149914,149881,149928,156862,30,200010,200001
    RLX_INKLING2_PREFIX_DIR={{DIR}} cargo test -p rlx-inkling --release {{feature_args}} --test inkling2_real_prefix -- --nocapture --test-threads 1

# Tiny checkpoints vs scripts/inkling2_reference.py (float + NVFP4/MXFP8 experts,
# vision tower + image prompt), both GGUF layouts, decode == prefill, generic
# runner, real Mini manifests.
# Another backend: `RLX_TEST_DEVICE=metal just features=metal test-inkling2`.
test-inkling2 *ARGS:
    cargo test -p rlx-inkling --release {{feature_args}} --test inkling2_tiny --test inkling2_gguf --test inkling2_contract --test inkling2_vision {{ARGS}}

# Unsloth Laguna-S GGUF (nested UD-Q4_K_M shards) + Poolside tokenizer → .cache/laguna-s
# Override quant folder: `just fetch-laguna QUANT=UD-Q4_K_XL`
# RAM: S UD-Q4_K_M ≈73 GB packed — needs ≫64 GB host RAM (mmap + KV + OS).
# On ≤64 GB machines prefer `just fetch-laguna-xs` (~20 GB Q4_K_M).
fetch-laguna QUANT="UD-Q4_K_M":
    #!/usr/bin/env bash
    set -euo pipefail
    dest=".cache/laguna-s"
    mkdir -p "$dest"
    echo ">> note: Laguna-S {{QUANT}} is large (~50–75+ GB depending on quant); ≤64 GB hosts should use \`just fetch-laguna-xs\`"
    hf download unsloth/Laguna-S-2.1-GGUF --include "{{QUANT}}/*" --local-dir "$dest"
    hf download poolside/Laguna-S-2.1 \
        config.json tokenizer.json tokenizer_config.json \
        --local-dir "$dest"
    # Optional chat template sidecars (name varies by revision).
    hf download poolside/Laguna-S-2.1 --include "chat_template*" --include "*.jinja" \
        --local-dir "$dest" 2>/dev/null || true
    shard=$(find "$dest/{{QUANT}}" -name '*-00001-of-*.gguf' -type f 2>/dev/null | head -n1 || true)
    if [[ -z "$shard" ]]; then
        shard=$(find "$dest/{{QUANT}}" -name '*.gguf' -type f 2>/dev/null | sort | head -n1 || true)
    fi
    echo ">> Laguna-S ready under $dest"
    if [[ -n "$shard" ]]; then
        echo ">> first shard: $shard"
        echo ">> sniff:  just laguna -- --weights $dest --prefer Q4_K_M"
        echo ">> generate: just features=macos-gpu laguna -- --weights $dest --prefer Q4_K_M --packed-load --device metal --tokenizer-dir $dest --prompt \"Say hello\" --max-tokens 8"
    fi

fetch-laguna-s QUANT="UD-Q4_K_M":
    just fetch-laguna QUANT={{QUANT}}

# Optional XS single-file GGUF + tokenizer (lighter bring-up; docs historically used .cache/laguna-xs).
fetch-laguna-xs QUANT="Q4_K_M":
    #!/usr/bin/env bash
    set -euo pipefail
    dest=".cache/laguna-xs"
    mkdir -p "$dest"
    hf download poolside/Laguna-XS-2.1-GGUF --include "*{{QUANT}}*" --local-dir "$dest"
    hf download poolside/Laguna-XS-2.1 \
        config.json tokenizer.json tokenizer_config.json \
        --local-dir "$dest"
    hf download poolside/Laguna-XS-2.1 --include "chat_template*" --include "*.jinja" \
        --local-dir "$dest" 2>/dev/null || true
    gguf=$(find "$dest" -maxdepth 1 -name '*.gguf' -type f | sort | head -n1 || true)
    echo ">> Laguna-XS ready under $dest${gguf:+ ($gguf)}"

# poolside Laguna MoE — packed GGUF generate (KV cache); Metal: `just features=macos-gpu laguna -- … --device metal`
laguna *ARGS:
    just run-bin rlx-laguna rlx-laguna {{ARGS}}

test-laguna *ARGS:
    cargo test -p rlx-laguna {{profile}} {{ARGS}}

laguna-probe-gguf *ARGS:
    cargo run -p rlx-laguna --features hf-probe {{profile}} -- --probe-gguf-remote {{ARGS}}

# OpenAI-compatible HTTP (`--serve`); greedy decode. Prefer central multi-model:
#   just features=macos-gpu,laguna openai-serve -- \
#     --engine laguna --weights .cache/laguna-s --prefer Q4_K_M --tokenizer-dir .cache/laguna-s --device metal
# Example (single-model convenience):
#   just features=macos-gpu laguna-serve -- \
#     --weights .cache/laguna-s --prefer Q4_K_M \
#     --tokenizer-dir .cache/laguna-s --device metal --host 127.0.0.1 --port 8080
laguna-serve *ARGS:
    cargo run -p rlx-laguna --bin rlx-laguna {{profile}} {{feature_args}} --features serve -- --serve {{ARGS}}

# Central OpenAI server (multi-model RegistryBackend). Example:
#   just features=macos-gpu,laguna openai-serve -- \
#     --engine laguna --weights .cache/laguna-s --prefer Q4_K_M \
#     --tokenizer-dir .cache/laguna-s --device metal --model-id laguna
openai-serve *ARGS:
    cargo run -p rlx-openai --bin rlx-openai {{profile}} {{feature_args}} -- {{ARGS}}

# Packed DequantMatMul backend speed + parity (CPU / Metal / MLX / …).
laguna-backend-bench *ARGS:
    cargo run -p rlx-laguna --example backend_bench --features macos-gpu {{profile}} -- {{ARGS}}

minicpm5-chat MESSAGE *ARGS:
    RLX_MODELS_ROOT={{justfile_directory()}} python3 crates/rlx-models/examples/minicpm5_chat.py "{{MESSAGE}}" {{ARGS}}

# Build release binary once, then chat (avoids cargo startup each message).
minicpm5-chat-fast MESSAGE *ARGS:
    cargo build -p rlx-minicpm5 --features tokenizer,mlx,metal --release
    just minicpm5-chat "{{MESSAGE}}" {{ARGS}}

test-minicpm5-backends *ARGS:
    cargo test -p rlx-models --test minicpm5_backend_parity {{profile}} {{feature_args}} {{ARGS}}

test-nanbeige-backends *ARGS:
    cargo test -p rlx-models --test nanbeige_backend_parity --features nanbeige,llama32 {{profile}} {{feature_args}} {{ARGS}}

test-nanbeige-backends-all *ARGS:
    just features=all-backends test-nanbeige-backends {{ARGS}}

nanbeige-backend-matrix *ARGS:
    cargo run -p rlx-nanbeige --example backend_matrix --features all-backends --release -- {{ARGS}}

# Synth (default) or real weights: `just bench-nanbeige-backends -- --weights /tmp/rlx-weights/Nanbeige4.2-3B`
bench-nanbeige-backends *ARGS:
    cargo run -p rlx-nanbeige --example backend_bench {{profile}} {{feature_args}} -- {{ARGS}}

bench-nanbeige-backends-all *ARGS:
    just features=all-backends bench-nanbeige-backends {{ARGS}}

test-tinyllama-backends *ARGS:
    cargo test -p rlx-models --test tinyllama_backend_parity --features tinyllama,llama32 {{profile}} {{feature_args}} {{ARGS}}

test-hy-mt-backends *ARGS:
    cargo test -p rlx-models --test hy_mt_backend_parity --features hy-mt,qwen3 {{profile}} {{feature_args}} {{ARGS}}

test-hy-mt-backends-all *ARGS:
    just features=all-backends test-hy-mt-backends {{ARGS}}

test-moonshine-backends *ARGS:
    cargo test -p rlx-models --test moonshine_backend_parity --features moonshine {{profile}} {{feature_args}} {{ARGS}}

test-moonshine-backends-all *ARGS:
    just features=all-backends test-moonshine-backends {{ARGS}}

test-nllb-backends *ARGS:
    cargo test -p rlx-models --test nllb_backend_parity --features nllb {{profile}} {{feature_args}} {{ARGS}}

test-nllb-backends-all *ARGS:
    just features=all-backends test-nllb-backends {{ARGS}}

# facebook/nllb-200-distilled-600M (pytorch_model.bin, 2.5 GB — read in place, no conversion)
# ── Handwritten text recognition: PyLaia / Kraken / TrOCR (lines), DAN (pages) ──
# `just fetch-pylaia rimes` — any Teklia/pylaia-<NAME> release (rimes = French, iam = English, …).
fetch-pylaia NAME="rimes":
    hf download Teklia/pylaia-{{NAME}} model weights.ckpt syms.txt tokens.txt lexicon.txt --local-dir weights/ocr/pylaia-{{NAME}}

# `just pylaia -- --weights weights/ocr/pylaia-rimes --image line.jpg` (lines at the model height, 128 px)
[positional-arguments]
pylaia *ARGS:
    cargo run -p rlx-pylaia --release {{feature_args}} "$@"

# Parity vs a plain-torch transcription of PyLaia's LaiaCRNN (input, logits, text).
test-pylaia-parity IMAGE DEVICE="cpu" NAME="rimes":
    #!/usr/bin/env bash
    set -euo pipefail
    dir="weights/ocr/pylaia-{{NAME}}"
    [ -f "$dir/weights.ckpt" ] || just fetch-pylaia {{NAME}}
    ref="/tmp/pylaia-ref-$(basename {{IMAGE}})"
    "${REF_PY:-python3}" -I scripts/pylaia_reference.py --model "$dir" --image {{IMAGE}} --out "$ref"
    cargo run -p rlx-pylaia --release {{feature_args}} --example parity -- "$dir" "$ref" {{DEVICE}}

# CATMuS Medieval (Old/Middle French, Latin, …) from Zenodo 10.5281/zenodo.12743230.
fetch-kraken-catmus:
    mkdir -p weights/ocr/kraken-catmus-medieval
    curl -fL -o weights/ocr/kraken-catmus-medieval/catmus-medieval.mlmodel https://zenodo.org/api/records/12743230/files/catmus-medieval.mlmodel/content

# `just kraken -- --model weights/ocr/kraken-catmus-medieval/catmus-medieval.mlmodel --image line.png`
[positional-arguments]
kraken *ARGS:
    cargo run -p rlx-kraken --release {{feature_args}} "$@"

# Parity vs Kraken itself (`.venv-kraken`: `uv pip install kraken==7.1.1`): input, logits, text.
test-kraken-parity IMAGE DEVICE="cpu" MODEL="weights/ocr/kraken-catmus-medieval/catmus-medieval.mlmodel":
    #!/usr/bin/env bash
    set -euo pipefail
    [ -f {{MODEL}} ] || just fetch-kraken-catmus
    ref="/tmp/kraken-ref-$(basename {{IMAGE}})"
    "${REF_PY:-.venv-kraken/bin/python}" scripts/kraken_reference.py --model {{MODEL}} --image {{IMAGE}} --out "$ref"
    cargo run -p rlx-kraken --release {{feature_args}} --example parity -- {{MODEL}} "$ref" {{DEVICE}}

# `just fetch-trocr small` — microsoft/trocr-{small,base,large}-handwritten (≈250 MB / 1.3 GB / 2.2 GB).
fetch-trocr SIZE="small":
    hf download microsoft/trocr-{{SIZE}}-handwritten --local-dir weights/ocr/trocr-{{SIZE}}-handwritten --exclude "*.msgpack" "*.h5"

# `just trocr -- --weights weights/ocr/trocr-small-handwritten --image line.jpg`
[positional-arguments]
trocr *ARGS:
    cargo run -p rlx-trocr --release {{feature_args}} "$@"

# Parity vs transformers (`.venv-trocr`): pixels, encoder, teacher-forced logits, greedy ids, text.
test-trocr-parity IMAGE DEVICE="cpu" SIZE="small":
    #!/usr/bin/env bash
    set -euo pipefail
    dir="weights/ocr/trocr-{{SIZE}}-handwritten"
    [ -f "$dir/config.json" ] || just fetch-trocr {{SIZE}}
    ref="/tmp/trocr-{{SIZE}}-ref-$(basename {{IMAGE}})"
    "${REF_PY:-.venv-trocr/bin/python}" scripts/trocr_reference.py --model "$dir" --image {{IMAGE}} --out "$ref"
    cargo run -p rlx-trocr --release {{feature_args}} --example parity -- "$dir" "$ref" {{DEVICE}}

# DAN page checkpoints from Zenodo 7244382 (`rimes` = French letters, `read` = German).
fetch-dan NAME="rimes":
    mkdir -p weights/ocr/dan-{{NAME}}
    curl -fL -o weights/ocr/dan-{{NAME}}/dan_{{NAME}}_page.pt https://zenodo.org/api/records/7244382/files/dan_{{NAME}}_page.pt/content

# `just dan -- --weights weights/ocr/dan-rimes/dan_rimes_page.pt --image page.png` (150 dpi pages)
[positional-arguments]
dan *ARGS:
    cargo run -p rlx-dan --release {{feature_args}} "$@"

# Parity vs a plain-torch transcription of DAN's encoder + decoder loop: features, logits, ids, text.
test-dan-parity IMAGE DEVICE="cpu" NAME="rimes":
    #!/usr/bin/env bash
    set -euo pipefail
    ck="weights/ocr/dan-{{NAME}}/dan_{{NAME}}_page.pt"
    [ -f "$ck" ] || just fetch-dan {{NAME}}
    ref="/tmp/dan-ref-$(basename {{IMAGE}})"
    "${REF_PY:-python3}" -I scripts/dan_reference.py --model "$ck" --image {{IMAGE}} --out "$ref"
    cargo run -p rlx-dan --release {{feature_args}} --example parity -- "$ck" "$ref" {{DEVICE}}

# Unit + synthetic tests of the four HTR crates (no weights needed).
test-htr:
    cargo test -p rlx-pylaia -p rlx-kraken -p rlx-trocr -p rlx-dan

fetch-nllb:
    hf download facebook/nllb-200-distilled-600M config.json generation_config.json tokenizer.json pytorch_model.bin --local-dir weights/mt/nllb-200-distilled-600M

# `just nllb -- --weights weights/mt/nllb-200-distilled-600M --text "…" --src eng_Latn --tgt fra_Latn [--beams 4]`
[positional-arguments]
nllb *ARGS:
    cargo run -p rlx-nllb --release {{feature_args}} "$@"

# Parity vs HF transformers on the real checkpoint (encoder, KV-cached decoder, greedy + beam-4 ids).
test-nllb-parity DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    dir="$PWD/weights/mt/nllb-200-distilled-600M"
    [ -f "$dir/pytorch_model.bin" ] || just fetch-nllb
    ref="/tmp/nllb.ref.json"
    [ -f "$ref" ] || "${REF_PY:-python3}" scripts/nllb_reference.py "$dir" "$ref"
    RLX_TEST_DEVICE={{DEVICE}} RLX_NLLB_DIR="$dir" RLX_NLLB_REF="$ref" \
        cargo test -p rlx-nllb --release {{feature_args}} --test hf_parity_live -- --nocapture

# Load / first / warm timings and phys_footprint: `just bench-nllb [cpu|metal|mlx] [BEAMS]`
bench-nllb DEVICE="cpu" BEAMS="1":
    cargo run -p rlx-nllb --release {{feature_args}} --example translate_bench -- weights/mt/nllb-200-distilled-600M {{DEVICE}} {{BEAMS}}

test-tinyllama-backends-all *ARGS:
    just features=all-backends test-tinyllama-backends {{ARGS}}

test-tinyllama-gguf-backends *ARGS:
    RLX_TINYLLAMA_GGUF_DIR={{real_weights_dir}}/TinyLlama-1.1B-GGUF \
        cargo test -p rlx-models --test tinyllama_backend_gguf_check --features all-backends,tinyllama,llama32 {{profile}} {{feature_args}} {{ARGS}}

# Synthetic graph: CPU vs Metal/MLX/CUDA/WGPU/…
test-minicpm5-backends-all *ARGS:
    just features=all-backends test-minicpm5-backends {{ARGS}}

# Real GGUF Q4_K_M packed prefill on each backend.
test-minicpm5-gguf-backends *ARGS:
    RLX_MINICPM5_GGUF_DIR={{real_weights_dir}}/MiniCPM5-1B-GGUF \
        cargo test -p rlx-models --test minicpm5_backend_gguf_check {{profile}} {{feature_args}} {{ARGS}}

test-minicpm5-gguf-quants *ARGS:
    RLX_MINICPM5_GGUF_DIR={{real_weights_dir}}/MiniCPM5-1B-GGUF \
        cargo test -p rlx-models --test minicpm5_quant_matrix {{profile}} {{feature_args}} minicpm5_quant_matrix -- --nocapture {{ARGS}}

fetch-minicpm5-gguf QUANT="Q4_K_M":
    MINICPM5_MODEL_DIR={{real_weights_dir}}/MiniCPM5-1B-GGUF \
    RLX_MINICPM5_GGUF_DIR={{real_weights_dir}}/MiniCPM5-1B-GGUF \
        cargo run -p rlx-models --example minicpm5_gguf_download --features hf-download --release -- {{QUANT}}

fetch-minicpm5-gguf-all:
    just fetch-minicpm5-gguf all

test-minicpm5-parity *ARGS:
    cargo test -p rlx-models --test minicpm5_parity --features parity-pytorch --release {{ARGS}}

bench-minicpm5 *ARGS:
    cargo bench -p rlx-models --bench minicpm5_inference {{ARGS}}

bench-minicpm5-all-backends *ARGS:
    cargo bench -p rlx-models --bench minicpm5_inference --features all-backends {{ARGS}}
    cargo test -p rlx-models --test minicpm5_bench_report --features all-backends --release minicpm5_bench_report -- --nocapture {{ARGS}}

# Real MiniCPM5-1B prefill + decode (needs `just fetch-minicpm5`).
bench-minicpm5-real *ARGS:
    RLX_MINICPM5_WEIGHTS={{real_weights_dir}}/MiniCPM5-1B/model-00000-of-00001.safetensors \
    MINICPM5_MODEL_DIR={{real_weights_dir}}/MiniCPM5-1B \
        cargo run -p rlx-models --example minicpm5_forward_bench --features "metal,mlx,cuda,rocm,gpu,vulkan" --release -- {{ARGS}}

# Real 1B weights on every RLX backend available on this machine.
bench-minicpm5-real-all-backends *ARGS:
    just bench-minicpm5-real --all-backends {{ARGS}}

gemma *ARGS:
    just run-bin rlx-gemma rlx-gemma {{ARGS}}

# Gemma 4 synthetic e2e bench (sequential — safe for GPU).
gemma4-bench *ARGS:
    cargo test -p rlx-gemma --release --features macos-gpu \
        --test gemma4_e2e_bench bench_e2e_all_backends -- --nocapture --test-threads=1 {{ARGS}}

gemma4-bench-metal *ARGS:
    cargo test -p rlx-gemma --release --features macos-gpu \
        --test gemma4_e2e_bench bench_synthetic_metal -- --nocapture --test-threads=1 {{ARGS}}

# Fast Metal smoke (~short_chat + image_caption only).
gemma4-bench-lite *ARGS:
    RLX_GEMMA4_BENCH_LITE=1 just gemma4-bench-metal {{ARGS}}

# Real Gemma 4 12B weights (needs RLX_GEMMA4_FIXTURE with HF download).
gemma4-bench-real *ARGS:
    RLX_GEMMA4_FIXTURE={{env_var_or_default('RLX_GEMMA4_FIXTURE', '/Users/Shared/rlx-models/.cache/gemma4-12B-it')}} \
    cargo test -p rlx-gemma --release --features macos-gpu \
        --test gemma4_e2e_bench bench_real_weights -- --nocapture --test-threads=1 {{ARGS}}

# Download google/gemma-4-12B-it into .cache/gemma4-12B-it (≈24 GB).
fetch-gemma4-12b-it:
    mkdir -p .cache/gemma4-12B-it
    hf download google/gemma-4-12B-it config.json tokenizer.json tokenizer_config.json model.safetensors \
        --local-dir .cache/gemma4-12B-it

# Q4_K_M GGUF for 64 GB hosts (≈7 GB; packed inference).
fetch-gemma4-12b-it-gguf:
    mkdir -p .cache/gemma4-12B-it
    hf download unsloth/gemma-4-12B-it-GGUF gemma-4-12b-it-Q4_K_M.gguf \
        --local-dir .cache/gemma4-12B-it
    test -f .cache/gemma4-12B-it/config.json || \
        hf download google/gemma-4-12B-it config.json tokenizer.json tokenizer_config.json \
            --local-dir .cache/gemma4-12B-it

# Download Gemma 4 12B GGUF quants for sweep (env RLX_GEMMA4_QUANTS=Q4_K_M,Q5_K_M,...).
fetch-gemma4-quants:
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p .cache/gemma4-12B-it
    quants="${RLX_GEMMA4_QUANTS:-Q3_K_S,Q3_K_M,Q4_0,Q4_1,Q4_K_S,Q4_K_M,Q5_K_S,Q5_K_M,Q6_K,Q8_0}"
    IFS=',' read -ra qs <<< "$quants"
    for q in "${qs[@]}"; do
        q="$(echo "$q" | tr -d ' ')"
        hf download unsloth/gemma-4-12B-it-GGUF "gemma-4-12b-it-${q}.gguf" \
            --local-dir .cache/gemma4-12B-it
    done
    test -f .cache/gemma4-12B-it/config.json || \
        hf download google/gemma-4-12B-it config.json tokenizer.json tokenizer_config.json \
            --local-dir .cache/gemma4-12B-it

# Gemma 4 12B Coder GGUF (Composer 2.5 × Fable 5; ~7 GB Q4_K_M packed).
fetch-gemma4-12b-coder-gguf:
    mkdir -p .cache/gemma4-12b-coder
    hf download yuxinlu1/gemma-4-12B-coder-fable5-composer2.5-v1-GGUF gemma4-coding-Q4_K_M.gguf \
        --local-dir .cache/gemma4-12b-coder
    test -f .cache/gemma4-12b-coder/tokenizer.json || \
        hf download yuxinlu1/gemma-4-12B-coder-fable5-composer2.5-v1 \
            config.json tokenizer.json tokenizer_config.json chat_template.jinja \
            --local-dir .cache/gemma4-12b-coder

# All coder quants (env RLX_GEMMA4_CODER_QUANTS=Q2_K,Q3_K_M,...).
fetch-gemma4-12b-coder-quants:
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p .cache/gemma4-12b-coder
    quants="${RLX_GEMMA4_CODER_QUANTS:-Q2_K,Q3_K_M,Q4_K_M,Q6_K,Q8_0}"
    IFS=',' read -ra qs <<< "$quants"
    for q in "${qs[@]}"; do
        q="$(echo "$q" | tr -d ' ')"
        hf download yuxinlu1/gemma-4-12B-coder-fable5-composer2.5-v1-GGUF "gemma4-coding-${q}.gguf" \
            --local-dir .cache/gemma4-12b-coder
    done
    test -f .cache/gemma4-12b-coder/tokenizer.json || \
        hf download yuxinlu1/gemma-4-12B-coder-fable5-composer2.5-v1 \
            config.json tokenizer.json tokenizer_config.json chat_template.jinja \
            --local-dir .cache/gemma4-12b-coder

# Packed Q4_K_M coding demo (thinking chat template; temp 1.0 / top-p 0.95 per model card).
gemma4-coder-demo *ARGS:
    just gemma -- --weights .cache/gemma4-12b-coder/gemma4-coding-Q4_K_M.gguf \
        --device auto --packed --max-seq 2048 --max-tokens 128 \
        --temperature 1.0 --top-p 0.95 \
        --prompt "Write a Python function that checks whether a string is a palindrome." {{ARGS}}

test-gemma4-coder *ARGS:
    RLX_GEMMA4_CODER_FIXTURE={{env_var_or_default('RLX_GEMMA4_CODER_FIXTURE', justfile_directory() + '/.cache/gemma4-12b-coder')}} \
    cargo test -p rlx-gemma --release --features macos-gpu \
        --test gemma4_coder_gguf -- --nocapture --test-threads=1 {{ARGS}}

# Recursive llama.cpp checkout (submodules) for local parity / vendor builds.
fetch-llama-cpp:
    #!/usr/bin/env bash
    set -euo pipefail
    dir="{{justfile_directory()}}/.cache/llama.cpp"
    if [[ -d "$dir/.git" ]]; then
        git -C "$dir" pull --ff-only
        git -C "$dir" submodule update --init --recursive
    else
        git clone --recursive --depth 1 https://github.com/ggml-org/llama.cpp.git "$dir"
    fi
    echo "llama.cpp ready at $dir"

# Gemma 4 12B Coder logits parity vs llama.cpp — run steps separately (lower peak RAM).
gemma4-coder-parity-llama *ARGS:
    just fetch-llama-cpp
    cargo run -p rlx-gemma --release --features "tokenizer parity-llama" \
        --example parity_check -- \
        {{justfile_directory()}}/.cache/gemma4-12b-coder/gemma4-coding-Q4_K_M.gguf llama {{ARGS}}

gemma4-coder-parity-rlx *ARGS:
    cargo run -p rlx-gemma --release --features "tokenizer macos-gpu" \
        --example parity_check -- \
        {{justfile_directory()}}/.cache/gemma4-12b-coder/gemma4-coding-Q4_K_M.gguf rlx {{ARGS}}

gemma4-coder-parity *ARGS:
    just gemma4-coder-parity-llama {{ARGS}}
    just gemma4-coder-parity-rlx {{ARGS}}

# Speed + precision sweep across local Gemma 4 GGUF quants (Metal).
test-gemma4-quant-sweep *ARGS:
    cargo test -p rlx-gemma --release --features macos-gpu \
        --test gemma4_gguf_quant_sweep bench_all_quants -- --nocapture --test-threads=1 {{ARGS}}

# Isolated Metal step_cached throughput (hidden=1024, bucketed decode).
gemma4-decode-bench-metal *ARGS:
    cargo test -p rlx-gemma --release --features macos-gpu \
        --test gemma4_decode_throughput bench_step_cached_metal_1024 -- --nocapture {{ARGS}}

dinov2 *ARGS:
    just run-bin rlx-dinov2 rlx-dinov2 {{ARGS}}

hoct *ARGS:
    just run-bin rlx-hoct rlx-hoct {{ARGS}}

fetch-hoct:
    #!/usr/bin/env bash
    set -euo pipefail
    CACHE="${HOCT_CACHE_DIR:-.cache/hoct}"
    mkdir -p "$CACHE"
    PT="$CACHE/general_v0.pt"
    ST="$CACHE/general_v0.safetensors"
    if [[ ! -s "$PT" ]]; then
      curl -fsSL -o "$PT" \
        "https://github.com/royerlab/hoct/releases/download/weights-v0/general_v0.pt"
    fi
    if [[ ! -s "$ST" ]]; then
      python3 crates/rlx-hoct/scripts/export_jit_safetensors.py "$PT" -o "$ST"
    fi
    echo "HOCT weights: $ST"

test-hoct-parity:
    #!/usr/bin/env bash
    set -euo pipefail
    just fetch-hoct
    export HOCT_WEIGHTS="${HOCT_CACHE_DIR:-.cache/hoct}/general_v0.safetensors"
    # Refresh JIT reference dumps when Torch is available (optional).
    if [[ -f "${HOCT_CACHE_DIR:-.cache/hoct}/general_v0.pt" ]] && python3 -c "import torch" 2>/dev/null; then
      python3 crates/rlx-hoct/scripts/dump_jit_reference.py \
        --pt "${HOCT_CACHE_DIR:-.cache/hoct}/general_v0.pt" \
        --out-prefix /tmp/hoct_ref_logits || true
    fi
    python3 crates/rlx-hoct/scripts/dump_pipeline_fixtures.py || true
    cargo test -p rlx-hoct --release -- --nocapture

test-hoct-backends *ARGS:
    cargo test -p rlx-hoct --test backend_parity --features all-backends --release -- --nocapture {{ARGS}}

vjepa2 *ARGS:
    just run-bin rlx-vjepa2 rlx-vjepa2 {{ARGS}}

wav2vec2 *ARGS:
    just run-bin rlx-wav2vec2-bert rlx-wav2vec2-bert {{ARGS}}

whisper *ARGS:
    just run-bin rlx-whisper rlx-whisper {{ARGS}}

# NVIDIA Conformer-CTC small (EncDecCTC / .nemo) — https://huggingface.co/nvidia/stt_en_conformer_ctc_small
fetch-conformer-ctc:
    mkdir -p .cache/conformer-ctc
    test -s .cache/conformer-ctc/stt_en_conformer_ctc_small.nemo || \
        hf download nvidia/stt_en_conformer_ctc_small --local-dir .cache/conformer-ctc

conformer-ctc *ARGS:
    just run-bin rlx-conformer-ctc rlx-conformer-ctc {{ARGS}}

test-conformer-ctc *ARGS:
    cargo test -p rlx-conformer-ctc --release {{ARGS}}

# Cross-backend Conformer-CTC transcription (skips unavailable devices).
test-conformer-ctc-backends *ARGS:
    cargo run -p rlx-conformer-ctc --release --example backend_matrix --features all-backends {{ARGS}}

# int8 Conformer-CTC for MCUs (no_std, rlx-conformer-ctc-core): export the .nemo to an .rcc blob.
export-conformer-ctc-mcu:
    mkdir -p .cache/conformer-ctc-mcu
    cargo run -p rlx-conformer-ctc --release -- export-mcu --nemo .cache/conformer-ctc/stt_en_conformer_ctc_small.nemo --out .cache/conformer-ctc-mcu/small-int8.rcc

# Run the int8 MCU pipeline on the host and compare with the f32 model.
conformer-ctc-mcu WAV="assets/harness/jfk_16k.wav":
    cargo run -p rlx-conformer-ctc --release -- transcribe-mcu --rcc .cache/conformer-ctc-mcu/small-int8.rcc --wav {{WAV}} --nemo .cache/conformer-ctc/stt_en_conformer_ctc_small.nemo

# WER of int8 vs f32 over a list (lines: <file.wav>\t<lowercase transcript>).
bench-conformer-ctc-mcu-wer LIST:
    cargo run -p rlx-conformer-ctc --release --example mcu_wer -- --nemo .cache/conformer-ctc/stt_en_conformer_ctc_small.nemo --rcc .cache/conformer-ctc-mcu/small-int8.rcc --list {{LIST}}

# Bare-metal firmware on QEMU rv32imafc (ESP32-P4 ISA): bit-identical check + instruction count.
conformer-ctc-mcu-qemu:
    cd crates/rlx-conformer-ctc-mcu && cargo build --release
    qemu-system-riscv32 -machine virt -m 64M -bios none -nographic -plugin crates/rlx-ten-vad-mcu/libinsn.dylib \
        -kernel crates/rlx-conformer-ctc-mcu/target/riscv32imafc-unknown-none-elf/release/conformer-ctc-mcu

# Moonshine streaming tiny for MCUs (rlx-moonshine-core): export .rms and compare with f32 on a clip.
moonshine-mcu-check WAV="assets/harness/jfk_16k.wav" *ARGS:
    mkdir -p .cache/moonshine-mcu
    cargo run -p rlx-moonshine-streaming --release --example mcu_check -- --weights weights/asr/moonshine-streaming-tiny --wav {{WAV}} --out .cache/moonshine-mcu/tiny.rms {{ARGS}}

# WER of the MCU .rms against f32 over a list (lines: <file.wav>\t<transcript>).
bench-moonshine-mcu-wer LIST:
    cargo run -p rlx-moonshine-streaming --release --example mcu_wer -- --weights weights/asr/moonshine-streaming-tiny --rms .cache/moonshine-mcu/tiny.rms --list {{LIST}}

# Moonshine firmware on QEMU rv32imafc (ESP32-P4 ISA): bit-identity + instruction count.
moonshine-mcu-qemu:
    cd crates/rlx-moonshine-mcu && cargo build --release
    qemu-system-riscv32 -machine virt -m 128M -bios none -nographic -plugin crates/rlx-ten-vad-mcu/libinsn.dylib \
        -kernel crates/rlx-moonshine-mcu/target/riscv32imafc-unknown-none-elf/release/moonshine-mcu

# Citrinet-256 for MCUs (rlx-citrinet-core): export .rct and compare int8 with the f32 reference.
citrinet-mcu-check WAV="assets/harness/jfk_16k.wav" *ARGS:
    mkdir -p .cache/citrinet-mcu
    cargo run -p rlx-citrinet --release --example mcu_check -- --nemo .cache/citrinet/stt_en_citrinet_256_ls.nemo --wav {{WAV}} --out .cache/citrinet-mcu/c256-int8.rct {{ARGS}}

# Citrinet firmware on QEMU rv32imafc: bit-identity + instruction count.
citrinet-mcu-qemu:
    cd crates/rlx-citrinet-mcu && cargo build --release
    qemu-system-riscv32 -machine virt -m 64M -bios none -nographic -plugin crates/rlx-ten-vad-mcu/libinsn.dylib \
        -kernel crates/rlx-citrinet-mcu/target/riscv32imafc-unknown-none-elf/release/citrinet-mcu

# Writes .cache/citrinet-mcu/splitN/stage<i>ofN.rct; `--cuts 0,7,23` sets the boundaries by hand.
# Citrinet as STAGES balanced pipeline stages: plan + check the chained stages give the whole model's bits.
citrinet-mcu-split STAGES="2" *ARGS:
    cargo run -p rlx-citrinet --release --example mcu_split -- \
        --nemo .cache/citrinet/stt_en_citrinet_256_ls.nemo --stages {{STAGES}} \
        --out-dir .cache/citrinet-mcu/split{{STAGES}} {{ARGS}}

# QEMU MPS2 AN505; model in external flash, scratch in 768 KB RAM, long audio cut at pauses. Regenerate
# crates/rlx-citrinet-nrf54h/data with `--example mcu_vectors -- ... --f32s 180224 --i8s 4096`.
# Citrinet on the nRF54H20 app core (Cortex-M33 + DSP): bit-identity + instruction count.
citrinet-nrf54h-qemu *ARGS:
    cd crates/rlx-citrinet-nrf54h && cargo build --release {{ARGS}}
    qemu-system-arm -machine mps2-an505 -nographic -semihosting-config enable=on,target=native \
        -plugin crates/rlx-ten-vad-mcu/libinsn.dylib \
        -kernel crates/rlx-citrinet-nrf54h/target/thumbv8m.main-none-eabihf/release/citrinet-nrf54h

# Citrinet across STAGES simulated nRF54H20s, one QEMU per stage, chained UART to UART.
citrinet-nrf54h-pipeline STAGES="2": (citrinet-mcu-split STAGES)
    crates/rlx-citrinet-nrf54h/qemu-pipeline.sh $(for i in $(seq 0 $(({{STAGES}} - 1))); do \
        echo .cache/citrinet-mcu/split{{STAGES}}/stage${i}of{{STAGES}}.rct; done)

# Kroko-L for MCUs with NAND-paged layers (rlx-kroko-core): export .rkr (BITS 8 or 4) and run on a clip.
kroko-mcu-check WAV="assets/harness/jfk_16k.wav" BITS="4" *ARGS:
    mkdir -p .cache/kroko-mcu
    cargo run -p rlx-kroko --release --example mcu_check -- --dir .cache/kroko/en64-native --wav {{WAV}} --bits {{BITS}} --out .cache/kroko-mcu/en64-int{{BITS}}.rkr {{ARGS}}

# Compare every Kroko chunk (and the tokens) with Kroko's own encoder.onnx in onnxruntime.
kroko-mcu-onnx-reference WAV="assets/harness/jfk_16k.wav" BITS="4":
    cargo run -p rlx-kroko --release --example mcu_check -- --dir .cache/kroko/en64-native --wav {{WAV}} --bits {{BITS}} --dump /tmp/kroko-mcu-dump
    python3 scripts/kroko_onnx_reference.py .cache/kroko/en64 /tmp/kroko-mcu-dump

# Kroko firmware on QEMU rv32imafc (256 MiB): bit-identity with paged layers + instruction count.
kroko-mcu-qemu:
    cd crates/rlx-kroko-mcu && cargo build --release
    qemu-system-riscv32 -machine virt -m 256M -bios none -nographic -plugin crates/rlx-ten-vad-mcu/libinsn.dylib \
        -kernel crates/rlx-kroko-mcu/target/riscv32imafc-unknown-none-elf/release/kroko-mcu

# Fetch icefall's streaming Zipformer2 (medium, 66M, LibriSpeech; sherpa-onnx int8 export) and convert it
# for rlx-kroko (scripts/sherpa_zipformer_to_kroko.py wraps audio.cpp's converter).
fetch-zipformer-m:
    mkdir -p .cache/zipformer-m/onnx
    for f in encoder decoder joiner; do curl -sL -o .cache/zipformer-m/onnx/$f-epoch-99-avg-1-chunk-16-left-64.int8.onnx \
        https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26/resolve/main/$f-epoch-99-avg-1-chunk-16-left-64.int8.onnx; done
    curl -sL -o .cache/zipformer-m/onnx/bpe.model \
        https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26/resolve/main/bpe.model
    python3 -I scripts/sherpa_zipformer_to_kroko.py --converter ../audio.cpp/tools/community_models/convert_kroko_onnx.py \
        --encoder .cache/zipformer-m/onnx/encoder-epoch-99-avg-1-chunk-16-left-64.int8.onnx \
        --decoder .cache/zipformer-m/onnx/decoder-epoch-99-avg-1-chunk-16-left-64.int8.onnx \
        --joiner .cache/zipformer-m/onnx/joiner-epoch-99-avg-1-chunk-16-left-64.int8.onnx \
        --bpe .cache/zipformer-m/onnx/bpe.model .cache/zipformer-m/native

# The streaming medium Zipformer2 through the Kroko no_std core (320 ms chunks, fixed memory): export + JFK.
zipformer-m-check WAV="assets/harness/jfk_16k.wav" BITS="4" *ARGS:
    cargo run -p rlx-kroko --release --example mcu_check -- --dir .cache/zipformer-m/native \
        --wav {{WAV}} --bits {{BITS}} --out .cache/zipformer-m/m-int{{BITS}}.rkr {{ARGS}}

# Distillation targets for the 10M student: LibriSpeech audio → fbank → teacher encoder output on 8-chunk windows.
zipformer-distill-prep AUDIO="weights/asr/LibriSpeech/train-clean-100" HOURS="20" OUT=".cache/zipformer-distill":
    cargo run -p rlx-zipformer-distill --release --bin zipformer-distill-prep -- \
        --rkr .cache/zipformer-m/m-int8.rkr --audio {{AUDIO}} --hours {{HOURS}} --chunks 8 --out {{OUT}}
    cargo run -p rlx-zipformer-distill --release --bin zipformer-distill-prep -- \
        --contexts --teacher .cache/zipformer-m/native --data {{OUT}}

# Train the ~10M streaming Zipformer2 student with RLX (distilled from the medium model) → .cache/zipformer-s.
# Uses every local device automatically; add `--cluster` to also train with every
# `just zipformer-distill-worker` on the LAN. FEATURES = the backends to build (metal, rocm, cuda, …).
zipformer-distill-train DATA=".cache/zipformer-distill" FEATURES="metal" *ARGS:
    cargo run -p rlx-zipformer-distill --release --no-default-features --features {{FEATURES}} \
        --bin zipformer-distill-train -- \
        --teacher .cache/zipformer-m/native --data {{DATA}} --out .cache/zipformer-s {{ARGS}}

# Join a training job as a worker: finds the coordinator (`zipformer-distill-train … --cluster`)
# on the LAN and trains on this machine's devices. Needs no data or teacher.
zipformer-distill-worker FEATURES="metal" *ARGS:
    cargo run -p rlx-zipformer-distill --release --no-default-features --features {{FEATURES}} \
        --bin zipformer-distill-train -- --worker {{ARGS}}

# Student encoder inference throughput on the local devices, picked automatically (random weights, no data).
zipformer-distill-throughput FEATURES="metal" BATCH="32" *ARGS:
    cargo run -p rlx-zipformer-distill --release --no-default-features --features {{FEATURES}} \
        --example throughput -- --batch {{BATCH}} {{ARGS}}

# Check the RLX student graph against rlx-kroko-core (teacher config + weights, JFK).
zipformer-distill-graph-check *ARGS:
    cargo run -p rlx-zipformer-distill --release --example graph_check -- \
        --teacher .cache/zipformer-m/native --rkr .cache/zipformer-m/m-int8.rkr {{ARGS}}

# The same on the bare-metal rv32 firmware (needs `just zipformer-m-check` with BITS=4 first).
zipformer-m-qemu:
    cargo run -p rlx-kroko --release --example mcu_vectors -- --rkr .cache/zipformer-m/m-int4.rkr \
        --wav assets/harness/jfk_16k.wav --out .cache/zipformer-m/vectors-int4
    cd crates/rlx-kroko-mcu && RKR_MODEL=$PWD/../../.cache/zipformer-m/m-int4.rkr \
        RKR_DATA=$PWD/../../.cache/zipformer-m/vectors-int4 cargo build --release
    qemu-system-riscv32 -machine virt -m 256M -bios none -nographic -plugin crates/rlx-ten-vad-mcu/libinsn.dylib \
        -kernel crates/rlx-kroko-mcu/target/riscv32imafc-unknown-none-elf/release/kroko-mcu

# Measures radio duty, speech kept, WER vs clean ASR; `--json duty.json` feeds voice-link-energy.
# Wearable day through the low-power link: device energy gate → BLE packets → phone TEN-VAD confirm/reject → ASR.
voice-link-wearable-sim LIST="/tmp/ls-dev-clean/list.tsv" *ARGS:
    cargo run -p rlx-voice-link-host --release --example wearable_sim -- \
        --rcc .cache/conformer-ctc-mcu/small-int8.rcc --list {{LIST}} {{ARGS}}

# Average device current and battery life: streaming vs gated vs wake-on-sound mic vs on-device ASR (M33, Ethos-U55).
voice-link-energy DUTY="/tmp/duty.json" *ARGS:
    cargo run -p rlx-voice-link-host --release --example energy_model -- --duty {{DUTY}} {{ARGS}}

# Instructions per 16 ms frame on a Cortex-M4F (nRF52840 core): voice gate, ADPCM, TEN-VAD (QEMU + profile plugin).
voice-link-bench:
    cd crates/rlx-voice-link-bench && cargo build --release
    qemu-system-arm -machine mps2-an505 -nographic -semihosting-config enable=on,target=native \
        -plugin crates/rlx-citrinet-nrf54h/tools/libpcprof.dylib,out=/tmp/voice-link-bench.txt \
        -kernel crates/rlx-voice-link-bench/target/thumbv7em-none-eabihf/release/voice-link-bench
    python3 crates/rlx-citrinet-nrf54h/tools/pcprof.py \
        crates/rlx-voice-link-bench/target/thumbv7em-none-eabihf/release/voice-link-bench /tmp/voice-link-bench.txt 12

# BLE voice link (nRF52840 mic → Mac/iPhone ASR + LM): the whole chain without a radio.
voice-link-simulate WAV="assets/harness/jfk_16k.wav" *ARGS:
    cargo run -p rlx-voice-link-host --release -- simulate --rcc .cache/conformer-ctc-mcu/small-int8.rcc --wav {{WAV}} {{ARGS}}

# End-to-end demo, no hardware: simulated nRF52840 → lossy radio → phone ASR → optional LM.
voice-link-demo *ARGS:
    cargo run -p rlx-voice-link-host --release --example voice_link_demo -- {{ARGS}}

# Receive from the nRF52840 over BLE on this Mac (Enter = push-to-talk); pass --lm-url … for an LM.
voice-link-listen *ARGS:
    cargo run -p rlx-voice-link-host --release -- listen --rcc .cache/conformer-ctc-mcu/small-int8.rcc {{ARGS}}

# Flash the nRF52840 firmware over SWD (probe-rs); FEATURES=board-nano33 for the Arduino board.
voice-link-nrf-flash FEATURES="board-xiao":
    cd crates/rlx-voice-link-nrf && cargo run --release --no-default-features --features {{FEATURES}}

# Swift package binary (iOS device + simulator + macOS); IOS=0 for macOS only.
voice-link-xcframework:
    crates/rlx-voice-link-ffi/scripts/build-xcframework.sh

# Voice-link tests: protocol units, simulated radio, JFK end to end (needs the .rcc; skips without it), firmware lint.
test-voice-link:
    cargo test --release -p rlx-voice-link -p rlx-voice-link-ffi -p rlx-voice-link-host
    cd crates/rlx-voice-link-nrf && cargo clippy --release -- -D warnings

# CUDA on the remote host — set RLX_CUDA_HOST (sync trees + nemo/wav, then cpu+cuda matrix).
conformer-ctc-cuda-remote:
    bash scripts/conformer_ctc_cuda_validate.sh --remote

fetch-whisper:
    # Minimal RLX Whisper layout (safetensors + config + tokenizer).
    mkdir -p .cache/whisper-tiny
    test -s .cache/whisper-tiny/model.safetensors || \
        curl -L --create-dirs -C - -o .cache/whisper-tiny/model.safetensors \
            'https://huggingface.co/openai/whisper-tiny/resolve/main/model.safetensors'
    test -s .cache/whisper-tiny/config.json || \
        curl -L --create-dirs -C - -o .cache/whisper-tiny/config.json \
            'https://huggingface.co/openai/whisper-tiny/resolve/main/config.json'
    test -s .cache/whisper-tiny/tokenizer.json || \
        curl -L --create-dirs -C - -o .cache/whisper-tiny/tokenizer.json \
            'https://huggingface.co/openai/whisper-tiny/resolve/main/tokenizer.json'

fetch-whisper-base:
    huggingface-cli download openai/whisper-base.en --local-dir .cache/whisper-base.en

fetch-tts-validation-bundles:
    # Lightweight placeholders for crates whose full weights are not yet fetched.
    # Real Parler / MeloTTS / OpenVoice / ChatterBox / MetaVoice live under weights/tts/
    # (gitignored). Prefer the per-model `just fetch-*` / Hugging Face downloads.
    mkdir -p weights/tts/melotts weights/tts/openvoice weights/tts/parlertts weights/tts/metavoice weights/tts/chatterbox
    for d in weights/tts/melotts weights/tts/openvoice weights/tts/parlertts weights/tts/metavoice weights/tts/chatterbox; do \
        if [ ! -f "$d/manifest.json" ]; then \
            printf '{"model_id":"placeholder","note":"use real HF weights under weights/tts"}\n' > "$d/manifest.json"; \
        fi; \
    done

# JFK clip + paired reference transcript for whisper bench / backend parity.
fetch-whisper-bench:
    bash scripts/fetch_whisper_bench.sh

test-whisper-jfk *ARGS:
    just fetch-whisper fetch-whisper-bench
    cargo test -p rlx-models --test whisper_jfk_e2e --release {{ARGS}}

test-whisper-parity *ARGS:
    cargo test -p rlx-models --test whisper_parity --features whisper whisper_synthetic --release {{ARGS}}

test-whisper-backend-parity *ARGS:
    just fetch-whisper fetch-whisper-bench
    cargo test -p rlx-models --test whisper_backend_parity --features "metal,mlx,gpu" --release {{ARGS}}

test-whisper-all-backends *ARGS:
    just fetch-whisper fetch-whisper-bench
    cargo test -p rlx-models --test whisper_all_backends_e2e --features "metal,mlx,gpu" --release {{ARGS}}

test-whisper-wgpu-gpu-kv *ARGS:
    cargo test -p rlx-models --test whisper_wgpu_gpu_kv --features gpu --release {{ARGS}}

test-whisper-timestamps *ARGS:
    cargo test -p rlx-models --test whisper_segment_timestamps --release {{ARGS}}
    cargo test -p rlx-models --test whisper_word_dtw --release {{ARGS}}
    cargo test -p rlx-whisper --features timestamps --release {{ARGS}}
    cargo test -p rlx-wav2vec2-asr --release {{ARGS}}
    cargo test -p rlx-diarize --release {{ARGS}}

whisper-subtitles *ARGS:
    just fetch-whisper fetch-whisper-bench
    cargo run -p rlx-whisper --features "timestamps,word-dtw,silero-vad" --release -- \
        --weights .cache/whisper-tiny/model.safetensors \
        --config .cache/whisper-tiny/config.json \
        --tokenizer .cache/whisper-tiny/tokenizer.json \
        --wav .cache/whisper-bench/jfk_16k.wav \
        --lang en --timestamps --word-align dtw --silero-vad \
        --output-format srt {{ARGS}}

bench-whisper *ARGS:
    cargo run -p rlx-models --example whisper_bench --features "metal,mlx,macos-gpu" --release -- {{ARGS}}

bench-whisper-precision *ARGS:
    just bench-whisper --precision --all-backends {{ARGS}}

bench-whisper-all-backends *ARGS:
    just bench-whisper --all-backends {{ARGS}}

bench-whisper-subtitles *ARGS:
    just fetch-whisper fetch-whisper-bench
    cargo run -p rlx-models --example whisper_subtitles_bench --features "whisper-subtitles,metal,macos-gpu" --release -- {{ARGS}}

bench-whisper-subtitles-all-backends *ARGS:
    just fetch-whisper fetch-whisper-bench
    cargo run -p rlx-models --example whisper_subtitles_bench --features "whisper-subtitles,all-backends" --release -- --all-backends {{ARGS}}

# VAD (Earshot + Silero on assets/jfk)
test-vad *ARGS:
    cargo test -p rlx-vad --release {{ARGS}}
    cargo test -p rlx-vad --no-default-features --features earshot --release {{ARGS}}
    cargo test -p rlx-vad --no-default-features --features silero --release {{ARGS}}

test-vad-backends *ARGS:
    cargo test -p rlx-vad --test backend_quick_check --features all-backends --release {{ARGS}}

vad *ARGS:
    just run-bin rlx-vad rlx-vad {{ARGS}}

bench-vad-jfk *ARGS:
    cargo run -p rlx-vad --example jfk_bench --release -- {{ARGS}}

bench-vad-jfk-all-devices *ARGS:
    cargo run -p rlx-vad --example jfk_bench --release --features all-backends -- --devices all {{ARGS}}

# TEN-VAD (TEN Framework port; embedded weights, parity vs the shipped library)
test-ten-vad *ARGS:
    cargo test -p rlx-ten-vad --release {{ARGS}}

test-ten-vad-backends *ARGS:
    cargo test -p rlx-ten-vad --test reference_parity --features all-backends --release {{ARGS}}

ten-vad *ARGS:
    just run-bin rlx-ten-vad rlx-ten-vad {{ARGS}}

bench-ten-vad *ARGS:
    cargo run -p rlx-ten-vad --example ten_vad_bench --release -- {{ARGS}}

# DPDFNet speech enhancement: Ceva's ONNX exports, read natively (all eight, 8.7–15 MB each;
# or name some: `just fetch-dpdfnet baseline dpdfnet2_48khz_hr`)
fetch-dpdfnet +MODELS="baseline dpdfnet2 dpdfnet4 dpdfnet8 dpdfnet2_8khz dpdfnet8_8khz dpdfnet2_48khz_hr dpdfnet8_48khz_hr":
    mkdir -p weights/audio/dpdfnet
    for m in {{MODELS}}; do \
        [ -f weights/audio/dpdfnet/$m.onnx ] || curl -fL -o weights/audio/dpdfnet/$m.onnx \
            https://huggingface.co/Ceva-IP/DPDFNet/resolve/main/onnx/$m.onnx; \
    done

# `just dpdfnet enhance noisy.wav clean.wav [--device metal]`, `just dpdfnet bench`
dpdfnet *ARGS:
    just run-bin rlx-dpdfnet rlx-dpdfnet {{ARGS}}

test-dpdfnet *ARGS:
    cargo test -p rlx-dpdfnet --release {{ARGS}}

# Parity vs Ceva's exports in onnxruntime, every fetched model (fixtures from
# `scripts/dpdfnet_reference.py`: `just dpdfnet-fixtures PYTHON SPEECH16K.wav [FAST_DPDFNET]`);
# GPU: `just features=metal test-dpdfnet-parity metal`
test-dpdfnet-parity DEVICE="cpu":
    DPDFNET_DEVICE={{DEVICE}} cargo test -p rlx-dpdfnet --release {{feature_args}} --test reference_parity -- --nocapture

# Reference fixtures for every fetched model from 16 kHz noisy speech (resampled to 8 / 48 kHz
# for those models; PYTHON needs numpy, onnxruntime, scipy; FAST_DPDFNET, a fast-dpdfnet
# checkout plus `onnx`, adds the INT8 references)
dpdfnet-fixtures PYTHON SPEECH FAST_DPDFNET="":
    {{PYTHON}} scripts/dpdfnet_fixtures.py {{SPEECH}} weights/audio/dpdfnet {{ if FAST_DPDFNET != "" { "--fast-dpdfnet " + FAST_DPDFNET } else { "" } }}

bench-dpdfnet *ARGS:
    just run-bin rlx-dpdfnet rlx-dpdfnet bench {{ARGS}}

# Integer DPDFNet for MCU / FPGA: model files (`weights/audio/dpdfnet/<model>.rdpf`) and firmware vectors
dpdfnet-embedded-export *MODELS:
    cargo run -p rlx-dpdfnet --release --example embedded_export -- {{MODELS}}

# Integer DPDFNet RTL: vectors from the core, iverilog simulation (must match bit for bit), verilator lint, yosys ECP5 synthesis
dpdfnet-fpga *MODELS:
    cargo run -p rlx-dpdfnet --release --example fpga_vectors -- {{MODELS}}
    crates/rlx-dpdfnet-fpga/run.sh {{MODELS}}

# Integer DPDFNet firmware under QEMU, bit-exact against the host (TARGET: rv32 or m55; ARGS e.g. --features narrowband)
dpdfnet-mcu TARGET="rv32" *ARGS:
    cd crates/rlx-dpdfnet-mcu && cargo run --release {{ if TARGET == "m55" { "--target thumbv8m.main-none-eabihf" } else { "" } }} {{ARGS}}

# `just dpdfnet-demo [--weights weights/audio/dpdfnet/dpdfnet8.onnx] [--wav noisy.wav]`; one
# thread, as the README's speed table. Prints the model, writes input/output WAVs (f32, INT8),
# DPDFNet demo: input → output WAVs, noise/speech level change, 10 ms streaming cost, bench
dpdfnet-demo *ARGS:
    RAYON_NUM_THREADS=1 cargo run -p rlx-dpdfnet --release {{feature_args}} --example demo -- {{ARGS}}

# DPDFNet as `.rlxp` packages rlx runs alone: every fetched export, f32 and INT8
# (`<model>-f32.rlxp`, `<model>-int8.rlxp`; audio in and out at the model's rate)
export-dpdfnet-rlxp OUT="weights/audio/dpdfnet":
    cargo build -p rlx-dpdfnet --release --features export
    for f in weights/audio/dpdfnet/*.onnx; do \
        m=$(basename $f .onnx); \
        for p in f32 int8; do \
            ./target/release/rlx-dpdfnet export {{OUT}}/$m-$p.rlxp --weights $f --precision $p; \
        done; \
    done

bench-ten-vad-all-devices *ARGS:
    cargo run -p rlx-ten-vad --example ten_vad_bench --release --features all-backends -- --devices all {{ARGS}}

# --- Wake-word (openWakeWord / nanowakeword / porcupine / voxrt) ---

fetch-openwakeword:
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p .cache/openwakeword/onnx crates/rlx-openwakeword/weights
    python3 scripts/wake_export/export_openwakeword_weights.py \
      --onnx-dir .cache/openwakeword/onnx \
      --out-dir crates/rlx-openwakeword/weights

fetch-nanowakeword:
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p .cache/nanowakeword crates/rlx-nanowakeword/weights
    python3 scripts/wake_export/export_nanowakeword_weights.py \
      --out crates/rlx-nanowakeword/weights/model_lite.safetensors

openwakeword-demo *ARGS:
    just run-bin rlx-openwakeword rlx-openwakeword {{ARGS}}

nanowakeword-demo *ARGS:
    just run-bin rlx-nanowakeword rlx-nanowakeword {{ARGS}}

porcupine-demo *ARGS:
    just run-bin rlx-porcupine rlx-porcupine {{ARGS}}

voxrt-demo *ARGS:
    just run-bin rlx-voxrt rlx-voxrt {{ARGS}}

# Sweep every available RLX backend for all four engines (stub weights).
#   just features=all-backends wake-all-backends -- --wav clip.wav
wake-all-backends *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    args=({{ARGS}})
    if [[ ${#args[@]} -gt 0 && "${args[0]}" == "--" ]]; then
      args=("${args[@]:1}")
    fi
    cargo run -p rlx-openwakeword --bin rlx-openwakeword {{profile}} {{feature_args}} -- --device all "${args[@]}"
    cargo run -p rlx-nanowakeword --bin rlx-nanowakeword {{profile}} {{feature_args}} -- --device all "${args[@]}"
    cargo run -p rlx-porcupine --bin rlx-porcupine {{profile}} {{feature_args}} -- --device all "${args[@]}"
    cargo run -p rlx-voxrt --bin rlx-voxrt {{profile}} {{feature_args}} -- --device all "${args[@]}"

test-wake *ARGS:
    cargo test -p rlx-wake --release {{ARGS}}
    cargo test -p rlx-openwakeword --release {{ARGS}}
    cargo test -p rlx-nanowakeword --release {{ARGS}}
    cargo test -p rlx-porcupine --release {{ARGS}}
    cargo test -p rlx-voxrt --release {{ARGS}}

test-wake-backends *ARGS:
    cargo test -p rlx-wake --test backend_quick_check --features all-backends --release {{ARGS}}
    cargo test -p rlx-wake --test train_backends --features all-backends --release {{ARGS}}
    cargo test -p rlx-openwakeword --test backend_quick_check --features all-backends --release {{ARGS}}
    cargo test -p rlx-nanowakeword --test backend_quick_check --features all-backends --release {{ARGS}}
    cargo test -p rlx-porcupine --test backend_quick_check --features all-backends --release {{ARGS}}
    cargo test -p rlx-voxrt --test backend_quick_check --features all-backends --release {{ARGS}}
    just test-wake-parity {{ARGS}}

openwakeword-onnx-parity *ARGS:
    cargo test -p rlx-openwakeword --features onnx --test onnx_parity --release {{ARGS}}

nanowakeword-onnx-parity *ARGS:
    cargo test -p rlx-nanowakeword --features onnx --test onnx_parity --release {{ARGS}}

bench-wake *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    cargo run -p rlx-wake --example wake_bench --release --features all-backends -- {{ARGS}}
    cargo run -p rlx-openwakeword --example engines_bench --release --features all-backends -- {{ARGS}}
    cargo run -p rlx-wakeword --example compare_bench --release --features all-backends -- {{ARGS}}

test-wake-parity *ARGS:
    cargo test -p rlx-wake --test backend_parity --features all-backends --release -- --nocapture {{ARGS}}
    cargo test -p rlx-openwakeword --test backend_parity --features all-backends --release -- --nocapture {{ARGS}}
    cargo test -p rlx-nanowakeword --test backend_parity --features all-backends --release -- --nocapture {{ARGS}}
    cargo test -p rlx-porcupine --test backend_parity --features all-backends --release -- --nocapture {{ARGS}}
    cargo test -p rlx-voxrt --test backend_parity --features all-backends --release -- --nocapture {{ARGS}}

# Train custom wake words in RLX only (no PyTorch / upstream trainers).
# Pass backends via features=, e.g. `just features=all-backends wake-train-cnn -- --device all …`
wake-train-synth *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    args=({{ARGS}})
    if [[ ${#args[@]} -gt 0 && "${args[0]}" == "--" ]]; then args=("${args[@]:1}"); fi
    cargo run -p rlx-wake --bin rlx-wake-train {{profile}} {{feature_args}} -- synth "${args[@]}"

wake-train-cnn *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    args=({{ARGS}})
    if [[ ${#args[@]} -gt 0 && "${args[0]}" == "--" ]]; then args=("${args[@]:1}"); fi
    cargo run -p rlx-wake --bin rlx-wake-train {{profile}} {{feature_args}} -- cnn "${args[@]}"

wake-train-mlp *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    args=({{ARGS}})
    if [[ ${#args[@]} -gt 0 && "${args[0]}" == "--" ]]; then args=("${args[@]:1}"); fi
    cargo run -p rlx-wake --bin rlx-wake-train {{profile}} {{feature_args}} -- mlp "${args[@]}"

wake-train-phrase *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    args=({{ARGS}})
    if [[ ${#args[@]} -gt 0 && "${args[0]}" == "--" ]]; then args=("${args[@]:1}"); fi
    cargo run -p rlx-openwakeword --bin rlx-openwakeword-train {{profile}} {{feature_args}} -- "${args[@]}"

test-wake-train *ARGS:
    cargo test -p rlx-wake --test train_quick --release {{ARGS}}
    cargo test -p rlx-wake --test train_backends --features all-backends --release {{ARGS}}

# CUDA on the remote host — set RLX_CUDA_HOST (sync trees, then cpu+cuda wake matrix).
wake-cuda-remote:
    bash scripts/wake_cuda_validate.sh --remote

# --- First-party wakeword product (event API, multi-phrase, VAD gate) ---

wakeword-demo *ARGS:
    just run-bin rlx-wakeword rlx-wakeword {{ARGS}}

wakeword-train *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    args=({{ARGS}})
    if [[ ${#args[@]} -gt 0 && "${args[0]}" == "--" ]]; then args=("${args[@]:1}"); fi
    cargo run -p rlx-wakeword --bin rlx-wakeword-train {{profile}} {{feature_args}} -- "${args[@]}"

# Scale bench: N=2..10 phrase heads (latency / size / RAM table)
wakeword-multi-bench *ARGS:
    cargo run -p rlx-wakeword --example multi_phrase_bench --release -- {{ARGS}}

# WASM (wasm-bindgen → Node): smoke + multi-phrase f32/ternary table
wakeword-wasm-bench *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    wasm-pack build crates/rlx-wakeword-wasm --target nodejs --release --out-dir pkg
    node crates/rlx-wakeword-wasm/run_bench.mjs {{ARGS}}

# Browser / Web Worker package (ES module, no window/DOM required)
wakeword-wasm-web:
    wasm-pack build crates/rlx-wakeword-wasm --target web --release --out-dir web/pkg-web

# Serve worker demo (build web target first if needed)
wakeword-wasm-worker-serve *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ ! -f crates/rlx-wakeword-wasm/web/pkg-web/rlx_wakeword_wasm.js ]]; then
      just wakeword-wasm-web
    fi
    echo "open http://127.0.0.1:8765/"
    python3 -m http.server 8765 --directory crates/rlx-wakeword-wasm/web {{ARGS}}

# Node worker_threads smoke (same protocol as browser module worker)
wakeword-wasm-worker-smoke:
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ ! -f crates/rlx-wakeword-wasm/web/pkg-web/rlx_wakeword_wasm.js ]]; then
      just wakeword-wasm-web
    fi
    node crates/rlx-wakeword-wasm/run_worker_smoke.mjs

test-wakeword *ARGS:
    cargo test -p rlx-wakeword-core --release {{ARGS}}
    cargo test -p rlx-wakeword --release {{ARGS}}

test-wakeword-backends *ARGS:
    cargo test -p rlx-wakeword-core --test parity_wake --release {{ARGS}}
    cargo test -p rlx-wakeword --test backend_quick_check --features all-backends --release {{ARGS}}
    cargo test -p rlx-wakeword --test session_quick --release {{ARGS}}

# AEC (16 kHz FDAF-NLMS + residual)
test-aec *ARGS:
    cargo test -p rlx-aec --release {{ARGS}}

bench-aec *ARGS:
    cargo run -p rlx-aec --example echo_bench --release -- {{ARGS}}

bench-aec-parity *ARGS:
    cargo run -p rlx-aec --example echo_bench --release -- --json-out /tmp/aec_rust.json {{ARGS}}
    python3 scripts/aec_bench_speex.py --out /tmp/aec_python.json
    python3 scripts/aec_bench_compare.py --rust-json /tmp/aec_rust.json --python-json /tmp/aec_python.json --csv-out /tmp/aec_compare.csv

aec *ARGS:
    just run-bin rlx-aec rlx-aec {{ARGS}}

voxtral *ARGS:
    just run-bin rlx-voxtral rlx-voxtral {{ARGS}}

locateanything *ARGS:
    just run-bin rlx-locateanything rlx-locateanything {{ARGS}}

jina-ocr *ARGS:
    just run-bin rlx-jina-ocr rlx-jina-ocr {{ARGS}}

jina-ocr-metal *ARGS:
    just features=metal run-bin rlx-jina-ocr rlx-jina-ocr {{ARGS}}

fetch-jina-ocr:
    cargo run -p rlx-jina-ocr --features hf-download --release -- --download

# Architecture checks run offline against the published safetensors headers;
# the rest need the 6.7 GB checkpoint (RLX_JINA_OCR_DIR or `just fetch-jina-ocr`).
test-jina-ocr *ARGS:
    cargo test -p rlx-jina-ocr {{profile}} {{feature_args}} {{ARGS}}

test-jina-ocr-parity *ARGS:
    cargo test -p rlx-jina-ocr --test hf_parity --release -- --include-ignored --test-threads 1 {{ARGS}}

unlimited-ocr *ARGS:
    just run-bin rlx-unlimited-ocr rlx-unlimited-ocr {{ARGS}}

unlimited-ocr-metal *ARGS:
    just features=metal run-bin rlx-unlimited-ocr rlx-unlimited-ocr {{ARGS}}

fetch-unlimited-ocr:
    cargo run -p rlx-unlimited-ocr --features hf-download --release -- --download

test-unlimited-ocr-backends *ARGS:
    cargo test -p rlx-unlimited-ocr --test backend_quick_check {{profile}} {{feature_args}} {{ARGS}}
    cargo test -p rlx-unlimited-ocr --test backend_token_parity {{profile}} {{feature_args}} -- --test-threads 1 {{ARGS}}

# Full-checkpoint greedy token IDs vs CPU (needs ~tens of GB RAM + weights).
test-unlimited-ocr-token-parity *ARGS:
    RLX_UNLIMITED_OCR_TOKEN_PARITY=1 cargo test -p rlx-unlimited-ocr --test backend_token_parity --release {{feature_args}} -- --test-threads 1 {{ARGS}}

test-unlimited-ocr-parity *ARGS:
    # Uses HF cache / RLX_UNLIMITED_OCR_DIR via default_model_dir(); optional
    # RLX_UNLIMITED_OCR_PYTHON for exact HF e2e (needs transformers≈4.46 + addict/einops/…).
    cargo test -p rlx-unlimited-ocr --test hf_parity --release -- --test-threads 1 {{ARGS}}

# Pack + compile + prefill/decode across lm-precision modes (F32/F16/Q8/Q4).
# Tiny synthetic by default; `-- --full` uses the HF checkpoint LM only.
bench-unlimited-ocr-lm-precision *ARGS:
    cargo run -p rlx-unlimited-ocr --example bench_lm_precision --release {{feature_args}} -- {{ARGS}}

# baidu/Unlimited-SVG: image -> editable SVG (DeepSeek-OCR stack, one 2048 view, full causal).
fetch-unlimited-svg:
    hf download baidu/Unlimited-SVG --local-dir weights/ocr/unlimited-svg --exclude "assets/*"

# `just features=metal unlimited-svg -- --image in.png --out out.svg --device metal`
[positional-arguments]
unlimited-svg *ARGS:
    cargo run -p rlx-unlimited-svg --release {{feature_args}} "$@"

test-unlimited-svg *ARGS:
    cargo test -p rlx-unlimited-svg {{profile}} {{feature_args}} {{ARGS}}

# Stage parity vs the checkpoint's own code: pixels, SAM, CLIP, vision pack, greedy ids.
# Reference env: see crates/rlx-unlimited-svg/scripts/unlimited_svg_reference.py.
test-unlimited-svg-parity IMAGE DEVICE="cpu" TOKENS="16":
    #!/usr/bin/env bash
    set -euo pipefail
    py="${PYTHON:-.venv-unlimited-svg/bin/python}"
    "$py" -I crates/rlx-unlimited-svg/scripts/unlimited_svg_reference.py \
        --model-dir weights/ocr/unlimited-svg --image "{{IMAGE}}" --out /tmp/usvg-ref --max-new-tokens {{TOKENS}}
    cargo run -p rlx-unlimited-svg --release {{feature_args}} --example reference_stages -- \
        --ref /tmp/usvg-ref --device {{DEVICE}} --tokens {{TOKENS}}

# Qwen-SVG CodeAudio: `just qwen-svg decode doc.svg -o out.wav`,
# `just qwen-svg encode in16k.wav -o track.svg`, `just qwen-svg info doc.svg`.
qwen-svg *ARGS:
    cargo run -p rlx-qwen-svg --release -- {{ARGS}}

test-qwen-svg *ARGS:
    cargo test -p rlx-qwen-svg {{profile}} {{ARGS}}

# Sample-for-sample parity with Qwen-SVG's own JavaScript decoder, taken at
# run time from published documents (REFS: colon-separated .svg paths with an
# audio track) and run in a Node vm sandbox.
test-qwen-svg-parity REFS:
    QWEN_SVG_REFERENCE="{{REFS}}" cargo test -p rlx-qwen-svg --release --test reference_parity -- --nocapture

locateanything-metal *ARGS:
    just features=metal run-bin rlx-locateanything rlx-locateanything {{ARGS}}

locateanything-demo:
    #!/usr/bin/env bash
    set -euo pipefail
    ARGS=(--task ground-single --phrase person --device auto --max-image-side 480 --max-tokens 32)
    case "$(uname -s)" in
      Darwin) just features=macos-gpu locateanything "${ARGS[@]}" ;;
      *)      just features=nvidia-gpu locateanything "${ARGS[@]}" 2>/dev/null \
                || just locateanything "${ARGS[@]}" ;;
    esac

locateanything-demo-metal *ARGS:
    just features=metal locateanything \
      --task ground-single --phrase person --device metal \
      --max-image-side 480 --max-tokens 32 {{ARGS}}

locateanything-demo-cuda *ARGS:
    just features=cuda locateanything \
      --task ground-single --phrase person --device cuda \
      --max-image-side 480 --max-tokens 32 {{ARGS}}

locateanything-all-backends *ARGS:
    just features=all-backends run-bin rlx-locateanything rlx-locateanything {{ARGS}}

test-locateanything-backends *ARGS:
    cargo test -p rlx-locateanything --test backend_quick_check {{profile}} {{feature_args}} {{ARGS}}

test-locateanything-moonvit-backends *ARGS:
    cargo test -p rlx-locateanything --test moonvit_backends {{profile}} {{feature_args}} {{ARGS}}

# CPU vs each available backend — grounding tokens on real weights (needs RLX_LOCATEANYTHING_DIR).
test-locateanything-grounding-parity *ARGS:
    RLX_LOCATEANYTHING_DIR=${RLX_LOCATEANYTHING_DIR:-.cache/locateanything/LocateAnything-3B} \
    cargo test -p rlx-locateanything --test backend_grounding_parity --features macos-gpu,tokenizer {{profile}} -- --test-threads 1 {{ARGS}}

bench-locateanything-backends *ARGS:
    cargo run -p rlx-models --example locateanything_bench --release {{feature_args}} -- --all-backends {{ARGS}}

fetch-locateanything:
    cargo run -p rlx-models --example locateanything_download --features hf-download --release
    just fetch-locateanything-tokenizer

# HF AutoTokenizer export into the snapshot (processor prompts). Uses HF cache pointer from fetch.
fetch-locateanything-tokenizer:
    #!/usr/bin/env bash
    set -euo pipefail
    CACHE="${HF_HOME:-$HOME/.cache/huggingface}"
    DIR="${RLX_LOCATEANYTHING_DIR:-}"
    if [ -z "$DIR" ] || [ ! -f "$DIR/config.json" ]; then
      if [ -f "$CACHE/.rlx_locateanything_snapshot" ]; then
        DIR="$(cat "$CACHE/.rlx_locateanything_snapshot")"
      fi
    fi
    if [ ! -f "$DIR/config.json" ]; then
      echo "error: no checkpoint — run \`just fetch-locateanything\` first" >&2
      exit 1
    fi
    python3 scripts/export_locateanything_tokenizer.py --model-dir "$DIR"

test-locateanything-checkpoint: fetch-locateanything
    RLX_LOCATEANYTHING_DIR=${RLX_LOCATEANYTHING_DIR:-.cache/locateanything/LocateAnything-3B} \
    cargo test -p rlx-models --test locateanything_checkpoint --release

test-locateanything-parity: fetch-locateanything
    RLX_LOCATEANYTHING_DIR=${RLX_LOCATEANYTHING_DIR:-.cache/locateanything/LocateAnything-3B} \
    cargo test -p rlx-models --test locateanything_hf_parity --release -- --test-threads 1

# Real-photo HF parity (fixture JPEG + optional RLX_LOCATEANYTHING_IMAGE override).
test-locateanything-parity-real: fetch-locateanything
    RLX_LOCATEANYTHING_DIR=${RLX_LOCATEANYTHING_DIR:-.cache/locateanything/LocateAnything-3B} \
    cargo test -p rlx-models --test locateanything_hf_parity --release -- _real --test-threads 1

# ---- Qwen2.5-VL (AIF / VLMEvalKit target) ----

qwen25_vl_hf_dir := env_var_or_default("RLX_QWEN25_VL_HF_DIR", ".cache/qwen25-vl/Qwen2.5-VL-7B-Instruct")
qwen25_vl_gguf_dir := env_var_or_default("RLX_QWEN25_VL_GGUF_DIR", ".cache/qwen25-vl/gguf")
qwen25_vl_sample := env_var_or_default("RLX_QWEN25_VL_IMAGE", "crates/rlx-locateanything/fixtures/sample.jpg")

# LM + mmproj GGUF for native RLX (~4.7 GB + ~1.4 GB mmproj at Q4_K_M).
fetch-qwen25-vl-gguf QUANT="Q4_K_M":
    mkdir -p {{qwen25_vl_gguf_dir}}
    hf download ggml-org/Qwen2.5-VL-7B-Instruct-GGUF \
        --include "Qwen2.5-VL-7B-Instruct-{{QUANT}}.gguf" \
        --local-dir {{qwen25_vl_gguf_dir}}
    hf download ggml-org/Qwen2.5-VL-7B-Instruct-GGUF \
        --include "mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf" \
        --local-dir {{qwen25_vl_gguf_dir}}
    @echo "GGUF ready: {{qwen25_vl_gguf_dir}}"

# HuggingFace safetensors checkpoint for Python reference dumps (~15 GB).
fetch-qwen25-vl-hf:
    hf download Qwen/Qwen2.5-VL-7B-Instruct --local-dir {{qwen25_vl_hf_dir}}
    @echo "HF checkpoint ready: {{qwen25_vl_hf_dir}}"

# GGUF + HF checkpoint (parity / AIF eval).
fetch-qwen25-vl: fetch-qwen25-vl-gguf fetch-qwen25-vl-hf

# Python venv for local HF reference dumps (alternative to Docker).
qwen25-vl-ref-venv:
    #!/usr/bin/env bash
    set -euo pipefail
    PY="${QWEN25_VL_PY:-python3}"
    "$PY" -m venv .venv-qwen25-vl
    .venv-qwen25-vl/bin/pip install --quiet --upgrade pip
    .venv-qwen25-vl/bin/pip install --quiet \
        "torch>=2.4" "torchvision>=0.19" "transformers>=4.49" "accelerate" \
        "numpy>=1.26,<2" "safetensors>=0.4" "huggingface_hub[cli]" \
        "pillow" "qwen-vl-utils"

# Download weights + venv, then run native AIF dynamics parity vs HF.
test-qwen25-vl-aif-native-parity-full: fetch-qwen25-vl qwen25-vl-ref-venv
    #!/usr/bin/env bash
    set -euo pipefail
    root="{{justfile_directory()}}"
    export RLX_QWEN25_VL_HF_DIR="$root/{{qwen25_vl_hf_dir}}"
    export RLX_QWEN25_VL_PYTHON="$root/.venv-qwen25-vl/bin/python"
    export RLX_QWEN25_VL_GGUF_PATH="$root/{{qwen25_vl_gguf_dir}}/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"
    export RLX_QWEN25_VL_MMPROJ_PATH="$root/{{qwen25_vl_gguf_dir}}/mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf"
    export RLX_QWEN25_VL_IMAGE="$root/{{qwen25_vl_sample}}"
    cd "$root"
    just test-qwen25-vl-aif-native-parity

test-qwen25-vl-aif-decode-step-parity-full: fetch-qwen25-vl qwen25-vl-ref-venv
    #!/usr/bin/env bash
    set -euo pipefail
    root="{{justfile_directory()}}"
    export RLX_QWEN25_VL_HF_DIR="$root/{{qwen25_vl_hf_dir}}"
    export RLX_QWEN25_VL_PYTHON="$root/.venv-qwen25-vl/bin/python"
    export RLX_QWEN25_VL_GGUF_PATH="$root/{{qwen25_vl_gguf_dir}}/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"
    export RLX_QWEN25_VL_MMPROJ_PATH="$root/{{qwen25_vl_gguf_dir}}/mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf"
    export RLX_QWEN25_VL_IMAGE="$root/{{qwen25_vl_sample}}"
    cd "$root"
    just test-qwen25-vl-aif-decode-step-parity

# Build HuggingFace reference Docker image for parity tests.
build-qwen25-vl-ref:
    bash crates/rlx-models/tests/qwen25_vl_parity_helpers/build.sh

# Synthetic VLM quick check (vision + mRoPE prefill + decode, no weights).
test-qwen25-vl-quick-check *ARGS:
    cargo test -p rlx-qwen25-vl --test vlm_quick_check --test aif_decode_quick_check {{ARGS}}
    cargo test -p rlx-models --test qwen25_vlm_quick_check --features qwen25-vl {{ARGS}}

# HF parity via Docker reference dump + RLX GGUF (needs weights + image).
test-qwen25-vl-parity *ARGS:
    cargo test -p rlx-models --test qwen25_vl_hf_parity --features qwen25-vl --release -- --nocapture {{ARGS}}

# Vision tower only — mmproj + image (no LM GGUF).
test-qwen25-vl-vision-parity *ARGS:
    cargo test -p rlx-models --test qwen25_vl_hf_parity qwen25_vl_vision_embed_parity --features qwen25-vl --release -- --nocapture {{ARGS}}

# AIF μ-guided decode vs HF reference (needs LM GGUF + docker/python reference with attentions).
test-qwen25-vl-aif-parity *ARGS:
    cargo test -p rlx-models --test qwen25_vl_hf_parity qwen25_vl_aif_mu_decode --features qwen25-vl --release -- --nocapture {{ARGS}}

# Paper AIF algorithm unit tests (Eq. 3–5, no weights).
test-qwen25-vl-aif-algo *ARGS:
    cargo test -p rlx-qwen25-vl --test aif_paper_algo --test aif_decode_quick_check {{ARGS}}

# Native AIF probe (graph Q/K vs CPU replay, synthetic).
test-qwen25-vl-native-probe *ARGS:
    cargo test -p rlx-qwen25-vl --test native_probe --test aif_paper_algo {{ARGS}}

# Native AIF probe + masked decode on GPU backends (needs --features all-backends).
test-qwen25-vl-aif-backends *ARGS:
    cargo test -p rlx-qwen25-vl --test aif_backend_probe {{ARGS}}

# Native AIF dynamics vs HF reference (needs LM GGUF + docker reference with attentions).
test-qwen25-vl-aif-native-parity *ARGS:
    cargo test -p rlx-models --test qwen25_vl_hf_parity qwen25_vl_aif_native_dynamics --features qwen25-vl --release -- --nocapture {{ARGS}}

# Decode-step AIF dynamics vs HF (RLX_AIF_DYNAMICS=decode_step in reference dump).
test-qwen25-vl-aif-decode-step-parity *ARGS:
    cargo test -p rlx-models --test qwen25_vl_hf_parity qwen25_vl_aif_native_decode_step_dynamics --features qwen25-vl --release -- --nocapture {{ARGS}}

# Export HF AIF probes for a VLMEvalKit JSONL (needs RLX_QWEN25_VL_HF_DIR).
export-qwen25-vl-aif-probes *ARGS:
    python3 scripts/aif_export_probes.py {{ARGS}}

# Baseline vs AIF eval on JSONL (see examples/aif_eval.rs).
eval-qwen25-vl-aif *ARGS:
    cargo run -p rlx-qwen25-vl --example aif_eval --release -- {{ARGS}}

# Native VLMEvalKit eval (RealWorldQA / TextVQA TSV or JSONL).
eval-qwen25-vl-vlmevalkit *ARGS:
    cargo run -p rlx-qwen25-vl --example vlmevalkit_eval --release -- {{ARGS}}

# AIF decode-step probe unit tests (synthetic).
test-qwen25-vl-aif-decode-step *ARGS:
    cargo test -p rlx-qwen25-vl --test aif_decode_step {{ARGS}}

# VLMEvalKit loader/scoring unit tests.
test-qwen25-vl-vlmevalkit *ARGS:
    cargo test -p rlx-qwen25-vl eval::vlmevalkit {{ARGS}}

# ---- Florence-2 (DaViT + BART vision-language) ----

florence2_dir := env_var_or_default("RLX_FLORENCE2_DIR", ".cache/florence2/Florence-2-large")

# Download the Florence-2-large checkpoint (weights + tokenizer + config).
fetch-florence2:
    hf download microsoft/Florence-2-large --local-dir {{florence2_dir}}

# Create the HF reference venv (.venv-florence2) for parity tests. Needs python3.11.
florence2-ref-venv:
    #!/usr/bin/env bash
    set -euo pipefail
    PY="${FLORENCE2_PY:-python3.11}"
    "$PY" -m venv .venv-florence2
    .venv-florence2/bin/pip install --quiet --upgrade pip
    .venv-florence2/bin/pip install --quiet "torch==2.4.1" "transformers==4.44.2" \
        timm einops pillow "numpy<2" safetensors "tokenizers<0.20"

# Run Florence-2 on an image. e.g. just florence2 -- --weights DIR --image img.jpg --task '<CAPTION>'
florence2 *ARGS:
    just run-bin rlx-florence2 rlx-florence2 {{ARGS}}

# Caption demo on the bundled sample image (CPU).
florence2-demo:
    cargo run -p rlx-florence2 --release -- \
        --weights {{florence2_dir}} \
        --image crates/rlx-locateanything/fixtures/sample.jpg --task '<CAPTION>'

florence2-all-backends *ARGS:
    cargo run -p rlx-florence2 --release --features all-backends -- {{ARGS}}

# Dump the HF reference fixtures (caption + OD) then run staged + e2e parity.
test-florence2-parity:
    #!/usr/bin/env bash
    set -euo pipefail
    DIR="$(cd {{florence2_dir}} && pwd)"
    PY="${RLX_FLORENCE2_PYTHON:-.venv-florence2/bin/python}"
    "$PY" scripts/florence2_hf_parity.py --model-dir "$DIR" --task '<CAPTION>' \
        --out .cache/florence2/parity_caption.json
    "$PY" scripts/florence2_hf_parity.py --model-dir "$DIR" --task '<OD>' \
        --image crates/rlx-locateanything/fixtures/sample.jpg --max-new-tokens 96 \
        --out .cache/florence2/parity_od.json
    RLX_FLORENCE2_DIR="$DIR" \
    RLX_FLORENCE2_FIXTURE="$(pwd)/.cache/florence2/parity_caption.json" \
    RLX_FLORENCE2_OD_FIXTURE="$(pwd)/.cache/florence2/parity_od.json" \
        cargo test -p rlx-florence2 --release --test florence2_hf_parity -- --nocapture --test-threads 1

# Cross-backend parity (CPU vs Metal/MLX) on the real checkpoint.
test-florence2-backends:
    RLX_FLORENCE2_DIR="$(cd {{florence2_dir}} && pwd)" \
    RLX_FLORENCE2_FIXTURE="$(pwd)/.cache/florence2/parity_caption.json" \
        cargo test -p rlx-florence2 --release --features macos-gpu \
        --test florence2_backend_parity -- --nocapture --test-threads 1

voxtral-tts *ARGS:
    just run-bin rlx-voxtral-tts rlx-voxtral-tts {{ARGS}}

# Stage timing on one Voxtral-4B-TTS checkpoint (RLX_VOXTRAL_TTS_DIR). --compare A/B compiled vs eager.
bench-voxtral-tts *ARGS:
    cargo run -p rlx-models --example voxtral_tts_bench --features "metal,mlx,macos-gpu" --release -- {{ARGS}}

fetch-qwen3-tts:
    cargo run -p rlx-models --example qwen3_tts_download --features "hf-download,qwen3-tts" --release

fetch-qwen3-tts-base:
    cargo run -p rlx-models --example qwen3_tts_download_base --features "hf-download,qwen3-tts" --release

# JFK clips + train_raw.jsonl (default: reference transcript alignment; JFK_TRANSCRIPT_MODE=whisper|hybrid)
qwen3-tts-jfk-prep:
    bash scripts/qwen3_tts_prep_jfk.sh

qwen3-tts-train-jfk-metal *ARGS:
    BACKEND=metal bash scripts/qwen3_tts_finetune_jfk.sh {{ARGS}}

# MLX: HF codec prepare + native RLX talker LoRA on JFK.
qwen3-tts-train-jfk-mlx *ARGS:
    BACKEND=mlx bash scripts/qwen3_tts_finetune_jfk.sh {{ARGS}}

qwen3-tts-train-jfk *ARGS:
    just qwen3-tts-train-jfk-metal {{ARGS}}

# Fetch Base + JFK prep (141 clips) + train. Quick subset: MAX_CLIPS=32 EPOCHS=1 …
qwen3-tts-train-jfk-go *ARGS:
    bash scripts/qwen3_tts_train_go.sh {{ARGS}}

# Flags on the recipe (no extra `--`; run-bin adds it for cargo). Multi-word text: RLX_QWEN3_TTS_TEXT='…'
qwen3-tts *ARGS:
    just features=all-backends run-bin rlx-qwen3-tts rlx-qwen3-tts {{ARGS}}

qwen3-tts-jfk-demo:
    #!/usr/bin/env bash
    set -euo pipefail
    export RLX_QWEN3_TTS_DIR="${RLX_QWEN3_TTS_DIR:-.cache/qwen3-tts/jfk-checkpoint/checkpoint-epoch-2}"
    export RLX_QWEN3_TTS_TEXT="${RLX_QWEN3_TTS_TEXT:-We choose to go to the moon in this decade and do the other things, not because they are easy, but because they are hard.}"
    just qwen3-tts --model-dir "$RLX_QWEN3_TTS_DIR" --speaker jfk --language English --out-wav /tmp/jfk-trained.wav --device auto

# HF inference for finetuned CustomVoice (reference path until native codec matches HF on JFK weights).
qwen3-tts-jfk-hf-demo:
    #!/usr/bin/env bash
    set -euo pipefail
    set -a
    ROOT="{{justfile_directory()}}"
    VENV="${VENV:-$ROOT/.venv-qwen3-tts-train}"
    MODEL_DIR="${RLX_QWEN3_TTS_DIR:-$ROOT/.cache/qwen3-tts/jfk-checkpoint/checkpoint-epoch-2}"
    TEXT="${RLX_QWEN3_TTS_TEXT:-We choose to go to the moon in this decade and do the other things, not because they are easy, but because they are hard.}"
    set +a
    test -x "$VENV/bin/python" || { echo "missing $VENV — run just qwen3-tts-train-jfk first"; exit 1; }
    "$VENV/bin/python" "$ROOT/scripts/qwen3_tts_hf_infer.py" \
      --model-dir "$MODEL_DIR" --text "$TEXT" --speaker jfk --language english \
      --out-wav /tmp/jfk-trained-hf.wav --device mps --max-new-tokens 128

# Stock CustomVoice (vivian) — native RLX, fast sanity check.
# Duplex voice chat: bundled question WAV → Whisper → Qwen3 LM → JFK TTS reply.
voice-chat-demo:
    #!/usr/bin/env bash
    set -euo pipefail
    ROOT="{{justfile_directory()}}"
    export RLX_QWEN3_TTS_DIR="${RLX_QWEN3_TTS_DIR:-$ROOT/.cache/qwen3-tts/Qwen3-TTS-12Hz-0.6B-Base}"
    VECLIB_MAXIMUM_THREADS=1 cargo run --release -p rlx-qwen3-tts --features macos-gpu \
      --example bidirectional_voice_chat -- --turbo \
      --ref-wav "$ROOT/assets/jfk/jfk_voice_clone.wav" \
      --input-wav "$ROOT/crates/rlx-qwen3-tts/examples/audio/voice_chat_question.wav" \
      --out-dir /tmp/voice_chat_roundtrip

# All-Qwen duplex chat: question WAV → Qwen3-ASR → Qwen3 LM → Qwen3-TTS reply.
# Fastest RLX backends: Qwen3-ASR + TTS on Metal, Qwen3 LM on MLX (macos-gpu
# builds in both). The LM auto-uses the Q4_K_M GGUF sibling (weights/Qwen3-0.6B-gguf)
# when present. Prereqs:
#   just fetch-qwen3 fetch-qwen3-gguf fetch-qwen3-asr fetch-qwen3-tts-base
# Warm per-turn (M4 Pro): ASR ~0.5s · LM ~4s · TTS-TTFA ~1s → ~5.5s to first audio.
qwen-voice-chat-demo:
    #!/usr/bin/env bash
    set -euo pipefail
    ROOT="{{justfile_directory()}}"
    export RLX_QWEN3_ASR_DIR="${RLX_QWEN3_ASR_DIR:-$ROOT/.cache/qwen3-asr/Qwen3-ASR-0.6B}"
    export RLX_QWEN3_WEIGHTS="${RLX_QWEN3_WEIGHTS:-$ROOT/weights/Qwen3-0.6B}"
    export RLX_QWEN3_TTS_DIR="${RLX_QWEN3_TTS_DIR:-$ROOT/.cache/qwen3-tts/Qwen3-TTS-12Hz-0.6B-Base}"
    VECLIB_MAXIMUM_THREADS=1 cargo run --release -p rlx-qwen3-tts --features macos-gpu \
      --example qwen_voice_chat -- --fast \
      --device metal --qwen3-device mlx \
      --ref-wav "$ROOT/assets/jfk/jfk_voice_clone.wav" \
      --input-wav "$ROOT/crates/rlx-qwen3-tts/examples/audio/voice_chat_question.wav" \
      --out-dir /tmp/qwen_voice_chat

# Live talk-to-the-model: default microphone in, cloned-voice reply out the speaker.
# Adds the `mic` feature (pulls in cpal). Speak, pause to send, Ctrl-C to quit.
# Same prereqs as qwen-voice-chat-demo. Grant terminal mic permission on first run.
qwen-voice-chat-mic:
    #!/usr/bin/env bash
    set -euo pipefail
    ROOT="{{justfile_directory()}}"
    export RLX_QWEN3_ASR_DIR="${RLX_QWEN3_ASR_DIR:-$ROOT/.cache/qwen3-asr/Qwen3-ASR-0.6B}"
    export RLX_QWEN3_WEIGHTS="${RLX_QWEN3_WEIGHTS:-$ROOT/weights/Qwen3-0.6B}"
    export RLX_QWEN3_TTS_DIR="${RLX_QWEN3_TTS_DIR:-$ROOT/.cache/qwen3-tts/Qwen3-TTS-12Hz-0.6B-Base}"
    VECLIB_MAXIMUM_THREADS=1 cargo run --release -p rlx-qwen3-tts --features macos-gpu,mic \
      --example qwen_voice_chat -- --fast --mic \
      --device metal --qwen3-device mlx \
      --ref-wav "$ROOT/assets/jfk/jfk_voice_clone.wav" \
      --out-dir /tmp/qwen_voice_chat

qwen3-tts-vivian-demo:
    #!/usr/bin/env bash
    set -euo pipefail
    export RLX_QWEN3_TTS_DIR="${RLX_QWEN3_TTS_DIR:-.cache/qwen3-tts/Qwen3-TTS-12Hz-0.6B-CustomVoice}"
    export RLX_QWEN3_TTS_TEXT="${RLX_QWEN3_TTS_TEXT:-Hello from RLX Qwen3-TTS.}"
    just qwen3-tts --model-dir "$RLX_QWEN3_TTS_DIR" --speaker vivian --language english --out-wav /tmp/vivian-demo.wav --device auto --max-frames 32

# HF reference (audible CustomVoice) — compare when native sounds wrong.
qwen3-tts-vivian-hf-demo:
    #!/usr/bin/env bash
    set -euo pipefail
    ROOT="{{justfile_directory()}}"
    VENV="${VENV:-{{justfile_directory()}}/.venv-qwen3-tts-train}"
    MODEL_DIR="${RLX_QWEN3_TTS_DIR:-{{justfile_directory()}}/.cache/qwen3-tts/Qwen3-TTS-12Hz-0.6B-CustomVoice}"
    TEXT="${RLX_QWEN3_TTS_TEXT:-Hello from RLX Qwen3-TTS.}"
    test -x "$VENV/bin/python" || { echo "missing $VENV — run just qwen3-tts-train-jfk first or pip install qwen-tts"; exit 1; }
    "$VENV/bin/python" "$ROOT/scripts/qwen3_tts_hf_infer.py" \
      --model-dir "$MODEL_DIR" --text "$TEXT" --speaker vivian --language english \
      --out-wav /tmp/vivian-hf-demo.wav --device mps --max-new-tokens 64

bench-qwen3-tts *ARGS:
    cargo run -p rlx-models --example qwen3_tts_bench --features "metal,mlx,macos-gpu" --release -- {{ARGS}}

bench-qwen3-tts-cp-ab *ARGS:
    VECLIB_MAXIMUM_THREADS=1 cargo run -p rlx-models --example qwen3_tts_cp_ab --release -- {{ARGS}}

bench-qwen3-tts-fusion-ab *ARGS:
    cargo run -p rlx-models --example qwen3_tts_fusion_ab --release --features metal -- {{ARGS}}

bench-qwen3-tts-session *ARGS:
    RLX_QWEN3_TTS_TIMING=1 cargo run -p rlx-models --example qwen3_tts_session_bench --features metal --release -- {{ARGS}}

bench-qwen3-tts-rtf *ARGS:
    VECLIB_MAXIMUM_THREADS=1 RLX_QWEN3_TTS_TIMING=1 cargo run -p rlx-models --example qwen3_tts_rtf_bench --features metal --release -- {{ARGS}}

test-qwen3-tts-cp-metal-repro *ARGS:
    RLX_QWEN3_TTS_PARITY=1 cargo test -p rlx-models --test qwen3_tts_cp_metal_upstream_repro --release --features metal -- {{ARGS}}

# Greedy CustomVoice vs committed HF golden frames (RLX_QWEN3_TTS_PARITY=1, no Python).
# Qwen3-TTS synthesis → Whisper-base.en ASR round-trip (intelligibility; needs weights + whisper-base.en).
test-qwen3-tts-whisper *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    export RLX_QWEN3_TTS_DIR="${RLX_QWEN3_TTS_DIR:-.cache/qwen3-tts/Qwen3-TTS-12Hz-0.6B-CustomVoice}"
    export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
    cargo test -p rlx-models --test qwen3_tts_whisper_roundtrip --features metal --release -- {{ARGS}}

test-qwen3-tts-parity *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    export RLX_QWEN3_TTS_DIR="${RLX_QWEN3_TTS_DIR:-.cache/qwen3-tts/Qwen3-TTS-12Hz-0.6B-CustomVoice}"
    export RLX_QWEN3_TTS_PARITY=1
    export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
    unset RLX_QWEN3_TTS_METAL_DECODE_NATIVE
    cargo test -p rlx-models --test qwen3_tts_hf_parity --features metal --release -- {{ARGS}}
    cargo test -p rlx-models --test qwen3_tts_speech_decode_golden --features metal --release -- {{ARGS}}
    cargo test -p rlx-models --test qwen3_tts_whisper_roundtrip --features metal --release -- {{ARGS}}

# Core Qwen3-TTS tests (RLX_QWEN3_TTS_DIR; layer tests need HF JSON under .cache/qwen3-tts/).
test-qwen3-tts *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    export RLX_QWEN3_TTS_DIR="${RLX_QWEN3_TTS_DIR:-.cache/qwen3-tts/Qwen3-TTS-12Hz-0.6B-CustomVoice}"
    export RLX_QWEN3_TTS_PARITY=1
    tests=(qwen3_tts_hf_parity qwen3_tts_embeds_diff qwen3_tts_one_decode qwen3_tts_talker_layers qwen3_tts_talker_eager_vs_compiled qwen3_tts_debug_first)
    for t in "${tests[@]}"; do
      cargo test -p rlx-models --test "$t" --release -- "$@"
    done
    cargo test -p rlx-models --test qwen3_tts_mlx_greedy_parity --features macos-gpu --release -- "$@"
    cargo test -p rlx-models --test qwen3_tts_speech_pt_mlx_parity --features macos-gpu --release -- "$@"

# Talker prefill/decode on real 0.6B weights per backend (RLX_QWEN3_TTS_DIR).
test-qwen3-tts-backends *ARGS:
    cargo test -p rlx-models --test qwen3_tts_backend_quick_check --features all-backends --release -- {{ARGS}}

# Voice-clone streaming PCM (lossless chunking of generate()) per backend.
test-qwen3-tts-streaming *ARGS:
    cargo test -p rlx-qwen3-tts --test streaming_pcm_parity --features all-backends --release -- {{ARGS}}

fetch-kittentts:
    cargo run -p rlx-kittentts --features hf-download --release -- --download

# Kokoro-82M ONNX bundle — https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX
fetch-kokoro:
    cargo run -p rlx-kokoro --features hf-download --release -- --download

# Parler-TTS Mini v1 — https://huggingface.co/parler-tts/parler-tts-mini-v1
# Needs ONNX under weights/tts/parlertts/onnx (see crates/rlx-parlertts/scripts/export_onnx.py)
# and Descript DAC at weights/tts/parler-dac.
fetch-parler-dac:
    huggingface-cli download parler-tts/dac_44khz --local-dir weights/tts/parler-dac

# Soprano 1.1 ONNX (KV backbone + vocoder) — https://huggingface.co/KevinAHM/soprano-1.1-onnx
fetch-soprano:
    mkdir -p weights/tts/soprano
    .venv-hf/bin/hf download eugenehp/soprano soprano.rlxp --local-dir weights/tts/soprano
    @echo "Soprano in weights/tts/soprano (soprano.rlxp)"

export-soprano-rlxp DIR="weights/tts/soprano" OUT="weights/tts/soprano/soprano.rlxp":
    cargo run -p rlx-soprano --release -- --pack-rlxp "{{OUT}}" --model-dir "{{DIR}}"

export-soprano-gguf DIR="weights/tts/soprano" OUT="weights/tts/soprano/soprano.gguf":
    cargo run -p rlx-soprano --release -- --pack-gguf "{{OUT}}" --model-dir "{{DIR}}"

soprano-demo TEXT="The quick brown fox jumps over the lazy dog." DEVICE="metal":
    cargo run -p rlx-soprano --release --features macos-gpu -- \
        --text "{{TEXT}}" --device {{DEVICE}} --output /tmp/soprano_demo.wav

soprano-matrix:
    RLX_GREEDY=1 cargo run -p rlx-soprano --release --example backend_matrix --features macos-gpu

# Text-in → Soprano → Whisper text-out (CPU/Metal/MLX, …). Env: RLX_DEVICES,
# RLX_ORT_LATENTS=1 (ORT backbone latents → native Vocos only).
soprano-whisper TEXT="The quick brown fox jumps over the lazy dog.":
    RLX_TEXT="{{TEXT}}" RLX_GREEDY=1 cargo run -p rlx-soprano --release --example whisper_roundtrip --features macos-gpu

# Brand/name check (longer phrase — short “Hello from Soprano.” → Whisper “Suprano”).
soprano-whisper-brand TEXT="Hello from the Soprano model.":
    RLX_TEXT="{{TEXT}}" RLX_GREEDY=1 cargo run -p rlx-soprano --release --example whisper_roundtrip --features macos-gpu

# HumeAI TADA (Text-Acoustic Dual Alignment) — zero-shot voice cloning.
# Weights land on the external volume: tada-1b alone is 3.9 GB.
TADA_DIR := env_var_or_default("TADA_DIR", "/Volumes/FOUR/rlx-weights/tada")

# Fish Audio S2-Pro (9 GB) / Drama 3 (40 GB) + the shared codec.pth — crates/rlx-fish
fetch-fish-s2:
    hf download fishaudio/s2-pro --local-dir weights/tts/fish-s2-pro

fetch-fish-drama3:
    hf download fishaudio/drama-3 --local-dir weights/tts/fish-drama-3

fish-s2 TEXT="Hello from Fish Audio on RLX." OUT="/tmp/fish_s2.wav" DEVICE="metal" *ARGS:
    cargo run -p rlx-fish --release --features macos-gpu -- s2 \
        --model-dir weights/tts/fish-s2-pro --text "{{TEXT}}" --out "{{OUT}}" --device {{DEVICE}} {{ARGS}}

fish-drama3 TEXT="Hello from Drama 3 on RLX." OUT="/tmp/fish_drama3.wav" DEVICE="metal" *ARGS:
    cargo run -p rlx-fish --release --features macos-gpu -- drama3 \
        --model-dir weights/tts/fish-drama-3 --text "{{TEXT}}" --out "{{OUT}}" --device {{DEVICE}} {{ARGS}}

# Parity vs scripts/fish_reference.py fixtures in REF (see crates/rlx-fish/README.md).
test-fish REF="/tmp/fish_ref":
    RLX_FISH_DIR=$PWD/weights/tts/fish-s2-pro RLX_FISH_DRAMA3_DIR=$PWD/weights/tts/fish-drama-3 \
        RLX_FISH_REF={{REF}} cargo test -p rlx-fish --release -- --include-ignored --nocapture

# Audio8-TTS-Realistic-Air (0.6 B dual-AR, 23 languages, 2.5 GB) — crates/rlx-fish
fetch-audio8:
    hf download Edge0/Audio8-TTS-Realistic-Air --local-dir weights/tts/audio8-realistic-air \
        --include "*.json" --include model.safetensors --include codec.pth

audio8 TEXT="Hello from Audio8 on RLX." OUT="/tmp/audio8.wav" DEVICE="metal" *ARGS:
    cargo run -p rlx-fish --release --features macos-gpu -- audio8 \
        --model-dir weights/tts/audio8-realistic-air --text "{{TEXT}}" --out "{{OUT}}" --device {{DEVICE}} {{ARGS}}

# Parity vs scripts/audio8_reference.py fixtures in REF (see crates/rlx-fish/README.md).
test-audio8 REF="/tmp/audio8_ref" DEVICE="cpu":
    RLX_AUDIO8_DIR=$PWD/weights/tts/audio8-realistic-air RLX_FISH_REF={{REF}} RLX_FISH_DEVICE={{DEVICE}} \
        cargo test -p rlx-fish --release --features macos-gpu --test audio8_parity -- --nocapture --test-threads=1

fetch-tada:
    mkdir -p "{{TADA_DIR}}"
    hf download HumeAI/tada-1b --local-dir "{{TADA_DIR}}/tada-1b"
    # decoder/ is mandatory: the `_decoder.*` copy bundled in tada-1b is a
    # different, unused set of weights that produces unintelligible audio.
    hf download HumeAI/tada-codec --include "encoder/*" --include "decoder/*" \
        --include "aligner/*" --local-dir "{{TADA_DIR}}/tada-codec"
    # meta-llama/Llama-3.2-1B is gated; any mirror of the same vocabulary works.
    hf download unsloth/Llama-3.2-1B --include "tokenizer*" --include "special_tokens_map.json" \
        --local-dir "{{TADA_DIR}}/tokenizer"
    # The cross-backend harness reads repo-relative paths; big checkpoints live
    # off-repo, so link them in the way the other large models are linked.
    mkdir -p weights/tts
    ln -sfn "{{TADA_DIR}}" weights/tts/tada
    just tada-harness-prompt
    @echo "TADA in {{TADA_DIR}} (linked at weights/tts/tada)"

# Voice prompt the matrix harness speaks with. Building one runs the aligner and
# the codec encoder, so it is done once and cached rather than per backend.
#
# The transcript must be what the clip ACTUALLY says — `assets/jfk/jfk_voice_clone.wav`
# is the 5.2 s excerpt without the "And so my fellow Americans," preamble, which
# was in this recipe and is not in the audio. The aligner force-aligns whatever
# it is given, so the only symptom was a poor alignment score (-4.66 vs -0.34).
tada-harness-prompt:
    cargo run -p rlx-tada --release -- prompt \
        --weights weights/tts/tada --wav assets/jfk/jfk_voice_clone.wav \
        --text "Ask not what your country can do for you. Ask what you can do for your country." \
        --out weights/tts/tada/harness.tadaprompt --device cpu

# Extra aligners for non-English references (de es fr it ja pl pt ar ch).
fetch-tada-aligner LANG:
    hf download HumeAI/tada-codec --include "aligner-{{LANG}}/*" \
        --local-dir "{{TADA_DIR}}/tada-codec"

# Encode a reference speaker into a reusable voice prompt.
tada-prompt WAV TEXT OUT="/tmp/tada_voice.tadaprompt" DEVICE="cpu":
    cargo run -p rlx-tada --release --features macos-gpu -- prompt \
        --weights "{{TADA_DIR}}" --wav "{{WAV}}" --text "{{TEXT}}" \
        --out "{{OUT}}" --device {{DEVICE}}

tada-speak TEXT="Hello from TADA." PROMPT="/tmp/tada_voice.tadaprompt" OUT="/tmp/tada.wav" DEVICE="metal":
    cargo run -p rlx-tada --release --features macos-gpu -- speak \
        --weights "{{TADA_DIR}}" --prompt "{{PROMPT}}" --text "{{TEXT}}" \
        --out "{{OUT}}" --device {{DEVICE}}

tada-info PROMPT="/tmp/tada_voice.tadaprompt":
    cargo run -p rlx-tada --release -- info --prompt "{{PROMPT}}"

# Parity vs the upstream torch modules. The end-to-end case needs a Llama-3.2
# tokenizer.json and the real-weight backbone check needs the checkpoint; both
# skip without them. DEVICE runs the whole suite on another backend.
test-tada DEVICE="cpu":
    RLX_TADA_TOKENIZER="{{TADA_DIR}}/tokenizer" \
    RLX_TADA_WEIGHTS="{{TADA_DIR}}" \
    RLX_TADA_TEST_DEVICE={{DEVICE}} \
        cargo test -p rlx-tada --release --features macos-gpu

# Every backend this host can run, through the crate's own suite.
test-tada-backends:
    #!/usr/bin/env bash
    set -uo pipefail
    fail=0
    for d in cpu metal mlx gpu vulkan coreml; do
      printf '%-8s ' "$d"
      if just test-tada "$d" 2>&1 | grep -qE '^test result: FAILED'; then
        echo FAILED; fail=1
      else
        echo ok
      fi
    done
    exit $fail

# Same thing through the shared cross-backend harness (adds a Whisper coverage
# and cpu-vs-device cosine check, and is what a CUDA/ROCm rig runs).
tada-matrix BACKENDS="cpu,metal,mlx,wgpu,coreml":
    ONLY=tada ALL=1 BACKENDS={{BACKENDS}} python3 scripts/matrix/run_matrix.py

# KittenTTS 2 — 1.7B ternary Qwen3 speech LM + chatterbox-turbo S3Gen (24 kHz).
# The LM's first load transcodes lm/model-ternary.safetensors → lm/model-q2_0.gguf
# (lossless, once). Built-in voices or cloning; see crates/rlx-kittentts2/README.md.
KITTENTTS2_DIR := env_var_or_default("KITTENTTS2_DIR", "weights/tts/kitten-tts-2")
KITTENTTS2_S3GEN_DIR := env_var_or_default("KITTENTTS2_S3GEN_DIR", "weights/tts/chatterbox-turbo")

fetch-kittentts2:
    hf download KittenML/kitten-tts-2 --local-dir "{{KITTENTTS2_DIR}}" \
        --include config.json LICENSE.md README.md "lm/*.json" lm/merges.txt \
        lm/model-ternary.safetensors "voices/*" "speaker/*" cpp/default/voices.json
    hf download ResembleAI/chatterbox-turbo s3gen_meanflow.safetensors README.md \
        --local-dir "{{KITTENTTS2_S3GEN_DIR}}"

kittentts2 TEXT="Hello there, how are you today?" VOICE="Bruno" DEVICE="metal" OUT="/tmp/kittentts2.wav":
    cargo run -p rlx-kittentts2 --release --features macos-gpu -- \
        --model-dir "{{KITTENTTS2_DIR}}" --s3gen "{{KITTENTTS2_S3GEN_DIR}}/s3gen_meanflow.safetensors" \
        --text "{{TEXT}}" --voice "{{VOICE}}" --device {{DEVICE}} -o "{{OUT}}"

# Clone a voice from a reference clip (5–30 s, one speaker) and what it says.
kittentts2-clone WAV TRANSCRIPT TEXT DEVICE="metal" OUT="/tmp/kittentts2_clone.wav":
    cargo run -p rlx-kittentts2 --release --features macos-gpu -- \
        --model-dir "{{KITTENTTS2_DIR}}" --s3gen "{{KITTENTTS2_S3GEN_DIR}}/s3gen_meanflow.safetensors" \
        --reference "{{WAV}}" --reference-text "{{TRANSCRIPT}}" \
        --text "{{TEXT}}" --device {{DEVICE}} -o "{{OUT}}"

# Cloning front end vs scripts/kittentts2_clone_reference.py (run that first).
test-kittentts2-clone DEVICE="cpu" REF="weights/tts/kitten-tts-2/clone_reference":
    RLX_KITTENTTS2_DIR="$(cd "{{KITTENTTS2_DIR}}" && pwd)" \
    RLX_KITTENTTS2_S3GEN="$(cd "{{KITTENTTS2_S3GEN_DIR}}" && pwd)/s3gen_meanflow.safetensors" \
    RLX_KITTENTTS2_CLONE_REF="$(cd "{{REF}}" && pwd)" RLX_KITTENTTS2_TEST_DEVICE={{DEVICE}} \
        cargo test -p rlx-kittentts2 --release --features macos-gpu --test clone_parity -- --nocapture

# Stage-by-stage parity vs scripts/kittentts2_reference.py (run that first).
test-kittentts2-parity DEVICE="cpu" REF="weights/tts/kitten-tts-2/reference":
    RLX_KITTENTTS2_DIR="$(cd "{{KITTENTTS2_DIR}}" && pwd)" \
    RLX_KITTENTTS2_S3GEN="$(cd "{{KITTENTTS2_S3GEN_DIR}}" && pwd)/s3gen_meanflow.safetensors" \
    RLX_KITTENTTS2_REF="$(cd "{{REF}}" && pwd)" RLX_KITTENTTS2_TEST_DEVICE={{DEVICE}} \
        cargo test -p rlx-kittentts2 --release --features macos-gpu --test reference_parity

test-kittentts2-whisper DEVICE="cpu":
    RLX_KITTENTTS2_DIR="$(cd "{{KITTENTTS2_DIR}}" && pwd)" \
    RLX_KITTENTTS2_S3GEN="$(cd "{{KITTENTTS2_S3GEN_DIR}}" && pwd)/s3gen_meanflow.safetensors" \
    RLX_KITTENTTS2_TEST_DEVICE={{DEVICE}} \
        cargo test -p rlx-kittentts2 --release --features macos-gpu --test whisper_roundtrip -- --nocapture

# Pocket TTS (Kyutai) — FlowLM + Mimi decoder as rlx graphs on every backend.
# The ungated repo has every language and the released voice states; cloning
# from a WAV needs the gated kyutai/pocket-tts (its Mimi encoder is zeroed in
# the ungated one). VOICE="*" fetches every voice. The drifting model also needs
# languages/english_2026-09/tokenizer.*. See crates/rlx-pocket-tts/README.md.
POCKET_TTS_DIR := env_var_or_default("POCKET_TTS_DIR", "weights/tts/pocket-tts-kyutai")

fetch-pocket-tts LANG="english" VOICE="alba":
    hf download kyutai/pocket-tts-without-voice-cloning --local-dir "{{POCKET_TTS_DIR}}" \
        --include "languages/{{LANG}}/model.safetensors" "languages/{{LANG}}/tokenizer.*" \
        "languages/{{LANG}}/embeddings/{{VOICE}}.safetensors"

pocket-tts TEXT="Hello world. I am Kyutai's Pocket TTS." LANG="english" VOICE="alba" DEVICE="cpu" OUT="/tmp/pocket-tts.wav":
    cargo run -p rlx-pocket-tts --release --features macos-gpu --bin rlx-pocket-tts -- \
        say "{{TEXT}}" --root "{{POCKET_TTS_DIR}}" --language {{LANG}} --voice "{{VOICE}}" \
        --device {{DEVICE}} -o "{{OUT}}"

# rlx_core::sentencepiece vs the C++ SentencePiece for MODELS (any *.model) and
# small trained models: ids, spans, extra options, normalize offsets, n-best,
# decode spans and sampling distributions. PYTHON needs the PyPI wheel
# (`pip install sentencepiece`, 0.2.x).
test-sentencepiece-parity +MODELS:
    rm -rf /tmp/rlx-spm-reference
    "${PYTHON:-python3}" -I scripts/sentencepiece_reference.py /tmp/rlx-spm-reference --train {{MODELS}}
    RLX_SPM_REFERENCE_DIR=/tmp/rlx-spm-reference cargo test -p rlx-models-core --test sentencepiece_parity -- --nocapture

# Parity vs upstream pocket_tts (tokens, per-frame backbone/EOS/latents, audio).
# Make REF with scripts/pocket_tts_reference.py in .venv-pocket first.
test-pocket-tts-parity REF DEVICE="cpu":
    RLX_POCKET_TTS_ROOT="$(cd "{{POCKET_TTS_DIR}}" && pwd)" RLX_POCKET_TTS_REFERENCE="$(cd "{{REF}}" && pwd)" \
    RLX_POCKET_TTS_DEVICE={{DEVICE}} \
        cargo test -p rlx-pocket-tts --release --features macos-gpu --test reference_parity -- --nocapture

# Voice-cloning parity (Mimi encoder + speaker projection) on a randomized-encoder
# checkpoint from scripts/pocket_tts_clone_reference.py.
test-pocket-tts-clone REF WAV LANG="english_2026-10" DEVICE="cpu":
    RLX_POCKET_TTS_CLONE_REFERENCE="$(cd "{{REF}}" && pwd)" RLX_POCKET_TTS_CLONE_WAV="$(cd "$(dirname "{{WAV}}")" && pwd)/$(basename "{{WAV}}")" \
    RLX_POCKET_TTS_TOKENIZER="$(cd "{{POCKET_TTS_DIR}}/languages/{{LANG}}" && pwd)/tokenizer.model" \
    RLX_POCKET_TTS_DEVICE={{DEVICE}} \
        cargo test -p rlx-pocket-tts --release --features macos-gpu --test clone_parity -- --nocapture

# Zonos v0.1 transformer (espeak → AR → DAC 44.1 kHz)
fetch-zonos:
    hf download Zyphra/Zonos-v0.1-transformer --local-dir weights/tts/zonos

zonos-demo TEXT="Hello from Zonos." OUT="zonos.wav" DEVICE="mlx":
    cargo run -p rlx-zonos --release --features "espeak,metal,mlx" -- \
        --text "{{TEXT}}" --device "{{DEVICE}}" --output "{{OUT}}"

zonos-whisper TEXT="Hello from Zonos.":
    RLX_TEXT="{{TEXT}}" RLX_MAX_TOKENS=256 cargo run -p rlx-zonos --release --example whisper_roundtrip --features "espeak,metal,mlx"

# Sentence across CPU/Metal/MLX (compiled backbone + DAC).
zonos-backends TEXT="The quick brown fox jumps over the lazy dog.":
    RLX_TEXT="{{TEXT}}" RLX_MAX_TOKENS=256 cargo run -p rlx-zonos --release --example backend_matrix --features "espeak,macos-gpu"

# Gepard (~556M) — Qwen3.5 FA backbone + NanoCodec FSQ @ 22.05 kHz
fetch-gepard:
    huggingface-cli download nineninesix/gepard-1.0 --local-dir weights/tts/gepard
    @echo "Also need nano_dec_1.89kbps.safetensors under weights/tts/gepard (see rlx-gepard README)."

gepard-demo TEXT="The quick brown fox jumps over the lazy dog." DEVICE="metal" OUT="/tmp/gepard_demo.wav":
    cargo run -p rlx-gepard --release --features macos-gpu -- \
        --weights weights/tts/gepard --text "{{TEXT}}" --device {{DEVICE}} --out "{{OUT}}"

gepard-whisper:
    cargo test -p rlx-gepard --release --features macos-gpu --test whisper_roundtrip test_gepard_whisper_fox -- --nocapture

gepard-whisper-long:
    cargo test -p rlx-gepard --release --features macos-gpu --test whisper_roundtrip test_gepard_whisper_long -- --nocapture

gepard-backends TEXT="The quick brown fox jumps over the lazy dog.":
    RLX_TEXT="{{TEXT}}" cargo run -p rlx-gepard --release --example backend_matrix --features all-backends

gepard-parity:
    cargo test -p rlx-gepard --release --features macos-gpu --test whisper_roundtrip test_gepard_compiled_cpu_prefill_parity -- --nocapture

gepard-bench DEVICE="metal" TEXT="The quick brown fox jumps over the lazy dog.":
    RLX_TEXT="{{TEXT}}" cargo run -p rlx-gepard --release --example bench_timing --features all-backends -- --device {{DEVICE}}

gepard-validate-cuda:
    bash scripts/gepard_cuda_validate.sh

# Sesame CSM-1B — Llama-3.2-1B + depth → Mimi @ 24 kHz
fetch-sesame:
    mkdir -p weights/tts/sesame
    .venv-hf/bin/hf download unsloth/csm-1b --local-dir weights/tts/sesame
    @echo "CSM weights in weights/tts/sesame (also need: just fetch-mimi)"

sesame TEXT="The quick brown fox jumps over the lazy dog." DEVICE="cpu" OUT="/tmp/sesame.wav" SEED="42":
    cargo run -p rlx-sesame --release --features macos-gpu -- \
        --model-dir weights/tts/sesame --mimi-dir .cache/mimi \
        --text "{{TEXT}}" --device {{DEVICE}} --seed {{SEED}} --output "{{OUT}}"

sesame-whisper:
    cargo test -p rlx-sesame --release --features macos-gpu --test whisper_roundtrip test_sesame_whisper_fox -- --nocapture

sesame-whisper-long:
    cargo test -p rlx-sesame --release --features macos-gpu --test whisper_roundtrip test_sesame_whisper_long -- --nocapture

# Mimi decode + Whisper across available backends (LM codes cached after first run).
sesame-backends TEXT="The quick brown fox jumps over the lazy dog.":
    RLX_TEXT="{{TEXT}}" cargo run -p rlx-sesame --release --example backend_matrix --features all-backends

sesame-backends-long:
    RLX_TEXT="The quick brown fox jumps over the lazy dog. Courage and kindness matter more than cleverness alone when people face hard times together and choose to help each other without waiting for perfect conditions." \
    RLX_CODES_CACHE=/tmp/sesame_long_codes.json \
    RLX_SEED="${RLX_SESAME_LONG_SEED:-42}" \
    cargo run -p rlx-sesame --release --example backend_matrix --features all-backends

# Sesame CUDA on the remote host — set RLX_CUDA_HOST (sync + fetch weights on remote + fox/long + cpu,cuda matrix).
sesame-validate-cuda:
    bash scripts/sesame_cuda_validate.sh --remote

# MioTTS-0.6B — Qwen3 LM + MioCodec (ORT) @ 24 kHz
fetch-miotts:
    mkdir -p weights/tts/miotts weights/tts/miocodec
    .venv-hf/bin/hf download Aratako/MioTTS-0.6B --local-dir weights/tts/miotts
    .venv-hf/bin/hf download Aratako/MioCodec-25Hz-24kHz --local-dir weights/tts/miocodec
    @echo "MioTTS in weights/tts/miotts + MioCodec in weights/tts/miocodec"
    @echo "Then: .venv-miotts/bin/python crates/rlx-miotts/scripts/export_miocodec_decode.py"

export-miocodec:
    .venv-miotts/bin/python crates/rlx-miotts/scripts/export_miocodec_decode.py

miotts TEXT="The quick brown fox jumps over the lazy dog." DEVICE="cpu" OUT="/tmp/miotts.wav" SEED="42" PRESET="en_female":
    cargo run -p rlx-miotts --release --features macos-gpu -- \
        --model-dir weights/tts/miotts --codec-dir weights/tts/miocodec \
        --text "{{TEXT}}" --device {{DEVICE}} --seed {{SEED}} --preset {{PRESET}} --output "{{OUT}}"

miotts-whisper:
    cargo test -p rlx-miotts --release --features macos-gpu --test whisper_roundtrip test_miotts_whisper_fox -- --nocapture

miotts-backends TEXT="The quick brown fox jumps over the lazy dog.":
    RLX_TEXT="{{TEXT}}" cargo run -p rlx-miotts --release --example backend_matrix --features all-backends

gepard-whisper-cuda-long:
    cargo run -p rlx-gepard --release --features nvidia-gpu -- \
        --weights weights/tts/gepard \
        --text "The quick brown fox jumps over the lazy dog. Courage and kindness matter more than cleverness alone when people face hard times together and choose to help each other without waiting for perfect conditions." \
        --device cuda --seed 4 --out /tmp/gepard_long_cuda.wav

parlertts-demo TEXT="Hello from Parler.":
    cargo run -p rlx-parlertts --release -- \
        --text "{{TEXT}}" \
        --voice "A clear female voice speaks slowly." \
        --output /tmp/parlertts_demo.wav

# MetaVoice-1B — first/second-stage eager + EnCodec on --device
metavoice-demo TEXT="The quick brown fox jumps over the lazy dog." DEVICE="metal":
    cargo run -p rlx-metavoice --release --features macos-gpu -- \
        --text "{{TEXT}}" --max-tokens 448 --device {{DEVICE}} --output /tmp/metavoice_demo.wav

metavoice-matrix:
    cargo run -p rlx-metavoice --release --example backend_matrix --features macos-gpu

# One-command demo after `just fetch-kokoro`
kokoro-demo:
    cargo run -p rlx-kokoro --release -- --text "Hello from Kokoro." --voice af_heart --out /tmp/kokoro_demo.wav

# StyleTTS2-family = Kokoro-82M thin facade (`rlx-styletts2` → native Kokoro)
styletts2 TEXT="The quick brown fox jumps over the lazy dog." DEVICE="cpu" OUT="/tmp/styletts2.wav" VOICE="af_heart":
    cargo run -p rlx-styletts2 --release --features macos-gpu -- \
        --text "{{TEXT}}" --voice "{{VOICE}}" --device {{DEVICE}} --output "{{OUT}}"

styletts2-whisper:
    cargo test -p rlx-styletts2 --release --features macos-gpu --test whisper_roundtrip test_styletts2_whisper_fox -- --nocapture

styletts2-backends TEXT="The quick brown fox jumps over the lazy dog.":
    RLX_TEXT="{{TEXT}}" cargo run -p rlx-styletts2 --release --example backend_matrix --features macos-gpu

# Supertonic-3 flow-matching TTS — https://huggingface.co/Supertone/supertonic-3
fetch-supertonic:
    cargo run -p rlx-supertonic --features hf-download --release -- --download

# One-command demo after `just fetch-supertonic`
supertonic-demo:
    cargo run -p rlx-supertonic --release -- --text "Hello from Supertonic." --voice F1 --out /tmp/supertonic_demo.wav

# LuxTTS voice-cloning TTS — https://huggingface.co/YatharthS/LuxTTS
# After downloading, export the Vocos spectral head once (needs a venv with `vocos onnxscript`):
#   python crates/rlx-luxtts/scripts/export_vocoder.py weights/tts/luxtts/vocoder/vocos.bin weights/tts/luxtts/onnx/vocoder_spec.onnx
luxtts-demo PROMPT_WAV PROMPT_TEXT TEXT:
    cargo run -p rlx-luxtts --release -- --prompt-wav "{{PROMPT_WAV}}" --prompt-text "{{PROMPT_TEXT}}" --text "{{TEXT}}" --out /tmp/luxtts_demo.wav

# F5-TTS voice cloning — https://huggingface.co/huggingfacess/F5-TTS-ONNX (weights CC-BY-NC)
# Needs F5_{Preprocess,Transformer,Decode}.onnx + vocab.txt in weights/tts/f5tts
fetch-f5tts:
    mkdir -p weights/tts/f5tts
    .venv-hf/bin/hf download huggingfacess/F5-TTS-ONNX --local-dir weights/tts/f5tts
    @echo "F5-TTS ONNX in weights/tts/f5tts (add vocab.txt from SWivid/F5-TTS if missing)"

f5tts TEXT="The quick brown fox jumps over the lazy dog." DEVICE="cpu" NFE="32" OUT="/tmp/f5tts.wav" REF="crates/rlx-f5tts/tests/fixtures/prompt.wav" REF_TEXT="Hello from Kokoro. This is a test of speech synthesis in Rust.":
    cargo run -p rlx-f5tts --release --features macos-gpu -- \
      --ref-wav "{{REF}}" --ref-text "{{REF_TEXT}}" --text "{{TEXT}}" \
      --nfe "{{NFE}}" --device "{{DEVICE}}" --out "{{OUT}}"

f5tts-whisper OUT="tmp/f5tts_wavs/validated.wav":
    mkdir -p tmp/f5tts_wavs
    RLX_F5TTS_DIR=weights/tts/f5tts RLX_WHISPER_DIR=.cache/whisper-base.en NFE=32 OUT="{{OUT}}" \
      cargo run -p rlx-f5tts --release --features macos-gpu --quiet --example native_clone

f5tts-backends TEXT="The quick brown fox jumps over the lazy dog.":
    RLX_TEXT="{{TEXT}}" RLX_NFE=32 cargo run -p rlx-f5tts --release --example backend_matrix --features macos-gpu

f5tts-demo REF_WAV REF_TEXT TEXT:
    cargo run -p rlx-f5tts --release --features macos-gpu -- \
      --ref-wav "{{REF_WAV}}" --ref-text "{{REF_TEXT}}" --text "{{TEXT}}" --nfe 32 --out /tmp/f5tts_demo.wav

# Piper VITS TTS — voices at https://huggingface.co/rhasspy/piper-voices (MIT)
# Place <voice>.onnx + <voice>.onnx.json in weights/tts/piper/
piper-demo:
    cargo run -p rlx-piper --release -- --text "The quick brown fox jumps over the lazy dog." --out /tmp/piper_demo.wav

piper-backends:
    RLX_PIPER_DETERMINISTIC=1 RLX_ITERS=1 cargo run -p rlx-piper --release --example backend_matrix --features macos-gpu -- weights/tts/piper

# ZipVoice voice cloning — k2-fsa/ZipVoice (Apache); reuses the LuxTTS runtime.
# Download zipvoice_distill/ + export vocoder (scripts/export_vocoder.py) into weights/tts/zipvoice-distill
zipvoice-demo REF_WAV REF_TEXT TEXT:
    cargo run -p rlx-zipvoice --release -- --prompt-wav "{{REF_WAV}}" --prompt-text "{{REF_TEXT}}" --text "{{TEXT}}" --out /tmp/zipvoice_demo.wav

# MOSS-TTS-Nano — OpenMOSS hierarchical AR codec-LM (Apache, 48kHz). See crate README
# for weights setup (2 HF repos + scripts/convert_tokenizer.py). --list-voices for voices.
fetch-moss-nano:
    mkdir -p weights/tts/moss-nano/codec
    .venv-hf/bin/hf download eugenehp/moss-nano moss-nano.rlxp --local-dir weights/tts/moss-nano
    @echo "MOSS-TTS-Nano in weights/tts/moss-nano (moss-nano.rlxp)"

export-moss-nano-rlxp DIR="weights/tts/moss-nano" OUT="weights/tts/moss-nano/moss-nano.rlxp":
    cargo run -p rlx-moss-nano --release -- --pack-rlxp --data "{{DIR}}" --out "{{OUT}}"

export-moss-nano-gguf DIR="weights/tts/moss-nano" OUT="weights/tts/moss-nano/moss-nano.gguf":
    cargo run -p rlx-moss-nano --release -- --pack-gguf --data "{{DIR}}" --out "{{OUT}}"

moss-nano TEXT="The quick brown fox jumps over the lazy dog." VOICE="Trump" DEVICE="cpu" OUT="/tmp/moss_nano.wav":
    cargo run -p rlx-moss-nano --release --features macos-gpu -- \
      --text "{{TEXT}}" --voice "{{VOICE}}" --device "{{DEVICE}}" --out "{{OUT}}"

moss-nano-whisper:
    cargo run -p rlx-moss-nano --release --features macos-gpu --quiet --example native_whisper

moss-nano-backends TEXT="The quick brown fox jumps over the lazy dog.":
    RLX_TEXT="{{TEXT}}" cargo run -p rlx-moss-nano --release --example backend_matrix --features macos-gpu

moss-nano-demo TEXT VOICE="Trump":
    cargo run -p rlx-moss-nano --release --features macos-gpu -- --text "{{TEXT}}" --voice "{{VOICE}}" --out /tmp/moss_nano_demo.wav

# Maya1 — expressive voice-design TTS (Llama-3B + SNAC, Apache). Reuses rlx-orpheus.
# Needs a Maya1 GGUF in weights/tts/maya1 + ORPHEUS_SNAC_PATH (see crate README).
maya1-demo TEXT DESC="Realistic female voice in her 20s with a British accent. Warm timbre, conversational pacing.":
    cargo run -p rlx-maya1 --release -- --description "{{DESC}}" --text "{{TEXT}}" --out /tmp/maya1_demo.wav

# MeloTTS — VITS2 multilingual TTS (MIT). Real inference via rlx-tiny-tts engine.
# ── sanoTTS (Root-A student stack, ~1.5M params) ────────────────────────────

# Fetch one sanoTTS voice package (default: the 1.46M English "amy").
fetch-sanotts PACK="amy-en-1p46m":
    mkdir -p weights/tts/sanotts
    .venv-hf/bin/hf download ampixa/sanoTTS --include '{{PACK}}/*' --local-dir weights/tts/sanotts
    @echo "sanoTTS voice in weights/tts/sanotts/{{PACK}}"

# Synthesize with sanoTTS. DEVICE: host|cpu|metal|mlx|cuda|rocm|gpu|vulkan|ane.
sanotts TEXT="Hello from a two megabyte voice." PACK="amy-en-1p46m" DEVICE="mlx":
    cargo run -p rlx-sanotts --release --features macos-gpu -- \
        say "{{TEXT}}" --voice-dir weights/tts/sanotts/{{PACK}} --device {{DEVICE}} \
        -o /tmp/sanotts_demo.wav

# Gate the port against upstream's pure-numpy reference on every available device.
test-sanotts-parity:
    cargo test -p rlx-sanotts --features metal,mlx --test reference_parity -- --nocapture

melotts-demo TEXT:
    cargo run -p rlx-melotts --release --features macos-gpu -- --text "{{TEXT}}" --out /tmp/melotts_demo.wav

# TinyTTS/MeloTTS cross-backend parity (cos≥0.95). Override: RLX_DEVICES=cpu,gpu
melotts-backends *ARGS:
    cargo run -p rlx-tiny-tts --release --example backend_matrix --features macos-gpu -- weights/tts/melotts {{ARGS}}

tiny-tts-backends *ARGS:
    cargo run -p rlx-tiny-tts --release --example backend_matrix --features macos-gpu -- weights/tts/tiny-tts-rlx {{ARGS}}

fetch-tiny-tts:
    mkdir -p weights/tts/tiny-tts-rlx
    .venv-hf/bin/hf download eugenehp/tiny-tts-rlx tiny-tts.rlxp --local-dir weights/tts/tiny-tts-rlx
    @echo "TinyTTS in weights/tts/tiny-tts-rlx (tiny-tts.rlxp)"

# MeloTTS shares the TinyTTS Hub pack (local symlink).
fetch-melotts: fetch-tiny-tts
    mkdir -p weights/tts
    ln -sfn tiny-tts-rlx weights/tts/melotts
    @echo "MeloTTS alias → weights/tts/melotts → tiny-tts-rlx"

# Pack TinyTTS/MeloTTS dir → official flat `.rlxp` (RLXPFLAT sidecars).
export-tiny-tts-rlxp DIR="weights/tts/tiny-tts-rlx" OUT="weights/tts/tiny-tts-rlx/tiny-tts.rlxp":
    cargo run -p rlx-tiny-tts --release --example pack_rlxp -- "{{DIR}}" "{{OUT}}"

# Legacy alias (same as export-tiny-tts-rlxp).
export-tiny-tts-rlxpack DIR="weights/tts/tiny-tts-rlx" OUT="weights/tts/tiny-tts-rlx/tiny-tts.rlxp":
    just export-tiny-tts-rlxp "{{DIR}}" "{{OUT}}"

# OpenVoice v2 — zero-shot cloning (MIT). MeloTTS base + ONNX tone-color converter.
openvoice-demo REF_WAV TEXT:
    cargo run -p rlx-openvoice --release -- --ref-wav "{{REF_WAV}}" --text "{{TEXT}}" --out /tmp/openvoice_demo.wav

# ChatterBox — Resemble AI 0.5B Llama T3 + S3Gen zero-shot cloning (MIT, native RLX).
fetch-chatterbox:
    mkdir -p weights/tts/chatterbox
    .venv-hf/bin/hf download synath/chatterbox-ONNX --local-dir weights/tts/chatterbox
    @echo "ChatterBox in weights/tts/chatterbox"

chatterbox TEXT="The quick brown fox jumps over the lazy dog." DEVICE="cpu" OUT="/tmp/chatterbox.wav" REF="crates/rlx-luxtts/tests/fixtures/prompt.wav":
    cargo run -p rlx-chatterbox --release --features macos-gpu -- \
        --ref-wav "{{REF}}" --text "{{TEXT}}" --device "{{DEVICE}}" --greedy --out "{{OUT}}"

chatterbox-whisper:
    cargo test -p rlx-chatterbox --release --features macos-gpu --test whisper_roundtrip test_chatterbox_whisper_fox -- --nocapture

chatterbox-backends TEXT="The quick brown fox jumps over the lazy dog.":
    RLX_TEXT="{{TEXT}}" cargo run -p rlx-chatterbox --release --example backend_matrix --features macos-gpu

chatterbox-demo REF_WAV TEXT:
    cargo run -p rlx-chatterbox --release --features macos-gpu -- --ref-wav "{{REF_WAV}}" --text "{{TEXT}}" --greedy --out /tmp/chatterbox_demo.wav

# Kyutai Mimi codec — https://huggingface.co/kyutai/mimi
fetch-mimi:
    cargo run -p rlx-mimi --features hf-download --release -- --fetch

# Kyutai TTS 1.6B — https://huggingface.co/kyutai/tts-1.6b-en_fr
fetch-kyutai-tts:
    cargo run -p rlx-kyutai-tts --features hf-download --release -- --fetch

kyutai-tts PROMPT="Hello from Kyutai." DEVICE="cpu" OUT="/tmp/kyutai_tts.wav":
    cargo run -p rlx-kyutai-tts --release --features "hf-download,macos-gpu" -- \
        --prompt "{{PROMPT}}" --device "{{DEVICE}}" --out-wav "{{OUT}}"

kyutai-tts-e2e:
    RLX_KYUTAI_TTS_E2E=1 cargo test -p rlx-kyutai-tts --release --features "hf-download,macos-gpu" --test whisper_validate -- --nocapture

# Descript Audio Codec — https://github.com/descriptinc/descript-audio-codec
fetch-dac MODEL="24khz":
    cargo run -p rlx-dac --features hf-download --release -- --fetch --model-type {{MODEL}}

dac *ARGS:
    cargo run -p rlx-dac --features hf-download --release -- {{ARGS}}

test-dac *ARGS:
    export RLX_DAC_DIR="${RLX_DAC_DIR:-.cache/dac/24khz}"
    cargo test -p rlx-dac --release -- {{ARGS}}

mimi *ARGS:
    cargo run -p rlx-mimi --features hf-download --release -- {{ARGS}}

fetch-tsac:
    cargo run -p rlx-tsac --features fetch --release -- --fetch

tsac *ARGS:
    cargo run -p rlx-tsac --features fetch --release -- {{ARGS}}

test-tsac *ARGS:
    export RLX_TSAC_DIR="${RLX_TSAC_DIR:-.cache/tsac}"
    cargo test -p rlx-tsac --release -- {{ARGS}}

bench-tsac-parity *ARGS:
    just fetch-tsac
    export RLX_TSAC_DIR="${RLX_TSAC_DIR:-.cache/tsac}"
    export RLX_TSAC_PARITY=1
    cargo test -p rlx-tsac --test bellard_parity --release --features "fetch,native-codec" -- --nocapture {{ARGS}}

bench-tsac-parity-example *ARGS:
    just fetch-tsac
    export RLX_TSAC_DIR="${RLX_TSAC_DIR:-.cache/tsac}"
    cargo run -p rlx-tsac --example bellard_parity_bench --release --features "fetch,native-codec" -- {{ARGS}}

test-mimi *ARGS:
    export RLX_MIMI_DIR="${RLX_MIMI_DIR:-.cache/mimi}"
    cargo test -p rlx-mimi --release -- {{ARGS}}

# HF transformers encode/decode parity (baked fixture on 24 kHz ask_not.wav)
test-mimi-hf *ARGS:
    python3 scripts/mimi_hf_parity.py \
      --wav crates/rlx-qwen3-tts/examples/audio/ask_not.wav \
      --out crates/rlx-mimi/tests/fixtures/hf_ask_not.json
    export RLX_MIMI_DIR="${RLX_MIMI_DIR:-.cache/mimi}"
    cargo test -p rlx-mimi --test hf_parity --release -- --nocapture {{ARGS}}

test-mimi-whisper *ARGS:
    just fetch-mimi
    bash scripts/fetch_whisper_bench.sh
    export RLX_MIMI_DIR="${RLX_MIMI_DIR:-.cache/mimi}"
    cargo test -p rlx-mimi --test whisper_roundtrip --release -- --nocapture {{ARGS}}

# Kyutai Moshi speech-to-speech — https://huggingface.co/kyutai/moshiko-mlx-bf16
fetch-moshi:
    cargo run -p rlx-moshi --features hf-download --release -- --fetch

fetch-moshi-q8:
    cargo run -p rlx-moshi --features hf-download --release -- --fetch --checkpoint q8

fetch-moshi-q4:
    cargo run -p rlx-moshi --features hf-download --release -- --fetch --checkpoint q4

fetch-moshi-mlx-bf16:
    cargo run -p rlx-moshi --features hf-download --release -- --fetch --checkpoint mlx-bf16

fetch-moshika:
    cargo run -p rlx-moshi --features hf-download --release -- --fetch --variant moshika-one-way

fetch-moshika-q4:
    cargo run -p rlx-moshi --features hf-download --release -- --fetch --variant moshika-one-way --checkpoint q4

fetch-moshika-mlx-bf16:
    cargo run -p rlx-moshi --features hf-download --release -- --fetch --variant moshika-one-way --checkpoint mlx-bf16

moshi *ARGS:
    cargo run -p rlx-moshi --features "hf-download,gpu-lm,compiled-lm,mlx-lm,metal" --release -- {{ARGS}}

# Audio-to-audio voice chat with Moshi (one full-duplex model — no ASR/LLM/TTS).
# Batch: drive Moshi from a WAV, write its spoken reply. Needs full-duplex weights
# + Mimi: `just fetch-mimi && just fetch-moshi` (or fetch-moshi-q8 + RLX_MOSHI_CHECKPOINT=q8).
moshi-voice-chat *ARGS:
    cargo run --release -p rlx-moshi --features "macos-gpu,hf-download" \
      --example moshi_voice_chat -- --device metal {{ARGS}}

# Live mic ↔ Moshi ↔ speaker, full-duplex. USE HEADPHONES (Moshi hears the mic
# continuously). Needs a GPU for real-time (7B @ 12.5 Hz).
moshi-voice-chat-mic *ARGS:
    cargo run --release -p rlx-moshi --features "macos-gpu,hf-download,mic" \
      --example moshi_voice_chat -- --device metal --mic {{ARGS}}

test-moshi *ARGS:
    export RLX_MOSHI_DIR="${RLX_MOSHI_DIR:-.cache/moshiko}"
    export RLX_MIMI_DIR="${RLX_MIMI_DIR:-.cache/mimi}"
    cargo test -p rlx-moshi --release -- {{ARGS}}

test-moshi-weights *ARGS:
    export RLX_MOSHI_DIR="${RLX_MOSHI_DIR:-.cache/moshiko}"
    cargo test -p rlx-moshi --test weight_keys --release -- --nocapture {{ARGS}}

test-moshi-e2e *ARGS:
    just fetch-moshi
    just fetch-mimi
    export RLX_MOSHI_DIR="${RLX_MOSHI_DIR:-.cache/moshiko}"
    export RLX_MIMI_DIR="${RLX_MIMI_DIR:-.cache/mimi}"
    cargo test -p rlx-moshi --release -- --nocapture {{ARGS}}

test-moshi-stream-whisper *ARGS:
    just fetch-moshi
    just fetch-mimi
    bash scripts/fetch_whisper_bench.sh 2>/dev/null || just fetch-whisper-base
    export RLX_MOSHI_DIR="${RLX_MOSHI_DIR:-.cache/moshiko}"
    export RLX_MIMI_DIR="${RLX_MIMI_DIR:-.cache/mimi}"
    export RLX_MOSHI_STREAM_E2E=1
    cargo test -p rlx-moshi --test stream_whisper_roundtrip --features all-backends --release -- --nocapture {{ARGS}}

moshi-ws *ARGS:
    cargo run -p rlx-moshi --example ws_server --features "ws-server,hf-download,all-backends" --release -- {{ARGS}}

# Orpheus TTS — unsloth/orpheus-3b-0.1-ft-GGUF (Q4_K_M default)
# Writes /tmp/rlx-weights/orpheus/… and links into weights/tts/orpheus/.
fetch-orpheus QUANT="Q4_K_M":
    cargo run -p rlx-orpheus --features "llama,hf-download" --release -- \
      --download-orpheus --quant {{QUANT}}
    mkdir -p weights/tts/orpheus
    ln -sfn /tmp/rlx-weights/orpheus/orpheus-3b-0.1-ft-{{QUANT}}.gguf \
        weights/tts/orpheus/orpheus-3b-0.1-ft-{{QUANT}}.gguf
    @echo "Orpheus GGUF → weights/tts/orpheus/orpheus-3b-0.1-ft-{{QUANT}}.gguf"

# Prefer already-exported decoder under weights/tts/snac_24khz when present.
fetch-orpheus-snac:
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p weights/tts/snac /tmp/rlx-weights/snac
    if [[ -f weights/tts/snac_24khz/snac_24khz_decoder.safetensors ]]; then
      ln -sfn "$(pwd)/weights/tts/snac_24khz/snac_24khz_decoder.safetensors" \
          weights/tts/snac/snac_24khz_decoder.safetensors
      ln -sfn "$(pwd)/weights/tts/snac_24khz/snac_24khz_decoder.safetensors" \
          /tmp/rlx-weights/snac/snac_24khz_decoder.safetensors
      echo "SNAC decoder → weights/tts/snac/ (from snac_24khz)"
    else
      cargo run -p rlx-orpheus --features "llama,hf-download" --release -- --download-snac
      just export-orpheus-snac
      ln -sfn /tmp/rlx-weights/snac/snac_24khz_decoder.safetensors \
          weights/tts/snac/snac_24khz_decoder.safetensors
    fi

export-orpheus-snac OUT="/tmp/rlx-weights/snac":
    python3 scripts/export_snac_decoder.py --out {{OUT}}

export-orpheus-audio-assets:
    export ORPHEUS_SNAC_PATH="${ORPHEUS_SNAC_PATH:-/tmp/rlx-weights/snac/snac_24khz_decoder.safetensors}"
    test -f "$ORPHEUS_SNAC_PATH" || { echo "missing SNAC — run \`just export-orpheus-snac\`" >&2; exit 1; }
    cargo run -p rlx-orpheus --example export_audio_assets --release --features "llama,coreml,metal"

orpheus-coreml-demo: fetch-orpheus fetch-orpheus-snac export-orpheus-snac
    export ORPHEUS_SNAC_PATH="/tmp/rlx-weights/snac/snac_24khz_decoder.safetensors"
    cargo run -p rlx-orpheus --release --features "llama,coreml" -- \
      --weights /tmp/rlx-weights/orpheus/orpheus-3b-0.1-ft-Q4_K_M.gguf \
      --device coreml \
      --text "Hello from RLX on CoreML." \
      --voice tara \
      --max-tokens 120 \
      --out /tmp/orpheus-coreml-demo.wav

orpheus *ARGS:
    cargo run -p rlx-orpheus --release -- {{ARGS}}

orpheus-demo: fetch-orpheus fetch-orpheus-snac
    #!/usr/bin/env bash
    set -euo pipefail
    export ORPHEUS_SNAC_PATH="/tmp/rlx-weights/snac/snac_24khz_decoder.safetensors"
    just orpheus -- \
      --weights /tmp/rlx-weights/orpheus/orpheus-3b-0.1-ft-Q4_K_M.gguf \
      --text "Hello from RLX Orpheus." \
      --voice tara \
      --device auto \
      --out /tmp/orpheus-demo.wav

orpheus-wgpu-demo: fetch-orpheus fetch-orpheus-snac
    #!/usr/bin/env bash
    set -euo pipefail
    export ORPHEUS_SNAC_PATH="/tmp/rlx-weights/snac/snac_24khz_decoder.safetensors"
    cargo run -p rlx-orpheus --release --features "llama,gpu" -- \
      --weights /tmp/rlx-weights/orpheus/orpheus-3b-0.1-ft-Q4_K_M.gguf \
      --text "Hello from RLX on wgpu." \
      --voice tara \
      --device gpu \
      --max-tokens 120 \
      --out /tmp/orpheus-wgpu-demo.wav

# Encode reference WAV -> JSON for Orpheus zero-shot clone (needs Python snac).
orpheus-encode-ref WAV TRANSCRIPT OUT="/tmp/jfk_orpheus_ref.json":
    python3 scripts/orpheus_encode_reference.py --wav "{{WAV}}" --transcript "{{TRANSCRIPT}}" --out "{{OUT}}"

# Voice clone walkthrough (pretrained GGUF — set ORPHEUS_PRETRAINED_GGUF).
orpheus-voice-clone REF_JSON="/tmp/jfk_orpheus_ref.json" *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    export ORPHEUS_SNAC_PATH="${ORPHEUS_SNAC_PATH:-/tmp/rlx-weights/snac/snac_24khz_decoder.safetensors}"
    test -f "$ORPHEUS_SNAC_PATH" || { echo "missing SNAC — run \`just fetch-orpheus-snac\`" >&2; exit 1; }
    cargo run -p rlx-orpheus --example voice_clone --release --features macos-gpu -- \
      --ref-json "{{REF_JSON}}" {{ARGS}}

test-orpheus *ARGS:
    cargo test -p rlx-orpheus --release -- {{ARGS}}

test-orpheus-whisper *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    just fetch-whisper 2>/dev/null || true
    export ORPHEUS_SNAC_PATH="${ORPHEUS_SNAC_PATH:-/tmp/rlx-weights/snac/snac_24khz_decoder.safetensors}"
    test -f "$ORPHEUS_SNAC_PATH" || { echo "missing SNAC — run \`just fetch-orpheus-snac\`" >&2; exit 1; }
    cargo test -p rlx-orpheus --test whisper_roundtrip --features llama --release golden_codec_intelligible_via_whisper -- --nocapture {{ARGS}}

test-orpheus-whisper-e2e *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    just fetch-whisper 2>/dev/null || true
    export ORPHEUS_SNAC_PATH="${ORPHEUS_SNAC_PATH:-/tmp/rlx-weights/snac/snac_24khz_decoder.safetensors}"
    export ORPHEUS_GGUF_PATH="${ORPHEUS_GGUF_PATH:-/tmp/rlx-weights/orpheus/orpheus-3b-0.1-ft-Q4_K_M.gguf}"
    export ORPHEUS_WHISPER_E2E=1
    test -f "$ORPHEUS_GGUF_PATH" || { echo "missing Orpheus GGUF — run \`just fetch-orpheus\`" >&2; exit 1; }
    test -f "$ORPHEUS_SNAC_PATH" || { echo "missing SNAC — run \`just fetch-orpheus-snac\`" >&2; exit 1; }
    cargo test -p rlx-orpheus --test whisper_roundtrip --features "llama,metal" --release roundtrip_text_via_whisper_e2e -- --ignored --nocapture {{ARGS}}

test-orpheus-backends-whisper *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    just fetch-whisper 2>/dev/null || true
    export ORPHEUS_SNAC_PATH="${ORPHEUS_SNAC_PATH:-/tmp/rlx-weights/snac/snac_24khz_decoder.safetensors}"
    export ORPHEUS_GGUF_PATH="${ORPHEUS_GGUF_PATH:-/tmp/rlx-weights/orpheus/orpheus-3b-0.1-ft-Q4_K_M.gguf}"
    test -f "$ORPHEUS_SNAC_PATH" || { echo "missing SNAC — run \`just fetch-orpheus-snac\`" >&2; exit 1; }
    test -f "$ORPHEUS_GGUF_PATH" || { echo "missing Orpheus GGUF — run \`just fetch-orpheus\`" >&2; exit 1; }
    cargo test -p rlx-orpheus --test backends_whisper --features all-backends --release -- --nocapture {{ARGS}}

bench-orpheus *ARGS:
    cargo run -p rlx-orpheus --example tts_bench --release --features macos-gpu -- {{ARGS}}

bench-orpheus-all-devices *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    just fetch-whisper 2>/dev/null || true
    just bench-orpheus -- --devices all --whisper {{ARGS}}

bench-orpheus-voice-clone *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    just fetch-whisper 2>/dev/null || true
    export ORPHEUS_SNAC_PATH="${ORPHEUS_SNAC_PATH:-/tmp/rlx-weights/snac/snac_24khz_decoder.safetensors}"
    export ORPHEUS_CLONE_REF_JSON="${ORPHEUS_CLONE_REF_JSON:-/tmp/jfk_orpheus_ref.json}"
    test -f "$ORPHEUS_SNAC_PATH" || { echo "missing SNAC" >&2; exit 1; }
    test -f "$ORPHEUS_CLONE_REF_JSON" || { echo "missing ref JSON — run \`just orpheus-encode-ref …\`" >&2; exit 1; }
    just bench-orpheus -- --devices all --voice-clone --whisper --clone-ref "$ORPHEUS_CLONE_REF_JSON" {{ARGS}}

# Generate demo WAVs (short/long voices + optional clone from jfk_ref.json in ORPHEUS_DEMO_DIR).
orpheus-demos *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    export ORPHEUS_GGUF_PATH="${ORPHEUS_GGUF_PATH:-/tmp/rlx-weights/orpheus/orpheus-3b-0.1-ft-Q4_K_M.gguf}"
    export ORPHEUS_SNAC_PATH="${ORPHEUS_SNAC_PATH:-/tmp/rlx-weights/snac/snac_24khz_decoder.safetensors}"
    export ORPHEUS_DEMO_DIR="${ORPHEUS_DEMO_DIR:-/tmp/orpheus-demos}"
    test -f "$ORPHEUS_GGUF_PATH" || { echo "missing Orpheus GGUF — run \`just fetch-orpheus\`" >&2; exit 1; }
    test -f "$ORPHEUS_SNAC_PATH" || { echo "missing SNAC — export with scripts/export_snac_decoder.py" >&2; exit 1; }
    cargo run -p rlx-orpheus --example batch_demos --release --features macos-gpu -- {{ARGS}}

test-orpheus-clone-whisper *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    export ORPHEUS_CLONE_BENCH=1
    just test-orpheus-backends-whisper voice_clone_whisper -- --ignored --nocapture {{ARGS}}

# Re-export Kitten ONNX → RLX bundle (graph.json + weights.safetensors).
# Set KITTEN_ONNX_PATH to override the default HF cache snapshot.
export-kitten-rlx-bundle:
    #!/usr/bin/env bash
    set -euo pipefail
    ONNX="${KITTEN_ONNX_PATH:-$HOME/.cache/huggingface/hub/models--KittenML--kitten-tts-mini-0.8/snapshots/c02725660cea441db4c383af69f1f26f5cd00947/kitten_tts_mini_v0_8.onnx}"
    OUT="crates/kitten_tts_mini_rlx/weights/rlx_bundle"
    test -f "$ONNX" || { echo "missing ONNX: $ONNX (set KITTEN_ONNX_PATH)" >&2; exit 1; }
    python3 scripts/export_kitten_rlx_bundle.py "$ONNX" "$OUT"

# Decompose ONNX → native Rust graph + model.safetensors (no graph.json at runtime).
export-kitten-native-weights:
    #!/usr/bin/env bash
    set -euo pipefail
    just export-kitten-rlx-bundle
    cargo build -p rlx-onnx-decompose --release
    rlx-onnx-decompose --bundle crates/kitten_tts_mini_rlx/weights/rlx_bundle \
      -o crates/kitten_tts_mini_rlx --crate-name kitten_tts_mini_rlx \
      --seq-len 128 --max-samples 48000

# Optional GGUF weight container (requires: pip install gguf safetensors numpy in a venv).
export-kitten-gguf:
    #!/usr/bin/env bash
    set -euo pipefail
    test -f crates/kitten_tts_mini_rlx/weights/model.safetensors || just export-kitten-native-weights
    python3 -c "import gguf" 2>/dev/null || {
      echo "install: python3 -m venv .venv-kitten && .venv-kitten/bin/pip install gguf safetensors numpy" >&2
      exit 1
    }
    python3 scripts/onnx_decompose_to_gguf.py \
      crates/kitten_tts_mini_rlx/weights/model.safetensors \
      crates/kitten_tts_mini_rlx/weights/model.gguf

test-kitten-native-compile:
    KITTEN_RLX_WEIGHTS=crates/kitten_tts_mini_rlx/weights \
      cargo run -p kitten_tts_mini_rlx --example native_weights_compile_check --release --features native

# Ensure the private RLX TTS bundle lives under weights/tts/rlx-tts (gitignored).
# Optional: just tts-prepare SRC=/path/to/bundle
tts-prepare SRC="":
    #!/usr/bin/env bash
    set -euo pipefail
    dest="weights/tts/rlx-tts"
    mkdir -p "$dest"
    if [[ -n "{{SRC}}" ]]; then
      src="{{SRC}}"
      echo "syncing $src → $dest"
      rsync -a --delete "$src"/ "$dest"/
    fi
    if [[ -f "$dest/gryphon.cfg" && ! -f "$dest/post.cfg" ]]; then
      cp "$dest/gryphon.cfg" "$dest/post.cfg"
    fi
    rm -f "$dest/gryphon.cfg"
    # Drop reference-compare fixtures and unused frontend blobs if present.
    rm -rf "$dest/fixtures"
    rm -f "$dest/.DS_Store" "$dest/frontend.cfg" "$dest/gryphon.cfg"
    rm -f "$dest/frontend/gprm" "$dest/frontend/g2p_seq2seq.bin" \
      "$dest/frontend/g2p_seq2seq.arch.json" "$dest/frontend/g2p_seq2seq.stack.json" \
      "$dest/frontend/g2p_seq2seq.inventory.json" "$dest/frontend/g2p_seq2seq.meta.json" \
      "$dest/frontend/phbk" "$dest/frontend/phonetic/to_xsampa.json" \
      "$dest/frontend/phonetic/symbols.json"
    rm -rf "$dest"/.rlx-extracted-*
    rm -rf .cache/simone-rlx
    if [[ -f "$dest/manifest.json" ]]; then
      cargo run -p rlx-tts --quiet -- --sanitize-manifest "$dest/manifest.json"
    fi
    mkdir -p .cache
    ln -sfn ../weights/tts/rlx-tts .cache/rlx-tts
    if [[ -f "$dest/rlx-tts.gguf" ]]; then
      echo "RLX TTS bundle ready (GGUF): $dest/rlx-tts.gguf ($(du -sh "$dest/rlx-tts.gguf" | awk '{print $1}'))"
    else
      test -f "$dest/manifest.json"
      test -f "$dest/encoder.safetensors"
      test -f "$dest/decoder.safetensors"
      test -f "$dest/wavernn.safetensors"
      echo "RLX TTS bundle ready: $dest ($(du -sh "$dest" | awk '{print $1}'))"
    fi

# Drop loose assets once rlx-tts.rlxp (or legacy gguf) exists.
tts-pack-only:
    #!/usr/bin/env bash
    set -euo pipefail
    dest="weights/tts/rlx-tts"
    if [[ -f "$dest/rlx-tts.rlxp" ]]; then
      keep="rlx-tts.rlxp"
    elif [[ -f "$dest/rlx-tts.gguf" ]]; then
      keep="rlx-tts.gguf"
    else
      echo "missing $dest/rlx-tts.rlxp — run just export-rlx-tts-rlxp first" >&2
      exit 1
    fi
    find "$dest" -mindepth 1 -maxdepth 1 ! -name "$keep" ! -name 'README.md' ! -name 'LICENSE' ! -name '.gitattributes' -exec rm -rf {} +
    echo "kept $dest/$keep ($(du -sh "$dest/$keep" | awk '{print $1}'))"

export-rlx-tts-rlxp BUNDLE="weights/tts/rlx-tts" OUT="":
    #!/usr/bin/env bash
    set -euo pipefail
    out="{{OUT}}"
    if [[ -z "$out" ]]; then
      cargo run -p rlx-tts --release -- --pack-rlxp --bundle "{{BUNDLE}}"
    else
      cargo run -p rlx-tts --release -- --pack-rlxp --bundle "{{BUNDLE}}" --out "$out"
    fi

fetch-rlx-tts:
    mkdir -p weights/tts/rlx-tts
    .venv-hf/bin/hf download eugenehp/rlx-tts rlx-tts.rlxp --local-dir weights/tts/rlx-tts
    @echo "RLX TTS in weights/tts/rlx-tts (rlx-tts.rlxp)"

# Pack directory bundle → single runnable GGUF (legacy). Pure Rust — no Python.
export-rlx-tts-gguf BUNDLE="weights/tts/rlx-tts" OUT="":
    #!/usr/bin/env bash
    set -euo pipefail
    out="{{OUT}}"
    if [[ -z "$out" ]]; then
      cargo run -p rlx-tts --release -- --pack-gguf --bundle "{{BUNDLE}}"
    else
      cargo run -p rlx-tts --release -- --pack-gguf --bundle "{{BUNDLE}}" --out "$out"
    fi

# Alias
tts-extract *ARGS:
    just tts-prepare {{ARGS}}

tts-native *ARGS:
    cargo run -p rlx-tts --release -- {{ARGS}}

tts-probe:
    cargo run -p rlx-tts --release -- --probe-bundle

tts-demo:
    cargo run -p rlx-tts --release -- --text "Hello from RLX." --out /tmp/rlx_tts_demo.wav

test-tts *ARGS:
    cargo test -p rlx-tts --release -- {{ARGS}}

kittentts *ARGS:
    RLX_KITTENTTS_DIR=${RLX_KITTENTTS_DIR:-.cache/kittentts-mini-0.8} \
    just run-bin rlx-kittentts rlx-kittentts {{ARGS}}

# One-command demo after `just fetch-kittentts`
kittentts-demo:
    just kittentts --ipa "həˈloʊ" --voice Jasper --out-wav /tmp/kittentts_demo.wav

# Long IPA sentence (~5 s) — catches silent/empty WAV regressions
kittentts-long-demo:
    #!/usr/bin/env bash
    set -euo pipefail
    IPA='ðɪs ɪz ə lɔŋɡɚ sɛntəns fɔɹ tɛstɪŋ ðə kɪtən tɛkst tə spitʃ sɪstəm ɪn ɹʌst'
    RLX_KITTENTTS_DIR="${RLX_KITTENTTS_DIR:-.cache/kittentts-mini-0.8}" \
    cargo run -p rlx-kittentts --bin rlx-kittentts --release -- \
      --ipa "$IPA" --voice Jasper --out-wav /tmp/kittentts_long_demo.wav

kittentts-voices:
    just kittentts --list-voices

# Plain English via espeak-ng (build with --features espeak)
kittentts-text-demo:
    #!/usr/bin/env bash
    set -euo pipefail
    TEXT='This is a longer sentence for testing the kitten text to speech system.'
    RLX_KITTENTTS_DIR="${RLX_KITTENTTS_DIR:-.cache/kittentts-mini-0.8}" \
    cargo run -p rlx-kittentts --features espeak --bin rlx-kittentts --release -- \
      --text "$TEXT" --voice Jasper --out-wav /tmp/kittentts_text_demo.wav

fetch-kittentts-whisper:
    just fetch-whisper-base

test-kittentts-native *ARGS:
    cargo test -p rlx-kittentts --features native --release --test native_smoke -- {{ARGS}}

test-kittentts-native-speed *ARGS:
    cargo test -p rlx-kittentts --features "native-fast" --release --test native_infer_speed -- {{ARGS}}

# Short+long IPA × every available RLX backend (RTF = wall/audio).
# NVIDIA: `just features=native,gpu,cuda,vulkan bench-kittentts-backends`
bench-kittentts-backends *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    feats="{{features}}"
    if [[ -z "$feats" ]]; then
      case "$(uname -s)" in
        Darwin) feats="native,macos-gpu" ;;
        *)      feats="native,gpu,cuda,vulkan" ;;
      esac
    fi
    cargo test -p rlx-kittentts --features "$feats" --release \
      --test native_backend_bench -- --nocapture --test-threads=1 {{ARGS}}

# Production vs legacy native RAM/timing (macOS: `/usr/bin/time -l` peak RSS)
bench-kittentts-native-alloc PHRASE="hello":
    KITTEN_RLX_SKIP_FUSION=1 KITTEN_RLX_PREFER_METAL=0 ./scripts/bench_kitten_native_alloc.sh {{PHRASE}}

# Native weights-only vs RLX bundle
test-kittentts-native-weights-parity *ARGS:
    cargo test -p rlx-kittentts --features native --release --test native_weights_parity -- {{ARGS}}

# Fetch (if needed) + unit tests + native E2E synthesis
test-kittentts-e2e *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ ! -f .cache/kittentts-mini-0.8/config.json ]]; then
      just fetch-kittentts
    fi
    cargo test -p rlx-kittentts --features "hf-download" --release -- {{ARGS}}
    just kittentts-demo
    just kittentts-long-demo
    python3 -c "import struct,sys; p='/tmp/kittentts_long_demo.wav'; f=open(p,'rb'); f.read(44); d=f.read(); n=len(d)//2; peak=max(abs(struct.unpack('<h',d[i:i+2])[0])/32768) for i in range(0,len(d)-1,2)); assert n>=80000 and peak>=1e-3, f'long demo failed: {n} samples peak={peak:.2e}'; print(f'long demo ok: {n} samples peak={peak:.3f}')"
    just kittentts-text-demo
    if [[ -f crates/kitten_tts_mini_rlx/weights/model.safetensors || -f crates/kitten_tts_mini_rlx/weights/rlx_bundle/graph.json ]]; then
      just test-kittentts-native-weights-parity
      just test-kittentts-native {{ARGS}}
      cargo run -p rlx-kittentts --features native --release -- \
        --native --ipa "ðɪs ɪz ə lɔŋɡɚ sɛntəns fɔɹ tɛstɪŋ ðə kɪtən tɛkst tə spitʃ sɪstəm ɪn ɹʌst" \
        --voice Jasper --seq-len 256 --max-waveform-samples 200000 \
        --out-wav /tmp/kittentts_native_e2e.wav
    fi

fetch-voxtral-tts:
    cargo run -p rlx-models --example voxtral_tts_download --features hf-download --release

# Docker-only vLLM-Omni reference (parity export). Inference/tokenization are native Rust.
voxtral-tts-docker-tools-build:
    bash docker/voxtral-tts/run-tools.sh build

voxtral-tts-docker-ref-build:
    bash docker/voxtral-tts/run-ref.sh build

voxtral-tts-prepare-voices:
    RLX_VOXTRAL_TTS_DIR=${RLX_VOXTRAL_TTS_DIR:-.cache/voxtral/Voxtral-4B-TTS-2603} \
    just run-bin rlx-voxtral-tts rlx-voxtral-tts -- --model-dir ${RLX_VOXTRAL_TTS_DIR:-.cache/voxtral/Voxtral-4B-TTS-2603} --convert-voices

voxtral-tts-tokenize *ARGS:
    # Native Tekken tokenization. Env: RLX_VOXTRAL_TTS_TEXT, RLX_VOXTRAL_TTS_VOICE, RLX_VOXTRAL_TTS_OUT
    RLX_VOXTRAL_TTS_DIR=${RLX_VOXTRAL_TTS_DIR:-.cache/voxtral/Voxtral-4B-TTS-2603} \
    just run-bin rlx-voxtral-tts rlx-voxtral-tts -- \
      --model-dir ${RLX_VOXTRAL_TTS_DIR:-.cache/voxtral/Voxtral-4B-TTS-2603} \
      --text "${RLX_VOXTRAL_TTS_TEXT:-Hello}" \
      --voice "${RLX_VOXTRAL_TTS_VOICE:-neutral_female}" \
      --write-prompt-tokens "${RLX_VOXTRAL_TTS_OUT:-.cache/voxtral/tts/prompt_tokens.txt}" \
      --tokenize-only {{ARGS}}

voxtral-tts-train-encoder *ARGS:
    cargo run -p rlx-voxtral-tts-train --bin rlx-voxtral-tts-train --release -- encoder {{ARGS}}

voxtral-tts-bench-encoder *ARGS:
    # Per-backend forward/backward compile+run matrix (writes .cache/voxtral/bench-out/encoder-matrix.json)
    cargo run -p rlx-voxtral-tts-train --bin bench-encoder --features metal --release {{ARGS}}

voxtral-tts-train-encoder-50ep *ARGS:
    # 50-epoch JFK encoder train: full metrics report, checkpoint every 5 epochs.
    RLX_VOXTRAL_TTS_DIR=${RLX_VOXTRAL_TTS_DIR:-.cache/voxtral/Voxtral-4B-TTS-2603} \
    bash -lc '\
      set -euo pipefail; \
      OUT=".cache/voxtral/train/encoder-50ep"; \
      WAV=".cache/voxtral/jfk/wavs"; \
      MAN=".cache/voxtral/jfk/manifest.json"; \
      EVAL="${EVAL_WAV:-{{jfk_ref_wav}}}"; \
      EPOCHS="${EPOCHS:-50}"; \
      STEPS="${STEPS_PER_EPOCH:-40}"; \
      CKPT_EPOCH="${CHECKPOINT_EVERY_EPOCH:-5}"; \
      EARLY_STOP="${EARLY_STOP_PATIENCE:-5}"; \
      LOW_VRAM=1 USE_DISCRIMINATOR=0 USE_ASR=0 EARLY_STOP_PATIENCE="$EARLY_STOP" \
      cargo run -p rlx-voxtral-tts-train --bin rlx-voxtral-tts-train --features metal --release -- encoder \
        --model-dir "$RLX_VOXTRAL_TTS_DIR" --wav-dir "$WAV" --manifest "$MAN" --out-dir "$OUT" \
        --eval-wav "$EVAL" --checkpoint-every-epoch "$CKPT_EPOCH" \
        --epochs "$EPOCHS" --steps-per-epoch "$STEPS" --device metal {{ARGS}} \
    '

voxtral-tts-train-encoder-bench *ARGS:
    # Timed encoder train on JFK clips with epoch checkpoints + JSON report (ablation-friendly).
    # Env: EPOCHS STEPS_PER_EPOCH CHECKPOINT_EVERY_EPOCH EVAL_WAV
    RLX_VOXTRAL_TTS_DIR=${RLX_VOXTRAL_TTS_DIR:-.cache/voxtral/Voxtral-4B-TTS-2603} \
    bash -lc '\
      set -euo pipefail; \
      OUT=".cache/voxtral/train/encoder-bench"; \
      WAV=".cache/voxtral/jfk/wavs"; \
      MAN=".cache/voxtral/jfk/manifest.json"; \
      EVAL="${EVAL_WAV:-{{jfk_ref_wav}}}"; \
      EPOCHS="${EPOCHS:-5}"; \
      STEPS="${STEPS_PER_EPOCH:-40}"; \
      CKPT_EPOCH="${CHECKPOINT_EVERY_EPOCH:-1}"; \
      EARLY_STOP="${EARLY_STOP_PATIENCE:-0}"; \
      LOW_VRAM=1 USE_DISCRIMINATOR=0 USE_ASR=0 EARLY_STOP_PATIENCE="$EARLY_STOP" \
      cargo run -p rlx-voxtral-tts-train --bin rlx-voxtral-tts-train --features metal --release -- encoder \
        --model-dir "$RLX_VOXTRAL_TTS_DIR" --wav-dir "$WAV" --manifest "$MAN" --out-dir "$OUT" \
        --eval-wav "$EVAL" --checkpoint-every-epoch "$CKPT_EPOCH" \
        --epochs "$EPOCHS" --steps-per-epoch "$STEPS" --device metal {{ARGS}} \
    '

voxtral-tts-train-encoder-low-vram *ARGS:
    LOW_VRAM=1 USE_DISCRIMINATOR=0 cargo run -p rlx-voxtral-tts-train --release -- encoder {{ARGS}}

voxtral-tts-clone-retrain *ARGS:
    # Full clone-quality retrain: encoder (early stop, wd=0) → LoRA (rank 16) → inject → rig.
    # Env: RLX_VOXTRAL_TTS_DIR EVAL_WAV (default jfk_0020)
    RLX_VOXTRAL_TTS_DIR=${RLX_VOXTRAL_TTS_DIR:-.cache/voxtral/Voxtral-4B-TTS-2603} \
    bash -lc '\
      set -euo pipefail; \
      ROOT=".cache/voxtral/train/clone-v2"; \
      WAV=".cache/voxtral/jfk/wavs"; \
      MAN=".cache/voxtral/jfk/manifest.json"; \
      EVAL="${EVAL_WAV:-{{jfk_ref_wav}}}"; \
      CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/rlx-voxtral-build}"; \
      export CARGO_TARGET_DIR; \
      if [ "${SKIP_ENCODER:-0}" != "1" ]; then \
        echo "=== Phase 1: encoder ==="; \
        LOW_VRAM=1 USE_DISCRIMINATOR=0 USE_ASR=0 WEIGHT_DECAY=0 \
        EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-5}" EVAL_WAV="$EVAL" \
        EPOCHS="${ENCODER_EPOCHS:-20}" STEPS_PER_EPOCH="${ENCODER_STEPS:-40}" \
        cargo run -p rlx-voxtral-tts-train --bin rlx-voxtral-tts-train --features metal --release -- encoder \
          --model-dir "$RLX_VOXTRAL_TTS_DIR" --wav-dir "$WAV" --manifest "$MAN" \
          --out-dir "$ROOT/encoder" --eval-wav "$EVAL" \
          --checkpoint-every-epoch 5 --epochs "${ENCODER_EPOCHS:-20}" --steps-per-epoch "${ENCODER_STEPS:-40}" --device metal {{ARGS}}; \
      else \
        echo "=== Phase 1: encoder (skipped, SKIP_ENCODER=1) ==="; \
      fi; \
      echo "=== Phase 2: LoRA (26 layers, rank 16, cached teacher, CPU backward) ==="; \
      PRODUCTION=1 LORA_RANK=16 LORA_ALPHA=32 PRECOMPUTE_DISTILL=1 GRAD_ACCUM="${GRAD_ACCUM:-2}" \
      EPOCHS="${LORA_EPOCHS:-8}" STEPS_PER_EPOCH="${LORA_STEPS:-80}" \
      cargo run -p rlx-voxtral-tts-train --bin rlx-voxtral-tts-train --features metal --release -- lora \
        --model-dir "$RLX_VOXTRAL_TTS_DIR" --reference-wav-dir "$WAV" --manifest "$MAN" \
        --encoder-weights "$ROOT/encoder/best_encoder.safetensors" \
        --out-dir "$ROOT/lora" --epochs "${LORA_EPOCHS:-8}" --device metal {{ARGS}}; \
      echo "=== Inject encoder + LoRA ==="; \
      cargo run -p rlx-voxtral-tts-train --bin rlx-voxtral-tts-train --release -- inject \
        --model-dir "$RLX_VOXTRAL_TTS_DIR" \
        --encoder-weights "$ROOT/encoder/best_encoder.safetensors" \
        --lora-weights "$ROOT/lora/lora_adapters.safetensors"; \
      echo "=== Rig: synthesize + mel similarity ==="; \
      RLX_VOXTRAL_TTS_DIR="$RLX_VOXTRAL_TTS_DIR" RLX_VOXTRAL_TTS_TRAIN_RIG=1 \
        RLX_VOXTRAL_TTS_REF_WAV="$EVAL" \
        cargo test -p rlx-voxtral-tts-train --test synthesize_rig --features metal --release -- --nocapture; \
      echo "done — weights in $ROOT, merged into $RLX_VOXTRAL_TTS_DIR/consolidated.safetensors"; \
    '

voxtral-tts-train-lora *ARGS:
    cargo run -p rlx-voxtral-tts-train --release -- lora {{ARGS}}

voxtral-tts-inject-encoder *ARGS:
    cargo run -p rlx-voxtral-tts-train --release -- inject {{ARGS}}

test-voxtral-tts-train:
    cargo test -p rlx-voxtral-tts-train --release

test-voxtral-tts-train-backends:
    cargo test -p rlx-voxtral-tts-train --test train_backends --features all-backends --release

voxtral-tts-train-encoder-gpu *ARGS:
    just features=all-backends voxtral-tts-train-encoder -- --device auto {{ARGS}}

voxtral-tts-train-lora-gpu *ARGS:
    just features=all-backends voxtral-tts-train-lora -- --device auto {{ARGS}}

test-voxtral-tts-train-gpu-step:
    RLX_VOXTRAL_TTS_TRAIN_GPU_STEP=1 just features=all-backends test-voxtral-tts-train-backends

test-voxtral-tts-train-rig:
    RLX_VOXTRAL_TTS_TRAIN_RIG=1 cargo test -p rlx-voxtral-tts-train --test clone_pipeline_e2e rig_real_model_when_env_set --release -- --nocapture

test-voxtral-tts-train-synthesize-rig:
    RLX_VOXTRAL_TTS_TRAIN_RIG=1 cargo test -p rlx-voxtral-tts-train --test synthesize_rig --release -- --nocapture

voxtral-tts-train-manifest *ARGS:
    cargo run -p rlx-voxtral-tts-train --release -- manifest {{ARGS}}

voxtral-tts-train-all *ARGS:
    cargo run -p rlx-voxtral-tts-train --release -- all {{ARGS}}

voxtral-tts-jfk-prep:
    # Download JFK inaugural address (public domain) and chop into 24kHz mono WAV clips.
    bash scripts/voxtral_prep_jfk.sh

voxtral-tts-jfk-pretrain *ARGS:
    # Pretrain the Voxtral codec encoder on the JFK clips.
    # Env: RLX_VOXTRAL_TTS_DIR (defaults to `.cache/voxtral/Voxtral-4B-TTS-2603`)
    RLX_VOXTRAL_TTS_DIR=${RLX_VOXTRAL_TTS_DIR:-.cache/voxtral/Voxtral-4B-TTS-2603} \
    bash -lc '\
      set -euo pipefail; \
      WAV_DIR=".cache/voxtral/jfk/wavs"; \
      OUT_DIR=".cache/voxtral/train/encoder-jfk"; \
      MANIFEST=".cache/voxtral/jfk/manifest.json"; \
      cargo run -p rlx-voxtral-tts-train --release -- manifest --wav-dir "$WAV_DIR" --out "$MANIFEST" --sample-rate 24000; \
      LOW_VRAM=1 USE_DISCRIMINATOR=0 cargo run -p rlx-voxtral-tts-train --release -- encoder \
        --model-dir "$RLX_VOXTRAL_TTS_DIR" --wav-dir "$WAV_DIR" --manifest "$MANIFEST" --out-dir "$OUT_DIR" {{ARGS}} \
    '

voxtral-tts-train-production *ARGS:
    PRODUCTION=1 just voxtral-tts-train-all -- --device auto {{ARGS}}

voxtral-tts-export-codes *ARGS:
    RLX_VOXTRAL_TTS_DIR=${RLX_VOXTRAL_TTS_DIR:-.cache/voxtral/Voxtral-4B-TTS-2603} \
    bash docker/voxtral-tts/run-ref.sh export-codes {{ARGS}}

test-voxtral-tts-parity:
    RLX_VOXTRAL_TTS_DIR=${RLX_VOXTRAL_TTS_DIR:-.cache/voxtral/Voxtral-4B-TTS-2603} \
    RLX_VOXTRAL_TTS_PARITY=1 \
    cargo test -p rlx-models --test voxtral_tts_parity --release -- --nocapture

test-voxtral-tts-native-parity:
    RLX_VOXTRAL_TTS_DIR=${RLX_VOXTRAL_TTS_DIR:-.cache/voxtral/Voxtral-4B-TTS-2603} \
    RLX_VOXTRAL_TTS_NATIVE_PARITY=1 \
    cargo test -p rlx-models --test voxtral_tts_native_parity --release -- --nocapture

test-voxtral-tts-codec:
    RLX_VOXTRAL_TTS_DIR=${RLX_VOXTRAL_TTS_DIR:-.cache/voxtral/Voxtral-4B-TTS-2603} \
    cargo test -p rlx-models --test voxtral_tts_codec --release -- --nocapture

test-voxtral-tts-compiled-lm:
    RLX_VOXTRAL_TTS_DIR=${RLX_VOXTRAL_TTS_DIR:-.cache/voxtral/Voxtral-4B-TTS-2603} \
    cargo test -p rlx-voxtral-tts --test compiled_lm --features metal --release -- --nocapture --test-threads=1 --skip metal_compiled --skip wgpu_compiled
    RLX_VOXTRAL_TTS_DIR=${RLX_VOXTRAL_TTS_DIR:-.cache/voxtral/Voxtral-4B-TTS-2603} \
    cargo test -p rlx-voxtral-tts --test compiled_lm_wgpu_compile --features gpu --release -- --nocapture wgpu_decode_hir_builds
    cargo test -p rlx-voxtral-tts --test compiled_lm_cpu_decode --release -- --nocapture

fetch-voxtral:
    cargo run -p rlx-models --example voxtral_download --features hf-download --release

# Native (Rust/RLX) Voxtral frontend parity vs a pre-dumped HF reference.
# Skips cleanly if the reference JSON / wav are absent (no Python needed at test time).
test-voxtral-parity:
    RLX_VOXTRAL_REF=${RLX_VOXTRAL_REF:-$PWD/.cache/voxtral_ref_jfk.json} \
    RLX_VOXTRAL_WAV=${RLX_VOXTRAL_WAV:-$PWD/.cache/whisper-bench/jfk_16k.wav} \
    cargo test -p rlx-models --test voxtral_hf_parity --release -- --nocapture --test-threads 1

ocr *ARGS:
    just run-bin rlx-ocr rlx-ocr {{ARGS}}

# PP-OCRv6 tiny/small — download ONNX, rewrite, export safetensors for native RLX.
fetch-ppocrv6-tiny:
    #!/usr/bin/env bash
    set -euo pipefail
    python3 - <<'PY'
    from huggingface_hub import hf_hub_download, list_repo_files
    import os, subprocess, sys
    from pathlib import Path
    base = Path(".cache/ppocrv6/tiny")
    for repo, sub in [
        ("PaddlePaddle/PP-OCRv6_tiny_det_onnx", "det"),
        ("PaddlePaddle/PP-OCRv6_tiny_rec_onnx", "rec"),
    ]:
        dest = base / sub
        dest.mkdir(parents=True, exist_ok=True)
        for f in list_repo_files(repo):
            if f.endswith((".onnx", ".yml", ".json")):
                hf_hub_download(repo_id=repo, filename=f, local_dir=str(dest))
        subprocess.check_call([
            sys.executable, "scripts/export_ppocrv6_onnx_weights.py",
            str(dest / "inference.onnx"), str(dest),
            "--stem", f"ppocrv6_tiny_{sub}",
        ])
    # copy bundled dict
    import shutil
    shutil.copy("crates/rlx-ppocrv6/assets/dicts/tiny_keys.txt", base / "rec" / "keys.txt")
    print("ready", base)
    PY

fetch-ppocrv6-small:
    #!/usr/bin/env bash
    set -euo pipefail
    python3 - <<'PY'
    from huggingface_hub import hf_hub_download, list_repo_files
    import os, subprocess, sys, shutil
    from pathlib import Path
    base = Path(".cache/ppocrv6/small")
    for repo, sub in [
        ("PaddlePaddle/PP-OCRv6_small_det_onnx", "det"),
        ("PaddlePaddle/PP-OCRv6_small_rec_onnx", "rec"),
    ]:
        dest = base / sub
        dest.mkdir(parents=True, exist_ok=True)
        for f in list_repo_files(repo):
            if f.endswith((".onnx", ".yml", ".json")):
                hf_hub_download(repo_id=repo, filename=f, local_dir=str(dest))
        subprocess.check_call([
            sys.executable, "scripts/export_ppocrv6_onnx_weights.py",
            str(dest / "inference.onnx"), str(dest),
            "--stem", f"ppocrv6_small_{sub}",
        ])
    shutil.copy("crates/rlx-ppocrv6/assets/dicts/small_keys.txt", base / "rec" / "keys.txt")
    print("ready", base)
    PY

ppocrv6 *ARGS:
    just run-bin rlx-ppocrv6 rlx-ppocrv6 {{ARGS}}

test-ppocrv6-backends *ARGS:
    cargo test -p rlx-ppocrv6 --test ppocrv6_backend_quick_check --release {{ARGS}}

# Indra OCR (datalab-to/indra) — download the v1.2.0 release, export its weights
# and n-gram tables to safetensors for the native RLX graphs (.cache/indra).
fetch-indra:
    hf download datalab-to/indra-ocr --revision v1.2.0 --local-dir .cache/indra-upstream
    cargo run -p rlx-indra --release --bin rlx-indra-convert -- .cache/indra-upstream .cache/indra

indra *ARGS:
    INDRA_MODEL_DIR="${INDRA_MODEL_DIR:-.cache/indra}" just run-bin rlx-indra rlx-indra {{ARGS}}

# Per-network parity vs the upstream ONNX graphs on ONNX Runtime.
test-indra-parity *ARGS:
    INDRA_UPSTREAM_DIR=.cache/indra-upstream INDRA_MODEL_DIR=.cache/indra \
      cargo test -p rlx-indra --features parity-ort --release --test indra_parity_ort {{ARGS}} -- --nocapture

# Per-network latency: native graphs vs the upstream ONNX on ONNX Runtime
# (INDRA_BENCH_DEVICE=metal for the GPU; run `just throttle` in ../rlx first).
bench-indra *ARGS:
    INDRA_UPSTREAM_DIR=.cache/indra-upstream INDRA_MODEL_DIR=.cache/indra \
      cargo test -p rlx-indra --features parity-ort --release --test indra_bench {{ARGS}} -- --nocapture

asr *ARGS:
    just run-bin rlx-asr rlx-asr {{ARGS}}

fetch-rlx-asr:
    mkdir -p weights/asr
    .venv-hf/bin/hf download eugenehp/rlx-asr model.rlxp --local-dir weights/asr
    @echo "RLX ASR in weights/asr (model.rlxp)"

# Materialize pack-only weights/asr (prune sidecars; prefer model.rlxp)
asr-weights-sync *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    ASR="${RLX_ASR_DIR:-$PWD/weights/asr}"
    SRC="${RLX_ASR_PACK_SRC:-$PWD/.cache/asr}"
    mkdir -p "$ASR"
    prune() {
      local d="$1"
      find "$d" -mindepth 1 -maxdepth 1 ! -name 'model.gguf' ! -name 'manifest.json' -exec rm -rf {} +
      find "$d" -name '.DS_Store' -delete 2>/dev/null || true
    }
    prune "$ASR"
    if [[ -d "$SRC" ]] || [[ -f "$ASR/model.gguf" ]]; then
      cargo run -p rlx-asr --release --bin rlx-asr-pack-gguf -- --dir "$ASR" --out "$ASR/model.gguf" {{ARGS}} || true
    fi
    prune "$ASR"
    RLX_ASR_DIR="$ASR" RLX_ASR_PACK_SRC="$SRC" python3 scripts/asr_weights_manifest.py "$ASR"

asr-pack-gguf *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    ASR="${RLX_ASR_DIR:-$PWD/weights/asr}"
    export RLX_ASR_PACK_SRC="${RLX_ASR_PACK_SRC:-$PWD/.cache/asr}"
    cargo run -p rlx-asr --release --bin rlx-asr-pack-gguf -- --dir "$ASR" --out "$ASR/model.gguf" {{ARGS}}

asr-pack-rlxp *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    ASR="${RLX_ASR_DIR:-$PWD/weights/asr}"
    export RLX_ASR_PACK_SRC="${RLX_ASR_PACK_SRC:-$PWD/.cache/asr}"
    cargo run -p rlx-asr --release --bin rlx-asr-pack-gguf -- --rlxp --dir "$ASR" --out "$ASR/model.rlxp" {{ARGS}}

asr-check *ARGS:
    cargo test -p rlx-asr --release {{ARGS}}

test-asr *ARGS:
    cargo test -p rlx-asr --release {{ARGS}}

# Folded native batch E2E: mel → body residual R → CTC beam
# Example: just asr-e2e-native -- --mode folded --wav .cache/conformer-ctc/sample.wav
asr-e2e-native *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    PY="${PWD}/.venv-asr312/bin/python"
    [[ -x "$PY" ]] || PY="$(command -v python3)"
    ASR="${RLX_ASR_DIR:-$PWD/weights/asr}"
    OUT="$ASR/e2e_native"
    ARGS=({{ARGS}})
    if [[ ${#ARGS[@]} -gt 0 && "${ARGS[0]}" == "--" ]]; then ARGS=("${ARGS[@]:1}"); fi
    if [[ ! -f "$ASR/model.gguf" ]]; then
      echo "soft skip: missing $ASR/model.gguf (run: just asr-weights-sync && just asr-pack-gguf)" >&2
      exit 0
    fi
    if [[ ${#ARGS[@]} -eq 0 ]] || [[ "${ARGS[0]}" == --* ]]; then
      WAVS=()
      for w in \
        "$PWD/.cache/conformer-ctc/sample.wav" \
        "$PWD/.cache/rlx-tts/fixtures/hello_native.wav"
      do
        [[ -f "$w" ]] && WAVS+=("$w")
      done
      if [[ ${#WAVS[@]} -eq 0 ]]; then
        echo "soft skip: no default wavs found" >&2
        exit 0
      fi
      "$PY" crates/rlx-asr/tools/e2e_native_whole.py \
        --out "$OUT" \
        --mode folded \
        --wav "${WAVS[@]}" \
        ${ARGS[@]+"${ARGS[@]}"}
    else
      WAVS=(); FLAGS=()
      for a in "${ARGS[@]}"; do
        if [[ "$a" == --* ]]; then FLAGS+=("$a"); else WAVS+=("$a"); fi
      done
      has_mode=0
      for f in ${FLAGS[@]+"${FLAGS[@]}"}; do
        [[ "$f" == --mode ]] && has_mode=1
      done
      if [[ $has_mode -eq 0 ]]; then FLAGS+=(--mode folded); fi
      "$PY" crates/rlx-asr/tools/e2e_native_whole.py \
        --out "$OUT" \
        --wav "${WAVS[@]}" \
        ${FLAGS[@]+"${FLAGS[@]}"}
    fi

# Experimental 28-layer native forward (Python probe; parity not yet validated)
asr-e2e-native-layers *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    PY="${PWD}/.venv-asr312/bin/python"
    [[ -x "$PY" ]] || PY="$(command -v python3)"
    ARGS=({{ARGS}})
    if [[ ${#ARGS[@]} -gt 0 && "${ARGS[0]}" == "--" ]]; then ARGS=("${ARGS[@]:1}"); fi
    RLX_ASR_DIR="${RLX_ASR_DIR:-$PWD/weights/asr}" \
      "$PY" crates/rlx-asr/tools/e2e_native_layers.py ${ARGS[@]+"${ARGS[@]}"}

sam1 *ARGS:
    just run-bin rlx-sam rlx-sam1 {{ARGS}}

sam2 *ARGS:
    just run-bin rlx-sam2 rlx-sam2 {{ARGS}}

sam3 *ARGS:
    just run-bin rlx-sam3 rlx-sam3 {{ARGS}}

flux2 *ARGS:
    just run-bin rlx-flux2 rlx-flux2 {{ARGS}}

# FLUX.1 [dev] (12B) from ungated mirrors (~36 GB): BFL single-file transformer,
# T5-XXL (bf16) + flan-t5 tokenizer.json (same vocab), CLIP-L, BFL ae.safetensors.
fetch-flux1-dev DIR="weights/image/flux1-dev":
    #!/usr/bin/env bash
    set -euo pipefail
    d="{{DIR}}"; mkdir -p "$d/t5" "$d/clip" "$d/vae"
    hf download Comfy-Org/flux1-dev flux1-dev.safetensors --local-dir "$d"
    hf download city96/t5-v1_1-xxl-encoder-bf16 config.json model.safetensors spiece.model special_tokens_map.json tokenizer_config.json --local-dir "$d/t5"
    hf download google/flan-t5-xxl tokenizer.json --local-dir "$d/t5"
    hf download openai/clip-vit-large-patch14 config.json tokenizer.json model.safetensors --local-dir "$d/clip"
    hf download ffxvs/vae-flux ae.safetensors --local-dir "$d/vae"

# `just flux1 -- --model-dir weights/image/flux1-dev --prompt "…" --device metal`
flux1 *ARGS:
    just run-bin rlx-flux1 rlx-flux1 {{ARGS}}

# Parity vs scripts/flux1_reference.py dumps (RLX_FLUX1_REF) — text encoders,
# truncated denoiser + LoRA, VAE. DEVICE: cpu | metal | …
test-flux1-parity REF DEVICE="cpu":
    RLX_FLUX1_REF={{REF}} RLX_FLUX1_DIR=$PWD/weights/image/flux1-dev RLX_FLUX1_DEVICE={{DEVICE}} \
        cargo test -p rlx-flux1 --release {{feature_args}} --test reference_parity -- --nocapture --test-threads 1

# FLUX 3 Image Klein base (ungated unsloth mirror of the BFL package, ~20 GB:
# DiT + Qwen3-VL-4B text encoder + ae.safetensors). `distilled` fetches the
# 16-step flow-map checkpoint instead.
fetch-flux3-klein WHICH="base" DIR="":
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{WHICH}}" in
      base) repo=unsloth/flux-3-image-klein-base; def=weights/image/flux3-klein-base ;;
      distilled) repo=unsloth/flux-3-image-klein; def=weights/image/flux3-klein ;;
      *) echo "WHICH: base | distilled" >&2; exit 1 ;;
    esac
    d="{{DIR}}"; d="${d:-$def}"; mkdir -p "$d"
    hf download "$repo" model.safetensors config.json manifest.json ae.safetensors LICENSE.md NOTICE.md --local-dir "$d"
    hf download "$repo" --include "text_encoder/*" --local-dir "$d"

# The prompt upsampler flux-3-image-klein-pup (Qwen3.5-9B): Q4_K_M GGUF
# (5.6 GB), its vision tower for edits (0.9 GB) + the BFL tokenizer, chat
# template, image-processor config and system prompts.
fetch-flux3-pup QUANT="Q4_K_M" DIR="weights/lm/flux3-klein-pup":
    #!/usr/bin/env bash
    set -euo pipefail
    d="{{DIR}}"; mkdir -p "$d"
    hf download unsloth/flux-3-image-klein-pup-GGUF "flux-3-image-klein-pup-{{QUANT}}.gguf" mmproj-BF16.gguf --local-dir "$d"
    hf download black-forest-labs/flux-3-image-klein-pup tokenizer.json tokenizer_config.json chat_template.jinja config.json generation_config.json system_prompts.json preprocessor_config.json --local-dir "$d"

# `just flux3 -- --model-dir weights/image/flux3-klein-base --pup weights/lm/flux3-klein-pup --prompt "…" --device metal`
flux3 *ARGS:
    just run-bin rlx-flux3 rlx-flux3 {{ARGS}}

# Parity vs scripts/flux3_reference.py dumps (RLX_FLUX3_REF): text encoder
# (incl. padding rows), DiT velocity + 4-step CFG run, autoencoder both ways,
# reference-image conditioning. DEVICE: cpu | metal | …
test-flux3-parity REF DEVICE="cpu":
    RLX_FLUX3_REF={{REF}} RLX_FLUX3_DIR=$PWD/weights/image/flux3-klein-base RLX_FLUX3_DEVICE={{DEVICE}} \
        RLX_FLUX3_FLOW_MAP_DIR=$PWD/weights/image/flux3-klein \
        cargo test -p rlx-flux3 --release {{feature_args}} --test reference_parity -- --nocapture --test-threads 1

# Open Genmoji LoRAs (EvanZhouDev/open-genmoji: flux-dev, diverse-emoji) + the
# metaprompt / few-shot history its prompt assistant uses.
fetch-genmoji DIR="weights/image/genmoji":
    #!/usr/bin/env bash
    set -euo pipefail
    d="{{DIR}}"; mkdir -p "$d/lora" "$d/metaprompt"
    hf download EvanZhouDev/open-genmoji flux-dev.safetensors diverse-emoji.safetensors --local-dir "$d/lora"
    raw=https://raw.githubusercontent.com/EvanZhouDev/open-genmoji/main
    curl -sfL "$raw/metaprompt/open-genmoji.md" -o "$d/metaprompt/open-genmoji.md"
    curl -sfL "$raw/metaprompt/open-genmoji.json" -o "$d/metaprompt/open-genmoji.json"
    curl -sfL "$raw/lora/info.json" -o "$d/info.json"

# `rlx-genmoji --fast`: Hyper-SD's 8-step FLUX.1-dev LoRA (1.4 GB) + the
# assistant LM as a packed Q6_K GGUF (0.6 GB).
fetch-genmoji-fast DIR="weights/image/genmoji":
    hf download ByteDance/Hyper-SD Hyper-FLUX.1-dev-8steps-lora.safetensors --local-dir "{{DIR}}/turbo"
    hf download unsloth/Qwen3.5-0.8B-GGUF Qwen3.5-0.8B-Q6_K.gguf --local-dir weights/Qwen3.5-0.8B-gguf

# BiRefNet (MIT) background removal: lite (Swin-T, 178 MB) + full (Swin-L, 444 MB).
fetch-birefnet DIR="weights/image/birefnet":
    hf download ZhengPeng7/BiRefNet_lite model.safetensors config.json --local-dir "{{DIR}}/BiRefNet_lite"
    hf download ZhengPeng7/BiRefNet model.safetensors config.json --local-dir "{{DIR}}/BiRefNet"

# Parity vs scripts/birefnet_reference.py dumps: `just test-birefnet-parity REF [DIR] [DEVICE]`
test-birefnet-parity REF DIR="weights/image/birefnet/BiRefNet_lite" DEVICE="cpu":
    cargo run -p rlx-birefnet --release {{feature_args}} --example parity -- {{DIR}} {{REF}} {{DEVICE}}

# Vision.framework subject lifting (from this Mac) vs the Vision API itself.
test-subject-lift-parity *ARGS:
    cargo run -p rlx-subject-lift --release {{feature_args}} --example parity -- {{ARGS}}

# Apple Depth Pro 2 (research-only license). SIZE = S | B | L | H (97 MB … 3.5 GB);
# the focal-length estimator is shared by every size.
fetch-depth-pro2 SIZE="S":
    #!/usr/bin/env bash
    set -euo pipefail
    s=$(echo "{{SIZE}}" | tr 'A-Z' 'a-z'); S=$(echo "{{SIZE}}" | tr 'a-z' 'A-Z')
    hf download "apple/DepthPro2-$S" --local-dir "weights/depth/depthpro2-$s"
    hf download apple/DepthPro2-focal --local-dir weights/depth/depthpro2-focal

# `just depth-pro2 -- --weights weights/depth/depthpro2-s --fov weights/depth/depthpro2-focal --image photo.jpg --out inv.png`
depth-pro2 *ARGS:
    cargo run -p rlx-depth-pro2 --release {{feature_args}} -- {{ARGS}}

# Contract (all four sizes, no weights) + real-weight equivalences; set DEPTH_PRO2_DEVICE for a GPU backend.
test-depth-pro2:
    cargo test -p rlx-depth-pro2 --release {{feature_args}}

# Parity vs Apple's PyTorch code (float32 CPU). Needs a checkout of
# apple-aiml-research/ml-depth-pro-2 and a Python with torch + timm 1.0.x (PYTHON=…).
test-depth-pro2-parity REPO IMAGE SIZE="s" DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    dir="$PWD/weights/depth/depthpro2-{{SIZE}}"; fov="$PWD/weights/depth/depthpro2-focal"
    [ -f "$dir/model.safetensors" ] && [ -f "$fov/model.safetensors" ] || just fetch-depth-pro2 {{SIZE}}
    ref="/tmp/depthpro2-{{SIZE}}-ref"
    [ -f "$ref/single.safetensors" ] || "${PYTHON:-python3}" scripts/depth_pro2_reference.py \
        --repo "{{REPO}}" --model "$dir" --fov "$fov" --image "{{IMAGE}}" --out "$ref"
    DEPTH_PRO2_DIR="$dir" DEPTH_PRO2_FOV_DIR="$fov" DEPTH_PRO2_REF="$ref" DEPTH_PRO2_DEVICE={{DEVICE}} \
        cargo test -p rlx-depth-pro2 --release {{feature_args}} --test real_weights -- --nocapture

# LoopMap structure-from-motion (looped VGGT-Omega, ~4.6 GB f32). Gated: accept the
# FAIR Noncommercial Research License on the Hub and `hf auth login` first.
fetch-loopmap:
    hf download facebook/loopmap --local-dir weights/3d/loopmap

# `just loopmap -- --weights weights/3d/loopmap --image a.jpg --image b.jpg --out recon/`
# (also `train …`, `make-samples …`, `study …`; `-- --help`)
loopmap *ARGS:
    cargo run -p rlx-loopmap --release {{feature_args}} -- {{ARGS}}

# No weights: loss vs host f64, gradients vs central differences, RDD steps
# fitting a synthetic scene, export round trip, ring-study group.
test-loopmap:
    cargo test -p rlx-loopmap --release {{feature_args}}

# Per-pass parity vs Meta's released PyTorch code (x0, latent state, δ, poses,
# depth, adaptive stop). Without WEIGHTS: a small random model built with the
# released modules. Needs `.venv-loopmap` (torch + the loopmap package, see the
# crate README) or PYTHON=….
test-loopmap-parity DEVICE="cpu" WEIGHTS="" *IMAGES:
    #!/usr/bin/env bash
    set -euo pipefail
    py="${PYTHON:-$PWD/.venv-loopmap/bin/python}"
    if [ -z "{{WEIGHTS}}" ]; then
        ref=/tmp/loopmap-tiny
        [ -f "$ref/fixture.safetensors" ] || "$py" -I scripts/loopmap_reference.py tiny "$ref"
    else
        ref=/tmp/loopmap-real
        args=(); for i in {{IMAGES}}; do args+=(--image "$i"); done
        "$py" -I scripts/loopmap_reference.py real "$ref" --model "{{WEIGHTS}}" "${args[@]}"
        cp "{{WEIGHTS}}/model.safetensors" "{{WEIGHTS}}/config.json" "$ref/"
    fi
    LOOPMAP_FIXTURE_DIR="$ref" LOOPMAP_DEVICE={{DEVICE}} \
        cargo test -p rlx-loopmap --release {{feature_args}} --test parity -- --nocapture

# Random-depth detached training on procedural scenes from a small random model
# (the mechanics end to end; post-train the real checkpoint with `--weights`).
loopmap-train-synthetic *ARGS:
    cargo run -p rlx-loopmap --release {{feature_args}} -- train --random-init --synthetic 16 --views 4 --size 64x64 {{ARGS}}

# TUM RGB-D sequences (depth + ground-truth poses) for `--scene tum:…`;
# NAMES like freiburg1_desk freiburg1_xyz (~0.3-0.5 GB each).
fetch-tum-rgbd *NAMES="freiburg1_desk freiburg1_xyz":
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p weights/data/tum
    for n in {{NAMES}}; do
        d="weights/data/tum/rgbd_dataset_$n"; [ -d "$d" ] && continue
        fr="${n%%_*}"
        curl -fL "https://cvg.cit.tum.de/rgbd/dataset/$fr/rgbd_dataset_$n.tgz" | tar xz -C weights/data/tum
    done

# Train on TUM fr1 desk, validate on fr1 xyz (small random model unless WEIGHTS).
loopmap-train-tum WEIGHTS="" *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    just fetch-tum-rgbd freiburg1_desk freiburg1_xyz
    t=weights/data/tum
    init=(--random-init); [ -n "{{WEIGHTS}}" ] && init=(--weights "{{WEIGHTS}}")
    cargo run -p rlx-loopmap --release {{feature_args}} -- train "${init[@]}" \
        --scene "tum:$t/rgbd_dataset_freiburg1_desk" --eval-scene "tum:$t/rgbd_dataset_freiburg1_xyz?stride=2" \
        --views 2,4 --size 96x128 {{ARGS}}

# The controlled ring study (Sec. 5.1): single-pass, then looped (RDD) training.
loopmap-study *ARGS:
    cargo run -p rlx-loopmap --release {{feature_args}} -- study {{ARGS}}

# NMFP neural music fingerprinting (Araz et al., ISMIR 2025; GPL-3.0 TF checkpoints
# on Zenodo, ~200 MB each). MODEL = triplet (the paper's best) | multiposcon.
fetch-nmfp MODEL="triplet":
    #!/usr/bin/env bash
    set -euo pipefail
    dir="weights/audio/nmfp-{{MODEL}}"
    [ -f "$dir/config.yaml" ] && { echo "$dir present"; exit 0; }
    tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
    curl -fL -o "$tmp/m.zip" "https://zenodo.org/records/15719945/files/nmfp-{{MODEL}}.zip?download=1"
    unzip -q "$tmp/m.zip" -d "$tmp/x"
    mkdir -p "$dir" && mv "$tmp/x/nmfp-{{MODEL}}"/* "$dir"/

# `just nmfp extract --weights weights/audio/nmfp-triplet song.wav -o fps/`
# `just nmfp identify --weights weights/audio/nmfp-triplet --db songs/ --query clip.wav`
nmfp *ARGS:
    cargo run -p rlx-nmfp --release {{feature_args}} -- {{ARGS}}

# No weights needed (tiny TF-saved model + the released index); NMFP_DEVICE=metal with features=metal.
test-nmfp:
    cargo test -p rlx-nmfp --release {{feature_args}}

# Parity vs the authors' TensorFlow model + essentia mel. Needs a checkout of
# raraz15/neural-music-fp and TF 2.16 + tf-keras + essentia (PYTHON=…, default .venv-nmfp).
test-nmfp-parity REPO MODEL="triplet" DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    just fetch-nmfp {{MODEL}}
    dir="$PWD/weights/audio/nmfp-{{MODEL}}"; ref="/tmp/nmfp-{{MODEL}}-reference.safetensors"
    py="${PYTHON:-$PWD/.venv-nmfp/bin/python}"
    [ -f "$ref" ] || TF_USE_LEGACY_KERAS=1 "$py" -I scripts/nmfp_reference.py \
        --repo "{{REPO}}" --checkpoint "$dir" --out "$ref"
    NMFP_WEIGHTS="$dir" NMFP_REFERENCE="$ref" NMFP_DEVICE={{DEVICE}} \
        cargo test -p rlx-nmfp --release {{feature_args}} --test parity -- --nocapture

# Retrieval accuracy + speed (exact scan vs IVF-PQ) on the authors' dataset: streams the
# test degradations and the first N database tracks (~4.5 MB each; not the 49 GB archive),
# degrades one 30 s query per track with their loader, indexes, evaluates. DIR holds the data.
eval-nmfp REPO DIR N="600" DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    just fetch-nmfp triplet
    py="${PYTHON:-$PWD/.venv-nmfp/bin/python}"; d="{{DIR}}/neural-music-fp-dataset"
    mkdir -p "{{DIR}}"
    [ -d "$d/music/test/database" ] || curl -sL "https://zenodo.org/records/15736620/files/neural-music-fp-dataset.tar.xz?download=1" \
        | "$py" -I scripts/nmfp_dataset_subset.py "{{DIR}}" {{N}}
    [ -d "{{DIR}}/queries" ] || "$py" -I scripts/nmfp_make_queries.py --repo "{{REPO}}" \
        --tracks "$d/music/test/database" --degradation "$d/degradation" --out "{{DIR}}/queries"
    [ -f "{{DIR}}/db.nmfpdb" ] || cargo run -p rlx-nmfp --release {{feature_args}} -- index \
        --weights weights/audio/nmfp-triplet --device {{DEVICE}} --db "$d/music/test/database" -o "{{DIR}}/db.nmfpdb"
    cargo run -p rlx-nmfp --release {{feature_args}} --example eval_retrieval -- \
        --weights weights/audio/nmfp-triplet --device {{DEVICE}} --db "{{DIR}}/db.nmfpdb" --queries "{{DIR}}/queries"

# SAM ViT-B (Apache-2.0), used by rlx-genmoji to find enclosed background pockets.
fetch-sam-v1 DIR="weights/sam_v1":
    hf download eugenehp/sam-v1 sam_vit_b_meta.safetensors LICENSE --local-dir "{{DIR}}"

# Real-ESRGAN ×4 checkpoints (BSD-3) for rlx-upscale / rlx-genmoji `--sr`:
# x4plus (photo), x4plus_anime_6B (clean lines; genmoji default), animevideov3 (tiny Compact).
fetch-upscale-esrgan DIR="weights/image/upscale":
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p "{{DIR}}"; r=https://github.com/xinntao/Real-ESRGAN/releases/download
    for f in v0.1.0/RealESRGAN_x4plus.pth v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth v0.2.5.0/realesr-animevideov3.pth; do
        curl -sfL -C - -o "{{DIR}}/$(basename $f)" "$r/$f"
    done

# `just genmoji "flying pig" -- --device metal` (see crates/rlx-genmoji/README.md)
genmoji PROMPT *ARGS:
    just run-bin rlx-genmoji rlx-genmoji "{{PROMPT}}" {{ARGS}}

trellis2 *ARGS:
    just run-bin rlx-trellis2 rlx-trellis2 {{ARGS}}

# MiniMax-H3 (Hailuo 3.0) omni-modal video+audio generation.
minimax-h3 *ARGS:
    just run-bin rlx-minimax-h3 rlx-minimax-h3 {{ARGS}}

# Report the architecture of a MiniMax-H3 checkpoint.
minimax-h3-inspect WEIGHTS:
    just minimax-h3 -- inspect --weights {{WEIGHTS}}

# Resolve a request and print the packed layout it implies.
minimax-h3-plan WEIGHTS TASK="t2va" STEPS="32":
    just minimax-h3 -- plan --weights {{WEIGHTS}} --task {{TASK}} --steps {{STEPS}}

# CPU tests (no weights needed).
test-minimax-h3:
    cargo test -p rlx-minimax-h3

# Cross-backend agreement (Metal / MLX / wgpu against CPU).
test-minimax-h3-backends:
    cargo test -p rlx-minimax-h3 --release --features macos-gpu --test backends -- --nocapture

# Checks against a real checkpoint (only the VAEs and configs are required).
test-minimax-h3-weights WEIGHTS:
    RLX_MINIMAX_H3={{WEIGHTS}} cargo test -p rlx-minimax-h3 --release --test real_weights -- --nocapture

flux2-serve *ARGS:
    just run-bin rlx-flux2 rlx-flux2-serve {{ARGS}}

# --- multiplexer (same flags, slower build) ---

run *ARGS:
    just run-rlx {{ARGS}}

qwen3-metal *ARGS:
    just features=metal run-bin rlx-qwen3 rlx-qwen3 {{ARGS}}

qwen3-all-backends *ARGS:
    just features=all-backends run-bin rlx-qwen3 rlx-qwen3 {{ARGS}}

qwen35-metal *ARGS:
    just features=metal run-bin rlx-qwen35 rlx-qwen35 {{ARGS}}

# Optimized long-context Metal profile (OOM-safe defaults).
# Usage:
#   just qwen35-metal-long-opt
#   just qwen35-metal-long-opt Q3_K_S
#   QWEN35_IDS="$(jot -s, 512 1000)" just qwen35-metal-long-opt
qwen35-metal-long-opt QUANT="Q4_K_M":
        #!/usr/bin/env bash
        set -euo pipefail
        model="weights/Qwen3.5-0.8B-gguf/Qwen3.5-0.8B-${QUANT}.gguf"
        if [ ! -s "$model" ]; then
            echo "missing $model" >&2
            echo "hint: just fetch-qwen35-gguf ${QUANT}" >&2
            exit 1
        fi
        ids="${QWEN35_IDS:-$(jot -s, 512 1000)}"
        RLX_LOW_MEM_COMPILE=1 \
        RLX_QWEN35_KEEP_PREFILL=0 \
        RLX_QWEN35_BENCH=1 \
        target/release/rlx-qwen35 \
            --weights "$model" \
            --device metal \
            --packed \
            --prompt-ids "$ids" \
            --max-seq 640 \
            --max-tokens 32 \
            --temperature 0 \
            --top-p 1 \
            --seed 42 \
            --fast

# Speed-first preset (bench winner on this host): Q3_K_S @ max_seq=640.
qwen35-metal-long-speed:
        QWEN35_IDS="${QWEN35_IDS:-$(jot -s, 512 1000)}" \
            just qwen35-metal-long-opt Q3_K_S

# Quality-leaning preset (still OOM-safe): Q4_K_M @ max_seq=640.
qwen35-metal-long-quality:
        QWEN35_IDS="${QWEN35_IDS:-$(jot -s, 512 1000)}" \
            just qwen35-metal-long-opt Q4_K_M

# Reasoning-focused Q4 profile (more reliable than Q3, tuned think budget).
# Usage:
#   just qwen35-metal-reason "Who wrote Hamlet? Answer with last name only."
qwen35-metal-reason PROMPT="Who wrote Hamlet? Answer with last name only.":
        RLX_LOW_MEM_COMPILE=1 \
        RLX_QWEN35_KEEP_PREFILL=0 \
        RLX_QWEN35_BENCH=1 \
        target/release/rlx-qwen35 \
            --weights weights/Qwen3.5-0.8B-gguf/Qwen3.5-0.8B-Q4_K_M.gguf \
            --device metal \
            --packed \
            --prompt "{{PROMPT}}" \
            --max-seq 512 \
            --max-tokens 96 \
            --temperature 0 \
            --top-p 1 \
            --seed 42 \
            --think \
            --thinking-budget 32

# Speed-biased reasoning preset: same Q4 + think budget, lower token cap.
qwen35-metal-reason-fast PROMPT="What is the capital of France? Answer with one word.":
        RLX_LOW_MEM_COMPILE=1 \
        RLX_QWEN35_KEEP_PREFILL=0 \
        RLX_QWEN35_BENCH=1 \
        target/release/rlx-qwen35 \
            --weights weights/Qwen3.5-0.8B-gguf/Qwen3.5-0.8B-Q4_K_M.gguf \
            --device metal \
            --packed \
            --prompt "{{PROMPT}}" \
            --max-seq 512 \
            --max-tokens 64 \
            --temperature 0 \
            --top-p 1 \
            --seed 42 \
            --think \
            --thinking-budget 32

# Max-speed decode preset (Q6_K, deterministic, tighter decode shape).
# Bench-tuned on this host: max_seq=320 was faster than 384/512 at prompt=256.
qwen35-metal-speed-max:
        QWEN35_IDS="${QWEN35_IDS:-$(jot -s, 256 1000)}" \
        RLX_LOW_MEM_COMPILE=1 \
        RLX_QWEN35_KEEP_PREFILL=0 \
        RLX_QWEN35_BENCH=1 \
        target/release/rlx-qwen35 \
            --weights weights/Qwen3.5-0.8B-gguf/Qwen3.5-0.8B-Q6_K.gguf \
            --device metal \
            --packed \
            --prompt-ids "$QWEN35_IDS" \
            --max-seq 320 \
            --max-tokens 64 \
            --temperature 0 \
            --top-p 1 \
            --seed 42 \
            --fast

qwen35-all-backends *ARGS:
    just features=all-backends run-bin rlx-qwen35 rlx-qwen35 {{ARGS}}

minicpm5-metal *ARGS:
    just features=metal run-minicpm5 {{ARGS}}

minicpm5-all-backends *ARGS:
    just features=all-backends run-minicpm5 {{ARGS}}

tinyllama-metal *ARGS:
    just features=metal run-tinyllama {{ARGS}}

tinyllama-all-backends *ARGS:
    just features=all-backends run-tinyllama {{ARGS}}

llama32-metal *ARGS:
    just features=metal run-rlx llama32 {{ARGS}}

dinov2-metal *ARGS:
    just features=metal run-rlx dinov2 {{ARGS}}

sam3-metal *ARGS:
    just features=metal run-rlx sam3 {{ARGS}}

flux2-metal *ARGS:
    just features=metal,flux2-image run-rlx flux2 {{ARGS}}

# Diamond Maps on FLUX (env: FLUX_GGUF_PATH or FLUX_MODEL_ROOT; optional FLUX_DIAMOND=1).
test-flux2-diamond *ARGS:
    cargo test -p rlx-models --test flux2_diamond_guidance {{profile}} {{ARGS}}

# --- examples (facade templates) ---

example NAME *ARGS:
    cargo run -p rlx-models --example {{NAME}} {{profile}} {{feature_args}} -- {{ARGS}}

example-qwen3-gguf *ARGS:
    just example run_qwen3_gguf {{ARGS}}

example-qwen35 *ARGS:
    just example run_qwen35 {{ARGS}}

example-sam3 *ARGS:
    just example run_sam3 {{ARGS}}

example-minicpm5 *ARGS:
    just fetch-minicpm5
    RLX_MINICPM5_WEIGHTS={{real_weights_dir}}/MiniCPM5-1B/model-00000-of-00001.safetensors \
        just example run_minicpm5 {{ARGS}}

# --- docker weight fetch ---

fetch-qwen3 REPO="Qwen/Qwen3-0.6B":
    mkdir -p weights
    docker build -t rlx-qwen3-fetch docker/qwen3-fetch
    docker run --rm -v "$PWD/weights:/weights" rlx-qwen3-fetch {{REPO}}

# Qwen3.5-0.8B Base safetensors + tokenizer/config (downloads to weights/Qwen3.5-0.8B-Base/).
fetch-qwen35-base:
    mkdir -p weights
    docker build -t rlx-qwen3-fetch docker/qwen3-fetch
    docker run --rm -v "$PWD/weights:/weights" rlx-qwen3-fetch Qwen/Qwen3.5-0.8B-Base

# Qwen3-ASR-0.6B safetensors + tokenizer for the all-Qwen voice chat example.
fetch-qwen3-asr REPO="Qwen/Qwen3-ASR-0.6B":
    huggingface-cli download {{REPO}} --local-dir .cache/qwen3-asr/Qwen3-ASR-0.6B

# VibeVoice-ASR-Streaming-7B (~17 GB BF16 safetensors).
fetch-vibevoice-asr-streaming REPO="microsoft/VibeVoice-ASR-Streaming-7B":
    huggingface-cli download {{REPO}} --local-dir .cache/vibevoice-asr-streaming-7b

# Streaming transcription (needs fetch-vibevoice-asr-streaming).
vibevoice-asr-streaming *ARGS:
    cargo run -p rlx-vibevoice-asr --release --features tokenizer,all-backends -- \
        --model-dir {{env_var_or_default("RLX_VIBEVOICE_ASR_STREAMING_DIR", ".cache/vibevoice-asr-streaming-7b")}} {{ARGS}}

# Synthetic VAE (BitNet ReLU + Streaming GELU) on each available RLX backend.
#   just features=all-backends test-vibevoice-asr-backends
test-vibevoice-asr-backends *ARGS:
    cargo test -p rlx-vibevoice-asr --test backend_quick_check --features all-backends --release -- --nocapture {{ARGS}}

# Q4_K_M GGUF for low-memory / non-MLX LM paths (voice chat defaults to safetensors on MLX).
fetch-qwen3-gguf:
    mkdir -p weights/Qwen3-0.6B-gguf
    test -s weights/Qwen3-0.6B-gguf/Qwen3-0.6B-Q4_K_M.gguf || \
        curl -L --create-dirs -C - -o weights/Qwen3-0.6B-gguf/Qwen3-0.6B-Q4_K_M.gguf \
            'https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf'

# Qwen3.5-0.8B GGUF from unsloth (default quant = Q4_K_M).
# Example quants: Q3_K_S, Q3_K_M, Q4_0, Q4_1, Q4_K_M, Q5_K_M, Q6_K, Q8_0, BF16.
fetch-qwen35-gguf QUANT="Q4_K_M":
    mkdir -p weights/Qwen3.5-0.8B-gguf
    test -s weights/Qwen3.5-0.8B-gguf/Qwen3.5-0.8B-{{QUANT}}.gguf || \
        curl -L --create-dirs -C - -o weights/Qwen3.5-0.8B-gguf/Qwen3.5-0.8B-{{QUANT}}.gguf \
            'https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-{{QUANT}}.gguf'

# Pull both canonical checkpoints requested in the runbook:
# - Qwen/Qwen3.5-0.8B-Base (safetensors)
# - unsloth/Qwen3.5-0.8B-GGUF (Q4_K_M by default)
# (just recipe names cannot contain `.`)
fetch-qwen35-08b:
    just fetch-qwen35-base
    just fetch-qwen35-gguf

# Qwen3.5-0.8B for the browser (`rlx-models-web`'s `Qwen35Generator`): one
# GGUF as `model.gguf` + the HF `tokenizer.json`, in the layout `web/models.js`
# expects. QUANT: Q4_K_M (520 MB) | BF16 (1.5 GB, kept bf16 — lossless).
fetch-qwen35-web QUANT="Q4_K_M":
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{QUANT}}" in Q4_K_M) dir=weights/lm/qwen3.5-0.8b-q4km ;; BF16) dir=weights/lm/qwen3.5-0.8b-bf16 ;; *) echo "QUANT: Q4_K_M | BF16" >&2; exit 2 ;; esac
    mkdir -p "$dir"
    test -s "$dir/model.gguf" && ! test -L "$dir/model.gguf" || { rm -f "$dir/model.gguf"; curl -L -C - -o "$dir/model.gguf" \
        'https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-{{QUANT}}.gguf'; }
    test -s "$dir/tokenizer.json" || curl -L -o "$dir/tokenizer.json" \
        https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/main/tokenizer.json

# Back-compat alias (same as fetch-qwen35-08b).
alias fetch-qwen35-0pt8b := fetch-qwen35-08b

# --- real-weight integration tests (PLAN.md M0–M3 verification) ---
#
# Downloads tiny public GGUFs into /tmp/rlx-weights and runs the
# env-gated real-weight tests against them. Idempotent: skips
# downloads when files already exist. ~1.5 GB total disk after the
# first run.

real_weights_dir := "/tmp/rlx-weights"

# Download all real-weight test artifacts (~1.5 GB after Q4_K_M).
# Re-runs are no-ops thanks to `curl -C - --create-dirs`.
fetch-real-weights:
    mkdir -p {{real_weights_dir}}
    test -s {{real_weights_dir}}/SmolLM2-135M.gguf || \
        curl -L --create-dirs -C - -o {{real_weights_dir}}/SmolLM2-135M.gguf \
            'https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf'
    test -s {{real_weights_dir}}/tokenizer.json || \
        curl -L --create-dirs -C - -o {{real_weights_dir}}/tokenizer.json \
            'https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/tokenizer.json'
    test -s {{real_weights_dir}}/Qwen2.5-0.5B.gguf || \
        curl -L --create-dirs -C - -o {{real_weights_dir}}/Qwen2.5-0.5B.gguf \
            'https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf'
    test -s {{real_weights_dir}}/qwen2.5-tokenizer.json || \
        curl -L --create-dirs -C - -o {{real_weights_dir}}/qwen2.5-tokenizer.json \
            'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/tokenizer.json'
    test -s {{real_weights_dir}}/gemma-3-270m.gguf || \
        curl -L --create-dirs -C - -o {{real_weights_dir}}/gemma-3-270m.gguf \
            'https://huggingface.co/unsloth/gemma-3-270m-it-GGUF/resolve/main/gemma-3-270m-it-Q4_K_M.gguf'
    test -s {{real_weights_dir}}/Llama-3.2-1B.gguf || \
        curl -L --create-dirs -C - -o {{real_weights_dir}}/Llama-3.2-1B.gguf \
            'https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf'
    test -s {{real_weights_dir}}/llama-3.2-tokenizer.json || \
        curl -L --create-dirs -C - -o {{real_weights_dir}}/llama-3.2-tokenizer.json \
            'https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/resolve/main/tokenizer.json'
    @echo "real weights ready in {{real_weights_dir}}"

# Gemma 3 270M chat → Inflect-Nano TTS (needs fetch-gemma3-270m + Inflect bundle).
gemma-inflect-speak *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    ROOT="{{justfile_directory()}}"
    export RLX_GEMMA3_GGUF="${RLX_GEMMA3_GGUF:-{{real_weights_dir}}/gemma-3-270m.gguf}"
    export RLX_INFLECT_NANO_DATA="${RLX_INFLECT_NANO_DATA:-$ROOT/weights/inflect-nano-rlx}"
    just fetch-gemma3-270m
    test -f "$RLX_INFLECT_NANO_DATA/config.json" || {
        echo "missing Inflect bundle at $RLX_INFLECT_NANO_DATA — see crates/rlx-inflect-nano/README.md"
        exit 1
    }
    VECLIB_MAXIMUM_THREADS=1 cargo run --release -p rlx-gemma-inflect-nano --features macos-gpu \
      --example speak -- --device metal --tts-device auto {{ARGS}}

# Gemma 3 270M Q4_K_M (~250 MB) + HF tokenizer.json.
fetch-gemma3-270m:
    mkdir -p {{real_weights_dir}}
    test -s {{real_weights_dir}}/gemma-3-270m.gguf || \
        curl -L --create-dirs -C - -o {{real_weights_dir}}/gemma-3-270m.gguf \
            'https://huggingface.co/unsloth/gemma-3-270m-it-GGUF/resolve/main/gemma-3-270m-it-Q4_K_M.gguf'
    test -s {{real_weights_dir}}/gemma-3-270m.tokenizer.json || \
        curl -L --create-dirs -C - -o {{real_weights_dir}}/gemma-3-270m.tokenizer.json \
            'https://huggingface.co/unsloth/gemma-3-270m-it/resolve/main/tokenizer.json'

test-gemma3-real: fetch-gemma3-270m
    RLX_GEMMA3_GGUF={{real_weights_dir}}/gemma-3-270m.gguf \
        cargo test -p rlx-models {{profile}} \
            --test real_weights_gemma3 --features gemma,runner -- --nocapture

test-gemma3-real-inference: fetch-gemma3-270m
    RLX_GEMMA3_GGUF={{real_weights_dir}}/gemma-3-270m.gguf \
    RLX_GEMMA3_RUN_INFERENCE=1 \
        cargo test -p rlx-models {{profile}} \
            --test real_weights_gemma3 forward_inference_real_weights --features gemma,runner -- --nocapture

# Phi-3-mini-4k Q4_K_M (~2.3 GB).
fetch-phi3-mini:
    mkdir -p {{real_weights_dir}}
    test -s {{real_weights_dir}}/Phi-3-mini-4k-instruct.gguf || \
        curl -L --create-dirs -C - -o {{real_weights_dir}}/Phi-3-mini-4k-instruct.gguf \
            'https://huggingface.co/bartowski/Phi-3-mini-4k-instruct-GGUF/resolve/main/Phi-3-mini-4k-instruct-Q4_K_M.gguf'

test-phi3-real: fetch-phi3-mini
    RLX_PHI3_GGUF={{real_weights_dir}}/Phi-3-mini-4k-instruct.gguf \
        cargo test -p rlx-models {{profile}} \
            --test real_weights_phi3 --features phi,llama32,runner -- --nocapture

test-phi3-real-inference: fetch-phi3-mini
    RLX_PHI3_GGUF={{real_weights_dir}}/Phi-3-mini-4k-instruct.gguf \
    RLX_PHI3_RUN_INFERENCE=1 \
        cargo test -p rlx-models {{profile}} \
            --test real_weights_phi3 forward_inference_real_weights --features phi,llama32,runner -- --nocapture

# MiniCPM5-1B via Hugging Face Hub (~2.1 GB safetensors + tokenizer).
fetch-minicpm5:
    MINICPM5_MODEL_DIR={{real_weights_dir}}/MiniCPM5-1B \
        cargo run -p rlx-models --example minicpm5_download --features hf-download --release

# Nanbeige4.2-3B (~8 GB BF16 safetensors). Override dest with NANBEIGE_MODEL_DIR=.
fetch-nanbeige:
    NANBEIGE_MODEL_DIR={{real_weights_dir}}/Nanbeige4.2-3B \
        cargo run -p rlx-nanbeige --example fetch_nanbeige --features hf-download --release

fetch-tinyllama:
    TINYLLAMA_MODEL_DIR={{real_weights_dir}}/TinyLlama-1.1B-Chat-v1.0 \
        cargo run -p rlx-models --example tinyllama_download --features hf-download,tinyllama --release

fetch-tinyllama-gguf QUANT="Q4_K_M":
    RLX_TINYLLAMA_GGUF_DIR={{real_weights_dir}}/TinyLlama-1.1B-GGUF \
        cargo run -p rlx-models --example tinyllama_gguf_download --features hf-download,tinyllama --release -- {{QUANT}}

fetch-tinyllama-gguf-all:
    just fetch-tinyllama-gguf all

# Carbon-500M DNA model (~1 GB bf16 safetensors) into {{real_weights_dir}}/Carbon-500M.
# Needs the HuggingFace CLI (`pip install huggingface_hub`); the repo is public.
fetch-carbon:
    huggingface-cli download HuggingFaceBio/Carbon-500M --local-dir {{real_weights_dir}}/Carbon-500M

# LFM2.5-2.6B GGUF (Q4_K_M ~1.6 GB) into {{real_weights_dir}}/LFM2.5-2.6B-GGUF.
fetch-lfm25 QUANT="Q4_K_M":
    huggingface-cli download LiquidAI/LFM2.5-2.6B-GGUF LFM2.5-2.6B-{{QUANT}}.gguf --local-dir {{real_weights_dir}}/LFM2.5-2.6B-GGUF

test-tinyllama-real: fetch-tinyllama
    RLX_TINYLLAMA_WEIGHTS={{real_weights_dir}}/TinyLlama-1.1B-Chat-v1.0/model-00001-of-00003.safetensors \
        cargo test -p rlx-models {{profile}} \
            --test real_weights_tinyllama --features tinyllama,llama32 -- --nocapture

test-tinyllama-real-inference: fetch-tinyllama
    RLX_TINYLLAMA_RUN_INFERENCE=1 \
    RLX_TINYLLAMA_WEIGHTS={{real_weights_dir}}/TinyLlama-1.1B-Chat-v1.0/model-00001-of-00003.safetensors \
        cargo test -p rlx-models {{profile}} \
            --test real_weights_tinyllama forward_inference_tinyllama_1_1b --features tinyllama,llama32 -- --nocapture

test-minicpm5-real: fetch-minicpm5
    RLX_MINICPM5_WEIGHTS={{real_weights_dir}}/MiniCPM5-1B/model-00000-of-00001.safetensors \
    RLX_MINICPM5_CONFIG={{real_weights_dir}}/MiniCPM5-1B/config.json \
        cargo test -p rlx-models {{profile}} \
            --test real_weights_minicpm5 -- --nocapture

test-minicpm5-parity-full: fetch-minicpm5
    RLX_MINICPM5_WEIGHTS={{real_weights_dir}}/MiniCPM5-1B/model-00000-of-00001.safetensors \
    RLX_MINICPM5_CONFIG={{real_weights_dir}}/MiniCPM5-1B/config.json \
        cargo test -p rlx-models --test minicpm5_parity --features parity-pytorch --release \
            minicpm5_pytorch_last_logits minicpm5_config_matches_hf_card -- --nocapture

test-minicpm5-all: fetch-minicpm5
    just test-minicpm5-real
    just test-minicpm5-parity-full
    just test-minicpm5-backends
    just bench-minicpm5

test-minicpm5-full: fetch-minicpm5 fetch-minicpm5-gguf-all
    just test-minicpm5-all
    just features=all-backends test-minicpm5-backends-all
    just test-minicpm5-gguf-quants

# Run the no-inference real-weight tests (config + compat + chat template).
# Fast (~2 s per suite). Inference tests are env-gated separately.
test-real-weights: fetch-real-weights
    RLX_SMOLLM2_GGUF={{real_weights_dir}}/SmolLM2-135M.gguf \
    RLX_QWEN25_GGUF={{real_weights_dir}}/Qwen2.5-0.5B.gguf \
    RLX_GEMMA3_GGUF={{real_weights_dir}}/gemma-3-270m.gguf \
    RLX_LLAMA32_GGUF={{real_weights_dir}}/Llama-3.2-1B.gguf \
        cargo test -p rlx-models {{profile}} \
            --test real_weights_smollm2 \
            --test real_weights_qwen25 \
            --test real_weights_gemma3 \
            --test real_weights_llama32_1b \
            -- --nocapture

# Same suites + actual end-to-end forward inference (SmolLM2 + Llama 3.2).
# Slow (~30 s wall clock at 135M, ~minutes at 1B on CPU).
test-real-weights-inference: fetch-real-weights
    RLX_SMOLLM2_GGUF={{real_weights_dir}}/SmolLM2-135M.gguf \
    RLX_SMOLLM2_TOKENIZER={{real_weights_dir}}/tokenizer.json \
    RLX_SMOLLM2_RUN_INFERENCE=1 \
    RLX_QWEN25_GGUF={{real_weights_dir}}/Qwen2.5-0.5B.gguf \
    RLX_QWEN25_TOKENIZER={{real_weights_dir}}/qwen2.5-tokenizer.json \
    RLX_QWEN25_RUN_INFERENCE=1 \
    RLX_GEMMA3_GGUF={{real_weights_dir}}/gemma-3-270m.gguf \
    RLX_LLAMA32_GGUF={{real_weights_dir}}/Llama-3.2-1B.gguf \
    RLX_LLAMA32_TOKENIZER={{real_weights_dir}}/llama-3.2-tokenizer.json \
    RLX_LLAMA32_RUN_INFERENCE=1 \
        cargo test -p rlx-models {{profile}} --features qwen35-tokenizer \
            --test real_weights_smollm2 \
            --test real_weights_qwen25 \
            --test real_weights_gemma3 \
            --test real_weights_llama32_1b \
            -- --nocapture

# Live HuggingFace Hub compat-check (HTTPS): config.json fetch + GGUF range-GET.
test-net-hf:
    RLX_NET_TESTS=1 cargo test -p rlx-cli --features compat-net \
        --test hf_repo_check_live {{profile}} -- --nocapture

# --- rlx-fft (learned FFT + Welch peaks) ---

[private]
run-rlx-fft *ARGS:
    cargo run -p rlx-fft --bin rlx-fft {{profile}} {{feature_args}} -- {{ARGS}}

# IO-aware Welch peaks picker bench. macOS: `just features=macos-gpu bench-welch-peaks -- --device metal`
bench-welch-peaks *ARGS:
    just run-rlx-fft bench-welch-peaks {{ARGS}}

# Fusion phase bench (dev-only module). Override backends: `just features=dev,gpu bench-fusion-phases -- …`
bench-fusion-phases *ARGS:
    cargo run -p rlx-fft --bin rlx-fft {{profile}} --features dev,macos-gpu -- bench-fusion-phases {{ARGS}}

test-rlx-fft-welch-peaks *ARGS:
    cargo test -p rlx-fft welch_peaks {{profile}} {{feature_args}} {{ARGS}}

test-rlx-fft-fusion-gate *ARGS:
    cargo test -p rlx-fft --lib fusion_gate_batch_matrix io_gate --features macos-gpu {{profile}} {{ARGS}}

# --- cross-backend model harness (scripts/matrix) ---

# Run the harness on the remote host (set RLX_CUDA_HOST): sync both trees -> build+run per backend -> pull report back.
#   just matrix-remote                     # Tier-1, all host backends
#   just matrix-remote ONLY=qwen3-0.6b     # one model
#   just matrix-remote TIER=all ALL=1      # everything incl. Tier-2/NC/gated
#   just matrix-remote BACKENDS=cpu,cuda   # subset of backends
matrix-remote TIER="1" ONLY="" BACKENDS="" ALL="0":
    bash scripts/matrix/remote_run.sh "{{TIER}}" "{{ONLY}}" "{{BACKENDS}}" "{{ALL}}"

# Run the harness on THIS host (auto-detects local backends; no ssh/sync).
matrix TIER="1" ONLY="" BACKENDS="" ALL="0":
    TIER="{{TIER}}" ONLY="{{ONLY}}" BACKENDS="{{BACKENDS}}" ALL="{{ALL}}" python3 scripts/matrix/run_matrix.py

# Just sync the two working trees to the remote host (no run).
matrix-sync:
    bash scripts/matrix/sync_to_remote.sh

# --- unified TTS bench (crates/rlx-tts-bench) ---

# Full matrix → HTML under --out-dir. Isolation/resume are on by default for `run`.
#   just tts-bench run --models all --devices auto --phrases short,long --whisper --spectral --noise --clone
#   just tts-bench run --models all --devices auto --resume   # continue after kill/abort
tts-bench *ARGS:
    cargo run -p rlx-tts-bench --bin rlx-tts-bench {{profile}} {{feature_args}} -- {{ARGS}}

# Optional Piper reference for spectral: just tts-stress -- --ref-model piper --spectral
# Preflight: just tts-stress -- --n 20
# Full + resume: just tts-stress -- --n 1000 --resume
tts-stress *ARGS:
    cargo run -p rlx-tts-bench --bin rlx-tts-bench {{profile}} --features "rlx-tts,matrix-onnx" -- \
        stress --target rlx-tts --device cpu --whisper --write-corpus \
        --out-dir /tmp/rlx-tts-stress {{ARGS}}

# Probe every RLX device; product synth runs on host CPU (others skip until Device kernels).
#   just tts-backends
#   RLX_ITERS=5 just tts-backends
tts-backends *ARGS:
    cargo run -p rlx-tts --release --example backend_matrix --features macos-gpu -- {{ARGS}}

# Unified matrix: rlx-tts × available devices + Whisper (non-CPU cells skip).
tts-backends-whisper *ARGS:
    cargo run -p rlx-tts-bench --bin rlx-tts-bench {{profile}} --features "rlx-tts,matrix-onnx,macos-gpu" -- \
        run -m rlx-tts -d auto --phrases short,long --whisper --noise --no-isolate \
        --out-dir /tmp/rlx-tts-backends {{ARGS}}

# CPU + short phrase only (fast local preflight; fake adapter if no weights).
tts-bench-quick *ARGS:
    cargo run -p rlx-tts-bench --bin rlx-tts-bench {{profile}} --features matrix-onnx -- \
        run -m fake -d cpu --phrases short --noise --out-dir /tmp/tts-bench-quick {{ARGS}}

tts-bench-metal *ARGS:
    cargo run -p rlx-tts-bench --bin rlx-tts-bench {{profile}} --features "all-models,macos-gpu" -- {{ARGS}}

tts-bench-list:
    cargo run -p rlx-tts-bench --bin rlx-tts-bench {{profile}} {{feature_args}} -- list

# ── Local rlx development (sibling ../rlx checkout) ──────────────────────────
# Toggle the gitignored `.cargo/config.toml` [patch.crates-io] override that
# points every rlx-* crate at ../rlx. The committed Cargo.toml never carries a
# patch — this is the one, one-command way to build against local rlx edits.
#
#   just link-local   # edit rlx in ../rlx and build/test rlx-models against it
#   just unlink       # revert to the published =0.2.x crates (CI / publish state)
#   just relink       # refresh after editing config.toml.example

# Point rlx-* at the local sibling ../rlx working tree.
link-local:
    cp .cargo/config.toml.example .cargo/config.toml
    @echo "linked: rlx-* -> ../rlx via .cargo/config.toml (gitignored). 'just unlink' reverts."

# Revert to the published crates.io rlx-* (same as CI / `cargo publish`).
unlink:
    rm -f .cargo/config.toml
    @echo "unlinked: rlx-* now resolve to the published =0.2.x crates."

# Re-link from a freshly edited example (unlink, then link).
relink: unlink link-local

# --- SVReg / Slow SVReg JEPA world models (Ren et al. 2026, content-geometry tradeoff) ---

# All rlx-svreg tests on CPU: loss terms vs f64 references + FD, Appendix A.5 equilibrium, training, CEM.
test-svreg *ARGS:
    cargo test -p rlx-svreg --release {{ARGS}}

# GPU training follows CPU (per-step loss + encoder outputs) on every compiled-in backend.
test-svreg-backends *ARGS:
    cargo test -p rlx-svreg --release --features {{ if features == "" { "apple-silicon" } else { features } }} --test backends {{ARGS}} -- --nocapture

# Section 4 / Figure 3: circle recovery vs frequency and trajectory length.
svreg-circle *ARGS:
    cargo run -p rlx-svreg --release --example circle {{ARGS}}

# Appendix B / Figure 7: arm vs contact-driven object under a 3-D latent.
svreg-content *ARGS:
    cargo run -p rlx-svreg --release --example content_capacity {{ARGS}}

# Point navigation with CEM planning in latent space (MLP encoder on place-cell observations).
svreg-nav *ARGS:
    cargo run -p rlx-svreg --release {{feature_args}} --example point_nav {{ARGS}}

# Walled mazes (Tables 1-2): per-method sweep + selection, easy/hard planning, geodesic rho, jaggedness.
svreg-maze *ARGS:
    cargo run -p rlx-svreg --release {{feature_args}} --example maze {{ARGS}}

# Fig. 5b content acquisition during training + App. F switching from SG to SVReg.
svreg-content-dynamics *ARGS:
    cargo run -p rlx-svreg --release --example content_dynamics {{ARGS}}

# --- Functional gradient descent with adaptive representations (arXiv:2606.16926) ---

# Figure 1 — adaptive grids vs fixed-resolution FGD on L² fitting.
fgd-teaser *ARGS:
    cargo run -p rlx-fgd --release --example teaser {{ARGS}}

# Figure 2 — RKHS regression with adaptive decision trees.
fgd-regression *ARGS:
    cargo run -p rlx-fgd --release --example kernel_regression {{ARGS}}

# Figure 3 — the wave equation solved in frequency space.
fgd-wave *ARGS:
    cargo run -p rlx-fgd --release --example wave_equation {{ARGS}}

test-fgd *ARGS:
    cargo test -p rlx-fgd --release {{ARGS}}

# Needs `--features all-backends` (or macos-gpu / nvidia-gpu / amd-gpu).
test-fgd-backends *ARGS:
    cargo test -p rlx-fgd --test backend_parity --release {{feature_args}} {{ARGS}}

# Figure 4 — inverse rendering with adaptive voxel grids.
fgd-radiance *ARGS:
    cargo run -p rlx-fgd --release --example radiance {{ARGS}}

# Fetch one NeRF-Synthetic scene for `fgd-radiance` — ~38 MB pulled out of a 1.27 GB archive by HTTP range requests.
fetch-nerf-synthetic SCENE="ficus" *ARGS:
    python3 scripts/fetch_nerf_synthetic.py {{SCENE}} {{ARGS}}

# ── Kimi-K3 ──────────────────────────────────────────────────────────────────
# `just kimi -- train --model-dir … --tokens-file … --out …`; subcommands:
# info, synth, weights, trace, graph, train, worker, ping, generate, train-dist, kda-state, size.
kimi *ARGS:
    cargo run -p rlx-kimi-k3 --bin rlx-kimi-k3 --release {{feature_args}} {{ARGS}}

# How many nodes (RAM / VRAM / storage / IO / network / compute) and how fast:
# `just kimi-size --compare`, `just kimi-size --node pc-rtx4090-128 --target-tps 1`.
kimi-size *ARGS:
    cargo run -p rlx-kimi-k3 --bin rlx-kimi-k3 --release -- size {{ARGS}}

# Small checkpoint with Kimi-K3's real tensor layout (no 1.6 TB download).
kimi-synth DIR="/tmp/kimi-synth":
    cargo run -p rlx-kimi-k3 --bin rlx-kimi-k3 --release -- synth --out {{DIR}}

# Training / activation + weight dumps / distributed pipeline, on synthetic weights.
test-kimi-train *ARGS:
    cargo test -p rlx-kimi-k3 --release --features state-log --test train_stream --test inspect_export --test dist_pipeline --test state_log {{ARGS}}

# Tensor parallelism: runner (incl. sequence-parallel prefill) and training
# (whole + streamed engines, LoRA, clip norm, data parallel × TP).
test-kimi-tp *ARGS:
    cargo test -p rlx-kimi-k3 --release --test tensor_parallel_runner --test tensor_parallel_train {{ARGS}}

# Kimi-K3 TP on N GPUs of this machine, one process per GPU, collectives on
# the devices (cuda = NCCL, rocm = RCCL; cpu checks the script): tokens must
# equal one GPU's. `KIMI_TP_ARGS="--tp-wire bf16"` passes generate flags.
kimi-tp-gpus BACKEND="cuda" N="2" MODEL="":
    ./scripts/kimi_tp_multi_gpu.sh {{BACKEND}} {{N}} {{MODEL}}

# ── Small on-device models: LFM2.5, Qwen3.5-0.8B, embeddings, streaming ASR ──
# Weights land under weights/; parity recipes regenerate an f32 reference with
# `REF_PY` (default python3): transformers ≥ 5 for LMs and Moonshine streaming,
# plus sentence-transformers and peft for the embedding models.

# LiquidAI LFM2.5-230M / LFM2.5-350M HF checkpoints (rlx-lfm reads them directly).
fetch-lfm25-small:
    hf download LiquidAI/LFM2.5-230M --local-dir weights/lm/lfm2.5-230m
    hf download LiquidAI/LFM2.5-350M --local-dir weights/lm/lfm2.5-350m

# `just test-lfm25-hf-parity 350m [metal]` — logits + greedy vs transformers.
test-lfm25-hf-parity SIZE="230m" DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    dir="$PWD/weights/lm/lfm2.5-{{SIZE}}"
    [ -f "$dir/model.safetensors" ] || just fetch-lfm25-small
    ref="/tmp/lfm25-{{SIZE}}.ref.json"
    [ -f "$ref" ] || "${REF_PY:-python3}" scripts/lm_hf_reference.py "$dir" "$ref"
    RLX_TEST_DEVICE={{DEVICE}} RLX_LFM_HF_DIR="$dir" RLX_LFM_HF_REF="$ref" \
        cargo test -p rlx-lfm --release {{feature_args}} --test hf_parity_live -- --nocapture

# Qwen/Qwen3.5-0.8B post-trained, HF safetensors (1.75 GB); `fetch-qwen35-08b` pulls Base + GGUF.
fetch-qwen35-08b-instruct:
    hf download Qwen/Qwen3.5-0.8B --local-dir weights/lm/qwen3.5-0.8b

test-qwen35-hf-parity DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    dir="$PWD/weights/lm/qwen3.5-0.8b"
    [ -d "$dir" ] || just fetch-qwen35-08b-instruct
    ref="/tmp/qwen35-08b.ref.json"
    [ -f "$ref" ] || "${REF_PY:-python3}" scripts/lm_hf_reference.py "$dir" "$ref"
    RLX_TEST_DEVICE={{DEVICE}} RLX_QWEN35_HF_DIR="$dir" RLX_QWEN35_HF_REF="$ref" \
        cargo test -p rlx-qwen35 --release {{feature_args}} --test hf_parity_live -- --nocapture

# xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic: a stock Qwen3.5-9B
# (`qwen3_5`, bf16, ~19 GB) read by rlx-qwen35's HF path with no code of its own.
# Run: just qwen35 -- --weights weights/lm/dsv4pro-qwen35-9b --chat --prompt "…" [--device metal]
# (safetensors load dense f32: ~36 GB resident.)
fetch-dsv4pro-qwen35-9b:
    hf download xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic --local-dir weights/lm/dsv4pro-qwen35-9b

# Its first LAYERS decoder layers + embedding/LM head (5.8 GB at 4), by HTTP range.
fetch-dsv4pro-qwen35-9b-subset LAYERS="4":
    python3 -I scripts/hf_safetensors_subset.py xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic \
        weights/lm/dsv4pro-qwen35-9b-l{{LAYERS}} --layers {{LAYERS}}

# Parity vs transformers on the 4-layer subset (3 Gated DeltaNet + 1 full
# attention: covers the 32-value / 16-key head reorder). REF_PY needs transformers ≥ 5.3.
test-dsv4pro-qwen35-9b-parity DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    dir="$PWD/weights/lm/dsv4pro-qwen35-9b-l4"
    [ -f "$dir/model.safetensors" ] || just fetch-dsv4pro-qwen35-9b-subset 4
    ref="/tmp/dsv4pro-qwen35-9b-l4.ref.json"
    [ -f "$ref" ] || "${REF_PY:-python3}" scripts/lm_hf_reference.py "$dir" "$ref"
    RLX_TEST_DEVICE={{DEVICE}} RLX_QWEN35_HF_DIR="$dir" RLX_QWEN35_HF_REF="$ref" \
        cargo test -p rlx-qwen35 --release {{feature_args}} --test hf_parity_live -- --nocapture

# google/embeddinggemma-300m via the ungated unsloth mirror (same files).
fetch-embeddinggemma:
    hf download unsloth/embeddinggemma-300m --local-dir weights/embed/embeddinggemma-300m

# `just embeddinggemma -- --weights weights/embed/embeddinggemma-300m --text "…"`
embeddinggemma *ARGS:
    cargo run -p rlx-embeddinggemma --release {{feature_args}} {{ARGS}}

test-embeddinggemma-parity DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    dir="$PWD/weights/embed/embeddinggemma-300m"
    [ -f "$dir/model.safetensors" ] || just fetch-embeddinggemma
    ref="/tmp/embeddinggemma.ref.json"
    [ -f "$ref" ] || "${REF_PY:-python3}" scripts/embedding_hf_reference.py "$dir" "$ref" --prompt "task: search result | query: "
    RLX_TEST_DEVICE={{DEVICE}} RLX_EMBEDDINGGEMMA_DIR="$dir" RLX_EMBEDDINGGEMMA_REF="$ref" \
        cargo test -p rlx-embeddinggemma --release {{feature_args}} --test hf_parity_live -- --nocapture

# google/embeddinggemma-2 (text + image + audio, 1.5 GB) at the revision the
# null-space head was fitted against, plus that head
# (BrunoHays/embeddinggemma-2-nullspace-audio, 2.4 MB).
fetch-embeddinggemma2:
    hf download google/embeddinggemma-2 --revision 914f7f89142e33e77833254d9c9b90c3cef7303b --local-dir weights/embed/embeddinggemma-2
    hf download BrunoHays/embeddinggemma-2-nullspace-audio nullspace_audio_head.safetensors --revision 0222035d2bb6e8baa9949b026a87368c520f8eba --local-dir weights/embed/embeddinggemma-2-nullspace-audio

# Text + audio embeddings and the null-space audio head vs HF + sentence-transformers,
# stage by stage (features, tower layers 2/6/12, soft tokens, ids, embeddings, pools, z).
# The reference needs the head author's pins: transformers 5.20.2, torch 2.14.1,
# sentence-transformers 6.1.0, torchaudio 2.11.0, soundfile (REF_PY=… to pick the venv).
test-embeddinggemma2-parity DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    dir="$PWD/weights/embed/embeddinggemma-2"
    head="$PWD/weights/embed/embeddinggemma-2-nullspace-audio/nullspace_audio_head.safetensors"
    [ -f "$dir/model.safetensors" ] && [ -f "$head" ] || just fetch-embeddinggemma2
    ref="$PWD/fixtures/embeddinggemma2"
    [ -d "$ref/float32" ] || "${REF_PY:-python3}" -I scripts/embeddinggemma2_reference.py \
        --model-dir "$dir" --head "$head" --out "$ref" --dtype float32 \
        assets/harness/jfk_16k.wav crates/rlx-f5tts/tests/fixtures/prompt.wav
    RLX_EMBEDDINGGEMMA2_DEVICE={{DEVICE}} RLX_EMBEDDINGGEMMA2_DIR="$dir" RLX_EMBEDDINGGEMMA2_HEAD="$head" \
    RLX_EMBEDDINGGEMMA2_REF="$ref/float32" RLX_ENV_WARN_UNKNOWN=0 \
        cargo test -p rlx-gemma --release {{feature_args}} --test embedding_gemma2_parity -- --nocapture

# Gemma 4 E2B audio tower vs HF, stage by stage, on every Apple backend. Fixtures
# from scripts/gemma4_audio_reference.py (5 s of JFK; needs transformers >= 5.18).
test-gemma4-audio-parity:
    #!/usr/bin/env bash
    set -euo pipefail
    ckpt=$(ls -d ~/.cache/huggingface/hub/models--google--gemma-4-E2B-it-qat-mobile-transformers/snapshots/*/ 2>/dev/null | head -1)
    [ -n "$ckpt" ] || { hf download google/gemma-4-E2B-it-qat-mobile-transformers; ckpt=$(ls -d ~/.cache/huggingface/hub/models--google--gemma-4-E2B-it-qat-mobile-transformers/snapshots/*/ | head -1); }
    [ -f fixtures/gemma4_audio/feats.bin ] || "${REF_PY:-python3}" -I scripts/gemma4_audio_reference.py "$ckpt" assets/harness/jfk_16k.wav fixtures/gemma4_audio
    cargo test -p rlx-gemma --release --features macos-gpu --test gemma4_audio_parity -- --nocapture --test-threads 1

fetch-jina-v5:
    hf download jinaai/jina-embeddings-v5-text-nano --local-dir weights/embed/jina-embeddings-v5-text-nano

# `just jina-v5 -- --weights weights/embed/jina-embeddings-v5-text-nano --task retrieval --text "…"`
jina-v5 *ARGS:
    cargo run -p rlx-jina-v5 --release {{feature_args}} {{ARGS}}

# TASK: retrieval | text-matching | clustering | classification
test-jina-v5-parity TASK="retrieval" DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    dir="$PWD/weights/embed/jina-embeddings-v5-text-nano"
    [ -f "$dir/model.safetensors" ] || just fetch-jina-v5
    ref="/tmp/jina-v5-nano-{{TASK}}.ref.json"
    [ -f "$ref" ] || "${REF_PY:-python3}" scripts/embedding_hf_reference.py "$dir" "$ref" --task {{TASK}} --prompt-name query
    RLX_TEST_DEVICE={{DEVICE}} RLX_JINA_V5_DIR="$dir" RLX_JINA_V5_REF="$ref" \
        cargo test -p rlx-jina-v5 --release {{feature_args}} --test hf_parity_live -- --nocapture

# knowledgator EdgeCoder (DeBERTa-v2 encoders). WHICH: multilingual-61m | 31m
fetch-edgecoder WHICH="multilingual-61m":
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{WHICH}}" in
        multilingual-61m) repo=EdgeCoder-Multilingual-61M ;;
        31m) repo=EdgeCoder-31M ;;
        *) echo "WHICH must be multilingual-61m or 31m" >&2; exit 1 ;;
    esac
    hf download knowledgator/$repo config.json model.safetensors tokenizer.json \
        --local-dir weights/embed/edgecoder-{{WHICH}}

# `just deberta --weights weights/embed/edgecoder-multilingual-61m --text "…"`
[positional-arguments]
deberta *ARGS:
    cargo run -p rlx-deberta --release {{feature_args}} -- "$@"

# HF transformers parity (f32 last hidden state). WHICH: multilingual-61m | 31m
test-deberta-parity WHICH="multilingual-61m" DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    dir="$PWD/weights/embed/edgecoder-{{WHICH}}"
    [ -f "$dir/model.safetensors" ] || just fetch-edgecoder {{WHICH}}
    ref="/tmp/edgecoder-{{WHICH}}.ref.json"
    [ -f "$ref" ] || "${REF_PY:-python3}" scripts/deberta_reference.py "$dir" "$ref"
    RLX_TEST_DEVICE={{DEVICE}} RLX_DEBERTA_DIR="$dir" RLX_DEBERTA_REF="$ref" \
        cargo test -p rlx-deberta --release {{feature_args}} --test hf_parity_live -- --nocapture

# Speed / peak memory / precision vs HF transformers, one process per case.
# `just features=metal,mlx,gpu bench-deberta cpu,metal,mlx,gpu cpu,mps`; report in /tmp/deberta-bench/report.md.
# Precision rows need `/tmp/edgecoder-*.ref.json` (`just test-deberta-parity` writes them).
bench-deberta RLX_DEVICES="cpu" HF_DEVICES="cpu" LENS="16,128,512,2048":
    #!/usr/bin/env bash
    set -euo pipefail
    bin=$(cargo build -p rlx-deberta --release {{feature_args}} --example bench --message-format=json \
        | python3 -I -c 'import sys,json;[print(m["executable"]) for m in map(json.loads,sys.stdin) if m.get("reason")=="compiler-artifact" and m["target"]["name"]=="bench" and m.get("executable")]')
    python3 -I scripts/deberta_bench.py --bin "$bin" --python "${REF_PY:-python3}" \
        --rlx-devices {{RLX_DEVICES}} --hf-devices {{HF_DEVICES}} --lens {{LENS}} --out /tmp/deberta-bench

# Weight-free: real manifests + HF bucket table, tiny graph vs host reference,
# training gradients vs finite differences.
test-deberta:
    cargo test -p rlx-deberta --release --features train --lib --test manifest --test synthetic

# DeBERTa heads and v1 checkpoints the heads tests use (each under 750 MB). WHICH:
# nli-deberta-v3-xsmall | pii-deberta-v3-xsmall | deberta-base | deberta-base-mnli |
# deberta-v3-xsmall-squad2 | deberta-v3-hellaswag
fetch-deberta WHICH:
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{WHICH}}" in
        nli-deberta-v3-xsmall) repo=cross-encoder/nli-deberta-v3-xsmall; dir=cls; files="config.json model.safetensors tokenizer.json" ;;
        pii-deberta-v3-xsmall) repo=mukuls9971/pii-deberta-v3-xsmall; dir=cls; files="config.json model.safetensors tokenizer.json" ;;
        deberta-base) repo=microsoft/deberta-base; dir=embed; files="config.json pytorch_model.bin vocab.json merges.txt tokenizer_config.json" ;;
        deberta-base-mnli) repo=microsoft/deberta-base-mnli; dir=cls; files="config.json pytorch_model.bin vocab.json merges.txt tokenizer_config.json" ;;
        deberta-v3-xsmall-squad2) repo=nlpconnect/deberta-v3-xsmall-squad2; dir=cls; files="config.json pytorch_model.bin tokenizer.json tokenizer_config.json special_tokens_map.json" ;;
        deberta-v3-hellaswag) repo=Peppizza/deberta_v3_finetune_hellaswag; dir=cls; files="config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json" ;;
        *) echo "unknown WHICH {{WHICH}}" >&2; exit 1 ;;
    esac
    hf download $repo $files --local-dir weights/$dir/{{WHICH}}

# Tiny random checkpoint of every variant vs transformers (needs REF_PY with torch + transformers).
test-deberta-variants DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    [ -f /tmp/deberta-variants/variants.json ] || "${REF_PY:-python3}" -I scripts/deberta_variants_reference.py /tmp/deberta-variants
    RLX_TEST_DEVICE={{DEVICE}} RLX_DEBERTA_VARIANTS=/tmp/deberta-variants \
        cargo test -p rlx-deberta --release {{feature_args}} --test variants_live -- --nocapture

# A real classifier / v1 checkpoint vs transformers. DIR e.g. weights/cls/nli-deberta-v3-xsmall
test-deberta-heads DIR DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    ref="/tmp/$(basename {{DIR}}).heads.json"
    [ -f "$ref" ] || "${REF_PY:-python3}" -I scripts/deberta_heads_reference.py {{DIR}} "$ref"
    RLX_TEST_DEVICE={{DEVICE}} RLX_DEBERTA_DIR="$PWD/{{DIR}}" RLX_DEBERTA_HEADS_REF="$ref" \
        cargo test -p rlx-deberta --release {{feature_args}} --test heads_live -- --nocapture

# Fine-tuning vs torch on the same steps: TASK sequence|token|qa|choice|mlm, DATA JSON
# lines (see crate README); DROPOUT on (both sides) or off.
test-deberta-finetune DIR TASK DATA STEPS="10" LR="1e-4" BATCH="4" DROPOUT="on":
    #!/usr/bin/env bash
    set -euo pipefail
    out=/tmp/deberta-finetune; rm -rf $out; mkdir -p $out
    cargo run -p rlx-deberta --release --features train{{ if features != "" { "," + features } else { "" } }} -- finetune \
        --weights {{DIR}} --task {{TASK}} --data {{DATA}} --out $out/final --save-init $out/init \
        --steps {{STEPS}} --lr {{LR}} --batch {{BATCH}} --max-len 32 --warmup none \
        {{ if DROPOUT == "on" { "" } else { "--no-dropout" } }} > $out/losses.json
    "${REF_PY:-python3}" -I scripts/deberta_finetune_reference.py --init $out/init --final $out/final \
        --data {{DATA}} --losses $out/losses.json --task {{TASK}} --steps {{STEPS}} --lr {{LR}} \
        --batch {{BATCH}} --max-len 32 {{ if DROPOUT == "on" { "--dropout" } else { "" } }}

# LiquidAI/d1-3B (6.2 GB bf16): System One decision model on LFM2.5-VL-3B.
fetch-d1:
    hf download LiquidAI/d1-3B --local-dir weights/lm/d1-3b

# `just d1 -- --weights weights/lm/d1-3b --state "…" --questions '{"q": {"type": "noul", "instructions": "…"}}' [--image P]`
d1 *ARGS:
    cargo run -p rlx-d1 --release {{feature_args}} {{ARGS}}

# Prompt rendering + answers vs d1's own prompt.py (no weights).
test-d1:
    cargo test -p rlx-d1 {{feature_args}}

# Real-weight parity vs LiquidAI's code (fp32 CPU reference, `REF_PY` needs transformers>=5.14, torchvision, Pillow).
test-d1-parity DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    dir="$PWD/weights/lm/d1-3b"
    [ -f "$dir/model.safetensors" ] || just fetch-d1
    ref="${D1_REF:-/tmp/d1ref}"; imgs="${D1_IMAGES:-/tmp/d1img}"
    [ -f "$ref/ref.json" ] || "${REF_PY:-python3}" scripts/d1_reference.py --model "$dir" --images "$imgs" --out "$ref"
    RLX_D1_DEVICE={{DEVICE}} RLX_D1_DIR="$dir" RLX_D1_IMAGES="$imgs" RLX_D1_REF_DIR="$ref" \
        cargo test -p rlx-d1 --release {{feature_args}} --test real_weights -- --nocapture --test-threads=1

# LiquidAI/d1-3B-GGUF: Q4_K_M + Q8_0 text, Q8_0 + F16 mmproj, plus the tokenizer/config files the GGUF repo lacks.
fetch-d1-gguf:
    hf download LiquidAI/d1-3B-GGUF d1-3B-Q4_K_M.gguf d1-3B-Q8_0.gguf mmproj-d1-3B-Q8_0.gguf mmproj-d1-3B-F16.gguf --local-dir weights/lm/d1-3b-gguf
    hf download LiquidAI/d1-3B tokenizer.json tokenizer_config.json config.json processor_config.json --local-dir weights/lm/d1-3b-gguf

# Quantized d1 vs llama.cpp on the same GGUF (fixture from scripts/d1_llama_reference.py) + mmproj tower vs HF.
test-d1-gguf-parity QUANT="Q4_K_M" DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    dir="$PWD/weights/lm/d1-3b-gguf"
    [ -f "$dir/d1-3B-{{QUANT}}.gguf" ] || just fetch-d1-gguf
    RLX_D1_DEVICE={{DEVICE}} RLX_D1_QUANT={{QUANT}} RLX_D1_GGUF_DIR="$dir" \
        RLX_D1_IMAGES="${D1_IMAGES:-/tmp/d1img}" RLX_D1_REF_DIR="${D1_REF:-/tmp/d1ref}" \
        cargo test -p rlx-d1 --release {{feature_args}} --test gguf_parity -- --nocapture --test-threads=1

# perplexity-ai/pplx-decider-flash-gguf-v1.2: Q8_0 backbone + readout (5.2 GB) and F16 mmproj (672 MB).
fetch-pplx-decider:
    hf download perplexity-ai/pplx-decider-flash-gguf-v1.2 --local-dir weights/lm/pplx-decider-flash-gguf

# The bf16 base checkpoint (9 GB) — only needed to regenerate the parity references.
fetch-pplx-decider-hf:
    hf download perplexity-ai/pplx-decider-flash-v1.2 --local-dir weights/lm/pplx-decider-flash

# `just pplx-decider -- --weights weights/lm/pplx-decider-flash-gguf --state "…" --questions '{"q": {"type": "noul", "instructions": "…"}}'`
pplx-decider *ARGS:
    cargo run -p rlx-pplx-decider --release {{feature_args}} {{ARGS}}

# Prompt rendering, answers and image preprocessing vs the reference (no weights).
test-pplx-decider:
    cargo test -p rlx-pplx-decider {{feature_args}} --lib
    cargo test -p rlx-pplx-decider {{feature_args}} --test reference_parity prompt_text_is_byte_identical
    cargo test -p rlx-pplx-decider {{feature_args}} --test reference_parity_images preprocessing_is_bit_exact

# Real-weight parity vs Perplexity's own code: token ids, logits vs the dequantized-Q8_0 reference, probabilities vs bf16.
# Regenerate the fixtures with scripts/pplx_decider_reference.py (`REF_PY` needs transformers>=5.17, torchvision, Pillow, gguf).
test-pplx-decider-parity DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    dir="$PWD/weights/lm/pplx-decider-flash-gguf"
    [ -f "$dir/decider-flash-v1.2-q8_0.gguf" ] || just fetch-pplx-decider
    PPLX_DECIDER_DEVICE={{DEVICE}} PPLX_DECIDER_GGUF="$dir" \
        cargo test -p rlx-pplx-decider --release {{feature_args}} --features libjpeg-turbo --test reference_parity --test reference_parity_images --test tokenizer_parity -- --nocapture --test-threads=1

# RecursiveSI/flint: the BF16 checkpoint (80 GB, 15 shards) + tokenizer. Experts
# are paged from it at run time, so it stays on disk rather than in RAM.
fetch-flint:
    hf download RecursiveSI/flint --local-dir weights/lm/flint --exclude 'sglang/*' --exclude 'assets/*'

# `just flint -- --weights weights/lm/flint --prompt "…" [--device cpu|metal] [--sample] [--timing]`
flint *ARGS:
    cargo run -p rlx-flint --release {{feature_args}} {{ARGS}}

# Config, masks, chat template, paged-vs-resident and torch parity on the
# synthetic checkpoint (no weights needed).
test-flint:
    cargo test -p rlx-flint --release {{feature_args}}

# Block-quantize Flint's routed experts (74 GB bf16) into a store the runner
# reads with `--experts DIR`: SCHEME q8_0 (40 GB) or q4_0 (21 GB).
flint-quantize SCHEME="q4_0" OUT="weights/lm/flint-experts-q4_0":
    cargo run -p rlx-flint --release {{feature_args}} -- quantize --weights weights/lm/flint --scheme {{SCHEME}} --out {{OUT}}

# The real checkpoint against scripts/flint_reference.py at every position of a
# chat prompt (decode and chunked prefill), plus its tensor manifest.
test-flint-parity DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    dir="$PWD/weights/lm/flint"
    [ -f "$dir/model.safetensors.index.json" ] || just fetch-flint
    ref=/tmp/flint-reference.safetensors
    [ -f "$ref" ] || python3 scripts/flint_reference.py --model-dir "$dir" \
        --text "Write a Python function that reverses a string." --chat --out "$ref"
    RLX_FLINT_DIR="$dir" RLX_FLINT_REF="$ref" RLX_FLINT_DEVICE={{DEVICE}} \
        cargo test -p rlx-flint --release {{feature_args}} --test real_weights --test config_and_manifest -- --nocapture

# SIZE: tiny (176 MB) | small (561 MB) | medium (1.06 GB)
fetch-moonshine-streaming SIZE="tiny":
    hf download moonshine-ai/moonshine-streaming-{{SIZE}} --local-dir weights/asr/moonshine-streaming-{{SIZE}}

# `just moonshine-streaming -- --weights weights/asr/moonshine-streaming-tiny --wav clip.wav`
moonshine-streaming *ARGS:
    cargo run -p rlx-moonshine-streaming --release {{feature_args}} {{ARGS}}

test-moonshine-streaming-parity SIZE="tiny" DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    dir="$PWD/weights/asr/moonshine-streaming-{{SIZE}}"
    [ -f "$dir/model.safetensors" ] || just fetch-moonshine-streaming {{SIZE}}
    wav="$PWD/assets/harness/jfk_16k.wav"
    ref="/tmp/moonshine-streaming-{{SIZE}}.ref.json"
    [ -f "$ref" ] || "${REF_PY:-python3}" scripts/moonshine_streaming_reference.py "$dir" "$wav" "$ref"
    RLX_TEST_DEVICE={{DEVICE}} RLX_MOONSHINE_STREAMING_DIR="$dir" RLX_MOONSHINE_STREAMING_REF="$ref" \
    RLX_MOONSHINE_STREAMING_WAV="$wav" \
        cargo test -p rlx-moonshine-streaming --release {{feature_args}} --test hf_parity_live -- --nocapture

# Cohere Transcribe 2 (`cohere_asr_v2`): MODEL cohere-transcribe-2.0-nano (450M, 0.9 GB) | cohere-transcribe-2.0 (2.1B, 4.3 GB)
fetch-cohere-asr MODEL="cohere-transcribe-2.0-nano":
    hf download CohereLabs/{{MODEL}} --local-dir weights/asr/{{MODEL}} \
        --exclude "assets/*" --exclude fp8_scales.safetensors

# `just cohere-asr --wav clip.wav [--language en] [--mode clean] [--weights weights/asr/cohere-transcribe-2.0]`
cohere-asr *ARGS:
    cargo run -p rlx-cohere-asr --release {{feature_args}} -- --weights weights/asr/cohere-transcribe-2.0-nano {{ARGS}}

# No weights: both checkpoints' config + tensor-manifest contracts, frontend, buckets
test-cohere-asr:
    cargo test -p rlx-cohere-asr --release --lib --test contract

# Stage-by-stage parity vs transformers (REF_PY: transformers from main + torch + soundfile)
test-cohere-asr-parity DEVICE="cpu" MODEL="cohere-transcribe-2.0-nano":
    #!/usr/bin/env bash
    set -euo pipefail
    dir="$PWD/weights/asr/{{MODEL}}"
    [ -f "$dir/model.safetensors" ] || just fetch-cohere-asr {{MODEL}}
    ref="$PWD/.cache/cohere-asr-ref/{{MODEL}}"
    clips="$PWD/weights/asr/cohere-transcribe-2.0-nano/tests/audio"
    [ -d "$clips" ] || just fetch-cohere-asr
    [ -d "$ref" ] || "${REF_PY:-.venv-cohere-asr/bin/python}" scripts/cohere_asr_reference.py \
        --model "$dir" --out "$ref" --language en "$clips"/en_us-*.wav
    RLX_TEST_DEVICE={{DEVICE}} RLX_COHERE_ASR_DIR="$dir" RLX_COHERE_ASR_REF="$ref" \
        cargo test -p rlx-cohere-asr --release {{feature_args}} --test hf_parity -- --nocapture

# The checkpoint's FLEURS clips (28 × 2 modes) vs NeMo's published transcripts
test-cohere-asr-samples DEVICE="cpu" MODEL="cohere-transcribe-2.0-nano":
    RLX_TEST_DEVICE={{DEVICE}} RLX_COHERE_ASR_DIR="$PWD/weights/asr/{{MODEL}}" \
        cargo test -p rlx-cohere-asr --release {{feature_args}} --test samples -- --nocapture

# ── Browser (wasm32) build of the small models: crates/rlx-models-web ────────
# `+simd128` is ~2.8× faster than scalar wasm and runs in every current
# browser and Node; getrandom (via tokenizers) needs the JS backend cfg.
web_models_rustflags := '--cfg getrandom_backend="wasm_js" -C target-feature=+simd128'

# TARGET: web (ES module for the demo page → web/pkg) | nodejs (→ pkg-node)
web-models-build TARGET="web":
    #!/usr/bin/env bash
    set -euo pipefail
    # The browser build carries WebGPU; Node has none.
    # (`${feat[@]+…}`: an empty array under `set -u` fails in macOS's bash 3.2.)
    if [ "{{TARGET}}" = web ]; then out=web/pkg; feat=(-- --features webgpu,webgl); else out=pkg-node; feat=(); fi
    RUSTFLAGS='{{web_models_rustflags}}' CARGO_TARGET_DIR=target/wasm \
        wasm-pack build crates/rlx-models-web --target {{TARGET}} --release --out-dir "$out" --no-typescript ${feat[@]+"${feat[@]}"}

# The wasm build under Node vs the HF references (`just test-*-parity` writes them to /tmp).
web-models-parity: (web-models-build "nodejs")
    node crates/rlx-models-web/node/parity.mjs "$PWD/weights" /tmp

# Native: loading from in-memory files (the browser path) == loading from a directory.
test-web-models-memory:
    RLX_WEB_WEIGHTS="$PWD/weights" cargo test -p rlx-models-web --release --test memory_source

# Demo page at http://127.0.0.1:8787/crates/rlx-models-web/web/
web-models-serve: (web-models-build "web")
    python3 crates/rlx-models-web/web/serve.py

# Open Genmoji's prompt pipeline as a static site in OUT: Qwen3.5-0.8B in Web
# Workers (streamed from the Hugging Face Hub), genmoji.html as index.html.
# Any static host serves it; `python3 -m http.server -d OUT` to try it locally.
# The image side reads `rlx-genmoji --fast --export-web DIR`'s files from
# OUT/genmoji/ (or `?imageBase=URL`); IMAGES=DIR links them in. Each worker
# fetches its tensors by HTTP Range, so the host must honour Range requests
# (`python3 -m http.server` does not).
genmoji-web-dist OUT="target/genmoji-web" IMAGES="": (web-models-build "web")
    #!/usr/bin/env bash
    set -euo pipefail
    w=crates/rlx-models-web/web
    mkdir -p "{{OUT}}/pkg"
    cp "$w/genmoji.html" "{{OUT}}/index.html"
    cp "$w/genmoji.js" "$w/genmoji_prompt.js" "$w/genmoji_image.js" "$w/genmoji_image_worker.js" \
      "$w/pipeline.js" "$w/pipeline_worker.js" "{{OUT}}/"
    if [ -n "{{IMAGES}}" ]; then ln -sfn "$(cd "{{IMAGES}}" && pwd)" "{{OUT}}/genmoji"; fi
    cp "$w/pkg/rlx_models_web.js" "$w/pkg/rlx_models_web_bg.wasm" "{{OUT}}/pkg/"
    du -sh "{{OUT}}"

# Headless Chrome: MODEL = moonshine-streaming-tiny | embeddinggemma | jina-v5 | lfm2.5-230m | …
web-models-selftest MODEL="moonshine-streaming-tiny": (web-models-build "web")
    crates/rlx-models-web/web/selftest.sh {{MODEL}}

# Browser: `just web-models-serve`, open /crates/rlx-models-web/web/edgecoder.html (Hub weights).
# EdgeCoder 61M / 31M example: few-shot topics + replaced words (WHICH multilingual-61m | 31m)
edgecoder WHICH="multilingual-61m" *ARGS:
    cargo run -p rlx-deberta --release --example edgecoder -- --weights weights/embed/edgecoder-{{WHICH}} {{ARGS}}

# Same topics and top replaced words; similarities and probabilities within 1e-3.
# edgecoder.html in headless Chrome vs the native example (local weights; BACKEND cpu | webgpu | auto)

edgecoder-web-selftest WHICH="multilingual-61m" BACKEND="cpu" WORKERS="": (web-models-build "web")
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{WHICH}}" in multilingual-61m) repo=EdgeCoder-Multilingual-61M ;; 31m) repo=EdgeCoder-31M ;; *) echo "WHICH: multilingual-61m | 31m" >&2; exit 2 ;; esac
    cargo run -q -p rlx-deberta --release --example edgecoder -- --weights weights/embed/edgecoder-{{WHICH}} --json > /tmp/edgecoder-native.json
    # A free port: another dev server may hold 8787.
    export PORT=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
    crates/rlx-models-web/web/run_page.sh chrome "edgecoder.html?selftest=1&weights=local&model=$repo&backend={{BACKEND}}&workers={{WORKERS}}" 600 \
        | grep '^{' | tail -1 > /tmp/edgecoder-web.json
    python3 - /tmp/edgecoder-native.json /tmp/edgecoder-web.json <<'PY'
    import json, sys
    n, w = (json.load(open(f)) for f in sys.argv[1:])
    assert w.get("ok"), w
    d = max([abs(a - b) for a, b in zip(n["sims"], w["sims"])] + [abs(a[1] - b[1]) for a, b in zip(n["rtd"], w["rtd"])] + [0])
    same = n["topics"] == w["topics"] and [r[0] for r in n["rtd"]] == [r[0] for r in w["rtd"]]
    print(f"{w['model']} on {w['backend']} ({w['workers']} workers): topics {w['right']}/{w['total']}, top replaced words {[r[0] for r in w['rtd']]}")
    print(f"  {w['mb']} MB loaded in {w['load_ms']} ms, first run {w['run_ms']} ms, warm-up {w['warm_ms']} ms, "
          f"a typed sentence {w['typed_ms']} ms; max |d| vs native {d:.1e}")
    sys.exit(0 if same and d < 1e-3 else 1)
    PY

# Timing in a headless browser: BROWSER chrome | firefox, BACKEND cpu | webgpu | webgl.
web-models-bench MODEL="moonshine-streaming-tiny" BACKEND="webgpu" BROWSER="chrome": (web-models-build "web")
    crates/rlx-models-web/web/run_page.sh {{BROWSER}} "bench.html?model={{MODEL}}&backend={{BACKEND}}&runs=3" 900

# LiquidAI LFM3-Audio-2B GGUF: the Q4_K_M LM + F16 mmproj (~1.7 GB). QUANT picks
# the LM (Q4_0, Q4_K_M, Q8_0, F16, BF16); F16 is what the parity test runs.
fetch-lfm3-audio QUANT="Q4_K_M" MMPROJ="F16":
    hf download LiquidAI/LFM3-Audio-2B-GGUF LFM3-Audio-2B-{{QUANT}}.gguf mmproj-LFM3-Audio-2B-{{MMPROJ}}.gguf --local-dir weights/lm/lfm3-audio-2b-gguf

# The bf16 checkpoint (4 GB + codec) — only needed to regenerate the parity reference.
fetch-lfm3-audio-hf:
    hf download LiquidAI/LFM3-Audio-2B --local-dir weights/lm/lfm3-audio-2b

# Majorana 1 (Inkling-2-Mini at 1.716 bpw): the packed checkpoint (5.6 GB).
fetch-majorana:
    hf download SyzygyResearch/Majorana-1 --local-dir weights/lm/majorana-1 --exclude 'assets/*' --exclude '*.py'

# Decode it into the stock Inkling-2-Mini text checkpoint (27 GB) that `rlx-inkling2 --weights` runs.
majorana-materialize PACKED="weights/lm/majorana-1" OUT="weights/lm/majorana-1-decoded":
    cargo run -p rlx-inkling --release --example majorana_materialize -- {{PACKED}} {{OUT}}

# Voltron Mini (LFM3-1.7B + conditional n-gram memory): model.safetensors + ngram_mmap/ (~9.6 GB).
fetch-voltron:
    hf download Akahsizrr/voltron-1.2-mini --local-dir weights/lm/voltron-1.2-mini --exclude '*.py' --exclude '*.png'

# `just voltron --prompt "What is 17 * 23?" [--think] [--max-new N] [--backbone-only]`
voltron *ARGS:
    cargo run -p rlx-voltron --release --example generate -- --weights weights/lm/voltron-1.2-mini {{ARGS}}

# Parity vs `scripts/voltron_reference.py` (torch). Without WEIGHTS: a tiny random
# model in the published layouts. With WEIGHTS: the real release at the last positions.
test-voltron-parity PY=".venv/bin/python" WEIGHTS="":
    #!/usr/bin/env bash
    set -euo pipefail
    out="$(mktemp -d)"
    if [ -n "{{WEIGHTS}}" ]; then
        ids=$({{PY}} -I -c 'import sys; from tokenizers import Tokenizer; t = Tokenizer.from_file(sys.argv[1]); text = "<|im_start|>user\nCompute the sum of the squares of 1, 2, 3 and 4, then write def square(x): return x * x<|im_end|>\n<|im_start|>assistant\n<think></think>"; print(",".join(map(str, [t.token_to_id("<|startoftext|>")] + t.encode(text, add_special_tokens=False).ids)))' "{{WEIGHTS}}/tokenizer.json")
        {{PY}} -I scripts/voltron_reference.py --out "$out" --weights "{{WEIGHTS}}" --ids "$ids" --keep 4
        RLX_VOLTRON_REF="$out" RLX_VOLTRON_WEIGHTS="{{WEIGHTS}}" cargo test -p rlx-voltron --release --test reference -- --nocapture
    else
        {{PY}} -I scripts/voltron_reference.py --out "$out"
        RLX_VOLTRON_REF="$out" cargo test -p rlx-voltron --test reference -- --nocapture
        RLX_LFM3_HF_REF="$out" cargo test -p rlx-lfm3-audio --test hf_text_lm -- --nocapture
    fi
    rm -rf "$out"

# Odesa-1 Pro (Whisper-large-v3 encoder + Gemma-4-26B-A4B, ~52 GB bf16; ~110 GB RAM as f32).
fetch-odesa:
    hf download SperoAI/odesa-1-pro --local-dir weights/asr/odesa-1-pro --exclude '*.py' --exclude 'pipeline/*' --exclude 'vllm_plugin/*' --exclude 'arbiters/*'

# `just odesa --wav clip16k.wav [--prompt "…"] [--device metal] [--max-tokens N]`
odesa *ARGS:
    cargo run -p rlx-odesa --release --features "{{features}}" --example transcribe -- --weights weights/asr/odesa-1-pro {{ARGS}}

# Parity vs `scripts/odesa_reference.py` (transformers' WhisperEncoder + Gemma4TextModel
# + WhisperFeatureExtractor; never the checkpoint's own code) on a tiny random model
# built from odesa's config.json. PY needs torch + transformers with Gemma 4.
test-odesa-parity PY=".venv/bin/python" DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    out="$(mktemp -d)"
    hf download SperoAI/odesa-1-pro config.json --local-dir "$out/release" >/dev/null
    {{PY}} -I scripts/odesa_reference.py --config "$out/release/config.json" --out "$out"
    feat=""; [ "{{DEVICE}}" != cpu ] && feat="--features {{DEVICE}}"
    RLX_ODESA_REF="$out" RLX_ODESA_DEVICE="{{DEVICE}}" cargo test -p rlx-odesa --release $feat --test reference -- --nocapture
    rm -rf "$out"

# WeMM-Embedding-Omni 0.9B (text embeddings on rlx-qwen35; 1.9 GB bf16).
fetch-wemm SIZE="0.9B":
    hf download tencent/WeMM-Embedding-Omni-{{SIZE}} --local-dir weights/embed/wemm-embedding-omni-{{lowercase(SIZE)}} --exclude '*.py' --exclude 'assets/*'

# `just wemm [--instruction "…"] [--dim 256] [--device metal] "text" "text" …`
wemm *ARGS:
    cargo run -p rlx-wemm --release --features "{{features}}" --example embed -- --weights weights/embed/wemm-embedding-omni-0.9b {{ARGS}}

# Text embeddings vs `scripts/wemm_reference.py` (transformers' Qwen3_5TextModel,
# f32, on the release's tensors). PY needs torch + transformers with Qwen3.5.
test-wemm-parity PY=".venv/bin/python" WEIGHTS="weights/embed/wemm-embedding-omni-0.9b" DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    out="$(mktemp -d)"
    weights="$(cd "{{WEIGHTS}}" && pwd)"  # tests run from the crate directory
    {{PY}} -I scripts/wemm_reference.py --weights "$weights" --out "$out/ref.json"
    feat=""; [ "{{DEVICE}}" != cpu ] && feat="--features {{DEVICE}}"
    RLX_WEMM_WEIGHTS="$weights" RLX_WEMM_REF="$out/ref.json" RLX_WEMM_DEVICE="{{DEVICE}}" cargo test -p rlx-wemm --release $feat --test reference -- --nocapture
    rm -rf "$out"

# Molmo3 (text prompts only; f32 checkpoints: 4B ≈ 18 GB, 8B ≈ 33 GB).
fetch-molmo3 SIZE="4B":
    hf download allenai/Molmo3-{{SIZE}} --local-dir weights/vlm/molmo3-{{lowercase(SIZE)}} --exclude '*.png'

# `just molmo3 --prompt "…" [--max-tokens N] [--device metal]`
molmo3 *ARGS:
    cargo run -p rlx-molmo3 --release --features "{{features}}" --example chat -- --weights weights/vlm/molmo3-4b {{ARGS}}

# Text path vs `scripts/molmo3_reference.py` (transformers' Molmo3, tiny, written back in
# the release layout). PY needs torch + transformers with Molmo3.
test-molmo3-parity PY=".venv/bin/python" DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    out="$(mktemp -d)"
    hf download allenai/Molmo3-8B config.json --local-dir "$out/release" >/dev/null
    {{PY}} -I scripts/molmo3_reference.py --config "$out/release/config.json" --out "$out"
    feat=""; [ "{{DEVICE}}" != cpu ] && feat="--features {{DEVICE}}"
    RLX_MOLMO3_REF="$out" RLX_MOLMO3_DEVICE="{{DEVICE}}" cargo test -p rlx-molmo3 --release $feat -- --nocapture
    rm -rf "$out"

# FLUNG flow-map text diffusion (black-forest-labs/flung-8b, 18 GB bf16).
fetch-flung:
    hf download black-forest-labs/flung-8b --local-dir weights/lm/flung-8b --exclude '*.gif' --exclude '*.py'

# `just flung --prompt "…" [--steps 64] [--max-tokens 256] [--seed N] [--device metal]`
flung *ARGS:
    cargo run -p rlx-flung --release --features "{{features}}" --example chat -- --weights weights/lm/flung-8b {{ARGS}}

# Denoiser + sampler vs `scripts/flung_reference.py` (torch transcription, tiny model).
test-flung-parity PY=".venv/bin/python" DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    out="$(mktemp -d)"
    {{PY}} -I scripts/flung_reference.py --out "$out"
    feat=""; [ "{{DEVICE}}" != cpu ] && feat="--features {{DEVICE}}"
    RLX_FLUNG_REF="$out" RLX_FLUNG_DEVICE="{{DEVICE}}" cargo test -p rlx-flung --release $feat -- --nocapture
    rm -rf "$out"

# ZAYA (Zyphra; ZAYA1.5-8B-Diffusion decoded autoregressively; 19 GB bf16, ~35 GB RAM as f32).
fetch-zaya:
    hf download Zyphra/ZAYA1.5-8B-Diffusion --local-dir weights/lm/zaya1.5-8b-diffusion --exclude 'assets/*' --exclude 'draft-heads.safetensors'

# `just zaya --prompt "…" [--think] [--max-tokens N] [--device metal]`
zaya *ARGS:
    cargo run -p rlx-zaya --release --features "{{features}}" --example chat -- --weights weights/lm/zaya1.5-8b-diffusion {{ARGS}}

# vs `scripts/zaya_reference.py` (transformers' ZayaForCausalLM, tiny). PY needs transformers with ZAYA.
test-zaya-parity PY=".venv/bin/python" DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    out="$(mktemp -d)"
    hf download Zyphra/ZAYA1.5-8B-Diffusion config.json --local-dir "$out/release" >/dev/null
    {{PY}} -I scripts/zaya_reference.py --config "$out/release/config.json" --out "$out"
    feat=""; [ "{{DEVICE}}" != cpu ] && feat="--features {{DEVICE}}"
    RLX_ZAYA_REF="$out" RLX_ZAYA_DEVICE="{{DEVICE}}" cargo test -p rlx-zaya --release $feat -- --nocapture
    rm -rf "$out"

# Magenta RealTime 3 (Google): MusicCoCa + SpectroStream + mrt3_base depthformer (~11 GB).
fetch-magenta-rt:
    hf download google/magenta-realtime-3 --local-dir weights/audio/magenta-rt3 --include 'resources/spectrostream/*.safetensors' 'resources/musiccoca/*' 'checkpoints/mrt3_base.safetensors'

# `just magenta-spectrostream --wav in48k.wav --out out.wav [--device metal]` (codec round trip)
magenta-spectrostream *ARGS:
    cargo run -p rlx-magenta-rt --release --features "{{features}}" --example spectrostream -- --weights weights/audio/magenta-rt3/resources/spectrostream {{ARGS}}

# `just magenta-accompany --text "funk bass" [--input song.wav --role bass] --out out.wav [--device metal]`
magenta-accompany *ARGS:
    cargo run -p rlx-magenta-rt --release --features "{{features}}" --example accompany -- --weights weights/audio/magenta-rt3 {{ARGS}}

# `just magenta-musiccoca --text "…" --wav clip.wav [--mapper-seed 0]`: style tokens + cosines
magenta-musiccoca *ARGS:
    cargo run -p rlx-magenta-rt --release --features "{{features}}" --example musiccoca -- --dir weights/audio/magenta-rt3/resources/musiccoca {{ARGS}}

# vs Google's magenta_rt.mlx in f32 (`.venv-mrt3`: pip install "magenta-rt[mlx] @ git+https://github.com/magenta/magenta-realtime").
test-magenta-rt-parity DEVICE="cpu" PY=".venv-mrt3/bin/python":
    #!/usr/bin/env bash
    set -euo pipefail
    out="$(mktemp -d)"; w="$PWD/weights/audio/magenta-rt3"
    {{PY}} -I scripts/spectrostream_reference.py --weights "$w/resources/spectrostream" --out "$out/ss.safetensors"
    {{PY}} -I scripts/mrt3_reference.py --checkpoint "$w/checkpoints/mrt3_base.safetensors" --out "$out/df.safetensors"
    {{PY}} -I scripts/musiccoca_reference.py --resources "$w/resources/musiccoca" --out "$out/mc.safetensors"
    feat=""; [ "{{DEVICE}}" != cpu ] && feat="--features {{DEVICE}}"
    RLX_SPECTROSTREAM_WEIGHTS="$w/resources/spectrostream" RLX_SPECTROSTREAM_REF="$out/ss.safetensors" RLX_SPECTROSTREAM_DEVICE="{{DEVICE}}" \
    RLX_MRT3_CHECKPOINT="$w/checkpoints/mrt3_base.safetensors" RLX_MRT3_REF="$out/df.safetensors" RLX_MRT3_DEVICE="{{DEVICE}}" \
    RLX_MUSICCOCA_DIR="$w/resources/musiccoca" RLX_MUSICCOCA_REF="$out/mc.safetensors" RLX_MUSICCOCA_DEVICE="{{DEVICE}}" \
        cargo test -p rlx-magenta-rt --release $feat -- --nocapture --test-threads=1
    rm -rf "$out"

# `just lfm3-audio asr --wav clip.wav`, `just lfm3-audio tts --text "Hi." -o hi.wav`,
# `just lfm3-audio chat --wav q.wav --speak` (add `--device metal` with features=metal).
lfm3-audio *ARGS:
    cargo run -p rlx-lfm3-audio --release {{feature_args}} -- {{ARGS}}

# Stage-by-stage parity vs `scripts/lfm3_audio_reference.py` (mel, encoder, LM,
# greedy ASR, depth decoder, greedy TTS, codec) on the F16 LM.
test-lfm3-audio-parity DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    dir="$PWD/weights/lm/lfm3-audio-2b-gguf"
    [ -f "$dir/LFM3-Audio-2B-F16.gguf" ] || just fetch-lfm3-audio F16
    LFM3_AUDIO_DEVICE={{DEVICE}} LFM3_AUDIO_GGUF="$dir" \
        cargo test -p rlx-lfm3-audio --release {{feature_args}} --test reference_parity -- --nocapture --test-threads=1

# LiquidAI LiquidCodec (24 kHz speech <-> 12 x 12.5 Hz tokens, ~147 MB bf16).
fetch-liquid-codec:
    hf download LiquidAI/Liquid-Codec --local-dir weights/audio/liquid-codec

# `just liquid-codec roundtrip --wav clip.wav -o out.wav`, `encode --wav … -o codes.json`,
# `decode --codes codes.json -o out.wav [--stream]` (add `--device metal` with features=metal).
liquid-codec *ARGS:
    cargo run -p rlx-liquid-codec --release {{feature_args}} -- {{ARGS}}

# Parity vs `scripts/liquid_codec_reference.py` (LiquidAI's own modeling code):
# encoder latents + codes, decoder audio, streaming == whole; plus the LFM3-Audio
# GGUF decoder when weights/lm/lfm3-audio-2b-gguf is present.
test-liquid-codec-parity DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    dir="$PWD/weights/audio/liquid-codec"
    [ -f "$dir/model.safetensors" ] || just fetch-liquid-codec
    LIQUID_CODEC_DEVICE={{DEVICE}} LIQUID_CODEC_DIR="$dir" \
        cargo test -p rlx-liquid-codec --release {{feature_args}} --test reference_parity -- --nocapture --test-threads=1

# LFM3-Audio iOS app (crates/rlx-lfm3-audio-ffi/ios): build the Rust library +
# app, install, copy the Q4_K_M LM + Q8_0 mmproj, run the self-test.
lfm3-audio-ios-sim SIM="booted":
    crates/rlx-lfm3-audio-ffi/ios/run.sh sim {{SIM}}

lfm3-audio-ios DEVICE TEAM:
    TEAM={{TEAM}} crates/rlx-lfm3-audio-ffi/ios/run.sh device {{DEVICE}}

# ── DeepDream (rlx-deepdream) ───────────────────────────────────────────────
# torchvision's GoogLeNet (Inception v1) state dict, 52 MB.
fetch-googlenet:
    #!/usr/bin/env bash
    set -euo pipefail
    dir="weights/vision/googlenet"; f="$dir/googlenet-1378be20.pth"
    [ -f "$f" ] && { echo "$f present"; exit 0; }
    mkdir -p "$dir"
    curl -fL -o "$f.part" https://download.pytorch.org/models/googlenet-1378be20.pth
    # torchvision names the file after the first 8 hex digits of its SHA-256.
    sha=$(shasum -a 256 "$f.part" | cut -c1-8)
    [ "$sha" = "1378be20" ] || { echo "checksum mismatch: $sha"; rm -f "$f.part"; exit 1; }
    mv "$f.part" "$f"

# The same weights as safetensors from the Hugging Face Hub (what the web page loads).
fetch-googlenet-hf:
    #!/usr/bin/env bash
    set -euo pipefail
    f="weights/vision/googlenet-hf/model.safetensors"
    [ -f "$f" ] && { echo "$f present"; exit 0; }
    mkdir -p "$(dirname "$f")"
    curl -fL -o "$f.part" https://huggingface.co/lucid-dl/googlenet/resolve/main/IMAGENET1K_V1/model.safetensors
    mv "$f.part" "$f"

# Dream on an image: just deepdream --image in.jpg --out out.png [--layers inception4d:97] [--device metal]
deepdream *ARGS:
    just fetch-googlenet-hf
    cargo run -p rlx-deepdream --release {{feature_args}} -- --weights weights/vision/googlenet-hf/model.safetensors {{ARGS}}

# One image (or noise, without --image) dreamed at several layers + a contact sheet:
# just deepdream-layers [--image in.jpg] [--out-dir DIR] [--layers conv3,inception4c,…] [--device metal]
deepdream-layers *ARGS:
    just fetch-googlenet-hf
    cargo run -p rlx-deepdream --release {{feature_args}} --example layers -- --weights weights/vision/googlenet-hf/model.safetensors {{ARGS}}

# No weights needed: image ops, graph shapes, gradient vs finite differences, the dream loop.
test-deepdream:
    cargo test -p rlx-deepdream --release {{feature_args}}

# torchvision's .pth and the Hub safetensors give a bit-identical network.
test-deepdream-weights: fetch-googlenet fetch-googlenet-hf
    DEEPDREAM_WEIGHTS="$PWD/weights/vision/googlenet/googlenet-1378be20.pth" \
    DEEPDREAM_SAFETENSORS="$PWD/weights/vision/googlenet-hf/model.safetensors" \
        cargo test -p rlx-deepdream --release --test weights_formats -- --nocapture

# Objective + image gradient vs torchvision autograd (stock and BN-folded) at
# several sizes. Needs torch + torchvision (PYTHON=…, default .venv-depthpro2).
test-deepdream-parity DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    just fetch-googlenet
    w="$PWD/weights/vision/googlenet/googlenet-1378be20.pth"
    py="${PYTHON:-$PWD/.venv-depthpro2/bin/python}"
    for size in 150x211 160x160 224x224; do
        ref="/tmp/deepdream-ref-$size.json"
        [ -f "$ref" ] || "$py" -I scripts/deepdream_reference.py --weights "$w" --out "$ref" \
            --height "${size%x*}" --width "${size#*x}"
        DEEPDREAM_WEIGHTS="$w" DEEPDREAM_REF="$ref" RLX_DEEPDREAM_DEVICE={{DEVICE}} \
            cargo test -p rlx-deepdream --release {{feature_args}} --test parity -- --nocapture
    done

# ── DeepDream in the browser (rlx-deepdream-web) ────────────────────────────
# wasm-pack build into crates/rlx-deepdream-web/web/pkg (CPU + WebGPU).
deepdream-web-build:
    RUSTFLAGS='{{web_models_rustflags}}' CARGO_TARGET_DIR=target/wasm \
        wasm-pack build crates/rlx-deepdream-web --target web --release --out-dir web/pkg --no-typescript -- --features webgpu

# The page at http://127.0.0.1:8787/crates/rlx-deepdream-web/web/
deepdream-web-serve: fetch-googlenet deepdream-web-build
    @echo "open http://127.0.0.1:8787/crates/rlx-deepdream-web/web/"
    python3 crates/rlx-models-web/web/serve.py

# Headless Chrome: the page's gradient + a short dream vs the same run natively.
deepdream-web-selftest BACKEND="cpu": fetch-googlenet deepdream-web-build
    crates/rlx-deepdream-web/web/selftest.sh {{BACKEND}}

# DeepDream as a static site in OUT: index.html, three scripts and the wasm
# package — nothing else. Any static host serves it (GitHub Pages, S3,
# `python3 -m http.server -d OUT`); the weights come from the Hugging Face Hub.
deepdream-web-dist OUT="target/deepdream-web": deepdream-web-build
    #!/usr/bin/env bash
    set -euo pipefail
    src=crates/rlx-deepdream-web/web
    rm -rf "{{OUT}}" && mkdir -p "{{OUT}}/pkg"
    cp "$src/index.html" "$src/main.js" "$src/worker.js" "$src/models.js" "{{OUT}}/"
    cp "$src/pkg/rlx_deepdream_web.js" "$src/pkg/rlx_deepdream_web_bg.wasm" "{{OUT}}/pkg/"
    touch "{{OUT}}/.nojekyll"   # GitHub Pages: serve as is
    du -sh "{{OUT}}"; echo "python3 -m http.server -d {{OUT}} 8080  →  http://127.0.0.1:8080/"

# The DeepDream vision transformers (vision towers only, via HTTP ranges):
# DINOv2-S/14, DINOv2-S/14 + registers, DINOv3-S/16 (ungated mirror of the
# gated facebook/dinov3-vits16-pretrain-lvd1689m), SigLIP 2 B/16 (327 MB of 1.4 GB).
fetch-deepdream-models: fetch-googlenet-hf
    #!/usr/bin/env bash
    set -euo pipefail
    for pair in facebook/dinov2-small:dinov2-small \
                facebook/dinov2-with-registers-small:dinov2-reg-small \
                Tooony133/dinov3-vits16-pretrain-lvd1689m:dinov3-vits16 \
                google/siglip2-base-patch16-224:siglip2-base-patch16-224; do
        dir="weights/vision/${pair##*:}"
        [ -f "$dir/model.safetensors" ] && { echo "$dir present"; continue; }
        python3 -I scripts/fetch_vision_tower.py "${pair%%:*}" "$dir"
    done

# A Metal demo on the Mac: MODEL = googlenet | dinov2 | dinov2_registers | dinov3 | siglip2 | all.
# Dreams smooth noise (or --image) at five layers, opens the contact sheet in Preview.
# just deepdream-metal-demo dinov3 --image photo.jpg
deepdream-metal-demo MODEL="all" *ARGS: fetch-deepdream-models
    #!/usr/bin/env bash
    set -euo pipefail
    models="{{MODEL}}"
    [ "$models" = all ] && models="googlenet dinov2 dinov2_registers dinov3 siglip2"
    for m in $models; do
        cargo run -q -p rlx-deepdream --release --features metal --example "metal_$m" -- {{ARGS}}
    done

# Every ViT family vs Hugging Face transformers' autograd (float64 reference):
# tiny random DINOv2 (± registers), DINOv3 (plain, gated), SigLIP, CLIP, ViT,
# plus each checkpoint `fetch-deepdream-models` downloaded. Needs torch +
# transformers ≥ 5 (PYTHON=…, default .venv-trocr).
test-deepdream-vit-parity DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    py="${PYTHON:-$PWD/.venv-trocr/bin/python}"
    refs=("/tmp/deepdream-vit-tiny")
    "$py" -I scripts/deepdream_vit_reference.py --out /tmp/deepdream-vit-tiny >/dev/null
    for m in dinov2-small dinov2-reg-small dinov3-vits16 siglip2-base-patch16-224; do
        [ -f "weights/vision/$m/model.safetensors" ] || continue
        [ -f "/tmp/deepdream-vit-$m/reference.json" ] || \
            "$py" -I scripts/deepdream_vit_reference.py --out "/tmp/deepdream-vit-$m" --real "weights/vision/$m" >/dev/null
        refs+=("/tmp/deepdream-vit-$m")
    done
    for r in "${refs[@]}"; do
        DEEPDREAM_VIT_REF="$r/reference.json" RLX_DEEPDREAM_DEVICE={{DEVICE}} \
            cargo test -p rlx-deepdream --release {{feature_args}} --test parity_vit -- --nocapture
    done

# Muse Glimmer 1.5 (Meta): INT4 GGUF with its mmproj and drafter, 19 GB. `REPO=meta-models/Muse-Glimmer-30B-GGUF` etc. for others.
fetch-muse-glimmer REPO="meta-models/Muse-Glimmer-1.5-30B-GGUF" OUT="weights/lm/muse-glimmer-1.5-gguf":
    hf download {{REPO}} --local-dir {{OUT}} --include '*.gguf' --include '*.json' --include '*.jinja' --include '*.safetensors'

# `just features=metal muse --weights DIR --prompt "…" --device metal [--image F] [--frames DIR --fps 24] [--audio WAV] [--draft GGUF] [--experts paged]`
[positional-arguments]
muse *ARGS:
    @cargo run -p rlx-muse --release {{feature_args}} -- "$@"

# Unit tests, chat templates and preprocessing (no downloads).
test-muse:
    cargo test -p rlx-muse --release {{feature_args}}

# Tiny random Muse checkpoints vs transformers. PY needs torch and transformers >= 5.28.
test-muse-parity PY=".venv/bin/python" DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    out="$(mktemp -d)"
    for k in glimmer glimmer15 spark spark-nvfp4; do {{PY}} -I scripts/muse_reference.py $k "$out/$k"; done
    RLX_MUSE_REF_DIR="$out" RLX_MUSE_DEVICE={{DEVICE}} \
        cargo test -p rlx-muse --release {{feature_args}} --test reference --test draft -- --nocapture --test-threads=1
    rm -rf "$out"

# Every released Muse header (sparse files, 0.7 GB on disk) vs what the graphs read.
test-muse-headers DIR="/tmp/muse-headers":
    #!/usr/bin/env bash
    set -euo pipefail
    for r in Muse-Glimmer-30B Muse-Glimmer-1.5-30B Muse-Glimmer-1.5-30B-INT4 Muse-Glimmer-1.5-30B-NVFP4 Muse-Glimmer-30B-GGUF Muse-Glimmer-1.5-30B-GGUF; do
        python3 -I scripts/muse_fetch.py headers meta-models/$r {{DIR}}/$r
    done
    for r in Muse-Spark-Open-816B-A42B Muse-Spark-Open-816B-A42B-NVFP4; do
        python3 -I scripts/muse_fetch.py headers unsloth/$r {{DIR}}/$r
    done
    for part in UD-Q2_K_XL mmproj; do
        python3 -I scripts/muse_fetch.py headers unsloth/Muse-Spark-Open-816B-A42B-GGUF {{DIR}}/spark-gguf $part
    done
    RLX_MUSE_HEADERS_DIR={{DIR}} cargo test -p rlx-muse --release --test release_headers -- --nocapture

# Four layers of the released INT4 weights (safetensors and Q4_K, 2.2 GB) vs transformers.
test-muse-prefix PY=".venv/bin/python" DEVICE="cpu" DIR="weights/lm/muse-glimmer-1.5-prefix":
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p {{DIR}}
    [ -f {{DIR}}/int4/model.safetensors ] || python3 -I scripts/muse_fetch.py prefix meta-models/Muse-Glimmer-1.5-30B-INT4 {{DIR}}/int4
    [ -f {{DIR}}/q4_k.gguf ] || python3 -I scripts/muse_fetch.py gguf-prefix meta-models/Muse-Glimmer-1.5-30B-GGUF Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf {{DIR}}/q4_k.gguf
    out="$(mktemp -d)"
    {{PY}} -I scripts/muse_reference.py int4-prefix "$out/int4-prefix" {{DIR}}/int4
    RLX_MUSE_REF_DIR="$out" RLX_MUSE_PREFIX_DIR="$PWD/{{DIR}}" RLX_MUSE_DEVICE={{DEVICE}} \
        cargo test -p rlx-muse --release {{feature_args}} --test reference released_prefix -- --nocapture
    rm -rf "$out"

# Marlin-4B-Dory (SimeronAI; Dory 2.0 looped hybrid, 8.2 GB bf16).
fetch-marlin-dory:
    hf download SimeronAI/Marlin-4B-Dory --local-dir weights/lm/marlin-4b-dory --include '*.json' --include '*.jinja' --include 'model.safetensors'

# Marlin-4B (Qwen3.5-4B fine-tune) as GGUF: `Q4_K_M` (2.7 GB) or `IQ3_M`.
fetch-marlin QUANT="Q4_K_M":
    hf download SimeronAI/Marlin-4B --local-dir weights/lm/marlin-4b --include '*.json' --include '*.jinja' --include 'Marlin-4B-{{QUANT}}.gguf'

# `just features=metal marlin-dory --prompt "…" --device metal [--mode silent|plain|commit] [--budget 512] [--k 8] [--loops 2]`
[positional-arguments]
marlin-dory *ARGS:
    @cargo run -p rlx-marlin --release {{feature_args}} --example chat -- --weights weights/lm/marlin-4b-dory "$@"

# `just features=metal marlin "…" metal`: the release's settings (concise system prompt, greedy, 512 thinking tokens).
[positional-arguments]
marlin PROMPT DEVICE="cpu" QUANT="Q4_K_M":
    @cargo run -p rlx-qwen35 --release {{feature_args}} --bin rlx-qwen35 -- --weights "weights/lm/marlin-4b/Marlin-4B-{{QUANT}}.gguf" --tokenizer weights/lm/marlin-4b/tokenizer.json --packed --device {{DEVICE}} --chat --show-thinking --system "Think concisely and directly inside <think>. Give a clear final answer." --thinking-budget 512 --max-seq 2048 --max-tokens 1024 --prompt "$1"

# Dory 2.0 vs the bundled float64 fixture, the release manifest and the Marlin operations (no downloads).
test-marlin DEVICE="cpu":
    RLX_MARLIN_DEVICE={{DEVICE}} cargo test -p rlx-marlin --release {{feature_args}}

# Marlin-4B-Dory's released weights vs a float64 torch reference. PY needs torch, safetensors, tokenizers.
test-marlin-dory-parity PY=".venv/bin/python" DEVICE="cpu":
    #!/usr/bin/env bash
    set -euo pipefail
    out="$(mktemp -d)"
    {{PY}} -I scripts/marlin_dory_reference.py --check crates/rlx-marlin/tests/fixtures/dory2_tiny
    {{PY}} -I scripts/marlin_dory_reference.py --model weights/lm/marlin-4b-dory --loops 1 2 4 --out "$out/ref.safetensors"
    RLX_MARLIN_REF="$out/ref.safetensors" RLX_MARLIN_DIR="$PWD/weights/lm/marlin-4b-dory" RLX_MARLIN_DEVICE={{DEVICE}} \
        cargo test -p rlx-marlin --release {{feature_args}} --test release_weights -- --nocapture
    rm -rf "$out"
