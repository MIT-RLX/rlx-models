# Releasing rlx-models

The mechanics live in `scripts/publish.sh` (tier-ordered walk, rate-limit
sleeps, sparse-index polling, resume-on-error). This document is the part that
is *not* mechanical: the preconditions, and the traps that have actually broken
releases and that no cargo command reports.

## Preconditions

rlx-models pins upstream `rlx*` at the version it was built against, and
publishes a subset of its own crates. The two lines are **not** lockstep —
upstream has published versions that rlx-models never did.

1. **Every upstream pin must exist on crates.io.** This has been the hard
   blocker twice: `rlx-opscope` (0.2.16 cycle) and `rlx-torch-ckpt`. **Both
   are shipped as of 2026-10-11** (0.2.16 and 0.2.17 on the sparse index).
   **As of 2026-11-05 the index stops at 0.2.19 while this workspace pins
   `^0.2.20`**, so upstream 0.2.20 is the blocker again — and it has to
   include what this workspace now builds against in `../rlx` (e.g.
   `rlx_runtime::with_strict_f32`, used by `rlx-fish`). Re-check rather than
   assume: a new upstream crate reintroduces this class instantly.
   **Re-checked 2026-12-07:** `rlx-mcu` is on the index at 0.2.20; `rlx-runtime`,
   `rlx-ir`, `rlx-cpu`, `rlx-opscope` and `rlx-torch-ckpt` still stop at 0.2.19.
   **Re-checked 2026-12-12** (`check-publishable.py --release`): 34 pinned
   upstream crates still stop at 0.2.19 or earlier, and `rlx-quantc` (pinned by
   `rlx-quantc-lm`) is not on the index at all. Upstream 0.2.20 must also carry
   eleven `../rlx` changes this workspace relies on (they sit under
   `../rlx` CHANGELOG [Unreleased] → Fixed, after its 0.2.20 heading — fold them
   in or ship 0.2.21 and bump the pins):
   - `rlx-runtime` `io_check`: a `KvAppend` cache behind layout-only ops (the
     f64 `Cast`, double-single reshape + zero-`lo` concat) still takes its
     filled rows — without it every f64 `prefill_logits` → `decode_logits` loop
     panics on its first step;
   - `rlx-fusion` `FuseResidualRmsNorm`: `rms_norm(x + bias)` with a broadcast
     bias is not a residual — without the shape check Muse Spark's audio tower
     returns wrong rows with no error (not in the upstream CHANGELOG yet);
   - `rlx-vulkan` segment budget: `dequant_matmul` counts its row length —
     without it a wide packed model (Muse Glimmer) runs seconds in one submission
     and amdgpu resets the GPU (not in the upstream CHANGELOG yet);
   - `rlx-runtime` `device_memory` and `release_param_sharing_scope`, with
     `rlx-cuda` / `rlx-rocm` behind them — `rlx-muse` does not compile without
     them (not in the upstream CHANGELOG yet);
   - `rlx-cuda` dequantizes wide GGUF matmul weights in 64 MiB slices, with
     per-element threads (`dequant_gguf_elem`) — without it Muse Glimmer 30B
     does not fit a 16 GB GPU (not in the upstream CHANGELOG yet);
   - `rlx-runtime` `set_param_sharing_device_limit` (`rlx-cuda` `vmem`: shared
     weights past a limit in host memory) and `rlx-tensor` `attention_bias` —
     `rlx-muse` does not compile without them;
   - one K / V head read by all query heads (`rlx-ir` `attention_layout`) and an
     additive attention mask kept unexpanded on CUDA (`rlx-compile`
     `run_strided_attention_mask`) — without the first `rlx-muse` returns wrong
     rows on CUDA, without the second long contexts run out of memory;
   - `rlx-cuda` Q4_K matmuls decoded inside the multiply
     (`dequant_matmul_gguf_q4k_*`, `RLX_CUDA_Q4K_FUSED`) — speed only, but it
     changes the last bits of every Q4_K model on CUDA;
   - `rlx-cpu` `q4k_simd`: exact Q4_K kernels in AVX2 / NEON, preferred to the
     f32 cache for large matrices — speed and memory only
     (none of these four in the upstream CHANGELOG yet);
   - `rlx-mlx`: short input leaves (a KV cache's spare row) are zero-padded —
     without it the Qwen3 runner cannot decode on MLX at all;
   - `rlx-runtime` double-single runs feed non-paired inputs in their declared
     dtype (MLX refused I32 token ids labelled F32).
   `rlx-dpdfnet` additionally needs these `../rlx` changes in that release:
   - `Op::DynQuantMatMul` and `rlx_ir::ops::linalg::dyn_quant_matmul_with`, with
     the rlx-cpu NEON/SME2 kernels and the `LowerDynQuantMatMul` fusion pass;
   - the CUDA/ROCm int8/uint8 parameter casts;
   - the MLX host-scan int8 fix;
   - the ROCm device lock.

   Without them the INT8 path does not compile or runs wrong on those backends.
   It should also carry the rlx-cpu fix for an f32 `Add` whose operands both
   broadcast across a rank difference (`BiasAdd` fast path read a broadcasting
   lhs as output-shaped; `rlx-runtime/tests/binary_broadcast_rank_mismatch.rs`).
   `rlx-cohere-asr` registers its one such operand at full rank, so it is
   correct either way, but any other graph with that shape is silently wrong on
   CPU without it. It should carry MLX keeping half matmul weights
   (`prepare_f32_exec_graph_keeping_half_matmul_weights_mlx`) too: without it
   `rlx-cohere-asr`'s MLX encoder is correct but keeps f32 arrays.
   It must also carry rlx-cpu's GGUF matmul routing (`gguf_route.rs`): before
   it, a Q4_K decode GEMV that fell back to the packed kernel — a thrashing f32
   dequant cache, a BLAS-less build, a MoE expert — quantized its activation to
   Q8_K, so `rlx-qwen4exp` on CPU drifted to 3e-2 of the transformers reference
   (Qwen4-35B-A3B Ora 2.6bpw, 64 GB Mac) instead of 1.7e-5. Check with
   `just test-qwen4-parity … cpu` with no `RLX_Q4K_*` setting.
   It must also carry the rlx-metal weight-pack fix for nested concats
   (`backend/weight_packs.rs`: `Concat(router, Concat(shared_gate, shared_up))`
   left the shared expert's columns zero). Without it `rlx-unlimited-svg`,
   `rlx-unlimited-ocr` and `rlx-jina-ocr` — any MoE whose router fuses with a
   shared expert — are silently wrong on Metal at f32/f16 (Q8_0/Q4_0 never
   concatenate, so they are unaffected).
   A single unpublished upstream crate makes the *whole workspace*
   unresolvable — `cargo metadata` fails outright once the local path patch is
   removed, so a fresh clone or CI box cannot even load the workspace. A
   dev-dependency is not a lesser problem: cargo resolves dev-deps at lock time
   for the whole workspace.
2. **The tree must be committed.** `cargo publish` refuses a dirty tree, and
   `--allow-dirty` *excludes untracked files* — which is worse than failing,
   because a crate whose `mod`-declared sources are untracked uploads
   successfully and then fails to compile for everyone.

Both are checked by `python3 scripts/check-publishable.py --release`.

### Pin the upstream version deliberately

Upstream is **0.2.20**; this workspace is 0.2.20 and pins every upstream
crate at `^0.2.20` (`rlx-program` included, in the standalone `program/`
manifests). The local `../rlx` checkout is 0.2.20 too, so the patched build
and a registry build resolve to the same thing — there is no drift of the kind
that bit the 0.2.14 cycle. When upstream moves again, bump the pins and the
workspace version together, or pin `=0.2.20` on purpose. Leaving it implicit
is how the two lines drift apart.

## Gates

```sh
just lint-all           # fmt + clippy -D warnings + catalog + publish preflight
just release-preflight  # the above, plus the two preconditions (needs network)
```

- `cargo fmt -- --check` (workspace members; `--all` also walks path deps
  outside the repo, e.g. `../colmap-rs`) and `clippy --workspace --all-targets -- -D
  warnings` drift badly between releases (155 files and 26 warnings in the
  0.2.16 cycle). Most are machine-applicable: `cargo clippy --fix
  --allow-dirty -p <crate> --all-targets --no-deps`, then `cargo fmt`.
  **Run clippy's fixer before fmt** — `--fix` reintroduces formatting drift.
- `scripts/check-models-catalog.py` — MODELS.md claims to be generated from
  each crate's `Cargo.toml`; it is not, and it goes stale every release.
- `scripts/check-publishable.py` — the publish-blocking classes below.

## Traps that no cargo command catches

**`include_str!` / `include_bytes!` escaping its own package.** `cargo package`
ships only files under the crate root, so the published crate cannot compile.
Invisible locally, because the sibling crate is right there — and
`cargo package --no-verify` misses it too. Found in 0.2.16 in
`rlx-ten-vad-core`, which included a blob from `../../rlx-ten-vad/`. Fix by
moving the asset *down* to the crate lowest in the dep graph and re-exporting
it. Note the library building is not sufficient evidence: a stale path left in
a `#[cfg(test)]` block still compiles the lib and only fails under `cargo test`.

**An include target caught by a `.gitignore` net.** `.gitignore` has repo-wide
nets for regenerable fixtures (`crates/*/tests/fixtures/*.{bin,json,txt}`) and
weight dirs (`crates/*/weights/`). A compile-time input caught by one of these
does not exist on a fresh clone, so the target does not build at all — for a
reason invisible on the machine that generated the file. The tracked idiom is an
explicit negation under `# Required build assets (baked via include_str!)`.
Where the net is a **directory** rule, a bare file negation is inert: git never
descends into an excluded directory. Use re-include-dir → re-exclude-contents →
allow-one-file, and check a stray blob is still ignored afterwards.

**`publish.sh` TIERS drift.** A crate in no tier is silently never published.
A dependency in the same or a later tier than its dependent fails *partway
through* a real run. `publish.sh --list` validates membership but **never
ordering**. A crate listed in two tiers silently publishes from the later one.
Recompute from `cargo metadata` rather than hand-editing; keep each crate's
current tier and iterate `tier[n] = max(tier[n], tier[dep] + 1)` to a fixpoint —
a from-scratch depth assignment churns roughly twice as many crates for no
benefit. Being in a later tier than necessary is harmless.

**Path deps with no version.** `cargo publish` hard-rejects them; nothing else
does. Self dev-deps (a crate depending on itself to enable test features) are
*not* an instance — cargo strips those entirely.

**A dependency cycle through a dev-dependency.** A versioned dev-dep must
already be on the index, so `A -dev-> B -> A` cannot be ordered into tiers at
all (`rlx-wakeword-core` ↔ `rlx-wake`, 0.2.20 cycle). Make that dev-dep
**path-only**: cargo strips a dev-dependency with no version from the published
manifest (verified — the packaged `[dev-dependencies]` comes out empty), so it
orders nothing and the tests still build in the workspace.
`check-publishable.py` treats path-only dev-deps as stripped.

**Firmware and RTL directories are not crates to publish.** `rlx-*-mcu`
firmware sits outside the workspace with `publish = false`. It may `include_bytes!`
weights from `weights/`, which is gitignored, so run the model's export first on a
fresh clone. `rlx-dpdfnet-fpga` and the other RTL directories have no `Cargo.toml`.
Only the `no_std` cores (`rlx-*-core`) publish, from tier 0; check them with
`cargo package -p <core>` and its build verification.

**Crate size.** crates.io caps a `.crate` at 10 MiB, and float weights barely
compress.

## Verifying before you start

Tier 0 is the only tier that can be verified ahead of time — every later tier
depends on crates that are not on the index yet, so their `cargo package` fails
on dep resolution, which is expected and not a defect. Verify tier 0 with build
verification (not `--no-verify`, which is what misses the include trap):

```sh
for c in $(...tier 0 crates...); do cargo package --allow-dirty -p "$c" || echo "FAIL $c"; done
```

## Running it

```sh
./scripts/publish.sh --list       # tier coverage (membership only — see above)
./scripts/publish.sh --dry-run
./scripts/publish.sh --yes
```

It skips versions already on the index, polls until each upload is resolvable
before starting the next, and retries registry 429/5xx with the server's own
backoff — so it is safe to leave running unattended and safe to re-run after an
interruption.
