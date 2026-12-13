# rlx-voltron

[Voltron Mini](https://huggingface.co/Akahsizrr/voltron-1.2-mini) for RLX: `LiquidAI/LFM3-1.7B`
fine-tuned, with a **conditional n-gram memory** added after six of its 24 layers.

The backbone is `rlx_lfm3_audio::Lfm3Lm` reading the HF checkpoint (the LFM3 trunk that
LFM3-Audio's LM also runs on). The memory (`voltron_ngram.py`, `VoltronNgramPLE`) plugs in as an
`LmExtension`: after its layer, each module hashes the last 2–4 tokens into rows of a large table,
projects them to a key and a value, gates the value by a context gate (key · normed hidden) times a
domain gate, runs a dilated causal depthwise convolution (kernel 4, dilation 2) and adds `silu` of it
to the residual. The tables (3.03 B parameters, 6 `.pt` files) are never loaded: rows are read on
demand (`rlx_torch_ckpt::PtModel::read_rows`).

```bash
just fetch-voltron                          # ~9.6 GB: model.safetensors + ngram_mmap/
just voltron --prompt "What is 17 * 23?"    # greedy; --think, --max-new N, --backbone-only
```

## Verification

`scripts/voltron_reference.py` is a float32 torch transcription of `Lfm3ForCausalLM` (text) and
`VoltronNgramPLE` — written from the published code, which it does not import.

| check | result |
|---|---|
| tiny random model in the published layouts, every position, an EOS and a pad token in the sequence (`tests/reference.rs`, `just test-voltron-parity`) | ≤ 2e-6 relative, one position at a time and chunked |
| the real 1.2 release, last 4 positions of a 40-token code + math prompt (`just test-voltron-parity PY weights/lm/voltron-1.2-mini`) | ≤ 5.2e-6 relative (the memory moves those logits by 0.35) |
| the six modules' derived hash tables vs the release's `.pt` sizes (`tests/manifest.rs`) | exact; 3,034,554,368 table parameters, as the release states |

Things that are easy to get wrong:

* **The hash is int64.** `Σ⊕ token · multiplier` wraps on overflow and `torch.remainder` is
  non-negative: `wrapping_mul` and `rem_euclid`.
* **N-grams reset at end-of-sequence and pad tokens.** A token before the segment start reads as the
  EOS id. Only the last `ngram_size − 1` tokens are carried between steps; that is enough.
* **The context gate is `sign(r)·√max(|r|, 1e-6)`**, with `sign(0) = 0`; computed exactly as
  `clamp(r·1e30, −1, 1)`.
* **Modules are listed by index, not depth**: the manifest's modules inject at layers 2, 10, 18, 6,
  14, 22, and the index seeds the hash and picks the prime moduli.

## Status

CPU, f32 weights (peak RSS ~17–23 GB: the backbone is widened in both step graphs). Other devices go
through the same trunk as `rlx-lfm3-audio` but are not verified here.
