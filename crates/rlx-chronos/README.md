# rlx-chronos

Amazon's **Chronos-Bolt** and **Chronos-2** zero-shot time-series forecasters on RLX,
from the `config.json` and `model.safetensors` published on Hugging Face. Upstream:
[chronos-forecasting](https://github.com/amazon-science/chronos-forecasting).

| | network | forecast per pass | context | quantiles |
|---|---|---|---|---|
| Chronos-Bolt | T5 encoder, one decoder token | 64 steps | 2048 | 0.1 … 0.9 |
| Chronos-2 | encoder, time (RoPE) + group attention | 1024 steps | 8192 | 21, 0.01 … 0.99 |

| checkpoint | status |
|---|---|
| `amazon/chronos-bolt-tiny`, `amazon/chronos-bolt-small`, `amazon/chronos-2` | run against the reference |
| `autogluon/chronos-bolt-small`, `autogluon/chronos-2` | same `config.json` options; weights not run |
| `amazon/chronos-bolt-mini`, `amazon/chronos-bolt-base` | expected to load; not run |

- Missing values as NaN, series of different lengths, histories longer than the context
- Horizons of any length: quantile paths are rolled out and reduced as the reference does
- Chronos-2: multivariate targets, numeric past-only and known-future covariates,
  `cross_learning` between the tasks of a call
- Levels the model was not trained on are interpolated, and held flat beyond its range

The original Chronos (`chronos-t5-*`) is another architecture and is rejected.

## Use

```bash
hf download amazon/chronos-2 --local-dir weights/chronos-2
cargo run -p rlx-chronos --release -- --model-dir weights/chronos-2 \
  --series history.csv --target sales --known price --future prices.csv \
  --horizon 28 --quantiles 0.1,0.5,0.9
```

`--series` is a comma, semicolon, tab or space separated table with one row per step, with
or without a header; a single row is one series. It prints `target,step,q0.1,q0.5,q0.9`.
Without `--target` every numeric column is forecast: jointly by Chronos-2 (unless
`--independent`), one by one by Chronos-Bolt.

```rust
use rlx_chronos::{Chronos, KnownCovariate, PredictOptions, Task};
use rlx_runtime::Device;

let mut model = Chronos::load("weights/chronos-2", Device::Cpu)?;
let mut task = Task::multivariate(vec![sales, returns]);
task.known_covariates.push(KnownCovariate { past: price, future: next_prices });
let out = model.predict(&[task], 28, &PredictOptions::default())?;
let (median, p90) = (out[0][0].median(), out[0][0].quantile(0.9)?);
```

A graph is compiled per shape. Contexts are padded with masked patches to a few sizes, and
the two most recent graphs are kept, each with its own copy of the weights.

## Status

`tests/tiny.rs` needs no download: four random tiny models (with and without [REG];
with and without arcsinh) against chronos-forecasting 3.0.0, worst error 3.4e-6. Shifting
RoPE or T5 positions by one raises it above 1e-2.

`tests/parity.rs` runs a real checkpoint and **skips when its variables are unset**:

```bash
python3 scripts/chronos_dump_reference.py real weights/chronos-2 /tmp/chronos-2.safetensors
RLX_CHRONOS_MODEL=weights/chronos-2 RLX_CHRONOS_FIXTURE=/tmp/chronos-2.safetensors \
  cargo test -p rlx-chronos --release --test parity -- --nocapture
```

Errors are the largest difference of any output, relative to the largest of the history's
standard deviation, 1% of its mean, and the forecast's distance from that mean. Times are
for the second call, on a 16-vCPU machine busy with other jobs and without OpenBLAS. They
are single measurements; the first call also compiles, from 0.1 s to 29 s here.

| checkpoint | worst error | one pass | rollout |
|---|---|---|---|
| chronos-bolt-tiny | 1.0e-6 | 0.05 s (1 series, 2048 steps of context) | 1.2 s (2 series, 194 steps) |
| chronos-bolt-small | 6.6e-6 | 0.15 s (same) | 1.7 s (same) |
| chronos-2 | 6.9e-6 | 0.22 s (1 series, 385 in, 1024 out) | 5.4 s (2 series, 1041 steps) |

The worst errors of the last two are for a series without a single observation. Chronos-2
returns values around 1e7 for it, and about 900 standard deviations away for a history of
three steps; the reference does the same.

- **Run on CPU only.** The backend features build the same graph; none was tried.
- Categorical covariates: encode them as numbers first. The reference target-encodes them.
- Asking for a trained level always returns the model's own output. The reference's
  Chronos-Bolt pipeline interpolates those too when any requested level is untrained.
- `cross_learning` joins all tasks of a call; the reference joins them per batch of 256 series.
- The decoder self-attention's query, key and position-bias tensors of Chronos-Bolt are
  checked but unused: with one token its softmax is 1 (`bolt_unused_tensors`).
- No fine-tuning, no encoder embeddings (`embed`), no `.rlxp` exporter.
