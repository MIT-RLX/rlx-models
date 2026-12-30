# rlx-kronos

**Kronos** (mini, small, base) on RLX: forecasts candlesticks (open, high, low, close, volume,
amount) from the `config.json` and `model.safetensors` published on Hugging Face. Upstream:
[shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos), MIT.

> **Not financial advice.** A forecast is a sample from a model's guess about past patterns. It
> says nothing certain about future prices. Nothing here measures whether it is any good.

| model | tokenizer | candles it looks back on |
|---|---|---|
| `NeoQuasar/Kronos-mini` (`f4e68697`) | `NeoQuasar/Kronos-Tokenizer-2k` (`26966d00`) | 2048 |
| `NeoQuasar/Kronos-small` (`901c26c1`) | `NeoQuasar/Kronos-Tokenizer-base` (`0e011738`) | 512 |
| `NeoQuasar/Kronos-base` (`2b554741`) | `NeoQuasar/Kronos-Tokenizer-base` | 512 |

All five are MIT. The two tokenizers have the same shapes and different codes; the wrong one
for a published size is an error. A fine-tuned checkpoint of another size gets a context of 512.

- A tokenizer turns a candle into a coarse and a fine code (s1, s2); the model predicts s1 from
  the window, then s2 from the window and the chosen s1; the tokenizer turns codes into candles.
- Normalisation, clipping, time features, temperature, top-k, top-p and averaging over samples
  as in the published `KronosPredictor`
- Several series side by side, with histories of one length and futures of one length
- PyTorch's CPU random numbers: `--seed 7` makes the choices of `torch.manual_seed(7)`

## Use

```bash
hf download NeoQuasar/Kronos-small --local-dir weights/Kronos-small
hf download NeoQuasar/Kronos-Tokenizer-base --local-dir weights/Kronos-Tokenizer-base
cargo run -p rlx-kronos --release -- --model-dir weights/Kronos-small \
  --tokenizer-dir weights/Kronos-Tokenizer-base --csv history.csv --lookback 400 \
  --horizon 24 --samples 5 --seed 1 --out forecast.csv
```

The CSV needs a header with `timestamps` (or `timestamp`, `datetime`, `date`, `time`, or a `date`
column and a `time` column with the time of day), `open`,
`high`, `low`, `close`, and perhaps `volume` and `amount`; the oldest candle comes first. Times are
`2024-06-18 11:15:00` and the like, or Unix seconds or milliseconds. A zone is dropped. The output
has the columns `timestamps,open,high,low,close,volume,amount`.

`--horizon n` continues at the usual spacing and knows no trading hours or holidays (only
`--skip-weekends`). The model sees the hour and the weekday, so give the real times with
`--future times.csv` where you know them. Repeat `--csv` for several series. `--greedy` takes the
likeliest code each time.

```rust
use rlx_kronos::{ForecastOptions, KronosPredictor, csv};
use rlx_runtime::Device;

let mut kronos = KronosPredictor::load("Kronos-small", "Kronos-Tokenizer-base", Device::Cpu)?;
let history = csv::read("history.csv")?.tail(400);
let future = csv::read_timestamps("future.csv")?;
let options = ForecastOptions { samples: 5, ..Default::default() };
let forecast = kronos.predict(&history, &future, &options)?;
```

Some of the published behaviour is easy to trip over, and kept:

- With `top_k` above 0, `top_p` is ignored.
- Without a volume column, volume and amount are fed as zeros, and their forecasts mean nothing.
- The whole history given is used for the mean, the deviation and the codes, even where it is
  longer than the context. The command line therefore takes the last 2048 or 512 candles.
- Nothing makes a forecast's high the highest of its four prices.

## Speed

Attention is causal, so keys and values are cached while the window has room. That is exact. Once
history and forecast exceed the context, the oldest candle leaves and every state that had seen it
changes: each further candle then runs the whole window, as the published code always does. Leave
room (`--lookback 400` for 100 candles with Kronos-small) to stay fast.

400 candles in, 100 out, one sample, with the command line, compiling included; the best of two
runs with the cache, one without:

| | time | time, `--no-cache` | peak memory |
|---|---|---|---|
| Kronos-mini | 0.6 s | 2.2 s | 114 MB |
| Kronos-small | 2.1 s | 10.5 s | 375 MB |
| Kronos-base | 5.0 s | 34.8 s | 1.3 GB |

Kronos-base with 30 samples of 60 candles took 31 s and 2.7 GB: each sample has its own cache.
CPU, 6 threads, without OpenBLAS, on a 16-vCPU machine busy with other jobs.

## Status

`tests/tiny.rs` needs no download: two random tiny tokenizers and models (trained and sinusoidal
time tables) against the published code, nine cases each. Normalised input is equal bit for bit,
every code and every sampled choice is equal, logits differ by at most 2.7e-6 of the largest.
Cached decoding is compared with whole windows, series in a batch with series alone. Shifting the
cached step's position by one turns four of the tests red.

`tests/parity.rs` runs a published checkpoint and **skips when its variables are unset**:

```bash
git clone https://github.com/shiyu-coder/Kronos kronos-repo
python3 scripts/kronos_dump_reference.py real kronos-repo weights/Kronos-small \
  weights/Kronos-Tokenizer-base /tmp/small.safetensors
RLX_KRONOS_MODEL=weights/Kronos-small RLX_KRONOS_TOKENIZER=weights/Kronos-Tokenizer-base \
  RLX_KRONOS_FIXTURE=/tmp/small.safetensors \
  cargo test -p rlx-kronos --release --test parity -- --nocapture
```

Greedy and sampled forecasts (top-p, top-k with temperature, batches of three series with four
samples, windows that slide) of upstream's test data, against torch 2.16. All codes and choices
were equal for all three sizes. Errors: logits relative to the largest, at four steps per case;
forecasts relative to the deviation of the history, beyond the last bit.

| | logits | forecast | 400 in, 120 out: here | published code |
|---|---|---|---|---|
| Kronos-mini | 1.4e-6 | 4.0e-7 | 0.54 s | 4.1 s |
| Kronos-small | 2.2e-6 | 2.7e-7 | 2.6 s | 14.7 s |
| Kronos-base | 2.4e-6 | 3.1e-7 | 7.8 s | 70 s |

The times are single measurements with 6 threads each, ours of the second call; the published code
for Kronos-base ran while the machine was busier, so do not read the ratio closely. A first call
also compiles. With the window full from the start (Kronos-small, 512 in, 8 out) there is no gain:
1.0 s here, 0.9 s for the published code.

The two forecasts that upstream keeps for its own regression test (Kronos-small, 256 and 512
candles) come out of the command line within 1.4e-6 of each value.

- **Run on CPU only.** The backend features build the same graphs; none was tried.
- The random numbers were compared with PyTorch 2.16 on an x86-64 CPU only. Another version, or a
  model on a GPU, may draw others from the same seed.
- A tie or near-tie between two codes may fall the other way on another backend or thread count.
- At most 8192 candles of history, and a forecast no longer than the context.
- Not read, and checked: `post_quant_embed_pre` and `tokenizer.bsq.*` (training only), and the
  rotary table of the second head, which the published code uses at position 0 alone.
- No training or fine-tuning, no reconstruction from s1 alone, no `.rlxp` exporter, not tried in a
  browser. Kronos-large is not published.
