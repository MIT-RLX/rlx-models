#!/usr/bin/env python3
"""HF transformers baseline for `rlx-deberta`'s bench example: one JSON line.

    .venv-trocr/bin/python scripts/deberta_bench_hf.py \
        weights/embed/edgecoder-31m --device cpu --len 512 --iters 20

Same token ids as `crates/rlx-deberta/examples/bench.rs` (the same text,
repeated, cut to `--len`). f32 eager `DebertaV2Model`, `torch.no_grad`. The
first call is timed separately from the warm calls, like the rlx side
(where it includes the graph compile).
"""

import argparse
import json
import time

import torch
from transformers import AutoModel, AutoTokenizer

# Keep identical to BENCH_TEXT in crates/rlx-deberta/examples/bench.rs.
BENCH_TEXT = (
    "The archive keeps letters, maps and ledgers from the harbour office, "
    "sorted by year and by the ship that carried them. Архів зберігає листи, мапи та книги обліку "
    "портової контори. El archivo guarda cartas, mapas y libros de cuentas de la oficina del puerto. "
    "港の事務所の手紙、地図、帳簿が年ごとに保管されている。 "
)


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--len", type=int, default=128)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--batch", type=int, default=1, help="sequences per call")
    args = ap.parse_args()

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModel.from_pretrained(args.model_dir, dtype=torch.float32).eval().to(args.device)
    sync(args.device)
    load_s = time.perf_counter() - t0

    reps = 1
    ids = tok(BENCH_TEXT)["input_ids"]
    while len(ids) < args.len:
        reps *= 2
        ids = tok(BENCH_TEXT * reps)["input_ids"]
    ids = torch.tensor([ids[: args.len]] * args.batch, device=args.device)
    mask = torch.ones_like(ids)

    with torch.no_grad():
        t1 = time.perf_counter()
        model(input_ids=ids, attention_mask=mask)
        sync(args.device)
        first_s = time.perf_counter() - t1
        times = []
        for _ in range(args.iters):
            t = time.perf_counter()
            model(input_ids=ids, attention_mask=mask)
            sync(args.device)
            times.append((time.perf_counter() - t) * 1e3)
    times.sort()
    pct = lambda p: times[round((len(times) - 1) * p)]
    median = pct(0.5)
    print(
        json.dumps(
            {
                "impl": "hf",
                "device": args.device,
                "format": "f32",
                "len": args.len,
                "batch": args.batch,
                "torch_threads": torch.get_num_threads(),
                "load_s": load_s,
                "first_s": first_s,
                "median_ms": median,
                "p10_ms": pct(0.1),
                "p90_ms": pct(0.9),
                "tokens_per_s": args.batch * args.len / (median / 1e3),
            }
        )
    )


if __name__ == "__main__":
    main()
