#!/usr/bin/env python3
"""Reference outputs for rlx-kronos, from the published code (github.com/shiyu-coder/Kronos).

  kronos_dump_reference.py tiny KRONOS_REPO OUT_DIR
      Tiny randomly initialised tokenizers and models, with their inputs and outputs:
      crates/rlx-kronos/tests/fixtures.
  kronos_dump_reference.py real KRONOS_REPO MODEL_DIR TOKENIZER_DIR OUT.safetensors
      A checkpoint on KRONOS_REPO/tests/data/regression_input.csv.

KRONOS_REPO is a checkout of the repository. Needs torch, numpy, pandas, einops,
huggingface_hub, tqdm and safetensors; KRONOS_PACKAGES may name a folder with some of them.
"""

import json
import os
import resource
import sys
import time

if os.environ.get("KRONOS_PACKAGES"):
    sys.path.append(os.environ["KRONOS_PACKAGES"])

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file, save_file

COLUMNS = ["open", "high", "low", "close", "volume", "amount"]


class Recorder:
    """Keeps the logits and the choices of every step."""

    def __init__(self, module):
        self.inner = module.sample_from_logits
        self.logits, self.choices = [], []
        module.sample_from_logits = self

    def __call__(self, logits, **kw):
        out = self.inner(logits, **kw)
        self.logits.append(logits.clone())
        self.choices.append(out.squeeze(-1).clone())
        return out

    def take(self):
        s1, s2 = torch.stack(self.choices[0::2], 1), torch.stack(self.choices[1::2], 1)
        l1, l2 = torch.stack(self.logits[0::2], 1), torch.stack(self.logits[1::2], 1)
        self.logits, self.choices = [], []
        return s1, s2, l1, l2


def seconds(ts):
    return torch.from_numpy(ts.to_numpy().astype("datetime64[s]").astype(np.int64).copy())


def run_case(predictor, recorder, out, cases, name, frames, futures, columns=COLUMNS, keep=None, **opts):
    """One predict_batch call. `keep` lists the steps whose logits are stored."""
    seed = opts.pop("seed", 0)
    pred_len = len(futures[0])
    seen = {}
    encode, decode, generate = predictor.tokenizer.encode, predictor.tokenizer.decode, predictor.generate

    def on_generate(x, *a):
        seen["x"] = torch.from_numpy(np.array(x)).clone()
        seen["raw"] = generate(x, *a)
        return seen["raw"]

    def on_encode(x, half=False):
        seen["ids"] = encode(x, half=half)
        return seen["ids"]

    predictor.generate, predictor.tokenizer.encode = on_generate, on_encode
    torch.manual_seed(seed)
    t0 = time.time()
    frames_in = [f[columns].reset_index(drop=True) for f in frames]
    stamps = [f["timestamps"].reset_index(drop=True) for f in frames]
    result = predictor.predict_batch(frames_in, stamps, futures, pred_len, verbose=False, **opts)
    took = time.time() - t0
    predictor.generate, predictor.tokenizer.encode = generate, encode
    s1, s2, l1, l2 = recorder.take()
    keep = list(range(pred_len)) if keep is None else keep
    samples = opts["sample_count"]
    put = lambda k, t: out.__setitem__(f"case.{name}.{k}", t.contiguous().clone())
    put("candles", torch.stack([torch.from_numpy(f.to_numpy().astype(np.float64)) for f in frames_in]))
    put("past", torch.stack([seconds(t) for t in stamps]))
    put("future", torch.stack([seconds(t) for t in futures]))
    put("x", seen["x"])
    put("s1", seen["ids"][0][::samples].to(torch.int32))
    put("s2", seen["ids"][1][::samples].to(torch.int32))
    put("new_s1", s1.to(torch.int32))
    put("new_s2", s2.to(torch.int32))
    put("s1_logits", l1[:, keep])
    put("s2_logits", l2[:, keep])
    put("out", torch.stack([torch.from_numpy(r[COLUMNS].to_numpy().astype(np.float32)) for r in result]))
    cases.append(dict(name=name, seed=seed, seconds=took, keep=keep, columns=columns,
                      max_context=predictor.max_context, **opts))
    print(f"{name}: {took:.2f} s, s1 {s1[0, :8].tolist()}, s2 {s2[0, :8].tolist()}")


def candles(rng, n, start, step, price=50.0, volume=1e4):
    """A random walk in the shape of a price history."""
    close = price * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    open_ = np.concatenate([[price], close[:-1]])
    spread = np.abs(rng.normal(0, 0.003, (2, n))) * price
    vol = volume * np.exp(rng.normal(0, 0.8, n))
    return pd.DataFrame(dict(
        timestamps=pd.date_range(start, periods=n, freq=step),
        open=open_, high=np.maximum(open_, close) + spread[0], low=np.minimum(open_, close) - spread[1],
        close=close, volume=vol, amount=vol * close))


def tiny(kronos, out_dir):
    common = dict(ffn_dropout_p=0.1, attn_dropout_p=0.1, resid_dropout_p=0.1)
    variants = {
        # learned time tables; the layout of the published sizes
        "learned": (
            dict(d_in=6, d_model=16, n_heads=2, ff_dim=24, n_enc_layers=3, n_dec_layers=3, s1_bits=4, s2_bits=4,
                 beta=0.05, gamma0=1.0, gamma=1.1, zeta=0.05, group_size=4, **common),
            dict(s1_bits=4, s2_bits=4, n_layers=2, d_model=16, n_heads=2, ff_dim=32, token_dropout_p=0.1,
                 learn_te=True, **common)),
        # sinusoidal time tables, uneven depths, another head count
        "fixed": (
            dict(d_in=6, d_model=8, n_heads=4, ff_dim=12, n_enc_layers=2, n_dec_layers=4, s1_bits=5, s2_bits=5,
                 beta=0.05, gamma0=1.0, gamma=1.1, zeta=0.05, group_size=5, **common),
            dict(s1_bits=5, s2_bits=5, n_layers=3, d_model=24, n_heads=6, ff_dim=20, token_dropout_p=0.0,
                 learn_te=False, **common)),
    }
    recorder = Recorder(kronos)
    for i, (name, (tok_cfg, cfg)) in enumerate(variants.items()):
        torch.manual_seed(100 + i)
        tokenizer, model = kronos.KronosTokenizer(**tok_cfg).eval(), kronos.Kronos(**cfg).eval()
        with torch.no_grad():
            # initial weights leave the choices nearly uniform and the norms at one
            for m in (tokenizer, model):
                for k, p in m.named_parameters():
                    if "norm" in k:
                        p.mul_(1 + 0.3 * torch.randn_like(p))
                    elif not k.startswith("time_emb") or cfg["learn_te"]:
                        p.mul_(1.7)
                        if k.endswith("bias"):
                            p.add_(0.1 * torch.randn_like(p))
        out = {f"tokenizer.{k}": v.clone() for k, v in tokenizer.state_dict().items()}
        out |= {f"model.{k}": v.clone() for k, v in model.state_dict().items()}
        cases = []
        rng = np.random.default_rng(i)
        a = candles(rng, 80, "2024-02-26 09:35", "37min")
        b = candles(rng, 80, "2023-12-29", "D", price=1.2, volume=3e6)
        cut = lambda f, n, h: (f.iloc[:n], f["timestamps"].iloc[n:n + h].reset_index(drop=True))

        def case(name, frames, n, h, context, **kw):
            pairs = [cut(f, n, h) for f in frames]
            p = kronos.KronosPredictor(model, tokenizer, device="cpu", max_context=context)
            kw = dict(T=1.0, top_k=0, top_p=1.0, sample_count=1) | kw
            run_case(p, recorder, out, cases, name, [p[0] for p in pairs], [p[1] for p in pairs], **kw)

        case("greedy", [a], 21, 9, 64, top_k=1)
        case("top_p", [a, b], 17, 8, 64, top_p=0.9, sample_count=3, seed=5)
        case("top_k", [b], 30, 6, 64, top_k=5, T=0.7, sample_count=2, seed=77)
        case("plain", [a], 5, 7, 64, T=1.3, seed=2)
        # the window fills up and slides
        case("slides", [a, b], 20, 12, 24, top_p=0.8, sample_count=2, seed=11)
        case("long_history", [b], 60, 10, 16, T=0.9, seed=12)
        case("one_candle", [a], 1, 4, 64, seed=3)
        case("no_volume", [a], 12, 3, 64, columns=COLUMNS[:4], seed=4)
        case("no_amount", [b], 12, 3, 64, columns=COLUMNS[:5], seed=4)
        meta = dict(tokenizer=json.dumps(tok_cfg), model=json.dumps(cfg), cases=json.dumps(cases),
                    torch=torch.__version__)
        path = os.path.join(out_dir, f"{name}.safetensors")
        save_file(out, path, metadata=meta)
        print(path, os.path.getsize(path))


def real(kronos, repo, model_dir, tokenizer_dir, path):
    def load(cls, folder):
        with open(os.path.join(folder, "config.json")) as f:
            m = cls(**json.load(f))
        m.load_state_dict(load_file(os.path.join(folder, "model.safetensors")), strict=True)
        return m.eval()

    t0 = time.time()
    tokenizer, model = load(kronos.KronosTokenizer, tokenizer_dir), load(kronos.Kronos, model_dir)
    print(f"loaded in {time.time() - t0:.2f} s")
    context = 2048 if model.d_model == 256 else 512
    recorder = Recorder(kronos)
    df = pd.read_csv(os.path.join(repo, "tests/data/regression_input.csv"), parse_dates=["timestamps"])
    out, cases = {}, []

    def case(name, starts, n, h, **kw):
        frames = [df.iloc[s:s + n].reset_index(drop=True) for s in starts]
        futures = [df["timestamps"].iloc[s + n:s + n + h].reset_index(drop=True) for s in starts]
        p = kronos.KronosPredictor(model, tokenizer, device="cpu", max_context=context)
        kw = dict(T=1.0, top_k=0, top_p=0.9, sample_count=1) | kw
        keep = sorted({0, 1, h // 2, h - 1})
        run_case(p, recorder, out, cases, name, frames, futures, keep=keep, **kw)

    # as tests/test_kronos_regression.py
    case("regression_256", [0], 256, 8, top_k=1, top_p=1.0, seed=123)
    case("regression_512", [0], 512, 8, top_k=1, top_p=1.0, seed=123)
    # as examples/prediction_example.py: the last steps slide past 512
    case("example", [1000], 400, 120, seed=1)
    case("greedy_120", [300], 380, 120, top_k=1, top_p=1.0, seed=1)
    case("batch", [100, 700, 1500], 200, 24, sample_count=4, seed=7)
    case("top_k", [900], 300, 24, top_k=20, T=0.8, sample_count=5, seed=8)
    if context > 512:
        case("long", [0], 2030, 40, seed=9)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"peak memory {peak:.0f} MB, {torch.get_num_threads()} threads")
    save_file(out, path, metadata=dict(cases=json.dumps(cases), torch=torch.__version__))


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    mode, repo, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
    sys.path.insert(0, repo)
    import model.kronos as kronos

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
    if mode == "tiny" and len(rest) == 1:
        tiny(kronos, *rest)
    elif mode == "real" and len(rest) == 3:
        real(kronos, repo, *rest)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
