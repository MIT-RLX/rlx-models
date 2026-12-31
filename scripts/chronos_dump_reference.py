#!/usr/bin/env python3
"""Reference forecasts for rlx-chronos, from the chronos-forecasting package.

  chronos_dump_reference.py tiny OUT_DIR           random tiny models + their forecasts
                                                   (crates/rlx-chronos/tests/fixtures)
  chronos_dump_reference.py real MODEL_DIR OUT     forecasts of a real checkpoint

Needs torch, transformers and chronos-forecasting. Written with chronos-forecasting
3.0.0, transformers 5.27, torch 2.16 (CPU, float32, SDPA attention).

A file holds "case.<name>.<task>.{target,past,known,future,out}" tensors
([variates, time]; out is [targets, quantiles, horizon]) and, in its metadata, the
options of each case. The tiny files also hold the model: its config.json in the
metadata and its weights as "model.<key>".
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from chronos import BaseChronosPipeline
from chronos.chronos2.config import Chronos2CoreConfig
from chronos.chronos2.model import Chronos2Model
from chronos.chronos2.pipeline import Chronos2Pipeline
from chronos.chronos_bolt import ChronosBoltModelForForecasting, ChronosBoltPipeline
from transformers.models.t5.modeling_t5 import T5Config

NAN = float("nan")

BOLT = {
    "architectures": ["ChronosBoltModelForForecasting"],
    "chronos_config": {
        "context_length": 42,  # not a multiple of the patch
        "input_patch_size": 4,
        "input_patch_stride": 4,
        "prediction_length": 8,
        "quantiles": [0.1, 0.3, 0.5, 0.7, 0.9],
        "use_reg_token": True,
    },
    "d_model": 16,
    "d_kv": 6,  # heads * d_kv != d_model
    "d_ff": 24,
    "num_layers": 2,
    "num_decoder_layers": 3,
    "num_heads": 2,
    "relative_attention_num_buckets": 8,
    "relative_attention_max_distance": 9,
    "layer_norm_epsilon": 1e-6,
    "feed_forward_proj": "relu",
    "dropout_rate": 0.1,
    "decoder_start_token_id": 0,
    "pad_token_id": 0,
    "eos_token_id": 1,
    "vocab_size": 2,
    "model_type": "t5",
    "is_encoder_decoder": True,
}

CHRONOS2 = {
    "architectures": ["Chronos2Model"],
    "chronos_config": {
        "context_length": 42,
        "input_patch_size": 4,
        "input_patch_stride": 4,
        "output_patch_size": 4,
        "max_output_patches": 3,
        "quantiles": [0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95],
        "time_encoding_scale": 50,
        "use_arcsinh": True,
        "use_reg_token": True,
    },
    "d_model": 16,
    "d_kv": 6,
    "d_ff": 24,
    "num_layers": 2,
    "num_heads": 2,
    "layer_norm_epsilon": 1e-6,
    "feed_forward_proj": "relu",
    "dropout_rate": 0.1,
    "rope_theta": 100.0,
    "pad_token_id": 0,
    "reg_token_id": 1,
    "vocab_size": 2,
    "model_type": "t5",
}


def variant(base, chronos, **top):
    c = json.loads(json.dumps(base))
    c.update(top)
    for k, v in chronos.items():
        if v is None:
            del c["chronos_config"][k]
        else:
            c["chronos_config"][k] = v
    return c


def wave(rng, n, level, amp, period, noise=0.2, trend=0.0):
    t = np.arange(n)
    x = level + trend * t + amp * np.sin(2 * math.pi * t / period + rng.uniform(0, 6))
    return (x + noise * amp * rng.standard_normal(n)).astype(np.float32)


def gaps(x, *spans):
    x = x.copy()
    for a, b in spans:
        x[a:b] = NAN
    return x


def univariate(rng, ctx):
    """Series that differ in length and gaps, for a model with context ctx."""
    n = ctx
    return [
        wave(rng, n * 3 // 4 + 1, 5.0, 2.0, 12),
        gaps(wave(rng, n, 100.0, 9.0, 7, trend=0.3), (3, 5), (n // 4, n // 2 + 3), (n - 2, n)),
        wave(rng, n + n // 3, -3.0, 0.5, 24),  # longer than the context
        wave(rng, 3, 1.0, 1.0, 5),
        np.full(n // 2, 7.25, np.float32),  # constant
        np.full(9, NAN, np.float32),  # nothing observed
    ]


def bolt_cases(rng, ctx, pred):
    s = univariate(rng, ctx)
    two = [s[1], s[0]]
    return {
        "short": dict(tasks=[dict(target=[x]) for x in s], horizon=pred - 3),
        "rollout": dict(tasks=[dict(target=[x]) for x in two], horizon=3 * pred + 2),
        "levels": dict(
            tasks=[dict(target=[x]) for x in two], horizon=pred, levels=[0.05, 0.42, 0.77, 0.97]
        ),
    }


def chronos2_cases(rng, ctx, pred, patch, rounds=2):
    s = univariate(rng, ctx)
    n = ctx * 2 // 3

    def cov(h, past=1, known=2, n=n, targets=1):
        full = [wave(rng, n + h, 10.0 * k, 3.0, 5 + k) for k in range(known)]
        if known:
            full[0] = gaps(full[0], (2, 4), (n + 1, n + 2))
        return dict(
            target=[gaps(wave(rng, n, 20.0, 4.0, 9), (5, 6 + patch * 2)) for _ in range(targets)],
            past=[wave(rng, n, 0.0, 1.0, 6) for _ in range(past)],
            known=[x[:n] for x in full],
            future=[x[n:] for x in full],
        )

    short = pred - patch - 1
    long = rounds * pred + patch + 1
    multi = [wave(rng, n, 3.0 * k, 1.0 + k, 6 + k) for k in range(3)]
    multi[1] = gaps(multi[1], (0, 2 * patch + 1))
    return {
        "short": dict(tasks=[dict(target=[x]) for x in s], horizon=short),
        "full": dict(tasks=[dict(target=[s[0]])], horizon=pred),
        "multivariate": dict(tasks=[dict(target=multi), dict(target=[x[: n // 2] for x in multi])], horizon=short),
        "covariates": dict(tasks=[cov(short), cov(short, n=n // 2)], horizon=short),
        "known_only": dict(tasks=[cov(patch, past=0, known=1, targets=2)], horizon=patch),
        "past_only": dict(tasks=[cov(patch, past=2, known=0)], horizon=patch),
        "rollout": dict(tasks=[dict(target=[s[1]]), dict(target=[s[0]])], horizon=long),
        "rollout_covariates": dict(tasks=[cov(long)], horizon=long),
        "cross_learning": dict(tasks=[dict(target=[x]) for x in s[:4]], horizon=short, cross_learning=True),
        "context_length": dict(tasks=[dict(target=[s[2]])], horizon=short, context_length=ctx // 2 - 1),
        "levels": dict(tasks=[dict(target=[s[0]])], horizon=short, levels=[0.001, 0.1, 0.42, 0.5, 0.97]),
    }


def run_case(pipe, case):
    opts = {k: v for k, v in case.items() if k not in ("tasks", "horizon", "levels")}
    if isinstance(pipe, ChronosBoltPipeline):
        inputs = [torch.from_numpy(t["target"][0].copy()) for t in case["tasks"]]
    else:
        inputs = []
        for t in case["tasks"]:
            d = {"target": np.stack(t["target"])}
            past = {f"p{i}": x for i, x in enumerate(t.get("past", []))}
            known = {f"k{i}": x for i, x in enumerate(t.get("known", []))}
            if past or known:
                d["past_covariates"] = {**past, **known}
            if known:
                d["future_covariates"] = {f"k{i}": x for i, x in enumerate(t["future"])}
            inputs.append(d)
    if "levels" in case:
        q, _ = pipe.predict_quantiles(
            inputs, prediction_length=case["horizon"], quantile_levels=case["levels"], **opts
        )
        out = [x.swapaxes(-1, -2) for x in q]
    else:
        out = list(pipe.predict(inputs, prediction_length=case["horizon"], **opts))
    return [x if x.ndim == 3 else x[None] for x in out]


def dump(pipe, cases, path, tensors=None, meta=None):
    tensors, meta = dict(tensors or {}), dict(meta or {})
    info = {}
    for name, case in cases.items():
        t0 = time.time()
        out = run_case(pipe, case)
        dt = time.time() - t0
        print(f"{path.name}: {name}: {len(out)} tasks, {dt:.2f} s")
        for i, (task, y) in enumerate(zip(case["tasks"], out)):
            for k, rows in task.items():
                if rows:
                    tensors[f"case.{name}.{i}.{k}"] = torch.from_numpy(np.stack(rows))
            assert torch.isfinite(y).all(), name
            tensors[f"case.{name}.{i}.out"] = y
        info[name] = {k: v for k, v in case.items() if k != "tasks"} | {"tasks": len(out), "seconds": dt}
    meta["cases"] = json.dumps(info)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous().clone() for k, v in tensors.items()}, str(path), metadata=meta)
    path.chmod(0o644)
    print(path, path.stat().st_size, "bytes")


def randomize(model, seed):
    """Weights large enough that attention patterns and biases matter."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            r = torch.randn(p.shape, generator=g)
            if "layer_norm" in name:
                p.copy_(1 + 0.3 * r)
            elif p.ndim == 1:
                p.copy_(0.2 * r)
            elif "relative_attention_bias" in name or "shared" in name:
                p.copy_(r)
            elif "output_patch_embedding" in name:
                # outputs of order 1, as trained: sinh would blow up the rounding of larger ones
                p.copy_(r * 0.2 / p.shape[1] ** 0.5)
            else:
                p.copy_(r * 1.2 / p.shape[1] ** 0.5)


def tiny(out):
    bolts = {"bolt": BOLT, "bolt_no_reg": variant(BOLT, {"use_reg_token": False}, vocab_size=1)}
    twos = {
        "chronos2": CHRONOS2,
        "chronos2_plain": variant(CHRONOS2, {"use_arcsinh": False, "time_encoding_scale": None}),
    }
    for i, (name, cfg) in enumerate({**bolts, **twos}.items()):
        rng = np.random.default_rng(i)
        c = json.loads(json.dumps(cfg))
        cc = c["chronos_config"]
        c.pop("architectures")
        if name in bolts:
            model = ChronosBoltModelForForecasting(T5Config(**c))
            cases = bolt_cases(rng, cc["context_length"], cc["prediction_length"])
            pipe_cls = ChronosBoltPipeline
            if not cc["use_reg_token"]:
                cases["short"]["tasks"].pop()  # without [REG] an unobserved series has no token
        else:
            model = Chronos2Model(Chronos2CoreConfig(**c))
            patch = cc["output_patch_size"]
            cases = chronos2_cases(rng, cc["context_length"], patch * cc["max_output_patches"], patch)
            pipe_cls = Chronos2Pipeline
        randomize(model, i)
        model.eval()
        weights = {}
        for k, v in model.state_dict().items():
            if not k.endswith("embed_tokens.weight"):  # tied to shared.weight, not in the checkpoints
                weights[f"model.{k}"] = v
        dump(pipe_cls(model), cases, out / f"{name}.safetensors", weights, {"config": json.dumps(cfg)})


def real(model_dir, out):
    torch.set_num_threads(4)
    pipe = BaseChronosPipeline.from_pretrained(model_dir, device_map="cpu", dtype=torch.float32)
    rng = np.random.default_rng(0)
    if isinstance(pipe, ChronosBoltPipeline):
        cases = bolt_cases(rng, 512, pipe.model_prediction_length)
        cases["max_context"] = dict(tasks=[dict(target=[wave(rng, 2500, 50.0, 8.0, 48)])], horizon=64)
    else:
        cases = chronos2_cases(rng, 512, pipe.model_prediction_length, pipe.model_output_patch_size, rounds=1)
        for k in ("short", "multivariate", "covariates", "cross_learning"):
            # keep horizons moderate: the full one is covered by "full"
            h = min(cases[k]["horizon"], 90)
            cases[k]["horizon"] = h
            for t in cases[k]["tasks"]:
                if t.get("future"):
                    t["future"] = [x[:h] for x in t["future"]]
    dump(pipe, cases, out)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "tiny":
        tiny(Path(sys.argv[2]))
    elif len(sys.argv) == 4 and sys.argv[1] == "real":
        real(sys.argv[2], Path(sys.argv[3]))
    else:
        sys.exit(__doc__)
