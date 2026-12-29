#!/usr/bin/env python3
"""Per-block latent error of the rlx and PyTorch f32 rollouts against the f64 one.

  wan_compare.py CHECK_DIR [RLX_LATENTS]

Reads `real_meta.json`, `real_latents.f32` (PyTorch f32), `real_latents_f64.f64`
(`wan_reference.py rollout64`) and the rlx latents (default
`rlx_latents_dit.f32`, from `examples/wan_check.rs ... dit`).
"""

import json
import sys
from pathlib import Path

import numpy as np

d = Path(sys.argv[1])
meta = json.loads((d / "real_meta.json").read_text())
shape = (meta["latent_frames"], 16, meta["height"] // 8, meta["width"] // 8)
ref64 = np.fromfile(d / "real_latents_f64.f64", "<f8").reshape(shape)
torch32 = np.fromfile(d / "real_latents.f32", "<f4").reshape(shape).astype("f8")
rlx32 = np.fromfile(d / (sys.argv[2] if len(sys.argv) > 2 else "rlx_latents_dit.f32"), "<f4").reshape(shape).astype("f8")


def err(a, b):
    x = np.abs(a - b)
    return f"{x.max():.3e} / {x.mean():.3e}"


print("block  torch-f32 vs f64      rlx-f32 vs f64        rlx vs torch-f32   (max / mean)")
for b in range(shape[0] // 3):
    s = slice(3 * b, 3 * b + 3)
    print(f"{b:5}  {err(torch32[s], ref64[s])}  {err(rlx32[s], ref64[s])}  {err(rlx32[s], torch32[s])}")
print(f"  all  {err(torch32, ref64)}  {err(rlx32, ref64)}  {err(rlx32, torch32)}")
