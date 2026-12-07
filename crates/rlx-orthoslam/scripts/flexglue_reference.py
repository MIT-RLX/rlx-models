"""Dump FlexGlue intermediates (fp32, CPU) for RLX parity tests.

usage: python flexglue_reference.py WEIGHTS OUT_DIR

Requires torch, opencv-python-headless and FlexGlue at commit c6cbc7a.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from flexglue import FlexGlue
from flexglue.utils import ops

weights, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)
torch.set_grad_enabled(False)


def pattern(h, w, seed):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), np.float32)
    for c in range(3):
        for _ in range(6):
            fx, fy, ph = rng.uniform(0.01, 0.15, 2).tolist() + [rng.uniform(0, 6.28)]
            img[..., c] += np.sin(xx * fx + yy * fy + ph)
    img += rng.normal(0, 0.3, img.shape).astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min()) * 255
    return img.astype(np.uint8)


# The second image is a shifted, slightly rotated view of the first.
a = pattern(720, 1280, 1)
center = (640, 360)
import cv2

m = cv2.getRotationMatrix2D(center, 8.0, 1.05)
m[:, 2] += [30, -20]
b = cv2.warpAffine(a, m, (1280, 720), flags=cv2.INTER_LINEAR)[60:540, 200:840].copy()
np.ascontiguousarray(a).tofile(out / "image0.u8")
np.ascontiguousarray(b).tofile(out / "image1.u8")
meta = {"image0": list(a.shape), "image1": list(b.shape)}


def save(name, t):
    arr = t.detach().float().contiguous().cpu().numpy()
    arr.astype("<f4").tofile(out / f"{name}.f32")
    meta[name] = list(arr.shape)


def tensor(img):
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float().div(255)


for size in (256, 640):
    model = FlexGlue(describe_resize=(size, size), refine=False, mp=None, weights=weights).eval()
    conf = model.resolve_conf({})
    d0 = {"image": tensor(a)[None]}
    d1 = {"image": tensor(b)[None]}
    x0 = model.descriptor.preprocess(d0["image"], (size, size))
    save(f"s{size}_input0", (x0 - model.descriptor.mean) / model.descriptor.std)
    d0, d1 = model.describe_inputs(d0, d1, conf)
    save(f"s{size}_features0", d0["features"])
    save(f"s{size}_features1", d1["features"])
    ctx = model.decode_pair(d0, d1, conf)
    save(f"s{size}_cf0", ctx.cf[0])
    save(f"s{size}_cf1", ctx.cf[1])
    meta[f"s{size}_covisibility"] = float(ctx.covisibility_score.item())
    dense = model.dense_correspondences(ctx, d0, d1, ((0, 1), (1, 0)), conf)
    save(f"s{size}_dense_p2d0_n1", dense["dense_p2d0_n1"])
    save(f"s{size}_dense_conf0", dense["dense_confidence0"])
    save(f"s{size}_dense_p2d1_n0", dense["dense_p2d1_n0"])
    save(f"s{size}_dense_conf1", dense["dense_confidence1"])
    gated = model.gate_dense(dict(dense), ctx, d0, d1, conf)
    save(f"s{size}_gated_conf0", gated["dense_confidence0"])
    save(f"s{size}_gated_conf1", gated["dense_confidence1"])
    pred = model.match_pair(tensor(a), tensor(b), max_num_samples=5000)
    valid = pred["matches0"][0] > -1
    meta[f"s{size}_num_matches"] = int(valid.sum())

(out / "meta.json").write_text(json.dumps(meta, indent=1))
print(json.dumps({k: v for k, v in meta.items() if not isinstance(v, list)}, indent=1))
