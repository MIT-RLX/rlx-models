"""Dump RoMa v2 intermediates (fp32, CPU) for RLX parity tests.

usage: python romav2_reference.py ROMAV2_PT DINOV3_SRC OUT_DIR [--native] [--settings turbo,fast,precise]

Requires torch, einops, rich, tqdm, pillow, RoMa v2 at commit 7151f38 on the
path and a DINOv3 checkout at adc2544 (DINOV3_SRC, loaded with torch.hub
source="local"). By default autocast is disabled and the bf16 descriptor is
cast to f32 (the arithmetic of the RLX graphs); --native keeps RoMa's own
bf16 autocast for comparison.
"""

import contextlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

weights, dinov3_src, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
native = "--native" in sys.argv
settings = ("turbo", "fast")
if "--settings" in sys.argv:
    settings = tuple(sys.argv[sys.argv.index("--settings") + 1].split(","))
out.mkdir(parents=True, exist_ok=True)
torch.set_grad_enabled(False)
torch.backends.mps.is_available = lambda: False  # RoMa picks its device on import
torch.cuda.is_available = lambda: False

_hub_load = torch.hub.load


def hub_load(repo_or_dir, model, *args, **kwargs):
    if "dinov3" in repo_or_dir:
        kwargs.pop("skip_validation", None)
        return _hub_load(dinov3_src, model, *args, source="local", **kwargs)
    return _hub_load(repo_or_dir, model, *args, **kwargs)


torch.hub.load = hub_load
torch.hub.load_state_dict_from_url = lambda *a, **k: torch.load(
    weights, map_location="cpu", weights_only=True
)
torch.nn.Module.compile = lambda self, *a, **k: None  # eager: inductor fuses the bf16 RoPE
if not native:
    torch.autocast = lambda *a, **k: contextlib.nullcontext()

from romav2 import RoMaV2  # noqa: E402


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


# A frame-like image and a rotated, scaled, shifted crop of it.
a = pattern(720, 1280, 1)
import cv2  # noqa: E402

m = cv2.getRotationMatrix2D((640, 360), 8.0, 1.05)
m[:, 2] += [30, -20]
b = cv2.warpAffine(a, m, (1280, 720), flags=cv2.INTER_LINEAR)[60:540, 200:840].copy()
np.ascontiguousarray(a).tofile(out / "image0.u8")
np.ascontiguousarray(b).tofile(out / "image1.u8")
meta = {"image0": list(a.shape), "image1": list(b.shape), "native": native}


def save(name, t):
    arr = t.detach().float().contiguous().cpu().numpy()
    arr.astype("<f4").tofile(out / f"{name}.f32")
    meta[name] = list(arr.shape)


model = RoMaV2()
if not native:
    model.f.float()
captured = {}
orig_desc = model.f.forward


def describe(img):
    feats = orig_desc(img)
    # clone: the matcher adds its embedding into the last layer in place
    captured.setdefault("desc", []).append([x.clone() for x in feats])
    return feats


model.f.forward = describe
orig_matcher = model.matcher.forward


def match_head(*args, **kwargs):
    res = orig_matcher(*args, **kwargs)
    captured["matcher"] = res
    return res


model.matcher.forward = match_head
orig_mv = model.matcher.mv_vit.forward


def mv_vit(*args, **kwargs):
    res = orig_mv(*args, **kwargs)
    captured["mv"] = res["x_norm_patchtokens"]
    return res


model.matcher.mv_vit.forward = mv_vit
for setting in settings:
    model.apply_setting(setting)
    captured.clear()
    preds = model.match(a, b)
    fa = captured["desc"][0]
    save(f"{setting}_fa11", fa[0][0])
    save(f"{setting}_fa17", fa[1][0])
    save(f"{setting}_mv", captured["mv"][0])
    save(f"{setting}_head_warp", captured["matcher"]["warp_AB"][0])
    save(f"{setting}_head_confidence", captured["matcher"]["confidence_AB"][0])
    save(f"{setting}_warp", preds["warp_AB"][0])
    save(f"{setting}_overlap", preds["overlap_AB"][0])
    save(f"{setting}_confidence", preds["confidence_AB"][0])
    if preds["warp_BA"] is not None:
        save(f"{setting}_warp_ba", preds["warp_BA"][0])
        save(f"{setting}_overlap_ba", preds["overlap_BA"][0])
        save(f"{setting}_confidence_ba", preds["confidence_BA"][0])

old = json.loads((out / "meta.json").read_text()) if (out / "meta.json").exists() else {}
(out / "meta.json").write_text(json.dumps(old | meta, indent=1))
print(json.dumps({k: v for k, v in meta.items() if not isinstance(v, list)}, indent=1))
