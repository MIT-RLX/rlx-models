#!/usr/bin/env python3
"""NVS reference renders from the LastKV PyTorch release (`lastkv.nvs`), in f32.

  nvs_reference.py tiny OUT_DIR
      A tiny random model (16×16, patch 8, 2 layers, dim 32) for both
      `to_kv_mode`s: weights (safetensors), inputs and renders, small enough to
      commit as the fixture `tests/nvs_parity.rs` reads.

  nvs_reference.py real MODEL_PT OUT_DIR [N_CONTEXT] [DOMAIN]
      A released checkpoint (DOMAIN `dl3dv`, the default, at 512×512, or
      `objaverse` at 1024×1024) on a procedural scene: writes the exact model
      inputs and the reference render for `examples/nvs_check.rs`.

Inputs are written already preprocessed (rays use the cameras directly), so
the comparison exercises the model, not image decoding.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from lastkv.nvs import NVSConfig, NVSModel


def look_at(eye, target=(0.0, 0.0, 0.0)):
    """OpenCV camera-to-world looking from `eye` at `target` (y down)."""
    eye, target = np.array(eye, float), np.array(target, float)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, -1.0, 0.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = right, down, fwd, eye
    return m.tolist()


def scene(size, n_context, n_target, seed):
    g = torch.Generator().manual_seed(seed)
    f = size * 1.1
    k = [f, f * 0.97, size / 2 + 0.3, size / 2 - 0.2]
    ctx = [look_at((2.0 * math.sin(a), 0.3 * i - 0.2, -2.0 * math.cos(a)))
           for i, a in enumerate(np.linspace(-0.5, 0.5, n_context))]
    tgt = [look_at((2.2 * math.sin(a), 0.1, -2.2 * math.cos(a)))
           for a in np.linspace(-0.3, 0.35, n_target)]
    yy, xx = torch.meshgrid(torch.linspace(0, 1, size), torch.linspace(0, 1, size), indexing="ij")
    imgs = []
    for i in range(n_context):
        base = torch.stack([(xx * (3 + i)).sin() * 0.5 + 0.5,
                            (yy * (2 + i)).cos() * 0.5 + 0.5,
                            (xx * yy * 4).sin() * 0.5 + 0.5])
        imgs.append((base * 0.8 + 0.2 * torch.rand(3, size, size, generator=g)).clamp(0, 1))
    return {
        "context_images": torch.stack(imgs)[None],
        "context_intrinsics": torch.tensor([k] * n_context, dtype=torch.float32)[None],
        "context_c2w": torch.tensor(ctx, dtype=torch.float32)[None],
        "target_intrinsics": torch.tensor([k] * n_target, dtype=torch.float32)[None],
        "target_c2w": torch.tensor(tgt, dtype=torch.float32)[None],
    }


def dump_inputs(out, batch, tag):
    meta = {
        "context_intrinsics": batch["context_intrinsics"][0].tolist(),
        "context_c2w": batch["context_c2w"][0].tolist(),
        "target_intrinsics": batch["target_intrinsics"][0].tolist(),
        "target_c2w": batch["target_c2w"][0].tolist(),
    }
    json.dump(meta, open(out / f"{tag}_cameras.json", "w"))
    batch["context_images"][0].numpy().astype("<f4").tofile(out / f"{tag}_context.f32")


def tiny(out):
    for mode in ("shared_last", "per_layer"):
        torch.manual_seed(1)
        cfg = NVSConfig(image_size=16, patch_size=8, dim=32, layers=2, head_dim=8,
                        to_kv_mode=mode)
        model = NVSModel(cfg).float().eval()
        with torch.no_grad():
            for p in model.parameters():
                p.copy_(torch.randn_like(p) * (0.6 / math.sqrt(p.shape[-1])) + (1.0 if p.ndim == 1 else 0.0))
        batch = scene(16, 3, 2, seed=2)
        imgs = model.render(**batch)
        tag = f"tiny_{mode}"
        save_file({k: v.contiguous() for k, v in model.state_dict().items()}, out / f"{tag}.safetensors")
        dump_inputs(out, batch, tag)
        imgs[0].numpy().astype("<f4").tofile(out / f"{tag}_render.f32")
        print(tag, tuple(imgs.shape), float(imgs.mean()))


def real(model_pt, out, n_context, domain):
    cfg = NVSConfig.for_domain(domain)
    model = NVSModel.from_pretrained(model_pt, config=cfg, device="cpu", dtype=torch.float32)
    batch = scene(cfg.image_size, n_context, 2, seed=3)
    imgs = model.render(**batch)
    dump_inputs(out, batch, "real")
    imgs[0].numpy().astype("<f4").tofile(out / "real_render.f32")
    print("real", tuple(imgs.shape), float(imgs.mean()), float(imgs.std()))


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    if sys.argv[1] == "tiny":
        o = Path(sys.argv[2]); o.mkdir(parents=True, exist_ok=True); tiny(o)
    else:
        o = Path(sys.argv[3]); o.mkdir(parents=True, exist_ok=True)
        real(
            sys.argv[2],
            o,
            int(sys.argv[4]) if len(sys.argv) > 4 else 2,
            sys.argv[5] if len(sys.argv) > 5 else "dl3dv",
        )
