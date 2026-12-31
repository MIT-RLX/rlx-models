#!/usr/bin/env python3
"""References for rlx-depth-anything: transformers on CPU, float32.

    pip install torch torchvision transformers safetensors pillow numpy

    # tiny random models, processor and resize cases -> the crate's committed fixtures
    python3 scripts/depth_anything_dump_reference.py fixtures crates/rlx-depth-anything/tests/fixtures

    # real checkpoints: <root>/<name>/reference.safetensors beside the weights
    python3 scripts/depth_anything_dump_reference.py real <root>/<name> [...] --images a.jpg b.png

A real reference holds, per image, `rgb_<i>` (decoded, [h, w, 3] u8), `pixels_<i>`,
`depth_<i>` (the network's own size) and `post_<i>` (the image's size), and `noise`: how
far PyTorch's own depth moves with oneDNN off, relative to the largest value. Every image
also appears as a portrait crop and as a square one.
"""
import json
import math
import os
import sys
import tempfile
import time

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from transformers import DepthAnythingConfig, DepthAnythingForDepthEstimation
from transformers.models.dpt.image_processing_dpt import DPTImageProcessor
from transformers.models.dpt.image_processing_pil_dpt import DPTImageProcessorPil


def keep(t):
    return t.detach().contiguous().clone()


@torch.no_grad()
def randomise(m):
    """Weights large enough to exercise every path: the default init is close to zero."""
    for name, p in m.named_parameters():
        if "layer_scale" in name:
            p.uniform_(0.2, 1.0)
        elif p.ndim < 2:
            p.uniform_(0.5, 1.5) if "norm" in name and name.endswith("weight") else p.normal_(0, 0.1)
        elif "token" in name or "position" in name:
            p.normal_(0, 0.5)
        else:
            p.normal_(0, 1.0 / math.sqrt(p[0].numel()))
    m.head.conv3.bias.fill_(0.2)
    return m.eval()


def fixtures(d):
    os.makedirs(d, exist_ok=True)
    torch.manual_seed(0)
    dino = dict(model_type="dinov2", hidden_size=16, num_attention_heads=2, num_hidden_layers=4, mlp_ratio=2,
                image_size=56, patch_size=14, reshape_hidden_states=False)
    neck = dict(reassemble_hidden_size=16, neck_hidden_sizes=[4, 6, 8, 10], fusion_hidden_size=8, head_hidden_size=4)
    small = dict(dino, image_size=20, patch_size=4)
    # sizes: the position table's own grid, wide, tall, and not a multiple of the patch
    cases = {
        "relative": (dict(neck, backbone_config=dict(dino, out_indices=[1, 2, 3, 4])),
                     [(56, 56), (28, 70), (70, 14), (47, 33)]),
        # the last block is never read
        "metric": (dict(neck, patch_size=4, depth_estimation_type="metric", max_depth=20, backbone_config=dict(
            small, num_hidden_layers=5, out_features=["stage1", "stage2", "stage3", "stage4"])),
                   [(20, 20), (12, 44), (36, 20), (4, 8)]),
        "swiglu": (dict(neck, patch_size=4, head_in_index=-2, backbone_config=dict(
            small, use_swiglu_ffn=True, qkv_bias=False, apply_layernorm=False, use_mask_token=False,
            out_indices=[0, 1, 3, 4])), [(20, 20), (16, 24)]),
    }
    for name, (cfg, sizes) in cases.items():
        m = randomise(DepthAnythingForDepthEstimation(DepthAnythingConfig(**cfg)))
        with tempfile.TemporaryDirectory() as tmp:
            m.save_pretrained(tmp)
            t = {f"w.{k}": keep(v) for k, v in load_file(f"{tmp}/model.safetensors").items()}
            config = json.load(open(f"{tmp}/config.json"))
        for i, (h, w) in enumerate(sizes):
            px = torch.randn(2 if i == 1 else 1, 3, h, w)
            with torch.no_grad():
                y = m(px).predicted_depth
                e = m.backbone.embeddings
                pos = e.interpolate_pos_encoding(torch.cat([e.cls_token, e.patch_embeddings(px[:1])], 1), h, w)
            assert (y > 0).float().mean() > 0.5, name
            t |= {f"pixels_{i}": px, f"depth_{i}": keep(y), f"pos_{i}": keep(pos)}
        path = f"{d}/{name}.safetensors"
        save_file(t, path, metadata={"config": json.dumps(config)})
        print(path, os.path.getsize(path), len(t))
    processing(f"{d}/processing.safetensors")


SMALL = {"size": {"height": 28, "width": 28}, "keep_aspect_ratio": True, "ensure_multiple_of": 14, "resample": 3,
         "image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225]}
CASES = [
    dict(SMALL, image_processor_type="DPTImageProcessor", do_pad=False, size_divisor=None),
    dict(SMALL, keep_aspect_ratio=False),
    dict(SMALL, size={"height": 28, "width": 42}, resample=2),
    {"size": {"height": 15, "width": 20}, "do_normalize": False},
    {"do_resize": False, "do_rescale": False},
]


def processing(path):
    rng = np.random.default_rng(0)
    out = {}
    for i, (h, w) in enumerate(((29, 40), (41, 20), (19, 23))):
        y, x = np.mgrid[:h, :w]
        a = np.stack([127 + 120 * np.sin(x / 5 + c) * np.cos(y / 7 - c) for c in range(3)], -1)
        out[f"rgb_{i}"] = torch.from_numpy(np.clip(a + rng.normal(0, 25, a.shape), 0, 255).astype(np.uint8))
    for c, cfg in enumerate(CASES):
        for kind, cls in (("torchvision", DPTImageProcessor), ("pillow", DPTImageProcessorPil)):
            f = cls(**{k: v for k, v in cfg.items() if k != "image_processor_type"})
            for i in range(3):
                im = Image.fromarray(out[f"rgb_{i}"].numpy())
                out[f"case_{c}_{kind}_{i}"] = keep(f(im, return_tensors="pt")["pixel_values"][0].float())
    # network sizes the processor picks for the released settings
    f = DPTImageProcessor(**dict(SMALL, size={"height": 518, "width": 518}))
    sizes = []
    for h, w in ((480, 640), (640, 480), (518, 518), (1080, 1920), (300, 301), (77, 1000), (1000, 77), (531, 525), (2160, 517)):
        px = f(Image.new("RGB", (w, h)), return_tensors="pt")["pixel_values"]
        sizes.append([h, w, *px.shape[2:]])
    depth = torch.from_numpy(rng.normal(3, 1, (1, 28, 42)).astype(np.float32))
    out["depth"] = depth[0]
    targets = [(28, 42), (17, 61), (90, 20), (1, 5)]
    for i, s in enumerate(targets):
        y = f.post_process_depth_estimation(type("Y", (), {"predicted_depth": depth})(), [s])
        out[f"post_{i}"] = keep(y[0]["predicted_depth"]).reshape(s)
    save_file(out, path, metadata={"cases": json.dumps(CASES), "sizes": json.dumps(sizes), "targets": json.dumps(targets)})
    print(path, os.path.getsize(path), sizes)


@torch.no_grad()
def real(dirs, images):
    ims = []
    for f in images:
        a = np.asarray(Image.open(f).convert("RGB"))
        h, w = a.shape[:2]
        s = min(h, w) * 5 // 8
        ims += [a, a[:, : h * 3 // 5 | 1], a[-s:, -s:]]
    for d in dirs:
        m, info = DepthAnythingForDepthEstimation.from_pretrained(d, dtype=torch.float32, output_loading_info=True)
        assert not info["missing_keys"] and not info["mismatched_keys"], info
        m.eval()
        cfg = json.load(open(f"{d}/preprocessor_config.json"))
        f = DPTImageProcessor(**{k: v for k, v in cfg.items() if k not in ("image_processor_type", "_valid_processor_keys")})
        t, noise, ms = {}, [], []
        for i, a in enumerate(ims):
            px = f(Image.fromarray(a), return_tensors="pt")["pixel_values"]
            y = m(px)
            torch.backends.mkldnn.enabled = False
            alt = m(px).predicted_depth
            torch.backends.mkldnn.enabled = True
            noise.append(float((alt - y.predicted_depth).abs().max() / y.predicted_depth.abs().max()))
            post = f.post_process_depth_estimation(y, [a.shape[:2]])[0]["predicted_depth"]
            t |= {f"rgb_{i}": torch.from_numpy(a.copy()), f"pixels_{i}": keep(px[0]),
                  f"depth_{i}": keep(y.predicted_depth[0]), f"post_{i}": keep(post)}
            if i == 0:
                for _ in range(8):
                    s = time.perf_counter()
                    m(px)
                    ms.append((time.perf_counter() - s) * 1e3)
        save_file(t, f"{d}/reference.safetensors", metadata={"noise": json.dumps(noise)})
        print(d, [list(t[f"pixels_{i}"].shape) for i in range(len(ims))], "noise", noise,
              f"torch {min(ms):.0f} ms, median {sorted(ms)[4]:.0f}, {torch.get_num_threads()} threads")


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "fixtures":
        fixtures(args[0])
    elif mode == "real":
        at = args.index("--images")
        real(args[:at], args[at + 1:])
    else:
        sys.exit(__doc__)
