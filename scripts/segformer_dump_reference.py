#!/usr/bin/env python3
"""References for rlx-segformer: transformers on CPU, float32.

    pip install torch torchvision transformers safetensors pillow numpy

    # tiny random models, processor and post-processing cases -> the committed fixtures
    python3 scripts/segformer_dump_reference.py fixtures crates/rlx-segformer/tests/fixtures

    # real checkpoints: <dir>/reference.safetensors beside the weights
    python3 scripts/segformer_dump_reference.py real <dir> [...] --images a.jpg b.png [--sizes 512x1024 ...]

A real reference holds, per case, `rgb_<i>` (decoded, [h, w, 3] u8), `pixels_<i>`, `logits_<i>`
and, for a segmentation model, `map_<i>` (post_process_semantic_segmentation at the image's
size). Every image also appears as a tall odd-sized crop. --sizes adds runs of the first image
with the processor's size replaced. `noise` is how far PyTorch's own logits move with oneDNN
off, relative to the largest value, and the share of map pixels that change with them.

`fixtures` reads the safetensors headers of published checkpoints (no weights) from
huggingface.co for their tensor names and shapes.
"""
import json
import os
import struct
import sys
import tempfile
import time
import urllib.request
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from transformers import (SegformerConfig, SegformerForImageClassification, SegformerForSemanticSegmentation,
                          SegformerImageProcessor, SegformerImageProcessorPil)

PUBLISHED = ["nvidia/segformer-b0-finetuned-ade-512-512", "Adriatogi/segformer-b1-finetuned-segments-graffiti",
             "mattmdjaga/segformer_b2_clothes", "sayeed99/segformer-b3-fashion",
             "GlobalWheat/GWFSS_Segformer_b4", "jonathandinu/face-parsing"]


def fnv(text):
    h = 0xCBF29CE484222325
    for b in text.encode():
        h = (h ^ b) * 0x100000001B3 % 2**64
    return f"{h:016x}"


def fetch(url, a=None, b=None):
    rq = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"} if b else {})
    return urllib.request.urlopen(rq).read()


def manifest(repo):
    base = f"https://huggingface.co/{repo}/resolve/main"
    config = json.loads(fetch(f"{base}/config.json"))
    n = struct.unpack("<Q", fetch(f"{base}/model.safetensors", 0, 7))[0]
    head = json.loads(fetch(f"{base}/model.safetensors", 8, 7 + n))
    t = sorted(f"{k}:{'x'.join(map(str, v['shape']))}\n" for k, v in head.items()
               if k != "__metadata__" and "num_batches" not in k)
    config["num_labels"] = len(config.pop("id2label"))
    config.pop("label2id")
    return [repo, config, len(t), fnv("".join(t))]


def randomise(m):
    """Random running statistics and affine terms: a fresh norm is the identity."""
    for x in m.modules():
        if isinstance(x, torch.nn.BatchNorm2d):
            x.running_mean.normal_(0, 0.3)
            x.running_var.uniform_(0.2, 2.0)
        if isinstance(x, (torch.nn.BatchNorm2d, torch.nn.LayerNorm)):
            x.weight.data.uniform_(0.5, 1.5)
            x.bias.data.normal_(0, 0.3)
        if isinstance(x, (torch.nn.Linear, torch.nn.Conv2d)):
            # the library's 0.02 leaves the residual branches with almost no say
            x.weight.data.mul_(8)
            if x.bias is not None:
                x.bias.data.normal_(0, 0.1)
    return m.eval()


@torch.no_grad()
def tiny(path, cls, shapes, **kw):
    m = randomise(cls(SegformerConfig(**kw)))
    m.config.architectures = [cls.__name__]
    with tempfile.TemporaryDirectory() as tmp:
        # transformers renames modules in memory; files keep the original names
        m.save_pretrained(tmp)
        t = {f"w.{k}": v.clone() for k, v in load_file(f"{tmp}/model.safetensors").items()}
        config = json.load(open(f"{tmp}/config.json"))
    for i, s in enumerate(shapes):
        t[f"pixels_{i}"] = torch.randn(s[0], 3, *s[1:])
        t[f"logits_{i}"] = m(t[f"pixels_{i}"]).logits.contiguous().clone()
        print(" ", s, list(t[f"logits_{i}"].shape), float(t[f"logits_{i}"].abs().max()))
    save_file(t, path, metadata={"config": json.dumps(config)})
    print(path, os.path.getsize(path))


NORM = {"image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225]}
CASES = [  # preprocessor_config.json
    {"feature_extractor_type": "SegformerFeatureExtractor", "do_normalize": True, "do_resize": True, "reduce_labels": True,
     "resample": 2, "size": 32, **NORM},
    {"image_processor_type": "SegformerImageProcessor", "do_reduce_labels": False, "do_rescale": True, "resample": 3,
     "rescale_factor": 0.00392156862745098, "size": {"height": 24, "width": 40}, "image_mean": [0.4, 0.5, 0.6],
     "image_std": [0.2, 0.3, 0.4]},
    {"size": {"shortest_edge": 29}, "do_normalize": False},
    {"size": {"shortest_edge": 30, "longest_edge": 41}, "do_reduce_labels": True, "do_rescale": False, **NORM},
    {"size": {"max_height": 33, "max_width": 31}},
    {"do_resize": False},
]


def processing(path):
    rng = np.random.default_rng(0)
    out, cases = {}, []
    sizes = ((29, 40), (57, 32), (19, 23))
    for j, (h, w) in enumerate(sizes):
        y, x = np.mgrid[:h, :w]
        a = np.stack([127 + 120 * np.sin(x / 5 + c) * np.cos(y / 7 - c) for c in range(3)], -1)
        out[f"rgb_{j}"] = torch.from_numpy(np.clip(a + rng.normal(0, 25, a.shape), 0, 255).astype(np.uint8))
        lab = rng.integers(0, 6, (h, w)).astype(np.uint8)
        lab[:3, :3] = 255
        out[f"labels_{j}"] = torch.from_numpy(lab)
    for i, cfg in enumerate(CASES):
        kw = {k: v for k, v in cfg.items() if not k.endswith("_type")}
        # transformers 5 no longer reads the old name
        if "reduce_labels" in kw:
            kw["do_reduce_labels"] = kw.pop("reduce_labels")
        # every case with torchvision, the first two with Pillow as well
        for cls, name in ((SegformerImageProcessor, "torchvision"), (SegformerImageProcessorPil, "pillow"))[: 2 if i < 2 else 1]:
            p = cls(**kw)
            for j in range(len(sizes)):
                y = p(images=[Image.fromarray(out[f"rgb_{j}"].numpy())], return_tensors="pt",
                      segmentation_maps=[Image.fromarray(out[f"labels_{j}"].numpy())])
                out[f"{name}_{i}_{j}"] = y["pixel_values"][0].float().contiguous().clone()
                if name == "torchvision":
                    out[f"reduced_{i}_{j}"] = y["labels"][0].to(torch.uint8).contiguous().clone()
        cases.append(cfg)
    # post-processing: enlarge, keep, shrink
    torch.manual_seed(1)
    post = [(7, 9, 50, 37), (7, 9, 7, 9), (12, 5, 5, 31), (1, 3, 8, 8)]
    for i, (h, w, th, tw) in enumerate(post):
        logits = torch.randn(1, 6, h, w)
        p = SegformerImageProcessor().post_process_semantic_segmentation(SimpleNamespace(logits=logits), [(th, tw)])
        out[f"post_{i}"], out[f"post_map_{i}"] = logits[0], p[0].to(torch.uint8)
    save_file({k: v.contiguous() for k, v in out.items()}, path, metadata={
        "cases": json.dumps(cases), "post": json.dumps(post), "manifests": json.dumps([manifest(r) for r in PUBLISHED])})
    print(path, os.path.getsize(path))


def fixtures(d):
    os.makedirs(d, exist_ok=True)
    torch.manual_seed(0)
    small = dict(hidden_sizes=[8, 12, 20, 16], num_attention_heads=[1, 2, 5, 4], mlp_ratios=[2, 2, 2, 2])
    # the usual shape, wide, and odd-sized
    tiny(f"{d}/segmentation.safetensors", SegformerForSemanticSegmentation, [(3, 32, 64), (1, 75, 53)],
         **small, depths=[1, 2, 1, 1], decoder_hidden_size=24, num_labels=7)
    # three stages; reshape_last_stage off, which transformers decodes only on a square
    # grid of as many tokens as channels
    tiny(f"{d}/three_stages.safetensors", SegformerForSemanticSegmentation, [(2, 32, 32)],
         num_encoder_blocks=3, hidden_sizes=[8, 12, 25], num_attention_heads=[2, 3, 5], mlp_ratios=[1, 3, 2],
         depths=[1, 1, 2], sr_ratios=[4, 1, 2], patch_sizes=[5, 3, 4], strides=[2, 2, 2], decoder_hidden_size=10,
         reshape_last_stage=False, num_labels=3)
    tiny(f"{d}/classification.safetensors", SegformerForImageClassification, [(3, 32, 64), (1, 35, 41)],
         **small, depths=[1, 1, 1, 1], num_labels=5)
    processing(f"{d}/processing.safetensors")


@torch.no_grad()
def real(dirs, images, sizes):
    ims = []
    for f in images:
        a = np.asarray(Image.open(f).convert("RGB"))
        h, w = a.shape[:2]
        ims += [(a, None), (a[: h - 3, w // 4 : w // 4 + (w // 2 | 1)], None)]
    ims += [(ims[0][0], s) for s in sizes]
    for d in dirs:
        cfg = json.load(open(f"{d}/config.json"))
        cls = {c.__name__: c for c in (SegformerForSemanticSegmentation, SegformerForImageClassification)}[cfg["architectures"][0]]
        m, info = cls.from_pretrained(d, dtype=torch.float32, output_loading_info=True)
        assert not any(info[k] for k in ("missing_keys", "unexpected_keys", "mismatched_keys")), info
        m.eval()
        p = SegformerImageProcessor.from_pretrained(d)
        print(d, type(p).__name__, dict(p.size), "do_reduce_labels", p.do_reduce_labels)
        out, noise, seconds = {}, [], []

        def maps(logits, a):
            if cls is SegformerForImageClassification:
                return None
            return p.post_process_semantic_segmentation(SimpleNamespace(logits=logits), [a.shape[:2]])[0]

        for i, (a, size) in enumerate(ims):
            kw = {"size": {"height": size[0], "width": size[1]}} if size else {}
            px = p(images=[Image.fromarray(a)], return_tensors="pt", **kw)["pixel_values"]
            y = m(px).logits
            ts = []
            for _ in range(5):
                s = time.perf_counter()
                m(px)
                ts.append(time.perf_counter() - s)
            seconds.append(sorted(ts)[2])
            torch.backends.mkldnn.enabled = False
            alt = m(px).logits
            torch.backends.mkldnn.enabled = True
            seg, seg2 = maps(y, a), maps(alt, a)
            noise.append([float((alt - y).abs().max() / y.abs().max()), float((seg != seg2).float().mean()) if seg is not None else 0.0])
            out |= {f"rgb_{i}": torch.from_numpy(a.copy()), f"pixels_{i}": px[0].contiguous().clone(), f"logits_{i}": y[0].contiguous().clone()}
            if seg is not None:
                out[f"map_{i}"] = seg.to(torch.uint8).contiguous().clone()
                ids, n = seg.unique(return_counts=True)
                top = sorted(zip(n.tolist(), ids.tolist()), reverse=True)[:5]
                print(" ", a.shape, list(px.shape), [(m.config.id2label[c], round(k / seg.numel(), 4)) for k, c in top])
            else:
                print(" ", a.shape, list(px.shape), [m.config.id2label[c] for c in y[0].topk(3).indices.tolist()])
            print(f"    noise {noise[-1]}, {seconds[-1] * 1e3:.0f} ms, {torch.get_num_threads()} threads")
        save_file(out, f"{d}/reference.safetensors", metadata={
            "noise": json.dumps(noise), "ms": json.dumps([s * 1e3 for s in seconds]), "sizes": json.dumps([s for _, s in ims])})


if __name__ == "__main__":
    mode, *args = sys.argv[1:] or [""]
    if mode == "fixtures":
        fixtures(args[0])
    elif mode == "real":
        at = args.index("--images")
        end = args.index("--sizes") if "--sizes" in args else len(args)
        real(args[:at], args[at + 1:end], [tuple(map(int, s.split("x"))) for s in args[end + 1:]])
    else:
        sys.exit(__doc__)
