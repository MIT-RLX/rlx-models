#!/usr/bin/env python3
"""References for rlx-timm: transformers and timm on CPU, float32.

    pip install torch torchvision transformers timm safetensors pillow numpy

    # tiny random models and preprocessing cases -> the crate's committed fixtures
    python3 scripts/timm_dump_reference.py fixtures crates/rlx-timm/tests/fixtures

    # real checkpoints: <root>/<name>/reference.safetensors beside the weights
    python3 scripts/timm_dump_reference.py real <root>/<name> [...] --images a.jpg b.png

A real reference holds, per image, `rgb_<i>` (decoded, [h, w, 3] u8) and `pixels_<i>`,
then `logits`, `features`, `pooled` where the model has them, and `noise`: how far
PyTorch's own logits and features move when its float32 kernels are swapped (oneDNN
off), relative to the largest value. Every image also appears as an odd-sized crop,
which tells truncating from rounding resize and crop arithmetic.
"""
import json
import os
import sys
import tempfile
import time
from functools import partial

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

IMAGENET = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def fnv(text):
    h = 0xCBF29CE484222325
    for b in text.encode():
        h = (h ^ b) * 0x100000001B3 % 2**64
    return f"{h:016x}"


def randomise(m):
    """Random running statistics and affine terms: a fresh batch norm is the identity."""
    for x in m.modules():
        if isinstance(x, torch.nn.BatchNorm2d):
            x.running_mean.normal_(0, 0.3)
            x.running_var.uniform_(0.2, 2.0)
            x.weight.data.uniform_(0.5, 1.5)
            x.bias.data.normal_(0, 0.3)
    return m.eval()


def save(path, model, px, out, **meta):
    weights = model.state_dict()
    if hasattr(model, "save_pretrained"):
        # transformers renames modules in memory; files keep the original names
        with tempfile.TemporaryDirectory() as tmp:
            model.save_pretrained(tmp)
            weights = load_file(f"{tmp}/model.safetensors")
    t = {f"w.{k}": v.contiguous().clone() for k, v in weights.items()}
    t["pixels"] = px
    t |= {k: v.contiguous().clone() for k, v in out.items() if v is not None}
    save_file(t, path, metadata={k: json.dumps(v) for k, v in meta.items()})
    print(path, os.path.getsize(path), {k: list(v.shape) for k, v in out.items() if v is not None})


@torch.no_grad()
def hf_outputs(m, px):
    kind = type(m).__name__
    if kind == "ViTForImageClassification":
        return {"logits": m(px).logits, "features": m.vit(px).last_hidden_state[:, 0]}
    if kind == "ViTModel":
        y = m(px)
        return {"features": y.last_hidden_state[:, 0], "pooled": y.pooler_output}
    return {"logits": m(px).logits, "features": m.resnet(px).pooler_output.flatten(1)}


@torch.no_grad()
def timm_outputs(m, px):
    f = m.forward_head(m.forward_features(px), pre_logits=True)
    return {"logits": m(px) if m.num_classes else None, "features": f}


def fixtures(d):
    import timm
    from timm.models._efficientnet_builder import decode_arch_def
    from timm.models.efficientnet import EfficientNet
    from timm.models.resnet import BasicBlock, Bottleneck, ResNet
    from timm.models.vision_transformer import VisionTransformer
    from transformers import (ResNetConfig, ResNetForImageClassification, ViTConfig,
                              ViTForImageClassification, ViTModel)

    os.makedirs(d, exist_ok=True)
    torch.manual_seed(0)

    def hf(name, m, h, w):
        randomise(m)
        m.config.architectures = [type(m).__name__]
        px = torch.randn(3, 3, h, w)
        save(f"{d}/{name}.safetensors", m, px, hf_outputs(m, px), config=m.config.to_dict())

    vit = dict(hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=24,
               image_size=[16, 24], patch_size=8)
    hf("hf_vit", ViTForImageClassification(ViTConfig(**vit, num_labels=5)), 16, 24)
    hf("hf_vit_model", ViTModel(ViTConfig(**vit, qkv_bias=False, pooler_output_size=7)), 16, 24)
    res = dict(embedding_size=8, hidden_sizes=[8, 12, 12], depths=[1, 2, 1], num_labels=5)
    hf("hf_resnet_basic", ResNetForImageClassification(ResNetConfig(
        **res, layer_type="basic", downsample_in_first_stage=True)), 26, 26)
    hf("hf_resnet_bottleneck", ResNetForImageClassification(ResNetConfig(
        **res, downsample_in_bottleneck=True)), 26, 26)

    def tm(name, m, h, w):
        randomise(m)
        px = torch.randn(3, 3, h, w)
        save(f"{d}/{name}.safetensors", m, px, timm_outputs(m, px))

    tm("timm_resnet_basic", ResNet(BasicBlock, (1, 2, 1, 1), channels=(8, 8, 8, 12), num_classes=5), 25, 32)
    tm("timm_resnet_bottleneck", ResNet(Bottleneck, (1, 2, 1, 1), channels=(4, 8, 8, 8), num_classes=5), 25, 32)
    arch = ["cn_r2_k3_s1_e1_c8_skip", "er_r2_k3_s2_e4_c8", "ir_r2_k3_s2_e4_c16_se0.25", "ir_r2_k3_s1_e6_c16_se0.25"]
    for name, first, pad, eps in (("timm_effnet_tf", arch[0], "same", 1e-3), ("timm_effnet_rw", "er_r2_k3_s1_e1_c8", "", 1e-5)):
        tm(name, EfficientNet(
            decode_arch_def([[a] for a in [first, *arch[1:]]]), num_classes=5, num_features=24, stem_size=8,
            pad_type=pad, act_layer=torch.nn.SiLU, norm_layer=partial(torch.nn.BatchNorm2d, eps=eps)), 32, 29)
    tm("timm_vit", VisionTransformer(img_size=(16, 24), patch_size=8, embed_dim=16, depth=2, num_heads=2, num_classes=5), 16, 24)

    # tensor names and shapes of the full-size architectures
    from accelerate import init_empty_weights
    lines = []
    for a in ("resnet18 resnet26 resnet34 resnet50 resnet101 resnet152 efficientnetv2_s efficientnetv2_m efficientnetv2_l "
              "efficientnetv2_xl tf_efficientnetv2_s tf_efficientnetv2_m tf_efficientnetv2_l tf_efficientnetv2_xl efficientnetv2_rw_s "
              "vit_tiny_patch16_224 vit_small_patch16_224 vit_small_patch32_224 vit_base_patch16_224 vit_base_patch32_224 "
              "vit_base_patch16_384 vit_large_patch16_224").split():
        with init_empty_weights(include_buffers=True):
            m = timm.create_model(a)
        t = sorted(f"{k}:{'x'.join(map(str, v.shape))}\n" for k, v in m.state_dict().items() if "num_batches" not in k)
        lines.append([a, len(t), fnv("".join(t))])
    preprocessing(f"{d}/preprocess.safetensors", lines)


HF_CASES = [  # model type, preprocessor_config.json
    ("vit", {"size": 24, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "do_resize": True, "do_normalize": True}),
    ("vit", {"image_processor_type": "ViTImageProcessor", "size": {"height": 20, "width": 28}, "resample": 3,
             "image_mean": [0.4, 0.5, 0.6], "image_std": [0.2, 0.3, 0.4]}),
    ("resnet", {"feature_extractor_type": "ConvNextFeatureExtractor", "size": 21, "crop_pct": 0.875, "resample": 3,
                "image_mean": IMAGENET[0], "image_std": IMAGENET[1]}),
]
TIMM_CASES = [
    {"input_size": [3, 21, 21], "crop_pct": 0.875, "interpolation": "bilinear", "crop_mode": "center", "mean": IMAGENET[0], "std": IMAGENET[1]},
    {"input_size": [3, 24, 24], "crop_pct": 0.95, "interpolation": "bicubic", "crop_mode": "center", "mean": IMAGENET[0], "std": IMAGENET[1]},
    {"input_size": [3, 24, 24], "crop_pct": 0.8, "interpolation": "bicubic", "crop_mode": "squash", "mean": [0.5] * 3, "std": [0.5] * 3},
]


def hf_processor(model_type, cfg, pil):
    from transformers import (ConvNextImageProcessor, ConvNextImageProcessorPil, ViTImageProcessor,
                              ViTImageProcessorPil)
    c = {"vit": (ViTImageProcessor, ViTImageProcessorPil), "resnet": (ConvNextImageProcessor, ConvNextImageProcessorPil)}
    p = c[model_type][pil](**{k: v for k, v in cfg.items() if not k.endswith("_type")})
    return lambda im: p(images=[im], return_tensors="pt")["pixel_values"][0]


def timm_processor(cfg):
    from timm.data import create_transform, resolve_data_config
    return create_transform(**resolve_data_config({}, pretrained_cfg=cfg))


def preprocessing(path, manifests):
    rng = np.random.default_rng(0)
    ims = []
    for h, w in ((37, 50), (61, 40), (19, 23)):
        y, x = np.mgrid[:h, :w]
        a = np.stack([127 + 120 * np.sin(x / 5 + c) * np.cos(y / 7 - c) for c in range(3)], -1)
        ims.append(np.clip(a + rng.normal(0, 25, a.shape), 0, 255).astype(np.uint8))
    out, cases = {f"rgb_{i}": torch.from_numpy(a) for i, a in enumerate(ims)}, []
    runs = [(t, c, r, hf_processor(t, c, r == "pillow")) for t, c in HF_CASES for r in ("pillow", "torchvision")]
    runs += [("timm", c, "pillow", timm_processor(c)) for c in TIMM_CASES]
    for i, (kind, cfg, resampler, f) in enumerate(runs):
        cases.append([kind, cfg, resampler])
        for j, a in enumerate(ims):
            out[f"case_{i}_{j}"] = f(Image.fromarray(a)).contiguous().clone()
    save_file(out, path, metadata={"cases": json.dumps(cases), "manifests": json.dumps(manifests)})
    print(path, os.path.getsize(path), manifests)


def real(dirs, images):
    ims = []
    for f in images:
        a = np.asarray(Image.open(f).convert("RGB"))
        h, w = a.shape[:2]
        ims += [a, a[: h * 3 // 5 | 1, : w - 6]]
    for d in dirs:
        cfg = json.load(open(f"{d}/config.json"))
        if "architecture" in cfg:
            import timm
            p = cfg["pretrained_cfg"]
            m = timm.create_model(cfg["architecture"], num_classes=cfg["num_classes"])
            m.load_state_dict(load_file(f"{d}/model.safetensors"))
            f, outputs = timm_processor(p), timm_outputs
        else:
            import transformers
            m = getattr(transformers, cfg["architectures"][0]).from_pretrained(d, dtype=torch.float32)
            f, outputs = hf_processor(cfg["model_type"], json.load(open(f"{d}/preprocessor_config.json")), True), hf_outputs
        m.eval()
        px = torch.stack([f(Image.fromarray(a)) for a in ims])
        out = {k: v for k, v in outputs(m, px).items() if v is not None}
        torch.backends.mkldnn.enabled = False
        alt = outputs(m, px)
        torch.backends.mkldnn.enabled = True
        noise = {k: float((alt[k] - v).abs().max() / v.abs().max()) for k, v in out.items()}
        t = []
        with torch.no_grad():
            for _ in range(8):
                s = time.perf_counter()
                m(px[:1])
                t.append(time.perf_counter() - s)
        out = {k: v.contiguous().clone() for k, v in out.items()}
        for i, a in enumerate(ims):
            out[f"rgb_{i}"], out[f"pixels_{i}"] = torch.from_numpy(a.copy()), px[i].clone()
        save_file(out, f"{d}/reference.safetensors", metadata={"noise": json.dumps(noise)})
        print(d, "noise", noise, f"torch {min(t) * 1e3:.1f} ms/image, median {sorted(t)[4] * 1e3:.1f}, {torch.get_num_threads()} threads")


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "fixtures":
        fixtures(args[0])
    elif mode == "real":
        at = args.index("--images")
        real(args[:at], args[at + 1:])
    else:
        sys.exit(__doc__)
