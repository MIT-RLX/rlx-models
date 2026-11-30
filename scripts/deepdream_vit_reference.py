#!/usr/bin/env python3
"""Reference fixtures for rlx-deepdream's vision-transformer backbones.

For every family rlx-deepdream reads (DINOv2, DINOv2 with registers, DINOv3
ViT plain and gated, SigLIP, CLIP vision, ViT) this builds a tiny
random-initialized Hugging Face model, saves it with `save_pretrained`
(model.safetensors + config.json — the layout rlx-deepdream loads), and
records the objective `sum(weight * mean(block_out[:, prefix:, channel?]**2))`
and its gradient with respect to the pixels `x` in [0, 1] — in float64 (the
reference), with torch's own float32 distance from it alongside.

The image is 40x52 against a 32x32 training size (patch 4), so the patch grid
is 10x13 and learned position embeddings go through
`interpolate_pos_encoding`'s bicubic resize, DINOv3 through RoPE at a new
grid. Pixels are normalized with each family's default image processor
statistics, which is what rlx-deepdream uses without a
preprocessor_config.json.

With `--real DIR` it instead records the same objectives for a downloaded
checkpoint directory (Hugging Face layout), at 112x224 (a multiple of both
patch sizes, 14 and 16: HF drops a partial patch where rlx-deepdream pads).

  .venv-trocr/bin/python scripts/deepdream_vit_reference.py --out /tmp/dd-vit
  .venv-trocr/bin/python scripts/deepdream_vit_reference.py --out /tmp/dd-real \\
      --real weights/vision/dinov2-small
"""

import argparse
import json
import math
from pathlib import Path

import torch
import transformers as T

IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
HALF = ([0.5] * 3, [0.5] * 3)
CLIP = ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])

TINY = dict(
    hidden_size=32,
    num_hidden_layers=3,
    num_attention_heads=2,
    intermediate_size=64,
    patch_size=4,
    image_size=32,
    initializer_range=0.2,
)


def families():
    return {
        "dinov2": (T.Dinov2Model(T.Dinov2Config(**TINY)), IMAGENET, 1),
        "dinov2_reg": (
            T.Dinov2WithRegistersModel(T.Dinov2WithRegistersConfig(**TINY, num_register_tokens=2)),
            IMAGENET,
            3,
        ),
        "dinov3": (T.DINOv3ViTModel(T.DINOv3ViTConfig(**TINY, num_register_tokens=2)), IMAGENET, 3),
        "dinov3_gated": (
            T.DINOv3ViTModel(
                T.DINOv3ViTConfig(**TINY, num_register_tokens=1, use_gated_mlp=True, hidden_act="silu")
            ),
            IMAGENET,
            2,
        ),
        "siglip": (T.SiglipVisionModel(T.SiglipVisionConfig(**TINY)), HALF, 0),
        "clip": (T.CLIPVisionModel(T.CLIPVisionConfig(**TINY)), CLIP, 1),
        "vit": (T.ViTModel(T.ViTConfig(**TINY), add_pooling_layer=False), HALF, 1),
    }


def blocks(model):
    for path in ["encoder.layer", "layer", "vision_model.encoder.layers", "encoder.layers"]:
        m = model
        try:
            for p in path.split("."):
                m = getattr(m, p)
            return m
        except AttributeError:
            continue
    raise SystemExit(f"no block list in {type(model).__name__}")


def forward_kwargs(model):
    name = type(model).__name__
    if name.startswith(("Siglip", "CLIP", "ViT")):
        return {"interpolate_pos_encoding": True}
    return {}


def test_image(h, w):
    ys = torch.arange(h, dtype=torch.float64)[:, None]
    xs = torch.arange(w, dtype=torch.float64)[None, :]
    out = torch.stack(
        [0.5 + 0.35 * torch.sin(0.21 * (c + 1) * xs + 0.17 * ys + c) * torch.cos(0.13 * ys - 0.09 * xs) for c in range(3)]
    )
    return out.clamp(0, 1).float()


def parse(spec):
    out = []
    for part in spec.split(","):
        weight = 1.0
        if "*" in part:
            part, w = part.split("*")
            weight = float(w)
        channel = None
        if ":" in part:
            part, c = part.split(":")
            channel = int(c)
        out.append((int(part.removeprefix("block")), channel, weight))
    return out


def record(model, stats, prefix, specs, h, w):
    """Objective + gradient in float64 (the reference) and float32 (how far
    an f32 implementation can be expected to land from it: DINOv3's large
    activations make its f32 gradient differ from f64 by ~5e-4 in cosine
    in torch itself)."""
    model.eval()
    acts = {}
    for i, blk in enumerate(blocks(model)):
        blk.register_forward_hook(lambda _m, _i, o, i=i: acts.__setitem__(i, o[0] if isinstance(o, tuple) else o))
    image = test_image(h, w)

    def run(dtype, spec):
        model.to(dtype)
        mean = torch.tensor(stats[0], dtype=dtype)[:, None, None]
        std = torch.tensor(stats[1], dtype=dtype)[:, None, None]
        x = image.to(dtype).detach().clone().requires_grad_(True)
        acts.clear()
        model(pixel_values=((x - mean) / std)[None], **forward_kwargs(model))
        loss = 0.0
        for layer, channel, weight in parse(spec):
            a = acts[layer][:, prefix:]
            if channel is not None:
                a = a[..., channel : channel + 1]
            loss = loss + weight * (a * a).mean()
        loss.backward()
        assert torch.isfinite(x.grad).all()
        return loss.item(), x.grad.double().flatten()

    cases = []
    for spec in specs:
        loss, g64 = run(torch.float64, spec)
        _, g32 = run(torch.float32, spec)
        cos32 = (g32 @ g64 / (g32.norm() * g64.norm())).item()
        cases.append(
            {
                "objectives": spec,
                "loss": loss,
                "grad": g64.tolist(),
                "torch_f32_cosine": cos32,
                "torch_f32_max_diff": (g32 - g64).abs().max().item(),
            }
        )
    model.to(torch.float32)
    return {"height": h, "width": w, "image": image.flatten().tolist(), "cases": cases}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--real", help="a downloaded HF checkpoint directory instead of the tiny models")
    ap.add_argument("--specs", help="objectives for --real, ';'-separated (default: three per depth)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    report = {"torch": torch.__version__, "transformers": T.__version__, "models": {}}

    if args.real:
        model_type = json.loads((Path(args.real) / "config.json").read_text()).get("model_type")
        # Image-text checkpoints: load just the vision tower (no text model).
        vision_only = {"siglip": T.SiglipVisionModel, "clip": T.CLIPVisionModel}
        model = vision_only.get(model_type, T.AutoModel).from_pretrained(args.real)
        pre = json.loads((Path(args.real) / "preprocessor_config.json").read_text())
        stats = (pre["image_mean"], pre["image_std"])
        cfg = model.config
        prefix = 0 if "siglip" in type(model).__name__.lower() else 1 + getattr(cfg, "num_register_tokens", 0)
        depth = cfg.num_hidden_layers
        specs = (
            args.specs.split(";")
            if args.specs
            else [f"block{depth // 2}", f"block{depth - 2}:7", f"block1*0.5,block{2 * depth // 3}"]
        )
        report["models"]["real"] = {"dir": str(Path(args.real).resolve()), **record(model, stats, prefix, specs, 112, 224)}
    else:
        for name, (model, stats, prefix) in families().items():
            d = out / name
            model.save_pretrained(d, safe_serialization=True)
            specs = ["block1", "block2:5", "block0*0.5,block2"]
            report["models"][name] = {"dir": str(d.resolve()), **record(model, stats, prefix, specs, 40, 52)}
            print(f"{name}: losses {[round(c['loss'], 6) for c in report['models'][name]['cases']]}")

    (out / "reference.json").write_text(json.dumps(report))
    print(f"wrote {out / 'reference.json'}")


if __name__ == "__main__":
    main()
