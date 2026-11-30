#!/usr/bin/env python3
"""Reference fixtures for rlx-deepdream, from torchvision's own GoogLeNet.

Builds `torchvision.models.googlenet(transform_input=True)` in eval mode,
loads the released state dict, and for a deterministic test image `x` in
[0, 1] writes, per objective, the loss `sum(weight * mean(act**2))` and its
gradient with respect to `x` — the two numbers rlx-deepdream's backward graph
produces. `crates/rlx-deepdream/tests/parity.rs` reads the JSON.

The image enters torchvision ImageNet-normalized, as the model expects; with
`transform_input=True` that is the same network as rlx's `2x - 1` on `x`.

Each case carries two gradients: `grad` from stock torchvision, and
`grad_folded` from the same network with every BatchNorm folded into its
convolution (`fuse_conv_bn_eval`), which is how rlx-deepdream builds it. They
differ only where the fold's rounding flips a near-tied max-pool window (top
two inputs within ~1e-7 relative); rlx matches the folded one to ~1e-8.

Needs torch + torchvision (any recent pair; `.venv-depthpro2` has them):

  python scripts/deepdream_reference.py \
      --weights weights/vision/googlenet/googlenet-1378be20.pth \
      --out /tmp/deepdream-ref.json
"""

import argparse
import copy
import json

import torch
import torchvision
from torch.nn.utils.fusion import fuse_conv_bn_eval
from torchvision.models.googlenet import BasicConv2d

CASES = [
    "conv1",
    "conv2",
    "conv3",
    "inception3a",
    "inception4c",
    "inception4d:97",
    "inception3b:12,inception5b*0.5",
]


def test_image(h, w):
    # Smooth, every channel distinct, no flat regions (flat regions make
    # max-pool ties, which pick an arbitrary winner in each framework).
    out = torch.empty(3, h, w, dtype=torch.float64)
    ys = torch.arange(h, dtype=torch.float64)[:, None]
    xs = torch.arange(w, dtype=torch.float64)[None, :]
    for c in range(3):
        out[c] = 0.5 + 0.35 * torch.sin(0.07 * (c + 1) * xs + 0.11 * ys + c) * torch.cos(
            0.05 * ys - 0.03 * (c + 2) * xs
        ) + 0.002 * ((ys * 31 + xs * 17 + c * 7) % 13)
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
        out.append((part, channel, weight))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--height", type=int, default=150)
    ap.add_argument("--width", type=int, default=211)
    ap.add_argument(
        "--float64",
        action="store_true",
        help="run torch in float64 (compare with RLX_NUMBER_FORMAT=f64 on CPU)",
    )
    args = ap.parse_args()

    torch.manual_seed(0)
    net = torchvision.models.googlenet(
        weights=None, aux_logits=False, transform_input=True, init_weights=False
    )
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    missing, unexpected = net.load_state_dict(state, strict=False)
    assert not missing, missing
    assert all(k.startswith("aux") for k in unexpected), unexpected
    net.eval()
    dtype = torch.float64 if args.float64 else torch.float32
    net = net.to(dtype)
    folded = copy.deepcopy(net)
    for m in folded.modules():
        if isinstance(m, BasicConv2d):
            m.conv = fuse_conv_bn_eval(m.conv, m.bn)
            m.bn = torch.nn.Identity()

    acts = {}
    for model in (net, folded):
        for name in ["conv1", "conv2", "conv3"] + [
            f"inception{b}" for b in ["3a", "3b", "4a", "4b", "4c", "4d", "4e", "5a", "5b"]
        ]:
            getattr(model, name).register_forward_hook(
                lambda _m, _i, o, name=name: acts.__setitem__(name, o)
            )

    mean = torch.tensor([0.485, 0.456, 0.406], dtype=dtype)[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], dtype=dtype)[:, None, None]
    image = test_image(args.height, args.width)
    def objective_and_grad(model, spec):
        # A fresh leaf per case: `.to` is a no-op at float32 and would
        # otherwise accumulate every case into one `.grad`.
        x = image.to(dtype).detach().clone().requires_grad_(True)
        acts.clear()
        model(((x - mean) / std)[None])
        loss = 0.0
        for layer, channel, weight in parse(spec):
            a = acts[layer]
            if channel is not None:
                a = a[:, channel : channel + 1]
            loss = loss + weight * (a * a).mean()
        loss.backward()
        assert torch.isfinite(x.grad).all()
        return loss.item(), x.grad

    cases = []
    for spec in CASES:
        loss, g = objective_and_grad(net, spec)
        _, g_folded = objective_and_grad(folded, spec)
        cases.append(
            {
                "objectives": spec,
                "loss": loss,
                "grad": g.flatten().tolist(),
                "grad_folded": g_folded.flatten().tolist(),
            }
        )
        diff = (g - g_folded).abs().max().item()
        print(f"{spec}: loss {loss:.6e}, mean|g| {g.abs().mean().item():.3e}, stock vs folded {diff:.1e}")

    with open(args.out, "w") as f:
        json.dump(
            {
                "torch": torch.__version__,
                "torchvision": torchvision.__version__,
                "dtype": str(dtype),
                "height": args.height,
                "width": args.width,
                "image": image.flatten().tolist(),
                "cases": cases,
            },
            f,
        )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
