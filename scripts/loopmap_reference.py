#!/usr/bin/env python3
"""Reference fixtures for rlx-loopmap, from Meta's released LoopMap code.

Runs `loopmap` (https://github.com/facebookresearch/loopmap, installed into
`.venv-loopmap`, see the crate README) in float32 on the CPU and writes one
safetensors file of per-pass results, which `crates/rlx-loopmap/tests/parity.rs`
reads:

  images        (F, 3, H, W) in [0, 1]
  x0            the image encoding (F, T, C): camera, register and patch tokens
  z{k}          the latent state after pass k (F, T, C), k = 1 .. passes
  pose{k}       the camera head's (F, 9) pose encoding decoded at pass k
  depth{k}      the dense head's (F, H, W) depth decoded at pass k
  layer{i}      the cached aggregator layer i of pass 1 (F, T, 2C), for locating
                a mismatch
  signals       (passes - 1,) the stopping rule's latent change, pass 2 on
  stop_cutoff   a cutoff that fires inside the trajectory, and
  stop_step     the pass at which `LoopMap.forward` stops with it

Two modes:

  tiny OUT    a small random model built with the released modules (embed
              width 64, 4 aggregator layers), saved as OUT/model.safetensors +
              OUT/config.json, run on random frames: no download needed.
  real OUT    the released checkpoint (--model DIR with model.safetensors and
              config.json; gated, accept the FAIR license on the Hub first) on
              --image files, resized as `loopmap.load_images` does.

  .venv-loopmap/bin/python -I scripts/loopmap_reference.py tiny /tmp/loopmap-tiny
  .venv-loopmap/bin/python -I scripts/loopmap_reference.py real /tmp/loopmap-real \\
      --model weights/3d/loopmap --image a.jpg --image b.jpg --passes 6
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors.torch import save_file

from loopmap import LoopMap, load_images
from loopmap.models.adaptive_stopping import AdaptiveStoppingConfig

TINY_CONFIG = {
    "patch_size": 16,
    "embed_dim": 64,
    "depth": 4,
    "num_heads": 4,
    "mlp_ratio": 4.0,
    "num_register_tokens": 3,
    "register_attention_block_indices": [1],
    "cached_layer_indices": [0, 1, 2, 3],
}


def randomize(model: LoopMap, seed: int) -> None:
    """Replace the identity-like initialization with values that make every
    block, mask and the fusion's latent half matter."""
    gen = torch.Generator().manual_seed(seed)

    def randn(shape):
        return torch.randn(shape, generator=gen)

    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("gamma"):
                p.copy_(0.2 * randn(p.shape))
            elif p.ndim == 1 and "norm" in name and name.endswith("weight"):
                p.copy_(1.0 + 0.1 * randn(p.shape))
            elif p.ndim == 1:
                p.copy_(0.05 * randn(p.shape))
            else:
                fan_in = math.prod(p.shape[1:]) if p.ndim > 1 else 1
                if name in ("camera_token", "register_token") or "cls_token" in name or "storage_tokens" in name:
                    fan_in = 4
                p.copy_(randn(p.shape) / math.sqrt(fan_in))
        c = model.embed_dim
        w = model.token_fusion.weight
        w[:, :c] = torch.eye(c) + 0.1 * randn((c, c)) / math.sqrt(c)
        w[:, c:] = 0.5 * randn((c, c)) / math.sqrt(c)
        # Small final logits keep exp(depth) in range.
        model.dense_head.proj.weight.mul_(0.05)
        model.dense_head.proj.bias.zero_()
        # DINOv3's mask pattern: q and v keep their bias, k drops it.
        for name, buf in model.named_buffers():
            if name.endswith("bias_mask"):
                o = buf.numel()
                buf.fill_(1.0)
                buf[o // 3 : 2 * o // 3] = 0.0


def run(model: LoopMap, images: torch.Tensor, passes: int) -> dict[str, torch.Tensor]:
    """Every pass's latent state and decode, plus the stopping signals."""
    images = images.unsqueeze(0)  # (1, F, 3, H, W)
    out: dict[str, torch.Tensor] = {"images": images[0].contiguous()}
    with torch.no_grad():
        replay = model.initialize_latent_state(images)
        out["x0"] = replay.original_tokens[0].contiguous()
        latent = None
        signals = []
        for k in range(1, passes + 1):
            outputs, pts, new_latent = model.refine_latent_once(images, replay, latent)
            if latent is not None:
                change = (new_latent - latent).square().mean(-1).sqrt()[0]  # (F, T)
                signals.append(change[:, 0].mean() + change[:, pts:].mean())
            if k == 1:
                for i, layer in enumerate(outputs):
                    if layer is not None:
                        out[f"layer{i}"] = layer[0].contiguous()
            pose, depth = model.decode_refinement(images, outputs, pts)
            out[f"z{k}"] = new_latent[0].contiguous()
            out[f"pose{k}"] = pose[0].contiguous()
            out[f"depth{k}"] = depth[0].contiguous()
            latent = new_latent
        sig = torch.stack(signals)
        out["signals"] = sig
        # A cutoff between the smallest change and the one before it, so the
        # rule fires inside the trajectory; check the released loop agrees.
        order = torch.sort(sig).values
        cutoff = float((order[0] + order[1]) / 2) if len(order) > 1 else float(order[0]) * 1.5
        res = model(images, AdaptiveStoppingConfig(cutoff=cutoff, max_steps=passes))
        out["stop_cutoff"] = torch.tensor([cutoff])
        out["stop_step"] = torch.tensor([float(res.stop_steps[0])])
        k = res.stop_steps[0]
        torch.testing.assert_close(res.pose_enc[0], out[f"pose{k}"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tiny", "real"])
    ap.add_argument("out", help="output directory")
    ap.add_argument("--model", help="released checkpoint directory (real)")
    ap.add_argument("--image", action="append", default=[], help="frame (real)")
    ap.add_argument("--long-side", type=int, default=512)
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--frames", type=int, default=3, help="random frames (tiny)")
    ap.add_argument("--size", default="32x48", help="HxW of random frames (tiny)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(8)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.mode == "tiny":
        torch.manual_seed(args.seed)
        model = LoopMap(**TINY_CONFIG).eval()
        randomize(model, args.seed)
        save_file(
            {k: v.contiguous() for k, v in model.state_dict().items()},
            str(out / "model.safetensors"),
        )
        (out / "config.json").write_text(json.dumps(TINY_CONFIG, indent=2) + "\n")
        h, w = (int(s) for s in args.size.split("x"))
        gen = torch.Generator().manual_seed(args.seed + 1)
        images = torch.rand((args.frames, 3, h, w), generator=gen)
    else:
        if not args.model or not args.image:
            ap.error("real needs --model and at least one --image")
        model = LoopMap.from_pretrained(args.model, device="cpu").eval()
        images = load_images(args.image, long_side=args.long_side)

    fixture = run(model, images, args.passes)
    save_file(fixture, str(out / "fixture.safetensors"))
    print(
        f"wrote {out}/fixture.safetensors: {images.shape[0]} frames "
        f"{tuple(images.shape[-2:])}, {args.passes} passes, "
        f"signals {[round(float(s), 4) for s in fixture['signals']]}, "
        f"stop at {int(fixture['stop_step'])}"
    )


if __name__ == "__main__":
    main()
