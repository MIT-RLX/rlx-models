#!/usr/bin/env python3
"""Reference fixtures for rlx-depth-pro2, from Apple's own Depth Pro 2 code.

Runs `depth_pro_2` (https://github.com/apple-aiml-research/ml-depth-pro-2) in
float32 on the CPU and writes one safetensors file per case, which
`crates/rlx-depth-pro2/tests/parity.rs` reads:

  image          normalized frames (T, 3, H, W), as `to_normalized_tensor` makes them
  inverse_depth  `predict_inverse_depth` (T, H, W)
  tap{i}         the encoder's tapped patch tokens (T, N, C), for locating a mismatch
  fov_image      the same frames for the focal estimator (one frame), plus
  fov_deg        its (T, 2) horizontal / vertical field of view in degrees

Needs torch + timm 1.0.x (`.venv-depthpro2`, see the crate README) and a
checkout of the reference repo:

  python scripts/depth_pro2_reference.py --repo /path/to/ml-depth-pro-2 \
      --model weights/depth/depthpro2-s --fov weights/depth/depthpro2-focal \
      --image photo.jpg --out /tmp/depthpro2-s
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="ml-depth-pro-2 checkout")
    ap.add_argument("--model", required=True, help="DepthPro2-{S,B,L,H} dir")
    ap.add_argument("--fov", required=True, help="DepthPro2-focal dir")
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True, help="output directory")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.repo) / "src"))
    from depth_pro_2.model import DepthPro2, to_normalized_tensor
    from depth_pro_2.network.fov import FOVEstimator

    torch.manual_seed(0)
    torch.set_num_threads(8)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((Path(args.model) / "config.json").read_text())
    cfg.pop("fov", None)
    model = DepthPro2(**cfg, fov=False, precision=torch.float32)
    model.load_state_dict(load_file(str(Path(args.model) / "model.safetensors")), strict=True)
    model.eval()
    fov = FOVEstimator(torch.float32)
    fov.load_state_dict(load_file(str(Path(args.fov) / "model.safetensors")), strict=True)
    fov.eval()

    rgb = np.array(Image.open(args.image).convert("RGB"))
    cpu = torch.device("cpu")

    def frame(h: int, w: int, y0: int, x0: int) -> torch.Tensor:
        crop = Image.fromarray(rgb[y0:, x0:]).resize((w, h), Image.BICUBIC)
        return to_normalized_tensor(np.array(crop), cpu)

    # `encode` is a method rather than `forward`, so wrap it to record the taps.
    taps: dict[str, torch.Tensor] = {}
    encode = model.encoder.encode

    def encode_and_record(x, cache=None):
        features, grid = encode(x, cache)
        for i, f in enumerate(features):
            taps[f"tap{i}"] = f.float().contiguous()
        return features, grid

    model.encoder.encode = encode_and_record

    # Heights / widths not multiples of 32 exercise the replicate padding,
    # and a non-square grid the "max" RoPE coordinate normalization.
    cases = {
        "single": [frame(250, 330, 0, 0)],
        "clip2": [frame(250, 330, 0, 0), frame(250, 330, 9, 13)],
    }
    with torch.no_grad():
        for name, frames in cases.items():
            x = torch.stack(frames)
            inv = model.predict_inverse_depth(x)
            tensors = {"image": x.contiguous(), "inverse_depth": inv.float().contiguous()}
            tensors.update(taps)
            save_file(tensors, str(out / f"{name}.safetensors"))
            print(name, tuple(x.shape), "inverse_depth", tuple(inv.shape),
                  f"mean {inv.mean().item():.6g}")

        # Focal estimator: one ordinary frame, one wider than 16:9 (the crop
        # path), and a 3-frame clip (the lower median).
        fov_cases = {
            "fov_plain": torch.stack([frame(250, 330, 0, 0)]),
            "fov_wide": torch.stack([frame(200, 420, 0, 0)]),
            "fov_clip3": torch.stack(
                [frame(250, 330, 0, 0), frame(250, 330, 9, 13), frame(250, 330, 20, 4)]
            ),
        }
        for name, x in fov_cases.items():
            deg = fov(x)
            f_px = fov.focal_length_px(x)
            save_file(
                {
                    "image": x.contiguous(),
                    "fov_deg": deg.float().contiguous(),
                    "focal_px": f_px.reshape(1).float().contiguous(),
                },
                str(out / f"{name}.safetensors"),
            )
            print(name, tuple(x.shape), "fov_deg", deg.tolist(), "f_px", f_px.item())

        # Video: a 7-frame pan at 120×150 (padded to 128×160).
        model.fov = fov
        video = [frame(120, 150, 3 * i, 5 * i) for i in range(7)]

        def run_video(predictions) -> dict[str, torch.Tensor]:
            preds = list(predictions)
            assert len(preds) == len(video), (len(preds), len(video))
            return {
                "image": torch.stack(video).contiguous(),
                "inverse_depth": torch.stack([p["inverse_depth"] for p in preds]).float(),
                "depth": torch.stack([p["depth"] for p in preds]).float(),
                "focal_px": torch.stack(
                    [torch.as_tensor(p["focallength_px"]).reshape(()) for p in preds]
                ).float(),
            }

        def live(window: int, overlap: int, mode: str):
            # `stream` with no focal length: the running median, as a live feed has it.
            stream = model.stream(window, overlap, None, mode=mode)
            for f in video:
                yield from stream.step(f)
            yield from stream.flush()

        video_cases = {
            # Overlapping clips: cross-fade, last clip pulled back to a full window.
            "video_buffered": lambda: model.infer_video(iter(video), 4, 1, mode="buffered"),
            # Two-frame overlap: a ramp of 2/3, 1/3 across each seam.
            "video_buffered_overlap2": lambda: model.infer_video(
                iter(video), 4, 2, mode="buffered"
            ),
            # No overlap: the last clip is short (7 = 3 + 3 + 1).
            "video_buffered_nooverlap": lambda: model.infer_video(
                iter(video), 3, 0, mode="buffered"
            ),
            # One frame at a time against the key-value cache (warms up over 2 frames).
            "video_unbuffered": lambda: model.infer_video(iter(video), 3, 0, mode="unbuffered"),
            "video_live_buffered": lambda: live(3, 1, "buffered"),
            "video_live_unbuffered": lambda: live(3, 0, "unbuffered"),
        }
        for name, run in video_cases.items():
            tensors = {k: v.contiguous() for k, v in run_video(run()).items()}
            save_file(tensors, str(out / f"{name}.safetensors"))
            print(name, "focal", [round(v, 3) for v in tensors["focal_px"].tolist()],
                  "inverse_depth mean", f"{tensors['inverse_depth'].mean().item():.6g}")


if __name__ == "__main__":
    main()
