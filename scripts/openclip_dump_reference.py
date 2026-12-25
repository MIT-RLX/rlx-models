#!/usr/bin/env python3
"""Reference dump for rlx-openclip parity: transformers' CLIPVisionModelWithProjection
on the OpenCLIP ViT-H/14 image encoder (h94/IP-Adapter, models/image_encoder), float32.

    pip install torch transformers safetensors pillow numpy
    hf download h94/IP-Adapter --include 'models/image_encoder/*' --local-dir /tmp/ip
    RLX_OPENCLIP_MODEL=/tmp/ip/models/image_encoder RLX_OPENCLIP_FIXTURE=/tmp/openclip_fixture \
        python3 scripts/openclip_dump_reference.py photo1.jpg photo2.jpg

Writes reference.safetensors: per image `rgb_<i>` (decoded, [h, w, 3] u8) and
`pixels_<i>` (the processor's [3, 224, 224]), then `hidden_<l>` [n, 257, 1280] and
`image_embeds` [n, 1024]. Every image also appears as two odd-sized crops, which
tell truncating from rounding resize arithmetic.
"""
import os
import sys

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import CLIPVisionModelWithProjection

try:
    from transformers import CLIPImageProcessorPil as CLIPImageProcessor
except ImportError:
    from transformers import CLIPImageProcessor

LAYERS = (0, 8, 11, 16, 24, 32)

ims = []
for f in sys.argv[1:]:
    a = np.asarray(Image.open(f).convert("RGB"))
    h, w = a.shape[:2]
    ims += [a, a[: h * 3 // 5 | 1, : w - 6], a[: h - 9, : w * 5 // 8 | 1]]
px = CLIPImageProcessor()(images=[Image.fromarray(a) for a in ims], return_tensors="pt")["pixel_values"]
enc = CLIPVisionModelWithProjection.from_pretrained(os.environ["RLX_OPENCLIP_MODEL"], dtype=torch.float32).eval()
with torch.no_grad():
    o = enc(px, output_hidden_states=True)
out = {f"hidden_{l}": o.hidden_states[l].contiguous() for l in LAYERS} | {"image_embeds": o.image_embeds}
for i, a in enumerate(ims):
    out[f"rgb_{i}"], out[f"pixels_{i}"] = torch.from_numpy(a.copy()), px[i].clone()
d = os.environ["RLX_OPENCLIP_FIXTURE"]
os.makedirs(d, exist_ok=True)
save_file(out, os.path.join(d, "reference.safetensors"))
print({k: list(v.shape) for k, v in out.items()})
