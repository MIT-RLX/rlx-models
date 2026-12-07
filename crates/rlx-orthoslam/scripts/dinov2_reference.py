"""Dump the DINOv2 ViT-L/14 value facet (block 18, 448 px) for RLX parity tests.

usage: python dinov2_reference.py DINOV2_PTH DINOV2_SRC OUT_DIR

Mirrors OrthoSLAM's `retrieval.index.ValueExtractor` (fp32, CPU); DINOV2_SRC is
a checkout of facebookresearch/dinov2 loaded with torch.hub source="local".
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

weights, src, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
torch.set_grad_enabled(False)
layer, side = 18, 448
model = torch.hub.load(src, "dinov2_vitl14", source="local", pretrained=False)
model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
model.blocks = torch.nn.ModuleList(list(model.blocks)[: layer + 1])
model.eval()
value = {}
model.blocks[layer].attn.qkv.register_forward_hook(
    lambda m, i, o: value.__setitem__("v", o.reshape(o.shape[0], o.shape[1], 3, -1)[:, :, 2])
)
rng = np.random.default_rng(3)
img = (rng.random((2, side, side, 3)) * 255).astype(np.uint8)
yy, xx = np.mgrid[0:side, 0:side]
img[0, ..., 0] = (np.sin(xx * 0.05) * 120 + 128).astype(np.uint8)
img[1, ..., 1] = (np.cos(yy * 0.03 + xx * 0.02) * 120 + 128).astype(np.uint8)
img.tofile(out / "tiles.u8")
x = torch.from_numpy(img).permute(0, 3, 1, 2).float() / 255
mean = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
std = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
model.forward_features((x - mean) / std)
v = F.normalize(value["v"][:, 1:].float(), dim=-1)
v.numpy().astype("<f4").tofile(out / "values.f32")
(out / "meta.json").write_text(json.dumps({"tiles": list(img.shape), "values": list(v.shape)}))
print(v.shape)
