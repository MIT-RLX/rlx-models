#!/usr/bin/env python3
"""Download only the vision tensors of a Hugging Face checkpoint.

Reads the safetensors header with one HTTP range request, keeps the tensors
an image backbone uses (drops `text_model.*`, heads, poolers, classifiers),
fetches just their byte ranges, and writes a compact `model.safetensors`
next to `config.json` and `preprocessor_config.json`. SigLIP 2 base:
354 MB instead of 1.4 GB.

  python3 scripts/fetch_vision_tower.py google/siglip2-base-patch16-224 \\
      weights/vision/siglip2-base-patch16-224
"""

import json
import struct
import sys
import urllib.request
from pathlib import Path

DROP = ("text_model.", "logit_", "vision_model.head.", "vision_model.post_layernorm",
        "classifier.", "pooler.", "visual_projection", "text_projection", "head.")


def url(repo, f):
    return f"https://huggingface.co/{repo}/resolve/main/{f}"


def get(u, start=None, end=None):
    req = urllib.request.Request(u)
    if start is not None:
        req.add_header("Range", f"bytes={start}-{end}")
    with urllib.request.urlopen(req) as r:
        return r.read()


def main():
    repo, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for f in ["config.json", "preprocessor_config.json"]:
        try:
            (out / f).write_bytes(get(url(repo, f)))
        except Exception as e:  # noqa: BLE001 — optional files
            print(f"  ({f}: {e})")
    u = url(repo, "model.safetensors")
    n = struct.unpack("<Q", get(u, 0, 7))[0]
    header = json.loads(get(u, 8, 8 + n - 1))
    header.pop("__metadata__", None)
    keep = sorted((k for k in header if not k.startswith(DROP)), key=lambda k: header[k]["data_offsets"][0])
    total = sum(header[k]["data_offsets"][1] - header[k]["data_offsets"][0] for k in keep)
    print(f"{repo}: {len(keep)}/{len(header)} tensors, {total / 2**20:.0f} MB")

    new_header, blobs, off = {}, [], 0
    # Merge neighbouring tensors into one request where they are contiguous.
    i = 0
    while i < len(keep):
        j = i
        a = header[keep[i]]["data_offsets"][0]
        b = header[keep[i]]["data_offsets"][1]
        while j + 1 < len(keep) and header[keep[j + 1]]["data_offsets"][0] == b:
            j += 1
            b = header[keep[j]]["data_offsets"][1]
        data = get(u, 8 + n + a, 8 + n + b - 1)
        for k in keep[i : j + 1]:
            s, e = header[k]["data_offsets"]
            blobs.append(data[s - a : e - a])
            new_header[k] = {"dtype": header[k]["dtype"], "shape": header[k]["shape"], "data_offsets": [off, off + e - s]}
            off += e - s
        i = j + 1
    h = json.dumps(new_header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(out / "model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for blob in blobs:
            f.write(blob)
    print(f"wrote {out / 'model.safetensors'}")


if __name__ == "__main__":
    main()
