#!/usr/bin/env python3
"""Range-fetch the first N layers of the released Inkling-2-Mini safetensors
(with the embedding, final norm, LM head and the attention-residual queries
they use) into a self-contained N-layer, unlooped checkpoint:

    python3 -I inkling2_fetch_prefix.py OUT [--layers 6]
    python3 -I inkling2_fetch_prefix.py OUT --vision    # + the vision tower, 0.64 GB

N = 6 is one whole attention-residual block, five sliding-window layers and the
first full-attention layer (5); 5.62 GB. Tensors are copied byte for byte (BF16,
ModelOpt NVFP4 experts and their scales). The config is the released one with
`num_hidden_layers = N`, no loop and `local_layer_ids` cut to the prefix — a
real-weights network for parity runs, not a usable language model.
`--vision` adds the whole vision tower and projector (`model.visual.*`) as
OUT/vision.safetensors, leaving the text files alone.
Resumable: tensors already written to OUT/parts are kept.
"""

import argparse
import json
import os
import re
import struct
import sys
import urllib.request

H = "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main"
SHARD = f"{H}/model-00001-of-00001.safetensors"


def rng(url, a, b):
    rq = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
    with urllib.request.urlopen(rq) as r:
        return r.read()


def wanted(name, n):
    if not name.startswith("model.llm."):
        return False  # the vision tower and the MTP drafter are not needed
    m = re.search(r"\.layers\.(\d+)\.", name)
    if m:
        return int(m.group(1)) < n
    m = re.search(r"attn_queries\.(\d+)$", name)
    if m:
        return int(m.group(1)) < n - 1  # layer l reads attn_queries.{l-1}
    m = re.search(r"mlp_queries\.(\d+)$", name)
    if m:
        return int(m.group(1)) < n
    return "middle_cycle" not in name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--vision", action="store_true", help="fetch only the vision tower")
    a = ap.parse_args()
    n = a.layers
    parts = os.path.join(a.out, "parts")
    os.makedirs(parts, exist_ok=True)

    hn = struct.unpack("<Q", rng(SHARD, 0, 7))[0]
    hdr = json.loads(rng(SHARD, 8, 8 + hn - 1))
    base = 8 + hn
    if a.vision:
        names = sorted(k for k in hdr if k.startswith("model.visual."))
    else:
        names = sorted(k for k in hdr if k != "__metadata__" and wanted(k, n))
    total = sum(hdr[k]["data_offsets"][1] - hdr[k]["data_offsets"][0] for k in names)
    print(f"{len(names)} tensors, {total / 1e9:.2f} GB", flush=True)
    done = 0
    for k in names:
        lo, hi = hdr[k]["data_offsets"]
        path = os.path.join(parts, k)
        if not (os.path.exists(path) and os.path.getsize(path) == hi - lo):
            tmp = path + ".tmp"
            with open(tmp, "wb") as f:
                step = 256 << 20
                for s in range(lo, hi, step):
                    f.write(rng(SHARD, base + s, base + min(hi, s + step) - 1))
            os.replace(tmp, path)
        done += hi - lo
        print(f"{done / 1e9:6.2f} / {total / 1e9:.2f} GB  {k}", flush=True)

    # One safetensors file, tensors in the order fetched.
    meta, off = {}, 0
    for k in names:
        size = hdr[k]["data_offsets"][1] - hdr[k]["data_offsets"][0]
        meta[k] = {"dtype": hdr[k]["dtype"], "shape": hdr[k]["shape"], "data_offsets": [off, off + size]}
        off += size
    head = json.dumps(meta, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)
    target = "vision.safetensors" if a.vision else "model.safetensors"
    with open(os.path.join(a.out, target), "wb") as f:
        f.write(struct.pack("<Q", len(head)))
        f.write(head)
        for k in names:
            with open(os.path.join(parts, k), "rb") as p:
                while chunk := p.read(64 << 20):
                    f.write(chunk)

    if a.vision:
        print(f"wrote {a.out}/{target} ({off / 1e9:.2f} GB); remove {parts} to reclaim space")
        return
    cfg = json.loads(urllib.request.urlopen(f"{H}/config.json").read())
    t = cfg["text_config"]
    t["num_hidden_layers"] = n
    t["loop_config"] = None
    t["local_layer_ids"] = [l for l in t["local_layer_ids"] if l < n]
    cfg.pop("mtp_config", None)
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        with open(os.path.join(a.out, name), "wb") as f:
            f.write(urllib.request.urlopen(f"{H}/{name}").read())
    print(f"wrote {a.out}/model.safetensors ({off / 1e9:.2f} GB) + config.json; remove {parts} to reclaim space")


if __name__ == "__main__":
    sys.exit(main())
