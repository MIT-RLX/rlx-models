#!/usr/bin/env python3
"""Parts of the released Muse checkpoints by HTTP range, for `rlx-muse` tests.

    python3 -I scripts/muse_fetch.py headers REPO OUT [NAME_PART]
    python3 -I scripts/muse_fetch.py prefix REPO OUT [LAYERS] [VOCAB]
    python3 -I scripts/muse_fetch.py gguf-prefix REPO FILE OUT.gguf [LAYERS] [VOCAB]

`headers`: every .safetensors / .gguf (of those containing NAME_PART) with its
real header and a hole where the weights are. The files have their full length
but take no disk space, so the loader can check names, shapes and formats.

`prefix`: an HF directory with the first LAYERS (4) text layers and the first
VOCAB (4096) rows of the embedding and the output matrix, real values, in the
release's own storage format (about 1.1 GB for Muse-Glimmer-1.5-30B-INT4).
`gguf-prefix`: the same cut of a text GGUF.
"""

import json
import os
import re
import struct
import sys
import urllib.request

HUB = "https://huggingface.co"


def get(repo, name, a=None, n=None):
    h = {"User-Agent": "python-urllib"}
    if a is not None:
        h["Range"] = f"bytes={a}-{a + n - 1}"
    r = urllib.request.Request(f"{HUB}/{repo}/resolve/main/{name}", headers=h)
    with urllib.request.urlopen(r, timeout=300) as f:
        b = f.read()
    if n is not None and len(b) != n:
        raise SystemExit(f"{name}: {len(b)} of {n} bytes")
    return b


def listing(repo):
    with urllib.request.urlopen(f"{HUB}/api/models/{repo}?blobs=true", timeout=60) as f:
        return {s["rfilename"]: s.get("size") for s in json.load(f)["siblings"]}


def safe_header(repo, name):
    n = struct.unpack("<Q", get(repo, name, 0, 8))[0]
    raw = get(repo, name, 0, 8 + n)
    return raw, json.loads(raw[8:])


def small_files(repo, files, out):
    for f in files:
        base = os.path.basename(f)
        if f == base and re.fullmatch(r"[\w.-]+\.(json|jinja)", f) and "index" not in f:
            open(os.path.join(out, base), "wb").write(get(repo, f))


def headers(repo, out, part=""):
    os.makedirs(out, exist_ok=True)
    files = listing(repo)
    small_files(repo, files, out)
    for f, size in sorted(files.items()):
        if not f.endswith((".safetensors", ".gguf")) or part not in f:
            continue
        # Vocabulary and merges put a text GGUF's header at ~13 MB.
        raw = safe_header(repo, f)[0] if f.endswith("s") else get(repo, f, 0, min(size, 24 << 20))
        with open(os.path.join(out, os.path.basename(f)), "wb") as w:
            w.write(raw)
            w.truncate(size)
        print(f, size)


def prefix(repo, out, layers="4", vocab="4096"):
    layers, vocab = int(layers), int(vocab)
    os.makedirs(out, exist_ok=True)
    files = listing(repo)
    small_files(repo, files, out)
    head, blobs, at = {}, [], 0
    for f in sorted(x for x in files if x.endswith(".safetensors")):
        raw, h = safe_header(repo, f)
        for name, t in h.items():
            if name == "__metadata__":
                continue
            m = re.search(r"language_model\.layers\.(\d+)\.", name)
            top = re.search(r"(embed_tokens|lm_head|language_model\.norm)\.", name)
            if not (m and int(m[1]) < layers) and not top:
                continue
            a, b = t["data_offsets"]
            shape = list(t["shape"])
            if top and len(shape) == 2 and shape[0] > vocab:
                b = a + (b - a) // shape[0] * vocab
                shape[0] = vocab
            blobs.append(get(repo, f, len(raw) + a, b - a))
            head[name] = {"dtype": t["dtype"], "shape": shape, "data_offsets": [at, at + b - a]}
            at += b - a
            print(name, t["dtype"], shape, flush=True)
    path = os.path.join(out, "config.json")
    c = json.load(open(path))
    t = c["text_config"]
    t["num_hidden_layers"], t["vocab_size"] = layers, vocab
    for k in ("layer_types", "layer_rope_theta", "mlp_layer_types"):
        if t.get(k):
            t[k] = t[k][:layers]
    json.dump(c, open(path, "w"), indent=1)
    raw = json.dumps(head).encode()
    raw += b" " * (-len(raw) % 8)
    with open(os.path.join(out, "model.safetensors"), "wb") as w:
        w.write(struct.pack("<Q", len(raw)) + raw)
        for b in blobs:
            w.write(b)


class Gguf:
    """A GGUF header: `kv` maps a key to (type, value), arrays to (9, (et, list))."""

    SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    # (values, bytes) per block of the types in Meta's files.
    BLOCK = {0: (1, 4), 12: (256, 144), 13: (256, 176), 14: (256, 210), 30: (1, 2)}

    def __init__(self, raw):
        self.raw, self.at = raw, 4
        self.version, nt, nk = self.num("I"), self.num("Q"), self.num("Q")
        self.kv = {}
        for _ in range(nk):
            k = self.text()
            t = self.num("I")
            self.kv[k] = (t, self.value(t))
        self.tensors = []
        for _ in range(nt):
            n = self.text()
            dims = [self.num("Q") for _ in range(self.num("I"))]
            self.tensors.append((n, dims, self.num("I"), self.num("Q")))
        self.base = -(-self.at // 32) * 32

    def num(self, f):
        v = struct.unpack_from("<" + f, self.raw, self.at)[0]
        self.at += struct.calcsize("<" + f)
        return v

    def text(self):
        n = self.num("Q")
        self.at += n
        return self.raw[self.at - n : self.at]

    def value(self, t):
        if t == 8:
            return self.text()
        if t == 9:
            et, n = self.num("I"), self.num("Q")
            return et, [self.value(et) for _ in range(n)]
        return self.num(self.SCALAR[t])

    @classmethod
    def pack(cls, t, v):
        if t == 8:
            return struct.pack("<Q", len(v)) + v
        if t == 9:
            return struct.pack("<IQ", v[0], len(v[1])) + b"".join(cls.pack(v[0], x) for x in v[1])
        return struct.pack("<" + cls.SCALAR[t], v)


def gguf_prefix(repo, name, out, layers="4", vocab="4096"):
    layers, vocab = int(layers), int(vocab)
    g = Gguf(get(repo, name, 0, 24 << 20))
    arch = g.kv[b"general.architecture"][1]
    g.kv[arch + b".block_count"] = (4, layers)
    if arch + b".vocab_size" in g.kv:
        g.kv[arch + b".vocab_size"] = (4, vocab)
    k = arch + b".attention.sliding_window_pattern"
    if g.kv[k][0] == 9:
        et, v = g.kv[k][1]
        g.kv[k] = (9, (et, v[:layers]))
    for k in (b"tokenizer.ggml.tokens", b"tokenizer.ggml.token_type"):
        et, v = g.kv[k][1]
        g.kv[k] = (9, (et, v[:vocab]))
    g.kv[b"tokenizer.ggml.merges"] = (9, (8, []))
    head, blobs, at = [], [], 0
    for n, dims, t, off in g.tensors:
        m = re.match(rb"blk\.(\d+)\.", n)
        if m and int(m[1]) >= layers:
            continue
        if n in (b"token_embd.weight", b"output.weight"):
            dims = [dims[0], vocab]
        per, size = g.BLOCK[t]
        count = 1
        for d in dims:
            count *= d
        blobs.append(get(repo, name, g.base + off, count // per * size))
        head.append((n, dims, t, at))
        at += -(-len(blobs[-1]) // 32) * 32
        print(n.decode(), dims, t, flush=True)
    raw = b"GGUF" + struct.pack("<IQQ", g.version, len(head), len(g.kv))
    for k, (t, v) in g.kv.items():
        raw += g.pack(8, k) + struct.pack("<I", t) + g.pack(t, v)
    for n, dims, t, off in head:
        raw += g.pack(8, n) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, t, off)
    with open(out, "wb") as w:
        w.write(raw + b"\0" * (-len(raw) % 32))
        for b in blobs:
            w.write(b + b"\0" * (-len(b) % 32))


if __name__ == "__main__":
    {"headers": headers, "prefix": prefix, "gguf-prefix": gguf_prefix}[sys.argv[1]](*sys.argv[2:])
