#!/usr/bin/env python3
"""Range-fetch one real NVFP4 expert of Inkling-2-Mini (``blk.0.ffn_down_exps``,
expert 0) from Unsloth's ``UD-Q4_K_M`` in both layouts and from the released
ModelOpt safetensors, plus their scale tensors (~4.4 MB in all), for
``tests/inkling2_real_expert.rs``:

    python3 -I inkling2_fetch_expert.py OUT
    RLX_INKLING2_PROBE_DIR=OUT cargo test -p rlx-inkling --release --test inkling2_real_expert
"""

import json
import struct
import sys
import urllib.request

H = "https://huggingface.co"
GGUF = {
    "unrolled": f"{H}/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-Q4_K_M.gguf",
    "loop": f"{H}/unsloth/Inkling-2-Mini-GGUF/resolve/main/Mainline_Support/Inkling-2-Mini-UD-Q4_K_M.gguf_file",
}
HF = f"{H}/thinkingmachines/Inkling-2-Mini/resolve/main/model-00001-of-00001.safetensors"
BANK = "blk.0.ffn_down_exps"
HF_BANK = "model.llm.layers.0.mlp.experts.w2_weight"


def rng(url, a, b):
    rq = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
    return urllib.request.urlopen(rq).read()


class Reader:
    """Sequential reads over a ranged URL, fetched in 1 MiB pieces."""

    def __init__(self, url):
        self.url, self.buf, self.pos = url, b"", 0

    def take(self, n):
        while len(self.buf) < self.pos + n:
            self.buf += rng(self.url, len(self.buf), len(self.buf) + max(1 << 20, n) - 1)
        v = self.buf[self.pos : self.pos + n]
        self.pos += n
        return v

    def u(self, f):
        return struct.unpack("<" + f, self.take(struct.calcsize(f)))[0]

    def s(self):
        return self.take(self.u("Q")).decode("utf-8", "replace")


def value(r, t):
    fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    if t in fmt:
        return r.u(fmt[t])
    if t == 8:
        return r.s()
    et, n = r.u("I"), r.u("Q")
    return [value(r, et) for _ in range(n)]


def gguf_tensors(url):
    """(data start, {name: (dims, type, offset)}) of a GGUF, from its header."""
    r = Reader(url)
    assert r.take(4) == b"GGUF"
    r.u("I")
    nt, nk = r.u("Q"), r.u("Q")
    align = 32
    for _ in range(nk):
        k, t = r.s(), r.u("I")
        v = value(r, t)
        if k == "general.alignment":
            align = v
    tensors = {}
    for _ in range(nt):
        name = r.s()
        dims = [r.u("Q") for _ in range(r.u("I"))]
        tensors[name] = (dims, r.u("I"), r.u("Q"))
    return (r.pos + align - 1) // align * align, tensors


def main():
    out = sys.argv[1]
    for tag, url in GGUF.items():
        start, t = gguf_tensors(url)
        dims, ty, off = t[f"{BANK}.weight"]
        assert ty == 40, f"{tag}: {BANK} is type {ty}, expected NVFP4 (40)"
        slab = dims[0] * dims[1] // 64 * 36  # ggml dims: [in, out, experts]
        open(f"{out}/{tag}_slab.bin", "wb").write(rng(url, start + off, start + off + slab - 1))
        so = t[f"{BANK}.scale"][2]
        open(f"{out}/{tag}_scale.bin", "wb").write(rng(url, start + so, start + so + 3))
    n = struct.unpack("<Q", rng(HF, 0, 7))[0]
    hdr = json.loads(rng(HF, 8, 8 + n - 1))

    def part(name, nbytes):
        a = hdr[name]["data_offsets"][0] + 8 + n
        return rng(HF, a, a + nbytes - 1)

    rows, half = hdr[HF_BANK]["shape"][1:]
    for suffix, nbytes in [("", rows * half), ("_scale", rows * half // 8), ("_amax", 4), ("_outer_scale_denominator", 4)]:
        name = {"": "packed", "_scale": "scale", "_amax": "amax", "_outer_scale_denominator": "den"}[suffix]
        open(f"{out}/hf_{name}.bin", "wb").write(part(HF_BANK + suffix, nbytes))
    print(f"wrote {out}")


if __name__ == "__main__":
    sys.exit(main())
