#!/usr/bin/env python3
"""Compare `examples/real_check.rs` output with `torch_reference.py` output.

usage: compare.py CHECK_DIR TAG [TAG ...]
"""

import json
import sys
from pathlib import Path

import numpy as np


def main():
    d = Path(sys.argv[1])
    meta = json.load(open(d / "ids.json"))
    vocab, probe = meta["vocab"], meta["probe"]
    ref = np.fromfile(d / "ref_rows.f32", "<f4").reshape(len(probe), vocab)
    ref_top = np.array(json.load(open(d / "ref_argmax.json")))
    ref_gen = json.load(open(d / "ref_greedy.json"))
    ref_grows = np.fromfile(d / "ref_greedy.f32", "<f4").reshape(-1, vocab)

    def logsoftmax(x):
        m = x.max(-1, keepdims=True)
        return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))

    for tag in sys.argv[2:]:
        got = np.fromfile(d / f"rlx_rows_{tag}.f32", "<f4").reshape(len(probe), vocab)
        top = np.array(json.load(open(d / f"rlx_argmax_{tag}.json")))
        gen = json.load(open(d / f"rlx_greedy_{tag}.json"))
        grows = np.fromfile(d / f"rlx_greedy_{tag}.f32", "<f4").reshape(-1, vocab)
        print(f"== {tag}")
        print(" pos    chunk  max|dlogit|  max|dlogp|  argmax")
        for i, p in enumerate(probe):
            dl = np.abs(got[i] - ref[i]).max()
            dp = np.abs(logsoftmax(got[i]) - logsoftmax(ref[i])).max()
            same = "same" if got[i].argmax() == ref[i].argmax() else "DIFF"
            print(f" {p:5d}  {p // 1024:5d}  {dl:11.3e}  {dp:10.3e}  {same}")
        agree = (top == ref_top).mean()
        print(f" argmax agreement over {len(top)} prompt positions: {agree:.4f}")
        for c in range(len(top) // 1024 + 1):
            s = slice(c * 1024, (c + 1) * 1024)
            print(f"   chunk {c}: {(top[s] == ref_top[s]).mean():.4f}")
        print(f" greedy ids equal: {gen == ref_gen}  rlx={gen}  ref={ref_gen}")
        k = next((i for i, (a, b) in enumerate(zip(gen, ref_gen)) if a != b), len(gen))
        if k:
            dg = np.abs(grows[:k] - ref_grows[:k]).max()
            print(f" greedy logits (first {k} steps, same inputs): max|dlogit| = {dg:.3e}")


if __name__ == "__main__":
    main()
