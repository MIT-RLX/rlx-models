#!/usr/bin/env python3
"""Reference logits from the LastKV PyTorch release, for `examples/real_check.rs`.

Loads the checkpoint with BF16 weights (as published) but computes in f32 —
the numerics rlx uses (BF16 weights, f32 activations) — at ~16 GB of RAM.

Writes into OUT:
  ids.json          prompt token ids + the probe positions
  ref_rows.f32      logits at the probe positions, row-major [len(probe), vocab]
  ref_argmax.json   argmax at every prompt position
  ref_greedy.json   16 greedy tokens decoded with the reference LastKVCache
  ref_greedy.f32    their logits [16, vocab]

usage: torch_reference.py CHECKPOINT_DIR PROMPT_TXT OUT_DIR [N_TOKENS]
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoTokenizer

from lastkv.llm import load_model


def f32_compute(model):
    """Every Linear/Embedding computes in f32 from its BF16 weight."""

    class Lin(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            return F.linear(x.float(), self.inner.weight.float())

    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear):
                setattr(mod, child_name, Lin(child))
    emb = model.model.embed_tokens
    emb.register_forward_hook(lambda m, i, o: o.float())
    return model


def main():
    ckpt, prompt_txt, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 2200
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    tok = AutoTokenizer.from_pretrained(ckpt, fix_mistral_regex=False)
    ids = tok(Path(prompt_txt).read_text(), return_tensors="pt").input_ids[0][:n]
    assert ids.numel() == n, f"prompt has only {ids.numel()} tokens"
    chunk = 1024
    probe = sorted(
        {p for b in (0, chunk, 2 * chunk) for p in range(max(b - 4, 0), min(b + 4, n))}
        | set(range(n - 4, n))
    )

    model = f32_compute(load_model(ckpt, device="cpu", dtype=torch.bfloat16)).eval()
    with torch.inference_mode():
        o = model(input_ids=ids[None], use_cache=True, logits_to_keep=0)
        logits = o.logits[0].float()
        np.asarray(logits[probe].numpy(), dtype="<f4").tofile(out / "ref_rows.f32")
        json.dump(logits.argmax(-1).tolist(), open(out / "ref_argmax.json", "w"))
        del logits

        # Greedy continuation through the reference cache, one token per call.
        cache = o.past_key_values
        nxt = int(o.logits[0, -1].argmax())
        gen, rows = [], []
        for _ in range(16):
            gen.append(nxt)
            step = model(input_ids=torch.tensor([[nxt]]), past_key_values=cache, use_cache=True)
            cache = step.past_key_values
            row = step.logits[0, -1].float()
            rows.append(row.numpy())
            nxt = int(row.argmax())
        np.asarray(np.stack(rows), dtype="<f4").tofile(out / "ref_greedy.f32")
        json.dump(gen, open(out / "ref_greedy.json", "w"))

    json.dump({"ids": ids.tolist(), "probe": probe, "vocab": model.config.vocab_size},
              open(out / "ids.json", "w"))
    print("greedy:", repr(tok.decode(gen)))


if __name__ == "__main__":
    main()
