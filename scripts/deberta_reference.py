#!/usr/bin/env python3
"""HF transformers reference for DeBERTa-v2/v3 encoders, in f32.

Writes JSON with, per text, the token ids and the encoder's last hidden state,
plus HF's own log-bucket table, for `rlx-deberta`'s env-gated parity test:

    .venv-trocr/bin/python scripts/deberta_reference.py \
        weights/embed/edgecoder-multilingual-61m /tmp/edgecoder-61m.ref.json
    .venv-trocr/bin/python scripts/deberta_reference.py \
        weights/embed/edgecoder-31m /tmp/edgecoder-31m.ref.json

`AutoModel` loads the bare `DebertaV2Model`: a training checkpoint such as
EdgeCoder-Multilingual-61M (`deberta.` prefix, plus generator / RTD heads) has
its encoder picked out by `base_model_prefix` and the rest ignored.

A checkpoint with an ELECTRA-style replaced-token-detection head (`rtd_head.*`,
EdgeCoder-Multilingual-61M) also gets each text's RTD logits, computed as the
EdgeCoder paper (arXiv:2611.31495, §3.3) gives the head: LayerNorm, Linear
d→d, GELU, Linear d→1. The checkpoint's training code is not published; the
LayerNorm epsilon is `nn.LayerNorm`'s default, 1e-5.

Needs torch + transformers (tested with torch 2.15, transformers 5.3).
"""

import argparse
import json

import os

import torch
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer
from transformers.models.deberta_v2.modeling_deberta_v2 import make_log_bucket_position

TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "EdgeCoder — компактний багатомовний енкодер.",
    "Rust garantiza la seguridad de memoria sin un recolector de basura.",
    "東京は日本の首都です。",
    # ~600 tokens: relative distances past position_buckets / 2 = 256, so the
    # log-bucketed positions and the clamp at the table edge are exercised.
    " ".join(
        f"Paragraph {i}: the archive keeps letters, maps and ledgers from the harbour office, "
        "sorted by year and by the ship that carried them."
        for i in range(24)
    ),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModel.from_pretrained(args.model_dir, dtype=torch.float32).eval()
    cfg = model.config
    max_pos = cfg.max_relative_positions
    if max_pos < 1:
        max_pos = cfg.max_position_embeddings

    weights = load_file(os.path.join(args.model_dir, "model.safetensors"))
    rtd = {k[len("rtd_head."):]: v.float() for k, v in weights.items() if k.startswith("rtd_head.")}

    def rtd_logits(h):
        x = torch.nn.functional.layer_norm(h, (h.shape[-1],), rtd["layer_norm.weight"], rtd["layer_norm.bias"], 1e-5)
        x = torch.nn.functional.gelu(x @ rtd["dense.weight"].T + rtd["dense.bias"])
        return (x @ rtd["classifier.weight"].T + rtd["classifier.bias"]).squeeze(-1)

    rows = []
    with torch.no_grad():
        for text in TEXTS:
            enc = tok(text, return_tensors="pt")
            hidden = model(**enc).last_hidden_state[0]
            rows.append(
                {
                    "text": text,
                    "input_ids": enc["input_ids"][0].tolist(),
                    "seq": hidden.shape[0],
                    "hidden": hidden.reshape(-1).tolist(),
                    **({"rtd_logits": rtd_logits(hidden).tolist()} if rtd else {}),
                }
            )
            print(f"{hidden.shape[0]:4d} tokens  {text[:50]!r}")

        rel = torch.arange(-8191, 8192, dtype=torch.long)
        buckets = make_log_bucket_position(rel, cfg.position_buckets, max_pos).to(torch.long)

    with open(args.out, "w") as f:
        json.dump(
            {
                "model": args.model_dir,
                "hidden_size": cfg.hidden_size,
                "bucket_rel_start": -8191,
                "buckets": buckets.tolist(),
                "rows": rows,
            },
            f,
        )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
