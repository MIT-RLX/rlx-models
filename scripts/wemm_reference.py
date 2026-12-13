#!/usr/bin/env python3
"""Reference text embeddings for rlx-wemm (WeMM-Embedding-Omni dense checkpoints).

The language model is transformers' own `Qwen3_5TextModel`, loaded from the
checkpoint's `model.language_model.*` tensors in float32; the checkpoint's
remote code is never imported. Text inputs follow the release processor:
one user turn `<|im_start|>user\\n{instruction}\\n{text}<|im_end|>\\n`, tokenized
with special tokens on, whose post-processor appends `<embedding>`. The
embedding is the final-norm hidden state at that last token; pooling follows
`embedding_inference.pooling_normalization` (`bf16_prefix` or
`bf16_full_then_fp32_mrl`).

    python scripts/wemm_reference.py --weights DIR --out ref.json [--text T ...]

writes ids, the full hidden row and the pooled vectors for every Matryoshka
dimension, per text.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

TEXTS = [
    ("", "How do you cook mapo tofu?"),
    ("", "Mapo tofu is a Sichuan dish made with tofu and chili bean paste."),
    ("Retrieve the passage that answers the question.", "Which recording contains people talking?"),
    ("", "数学是研究数量、结构以及空间等概念的学科。"),
]


def pool(hidden, dim, dims_max, normalization):
    v = hidden[:dims_max].to(torch.bfloat16)
    if normalization == "bf16_prefix":
        return F.normalize(v[:dim], p=2, dim=-1).float()
    v = F.normalize(v, p=2, dim=-1).float()[:dim]
    return F.normalize(v, p=2, dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--text", action="append", default=[], help="extra texts (no instruction)")
    args = ap.parse_args()
    root = Path(args.weights)
    config = json.loads((root / "config.json").read_text())
    text_cfg = {k: v for k, v in config["text_config"].items() if k != "model_type"}
    text_cfg["dtype"] = "float32"
    cfg = Qwen3_5TextConfig(**text_cfg)
    model = Qwen3_5TextModel(cfg).eval()

    state = {}
    files = sorted(root.glob("*.safetensors"))
    for f in files:
        with safe_open(f, "pt") as h:
            for k in h.keys():
                if k.startswith("model.language_model."):
                    state[k[len("model.language_model."):]] = h.get_tensor(k).float()
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise SystemExit(f"missing {missing[:5]} unexpected {unexpected[:5]}")

    inference = config.get("embedding_inference", {})
    normalization = inference.get("pooling_normalization", "bf16_full_then_fp32_mrl")
    dims = sorted(set(config.get("matryoshka_dimensions", config.get("mrl_dimensions", []))))
    out_dim = int(config.get("embedding_dimension", cfg.hidden_size))
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    emb_id = config["embedding_token_id"]

    items = []
    for instruction, text in TEXTS + [("", t) for t in args.text]:
        content = "\n".join(p for p in (instruction, text) if p)
        ids = tok.encode(f"<|im_start|>user\n{content}<|im_end|>\n", add_special_tokens=True).ids
        assert ids[-1] == emb_id, "post-processor did not append <embedding>"
        with torch.no_grad():
            hidden = model(input_ids=torch.tensor([ids])).last_hidden_state[0, -1]
        items.append({
            "instruction": instruction,
            "text": text,
            "ids": ids,
            "hidden": hidden.tolist(),
            "pooled": {str(d): pool(hidden, d, out_dim, normalization).tolist() for d in dims},
        })
        print(f"{len(ids):4d} ids  |h| {hidden.norm():.3f}  {text[:40]!r}")
    Path(args.out).write_text(json.dumps({"normalization": normalization, "items": items}))


if __name__ == "__main__":
    main()
