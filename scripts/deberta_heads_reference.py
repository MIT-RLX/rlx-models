#!/usr/bin/env python3
"""HF reference for real DeBERTa checkpoints with a task head, or DeBERTa v1.

    .venv-trocr/bin/python -I scripts/deberta_heads_reference.py \
        weights/cls/nli-deberta-v3-xsmall /tmp/nli-deberta-v3-xsmall.heads.json

Loads the checkpoint with the `transformers` class its `architectures` name
(`*ForSequenceClassification`, `*ForTokenClassification`, or the bare model)
in f32 and writes, per input, the token ids, segments and output: a sequence
classifier's logits on text pairs (premise, hypothesis), a question-answering
model's start / end logits on (question, context) pairs, a multiple-choice
model's choice logits on (prompt, ending) pairs, a masked-LM head's logits on
texts with a mask token (a bare checkpoint that ships one is checked through
it), the logits of a token classifier or the last hidden state otherwise. For `rlx-deberta`'s `tests/heads_live.rs`.

A checkpoint without `tokenizer.json` (`microsoft/deberta-base` ships the GPT-2
`vocab.json` / `merges.txt`) gets the fast tokenizer `transformers` builds
from those files, saved beside them, so rlx can tokenize text for it.
"""

import json
import os
import sys

import torch
import transformers
from transformers import AutoConfig, AutoTokenizer

PAIRS = [
    ("A man is playing a guitar on stage.", "A person is performing music."),
    ("A man is playing a guitar on stage.", "The stage is empty."),
    ("Two dogs run across a snowy field.", "Animals are outside."),
    ("The committee approved the budget after a long debate.", "Nobody discussed the budget."),
]
QA = [
    ("Where is the harbour office?", "The archive keeps letters from the harbour office in Gdansk, sorted by year."),
    ("When was the bridge finished?", "Work on the bridge began in 1931 and the bridge was finished in 1937."),
    ("Who wrote the report?", "The report, written by Maria Lopez, was published by the city council."),
]
CHOICES = [
    ("A man is sitting on a roof. He", ["starts pulling up roofing on the roof.", "is ripping level tiles off.",
                                        "is holding a rubik's cube.", "starts painting a mural on the street."]),
    ("A woman fills a kettle with water. She", ["puts it on the stove to boil.", "throws it at the window.",
                                                "reads the kettle a story.", "plants it in the garden."]),
]
MLM = [
    "The capital of France is [MASK].",
    "She opened the [MASK] and stepped outside into the rain.",
    "Water boils at one hundred degrees [MASK].",
]
TEXTS = [
    "My name is Anna Kowalska and I live at 12 Harbour Street, Gdansk.",
    "Please email john.smith@example.com or call +1 415 555 0100 before Friday.",
    "The archive keeps letters, maps and ledgers from the harbour office.",
]


def main():
    d, out = sys.argv[1], sys.argv[2]
    cfg = AutoConfig.from_pretrained(d)
    # `microsoft/deberta-base`'s config names no architecture: the bare model.
    bare = {"deberta": "DebertaModel", "deberta-v2": "DebertaV2Model"}[cfg.model_type]
    arch = (cfg.architectures or [bare])[0]
    from safetensors.torch import load_file
    names = set()
    if os.path.exists(os.path.join(d, "model.safetensors")):
        names = set(load_file(os.path.join(d, "model.safetensors")).keys())
    else:
        names = set(torch.load(os.path.join(d, "pytorch_model.bin"), map_location="cpu", weights_only=True))
    # A bare checkpoint that ships a masked-LM head (`microsoft/deberta-base`:
    # `lm_predictions.lm_head.*`) is checked through it; its config's default
    # `legacy` would build the other layout and leave this one unread.
    mlm = arch in ("DebertaModel", "DebertaV2Model") and any(
        n.startswith(("lm_predictions.", "cls.predictions.")) for n in names
    )
    if mlm or arch.endswith("ForMaskedLM"):
        cfg.legacy = any(n.startswith("cls.predictions.") for n in names)
        # The non-legacy head reads the word table at forward time; asking
        # `transformers` (5.3) to tie it fails (`DebertaLMPredictionHead has no
        # attribute weight`), and there is nothing to tie.
        if not cfg.legacy:
            cfg.tie_word_embeddings = False
        arch = arch.replace("Model", "ForMaskedLM") if mlm else arch
    model = getattr(transformers, arch).from_pretrained(d, config=cfg, dtype=torch.float32).eval()
    tok = AutoTokenizer.from_pretrained(d)
    if not os.path.exists(os.path.join(d, "tokenizer.json")):
        tok.backend_tokenizer.save(os.path.join(d, "tokenizer.json"))
        print(f"saved {d}/tokenizer.json")
    kind = next((k for k in ("SequenceClassification", "QuestionAnswering", "MultipleChoice", "MaskedLM")
                 if arch.endswith("For" + k)), "other")
    rows = []

    def row(item, enc, key, y, **extra):
        rows.append(
            {
                "input": item,
                "input_ids": enc["input_ids"].reshape(-1, enc["input_ids"].shape[-1]).tolist(),
                "token_type_ids": enc["token_type_ids"].reshape(-1, enc["input_ids"].shape[-1]).tolist()
                if "token_type_ids" in enc else None,
                "output": key,
                "values": y.reshape(-1).tolist(),
                **extra,
            }
        )
        print(f"{enc['input_ids'].shape[-1]:3d} tokens {key} {list(y.shape)} {extra.get('note', '')}")

    with torch.no_grad():
        if kind == "SequenceClassification":
            for item in PAIRS:
                enc = tok(*item, return_tensors="pt")
                y = model(**enc).logits[0]
                row(list(item), enc, "logits", y, note=cfg.id2label[int(y.argmax())])
        elif kind == "QuestionAnswering":
            for item in QA:
                enc = tok(*item, return_tensors="pt")
                o = model(**enc)
                y = torch.stack([o.start_logits[0], o.end_logits[0]], -1)
                s0, e0 = int(o.start_logits[0].argmax()), int(o.end_logits[0].argmax())
                ans = tok.decode(enc["input_ids"][0][s0 : e0 + 1])
                row(list(item), enc, "start_end_logits", y, note=ans, answer=ans.strip())
        elif kind == "MultipleChoice":
            for prompt, endings in CHOICES:
                enc = tok([prompt] * len(endings), endings, return_tensors="pt", padding=True)
                y = model(**{k: v.unsqueeze(0) for k, v in enc.items()}).logits[0]
                # Unpadded rows: each (prompt, ending) as it tokenizes alone.
                lens = enc["attention_mask"].sum(-1).tolist()
                rows.append(
                    {
                        "input": [prompt, endings],
                        "input_ids": [r[:n] for r, n in zip(enc["input_ids"].tolist(), lens)],
                        "token_type_ids": [r[:n] for r, n in zip(enc["token_type_ids"].tolist(), lens)]
                        if "token_type_ids" in enc else None,
                        "output": "choice_logits",
                        "values": y.tolist(),
                    }
                )
                print(f"{len(endings)} choices, best {int(y.argmax())}: {endings[int(y.argmax())]!r}")
        elif kind == "MaskedLM":
            for item in MLM:
                enc = tok(item, return_tensors="pt")
                y = model(**enc).logits[0]
                at = (enc["input_ids"][0] == tok.mask_token_id).nonzero()[0, 0]
                row(item, enc, "mlm_logits", y, note=tok.decode([int(y[at].argmax())]))
        else:
            for item in TEXTS:
                enc = tok(item, return_tensors="pt")
                o = model(**enc)
                key = "logits" if hasattr(o, "logits") else "last_hidden_state"
                row(item, enc, key, getattr(o, key)[0])
    with open(out, "w") as f:
        json.dump({"model": d, "architecture": arch, "kind": kind, "rows": rows}, f)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
