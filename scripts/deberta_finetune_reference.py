#!/usr/bin/env python3
"""Fine-tuning parity: `rlx-deberta finetune` against torch on the same steps.

    rlx-deberta finetune --weights W --task sequence --data D.jsonl --out /tmp/ft \
        --save-init /tmp/ft-init --steps 8 --lr 1e-4 --batch 4 --max-len 32 \
        --warmup none --weight-decay 0.01 > /tmp/ft.losses.json
    .venv-trocr/bin/python -I scripts/deberta_finetune_reference.py \
        --init /tmp/ft-init --final /tmp/ft --data D.jsonl --losses /tmp/ft.losses.json \
        --task sequence --steps 8 --lr 1e-4 --batch 4 --weight-decay 0.01

Starts from the checkpoint rlx wrote before its first step (`--save-init`, the
new head included), runs the same batches in the same order (rlx cycles
through the data `batch` at a time) through `transformers`, every parameter
trained by `torch.optim.AdamW` at a constant learning rate. Without
`--dropout` the model is in `eval()` (rlx ran with `--no-dropout`); with it,
in `train()`, each `nn.Dropout` replaced by the mask rlx drew for that site
and step (`rlx_deberta::train::dropout_mask`, reimplemented here) cut to the
batch. A QA span's softmax masks the padding, as rlx's does. It then compares and compares each step's loss with rlx's, then the update
each side made (final − initial weights, as a whole) with the checkpoint rlx
wrote (`--final`). Exits non-zero past the tolerances. Data rows are those
`rlx-deberta finetune` reads, for every `--task`.
"""

import argparse
import json
import sys

import numpy as np
import torch
import transformers
from safetensors.torch import load_file
from transformers import AutoConfig, AutoTokenizer

M64 = (1 << 64) - 1


def splitmix64(x):
    """Vectorized over a uint64 array, as `rlx_deberta::train::splitmix64`."""
    with np.errstate(over="ignore"):
        z = x + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def fnv1a(s):
    h = 0xCBF29CE484222325
    for b in s.encode():
        h = ((h ^ b) * 0x100000001B3) & M64
    return h


def dropout_mask(seed, step, site, shape, p):
    """`rlx_deberta::train::dropout_mask`, reshaped."""
    key = (seed ^ fnv1a(site) ^ ((step * 0x9E3779B97F4A7C15) & M64)) & M64
    key = int(splitmix64(np.array([key], dtype=np.uint64))[0])
    n = int(np.prod(shape))
    with np.errstate(over="ignore"):
        z = splitmix64(np.uint64(key) + np.arange(n, dtype=np.uint64))
    u = (z >> np.uint64(11)).astype(np.float64) / float(1 << 53)
    p32 = np.float32(p)
    keep = np.float32(1.0) / (np.float32(1.0) - p32)
    m = np.where(u >= np.float64(p32), keep, np.float32(0.0)).astype(np.float32)
    return torch.from_numpy(m.reshape(shape))


def padded_len(n):
    return 16 if n <= 16 else 32 if n <= 32 else -(-n // 64) * 64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--final", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--losses", required=True)
    ap.add_argument("--task", choices=["sequence", "token", "qa", "choice", "mlm"], required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--dropout", action="store_true", help="rlx ran with dropout (its default)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(0)
    cfg = AutoConfig.from_pretrained(args.init)
    model = getattr(transformers, cfg.architectures[0]).from_pretrained(args.init, dtype=torch.float32)
    tok = AutoTokenizer.from_pretrained(args.init)
    label2id = cfg.label2id
    rows = [json.loads(l) for l in open(args.data) if l.strip()]
    seq = padded_len(args.max_len)
    choices = len(rows[0]["choices"]) if args.task == "choice" else 1
    typed = getattr(cfg, "type_vocab_size", 0) > 0

    def encode(r):
        """(sequences [(ids, types)], target) as rlx-deberta's CLI reads the row."""
        def cut(enc):
            return enc["input_ids"][: args.max_len], enc.get("token_type_ids", [0] * len(enc["input_ids"]))[: args.max_len]
        cls = lambda v: -100 if v is None else (label2id[v] if isinstance(v, str) else int(v))
        if args.task == "choice":
            seqs = [cut(tok(r["prompt"], c)) for c in r["choices"]]
            return seqs, int(r["label"])
        if args.task == "qa":
            enc = tok(r["question"], r["context"], return_offsets_mapping=True)
            # The answer's first and last context token, by character span.
            a0, a1 = r["answer_start"], r["answer_start"] + max(len(r["answer_text"]), 1)
            first = len(r["context"][:a0].encode()); last = len(r["context"][:a1].encode()) - 1
            sids = enc.sequence_ids()
            start = end = None
            for i, (sid, (x, y)) in enumerate(zip(sids, enc["offset_mapping"])):
                if sid != 1 or x == y:
                    continue
                if start is None and y > first:
                    start = i
                if x <= last:
                    end = i
            n = min(len(enc["input_ids"]), args.max_len)
            span = (start, end) if start is not None and end < n else (None, None)
            return [cut(enc)], span
        if "ids" in r:
            enc = {"input_ids": r["ids"], "token_type_ids": r.get("token_types") or [0] * len(r["ids"])}
        elif r.get("text_pair"):
            enc = tok(r["text"], r["text_pair"])
        else:
            enc = tok(r["text"])
        ids = cut(enc)
        if args.task == "sequence":
            return [ids], cls(r["label"])
        return [ids], [cls(v) for v in r["labels"]][: len(ids[0])]

    data = [encode(r) for r in rows]
    if args.task == "qa":
        data = [d for d in data if d[1][0] is not None]

    # Dropout: every `nn.Dropout` applies the mask rlx drew for its site this
    # step, cut from rlx's padded shapes to this batch's.
    step_now = [0]
    if args.dropout:
        model.train()
        h, nh = cfg.hidden_size, cfg.num_attention_heads
        B = args.batch * choices

        def site_of(name):
            parts = name.split(".")
            if name.endswith("embeddings.dropout"):
                return "embeddings", (B, seq, h)
            if "encoder.layer." in name:
                i = parts[parts.index("layer") + 1]
                if name.endswith("attention.self.pos_dropout"):
                    span = cfg.position_buckets if getattr(cfg, "position_buckets", -1) > 0 else (
                        cfg.max_relative_positions if cfg.max_relative_positions > 0 else cfg.max_position_embeddings)
                    return f"layer{i}.rel", (2 * span, h)
                if name.endswith("attention.self.dropout"):
                    return f"layer{i}.attention", (B, nh, seq, seq)
                if name.endswith("attention.output.dropout"):
                    return f"layer{i}.attention_output", (B, seq, h)
                if name.endswith(f"layer.{i}.output.dropout"):
                    return f"layer{i}.output", (B, seq, h)
            if name.endswith("encoder.conv.dropout"):
                return "conv", (B, seq, h)
            if name == "pooler.dropout":
                return "pooler", (B, h)
            if name == "dropout":
                shape = (B, seq, h) if args.task == "token" else (B, cfg.pooler_hidden_size)
                return "classifier", shape
            return None, None

        for name, mod in model.named_modules():
            if not isinstance(mod, torch.nn.Dropout) or mod.p == 0:
                continue
            site, shape = site_of(name)
            if site is None:
                sys.exit(f"no rlx dropout site for {name}")

            def forward(x, site=site, shape=shape, p=mod.p):
                m = dropout_mask(args.seed, step_now[0], site, shape, p)
                m = m[tuple(slice(0, d) for d in x.shape)] if x.dim() == m.dim() else m
                return x * m

            mod.forward = forward
    else:
        model.eval()  # no dropout; gradients still flow

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8,
                            weight_decay=args.weight_decay)
    losses = []
    for step in range(args.steps):
        step_now[0] = step
        start = (step * args.batch) % len(data)
        batch = [data[(start + k) % len(data)] for k in range(min(args.batch, len(data)))]
        flat = [s for seqs, _ in batch for s in seqs]
        n = max(len(i) for i, _ in flat)
        ids = torch.tensor([i + [cfg.pad_token_id] * (n - len(i)) for i, _ in flat])
        types = torch.tensor([t + [0] * (n - len(t)) for _, t in flat])
        mask = torch.tensor([[1] * len(i) + [0] * (n - len(i)) for i, _ in flat])
        kw = dict(input_ids=ids, attention_mask=mask)
        if typed:
            kw["token_type_ids"] = types
        if args.task == "choice":
            kw = {k: v.view(len(batch), choices, n) for k, v in kw.items()}
            kw["labels"] = torch.tensor([y for _, y in batch])
            loss = model(**kw).loss
        elif args.task == "qa":
            # rlx's span softmax runs over the real tokens: mask the padding.
            o = model(**kw)
            pad = (mask == 0)
            st = o.start_logits.masked_fill(pad, -1e9)
            en = o.end_logits.masked_fill(pad, -1e9)
            ce = torch.nn.functional.cross_entropy
            loss = (ce(st, torch.tensor([y[0] for _, y in batch])) + ce(en, torch.tensor([y[1] for _, y in batch]))) / 2
        elif args.task == "sequence":
            kw["labels"] = torch.tensor([y for _, y in batch])
            loss = model(**kw).loss
        else:
            kw["labels"] = torch.tensor([y + [-100] * (n - len(y)) for _, y in batch])
            loss = model(**kw).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    rlx = json.load(open(args.losses))["losses"]
    worst = 0.0
    for k, (a, b) in enumerate(zip(rlx, losses)):
        rel = abs(a - b) / max(abs(b), 1e-6)
        worst = max(worst, rel)
        print(f"step {k:3d}: rlx {a:.6f}  torch {b:.6f}  rel {rel:.1e}")
    # The update each side made, as a whole: element by element, Adam moves a
    # weight with a near-zero gradient by about `lr` in the direction of
    # m/sqrt(v), which last-bit differences can flip; the norm of the
    # difference against the norm of the update is what says they agree.
    final = load_file(f"{args.final}/model.safetensors")
    init = load_file(f"{args.init}/model.safetensors")
    state = model.state_dict()
    num = den = 0.0
    worst_t = (0.0, "")
    for name, v in final.items():
        if name not in state:
            continue
        dt = state[name].float() - init[name].float()
        dr = v.float() - init[name].float()
        e, n = (dr - dt).pow(2).sum().item(), dt.pow(2).sum().item()
        num, den = num + e, den + n
        if n > 0 and (e / n) ** 0.5 > worst_t[0] and n > 1e-6 * den:
            worst_t = ((e / n) ** 0.5, name)
    rel = (num / den) ** 0.5
    print(f"loss: worst relative difference {worst:.2e} over {len(losses)} steps")
    print(f"update: |rlx − torch| / |torch| = {rel:.2e} over {len(final)} tensors "
          f"(worst tensor {worst_t[0]:.2e}, {worst_t[1]})")
    ok = worst < 1e-3 and rel < 1e-2
    print("OK" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
