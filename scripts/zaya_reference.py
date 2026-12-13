#!/usr/bin/env python3
"""Reference for rlx-zaya: a tiny random ZAYA and its logits.

transformers' own `ZayaForCausalLM` (library code) built from ZAYA1.5's
`config.json` with the sizes shrunk; parameters that initialize to identity or
zero (key temperature, residual scales/biases, router state scale, balancing
biases, input scale/bias) are randomized so a wrong formula shows. The state
dict is written under the release's names (no lm_head: tied).

    python scripts/zaya_reference.py --config ZAYA/config.json --out DIR

writes DIR/model/{config.json, model.safetensors} and DIR/reference.json
(`ids`, logits at every position, the greedy continuation through the cache).
"""

import argparse
import copy
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import ZayaConfig, ZayaForCausalLM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--new-tokens", type=int, default=10)
    args = ap.parse_args()
    torch.manual_seed(0)
    out = Path(args.out)
    (out / "model").mkdir(parents=True, exist_ok=True)

    cfg = copy.deepcopy(json.loads(Path(args.config).read_text()))
    layers = 3
    cfg.update(hidden_size=64, num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
               head_dim=16, moe_intermediate_size=32, num_experts=4, router_hidden_size=16,
               vocab_size=300, layer_types=["hybrid"] * layers, max_position_embeddings=512,
               bos_token_id=2, eos_token_id=1, pad_token_id=0, dtype="float32")
    cfg.pop("single_forward", None)
    model = ZayaForCausalLM(ZayaConfig(**{k: v for k, v in cfg.items() if k != "model_type"})).eval()
    with torch.no_grad():
        for name, p in list(model.named_parameters()) + list(model.named_buffers()):
            if any(s in name for s in ("temp", "_scale", "_bias", "balancing_biases", "norm.weight")):
                if p.dtype.is_floating_point and p.dim() <= 1:
                    base = 1.0 if ("scale" in name or "norm.weight" in name or "temp" in name) else 0.0
                    p.copy_(base + 0.3 * torch.randn_like(p))
    sd = {k: v.detach().float().contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    save_file(sd, out / "model" / "model.safetensors")
    (out / "model" / "config.json").write_text(json.dumps(cfg, indent=1))

    ids = [2, 17, 250, 9, 41, 133, 7, 88, 201, 5, 64, 299, 12]
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([ids])).logits[0]
        gen = model.generate(torch.tensor([ids]), max_new_tokens=args.new_tokens, do_sample=False,
                             eos_token_id=None, pad_token_id=0)[0, len(ids):].tolist()
        # Greedy through the cache must equal greedy by full recompute.
        cur = list(ids)
        for _ in range(args.new_tokens):
            cur.append(int(model(input_ids=torch.tensor([cur])).logits[0, -1].argmax()))
        assert cur[len(ids):] == gen, (cur[len(ids):], gen)
    (out / "reference.json").write_text(json.dumps({"ids": ids, "logits": logits.tolist(), "greedy": gen}))
    print(f"{len(sd)} tensors, greedy {gen}")


if __name__ == "__main__":
    main()
