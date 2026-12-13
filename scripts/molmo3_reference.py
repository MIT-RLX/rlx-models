#!/usr/bin/env python3
"""Reference for rlx-molmo3's text path: a tiny random Molmo3 and its logits.

transformers' own `Molmo3ForConditionalGeneration` (library code) is built from
Molmo3-8B's `config.json` with the sizes shrunk, then its language model is
written back in the release checkpoint's layout — the inverse of transformers'
`conversion_mapping["molmo3"]`: `model.transformer.blocks.N.att_proj` = q ‖ k ‖ v,
`ff_proj` = up ‖ gate, `wte.embedding` ‖ `wte.new_embedding` (last 128 rows),
`attn_norm` / `ff_norm` / `attn_out` / `ff_out` / `ln_f`. Only the LM is written;
the rest of the model is not read by the text path.

    python scripts/molmo3_reference.py --config Molmo3-8B/config.json --out DIR

writes DIR/model/{config.json, model.safetensors} and DIR/reference.json
(`ids`, `logits` at every position, greedy continuation).
"""

import argparse
import copy
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import Molmo3Config, Molmo3ForConditionalGeneration

NEW_ROWS = 128


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Molmo3 config.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--new-tokens", type=int, default=8)
    args = ap.parse_args()
    torch.manual_seed(0)
    out = Path(args.out)
    (out / "model").mkdir(parents=True, exist_ok=True)

    cfg = copy.deepcopy(json.loads(Path(args.config).read_text()))
    cfg["text_config"].update(
        hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, vocab_size=512, max_position_embeddings=256,
    )
    cfg["vision_config"].update(hidden_size=32, intermediate_size=48, num_hidden_layers=3,
                                num_attention_heads=2, num_key_value_heads=2, head_dim=16)
    cfg["adapter_config"].update(hidden_size=32, intermediate_size=48, num_attention_heads=2,
                                 num_key_value_heads=2, head_dim=16, text_hidden_size=64,
                                 vision_feature_layer=[-1, -2])
    cfg["dtype"] = "float32"
    model = Molmo3ForConditionalGeneration(Molmo3Config(**cfg)).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and p.dim() == 1:
                p.copy_(1.0 + 0.3 * torch.randn_like(p))

    t = cfg["text_config"]
    hd, nh, kv = t["head_dim"], t["num_attention_heads"], t["num_key_value_heads"]
    sd = {k: v.detach().float().contiguous() for k, v in model.state_dict().items()}
    lm = {k[len("model.language_model."):]: v for k, v in sd.items()
          if k.startswith("model.language_model.")}
    tensors = {}
    emb = lm.pop("embed_tokens.weight")
    tensors["model.transformer.wte.embedding"] = emb[:-NEW_ROWS].contiguous()
    tensors["model.transformer.wte.new_embedding"] = emb[-NEW_ROWS:].contiguous()
    tensors["model.transformer.ln_f.weight"] = lm.pop("norm.weight")
    tensors["lm_head.weight"] = sd["lm_head.weight"]
    for i in range(t["num_hidden_layers"]):
        p = f"layers.{i}."
        o = f"model.transformer.blocks.{i}."
        q, k, v = (lm.pop(p + f"self_attn.{x}_proj.weight") for x in "qkv")
        assert q.shape[0] == nh * hd and k.shape[0] == kv * hd
        tensors[o + "att_proj.weight"] = torch.cat([q, k, v]).contiguous()
        tensors[o + "attn_out.weight"] = lm.pop(p + "self_attn.o_proj.weight")
        tensors[o + "q_norm.weight"] = lm.pop(p + "self_attn.q_norm.weight")
        tensors[o + "k_norm.weight"] = lm.pop(p + "self_attn.k_norm.weight")
        up, gate = lm.pop(p + "mlp.up_proj.weight"), lm.pop(p + "mlp.gate_proj.weight")
        tensors[o + "ff_proj.weight"] = torch.cat([up, gate]).contiguous()
        tensors[o + "ff_out.weight"] = lm.pop(p + "mlp.down_proj.weight")
        tensors[o + "attn_norm.weight"] = lm.pop(p + "input_layernorm.weight")
        tensors[o + "ff_norm.weight"] = lm.pop(p + "post_attention_layernorm.weight")
    assert not lm, f"unmapped LM tensors: {sorted(lm)[:5]}"
    save_file(tensors, out / "model" / "model.safetensors")
    (out / "model" / "config.json").write_text(json.dumps(cfg, indent=1))

    ids = [7, 300, 11, 400, 12, 13, 5, 499, 21, 2, 450, 9]  # rows from both embedding tables
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([ids])).logits[0]
        cur, greedy = list(ids), []
        for _ in range(args.new_tokens):
            nxt = int(model(input_ids=torch.tensor([cur])).logits[0, -1].argmax())
            greedy.append(nxt)
            cur.append(nxt)
    (out / "reference.json").write_text(json.dumps({"ids": ids, "logits": logits.tolist(), "greedy": greedy}))
    print(f"{len(tensors)} tensors, greedy {greedy}")


if __name__ == "__main__":
    main()
