#!/usr/bin/env python3
"""References for crates/rlx-gpt2, from transformers' GPT2LMHeadModel / OPTForCausalLM.

    gpt2_dump_reference.py tiny OUT_DIR             # the crate's tests/fixtures
    gpt2_dump_reference.py real MODEL_DIR OUT_FILE  # one checkpoint, for tests/parity.rs

tiny: randomly initialised models of every architecture variant, a safetensors file
each: the weights ("w." + checkpoint name), the prompt, its float64 logits at every
position and a greedy continuation; the config is in the metadata.
real: the same without the weights, for a downloaded checkpoint, plus the float32
logits of PyTorch itself and the token ids of a few texts.
"""

import json
import sys
import time

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config, OPTConfig

GPT2 = dict(vocab_size=61, n_positions=64, n_embd=16, n_layer=3, n_head=4, bos_token_id=60, eos_token_id=60)
OPT = dict(vocab_size=61, max_position_embeddings=64, hidden_size=16, num_hidden_layers=3,
           num_attention_heads=4, ffn_dim=40, word_embed_proj_dim=16)
# name -> (config, prefix of the stored names, extra buffers)
TINY = {
    "gpt2": (GPT2Config(**GPT2), "transformer.", True),
    "gpt2_bare": (GPT2Config(**GPT2, n_inner=24, activation_function="gelu", layer_norm_epsilon=1e-3,
                             scale_attn_by_inverse_layer_idx=True, reorder_and_upcast_attn=True), "", False),
    "gpt2_untied": (GPT2Config(**GPT2, activation_function="silu", scale_attn_weights=False,
                               tie_word_embeddings=False), "transformer.", False),
    "opt": (OPTConfig(**OPT), "model.decoder.", False),
    "opt_post_norm": (OPTConfig(**{**OPT, "word_embed_proj_dim": 8}, do_layer_norm_before=False), "decoder.", False),
    "opt_bare": (OPTConfig(**OPT, enable_bias=False, layer_norm_elementwise_affine=False,
                           activation_function="gelu", tie_word_embeddings=False), "model.decoder.", False),
    "opt_no_final_norm": (OPTConfig(**OPT, _remove_final_layer_norm=True), "model.decoder.", False),
}

PROMPT = (
    "In a shocking finding, scientists discovered a herd of unicorns living in a remote, previously "
    "unexplored valley, in the Andes Mountains. Even more surprising to the researchers was the fact that "
    "the unicorns spoke perfect English. The valley, 2,300 metres above sea level, had been mapped only "
    "from the air; nobody had walked it before the expedition arrived in the spring of 1997. \"We first "
    "saw them at dawn,\" said the leader of the group, \"and they saw us."
)
TEXTS = [PROMPT, "Hello, my dog is cute", " leading  double   spaces\n\n\ttabs", "naïve café — 東京 🙂 1234567",
         "it's we'll THEY'RE", "", "end<|endoftext|>start", "a</s>b<pad>c<s>"]


def logits_of(model, ids):
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids]), use_cache=False).logits[0]


def greedy(model, ids, n):
    return model.generate(torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.long),
                          do_sample=False, max_new_tokens=n)[0, len(ids):].contiguous().clone()


def tiny(out):
    for i, (name, (cfg, prefix, buffers)) in enumerate(TINY.items()):
        torch.manual_seed(100 + i)
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).eval()
        with torch.no_grad():
            for k, p in model.named_parameters():
                if p.dim() == 2:  # the default 0.02 gives nearly flat logits
                    p.normal_(0, 0.35)
                else:
                    p.add_(torch.randn_like(p) * 0.2)
        base = model.base_model_prefix + "." + ("decoder." if cfg.model_type == "opt" else "")
        t = {}
        for k, v in model.state_dict().items():
            if k == "lm_head.weight" and cfg.tie_word_embeddings:
                continue
            t["w." + (prefix + k[len(base):] if k.startswith(base) else k)] = v.contiguous().clone()
        if buffers:  # as in the published files
            n = cfg.n_positions
            for l in range(cfg.n_layer):
                t[f"w.{prefix}h.{l}.attn.bias"] = torch.tril(torch.ones(n, n, dtype=torch.uint8)).view(1, 1, n, n)
                t[f"w.{prefix}h.{l}.attn.masked_bias"] = torch.tensor(-1e4)
        model = model.double()
        ids = torch.randint(0, cfg.vocab_size - 1, (37,)).tolist()
        t["ids"] = torch.tensor(ids, dtype=torch.int32)
        t["logits"] = logits_of(model, ids).float().contiguous()
        t["greedy"] = greedy(model, ids, 24).int()
        meta = {k: v for k, v in cfg.to_dict().items() if k != "transformers_version"}
        save_file(t, f"{out}/{name}.safetensors", metadata={"config": json.dumps(meta)})
        print(name, len(t), "greedy", t["greedy"].tolist())


def real(model_dir, out):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
    ids = tok(PROMPT)["input_ids"]
    t = {"ids": torch.tensor(ids, dtype=torch.int32), "logits_f32": logits_of(model, ids).contiguous()}
    for i, text in enumerate(TEXTS):
        t[f"text_{i}"] = torch.tensor(tok(text)["input_ids"], dtype=torch.int32)
    t0 = time.time()
    t["greedy"] = greedy(model, ids, 128).int()
    ms = (time.time() - t0) * 1e3 / len(t["greedy"])
    meta = {"texts": json.dumps(TEXTS), "continuation": tok.decode(t["greedy"].tolist(), skip_special_tokens=True)}
    t["logits"] = logits_of(model.double(), ids).float().contiguous()
    save_file(t, out, metadata=meta)
    err = (t["logits"] - t["logits_f32"]).abs().max() / t["logits"].abs().max()
    print(f"{model_dir}: {len(ids)} prompt tokens, {len(t['greedy'])} generated at {ms:.1f} ms/token "
          f"({torch.get_num_threads()} threads); float32 vs float64 {err:.1e}")
    print(meta["continuation"])


if __name__ == "__main__":
    {"tiny": tiny, "real": real}[sys.argv[1]](*sys.argv[2:])
