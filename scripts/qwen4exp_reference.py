#!/usr/bin/env python3
"""Whole-model reference for a `qwen4exp` GGUF (Qwen4-35B-A3B and its quants).

Runs the transformers `qwen4_moe` modules (`modeling_qwen4_exp.py`, the
released modeling code) on weights dequantized from the GGUF, and compares
the logits with a dump from `cargo run -p rlx-qwen4exp --example qwen4_logits`.

The GGUF is mapped back to the transformers names by inverting llama.cpp's
`conversion/qwen4exp.py`:

* every norm gain except `ssm_norm` was stored `+1` (`x̂·(1+w)` folded);
* `ssm_a = -exp(A_log)`;
* the linear layers' 32 value heads were permuted from grouped (by key head)
  to tiled order — in `in_proj_qkv`'s v rows, `in_proj_z`, `in_proj_b/a`,
  `A_log`, `dt_bias`, the conv's v channels and `out_proj`'s columns;
* `attn_qkv_gate = [in_proj_qkv | in_proj_z]`, `ssm_beta_alpha = [b | a]`,
  `hc_*_down_inject = [input_mix_weight_down | block_inject_weight]`;
* the indexer's `index_qk_proj` was split into `q_proj` / `k_proj`.

The model is never resident: each decoder layer is dequantized when it runs
and dropped afterwards, routed experts only for the experts the router picks,
and the 160M-row n-gram table and the token embedding row by row. Peak RSS is
about 10 GB.

    python scripts/qwen4exp_reference.py --gguf SHARD1 --table SHARD2 \
        --config config.json --rlx DIR [--gguf-py llama.cpp/gguf-py]

Needs torch and transformers >= 5.28 (`qwen4_moe`), numpy, and gguf-py with
the i-quant dequantizers (llama.cpp's `gguf-py`, passed with --gguf-py).
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="shard 1: trunk + MTP")
    ap.add_argument("--table", required=True, help="shard 2: per_layer_token_embd")
    ap.add_argument("--config", required=True, help="the checkpoint's config.json")
    ap.add_argument("--rlx", required=True, help="directory written by the qwen4_logits example")
    ap.add_argument("--gguf-py", help="path to llama.cpp's gguf-py")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    if args.gguf_py:
        sys.path.insert(0, args.gguf_py)
    import gguf
    from gguf.quants import dequantize
    import torch
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextModel
    from transformers.models.qwen4_exp import modeling_qwen4_exp as hf

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)

    raw = json.load(open(args.config))
    cfg = Qwen4MoeTextConfig(**raw.get("text_config", raw))
    cfg._attn_implementation = "eager"

    # ── GGUF access ────────────────────────────────────────────────────────
    tensors = {}
    readers = [gguf.GGUFReader(args.gguf), gguf.GGUFReader(args.table)]
    for r in readers:
        for t in r.tensors:
            tensors.setdefault(t.name, t)
    meta = readers[0].fields
    F = gguf.GGMLQuantizationType

    def deq(t, data):
        if t.tensor_type == F.F32:
            out = np.asarray(data, dtype=np.float32)
        elif t.tensor_type == F.F16:
            out = np.asarray(data).astype(np.float32)
        else:
            out = dequantize(np.asarray(data), t.tensor_type)
        return out

    def full(name):
        t = tensors[name]
        shape = [int(x) for x in reversed(t.shape)]
        return torch.from_numpy(np.ascontiguousarray(deq(t, t.data).reshape(shape)))

    def rows(name, idx):
        t = tensors[name]
        width = int(t.shape[0])
        idx = np.asarray(idx, dtype=np.int64)
        return torch.from_numpy(np.ascontiguousarray(deq(t, t.data[idx]).reshape(len(idx), width)))

    def expert(name, e):
        t = tensors[name]
        shape = [int(x) for x in reversed(t.shape)][1:]
        return torch.from_numpy(np.ascontiguousarray(deq(t, t.data[e]).reshape(shape)))

    # ── converter inverses ─────────────────────────────────────────────────
    nk, nv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
    per_k = nv // nk

    def tiled_to_grouped(x, dim, head_dim):
        shape = list(x.shape)
        x = x.reshape(shape[:dim] + [per_k, nk, head_dim] + shape[dim + 1:])
        return x.transpose(dim, dim + 1).reshape(shape).contiguous()

    def gain(name):
        return full(name) - 1.0

    def hc(prefix, gguf_prefix):
        down_inject = full(f"{gguf_prefix}_down_inject.weight")
        r = cfg.hc_lowrank
        return {
            f"{prefix}.hc_norm.weight": gain(f"{gguf_prefix}_norm.weight"),
            f"{prefix}.input_mix_weight_down.weight": down_inject[:r],
            f"{prefix}.block_inject_weight.weight": down_inject[r:],
            f"{prefix}.input_mix_weight_up.weight": full(f"{gguf_prefix}_up.weight"),
        }

    def layer_state(i):
        b = f"blk.{i}"
        sd = {}
        if cfg.layer_types[i] == "linear_attention":
            kd = cfg.linear_key_head_dim * nk
            vd = cfg.linear_value_head_dim * nv
            qkvz = full(f"{b}.attn_qkv_gate.weight")
            qkv, z = qkvz[: 2 * kd + vd].clone(), qkvz[2 * kd + vd:]
            qkv[2 * kd:] = tiled_to_grouped(qkv[2 * kd:], 0, cfg.linear_value_head_dim)
            ba = full(f"{b}.ssm_beta_alpha.weight")
            conv = full(f"{b}.ssm_conv1d.weight").clone()
            conv[2 * kd:] = tiled_to_grouped(conv[2 * kd:], 0, cfg.linear_value_head_dim)
            per_head = lambda v: tiled_to_grouped(v.reshape(nv, 1), 0, 1).reshape(nv)
            sd.update({
                "linear_attn.in_proj_qkv.weight": qkv,
                "linear_attn.in_proj_z.weight": tiled_to_grouped(z, 0, cfg.linear_value_head_dim),
                "linear_attn.in_proj_b.weight": tiled_to_grouped(ba[:nv], 0, 1),
                "linear_attn.in_proj_a.weight": tiled_to_grouped(ba[nv:], 0, 1),
                "linear_attn.conv1d.weight": conv.unsqueeze(1),
                "linear_attn.dt_bias": per_head(full(f"{b}.ssm_dt.bias")),
                "linear_attn.A_log": torch.log(-per_head(full(f"{b}.ssm_a"))),
                "linear_attn.norm.weight": full(f"{b}.ssm_norm.weight"),
                "linear_attn.out_proj.weight": tiled_to_grouped(
                    full(f"{b}.ssm_out.weight"), 1, cfg.linear_value_head_dim),
            })
        else:
            sd.update({
                "self_attn.q_proj.weight": full(f"{b}.attn_q.weight"),
                "self_attn.k_proj.weight": full(f"{b}.attn_k.weight"),
                "self_attn.v_proj.weight": full(f"{b}.attn_v.weight"),
                "self_attn.o_proj.weight": full(f"{b}.attn_output.weight"),
                "self_attn.q_norm.weight": gain(f"{b}.attn_q_norm.weight"),
                "self_attn.k_norm.weight": gain(f"{b}.attn_k_norm.weight"),
                "self_attn.indexer.index_qk_proj.weight": torch.cat(
                    [full(f"{b}.indexer.q_proj.weight"), full(f"{b}.indexer.k_proj.weight")]),
                "self_attn.indexer.q_layernorm.weight": gain(f"{b}.indexer.q_norm.weight"),
                "self_attn.indexer.k_layernorm.weight": gain(f"{b}.indexer.k_norm.weight"),
            })
        if f"{b}.ple_key.weight" in tensors:
            sd.update({
                "ple.key_proj.weight": full(f"{b}.ple_key.weight"),
                "ple.value_proj.weight": full(f"{b}.ple_value.weight"),
                "ple.norm_key.weight": gain(f"{b}.ple_norm_key.weight"),
                "ple.norm_query.weight": gain(f"{b}.ple_norm_query.weight"),
                "ple.norm_conv.weight": gain(f"{b}.ple_norm_conv.weight"),
                "ple.conv1d.weight": full(f"{b}.ple_conv1d.weight").unsqueeze(1),
            })
        sd.update({
            "mlp.gate.weight": full(f"{b}.ffn_gate_inp.weight"),
            "mlp.shared_expert.gate_proj.weight": full(f"{b}.ffn_gate_shexp.weight"),
            "mlp.shared_expert.up_proj.weight": full(f"{b}.ffn_up_shexp.weight"),
            "mlp.shared_expert.down_proj.weight": full(f"{b}.ffn_down_shexp.weight"),
            "mlp.shared_expert_gate.weight": full(f"{b}.ffn_gate_inp_shexp.weight").reshape(1, -1),
        })
        sd.update(hc("attn_hyper_connection", f"{b}.hc_attn"))
        sd.update(hc("mlp_hyper_connection", f"{b}.hc_ffn"))
        return sd

    # ── the model, materialized one layer at a time ────────────────────────
    class Rows(torch.nn.Module):
        """An embedding table read row by row from the GGUF."""

        def __init__(self, name):
            super().__init__()
            self.name = name
            self.weight = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

        def forward(self, ids):
            uniq, inv = np.unique(ids.cpu().numpy().reshape(-1), return_inverse=True)
            return rows(self.name, uniq)[torch.from_numpy(inv)].reshape(*ids.shape, -1)

    with torch.device("meta"):
        model = Qwen4MoeTextModel(cfg)
    model.embed_tokens = Rows("token_embd.weight")
    model.rotary_emb = type(model.rotary_emb)(config=cfg)
    model.hyper_connection_mixer.to_empty(device="cpu")
    model.hyper_connection_mixer.load_state_dict({
        "hc_norm.weight": gain("output_hc_norm.weight"),
        "input_mix_weight_down.weight": full("output_hc_down.weight"),
        "input_mix_weight_up.weight": full("output_hc_up.weight"),
    })

    def check_ple_constants(emb):
        want = {
            "layer_multipliers": "qwen4exp.ple.layer_multipliers",
            "ngram_heads_offsets": "qwen4exp.ple.head_offsets",
            "ngram_heads_vocab_sizes": "qwen4exp.ple.head_vocab_sizes",
        }
        for attr, key in want.items():
            got = [int(x) for x in getattr(emb, attr).tolist()]
            gg = [int(x) for x in meta[key].contents()]
            if got != gg:
                raise SystemExit(f"PLE {attr}: transformers {got} != GGUF {gg}")

    picked = {}

    def load_layer(layer, _args, _kwargs=None):
        i = layer.idx
        t0 = time.time()
        sd = layer_state(i)
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = Rows("per_layer_token_embd.weight")
        layer.to_empty(device="cpu")
        missing, unexpected = layer.load_state_dict(sd, strict=False)
        missing = [k for k in missing if not k.startswith(("mlp.experts.", "ple.ple_embedding."))]
        if missing or unexpected:
            raise SystemExit(f"layer {i}: missing {missing}, unexpected {unexpected}")
        if layer.ple is not None:
            emb = layer.ple.ple_embedding
            emb.layer_multipliers.copy_(hf._build_layer_multipliers(
                emb.unigram_vocab_size, emb.ngram_size, emb.ple_layer_index, emb.seed))
            emb.ngram_heads_vocab_sizes.copy_(torch.tensor(emb.head_vocab_sizes))
            emb.ngram_heads_offsets.copy_(torch.tensor(emb.head_offsets))
            check_ple_constants(emb)
        layer.load_s = time.time() - t0

    def load_experts(experts, args_):
        _, top_k_index, _ = args_
        i = experts.idx
        hit = sorted(set(int(e) for e in top_k_index.reshape(-1).tolist()))
        picked[i] = picked.get(i, set()) | set(hit)
        for e in hit:
            experts.gate_up_proj[e] = torch.cat([
                expert(f"blk.{i}.ffn_gate_exps.weight", e),
                expert(f"blk.{i}.ffn_up_exps.weight", e),
            ])
            experts.down_proj[e] = expert(f"blk.{i}.ffn_down_exps.weight", e)

    def drop_layer(layer, _args, _out):
        layer.to("meta")
        print(f"  layer {layer.idx:2d} ({cfg.layer_types[layer.idx]}) "
              f"load {layer.load_s:.1f}s, {len(picked.get(layer.idx, ()))} experts", flush=True)

    # The gap between the k-th and (k+1)-th router probability per (layer,
    # position): a gap at rounding level means either side may pick the other
    # expert, and that difference then carries through the recurrent state.
    margins = []

    def router_margin(gate, _args, out):
        probs = torch.softmax(out[0].float(), dim=-1).sort(dim=-1, descending=True).values
        k = cfg.num_experts_per_tok
        margins.append((gate.idx, (probs[:, k - 1] - probs[:, k]).numpy()))

    for i, layer in enumerate(model.layers):
        layer.idx = i
        layer.mlp.gate.idx = i
        layer.mlp.gate.register_forward_hook(router_margin)
        layer.mlp.experts.idx = i
        layer.register_forward_pre_hook(load_layer)
        layer.mlp.experts.register_forward_pre_hook(load_experts)
        layer.register_forward_hook(drop_layer)

    # ── run and compare ────────────────────────────────────────────────────
    rlx = Path(args.rlx)
    ids = [int(x) for x in (rlx / "ids.txt").read_text().split(",")]
    positions = [int(x) for x in (rlx / "positions.txt").read_text().split(",")]
    vocab = cfg.vocab_size
    ours = np.fromfile(rlx / "logits.f32", dtype="<f4").reshape(len(positions), vocab)

    print(f"reference forward over {len(ids)} tokens", flush=True)
    t0 = time.time()
    hidden = model(input_ids=torch.tensor([ids])).last_hidden_state[0]
    print(f"trunk {time.time() - t0:.0f}s; lm head", flush=True)
    w = full("output.weight")
    ref = (hidden[positions] @ w.T).numpy()
    np.save(rlx / "reference_logits.npy", ref)

    def log_softmax(x):
        x = x - x.max(-1, keepdims=True)
        return x - np.log(np.exp(x).sum(-1, keepdims=True))

    worst_rel = 0.0
    top1 = 0
    print(f"{'pos':>4} {'rel_l2':>9} {'max_abs':>8} {'cos':>10} {'kl':>9} {'top1':>13} top5")
    for row, p in enumerate(positions):
        a, b = ours[row].astype(np.float64), ref[row].astype(np.float64)
        rel = np.linalg.norm(a - b) / np.linalg.norm(b)
        cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
        lb, la = log_softmax(b), log_softmax(a)
        kl = float((np.exp(lb) * (lb - la)).sum())
        ta, tb = int(a.argmax()), int(b.argmax())
        t5a, t5b = set(np.argsort(-a)[:5]), set(np.argsort(-b)[:5])
        top1 += ta == tb
        worst_rel = max(worst_rel, rel)
        print(f"{p:4d} {rel:9.2e} {np.abs(a - b).max():8.4f} {cos:10.7f} {kl:9.2e} "
              f"{ta:6d}/{tb:6d} {len(t5a & t5b)}/5")
    print(f"top-1 agreement {top1}/{len(positions)}, worst relative L2 {worst_rel:.2e}")
    gaps = sorted((float(g[p]), layer, p) for layer, g in margins for p in range(len(ids)))
    print("closest router decisions (top-k gap, layer, position):",
          ", ".join(f"{g:.1e} L{layer} p{p}" for g, layer, p in gaps[:5]))


if __name__ == "__main__":
    main()
