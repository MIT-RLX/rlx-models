#!/usr/bin/env python3
# RLX — versatile ML compiler + runtime.
# SPDX-License-Identifier: GPL-3.0-only
"""Reference for `rlx-voltron`: a tiny random Voltron (an LFM3 text model plus
the Voltron conditional n-gram memory), written in the published layouts, and
its logits at every position computed in float32 torch.

This is a transcription of `modeling_lfm3.py` (Lfm3ForCausalLM, text only)
and `voltron_ngram.py` (NgramEmbedding + VoltronNgramPLE) from
`Akahsizrr/voltron-1.2-mini`, read as a specification; it imports neither.

Writes, under OUT:
  model/config.json, model/model.safetensors   (HF Lfm3ForCausalLM names)
  model/ngram_mmap/dense_meta.pt, layer_{m}_embed.pt, manifest.json
                                                (voltron_ngram.save_ngram_mmap_dir layout)
  reference.json   ids, logits per position with and without the n-gram memory

With --weights DIR (the real release: model.safetensors + ngram_mmap/), no
model is written: the release is read as data (safetensors, and the .pt
tables with torch.load(weights_only=True, mmap=True)), and reference.json holds
the logits of --ids at the last --keep positions.

Usage:  python scripts/voltron_reference.py --out /tmp/voltron-ref
        python scripts/voltron_reference.py --out /tmp/voltron-real \
            --weights weights/lm/voltron-1.2-mini --ids 124894,1,2,3
"""

import argparse
import json
import math
import os

import torch
from safetensors.torch import save_file

MASK64 = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15
M1 = 0xBF58476D1CE4E5B9
M2 = 0x94D049BB133111EB
PRIME_1 = 0x9E3779B1


def splitmix64(v):
    v = (v + GAMMA) & MASK64
    v = ((v ^ (v >> 30)) * M1) & MASK64
    v = ((v ^ (v >> 27)) * M2) & MASK64
    return (v ^ (v >> 31)) & MASK64


def layer_multipliers(vocab, ngram, layer_index, seed):
    half = max(1, ((1 << 63) - 1) // max(vocab, 1) // 2)
    base = seed + PRIME_1 * layer_index
    return [2 * (splitmix64((base + GAMMA * (i + 1)) & MASK64) % half) + 1 for i in range(ngram)]


def is_prime(v):
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    return all(v % d for d in range(3, math.isqrt(v) + 1, 2))


def nth_prime_after(start, n):
    p = start
    for _ in range(n):
        p += 1
        while not is_prime(p):
            p += 1
    return p


def rms(x, w=None, eps=1e-5):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y if w is None else y * w


# ── the model ──────────────────────────────────────────────────────────────

CFG = dict(
    model_type="lfm3",
    architectures=["Lfm3ForCausalLM"],
    vocab_size=300,
    hidden_size=64,
    intermediate_size=96,
    num_hidden_layers=6,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    conv_L_cache=7,
    conv_bias=False,
    norm_eps=1e-5,
    sliding_window=5,
    use_sandwich_norm=True,
    tie_word_embeddings=False,
    eos_token_id=299,
    pad_token_id=298,
    bos_token_id=1,
    layer_types=["conv", "conv", "full_attention", "conv", "sliding_attention", "full_attention"],
    rope_parameters={
        "full_attention": {"rope_theta": 1000000.0, "rope_type": "default", "partial_rotary_factor": 0.5},
        "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
    },
)

NGRAMS = [
    dict(hidden_size=64, vocab_size=300, ngram_size=3, heads_per_ngram=2, embed_dim=16,
         base_bucket=53, inject_layer=2, conv_kernel=4, conv_dilation=2, layer_index=0,
         seed=7, eos_token_id=299, pad_token_id=298, norm_eps=1e-5, use_domain_gate=True),
    dict(hidden_size=64, vocab_size=300, ngram_size=3, heads_per_ngram=2, embed_dim=16,
         base_bucket=53, inject_layer=4, conv_kernel=4, conv_dilation=2, layer_index=1,
         seed=7, eos_token_id=299, pad_token_id=298, norm_eps=1e-5, use_domain_gate=True),
]


def make_weights(g):
    c = CFG
    h, f, v = c["hidden_size"], c["intermediate_size"], c["vocab_size"]
    nh, nkv, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    r = lambda *s, sc=0.3: torch.randn(*s, generator=g) * sc
    gain = lambda n: 1.0 + torch.randn(n, generator=g) * 0.1
    w = {"model.embed_tokens.weight": r(v, h, sc=1.0), "model.embedding_norm.weight": gain(h),
         "lm_head.weight": r(v, h)}
    for i, t in enumerate(c["layer_types"]):
        p = f"model.layers.{i}."
        for n in ["operator_norm", "ffn_norm", "post_operator_norm", "post_ffn_norm"]:
            w[p + n + ".weight"] = gain(h)
        w[p + "feed_forward.w1.weight"] = r(f, h)
        w[p + "feed_forward.w3.weight"] = r(f, h)
        w[p + "feed_forward.w2.weight"] = r(h, f)
        if t == "conv":
            w[p + "conv.in_proj.weight"] = r(3 * h, h)
            w[p + "conv.conv.weight"] = r(h, 1, c["conv_L_cache"])
            w[p + "conv.out_proj.weight"] = r(h, h)
        else:
            a = p + "self_attn."
            w[a + "q_proj.weight"] = r(nh * hd, h)
            w[a + "k_proj.weight"] = r(nkv * hd, h)
            w[a + "v_proj.weight"] = r(nkv * hd, h)
            w[a + "o_proj.weight"] = r(h, nh * hd)
            w[a + "q_norm.weight"] = gain(hd)
            w[a + "k_norm.weight"] = gain(hd)
            w[a + "gate_proj.weight"] = r(nh, h)
    return w


def make_ngram(g, cfg):
    n_heads = (cfg["ngram_size"] - 1) * cfg["heads_per_ngram"]
    hd = cfg["embed_dim"] // n_heads
    sizes, offsets, total = [], [], 0
    for k in range(n_heads):
        p = nth_prime_after(cfg["base_bucket"] - 1, cfg["layer_index"] * n_heads + k + 1)
        sizes.append(p)
        offsets.append(total)
        total += p
    rows = math.ceil(total / 128) * 128
    h, e = cfg["hidden_size"], cfg["embed_dim"]
    r = lambda *s, sc=0.3: torch.randn(*s, generator=g) * sc
    gain = lambda n: 1.0 + torch.randn(n, generator=g) * 0.1
    embed = {
        "table.weight": r(rows, hd, sc=1.0),
        "head_vocab_sizes": torch.tensor(sizes, dtype=torch.long),
        "head_offsets": torch.tensor(offsets, dtype=torch.long),
        "layer_multipliers": torch.tensor(
            layer_multipliers(cfg["vocab_size"], cfg["ngram_size"], cfg["layer_index"], cfg["seed"]),
            dtype=torch.long),
    }
    dense = {
        "key_proj.weight": r(h, e), "value_proj.weight": r(h, e),
        "norm_key.weight": gain(h), "norm_query.weight": gain(h),
        "conv.weight": r(h, 1, cfg["conv_kernel"]),
        "domain_norm.weight": gain(h), "domain_gate.weight": r(1, h), "domain_gate.bias": torch.tensor([0.5]),
    }
    return embed, dense


def ngram_ids(cfg, embed, ids):
    """NgramEmbedding: table row indices `[L, n_heads]` for a whole sequence."""
    n, eos, pad = cfg["ngram_size"], cfg["eos_token_id"], cfg["pad_token_id"]
    ids = torch.tensor(ids, dtype=torch.long)[None]
    T = ids.shape[1]
    pos = torch.arange(T)
    bnd = (ids == eos) | (ids == pad)
    bnd_pos = torch.where(bnd, pos, torch.full((), -1))
    prev = torch.cummax(bnd_pos, dim=1).values
    seg_start = torch.cat([torch.full((1, 1), -1), prev[:, :-1]], dim=1) + 1
    in_seg = pos[None] - seg_start
    shifted = []
    for s in range(n):
        src = pos - s
        g = ids.gather(1, src.clamp_min(0)[None])
        ok = (in_seg >= s) & (src[None] >= 0)
        shifted.append(torch.where(ok, g, torch.full((), eos)))
    m, vs, off = embed["layer_multipliers"], embed["head_vocab_sizes"], embed["head_offsets"]
    hpn = cfg["heads_per_ngram"]
    blocks = []
    for order in range(2, n + 1):
        lo, hi = (order - 2) * hpn, (order - 1) * hpn
        mixed = shifted[0] * m[0]
        for p in range(1, order):
            mixed = torch.bitwise_xor(mixed, shifted[p] * m[p])
        blocks.append(torch.remainder(mixed[..., None], vs[lo:hi].view(1, 1, -1)) + off[lo:hi].view(1, 1, -1))
    return torch.cat(blocks, -1)[0]


def ngram_extra(cfg, embed, dense, h, ids):
    """VoltronNgramPLE.extra over a whole sequence `h` `[L, H]`."""
    idx = ngram_ids(cfg, embed, ids)
    emb = embed["table.weight"][idx].flatten(-2)
    eps, H = cfg["norm_eps"], cfg["hidden_size"]
    k = rms(emb @ dense["key_proj.weight"].T, dense["norm_key.weight"], eps)
    v = emb @ dense["value_proj.weight"].T
    q = rms(h, dense["norm_query.weight"], eps)
    raw = (k * q).sum(-1, keepdim=True) / math.sqrt(H)
    raw = raw.abs().clamp_min(1e-6).sqrt() * raw.sign()
    alpha = torch.sigmoid(raw)
    dom = torch.sigmoid(rms(h, dense["domain_norm.weight"], eps) @ dense["domain_gate.weight"].T
                        + dense["domain_gate.bias"])
    alpha = alpha * dom
    gated = alpha * v
    is_pad = (torch.tensor(ids) == cfg["pad_token_id"])[:, None]
    gated = gated.masked_fill(is_pad, 0)
    x = gated.T[None]                                     # [1, H, L]
    pad = (cfg["conv_kernel"] - 1) * cfg["conv_dilation"]
    out = torch.nn.functional.conv1d(torch.nn.functional.pad(x, (pad, 0)), dense["conv.weight"],
                                     dilation=cfg["conv_dilation"], groups=H)
    return torch.nn.functional.silu(out)[0].T


def rope(theta, partial, hd, L):
    angles = int(partial * hd) // 2
    inv = 1.0 / (theta ** (torch.arange(0, 2 * angles, 2, dtype=torch.float64) / hd))
    inv = torch.cat([inv, torch.zeros(hd // 2 - angles, dtype=torch.float64)])
    f = torch.arange(L, dtype=torch.float64)[:, None] * inv[None]
    emb = torch.cat([f, f], -1)
    return emb.cos().float(), emb.sin().float()


def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat([-b, a], dim=-1)


def forward(w, ids, ngrams=None):
    c = CFG
    eps, L = c["norm_eps"], len(ids)
    nh, nkv, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    x = w["model.embed_tokens.weight"][torch.tensor(ids)]
    for i, t in enumerate(c["layer_types"]):
        p = f"model.layers.{i}."
        n = rms(x, w[p + "operator_norm.weight"], eps)
        if t == "conv":
            B, C, xx = (n @ w[p + "conv.in_proj.weight"].T).T.chunk(3, dim=0)
            k = c["conv_L_cache"]
            y = torch.nn.functional.conv1d(torch.nn.functional.pad((B * xx)[None], (k - 1, 0)),
                                           w[p + "conv.conv.weight"], groups=c["hidden_size"])[0]
            m = (C * y).T @ w[p + "conv.out_proj.weight"].T
        else:
            a = p + "self_attn."
            q = rms((n @ w[a + "q_proj.weight"].T).view(L, nh, hd), w[a + "q_norm.weight"], eps)
            kk = rms((n @ w[a + "k_proj.weight"].T).view(L, nkv, hd), w[a + "k_norm.weight"], eps)
            v = (n @ w[a + "v_proj.weight"].T).view(L, nkv, hd)
            rp = c["rope_parameters"][t]
            cos, sin = rope(rp["rope_theta"], rp.get("partial_rotary_factor", 1.0), hd, L)
            q = q * cos[:, None] + rotate_half(q) * sin[:, None]
            kk = kk * cos[:, None] + rotate_half(kk) * sin[:, None]
            rep = nh // nkv
            kk, v = kk.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
            s = torch.einsum("qhd,khd->hqk", q, kk) * hd ** -0.5
            qi, ki = torch.arange(L)[:, None], torch.arange(L)[None]
            ok = ki <= qi
            if t == "sliding_attention":
                ok = ok & (ki > qi - c["sliding_window"])
            s = s.masked_fill(~ok, float("-inf"))
            o = torch.einsum("hqk,khd->qhd", s.softmax(-1), v)
            o = o * torch.sigmoid(n @ w[a + "gate_proj.weight"].T)[..., None]
            m = o.reshape(L, nh * hd) @ w[a + "o_proj.weight"].T
        m = rms(m, w[p + "post_operator_norm.weight"], eps)
        x = x + m
        f = rms(x, w[p + "ffn_norm.weight"], eps)
        f = (torch.nn.functional.silu(f @ w[p + "feed_forward.w1.weight"].T)
             * (f @ w[p + "feed_forward.w3.weight"].T)) @ w[p + "feed_forward.w2.weight"].T
        x = x + rms(f, w[p + "post_ffn_norm.weight"], eps)
        for cfg, embed, dense in ngrams or []:
            if cfg["inject_layer"] == i:
                x = x + ngram_extra(cfg, embed, dense, x, ids)
    x = rms(x, w["model.embedding_norm.weight"], eps)
    return x @ w["lm_head.weight"].T


def real(a):
    """The published release, read as data, and logits at the last positions."""
    from safetensors.torch import load_file
    global CFG
    with open(os.path.join(a.weights, "config.json")) as f:
        CFG = json.load(f)
    w = {k: v.float() for k, v in load_file(os.path.join(a.weights, "model.safetensors")).items()}
    nd = os.path.join(a.weights, "ngram_mmap")
    with open(os.path.join(nd, "manifest.json")) as f:
        configs = json.load(f)["configs"]
    dense = torch.load(os.path.join(nd, "dense_meta.pt"), map_location="cpu",
                       weights_only=True)["dense_state_dicts"]
    mods = []
    for m, cfg in enumerate(configs):
        embed = torch.load(os.path.join(nd, f"layer_{m}_embed.pt"), map_location="cpu",
                           weights_only=True, mmap=True)
        embed = {k: (v.float() if v.is_floating_point() else v) for k, v in embed.items()}
        mods.append((cfg, embed, {k: v.float() for k, v in dense[m].items()}))
    ids = [int(x) for x in a.ids.split(",")]
    keep = list(range(max(0, len(ids) - a.keep), len(ids)))
    with torch.no_grad():
        full = forward(w, ids, mods)
        bare = forward(w, ids)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "reference.json"), "w") as f:
        json.dump({"ids": ids, "positions": keep, "logits": full[keep].tolist(),
                   "logits_backbone": bare[keep].tolist()}, f)
    print("wrote", a.out, "| top-1 at the last position:", int(full[-1].argmax()),
          "| n-gram delta:", float((full[-1] - bare[-1]).abs().max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights", help="the real release directory (read, not written)")
    ap.add_argument("--ids", help="comma-separated token ids (with --weights)")
    ap.add_argument("--keep", type=int, default=3, help="positions recorded (with --weights)")
    a = ap.parse_args()
    if a.weights:
        return real(a)
    torch.manual_seed(a.seed)
    g = torch.Generator().manual_seed(a.seed)
    w = make_weights(g)
    mods = [(cfg, *make_ngram(g, cfg)) for cfg in NGRAMS]

    model = os.path.join(a.out, "model")
    nd = os.path.join(model, "ngram_mmap")
    os.makedirs(nd, exist_ok=True)
    with open(os.path.join(model, "config.json"), "w") as f:
        json.dump(CFG, f, indent=1)
    save_file({k: v.contiguous() for k, v in w.items()}, os.path.join(model, "model.safetensors"))
    for m, (cfg, embed, dense) in enumerate(mods):
        torch.save(embed, os.path.join(nd, f"layer_{m}_embed.pt"))
    torch.save({"configs": NGRAMS, "dense_state_dicts": [d for _, _, d in mods], "meta": {}},
               os.path.join(nd, "dense_meta.pt"))
    with open(os.path.join(nd, "manifest.json"), "w") as f:
        json.dump({"configs": NGRAMS, "meta": {}}, f, indent=1)

    # Ordinary tokens, an end-of-sequence mid-way (the n-gram windows reset
    # there) and a pad token (its n-gram residual is zeroed).
    ids = [5, 17, 42, 17, 42, 9, 299, 42, 17, 3, 3, 3, 298, 120, 7, 7, 250, 11, 64, 42,
           17, 42, 5, 299, 1, 2, 3, 4, 5, 6, 7, 8, 42, 17, 42, 9, 77, 66, 55, 44]
    with torch.no_grad():
        full = forward(w, ids, mods)
        bare = forward(w, ids)
    with open(os.path.join(a.out, "reference.json"), "w") as f:
        json.dump({"ids": ids, "positions": list(range(len(ids))), "logits": full.tolist(),
                   "logits_backbone": bare.tolist()}, f)
    print("wrote", a.out, "| n-gram delta at the last position:",
          float((full[-1] - bare[-1]).abs().max()))


if __name__ == "__main__":
    main()
