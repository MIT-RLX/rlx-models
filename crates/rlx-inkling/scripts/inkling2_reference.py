#!/usr/bin/env python3
"""Plain-torch reference for Inkling 2 (`inkling2` / `inkling2_loop`) text logits.

Layers follow transformers `models/inkling2/modular_inkling2.py`; the looped
core follows llama.cpp `src/models/inkling2-loop.cpp` (transformers has no loop
model). Reads the released raw checkpoint names (`model.llm.*`), including
ModelOpt NVFP4 / MXFP8 expert banks, dequantized exactly as llama.cpp's
`conversion/inkling2.py` does.

    # tiny random checkpoint (raw names) + its reference logits
    python3 -I inkling2_reference.py make-tiny OUT [--quant-experts]
    python3 -I inkling2_reference.py run OUT --ids 1,2,3 [--out OUT/reference.json]

`run` writes every position's logits (row t = logits after the first t+1 ids).
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

DT = torch.float64


# ---------------------------------------------------------------------------
# config


class Cfg:
    def __init__(self, raw):
        t = raw.get("text_config", raw)
        self.raw = raw
        self.hidden = t["hidden_size"]
        self.layers = t["num_hidden_layers"]
        self.vocab = t["vocab_size"]
        self.unpadded = t.get("unpadded_vocab_size", self.vocab)
        self.heads = t["num_attention_heads"]
        self.kv = t["num_key_value_heads"]
        self.hd = t["head_dim"]
        self.swa_heads = t.get("swa_num_attention_heads", self.heads)
        self.swa_kv = t.get("swa_num_key_value_heads", self.kv)
        self.swa_hd = t.get("swa_head_dim", self.hd)
        self.d_rel = t["d_rel"]
        self.rel_extent = t["rel_extent"]
        self.window = t["sliding_window_size"]
        self.conv_k = t.get("sconv_kernel_size", t.get("conv_kernel_size", 4))
        self.block = t["n_layers_per_attn_res_block"]
        self.experts = t["n_routed_experts"]
        self.topk = t["num_experts_per_tok"]
        self.inter = t.get("moe_intermediate_size", t.get("intermediate_size"))
        self.route_scale = t["route_scale"]
        self.gate_cap = t["mlp_gate_softcap"]
        self.up_cap = t["mlp_up_softcap"]
        self.logit_cap = t["final_logit_softcapping"]
        self.qk_clip = t["qk_l2_clip_threshold"]
        self.rel_clip = t["rel_l2_clip_threshold"]
        self.eps = t["rms_norm_eps"]
        self.floor = t["log_scaling_n_floor"]
        self.alpha = t["log_scaling_alpha"]
        local = t.get("local_layer_ids")
        if t.get("layer_types"):
            self.swa = [x == "hybrid_sliding" for x in t["layer_types"]]
        else:
            self.swa = [i in local for i in range(self.layers)]
        self.loop = t.get("loop_config")

    def heads_of(self, l):
        if self.swa[l]:
            return self.swa_heads, self.swa_kv, self.swa_hd
        return self.heads, self.kv, self.hd


# ---------------------------------------------------------------------------
# checkpoint reading (raw names) with ModelOpt expert dequant

E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=DT)


def e4m3_table():
    codes = np.arange(256, dtype=np.uint8)
    exponent = ((codes & 0x7F) >> 3).astype(np.int32)
    mantissa = (codes & 7).astype(np.float64)
    values = np.where(exponent == 0, np.ldexp(mantissa, -9), np.ldexp(1 + mantissa / 8, exponent - 7))
    values = np.where(codes & 0x80, -values, values)
    values[(codes & 0x7F) == 0x7F] = np.nan
    return torch.tensor(values, dtype=DT)


E4M3 = e4m3_table()


def dequant_expert(sd, name, e):
    """[rows, cols] float of expert `e` of a w13/w2 bank: float, NVFP4
    (amax/denominator) or MXFP8."""
    w = sd[name][e]
    if w.dtype.is_floating_point and w.element_size() > 1:
        return w.to(DT)
    scale = sd[name + "_scale"][e]
    if (name + "_amax") in sd:  # NVFP4: uint8 nibbles + e4m3 per-16 scale + per-expert amax / denominator
        packed = w.view(torch.uint8).to(torch.long)
        vals = torch.empty(*packed.shape[:-1], packed.shape[-1] * 2, dtype=DT)
        vals[..., 0::2] = E2M1[packed & 15]
        vals[..., 1::2] = E2M1[packed >> 4]
        s = E4M3[scale.view(torch.uint8).to(torch.long)]
        vals = (vals.view(*vals.shape[:-1], -1, 16) * s[..., None]).view(vals.shape)
        amax = sd[name + "_amax"].reshape(-1)[e].to(DT)
        den = sd[name + "_outer_scale_denominator"].reshape(-1)[0].to(DT)
        return vals * (amax / den)
    # MXFP8: e4m3 values + ue8m0 per-32 scale
    vals = E4M3[w.view(torch.uint8).to(torch.long)]
    s = torch.ldexp(torch.ones(scale.shape, dtype=DT), scale.view(torch.uint8).to(torch.long) - 127)
    return (vals.view(*vals.shape[:-1], -1, 32) * s[..., None]).view(vals.shape)


class Bank:
    """Experts of one bank, dequantized on first use (a real bank is GBs in f64)."""

    def __init__(self, sd, name):
        self.sd, self.name, self.cache = sd, name, {}

    def __getitem__(self, e):
        e = int(e)
        if e not in self.cache:
            self.cache[e] = dequant_expert(self.sd, self.name, e)
        return self.cache[e]


class Weights:
    def __init__(self, path):
        sd = {}
        files = sorted(f for f in os.listdir(path) if f.endswith(".safetensors") and f != "mtp.safetensors")
        for f in files:
            sd.update(load_file(os.path.join(path, f)))
        self.sd = sd

    def __call__(self, name):
        return self.sd["model.llm." + name].to(DT)

    def has(self, name):
        return ("model.llm." + name) in self.sd

    def bank(self, name):
        return Bank(self.sd, "model.llm." + name)

    def rows(self, name, ids):
        return self.sd["model.llm." + name][ids].to(DT)


# ---------------------------------------------------------------------------
# math


def rms(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def l2clip(x, thr, scale=None):
    if scale is not None:
        x = x * scale
    n = x.norm(dim=-1, keepdim=True)
    return x * (thr / (n + 1e-6)).clamp(max=1.0)


def softcap(x, c):
    return torch.tanh(x / c) * c


def mix(blocks, cur, q):
    """Depth attention: q [n_q, D] over rms-normed [blocks..., cur]; returns [T, n_q, D]."""
    s = rms(torch.stack(blocks + [cur], dim=-2))  # [T, n, D]
    scores = torch.einsum("qd,tnd->tqn", q, s) / math.sqrt(s.shape[-1])
    return torch.einsum("tqn,tnd->tqd", scores.softmax(-1), s)


def short_conv(x, w):
    """Causal depthwise conv, torch layout w [C, K] (w[:, K-1] weights the current token)."""
    t, k = x.shape[0], w.shape[1]
    xp = torch.cat([x.new_zeros(k - 1, x.shape[1]), x], 0)
    out = sum(w[:, j] * xp[j : j + t] for j in range(k))
    return (out + x) / math.sqrt(k + 1)


def dynamic_conv(x, static_kc, dyn, heads):
    """static_kc [K, C] (row = backward lag); dyn [T, heads*K]; per-head per-token extra taps."""
    t, c = x.shape
    k = static_kc.shape[0]
    xp = torch.cat([x.new_zeros(k - 1, c), x], 0)
    dyn = dyn.view(t, heads, k)
    out = torch.zeros_like(x)
    for lag in range(k):
        window = xp[k - 1 - lag : k - 1 - lag + t]  # token t - lag
        w = static_kc[lag][None, :] + dyn[:, :, lag].repeat_interleave(c // heads, dim=1)
        out = out + w * window
    return (out + x) / math.sqrt(2 * k + 1)


def control(w, layer, kind, cur, msg):
    p = f"layers.{layer}.controllers.{kind}."
    g = torch.cat([rms(cur), rms(msg)], -1) @ w(p + "down_weight").T
    gain = torch.tanh(g @ w(p + "gain_weight").T)
    forget = torch.tanh(g @ w(p + "forget_weight").T)
    return cur - forget * cur + gain * msg


def attention(cfg, w, l, xq, xk, xv, tau):
    t = xq.shape[0]
    h, kv, hd = cfg.heads_of(l)
    p = f"layers.{l}.attn."
    full = not cfg.swa[l]
    q = xq @ w(p + "wq_du.weight").T
    k = xk @ w(p + "wk_dv.weight").T
    v = xv @ w(p + "wv_dv.weight").T
    if full:
        k = dynamic_conv(k, w(p + "k_sconv.static_w"), xk @ w(p + "k_sconv.weight_proj").T, kv)
        v = dynamic_conv(v, w(p + "v_sconv.static_w"), xv @ w(p + "v_sconv.weight_proj").T, kv)
    else:
        k = short_conv(k, w(p + "k_sconv.weight")[:, 0, :])
        v = short_conv(v, w(p + "v_sconv.weight")[:, 0, :])
    r = xq @ w(p + "wr_du.weight").T
    q = l2clip(q.view(t, h, hd), cfg.qk_clip, w(p + "q_l2_clip.scale"))
    k = l2clip(k.view(t, kv, hd), cfg.qk_clip)
    v = rms(v.view(t, kv, hd), cfg.eps)
    r = l2clip(r.view(t, h, cfg.d_rel), cfg.rel_clip, w(p + "rel_l2_clip.scale"))
    if full:
        q = q * tau[:, None, None]
        r = r * tau[:, None, None]
    proj = w(p + "rel_logits_proj.proj")  # [d_rel, extent]
    extent = proj.shape[1]
    pos = torch.arange(t)
    dist = pos[:, None] - pos[None, :]
    rel = torch.einsum("thd,de->hte", r, proj)  # [h, t, extent]
    bias = rel.gather(-1, dist.clamp(0, extent - 1).expand(h, t, t))
    bias = bias.masked_fill((dist < 0) | (dist >= extent), 0.0)
    keep = dist >= 0
    if not full:
        keep = keep & (dist < cfg.window)
    group = h // kv
    kr = k.repeat_interleave(group, dim=1)
    vr = v.repeat_interleave(group, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q, kr) / math.sqrt(hd) + bias
    scores = scores.masked_fill(~keep, float("-inf"))
    sinks = (xq @ w(p + "attn_sink_proj.weight").T).T[:, :, None]  # [h, t, 1]
    probs = torch.cat([scores, sinks], -1).softmax(-1)[..., :-1]
    out = torch.einsum("hqk,khd->qhd", probs, vr).reshape(t, h * hd)
    out = out * torch.sigmoid(xq @ w(p + "gate_attn.weight").T)
    return out @ w(p + "wo_ud.weight").T


def moe(cfg, w, l, x):
    p = f"layers.{l}.mlp."
    logits = x @ w(p + "gate.weight").T
    scores = torch.sigmoid(logits)
    idx = torch.topk(scores + w(p + "gate.bias"), cfg.topk, dim=-1).indices
    wts = scores.gather(1, idx)
    wts = wts / (wts.sum(-1, keepdim=True) + 1e-20) * cfg.route_scale
    w13 = w.bank(p + "experts.w13_weight")  # [E, 2I, D], rows interleaved gate/up
    w2 = w.bank(p + "experts.w2_weight")  # [E, D, I]
    out = torch.zeros_like(x)
    for ti in range(x.shape[0]):
        for j in range(cfg.topk):
            e = idx[ti, j]
            gu = w13[e] @ x[ti]
            gate, up = gu[0::2], gu[1::2]
            a = softcap(gate, cfg.gate_cap) * torch.sigmoid(gate) * softcap(up, cfg.up_cap)
            out[ti] += wts[ti, j] * (w2[e] @ a)
    return out


def attn_queries(w, l):
    if l == 0:
        return None
    q = w(f"attn_res.attn_queries.{l - 1}")
    return q.view(-1, q.shape[-1])


def layer(cfg, w, l, cur, blocks, tau, msgs=None, ctrl_layer=None):
    inp = cur
    q = attn_queries(w, l)
    if q is None:
        ins = [cur, cur, cur]
    else:
        m = mix(blocks, cur, q)
        ins = [m[:, 0]] * 3 if cfg.swa[l] else [m[:, 0], m[:, 1], m[:, 2]]
    if msgs is not None:
        ins = [control(w, ctrl_layer, kind, ins[j], msgs[:, j]) for j, kind in enumerate(("attn", "k", "v"))]
    if cfg.swa[l]:
        g = w(f"layers.{l}.attn_norm.weight")
        ins = [rms(x, cfg.eps) * g for x in ins]
    else:
        ins = [rms(x, cfg.eps) * w(f"layers.{l}.{n}_input_norm.weight") for x, n in zip(ins, "qkv")]
    o = attention(cfg, w, l, ins[0], ins[1], ins[2], tau)
    o = short_conv(o, w(f"layers.{l}.attn_sconv.weight")[:, 0, :])
    if l % cfg.block == 0:
        blocks.append(inp)
        cur = o
    else:
        cur = inp + o
    ffn_inp = cur
    h = mix(blocks, cur, w(f"attn_res.mlp_queries.{l}").view(1, -1))[:, 0]
    if msgs is not None:
        h = control(w, ctrl_layer, "mlp", h, msgs[:, 3])
    h = rms(h, cfg.eps) * w(f"layers.{l}.mlp_norm.weight")
    h = moe(cfg, w, l, h)
    h = short_conv(h, w(f"layers.{l}.mlp_sconv.weight")[:, 0, :])
    return ffn_inp + h


def forward(cfg, w, ids, image_embeds=None, image_token=None):
    ids = torch.tensor(ids)
    t = len(ids)
    pos = torch.arange(t, dtype=DT)
    tau = 1.0 + cfg.alpha * torch.log(((pos + 1) / cfg.floor).clamp(min=1.0))
    cur = rms(w.rows("embed.weight", ids), cfg.eps) * w("embed_norm.weight")
    if image_embeds is not None:
        # Image features replace the placeholder rows as they are: the embedding
        # norm belongs to the token embedding module (Inkling2NormedEmbedding).
        mask = ids == image_token
        assert int(mask.sum()) == image_embeds.shape[0], "image token count != features"
        cur = cur.clone()
        cur[mask] = image_embeds
    blocks = []
    loop = cfg.loop
    start, end, passes = (loop["core_start"], loop["core_end"], loop["num_passes"]) if loop else (cfg.layers, cfg.layers, 1)
    for l in range(start):
        cur = layer(cfg, w, l, cur, blocks, tau)
    if loop:
        qs = w("middle_cycle_cross_pass_queries")
        kvq = w("middle_cycle_cross_pass_kv_queries")
        prelude, prelude_blocks = cur, list(blocks)
        for p in range(passes):
            msgs_bank = None
            if p > 0:
                msgs_bank = (blocks[len(prelude_blocks) + 1 :], cur)
                cur, blocks = prelude, list(prelude_blocks)
            for l in range(start, end):
                msgs = None
                if msgs_bank is not None:
                    i = l - start
                    q4 = torch.stack([qs[2 * i], kvq[2 * i], kvq[2 * i + 1], qs[2 * i + 1]])
                    msgs = mix(msgs_bank[0], msgs_bank[1], q4)
                cur = layer(cfg, w, l, cur, blocks, tau, msgs, l)
    for l in range(end, cfg.layers):
        cur = layer(cfg, w, l, cur, blocks, tau)
    h = mix(blocks, cur, w("attn_res.output_query").view(1, -1))[:, 0]
    h = rms(h, cfg.eps) * w("norm.weight")
    logits = softcap(h @ w("unembed.weight").T, cfg.logit_cap)
    return logits[:, : cfg.unpadded]


# ---------------------------------------------------------------------------
# vision tower (transformers Inkling2VisionModel, transcribed)


class VisionCfg:
    def __init__(self, raw):
        v = raw["vision_config"]
        self.hidden = v["hidden_size"]
        self.layers = v["num_hidden_layers"]
        self.heads = v["num_attention_heads"]
        self.inter = v.get("intermediate_size") or int(self.hidden * v.get("mlp_ratio", 4.0))
        self.patch = v.get("native_patch_size", v.get("patch_size"))
        self.merge = v.get("adapter_merge_size", v.get("spatial_merge_size"))
        self.grid = v["posemb_grid_size"]
        self.eps = v.get("layer_norm_eps", 1e-5)
        self.theta = 10000.0


def preprocess(img, vc):
    """uint8 [H, W, 3] → pixel_values [tokens, 40, 40, 3] in [-1, 1], (rows, cols)."""
    tile = vc.patch * vc.merge
    h, wd, _ = img.shape
    rows, cols = -(-h // tile), -(-wd // tile)
    x = torch.full((rows * tile, cols * tile, 3), -1.0, dtype=DT)  # pad −1 on the 0–255 scale
    x[:h, :wd] = torch.tensor(img, dtype=DT)
    x = (x / 255.0 - 0.5) / 0.5
    pv = x.reshape(rows, tile, cols, tile, 3).permute(0, 2, 1, 3, 4).reshape(rows * cols, tile, tile, 3)
    return pv, rows, cols


def axis_taps(index, size, side):
    src = (index.to(DT) + 0.5) * side / size - 0.5
    fl = torch.floor(src)
    off = torch.arange(0, 2)
    taps = (fl.long()[:, None] + off).clamp(0, side - 1)
    wts = (1 - (src[:, None] - fl[:, None] - off).abs()).clamp(min=0)
    return taps, wts


def layer_norm(x, w, b, eps):
    return F.layer_norm(x, (x.shape[-1],), w, b, eps)


def vision_forward(vc, w, pv, rows, cols):
    m, p, d = vc.merge, vc.patch, vc.hidden
    g = lambda name: w.sd["model." + name].to(DT)  # the tower lives under model.visual
    vb = "visual.backbone."
    patches = pv.reshape(-1, m, p, m, p, 3).transpose(2, 3).reshape(-1, p * p * 3)
    x = patches @ g(vb + "embeddings.patch_embedding.weight").T
    gh, gw = rows * m, cols * m
    n = gh * gw
    within = torch.arange(n)
    in_col, in_row = within % m, (within // m) % m
    block_col = (within // (m * m)) % (gw // m)
    block_row = within // (m * m * (gw // m))
    r, c = block_row * m + in_row, block_col * m + in_col
    ht, hw = axis_taps(r, gh, vc.grid)
    wt, ww = axis_taps(c, gw, vc.grid)
    table = g(vb + "embeddings.position_embedding")
    idx = (ht[:, :, None] * vc.grid + wt[:, None, :]).reshape(n, 4)
    wts = (hw[:, :, None] * ww[:, None, :]).reshape(n, 4)
    x = x + (table[idx] * wts[:, :, None]).sum(1)
    cls = g(vb + "embeddings.class_embedding") + g(vb + "embeddings.cls_position_embedding")
    x = torch.cat([cls[None], x])
    x = layer_norm(x, g(vb + "ln_pre.weight"), g(vb + "ln_pre.bias"), vc.eps)
    hd = d // vc.heads
    inv = 1.0 / (vc.theta ** (torch.arange(0, hd // 2, 2, dtype=DT) / (hd // 2)))
    pr = torch.cat([torch.zeros(1), (r + 1).to(DT)])
    pc = torch.cat([torch.zeros(1), (c + 1).to(DT)])
    ang = torch.cat([pc[:, None] * inv, pr[:, None] * inv], -1).repeat_interleave(2, dim=-1)
    cos, sin = ang.cos()[:, None], ang.sin()[:, None]

    def rot(t):
        t2 = t.view(*t.shape[:-1], -1, 2)
        return torch.stack((-t2[..., 1], t2[..., 0]), -1).flatten(-2)

    s = x.shape[0]
    for l in range(vc.layers):
        L = vb + f"layers.{l}."
        lin = lambda name, t: t @ g(L + name + ".weight").T + g(L + name + ".bias")
        h = layer_norm(x, g(L + "ln_1.weight"), g(L + "ln_1.bias"), vc.eps)
        q = lin("self_attn.q_proj", h).view(s, vc.heads, hd)
        k = lin("self_attn.k_proj", h).view(s, vc.heads, hd)
        v = lin("self_attn.v_proj", h).view(s, vc.heads, hd)
        q, k = q * cos + rot(q) * sin, k * cos + rot(k) * sin
        att = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(hd)
        o = torch.einsum("hqk,khd->qhd", att.softmax(-1), v).reshape(s, d)
        x = x + g(L + "ls_1.gamma") * lin("self_attn.out_proj", o)
        h = layer_norm(x, g(L + "ln_2.weight"), g(L + "ln_2.bias"), vc.eps)
        h = lin("mlp.c_proj", F.gelu(lin("mlp.c_fc", h)))
        x = x + g(L + "ls_2.gamma") * h
    ps = x[1:].reshape(-1, m * m * d)
    return F.gelu(ps @ g("visual.proj_in.weight").T) @ g("visual.proj_out.weight").T


def tiny_image():
    """A fixed 20 x 21 RGB image (pads to 3 x 3 tiles of the tiny 8-px tile)."""
    g = torch.Generator().manual_seed(7)
    return torch.randint(0, 256, (20, 21, 3), generator=g, dtype=torch.uint8).numpy()


# ---------------------------------------------------------------------------
# tiny checkpoint


def tiny_config():
    text = {
        "model_type": "inkling2_loop_text",
        "hidden_size": 64,
        "num_hidden_layers": 8,
        "vocab_size": 96,
        "unpadded_vocab_size": 90,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "swa_num_attention_heads": 4,
        "swa_num_key_value_heads": 2,
        "swa_head_dim": 16,
        "d_rel": 4,
        "rel_extent": 6,
        "sliding_window_size": 5,
        "sconv_kernel_size": 4,
        "n_layers_per_attn_res_block": 2,
        "local_layer_ids": [0, 2, 3, 5, 6],
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
        "n_shared_experts": 0,
        "intermediate_size": 64,
        "route_scale": 2.5,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "final_logit_softcapping": 30.0,
        "qk_l2_clip_threshold": 2.0,
        "rel_l2_clip_threshold": 1.5,
        "rms_norm_eps": 1e-6,
        "log_scaling_n_floor": 4,
        "log_scaling_alpha": 0.1,
        "use_gate_bias": True,
        "use_value_norm_no_gamma": True,
        "attn_res_normalize_values": True,
        "q_bias": False,
        "o_bias": False,
        "loop_config": {"core_start": 2, "core_end": 6, "num_passes": 3, "gate_rank": 8, "is_varloop": False},
    }
    return {
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "eos_token_id": 89,
        "image_token_id": 88,
        "text_config": text,
        "vision_config": {
            "model_type": "inkling2_vision",
            "text_hidden_size": 64,
            "native_patch_size": 4,
            "adapter_merge_size": 2,
            "projection_hidden_dim": 48,
            "projector_bias": False,
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "mlp_ratio": 2.0,
            "posemb_grid_size": 3,
            "layer_norm_eps": 1e-5,
        },
    }


def quantize_nvfp4(x):
    """x [E, rows, cols] → (packed u8 [E,rows,cols/2], e4m3 scale [E,rows,cols/16], amax [E], denom [1])."""
    e = x.shape[0]
    amax = x.abs().amax(dim=(1, 2)).float()
    den = torch.tensor([448.0 * 6.0], dtype=torch.float32)
    glob = (amax / den).to(DT)[:, None, None, None]
    g = x.view(*x.shape[:-1], -1, 16) / glob
    s = (g.abs().amax(-1) / 6.0).clamp(min=2.0**-9).float().to(torch.float8_e4m3fn)
    sf = s.to(DT)
    v = g / sf[..., None]
    mags = E2M1[:8]
    codes = (v.abs()[..., None] - mags).abs().argmin(-1) | (v < 0).long() * 8
    codes = codes.view(e, x.shape[1], -1)
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.uint8)
    return packed, s, amax, den


def quantize_mxfp8(x):
    g = x.view(*x.shape[:-1], -1, 32)
    ex = torch.ceil(torch.log2(g.abs().amax(-1).clamp(min=1e-30) / 448.0)).clamp(-127, 127)
    s = (ex + 127).to(torch.uint8)
    vals = (g / torch.ldexp(torch.ones_like(ex), ex.long())[..., None]).float().to(torch.float8_e4m3fn)
    return vals.view(x.shape), s


def bench_cache_config():
    """Inkling-2-Mini's cache geometry (48 slots of 8 x 128 K/V, 1024-row
    windows, full layers 5/11/17/23) with a tiny hidden size and MoE: for
    timing the cache traffic, not for parity."""
    c = tiny_config()
    t = c["text_config"]
    t.update(
        hidden_size=128,
        num_hidden_layers=24,
        num_attention_heads=8,
        num_key_value_heads=8,
        head_dim=128,
        swa_num_attention_heads=8,
        swa_num_key_value_heads=8,
        swa_head_dim=128,
        d_rel=16,
        rel_extent=256,
        sliding_window_size=1024,
        n_layers_per_attn_res_block=6,
        local_layer_ids=[l for l in range(24) if l not in (5, 11, 17, 23)],
        n_routed_experts=4,
        intermediate_size=64,
        log_scaling_n_floor=128,
    )
    t["loop_config"] = {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 8, "is_varloop": False}
    c["vision_config"]["text_hidden_size"] = 128
    return c


def make_tiny(out, quant, varloop=False, bench_cache=False):
    torch.manual_seed(0)
    cfg_raw = bench_cache_config() if bench_cache else tiny_config()
    cfg_raw["text_config"]["loop_config"]["is_varloop"] = varloop
    cfg = Cfg(cfg_raw)
    d, r = cfg.hidden, cfg.loop["gate_rank"]
    sd = {}

    def put(name, *shape, std=0.2, mean=0.0):
        sd["model.llm." + name] = (torch.randn(*shape) * std + mean).to(torch.bfloat16 if len(shape) > 1 else torch.float32)

    put("embed.weight", cfg.vocab, d, std=1.0)
    put("embed_norm.weight", d, std=0.1, mean=1.0)
    put("norm.weight", d, std=0.1, mean=1.0)
    put("unembed.weight", cfg.vocab, d, std=0.3)
    put("attn_res.output_query", d, std=0.5)
    for l in range(cfg.layers):
        h, kv, hd = cfg.heads_of(l)
        p = f"layers.{l}."
        a = p + "attn."
        put(a + "wq_du.weight", h * hd, d)
        put(a + "wk_dv.weight", kv * hd, d)
        put(a + "wv_dv.weight", kv * hd, d)
        put(a + "wo_ud.weight", d, h * hd)
        put(a + "wr_du.weight", h * cfg.d_rel, d)
        put(a + "gate_attn.weight", h * hd, d)
        put(a + "attn_sink_proj.weight", h, d)
        put(a + "q_l2_clip.scale", h, hd, std=0.1, mean=1.0)
        put(a + "rel_l2_clip.scale", h, cfg.d_rel, std=0.1, mean=1.0)
        put(a + "rel_logits_proj.proj", cfg.d_rel, cfg.rel_extent, std=0.5)
        if cfg.swa[l]:
            put(a + "k_sconv.weight", kv * hd, 1, cfg.conv_k, std=0.3)
            put(a + "v_sconv.weight", kv * hd, 1, cfg.conv_k, std=0.3)
            put(p + "attn_norm.weight", d, std=0.1, mean=1.0)
        else:
            put(a + "k_sconv.static_w", cfg.conv_k, kv * hd, std=0.3)
            put(a + "v_sconv.static_w", cfg.conv_k, kv * hd, std=0.3)
            put(a + "k_sconv.weight_proj", kv * cfg.conv_k, d, std=0.2)
            put(a + "v_sconv.weight_proj", kv * cfg.conv_k, d, std=0.2)
            for n in "qkv":
                put(p + f"{n}_input_norm.weight", d, std=0.1, mean=1.0)
        put(p + "attn_sconv.weight", d, 1, cfg.conv_k, std=0.3)
        put(p + "mlp_sconv.weight", d, 1, cfg.conv_k, std=0.3)
        put(p + "mlp_norm.weight", d, std=0.1, mean=1.0)
        sd["model.llm." + p + "mlp.gate.weight"] = (torch.randn(cfg.experts, d) * 0.3).to(torch.bfloat16)
        sd["model.llm." + p + "mlp.gate.bias"] = torch.randn(cfg.experts) * 0.1
        w13 = torch.randn(cfg.experts, 2 * cfg.inter, d, dtype=DT) * 0.2
        w2 = torch.randn(cfg.experts, d, cfg.inter, dtype=DT) * 0.2
        bank = p + "mlp.experts."
        if quant and l < cfg.layers - 2:
            for n, x in (("w13_weight", w13), ("w2_weight", w2)):
                packed, s, amax, den = quantize_nvfp4(x)
                sd["model.llm." + bank + n] = packed
                sd["model.llm." + bank + n + "_scale"] = s
                sd["model.llm." + bank + n + "_amax"] = amax
                sd["model.llm." + bank + n + "_outer_scale_denominator"] = den
        elif quant:
            for n, x in (("w13_weight", w13), ("w2_weight", w2)):
                vals, s = quantize_mxfp8(x)
                sd["model.llm." + bank + n] = vals
                sd["model.llm." + bank + n + "_scale"] = s
        else:
            sd["model.llm." + bank + "w13_weight"] = w13.to(torch.bfloat16)
            sd["model.llm." + bank + "w2_weight"] = w2.to(torch.bfloat16)
        if l > 0:
            n_q = 1 if cfg.swa[l] else 3
            shape = (d,) if n_q == 1 else (n_q, d)
            sd[f"model.llm.attn_res.attn_queries.{l - 1}"] = torch.randn(*shape) * 0.5
        sd[f"model.llm.attn_res.mlp_queries.{l}"] = torch.randn(d) * 0.5
    loop = cfg.loop
    core = loop["core_end"] - loop["core_start"]
    sd["model.llm.middle_cycle_cross_pass_queries"] = torch.randn(2 * core, d) * 0.5
    sd["model.llm.middle_cycle_cross_pass_kv_queries"] = torch.randn(2 * core, d) * 0.5
    for l in range(loop["core_start"], loop["core_end"]):
        for kind in ("attn", "k", "v", "mlp"):
            p = f"layers.{l}.controllers.{kind}."
            put(p + "down_weight", r, 2 * d, std=0.2)
            put(p + "gain_weight", d, r, std=0.3)
            put(p + "forget_weight", d, r, std=0.3)
    vc = VisionCfg(cfg_raw)

    def vput(name, *shape, std=0.2, mean=0.0):
        sd["model." + name] = (torch.randn(*shape) * std + mean).to(torch.bfloat16 if len(shape) > 1 else torch.float32)

    vb = "visual.backbone."
    vput(vb + "embeddings.patch_embedding.weight", vc.hidden, vc.patch * vc.patch * 3, std=0.1)
    vput(vb + "embeddings.position_embedding", vc.grid * vc.grid, vc.hidden, std=0.3)
    vput(vb + "embeddings.class_embedding", vc.hidden, std=0.3)
    vput(vb + "embeddings.cls_position_embedding", vc.hidden, std=0.3)
    vput(vb + "ln_pre.weight", vc.hidden, std=0.1, mean=1.0)
    vput(vb + "ln_pre.bias", vc.hidden, std=0.1)
    for l in range(vc.layers):
        L = vb + f"layers.{l}."
        for n in ("ln_1", "ln_2"):
            vput(L + n + ".weight", vc.hidden, std=0.1, mean=1.0)
            vput(L + n + ".bias", vc.hidden, std=0.1)
        for n in ("q_proj", "k_proj", "v_proj", "out_proj"):
            vput(L + f"self_attn.{n}.weight", vc.hidden, vc.hidden, std=0.2)
            vput(L + f"self_attn.{n}.bias", vc.hidden, std=0.1)
        vput(L + "mlp.c_fc.weight", vc.inter, vc.hidden, std=0.2)
        vput(L + "mlp.c_fc.bias", vc.inter, std=0.1)
        vput(L + "mlp.c_proj.weight", vc.hidden, vc.inter, std=0.2)
        vput(L + "mlp.c_proj.bias", vc.hidden, std=0.1)
        vput(L + "ls_1.gamma", vc.hidden, std=0.1, mean=0.5)
        vput(L + "ls_2.gamma", vc.hidden, std=0.1, mean=0.5)
    vput("visual.proj_in.weight", 48, vc.merge * vc.merge * vc.hidden, std=0.1)
    vput("visual.proj_out.weight", d, 48, std=0.2)
    os.makedirs(out, exist_ok=True)
    save_file({k: v.contiguous() for k, v in sd.items()}, os.path.join(out, "model.safetensors"))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg_raw, f, indent=2)
    print(f"wrote {len(sd)} tensors to {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-tiny")
    m.add_argument("out")
    m.add_argument("--quant-experts", action="store_true")
    m.add_argument("--varloop", action="store_true", help="mark the loop variable-pass (is_varloop)")
    m.add_argument("--bench-cache", action="store_true", help="the Mini's cache geometry, tiny otherwise")
    r = sub.add_parser("run")
    r.add_argument("model")
    r.add_argument("--ids", required=True)
    r.add_argument("--out")
    r.add_argument("--passes", type=int, help="run the loop core this many times (variable-pass loops)")
    r.add_argument("--image", action="store_true", help="prepend the fixed tiny image to the prompt")
    r.add_argument("--image-file", help="prepend this RGB image (PNG) instead")
    a = ap.parse_args()
    if a.cmd == "make-tiny":
        make_tiny(a.out, a.quant_experts, a.varloop, a.bench_cache)
        return
    with open(os.path.join(a.model, "config.json")) as f:
        cfg = Cfg(json.load(f))
    if a.passes is not None:
        assert cfg.loop and cfg.loop.get("is_varloop"), "--passes needs a variable-pass loop"
        cfg.loop = {**cfg.loop, "num_passes": a.passes}
    ids = [int(x) for x in a.ids.split(",")]
    w = Weights(a.model)
    extra = {}
    with torch.no_grad():
        if a.image or a.image_file:
            raw = json.load(open(os.path.join(a.model, "config.json")))
            vc = VisionCfg(raw)
            if a.image_file:
                from PIL import Image

                img = np.asarray(Image.open(a.image_file).convert("RGB"), dtype=np.uint8)
            else:
                img = tiny_image()
            pv, rows, cols = preprocess(img, vc)
            feats = vision_forward(vc, w, pv, rows, cols)
            tok = raw.get("image_token_id", 200054)  # transformers' default
            if ids.count(tok) == 1:  # a chat prompt's placeholder: one per tile
                at = ids.index(tok)
                ids = ids[:at] + [tok] * (rows * cols) + ids[at + 1 :]
            else:
                ids = ids[:1] + [tok] * (rows * cols) + ids[1:]
            logits = forward(cfg, w, ids, feats, tok)
            extra = {"image_shape": list(img.shape), "features": feats.tolist()}
            if not a.image_file:
                extra["image"] = img.flatten().tolist()
        else:
            logits = forward(cfg, w, ids)
    out = a.out or os.path.join(a.model, "reference.json")
    if logits.shape[1] > 4096:
        # A real vocabulary: logits as raw little-endian f32 [rows, vocab] beside the JSON.
        logits.to(torch.float32).numpy().astype("<f4").tofile(out + ".f32")
        body = {"ids": ids, "vocab": logits.shape[1], "logits_f32": os.path.basename(out) + ".f32"}
    else:
        body = {"ids": ids, "logits": logits.tolist()}
    with open(out, "w") as f:
        json.dump({**body, **extra}, f)
    print(f"{out}: {len(ids)} rows x {logits.shape[1]}; last argmax {int(logits[-1].argmax())}")


if __name__ == "__main__":
    sys.exit(main())
