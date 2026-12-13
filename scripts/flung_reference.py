#!/usr/bin/env python3
"""Reference for rlx-flung: a torch transcription of black-forest-labs/flung-8b.

Transcribed from the release's `modeling_flung.py` / `generation_flung.py`
(read, never imported): the `TextDiT` denoiser (two-stage gated adaLN blocks,
fused qkv, QK-RMSNorm, adjacent-pair RoPE, SwiGLU, flow-map velocity head,
self-conditioning, reference-time embedding) and the semi-autoregressive
sampler (128-token blocks on the block grid, prompt prefill into a K/V cache,
linear time grid 1 → 0.01, SDE backtrack with fresh noise, top-p clean
estimate, flow-map Euler jump, stable-stop).

A tiny random model is written with the release's tensor names; every
Gaussian draw of the sampler is recorded so the Rust sampler can replay it.

    python scripts/flung_reference.py --out DIR

writes DIR/model/{config.json, model.safetensors}, DIR/reference.json.
"""

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

LN_EPS = 1e-6
BLOCK = 128
SDE_GAMMA, T_MIN, EPS_MIN, FLOW_RES = 5.0, 0.01, 0.001, 1.0


def config(d=64, heads=4, depth=2, vocab=300, temb=32):
    h = int(((8.0 / 3.0 * d + 63) // 64) * 64)
    return dict(model_type="flung", d_model=d, n_heads=heads, depth=depth, vocab_size=vocab,
                embed_rep_dim=d, embed_scale=1.2, time_embed_dim=temb, rope_theta=10000.0,
                rep_mode="embedding", input_norm="none", self_conditioning=True, flow_map=True,
                linear_bias=False, mlp_type="swiglu", swiglu_mult=8.0 / 3.0, eos_token_id=1,
                pad_token_id=1, _hidden=h)


def random_weights(c, g):
    d, h, v, t = c["d_model"], c["_hidden"], c["vocab_size"], c["time_embed_dim"]
    r = lambda *s, std=0.05: torch.randn(*s, generator=g) * std
    w = {
        "embed_table.weight": F.normalize(torch.randn(v, d, generator=g), dim=-1),
        "self_cond_proj.weight": torch.cat([torch.eye(d), torch.zeros(d, d)], 1) + r(d, 2 * d, std=0.02),
        "self_cond_proj.bias": r(d),
        "output_head.proj.weight": r(v, d, std=0.3), "output_head.proj.bias": r(v),
        "flow_velocity_head.weight": r(d, d), "flow_velocity_head.bias": r(d),
    }
    for p in ("time_embed", "ref_time_embed"):
        w[f"{p}.mlp.in_layer.weight"] = r(d, t, std=0.2)
        w[f"{p}.mlp.in_layer.bias"] = r(d)
        w[f"{p}.mlp.out_layer.weight"] = r(d, d, std=0.1)
        w[f"{p}.mlp.out_layer.bias"] = r(d)
    for i in range(c["depth"]):
        b = f"blocks.{i}."
        w[b + "attn.qkv.weight"] = r(3 * d, d, std=0.15)
        w[b + "attn.proj.weight"] = r(d, d, std=0.1)
        w[b + "attn.norm.query_norm.scale"] = 1 + r(d // c["n_heads"], std=0.3)
        w[b + "attn.norm.key_norm.scale"] = 1 + r(d // c["n_heads"], std=0.3)
        w[b + "mlp.0.weight"] = r(2 * h, d, std=0.1)
        w[b + "mlp.2.weight"] = r(d, h, std=0.1)
        w[b + "mod1.lin.weight"] = r(3 * d, d, std=0.1)
        w[b + "mod2.lin.weight"] = r(3 * d, d, std=0.1)
    return w


class Flung:
    def __init__(self, c, w):
        self.c, self.w = c, w
        self.H, self.d = c["n_heads"], c["d_model"]
        self.hd = self.d // self.H

    def lin(self, x, name, bias=False):
        return F.linear(x, self.w[name + ".weight"], self.w.get(name + ".bias") if bias else None)

    def temb(self, t, p):
        half = self.c["time_embed_dim"] // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half) / half)
        args = t.float().unsqueeze(-1) * freqs
        e = torch.cat([torch.cos(args), torch.sin(args)], -1)
        return self.lin(F.silu(self.lin(e, f"{p}.mlp.in_layer", True)), f"{p}.mlp.out_layer", True)

    def rope(self, pos):
        scale = torch.arange(0, self.hd, 2, dtype=torch.float64) / self.hd
        omega = 1.0 / (self.c["rope_theta"] ** scale)
        a = pos.double()[..., None] * omega
        return torch.cos(a).float(), torch.sin(a).float()  # [L, hd/2]

    @staticmethod
    def rot(x, cos, sin):  # x [H, L, hd], adjacent pairs
        x0, x1 = x[..., 0::2], x[..., 1::2]
        out = torch.stack([cos * x0 - sin * x1, sin * x0 + cos * x1], -1)
        return out.reshape(x.shape)

    @staticmethod
    def rms(x, g):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * g

    def forward(self, x, t, hint, pos, past, t_ref=None):
        """x [L, D_in], t [L], hint [L, D_in], pos [L]; past: per layer (k, v) [H, P, hd] or None."""
        x = self.lin(torch.cat([x, hint], -1), "self_cond_proj", True)
        h = x
        c = self.temb(t, "time_embed")
        if t_ref is not None:
            c = c + self.temb(t_ref, "ref_time_embed") * (t != 0).unsqueeze(-1).float()
        cos, sin = self.rope(pos)
        kvs = []
        L = x.shape[0]
        for i in range(self.c["depth"]):
            b = f"blocks.{i}."
            sh1, sc1, g1 = self.lin(F.silu(c), b + "mod1.lin").chunk(3, -1)
            hn = (1 + sc1) * F.layer_norm(h, (self.d,), eps=LN_EPS) + sh1
            qkv = self.lin(hn, b + "attn.qkv").view(L, 3, self.H, self.hd).permute(1, 2, 0, 3)
            q = self.rms(qkv[0], self.w[b + "attn.norm.query_norm.scale"])
            k = self.rms(qkv[1], self.w[b + "attn.norm.key_norm.scale"])
            v = qkv[2]
            q, k = self.rot(q, cos, sin), self.rot(k, cos, sin)
            kvs.append((k, v))
            if past[i] is not None:
                k = torch.cat([past[i][0], k], 1)
                v = torch.cat([past[i][1], v], 1)
            a = F.scaled_dot_product_attention(q, k, v).transpose(0, 1).reshape(L, self.d)
            h = h + g1 * self.lin(a, b + "attn.proj")
            sh2, sc2, g2 = self.lin(F.silu(c), b + "mod2.lin").chunk(3, -1)
            hn = (1 + sc2) * F.layer_norm(h, (self.d,), eps=LN_EPS) + sh2
            u = self.lin(hn, b + "mlp.0")
            a1, a2 = u.chunk(2, -1)
            h = h + g2 * self.lin(F.silu(a1) * a2, b + "mlp.2")
        h = F.layer_norm(h, (self.d,), eps=LN_EPS)
        logits = self.lin(F.layer_norm(h, (self.d,), eps=LN_EPS), "output_head.proj", True)
        r = self.lin(h, "flow_velocity_head", True)
        return logits, r, kvs

    def table(self):
        return F.normalize(self.w["embed_table.weight"], dim=-1) * self.c["embed_scale"]


class Noise:
    def __init__(self, seed):
        self.g = torch.Generator().manual_seed(seed)
        self.draws = []

    def __call__(self, shape):
        z = torch.randn(shape, generator=self.g)
        self.draws.append(z.flatten().tolist())
        return z


def top_p_mask(logits, p):
    s, idx = logits.sort(-1, descending=True)
    drop = s.softmax(-1).cumsum(-1) > p
    drop[..., 1:] = drop[..., :-1].clone()
    drop[..., 0] = False
    mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, idx, drop)
    return logits.masked_fill(mask, float("-inf"))


def generate(m, prompt, noise, steps, temperature, top_p, stable_stop, max_new, end_id):
    table = m.table()
    caches = [None] * m.c["depth"]

    def commit(ids, pos):
        clean = table[ids]
        _, _, kvs = m.forward(clean, torch.zeros(len(ids)), clean, pos, caches)
        for i, (k, v) in enumerate(kvs):
            caches[i] = (k, v) if caches[i] is None else (torch.cat([caches[i][0], k], 1),
                                                           torch.cat([caches[i][1], v], 1))

    pad = -len(prompt) % BLOCK
    start = 0
    while start < len(prompt):
        end = min(len(prompt), start + BLOCK - (pad + start) % BLOCK)
        commit(torch.tensor(prompt[start:end]), torch.arange(pad + start, pad + end))
        start = end
    out = []
    while len(out) < max_new:
        s0 = pad + len(prompt) + len(out)
        pos = torch.arange(s0, s0 + min(BLOCK, max_new - len(out)))
        L = len(pos)
        x = noise((L, m.d))
        hint = torch.zeros_like(x)
        ts = torch.linspace(1.0, T_MIN, steps + 1)
        prev, unchanged, ids = None, 0, None
        for i in range(steps):
            t, tn = ts[i], ts[i + 1]
            if float(t) > EPS_MIN:
                a = min(1.0, max(0.0, 1.0 - SDE_GAMMA * max(0.0, float(t) - float(tn))))
                s = 1.0 - a * (1.0 - float(t))
                std = math.sqrt(max(0.0, s * s - (a * float(t)) ** 2))
                x = a * x + std * noise(x.shape)
                t = t.new_tensor(s)
            logits, r, _ = m.forward(x, torch.full((L,), float(t)), hint, pos, caches,
                                     t_ref=torch.full((L,), float(tn)))
            ids = logits.argmax(-1)
            if prev is not None:
                unchanged = unchanged + 1 if bool((ids == prev).all()) else 0
            if i == steps - 1:
                break
            prev = ids
            x0 = hint = top_p_mask(logits / temperature, top_p).softmax(-1) @ table
            if float(tn) > EPS_MIN:
                x = (1.0 - tn) * x0 + tn * noise(x.shape)
            else:
                x = x + ((x - x0) / t.clamp(min=EPS_MIN) + FLOW_RES * r) * (tn - t)
            if stable_stop and unchanged >= stable_stop:
                break
        out += ids.tolist()
        if end_id in ids.tolist() or len(out) >= max_new:
            break
        commit(ids, pos)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "model").mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(0)
    c = config()
    w = random_weights(c, g)
    save_file({k: v.contiguous() for k, v in w.items()}, out / "model" / "model.safetensors")
    (out / "model" / "config.json").write_text(json.dumps({k: v for k, v in c.items() if k[0] != "_"}, indent=1))
    m = Flung(c, w)

    # One forward over a 7-row block after a 5-row past, at t = 0.4 → 0.3.
    with torch.no_grad():
        past_ids = torch.tensor([3, 17, 250, 9, 41])
        _, _, kvs = m.forward(m.table()[past_ids], torch.zeros(5), m.table()[past_ids],
                              torch.arange(20, 25), [None] * c["depth"])
        x = torch.randn(7, c["d_model"], generator=g)
        hint = torch.randn(7, c["d_model"], generator=g) * 0.1
        logits, r, cur = m.forward(x, torch.full((7,), 0.4), hint, torch.arange(25, 32), kvs,
                                   t_ref=torch.full((7,), 0.3))
        prompt = [int(i) for i in torch.randint(2, c["vocab_size"], (150,), generator=g)]
        noise = Noise(1973)
        gen = generate(m, prompt, noise, steps=8, temperature=0.3, top_p=0.9, stable_stop=4,
                       max_new=200, end_id=-1)
    ref = {
        "forward": {
            "past_ids": past_ids.tolist(), "past_pos": [20, 25], "pos": [25, 32],
            "x": x.flatten().tolist(), "hint": hint.flatten().tolist(), "t": 0.4, "t_ref": 0.3,
            "logits": logits.flatten().tolist(), "r": r.flatten().tolist(),
            "k0": cur[0][0].transpose(0, 1).flatten().tolist(),
            "v0": cur[0][1].transpose(0, 1).flatten().tolist(),
        },
        "generate": {"prompt": prompt, "steps": 8, "temperature": 0.3, "top_p": 0.9,
                     "stable_stop": 4, "max_new": 200, "noise": noise.draws, "ids": gen},
    }
    (out / "reference.json").write_text(json.dumps(ref))
    print(f"{len(noise.draws)} noise draws, {len(gen)} ids: {gen[:12]}")


if __name__ == "__main__":
    main()
