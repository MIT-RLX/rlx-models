#!/usr/bin/env python3
# RLX — versatile ML compiler + runtime.
# Copyright (C) 2026 RLX contributors.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, version 3.

"""Reference outputs for crates/rlx-dory.

    dory_dump_reference.py tiny OUT_DIR
        The fixtures of the crate's tests: outputs of small random models.
    dory_dump_reference.py text TOKENIZER_DIR OUT.json
        Tokens and chat prompts of the published tokenizer (transformers).
    dory_dump_reference.py logits CHECKPOINT OUT.safetensors --tokens FILE [--loops 1,4] [--mode M] [--chunk N]
        Logits of a published checkpoint (directory or .gguf) for the token ids in FILE.
        Weights are read a layer at a time, in float32.

Dory 1.0 is the model of transformers 5.27.1. Dory 2.0 is not in transformers: the class below is
written after NVIDIA's code in two open pull requests, vllm-project/vllm#69214 at 46aa641c
(vllm/model_executor/models/dory2.py, layers/mamba/gdn/gated_delta_product.py and the torch
reference in tests/kernels/mamba/test_gated_delta_product.py) and ggml-org/llama.cpp#32766 at
957aeb2e (src/models/dory2.cpp, conversion/dory2.py), both without vLLM's or ggml's kernels.
"""

import argparse
import json
import math
import os
import re

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

MASK = (1 << 64) - 1


def synth(name, shape):
    """The weight `name`: reproducible in any language with 64-bit integers."""
    seed = 0xCBF29CE484222325
    for b in name.encode():
        seed = ((seed ^ b) * 0x100000001B3) & MASK
    n = int(np.prod(shape))
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    u = (z >> np.uint64(40)).astype(np.float64) / 2.0**23 - 1.0  # [-1, 1)
    if len(shape) >= 2:
        v = u * math.sqrt(3.0 / float(np.prod(shape[1:])))
    elif name.endswith(".bias"):
        v = 0.1 * u
    else:
        v = 1.0 + 0.2 * u
    return torch.from_numpy(v.astype(np.float32).reshape(shape))


def save(path, tensors, **meta):
    tensors = {k: v.detach().contiguous().clone() for k, v in tensors.items()}
    save_file(tensors, path, metadata={k: v if isinstance(v, str) else json.dumps(v) for k, v in meta.items()})


# ---------------------------------------------------------------------------------------------
# Dory 2.0
# ---------------------------------------------------------------------------------------------


def l2norm(x):
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)


def rms(x, eps):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


class Dory2:
    """One sequence. `weight(name)` gives a tensor in the working precision."""

    def __init__(self, config, weight, loops, mode="per_loop"):
        self.c, self.w = config, weight
        self.loops, self.mode = loops, mode
        self.cache = {}  # (layer, loop) -> what the layer remembers
        self.like = weight("model.norm_f.weight")

    def embedding(self, value, dim):
        half = dim // 2
        freqs = torch.exp(-math.log(100.0) * torch.arange(half, dtype=torch.float32) / half)
        args = value * freqs * 100.0
        return torch.cat([torch.cos(args), torch.sin(args)]).to(self.like.dtype)

    def linear(self, name, x):
        return F.linear(x, self.w(f"{name}.weight"), self.w(f"{name}.bias"))

    def condition(self, progress, budget):
        dim = self.c["loop_conditioning_hidden_size"]
        h = torch.cat([self.embedding(progress, dim), self.embedding(budget, dim)])
        h = F.silu(self.linear("model.loop_conditioner.mlp.0", h))
        return self.linear("model.loop_conditioner.mlp.2", h)

    def norm(self, name, x):
        return rms(x, self.c["rms_norm_eps"]) * self.w(name)

    def matmul(self, name, x):
        return F.linear(x, self.w(f"{name}.weight"))

    def attention(self, p, x, layer, loop):
        c, t = self.c, x.shape[0]
        heads, kv, dim = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        q = self.matmul(f"{p}.q_proj", x).view(t, heads, dim)
        k = self.matmul(f"{p}.k_proj", x).view(t, kv, dim)
        v = self.matmul(f"{p}.v_proj", x).view(t, kv, dim)
        recurrent = c["n_input_layers"] <= layer < c["n_input_layers"] + c["n_recurrent_layers"]
        shared = recurrent and self.mode == "last_loop"
        key = (layer, 0 if shared else loop)
        past = self.cache.get(key)
        if past is not None:
            k, v = torch.cat([past[0], k]), torch.cat([past[1], v])
        # Each loop overwrites this step's KV; earlier steps retain last-loop KV.
        if not shared or loop == self.loops - 1:
            self.cache[key] = (k, v)
        s = k.shape[0]
        k, v = (z.repeat_interleave(heads // kv, 1).transpose(0, 1) for z in (k, v))
        score = q.transpose(0, 1) @ k.transpose(1, 2) * dim**-0.5
        seen = torch.ones(t, s, dtype=torch.bool).tril(s - t)
        score = score.masked_fill(~seen, float("-inf")).softmax(-1)
        return self.matmul(f"{p}.o_proj", (score @ v).transpose(0, 1).reshape(t, heads * dim))

    def delta_product(self, p, x, layer, loop):
        c, t = self.c, x.shape[0]
        heads, vdim = c["linear_num_value_heads"], c["linear_value_head_dim"]
        groups, kdim = c["linear_num_key_heads"], c["linear_key_head_dim"]
        m, kernel = c["linear_num_householder"], c["linear_conv_kernel_dim"]
        z, v, k, q, b, a = (self.matmul(f"{p}.{r}_proj", x) for r in "zvkqba")
        mixed = torch.cat([v, k, q], -1)
        h, conv = self.cache.get((layer, loop), (None, None))
        if h is None:
            h, conv = mixed.new_zeros(heads, vdim, kdim), mixed.new_zeros(kernel - 1, mixed.shape[1])
        rows = torch.cat([conv, mixed])
        y = F.conv1d(rows.t()[None], self.w(f"{p}.conv1d.weight"), groups=mixed.shape[1])[0].t()
        v, k, q = F.silu(y).split([m * heads * vdim, m * groups * kdim, groups * kdim], -1)
        v = v.view(t, m, heads, vdim)
        k = l2norm(k.view(t, m, groups, kdim).repeat_interleave(heads // groups, 2))
        q = l2norm(q.view(t, groups, kdim).repeat_interleave(heads // groups, 1))
        beta = b.view(t, m, heads).sigmoid()
        decay = (-self.w(f"{p}.A_log").exp() * F.softplus(a + self.w(f"{p}.dt_bias"))).exp()
        out = []
        for i in range(t):
            h = h * decay[i, :, None, None]
            for j in range(m):
                error = v[i, j] - (h * k[i, j, :, None, :]).sum(-1)
                h = h + (beta[i, j, :, None] * error)[:, :, None] * k[i, j, :, None, :]
            out.append((h * q[i, :, None, :]).sum(-1) * kdim**-0.5)
        self.cache[(layer, loop)] = (h, rows[rows.shape[0] - (kernel - 1) :])
        y = torch.stack(out).view(t, heads * vdim) * F.silu(z)
        y = rms(y.view(t, groups, heads * vdim // groups), c["rms_norm_eps"]).view(t, heads * vdim)
        return self.matmul(f"{p}.out_proj", y * self.w(f"{p}.norm.weight"))

    def layer(self, i, x, loop=0, cond=None):
        p = f"model.layers.{i}"
        h = self.norm(f"{p}.norm.weight", x)
        if cond is not None:
            l = f"{p}.loop_conditioning"
            h = (1 + self.linear(f"{l}.gamma_head", cond)) * h + self.linear(f"{l}.beta_head", cond)
            if self.c["loop_adapter_rank"]:
                gate = self.linear(f"{l}.adapter_gate", cond)
                h = h + self.matmul(f"{l}.up_proj", gate * self.matmul(f"{l}.down_proj", h))
        kind = self.c["layer_types"][i]
        if kind == "mlp":
            h = self.matmul(f"{p}.mixer.down_proj", F.relu(self.matmul(f"{p}.mixer.up_proj", h)).square())
        elif kind == "full_attention":
            h = self.attention(f"{p}.mixer", h, i, loop)
        else:
            h = self.delta_product(f"{p}.mixer", h, i, loop)
        if cond is not None:
            h = h * (1 + self.linear(f"{p}.loop_conditioning.gate_head", cond))
        return x + h

    def forward(self, ids, trace=None):
        c, count = self.c, self.loops
        n_in, n_rec = c["n_input_layers"], c["n_recurrent_layers"]
        h = self.w("model.embed_tokens.weight", rows=ids)
        for i in range(n_in):
            h = self.layer(i, h)
        input_h = state = h
        budget = min(count, c["loop_conditioning_max_loops"]) / c["loop_conditioning_max_loops"]
        seam = "model.loop_seam"
        for loop in range(count):
            cond = self.condition((loop + 1) / count, budget)
            loop_input = state + input_h
            h = loop_input
            if loop:
                h = (1 + self.linear(f"{seam}.entry_gamma", cond)) * self.norm(f"{seam}.entry_norm.weight", loop_input)
                h = h + self.linear(f"{seam}.entry_beta", cond)
                if c["loop_input_mixing"]:
                    h = h + self.linear(f"{seam}.input_mix", cond) * input_h
            for i in range(n_in, n_in + n_rec):
                h = self.layer(i, h, loop, cond)
            rate = self.linear("model.state_update.proj", loop_input).sigmoid()
            rate = rate * F.softplus(self.w("model.state_update.base_alpha_raw"))
            new = state + rate * (h - state)
            gate = (1.0 if loop == 0 else 0.0) + self.linear(f"{seam}.exit_gate", cond)
            state = state + gate * (new - state)
        cond = self.condition(1.0, budget)
        h = state
        for i in range(n_in + n_rec, c["num_hidden_layers"]):
            h = self.layer(i, h, 0, cond)
        head = "model.embed_tokens" if c.get("tie_word_embeddings") else "lm_head"
        return self.matmul(head, self.norm("model.norm_f.weight", h))


def dory2_shapes(c):
    n, ff, cond, rank = (
        c["hidden_size"],
        c["intermediate_size"],
        c["loop_conditioning_hidden_size"],
        c["loop_adapter_rank"],
    )
    values = c["linear_num_value_heads"] * c["linear_value_head_dim"]
    keys = c["linear_num_key_heads"] * c["linear_key_head_dim"]
    m, heads = c["linear_num_householder"], c["linear_num_value_heads"]
    q, kv = c["num_attention_heads"] * c["head_dim"], c["num_key_value_heads"] * c["head_dim"]
    s = {
        "model.embed_tokens.weight": [c["vocab_size"], n],
        "model.norm_f.weight": [n],
        "model.loop_conditioner.mlp.0.weight": [cond, 2 * cond],
        "model.loop_conditioner.mlp.0.bias": [cond],
        "model.loop_conditioner.mlp.2.weight": [cond, cond],
        "model.loop_conditioner.mlp.2.bias": [cond],
        "model.loop_seam.entry_norm.weight": [n],
        "model.state_update.proj.weight": [n, n],
        "model.state_update.proj.bias": [n],
        "model.state_update.base_alpha_raw": [n],
    }
    if not c["tie_word_embeddings"]:
        s["lm_head.weight"] = [c["vocab_size"], n]
    for head in ("entry_gamma", "entry_beta", "exit_gate") + ("input_mix",) * c["loop_input_mixing"]:
        s[f"model.loop_seam.{head}.weight"], s[f"model.loop_seam.{head}.bias"] = [n, cond], [n]
    for i, kind in enumerate(c["layer_types"]):
        p = f"model.layers.{i}"
        s[f"{p}.norm.weight"] = [n]
        if i >= c["n_input_layers"]:
            l = f"{p}.loop_conditioning"
            for head, rows in (("gamma_head", n), ("beta_head", n), ("gate_head", n), ("adapter_gate", rank)):
                if rows:
                    s[f"{l}.{head}.weight"], s[f"{l}.{head}.bias"] = [rows, cond], [rows]
            if rank:
                s[f"{l}.up_proj.weight"], s[f"{l}.down_proj.weight"] = [n, rank], [rank, n]
        if kind == "mlp":
            s[f"{p}.mixer.up_proj.weight"], s[f"{p}.mixer.down_proj.weight"] = [ff, n], [n, ff]
        elif kind == "full_attention":
            for r, rows in (("q", q), ("k", kv), ("v", kv)):
                s[f"{p}.mixer.{r}_proj.weight"] = [rows, n]
            s[f"{p}.mixer.o_proj.weight"] = [n, q]
        else:
            sizes = {"z": values, "v": m * values, "k": m * keys, "q": keys, "b": m * heads, "a": heads}
            for r, rows in sizes.items():
                s[f"{p}.mixer.{r}_proj.weight"] = [rows, n]
            s[f"{p}.mixer.out_proj.weight"] = [n, values]
            channels = m * values + (m + 1) * keys
            s[f"{p}.mixer.conv1d.weight"] = [channels, 1, c["linear_conv_kernel_dim"]]
            s[f"{p}.mixer.norm.weight"] = [values]
            s[f"{p}.mixer.A_log"] = s[f"{p}.mixer.dt_bias"] = [heads]
    return s


KINDS = {"M": "linear_attention", "*": "full_attention", "S": "sliding_attention", "-": "mlp"}

TINY2 = {
    "model_type": "dory2",
    "vocab_size": 96,
    "hidden_size": 64,
    "num_hidden_layers": 9,
    "layer_types": [KINDS[k] for k in "M*-M-*-M*"],
    "n_input_layers": 3,
    "n_recurrent_layers": 4,
    "n_output_layers": 2,
    "n_recurrent_loops": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "intermediate_size": 96,
    "hidden_act": "relu2",
    "linear_num_value_heads": 8,
    "linear_value_head_dim": 4,
    "linear_num_key_heads": 2,
    "linear_key_head_dim": 8,
    "linear_conv_kernel_dim": 4,
    "linear_num_householder": 3,
    "loop_conditioning_hidden_size": 16,
    "loop_conditioning_max_loops": 4,
    "loop_adapter_rank": 8,
    "loop_input_mixing": True,
    "rms_norm_eps": 1e-05,
    "max_position_embeddings": 4096,
    "tie_word_embeddings": False,
    "bos_token_id": 1,
    "eos_token_id": 11,
}

# The options TINY2 leaves out: tied embeddings, no adapter or input mixing, one update per token,
# fewer conditioned loop counts than loops, square states and states wider than the keys.
TINY2_PLAIN = {
    **TINY2,
    "linear_num_value_heads": 4,
    "linear_value_head_dim": 8,
    "linear_num_key_heads": 4,
    "linear_conv_kernel_dim": 2,
    "linear_num_householder": 1,
    "loop_conditioning_max_loops": 2,
    "loop_adapter_rank": 0,
    "loop_input_mixing": False,
    "tie_word_embeddings": True,
}
TINY2_WIDE = {
    **TINY2,
    "linear_num_value_heads": 4,
    "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 3,
    "linear_num_householder": 2,
}

IDS = [5, 17, 3, 88, 41, 0, 62, 17, 95, 30, 9]
CHUNK = 4  # of the last_loop reference


def tiny_dory2(out, name, config):
    shapes = dory2_shapes(config)
    weights = {k: synth(k, s).double() for k, s in shapes.items()}

    def weight(name, rows=None):
        return weights[name] if rows is None else weights[name][rows]

    tensors = {"ids": torch.tensor(IDS, dtype=torch.int32)}
    for loops in (1, 2, 3):
        whole = Dory2(config, weight, loops).forward(IDS)
        tensors[f"logits.{loops}"] = whole.float()
        steps = Dory2(config, weight, loops)
        steps = torch.cat([steps.forward([i]) for i in IDS])
        assert (steps - whole).abs().max() < 1e-12
        last = Dory2(config, weight, loops, "last_loop")
        parts = [last.forward(IDS[i : i + CHUNK]) for i in range(0, len(IDS), CHUNK)]
        tensors[f"last_loop.{loops}"] = torch.cat(parts).float()
    assert (tensors["logits.3"] - tensors["last_loop.3"]).abs().max() > 1e-3
    save(os.path.join(out, f"{name}.safetensors"), tensors, config=config, shapes=shapes, chunk=str(CHUNK))


# ---------------------------------------------------------------------------------------------
# Dory 1.0
# ---------------------------------------------------------------------------------------------

TINY1 = {
    "model_type": "dory",
    "vocab_size": 96,
    "hidden_size": 64,
    "num_hidden_layers": 8,
    "layer_types": [KINDS[k] for k in "S-*-S-*-"],
    "n_input_layers": 2,
    "n_recurrent_layers": 4,
    "n_output_layers": 2,
    "n_recurrent_loops": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "intermediate_size": 96,
    "hidden_act": "silu",
    "sliding_window": 4,
    "initializer_range": 0.5,
    "ngpt_alpha_init": 0.0625,
    "attention_output_gate_logit_scale_init": None,
    "max_position_embeddings": 4096,
    "tie_word_embeddings": False,
    "attention_bias": False,
    "mlp_bias": False,
    "recurrent_kv_cache_mode": "per_loop",
}


class Dory1:
    """The model of transformers for one whole sequence, with the weights by their published names
    and read when they are needed. `tiny` checks it against transformers."""

    def __init__(self, config, weight, loops):
        self.c, self.w, self.loops = config, weight, loops

    def matmul(self, name, x):
        return F.linear(x, self.w(f"{name}.weight"))

    def rotate(self, x, theta):
        t, dim = x.shape[0], x.shape[2]
        freqs = 1.0 / theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        angles = (torch.arange(t, dtype=torch.float32)[:, None] * freqs).repeat(1, 2)[:, None].to(x.dtype)
        a, b = x.chunk(2, -1)
        return x * angles.cos() + torch.cat([-b, a], -1) * angles.sin()

    def layer(self, i, x):
        c, p, t = self.c, f"backbone.layers.{i}", x.shape[0]
        std, kind = c["initializer_range"], c["layer_types"][i]
        x = l2norm(x)
        if kind == "mlp":
            gate = self.matmul(f"{p}.mixer.gate_proj", x) * self.w(f"{p}.mixer.suv_gate") * c["hidden_size"] ** 0.5
            up = self.matmul(f"{p}.mixer.up_proj", x) * self.w(f"{p}.mixer.suv_up") * c["hidden_size"] ** 0.5
            h = self.matmul(f"{p}.mixer.down_proj", l2norm(F.silu(gate) * up))
            alpha = self.w(f"{p}.mlp_alpha")
        else:
            heads, kv, dim = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
            local = kind == "sliding_attention"
            rope = c.get("rope_parameters", {}).get(kind, {"rope_theta": 1e4 if local else 1e7})
            theta = rope["rope_theta"]
            q = l2norm(self.matmul(f"{p}.mixer.q_proj", x).view(t, heads, dim))
            k = l2norm(self.matmul(f"{p}.mixer.k_proj", x).view(t, kv, dim))
            v = self.matmul(f"{p}.mixer.v_proj", x).view(t, kv, dim)
            q, k = self.rotate(q, theta), self.rotate(k, theta)
            q = q * (self.w(f"{p}.mixer.sqk") * dim**0.5 / std).square().view(heads, dim)
            k, v = (z.repeat_interleave(heads // kv, 1).transpose(0, 1) for z in (k, v))
            score = q.transpose(0, 1) @ k.transpose(1, 2) * dim**-0.5
            seen = torch.ones(t, t, dtype=torch.bool).tril()
            if local:
                seen = seen.triu(1 - c["sliding_window"])
            y = (score.masked_fill(~seen, float("-inf")).softmax(-1) @ v).transpose(0, 1).reshape(t, heads * dim)
            gate = (self.w(f"{p}.mixer.s_gate") * c["hidden_size"] ** 0.25 / std).square()
            y = y * torch.sigmoid(self.matmul(f"{p}.mixer.g_proj", x) * gate)
            h = self.matmul(f"{p}.mixer.o_proj", l2norm(y))
            alpha = self.w(f"{p}.attn_alpha")
        rate = (alpha * c["ngpt_alpha_init"] / std).abs()
        return x + rate * (l2norm(h) - x)

    def forward(self, ids):
        c = self.c
        n_in, n_rec = c["n_input_layers"], c["n_recurrent_layers"]
        h = self.w("backbone.embeddings.weight", rows=ids)
        for i in range(n_in):
            h = self.layer(i, h)
        input_h = l2norm(h)
        for _ in range(self.loops):
            h = l2norm(h) + input_h
            for i in range(n_in, n_in + n_rec):
                h = self.layer(i, h)
        for i in range(n_in + n_rec, c["num_hidden_layers"]):
            h = self.layer(i, h)
        return self.matmul("lm_head", l2norm(h)) * (self.w("lm_head.logit_scale") / c["initializer_range"])


def dory1_names(c):
    """Published names of the tensors and those of transformers' modules."""
    names = {
        "backbone.embeddings.weight": "model.embed_tokens.weight",
        "lm_head.weight": "lm_head.weight",
        "lm_head.logit_scale": "lm_head.logit_scale",
    }
    for i in range(c["num_hidden_layers"]):
        p, to = f"backbone.layers.{i}", f"model.layers.{i // 2}"
        if i % 2 == 0:
            names[f"{p}.attn_alpha"] = f"{to}.lambda_1"
            for r in ("q_proj", "k_proj", "v_proj", "o_proj"):
                names[f"{p}.mixer.{r}.weight"] = f"{to}.self_attn.{r}.weight"
            names[f"{p}.mixer.g_proj.weight"] = f"{to}.self_attn.gate_proj.weight"
            for r in ("sqk", "s_gate"):
                names[f"{p}.mixer.{r}"] = f"{to}.self_attn.{r}"
        else:
            names[f"{p}.mlp_alpha"] = f"{to}.lambda_2"
            for r in ("gate_proj", "up_proj", "down_proj"):
                names[f"{p}.mixer.{r}.weight"] = f"{to}.mlp.{r}.weight"
            for r in ("suv_gate", "suv_up"):
                names[f"{p}.mixer.{r}"] = f"{to}.mlp.{r}"
    return names


def tiny_dory1(out):
    from transformers import DoryConfig, DoryForCausalLM

    tensors, names = {"ids": torch.tensor(IDS, dtype=torch.int32)}, dory1_names(TINY1)
    for loops in (1, 2, 3):
        for mode in ("per_loop", "last_loop"):
            fields = {k: v for k, v in TINY1.items() if k not in ("model_type", "attention_output_gate_logit_scale_init")}
            fields.update(n_recurrent_loops=loops, recurrent_kv_cache_mode=mode)
            config = DoryConfig(**fields)
            config._attn_implementation = "eager"
            model = DoryForCausalLM(config).double().eval().requires_grad_(False)
            shapes = {k: list(model.state_dict()[v].shape) for k, v in names.items()}
            state = {v: synth(k, shapes[k]).double() for k, v in names.items()}
            print(model.load_state_dict(state, strict=False))
            if mode == "per_loop":
                logits = model(input_ids=torch.tensor([IDS]), use_cache=False).logits[0]
                tensors[f"logits.{loops}"] = logits.float()

                def weight(name, rows=None, state=state):
                    return state[names[name]] if rows is None else state[names[name]][rows]

                own = Dory1(TINY1, weight, loops).forward(IDS)
                assert (own - logits).abs().max() < 1e-6 * logits.abs().max()
                continue
            cache, parts = None, []
            for i in range(0, len(IDS), CHUNK):
                part = model(input_ids=torch.tensor([IDS[i : i + CHUNK]]), cache=cache, use_cache=True)
                cache = part.cache
                parts.append(part.logits[0])
            tensors[f"last_loop.{loops}"] = torch.cat(parts).float()
    save(os.path.join(out, "dory1.safetensors"), tensors, config=TINY1, shapes=shapes, chunk=str(CHUNK))


# ---------------------------------------------------------------------------------------------
# Published files
# ---------------------------------------------------------------------------------------------

TEXTS = [
    "Hello world",
    "The quick brown fox jumps over the lazy dog.\n\nIt's 12:45, isn't it?",
    "  two  spaces\tand\ttabs   \n   \n",
    "Größe, naïve café, Ελληνικά, 日本語のテキスト, 한국어, नमस्ते दुनिया",
    "def f(x):\n    return x ** 2  # comment\n\n\nprint(f(10_000))",
    "https://example.com/a/b?c=d&e=f",
    "<|im_start|>user\nhi<|im_end|>\n<think>\n</think>",
    "emoji 🙂👩‍👩‍👧 and CamelCaseWords ALLCAPS mixedUP",
    "",
]

CHATS = [
    {"messages": [{"role": "user", "content": "What is 2+2?"}], "thinking": True},
    {"messages": [{"role": "user", "content": "What is 2+2?"}], "thinking": False},
    {
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "<think>\nA greeting.\n</think>Hello!"},
            {"role": "user", "content": "Name a colour."},
        ],
        "thinking": True,
    },
    {
        "messages": [{"role": "user", "content": "Weather in Oslo?"}],
        "thinking": True,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "weather",
                    "description": "Current weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string", "description": "A city"}},
                        "required": ["city"],
                    },
                },
            }
        ],
    },
]


def text(directory, out):
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(directory, "tokenizer.json"))
    with open(os.path.join(directory, "chat_template.jinja")) as f:
        tok.chat_template = f.read()
    encoded = [{"text": t, "ids": tok(t, add_special_tokens=False)["input_ids"]} for t in TEXTS]
    for e in encoded:
        e["decoded"] = tok.decode(e["ids"], skip_special_tokens=True)
    chats = []
    for c in CHATS:
        prompt = tok.apply_chat_template(
            c["messages"],
            tools=c.get("tools"),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=c["thinking"],
        )
        chats.append({**c, "prompt": prompt})
    with open(out, "w") as f:
        json.dump({"texts": encoded, "chats": chats}, f, ensure_ascii=False)


GGUF_DORY1 = {
    "attn_alpha": "residual_alpha.weight",
    "mlp_alpha": "residual_alpha.weight",
    "mixer.sqk": "attn_qk_scale.weight",
    "mixer.s_gate": "attn_gate_scale.weight",
    "mixer.suv_gate": "ffn_gate_scale.weight",
    "mixer.suv_up": "ffn_up_scale.weight",
    "mixer.q_proj.weight": "attn_q.weight",
    "mixer.k_proj.weight": "attn_k.weight",
    "mixer.v_proj.weight": "attn_v.weight",
    "mixer.g_proj.weight": "attn_gate.weight",
    "mixer.o_proj.weight": "attn_output.weight",
    "mixer.gate_proj.weight": "ffn_gate.weight",
    "mixer.up_proj.weight": "ffn_up.weight",
    "mixer.down_proj.weight": "ffn_down.weight",
}
GGUF_MODEL = {
    "embed_tokens": "token_embd",
    "lm_head": "output",
    "norm_f": "output_norm",
    "loop_conditioner.mlp.0": "loop_cond_up",
    "loop_conditioner.mlp.2": "loop_cond_down",
    "loop_seam.entry_norm": "loop_entry_norm",
    "loop_seam.entry_gamma": "loop_entry_gamma",
    "loop_seam.entry_beta": "loop_entry_beta",
    "loop_seam.exit_gate": "loop_exit_gate",
    "loop_seam.input_mix": "loop_input_mix",
    "state_update.proj": "state_update",
}
GGUF_LAYER = {
    "norm": "attn_norm",
    "mixer.a_proj": "ssm_alpha",
    "mixer.b_proj": "ssm_beta",
    "mixer.conv1d": "ssm_conv1d",
    "mixer.norm": "ssm_norm",
    "mixer.out_proj": "ssm_out",
    "mixer.q_proj": "attn_q",
    "mixer.k_proj": "attn_k",
    "mixer.v_proj": "attn_v",
    "mixer.z_proj": "attn_gate",
    "mixer.o_proj": "attn_output",
    "mixer.up_proj": "ffn_up",
    "mixer.down_proj": "ffn_down",
    "loop_conditioning.gamma_head": "loop_gamma",
    "loop_conditioning.beta_head": "loop_beta",
    "loop_conditioning.gate_head": "loop_gate",
    "loop_conditioning.adapter_gate": "loop_adapter_gate",
    "loop_conditioning.up_proj": "loop_adapter_up",
    "loop_conditioning.down_proj": "loop_adapter_down",
}


def gguf_name(name):
    if name in ("backbone.embeddings.weight", "lm_head.logit_scale"):
        return "output_scale.weight" if name.endswith("scale") else "token_embd.weight"
    m = re.fullmatch(r"backbone\.layers\.(\d+)\.(.+)", name)
    if m:
        return f"blk.{m[1]}.{GGUF_DORY1[m[2]]}"
    name = name.removeprefix("model.")
    if name == "state_update.base_alpha_raw":
        return "state_alpha.weight"
    m = re.fullmatch(r"layers\.(\d+)\.(.+)", name)
    if m and m[2] == "mixer.dt_bias":
        return f"blk.{m[1]}.ssm_dt.bias"
    if m and m[2] == "mixer.A_log":
        return f"blk.{m[1]}.ssm_a"
    stem, end = (m[2] if m else name).rsplit(".", 1)
    return f"blk.{m[1]}.{GGUF_LAYER[stem]}.{end}" if m else f"{GGUF_MODEL[stem]}.{end}"


def gguf_config(meta):
    d = {k.split(".", 1)[1]: v for k, v in meta.items()}
    both = {
        "layer_types": [KINDS[k] for k in d["layer_pattern"]],
        "num_hidden_layers": d["block_count"],
        "hidden_size": d["embedding_length"],
        "n_input_layers": d["input_layer_count"],
        "n_recurrent_layers": d["recurrent_layer_count"],
        "num_attention_heads": d["attention.head_count"],
        "num_key_value_heads": d["attention.head_count_kv"],
        "head_dim": d["attention.key_length"],
    }
    if "init_std" in d:
        assert abs(d["gate_init"] - d["embedding_length"] ** 0.5) < 1e-4
        assert d["rope.profile"] == [2 if k == "S" else 1 for k in d["layer_pattern"]]
        rope = {
            "full_attention": {"rope_theta": d["rope.freq_base"]},
            "sliding_attention": {"rope_theta": d["rope.freq_base_2"]},
        }
        return {
            **both,
            "model_type": "dory",
            "initializer_range": d["init_std"],
            "ngpt_alpha_init": d["alpha_init"],
            "sliding_window": d["attention.sliding_window"],
            "rope_parameters": rope,
        }
    heads = d["ssm.time_step_rank"]
    return {
        **both,
        "model_type": "dory2",
        "linear_num_value_heads": heads,
        "linear_value_head_dim": d["ssm.inner_size"] // heads,
        "linear_num_key_heads": d["ssm.group_count"],
        "linear_key_head_dim": d["ssm.state_size"],
        "linear_conv_kernel_dim": d["ssm.conv_kernel"],
        "linear_num_householder": d["ssm.householder_count"],
        "loop_conditioning_hidden_size": d["loop_conditioning.hidden_size"],
        "loop_conditioning_max_loops": d["loop_conditioning.max_loops"],
        "loop_adapter_rank": d["loop_adapter_rank"],
        "loop_input_mixing": d["loop_input_mixing"],
        "rms_norm_eps": d["attention.layer_norm_rms_epsilon"],
    }


def open_checkpoint(path):
    """Config and a function that reads one tensor in float32."""
    if os.path.isdir(path):
        with open(os.path.join(path, "config.json")) as f:
            config = json.load(f)
        files = [safe_open(os.path.join(path, n), "pt") for n in sorted(os.listdir(path)) if n.endswith(".safetensors")]
        where = {k: f for f in files for k in f.keys()}

        def weight(name, rows=None):
            if rows is not None:
                part = where[name].get_slice(name)
                return torch.stack([part[r] for r in rows]).float()
            return where[name].get_tensor(name).float()

        return config, weight

    import gguf
    from gguf.quants import dequantize

    reader = gguf.GGUFReader(path)
    config = gguf_config({k: v.contents() for k, v in reader.fields.items() if k.startswith(("dory.", "dory2."))})
    tensors = {t.name: t for t in reader.tensors}

    def weight(name, rows=None):
        t = tensors[gguf_name(name)]
        data = t.data if rows is None else t.data[rows]
        v = torch.from_numpy(np.array(dequantize(data, t.tensor_type), dtype=np.float32))
        if name.endswith(".A_log"):  # stored as -exp(A_log)
            v = (-v).log()
        return v[:, None] if name.endswith("conv1d.weight") else v

    return config, weight


@torch.no_grad()
def logits(args):
    config, weight = open_checkpoint(args.checkpoint)
    with open(args.tokens) as f:
        ids = json.load(f)
    tensors = {"ids": torch.tensor(ids, dtype=torch.int32)}
    for loops in [int(n) for n in args.loops.split(",")]:
        if config["model_type"] == "dory":
            assert args.mode == "per_loop", "last_loop of Dory 1.0 is only in `tiny`"
            model = Dory1(config, weight, loops)
        else:
            model = Dory2(config, weight, loops, args.mode)
        chunk = args.chunk or len(ids)
        assert chunk == len(ids) or isinstance(model, Dory2)
        parts = [model.forward(ids[i : i + chunk]) for i in range(0, len(ids), chunk)]
        tensors[f"logits.{loops}"] = torch.cat(parts)
        print(f"{loops} loops: next tokens {tensors[f'logits.{loops}'].argmax(-1).tolist()}", flush=True)
    save(args.out, tensors, mode=args.mode, chunk=str(args.chunk))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="command", required=True)
    s.add_parser("tiny").add_argument("out")
    t = s.add_parser("text")
    t.add_argument("directory")
    t.add_argument("out")
    g = s.add_parser("logits")
    g.add_argument("checkpoint")
    g.add_argument("out")
    g.add_argument("--tokens", required=True, help="JSON list of token ids")
    g.add_argument("--loops", default="4")
    g.add_argument("--mode", default="per_loop", choices=["per_loop", "last_loop"])
    g.add_argument("--chunk", type=int, default=0, help="tokens run at once, for last_loop")
    args = p.parse_args()
    if args.command == "tiny":
        os.makedirs(args.out, exist_ok=True)
        with torch.no_grad():
            tiny_dory2(args.out, "dory2", TINY2)
            tiny_dory2(args.out, "dory2_plain", TINY2_PLAIN)
            tiny_dory2(args.out, "dory2_wide", TINY2_WIDE)
            tiny_dory1(args.out)
    elif args.command == "text":
        text(args.directory, args.out)
    else:
        logits(args)


if __name__ == "__main__":
    main()
