#!/usr/bin/env python3
"""Reference values for rlx-zonos3, in plain PyTorch.

The model code below is transcribed from modeling_zonos3.py of
huggingface.co/Zyphra/ZONOS3-Mini-hf at e39d30df560125d9c434acd5cb0e83e4c2d64e0d,
without its transformers wrapper, so nothing here loads remote code. That file is
a port of github.com/Zyphra/ZONOS3-Mini (MIT, Copyright (c) 2026 Zyphra, Inc.) and
includes code adapted from AntSpeaker (Apache-2.0, Copyright (c) 2026 Ant Group Co.,
Ltd.), Hugging Face Transformers' Qwen3-Next (Apache-2.0, Copyright 2025 The Qwen
team, Alibaba Group and the HuggingFace Inc. team) and torchaudio (BSD-2-Clause,
Copyright (c) 2017 Facebook Inc.).

Needs torch, numpy, safetensors and tokenizers; `speak` and `text` use
zyphra-textnorm when --normalize is given.

  zonos3_dump_reference.py tiny OUT_DIR
      random models with their inputs and outputs, for the offline tests
  zonos3_dump_reference.py real CHECKPOINT OUT.safetensors
      logits, codes and audio of the published checkpoint (the transformers package)
  zonos3_dump_reference.py speak CHECKPOINT OUT_DIR TEXTS.txt [--voice V] [--seed N] [--normalize]
      one WAV a line
  zonos3_dump_reference.py text CHECKPOINT OUT.json TEXTS.txt
      normalized text and token ids of every line
"""

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

# ------------------------------------------------------------------ transcribed model code


def _param(*shape) -> nn.Parameter:
    return nn.Parameter(torch.empty(*shape), requires_grad=False)


class _Weight(nn.Module):
    def __init__(self, *shape):
        super().__init__()
        self.weight = _param(*shape)


# ===================================================================================================== language model


def _rms(x, weight=None, eps=1e-5):
    return F.rms_norm(x, (x.shape[-1],), weight=weight, eps=eps)


def full_attnres_route(sources, query, eps):
    bank = torch.stack(sources)
    keys = F.rms_norm(bank, (bank.shape[-1],), eps=eps)
    scores = (keys * query).sum(-1, dtype=torch.float32)
    weights = scores.softmax(0).to(bank.dtype)
    return (bank * weights.unsqueeze(-1)).sum(0)


def rope_interleaved(x, positions, theta):
    hd = x.shape[-1]
    frequencies = theta ** (-torch.arange(0, hd, 2, dtype=torch.float32, device=x.device) / hd)
    angles = positions.float()[:, None] * frequencies[None, :]
    cos, sin = angles.cos()[:, None, :], angles.sin()[:, None, :]
    pairs = x.float().reshape(*x.shape[:-1], hd // 2, 2)
    a, b = pairs[..., 0], pairs[..., 1]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(x.dtype)


# Adapted from transformers.models.qwen3_next.modeling_qwen3_next (Apache-2.0): q / k arrive L2-normalized,
# state [batch, heads, key, value], everything in float32.
def torch_chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=64, initial_state=None):
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]
    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    query = query * (1 / (query.shape[-1] ** 0.5))
    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)
    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill_(mask, 0)
        v_new = v_i - k_cumdecay[:, :, i] @ state
        out[:, :, i] = (q_i * g[:, :, i, :, None].exp()) @ state + attn @ v_new
        state = (
            state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )
    out = out.reshape(out.shape[0], out.shape[1], -1, out.shape[-1])[:, :, :sequence_length]
    return out.transpose(1, 2).contiguous(), state


def torch_recurrent_gated_delta_rule(query, key, value, g, beta, initial_state=None):
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]
    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    query = query * (1 / (query.shape[-1] ** 0.5))
    out = torch.zeros(batch_size, num_heads, sequence_length, v_head_dim, dtype=value.dtype, device=value.device)
    state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    for i in range(sequence_length):
        q_t, k_t, v_t = query[:, :, i], key[:, :, i], value[:, :, i]
        state = state * g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta[:, :, i].unsqueeze(-1)
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, :, i] = (state * q_t.unsqueeze(-1)).sum(dim=-2)
    return out.transpose(1, 2).contiguous(), state


@dataclass
class Zonos3MiniCache:
    """One sequence's decoding state: the position of the next row, the global layers' KV ([rows, kv heads, head dim]),
    each GDN layer's recurrent state ([1, heads, key, value], float32) and causal-conv history ([channels, kernel - 1])."""

    position: int = 0
    kv: dict = field(default_factory=dict)
    gdn_state: dict = field(default_factory=dict)
    conv_state: dict = field(default_factory=dict)


def _linear(n_in, n_out, bias=False):
    return nn.Linear(n_in, n_out, bias=bias).requires_grad_(False)


class _GDN(nn.Module):
    def __init__(self, c):
        super().__init__()
        heads, hd, kernel = c["gdn_heads"], c["gdn_head_dim"], c["gdn_kernel"]
        inner = heads * hd
        self.in_proj = _linear(c["dim"], 4 * inner + 2 * heads)
        self.conv = _Weight(3 * inner, 1, kernel)
        self.out_weight = _param(hd)
        self.A_log = _param(heads)
        self.dt_bias = _param(heads)
        self.wo = _linear(inner, c["dim"])


class _Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.wq = _linear(c["dim"], c["n_heads"] * c["head_dim"])
        self.wkv = _Weight(2, c["n_kv_heads"] * c["head_dim"], c["dim"])
        self.wo = _linear(c["n_heads"] * c["head_dim"], c["dim"])
        self.temp = _param(1, c["n_heads"], 1)
        self.gater = _linear(c["dim"], c["n_heads"])


class _Dense(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.w_in = _Weight(2, c["ffn_hidden"], c["dim"])
        self.w_out = _linear(c["ffn_hidden"], c["dim"])


class _Experts(nn.Module):
    def __init__(self, c):
        super().__init__()
        # gate_up_proj rows [0, moe_hidden) are the gate, [moe_hidden, 2 moe_hidden) the up projection
        self.gate_up_proj = _param(c["n_experts"], 2 * c["moe_hidden"], c["moe_routed_dim"])
        self.down_proj = _param(c["n_experts"], c["moe_routed_dim"], c["moe_hidden"])


class _Router(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.router_linear = _linear(c["dim"], c["n_experts"])
        self.rmsnorm_eda = _Weight(c["dim"])
        self.balancing_biases = _param(c["n_experts"])


class _MoE(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.experts = _Experts(c)
        self.latent_down = _linear(c["dim"], c["moe_routed_dim"])
        self.latent_up = _linear(c["moe_routed_dim"], c["dim"])
        self.router = _Router(c)


def _uses_gdn(c, layer):
    return (layer + 1) % c["gdn_period"] != 0


class _Layer(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        self.attention_norm = _Weight(c["dim"])
        self.ffn_norm = _Weight(c["dim"])
        self.attention = _GDN(c) if _uses_gdn(c, layer) else _Attention(c)
        self.feed_forward = _Dense(c) if layer == 0 else _MoE(c)


class _MultiEmbedder(nn.Module):
    def __init__(self, c):
        super().__init__()
        audio_vocab = c["codebook_size"] + 2
        rows = [audio_vocab] * c["n_codebooks"] + [c["text_rows"]]
        self.embedders = nn.ModuleList(nn.Embedding(n, c["dim"]).requires_grad_(False) for n in rows)


class Zonos3MiniLM(nn.Module):
    """The release LM (``zonos3.reference.lm.Zonos3LM``; parameter names of ``model.pth``): rows [rows, n_codebooks + 1]
    -> softcapped logits [rows, n_codebooks, codebook_size + 2]."""

    def __init__(self, c: dict):
        super().__init__()
        self.c = c
        self.audio_vocab = c["codebook_size"] + 2
        n_sources = 2 * c["n_layers"] + 1
        self.multi_embedder = _MultiEmbedder(c)
        self.layers = nn.ModuleList(_Layer(c, layer) for layer in range(c["n_layers"]))
        self.out_norm = _Weight(c["dim"])
        self.multi_output = _linear(c["dim"], c["n_codebooks"] * self.audio_vocab)
        self.block_attnres_queries = _param(n_sources, c["dim"])
        self.speaker_projection = _linear(c["speaker_embedding_dim"], c["dim"], bias=True)
        self.condition_embeddings = nn.ModuleList(
            nn.Embedding(n + 1, c["dim"]).requires_grad_(False) for n in c["condition_bucket_counts"]
        )

    def _global_attention(self, x, layer, cache):
        c, a = self.c, self.layers[layer].attention
        n, nh, nkv, hd = len(x), c["n_heads"], c["n_kv_heads"], c["head_dim"]
        gate = F.linear(x, a.gater.weight).sigmoid()
        q = F.linear(x, a.wq.weight).view(n, nh, hd)
        kv = F.linear(x, a.wkv.weight.reshape(2 * nkv * hd, c["dim"]))
        k, v = kv[:, : nkv * hd].reshape(n, nkv, hd), kv[:, nkv * hd :].reshape(n, nkv, hd)
        q = _rms(q, eps=1e-6) * a.temp.abs().view(1, nh, 1)
        k = _rms(k, eps=1e-6)
        positions = torch.arange(cache.position, cache.position + n, device=x.device)
        q = rope_interleaved(q, positions, c["rope_theta"])
        k = rope_interleaved(k, positions, c["rope_theta"])
        old_k, old_v = cache.kv.get(layer, (k[:0], v[:0]))
        k, v = torch.cat((old_k, k), 0), torch.cat((old_v, v), 0)
        cache.kv[layer] = (k, v)
        rep = nh // nkv
        key = k.to(q.dtype).repeat_interleave(rep, 1).transpose(0, 1)
        value = v.to(q.dtype).repeat_interleave(rep, 1).transpose(0, 1)
        mask = torch.arange(len(k), device=x.device)[None, :] <= positions[:, None]
        out = F.scaled_dot_product_attention(q.transpose(0, 1), key, value, attn_mask=mask, scale=hd**-0.5)
        out = out.transpose(0, 1)
        return F.linear((out * gate.unsqueeze(-1)).reshape(n, nh * hd), a.wo.weight)

    def _gdn(self, x, layer, cache):
        c, a = self.c, self.layers[layer].attention
        heads, hd, kernel = c["gdn_heads"], c["gdn_head_dim"], c["gdn_kernel"]
        inner = heads * hd
        channels = 3 * inner
        n = len(x)
        qkv, z, aa, b = F.linear(x, a.in_proj.weight).split((3 * inner, inner, heads, heads), -1)
        history = cache.conv_state.get(layer)
        if history is None:
            history = torch.zeros(channels, kernel - 1, dtype=x.dtype, device=x.device)
        sequence = torch.cat((history, qkv.T), -1)
        # depthwise causal cross-correlation: weight[0] is the oldest row, weight[-1] the current one
        conv = F.silu(F.conv1d(sequence.unsqueeze(0), a.conv.weight, groups=channels).squeeze(0).T)
        cache.conv_state[layer] = sequence[:, -(kernel - 1) :].clone()
        q, k, v = [part.reshape(n, heads, hd).float() for part in conv.split(inner, -1)]
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
        g = -a.A_log.float().exp() * F.softplus(aa.float() + a.dt_bias.float())
        beta = b.float().sigmoid()
        rule = torch_recurrent_gated_delta_rule if n == 1 else torch_chunk_gated_delta_rule
        out, state = rule(q[None], k[None], v[None], g[None], beta[None], initial_state=cache.gdn_state.get(layer))
        cache.gdn_state[layer] = state
        recurrent = out[0].to(x.dtype)
        # FLA's rms_norm_gated: fixed eps 1e-5, swish gate, per head
        normalized = _rms(recurrent, a.out_weight, eps=1e-5)
        gated = (normalized.float() * F.silu(z.reshape(n, heads, hd).float())).to(x.dtype).reshape(n, inner)
        return F.linear(gated, a.wo.weight)

    def _feed_forward(self, x, layer):
        c, f = self.c, self.layers[layer].feed_forward
        if layer == 0:
            hidden = c["ffn_hidden"]
            flat = F.linear(x, f.w_in.weight.reshape(2 * hidden, -1))
            return F.linear(flat[:, :hidden] * F.silu(flat[:, hidden:]), f.w_out.weight)
        logits = F.linear(_rms(x, f.router.rmsnorm_eda.weight, c["norm_eps"]), f.router.router_linear.weight)
        bias = f.router.balancing_biases.float()
        choices = torch.topk(logits.float() - bias, c["moe_topk"], -1).indices
        weights = logits.float().gather(-1, choices).softmax(-1)
        latent = F.linear(x, f.latent_down.weight)
        half = c["moe_hidden"]
        # per rank, each token's expert output weighted and rounded to the model dtype (the reference's accumulation)
        ranked = latent.new_zeros(c["moe_topk"], len(x), latent.shape[-1])
        for expert in torch.unique(choices).tolist():
            token, rank = (choices == expert).nonzero(as_tuple=True)
            gate_up = F.linear(latent[token], f.experts.gate_up_proj[expert])
            hidden = F.silu(gate_up[:, :half]) * gate_up[:, half:]
            out = F.linear(hidden, f.experts.down_proj[expert])
            ranked[rank, token] = (out.float() * weights[token, rank, None]).to(x.dtype)
        output = torch.zeros_like(latent)
        for rank in range(c["moe_topk"]):
            output = output + ranked[rank]
        return F.linear(output, f.latent_up.weight)

    def _replace_rows(self, x, lo, speaker_rows, condition_rows):
        """Speaker / condition rows (absolute positions) replace their summed embeddings."""
        if not speaker_rows and not condition_rows:
            return x
        hi = lo + len(x)
        x = x.clone()
        for row, vec in (speaker_rows or {}).items():
            if lo <= row < hi:
                w = self.speaker_projection
                projected = F.linear(vec.to(x.device, w.weight.dtype).reshape(-1), w.weight, w.bias)
                x[row - lo] = projected.to(x.dtype)
        # condition table i serves the i-th condition row (rows ascending)
        for table, row in enumerate(sorted(condition_rows or {})):
            if lo <= row < hi:
                x[row - lo] = self.condition_embeddings[table].weight[int(condition_rows[row])]
        return x

    @torch.no_grad()
    def forward(self, ids, cache, *, speaker_rows=None, condition_rows=None, logits_to_keep=0):
        """Logits of ``ids`` [rows, n_codebooks + 1] continuing ``cache`` (updated in place); ``speaker_rows``:
        absolute row -> speaker embedding, ``condition_rows``: absolute row -> bucket id; ``logits_to_keep`` > 0 keeps
        the last rows' logits only."""
        c = self.c
        weight = self.multi_output.weight
        ids = ids.to(weight.device, torch.long)
        lo = cache.position
        if lo + len(ids) > c["max_seqlen"]:
            raise ValueError(f"{lo + len(ids)} rows exceed the model context {c['max_seqlen']}")
        embedders = self.multi_embedder.embedders
        x = sum(F.embedding(ids[:, cb], embedders[cb].weight) for cb in range(c["n_codebooks"] + 1))
        x = _rms(self._replace_rows(x, lo, speaker_rows, condition_rows), eps=c["norm_eps"])
        sources = [x]
        queries = self.block_attnres_queries
        for layer in range(c["n_layers"]):
            block = self.layers[layer]
            mixed = full_attnres_route(sources, queries[2 * layer], c["norm_eps"])
            attn_in = _rms(mixed, block.attention_norm.weight, c["norm_eps"])
            if _uses_gdn(c, layer):
                sources.append(self._gdn(attn_in, layer, cache))
            else:
                sources.append(self._global_attention(attn_in, layer, cache))
            mixed = full_attnres_route(sources, queries[2 * layer + 1], c["norm_eps"])
            sources.append(self._feed_forward(_rms(mixed, block.ffn_norm.weight, c["norm_eps"]), layer))
        mixed = full_attnres_route(sources, queries[-1], c["norm_eps"])
        normalized = _rms(mixed, self.out_norm.weight, c["norm_eps"])
        if logits_to_keep > 0:
            normalized = normalized[-logits_to_keep:]
        logits = F.linear(normalized, weight).view(len(normalized), c["n_codebooks"], self.audio_vocab)
        cache.position = lo + len(ids)
        softcap = c["loss_softcap"]
        return softcap * torch.tanh(logits / softcap)


# ===================================================================================================== codec decoder


class _ConvNeXt(nn.Module):
    """Causal depthwise-conv / MLP residual block (DualCodec's ConvNeXt, left padding 6)."""

    def __init__(self, width, hidden):
        super().__init__()
        self.dwconv = nn.Conv1d(width, width, 7, groups=width)
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.pwconv1 = nn.Linear(width, hidden)
        self.pwconv2 = nn.Linear(hidden, width)

    def forward(self, x):
        h = self.dwconv(F.pad(x, (6, 0))).transpose(1, 2)
        h = self.pwconv2(F.gelu(self.pwconv1(self.norm(h))))
        return x + h.transpose(1, 2)


class _Patch(nn.Module):
    """x2 un-patch: [b, c, t] -> [b, c / 2, 2 t]."""

    def forward(self, x):
        b, c, t = x.shape
        return x.reshape(b, c // 2, 2, t).permute(0, 1, 3, 2).reshape(b, c // 2, t * 2)


class _MossLayer(nn.Module):
    def __init__(self, s):
        super().__init__()
        d = s["d_model"]
        self.heads, self.head_dim, self.context = s["num_heads"], d // s["num_heads"], s["context_frames"]
        self.norm1 = nn.LayerNorm(d, eps=1e-5)
        self.norm2 = nn.LayerNorm(d, eps=1e-5)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.attention_out = nn.Linear(d, d, bias=False)
        self.ffn = nn.Sequential(
            nn.Linear(d, s["dim_feedforward"], bias=False),
            nn.GELU(),
            nn.Identity(),  # the training dropout
            nn.Linear(s["dim_feedforward"], d, bias=False),
        )
        self.attention_scale = nn.Parameter(torch.empty(d))
        self.ffn_scale = nn.Parameter(torch.empty(d))

    def attention(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3, self.heads, self.head_dim).unbind(2)
        frequency = torch.exp(
            torch.arange(self.head_dim // 2, device=x.device, dtype=torch.float32)
            * (-math.log(10000.0) * 2 / self.head_dim)
        )
        phase = torch.arange(t, device=x.device, dtype=torch.float32)[:, None] * frequency[None, :]
        cos, sin = phase.cos()[None, :, None, :], phase.sin()[None, :, None, :]

        def rope(z):
            zf = z.float().reshape(b, t, self.heads, self.head_dim // 2, 2)
            r, i = zf.unbind(-1)
            return torch.stack((r * cos - i * sin, r * sin + i * cos), -1).flatten(-2).to(z.dtype)

        q, k = rope(q), rope(k)
        q, k, v = (z.transpose(1, 2) for z in (q, k, v))
        outputs = []
        # causal sliding window of `context` keys, in query blocks of 512
        for start in range(0, t, 512):
            end = min(t, start + 512)
            left = max(0, start - self.context + 1)
            qp = torch.arange(start, end, device=x.device)
            kp = torch.arange(left, end, device=x.device)
            delta = qp[:, None] - kp[None, :]
            valid = (delta >= 0) & (delta < self.context)
            width = end - left
            bias = x.new_full((end - start, (width + 7) // 8 * 8), float("-inf"))
            bias[:, :width].masked_fill_(valid, 0)
            outputs.append(
                F.scaled_dot_product_attention(
                    q[:, :, start:end], k[:, :, left:end], v[:, :, left:end], attn_mask=bias[:, :width]
                )
            )
        return self.attention_out(torch.cat(outputs, dim=2).transpose(1, 2).reshape(b, t, d))

    def forward(self, x):
        x = x + self.attention_scale * self.attention(self.norm1(x))
        return x + self.ffn_scale * self.ffn(self.norm2(x))


class _MossStage(nn.Module):
    def __init__(self, s):
        super().__init__()
        self.input_proj = nn.Linear(s["input_dimension"], s["d_model"], bias=False)
        self.layers = nn.ModuleList(_MossLayer(s) for _ in range(s["num_layers"]))
        out = s["output_dimension"]
        self.output_proj = None if out is None else nn.Linear(s["d_model"], int(out), bias=False)

    def forward(self, x):
        x = self.input_proj(x.transpose(1, 2))
        for layer in self.layers:
            x = layer(x)
        if self.output_proj is not None:
            x = self.output_proj(x)
        return x.transpose(1, 2)


class _Quantizer(nn.Module):
    """One RVQ codebook's decode: the code vector through the folded weight-norm 1x1 conv."""

    def __init__(self, size, dim, out):
        super().__init__()
        self.codebook = nn.Parameter(torch.empty(size, dim))
        self.out_proj = nn.Linear(dim, out)

    def forward(self, codes):  # [b, t] -> [b, out, t]
        return self.out_proj(F.embedding(codes, self.codebook)).transpose(1, 2)


class _ISTFTHead(nn.Module):
    def __init__(self, c, dim):
        super().__init__()
        self.n_ffts, self.hop = [int(n) for n in c["n_ffts"]], int(c["head_hop"])
        self.blocks = nn.Sequential(*[_ConvNeXt(dim, c["head_hidden"]) for _ in range(c["head_depth"])])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.outs = nn.ModuleList(nn.Linear(dim, n + 2) for n in self.n_ffts)
        k = int(c["fir_kernel"])
        self.mixer = nn.Conv1d(len(self.n_ffts), 1, k, padding=(k - 1) // 2, bias=False)

    def forward(self, x):
        frames = x.shape[-1]
        branches = []
        with torch.autocast(x.device.type, enabled=False):
            h = self.norm(self.blocks(x).transpose(1, 2))
            for n, lin in zip(self.n_ffts, self.outs):
                log_magnitude, phase = lin(h).float().chunk(2, dim=-1)
                magnitude = torch.exp(log_magnitude.clamp(max=math.log(100.0))).transpose(1, 2)
                phase = phase.transpose(1, 2)
                spec = torch.complex(magnitude * torch.cos(phase), magnitude * torch.sin(phase))
                window = torch.hann_window(n, periodic=True, device=x.device)
                branches.append(
                    torch.istft(
                        spec,
                        n,
                        hop_length=self.hop,
                        win_length=n,
                        window=window,
                        center=True,
                        length=frames * self.hop,
                    )
                )
            return self.mixer(torch.stack(branches, dim=1).float())


class Zonos3MiniCodec(nn.Module):
    """The keep2_plain decoder of the dual codec (``zonos3.codec.istft_head_a_20261002.ISTFTCodec``): codes
    [batch, 10, frames] -> 44.1 kHz audio [batch, 1, 2940 frames]. The transformer stages run under bf16 autocast on
    CUDA (as the reference); the latent, the iSTFT head, the mixer and the resampler always run in float32."""

    def __init__(self, c: dict):
        super().__init__()
        self.c = c
        size, dim, latent = c["codebook_size"], c["codebook_dim"], c["latent_dim"]
        width = c["semantic_width"]
        self.quantizers = nn.ModuleList(
            [_Quantizer(size, dim, width)] + [_Quantizer(size, dim, latent) for _ in range(c["residual_codebooks"])]
        )
        self.semantic_head = nn.ModuleList(
            [_ConvNeXt(width, c["semantic_hidden"]) for _ in range(c["semantic_depth"])] + [nn.Linear(width, latent)]
        )
        stages = []
        for i, spec in enumerate(c["stages"]):
            if i:
                stages.append(_Patch())
            stages.append(_MossStage(spec))
        self.stages = nn.ModuleList(stages)
        self.head = _ISTFTHead(c, c["stages"][-1]["d_model"])
        self.to_external_kernel = nn.Parameter(
            torch.empty(c["resample_new"], 1, 2 * c["resample_width"] + c["resample_orig"])
        )

    def latent(self, codes):
        with torch.autocast(codes.device.type, enabled=False):
            x = self.quantizers[0](codes[:, 0])
            for block in self.semantic_head[:-1]:
                x = block(x)
            z = self.semantic_head[-1](x.transpose(1, 2)).transpose(1, 2).float()
            for i, quantizer in enumerate(self.quantizers[1:]):
                z = z + quantizer(codes[:, 1 + i])
        return z

    def resample(self, x):
        """44160 -> 44100 Hz (torchaudio's sinc resampler with the stored kernel)."""
        orig, width = self.c["resample_orig"], self.c["resample_width"]
        batch, length = x.shape[0], x.shape[-1]
        x = F.pad(x.reshape(batch, length), (width, width + orig))
        y = F.conv1d(x[:, None], self.to_external_kernel, stride=orig).transpose(1, 2).reshape(batch, -1)
        return y[:, : math.ceil(self.c["resample_new"] * length / orig)]

    @torch.no_grad()
    def forward(self, codes):
        cuda = codes.device.type == "cuda"
        prev = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        try:
            x = self.latent(codes.long())
            with torch.autocast(codes.device.type, dtype=torch.bfloat16, enabled=cuda):
                for stage in self.stages:
                    x = stage(x)
                internal = self.head(x)
            with torch.autocast(codes.device.type, enabled=False):
                audio = self.resample(internal.float())
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev
        return audio[:, None, : codes.shape[-1] * self.c["hop"]]


# ===================================================================================================== speaker encoder


class _BatchNorm(nn.Module):
    """Eval-mode BatchNorm (1d or 2d) with its running statistics as parameters (no buffers)."""

    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(channels))
        self.bias = nn.Parameter(torch.empty(channels))
        self.running_mean = nn.Parameter(torch.empty(channels), requires_grad=False)
        self.running_var = nn.Parameter(torch.empty(channels), requires_grad=False)

    def forward(self, x):
        return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias, False, 0.0, self.eps)


class _ChannelsFirstLayerNorm(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(channels))
        self.bias = nn.Parameter(torch.empty(channels))

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None] * x + self.bias[:, None]


def _new_gelu(x):
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


class _ResBlock(nn.Module):
    """AntSpeaker BasicResBlock (group divisor 1, point-wise convs, non-causal)."""

    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=0, groups=cin, bias=False)
        self.conv_pw1 = nn.Conv2d(cout, cout, 1)
        self.bn1 = _BatchNorm(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=0, groups=cin, bias=False)
        self.conv_pw2 = nn.Conv2d(cout, cout, 1)
        self.bn2 = _BatchNorm(cout)
        self.shortcut = nn.Sequential()
        if stride != (1, 1) or cin != cout:
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False), _BatchNorm(cout))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv_pw1(self.conv1(F.pad(x, (1, 1, 1, 1))))))
        out = F.relu(self.bn2(self.conv_pw2(self.conv2(F.pad(out, (1, 1, 1, 1))))))
        return out + self.shortcut(x)


class _MultiHeadAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.q_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x):  # [b, t, d]
        b, t, d = x.shape

        def shape(z):
            return z.view(b, t, self.heads, self.head_dim).transpose(1, 2).contiguous().view(b * self.heads, t, -1)

        q = shape(self.q_proj(x) * self.head_dim**-0.5)
        k, v = shape(self.k_proj(x)), shape(self.v_proj(x))
        out = torch.bmm(F.softmax(torch.bmm(q, k.transpose(1, 2)), dim=-1), v)
        return self.out_proj(out.view(b, self.heads, t, self.head_dim).transpose(1, 2).reshape(b, t, d))


class _TokenSMoE(nn.Module):
    def __init__(self, dim, experts):
        super().__init__()
        self.experts_n = experts
        self.gate = nn.Linear(dim, experts, bias=False)
        self.experts = nn.Linear(dim, dim * experts, bias=False)

    def forward(self, x):
        b, t, d = x.shape
        x = x.view(-1, d)
        weights = F.softmax(self.gate(x), dim=1, dtype=torch.float)
        out = _new_gelu(self.experts(x)).view(-1, self.experts_n, d) * weights.unsqueeze(2)
        return out.sum(dim=1).reshape(b, t, d)


class _HybridMoE(nn.Module):
    def __init__(self, dim, experts):
        super().__init__()
        self.token_moe = _TokenSMoE(dim, experts)


class _FeedForward(nn.Module):
    def __init__(self, dim, experts):
        super().__init__()
        self.intermediate_dense = _HybridMoE(dim, experts)
        self.output_dense = nn.Linear(dim, dim)

    def forward(self, x):
        return self.output_dense(_new_gelu(self.intermediate_dense.token_moe(x)))


class _TransformerLayer(nn.Module):
    """Post-norm transformer layer over channels-first input [b, d, t]."""

    def __init__(self, dim, experts):
        super().__init__()
        self.attention = _MultiHeadAttention(dim, 4)
        self.layer_norm = nn.LayerNorm(dim, eps=1e-6)
        self.feed_forward = _FeedForward(dim, experts)
        self.final_layer_norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.layer_norm(x + self.attention(x))
        x = self.final_layer_norm(x + self.feed_forward(x))
        return x.permute(0, 2, 1)


class _PosConv(nn.Module):
    def __init__(self, dim, kernel=113):
        super().__init__()
        self.kernel = kernel
        self.pos_conv = nn.Sequential(
            nn.Conv1d(dim, dim, kernel, padding=0, groups=dim), _BatchNorm(dim), nn.GELU(), nn.Conv1d(dim, dim, 1)
        )

    def forward(self, x):
        return self.pos_conv(F.pad(x, (self.kernel // 2, self.kernel // 2)))


class _MECTBlock(nn.Module):
    def __init__(self, cnn_num, cin, cout, fdim, hidden, stride, expansion, experts):
        super().__init__()
        self.scale_f, self.scale_t = stride
        channels, blocks = cin, []
        for i in range(cnn_num):
            blocks.append(_ResBlock(channels, cout * expansion, stride if i == 0 else (1, 1)))
            channels = cout * expansion
        self.cnn_block = nn.Sequential(*blocks)
        if expansion > 1:
            self.reduce_conv = nn.Sequential(nn.Conv2d(channels, cin * self.scale_f, 1), _BatchNorm(cin * self.scale_f))
        else:
            self.reduce_conv = nn.Identity()
        fcdims = fdim * cout // self.scale_f
        self.reduce_project = nn.Sequential(nn.Conv1d(fcdims, hidden, 1), _ChannelsFirstLayerNorm(hidden))
        self.pos_conv = _PosConv(hidden)
        self.transformer = _TransformerLayer(hidden, experts)
        self.expansion_project = nn.Sequential(nn.Conv1d(hidden, fcdims, 1))

    def forward(self, x):
        t = x.shape[-1]
        out = self.reduce_conv(self.cnn_block(x))
        b, c, f, _ = out.shape
        x2 = out.permute(0, 2, 1, 3).reshape(b, c * f, -1)
        out = self.reduce_project(x2)
        out = self.transformer(out + self.pos_conv(out))
        out = self.expansion_project(out) + x2
        out = out.repeat_interleave(self.scale_t, -1)[..., :t] + x.permute(0, 2, 1, 3).reshape(b, c * f, -1)
        return out.reshape(b, f, c, out.shape[-1]).permute(0, 2, 1, 3)


class _DenseWeight(nn.Module):
    def __init__(self, n, dim):
        super().__init__()
        self.inputs_weights = nn.Parameter(torch.empty(1, n, dim, 1))

    def forward(self, xs):
        return (F.softmax(self.inputs_weights, dim=1) * xs).sum(dim=1)


class _MECT(nn.Module):
    def __init__(self, c):
        super().__init__()
        channels, fdim = c["in_channels"], c["feat_dim"]
        self.head = nn.Sequential(nn.Conv2d(1, channels, 3, stride=1, padding=1), _BatchNorm(channels))
        for s, stage in enumerate(c["stages"]):
            blocks = []
            for cnn_num, cout, stride_f, stride_t, expansion in stage:
                blocks.append(
                    _MECTBlock(
                        cnn_num,
                        channels,
                        cout,
                        fdim,
                        c["hidden_dim"],
                        (stride_f, stride_t),
                        expansion,
                        c["num_experts"],
                    )
                )
                channels, fdim = cout, fdim // stride_f
            setattr(self, f"mect_block{s + 1}", nn.Sequential(*blocks))
        self.n_stages = len(c["stages"])
        self.dense3 = _DenseWeight(self.n_stages, c["in_channels"] * c["feat_dim"])

    def forward(self, x):
        x = self.head(x.unsqueeze(1))
        feats = []
        for s in range(self.n_stages):
            x = getattr(self, f"mect_block{s + 1}")(x)
            feats.append(x.permute(0, 2, 1, 3).reshape(x.size(0), -1, x.size(-1)).unsqueeze(1))
        return self.dense3(torch.cat(feats, dim=1))


class _ASTP(nn.Module):
    def __init__(self, dim, bottleneck):
        super().__init__()
        self.linear1 = nn.Conv1d(dim, bottleneck, 1)
        self.linear2 = nn.Conv1d(bottleneck, dim, 1)

    def forward(self, x):
        alpha = torch.softmax(self.linear2(torch.tanh(self.linear1(x))), dim=2)
        mean = torch.sum(alpha * x, dim=2)
        var = torch.sum(alpha * (x**2), dim=2) - mean**2
        return torch.cat([mean, torch.sqrt(var.clamp(min=1e-7))], dim=1)


def sinc_resample_kernel(orig, new, lowpass_filter_width=6, rolloff=0.99):
    """torchaudio's ``sinc_interp_hann`` kernel of ``transforms.Resample`` (built in float64, stored float32):
    (kernel [new / g, 1, 2 width + orig / g], width, orig / g, new / g)."""
    g = math.gcd(int(orig), int(new))
    orig, new = int(orig) // g, int(new) // g
    base_freq = min(orig, new) * rolloff
    width = math.ceil(lowpass_filter_width * orig / base_freq)
    idx = torch.arange(-width, width + orig, dtype=torch.float64)[None, None] / orig
    t = torch.arange(0, -new, -1, dtype=torch.float32)[:, None, None] / new + idx
    t *= base_freq
    t = t.clamp_(-lowpass_filter_width, lowpass_filter_width)
    window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t *= math.pi
    kernels = torch.where(t == 0, torch.tensor(1.0).to(t), t.sin() / t)
    kernels *= window * (base_freq / orig)
    return kernels.to(torch.float32), width, orig, new


def sinc_resample(x, orig, new):
    """``torchaudio.transforms.Resample(orig, new)(x)`` for x [channels, samples] (float32)."""
    if int(orig) == int(new):
        return x
    kernel, width, o, n = sinc_resample_kernel(orig, new)
    length = x.shape[-1]
    y = F.conv1d(F.pad(x, (width, width + o))[:, None], kernel.to(x.device), stride=o)
    y = y.transpose(1, 2).reshape(x.shape[0], -1)
    return y[..., : int(torch.ceil(torch.as_tensor(n * length / o, dtype=torch.float32)))]


def kaldi_fbank(x, sample_rate=16000.0, num_mel_bins=80, frame_length=25.0, frame_shift=10.0):
    """``torchaudio.compliance.kaldi.fbank`` of a 1-D float32 waveform with dither 0, energy floor 0, a hamming window
    and the other defaults (pre-emphasis 0.97, DC offset removed, power spectrum, log, 20 Hz .. Nyquist)."""
    device, dtype = x.device, torch.float32
    shift, size = int(sample_rate * frame_shift * 0.001), int(sample_rate * frame_length * 0.001)
    padded = 1 if size == 0 else 2 ** (size - 1).bit_length()
    if len(x) < size:
        raise ValueError(f"speaker clip too short: {len(x)} samples at {sample_rate:g} Hz (at least {size})")
    x = x.contiguous()
    frames = x.as_strided((1 + (len(x) - size) // shift, size), (shift, 1))
    frames = frames - frames.mean(dim=1).unsqueeze(1)
    previous = F.pad(frames.unsqueeze(0), (1, 0), mode="replicate").squeeze(0)
    frames = frames - 0.97 * previous[:, :-1]
    window = torch.hamming_window(size, periodic=False, alpha=0.54, beta=0.46, device=device, dtype=dtype)
    frames = F.pad((frames * window.unsqueeze(0)).unsqueeze(0), (0, padded - size)).squeeze(0)
    spectrum = torch.fft.rfft(frames).abs().pow(2.0)
    # mel banks
    fft_bin_width = sample_rate / padded
    mel_low, mel_high = 1127.0 * math.log(1.0 + 20.0 / 700.0), 1127.0 * math.log(1.0 + 0.5 * sample_rate / 700.0)
    delta = (mel_high - mel_low) / (num_mel_bins + 1)
    bins = torch.arange(num_mel_bins, dtype=dtype).unsqueeze(1)
    left, center, right = mel_low + bins * delta, mel_low + (bins + 1.0) * delta, mel_low + (bins + 2.0) * delta
    mel = (1127.0 * (1.0 + fft_bin_width * torch.arange(padded / 2, dtype=dtype) / 700.0).log()).unsqueeze(0)
    banks = torch.max(
        torch.zeros(1, dtype=dtype), torch.min((mel - left) / (center - left), (right - mel) / (right - center))
    )
    banks = F.pad(banks.to(device), (0, 1), mode="constant", value=0)
    eps = torch.tensor(torch.finfo(torch.float32).eps, device=device, dtype=dtype)
    return torch.max(torch.mm(spectrum, banks.T), eps).log()


class Zonos3MiniSpeakerEncoder(nn.Module):
    """The ownmect_s2 speaker encoder (``zonos3.models.mect_speaker.MECTFbankSpeakerEmbedding``: Kaldi fbank +
    AntSpeaker VPR with the MECT-B2 backbone and ASTP pooling): waveform -> raw (unnormalized) embedding [1, 192]."""

    def __init__(self, c: dict):
        super().__init__()
        self.c = c
        self.feature_extractor = _MECT(c)
        dim = c["in_channels"] * c["feat_dim"]
        self.encoding_layers = _ASTP(dim, c["bottleneck_dim"])
        self.bn = _BatchNorm(2 * dim)
        self.linear = nn.Linear(2 * dim, c["embed_dim"], bias=False)

    def prepare_input(self, wav, sample_rate):
        """Mono (channel mean of a [channels, samples] clip), float32, resampled to 16 kHz, cut to 60 s."""
        wav = torch.as_tensor(wav)
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        elif wav.ndim == 2:
            if wav.shape[0] > 1:
                wav = wav.mean(dim=0, keepdim=True)
        else:
            raise ValueError(f"Expected mono/stereo waveform, got shape {tuple(wav.shape)}.")
        wav = wav.to(self.linear.weight.device, torch.float32)
        wav = sinc_resample(wav, int(sample_rate), int(self.c["sample_rate"]))
        return wav[..., : int(float(self.c["max_seconds"]) * int(self.c["sample_rate"]))]

    @torch.no_grad()
    def forward(self, wav, sample_rate):
        wav = self.prepare_input(wav, sample_rate)
        c = self.c
        with torch.autocast(device_type="cuda", enabled=False):
            feats = kaldi_fbank(
                wav[0].float() * float(c["waveform_scale"]),
                float(c["sample_rate"]),
                int(c["num_mel_bins"]),
                float(c["frame_length_ms"]),
                float(c["frame_shift_ms"]),
            )[None].transpose(1, 2)
            feats = feats - torch.mean(feats, -1, keepdim=True)
            pooled = self.encoding_layers(self.feature_extractor(feats))
            return self.linear(self.bn(pooled)).to(torch.float32)



def _shear_rows(codes, pad, length):
    """Delayed rows of codes [frames, n]: row r holds codebook j of frame r - j (pad outside), ``length`` rows."""
    frames, n = codes.shape
    out = torch.full((length, n), pad, dtype=torch.int32)
    for j in range(n):
        end = min(length, frames + j)
        if end > j:
            out[j:end, j] = codes[: end - j, j].to(torch.int32)
    return out


def _undelay(buffer, start, end, n, pad):
    """Undelayed frames [start, end) of the delayed rows ``buffer`` [rows, n] (int64 [end - start, n])."""
    rows = buffer[start : min(end + n - 1, len(buffer))]
    out = torch.full_like(rows, pad)
    for j in range(n):
        if len(rows) > j:
            out[: len(rows) - j, j] = rows[j:, j]
    return out[: end - start]


@dataclass
class _Sampling:
    temperature: float
    topk: int
    top_p: float
    min_p: float
    repetition_window: int
    repetition_penalty: float
    repetition_codebooks: int


def _sample_row(logits, s, history, generated, *, codebook_size, pad, stop, text_vocab, generator):
    """One sampled row [n_codebooks + 1] (int32, on the CPU) of fp32 logits [n_codebooks, vocab]: the order and ops
    of zonos3.tts.sampler.sample_tts for one request (mask, repetition penalty, temperature, top-k, top-p, min-p, one
    multinomial draw over codes + EOA + pad)."""
    C, V = logits.shape
    device = logits.device
    logits = logits.unsqueeze(0)
    token_ids = torch.arange(V, device=device).view(1, 1, V)
    invalid = (token_ids == pad) | ((token_ids >= codebook_size) & (token_ids != stop))
    logits = logits.masked_fill(invalid, float("-inf"))
    active = 0
    if s.repetition_window > 0 and s.repetition_penalty > 1.0 and s.repetition_codebooks > 0:
        active = min(s.repetition_window, generated)
    if active > 0:
        recent = history[len(history) - active :, :C].to(device=device, dtype=torch.int64).transpose(0, 1)
        valid = (recent >= 0) & (recent < codebook_size)
        valid[s.repetition_codebooks :] = False
        ids = torch.where(valid, recent, torch.full_like(recent, -1)).unsqueeze(0)
        counts = torch.zeros((1, C, V), dtype=torch.int32, device=device)
        safe = ids.clamp(min=0, max=V - 1).long()
        counts.scatter_add_(-1, safe, ((ids >= 0) & (ids < V)).to(torch.int32))
        penalties = torch.tensor([s.repetition_penalty], dtype=torch.float32, device=device).view(1, 1, 1)
        penalties = penalties.clamp(min=1.0)
        adjusted = torch.where(logits > 0, logits / penalties, logits * penalties)
        logits = torch.where(counts > 0, adjusted, logits)
    temperature = torch.tensor([s.temperature], dtype=torch.float32).to(device).view(1, 1, 1).clamp(min=1e-8)
    flat = (logits / temperature).view(C, V)
    top_k = int(torch.tensor([s.topk], dtype=torch.int32).min().item())
    if 0 < top_k < V:
        kth = torch.topk(flat, top_k, dim=-1)[0][..., -1].unsqueeze(-1)
        flat = flat.masked_fill(flat < kth, float("-inf"))
    probs = F.softmax(flat, dim=-1)
    top_p = float(torch.tensor([s.top_p], dtype=torch.float32).max().item())
    if 0.0 < top_p < 1.0:
        probs_sort, probs_idx = torch.sort(probs, dim=-1, descending=True)
        mask = torch.cumsum(probs_sort, dim=-1) - probs_sort > top_p
        probs = probs.scatter(-1, probs_idx, probs_sort.masked_fill(mask, 0.0))
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    min_p = float(torch.tensor([s.min_p], dtype=torch.float32).max().item())
    if min_p > 0.0:
        top = probs.max(dim=-1, keepdim=True)[0]
        probs = probs.masked_fill(probs < (min_p * top), 0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    fallback = torch.zeros_like(probs)
    fallback.scatter_(-1, flat.argmax(dim=-1).unsqueeze(-1), 1.0)
    probs = torch.where((probs.sum(dim=-1) <= 0).unsqueeze(-1), fallback, probs)
    width = max(int(stop), int(pad)) + 1
    ids = torch.multinomial(probs[:, :width].contiguous(), num_samples=1, generator=generator).view(C)
    return torch.cat((ids.to(torch.int32).cpu(), torch.tensor([text_vocab], dtype=torch.int32)))


@dataclass
class _Branch:
    rows: torch.Tensor  # [rows, n_codebooks + 1] int32
    speaker: Optional[torch.Tensor] = None  # replaces row 0
    condition_start: int = -1
    condition_ids: Optional[list] = None

    def speaker_rows(self):
        return None if self.speaker is None else {0: self.speaker}

    def condition_rows(self):
        if self.condition_ids is None or self.condition_start < 0:
            return None
        return {self.condition_start + i: int(v) for i, v in enumerate(self.condition_ids)}


class Model(nn.Module):
    """The three networks and the request path around them."""

    def __init__(self, config, tokenizer=None):
        super().__init__()
        self.config = config
        self.lm = Zonos3MiniLM(config["lm"])
        self.codec = Zonos3MiniCodec(config["codec"])
        self.speaker_encoder = Zonos3MiniSpeakerEncoder(config["speaker_encoder"])
        self.tokenizer = tokenizer

    def text_rows(self, text):
        """Rows [tokens, n_codebooks + 1] of already normalized text: BOS, SuperBPE ids + 4, EOS."""
        c = self.config["lm"]
        ids = self.tokenizer.encode(text).ids
        rows = torch.full((len(ids), c["n_codebooks"] + 1), c["audio_pad_id"], dtype=torch.int32)
        rows[:, c["n_codebooks"]] = torch.tensor(ids, dtype=torch.int32)
        return rows

    def build_prompt(
        self,
        text,
        *,
        speaker_embedding=None,
        speaker_reference_codes=None,
        condition_ids=None,
        silence_prefill_frames=3,
        speaker_cfg=False,
    ):
        """The conditional branch, the speaker-CFG twin (or None) and the silence prefill rows of normalized ``text``:
        ``[reference prefix | speaker row][condition rows][BOS text EOS][silence rows]``."""
        c = self.config["lm"]
        n, pad, text_pad = c["n_codebooks"], c["audio_pad_id"], c["text_vocab"]
        width = n + 1
        rows = self.text_rows(text)
        silence = None
        if silence_prefill_frames > 0:
            frame = torch.tensor(self.config["generation"]["silence_frame"], dtype=torch.int32)
            silence = torch.full((silence_prefill_frames, width), text_pad, dtype=torch.int32)
            silence[:, :n] = _shear_rows(frame[None].repeat(silence_prefill_frames, 1), pad, silence_prefill_frames)
            rows = torch.cat((rows, silence))
        cond_count = 0 if condition_ids is None else len(condition_ids)
        blank = torch.full((1, width), pad, dtype=torch.int32)
        blank[:, n] = text_pad
        if cond_count:
            rows = torch.cat((blank.repeat(cond_count, 1), rows))
        prefix = 0
        if speaker_reference_codes is not None:
            prefix = len(speaker_reference_codes) + n - 1
            delayed = torch.full((prefix, width), text_pad, dtype=torch.int32)
            delayed[:, :n] = _shear_rows(speaker_reference_codes, pad, prefix)
            rows = torch.cat((delayed, rows))
        if speaker_embedding is not None:
            rows = torch.cat((blank, rows))
        lead = prefix + (1 if speaker_embedding is not None else 0)
        cond = _Branch(rows, speaker_embedding, lead if cond_count else -1, condition_ids)
        twin = None
        if speaker_cfg:
            if speaker_embedding is not None and prefix:
                raise ValueError("Speaker CFG: a speaker embedding and a reference prefix are mutually exclusive")
            unknown = None if condition_ids is None else [int(v) for v in c["condition_bucket_counts"]]
            twin = _Branch(rows[lead:].clone(), None, 0 if cond_count else -1, unknown)
        return cond, twin, silence

    # -- generation --------------------------------------------------------------------------------------------------

    @torch.no_grad()
    def generate_rows(self, cond, twin=None, *, cfg_scale=1.0, sampling, seed, max_new_frames):
        """The autoregressive loop of one request (zonos3.reference.synth.generate_rows): the generated rows (int32
        [n_codebooks + 1] each, the last one included) and the aligned EOS frame (None: the budget ran out)."""
        c = self.config["lm"]
        n, pad, eoa = c["n_codebooks"], c["audio_pad_id"], c["eoa_id"]
        device = self.lm.multi_output.weight.device
        generator = torch.Generator(device=device).manual_seed(int(seed))
        prompt = cond.rows.to(torch.int32)
        has_audio_prefix = bool((prompt[-1, :n] != pad).any())
        branches = [(cond, Zonos3MiniCache())] + ([] if twin is None else [(twin, Zonos3MiniCache())])

        def step(ids):
            return [
                self.lm(
                    branch.rows if ids is None else ids,
                    cache,
                    speaker_rows=branch.speaker_rows() if ids is None else None,
                    condition_rows=branch.condition_rows() if ids is None else None,
                    logits_to_keep=1,
                )[-1].float()
                for branch, cache in branches
            ]

        outs = step(None)
        rows, history = [], prompt[:, :n].clone()
        eos_frame, countdown, remain = -1, -1, int(max_new_frames)
        while True:
            logits = outs[0]
            if twin is not None and cfg_scale != 1.0:
                logits = outs[1] if cfg_scale == 0.0 else outs[1] + cfg_scale * (outs[0] - outs[1])
            generated = len(rows)
            row = _sample_row(
                logits,
                sampling,
                history,
                generated,
                codebook_size=c["codebook_size"],
                pad=pad,
                stop=eoa,
                text_vocab=c["text_vocab"],
                generator=generator,
            )
            if not has_audio_prefix and generated < n - 1:  # cold start: the delay triangle stays padding
                row[generated + 1 : n] = pad
            rows.append(row)
            history = torch.cat((history, row[None, :n]), dim=0)
            remain -= 1
            finished = remain <= 0
            if eos_frame < 0:
                cols = [i for i, tok in enumerate(row[:n].tolist()) if tok == eoa]
                if cols:
                    eos_frame, countdown = max(0, generated - max(cols)), n + 1
            if countdown > 0:
                countdown -= 1
                finished = finished or countdown == 0
            if finished:
                return rows, (eos_frame if eos_frame >= 0 else None)
            outs = step(row[None])

    def decode_codes(self, codes):
        """Codec codes [frames, n_codebooks] -> float32 audio [frames * 2940] at 44.1 kHz (the raw decoder output)."""
        codes = torch.as_tensor(codes, dtype=torch.int64)
        if bool(((codes < 0) | (codes >= self.config["codec"]["codebook_size"])).any()):
            raise ValueError("decode rows hold non-codec tokens")
        device = self.codec.to_external_kernel.device
        audio = self.codec(codes.T[None].to(device))
        if not bool(torch.isfinite(audio).all()):
            raise RuntimeError("Nonfinite codec audio")
        return audio[0, 0].float().cpu()

    def take_codes(self, rows, eos_frame, prefill_rows=None):
        """The frames a whole-take decode covers (zonos3.tts.stream.StreamDecoder, whole mode): the undelayed frames
        from the last ``overlap_frames`` silence prefill rows up to the earliest EOS candidate (int64 [frames, n];
        empty when nothing precedes EOS) and the index of the first frame."""
        c = self.config["lm"]
        n, pad, eoa = c["n_codebooks"], c["audio_pad_id"], c["eoa_id"]
        prefill = 0 if prefill_rows is None else len(prefill_rows)
        parts = [] if prefill_rows is None else [prefill_rows[:, :n].to(torch.int64)]
        buffer = torch.cat(parts + [torch.stack([r[:n] for r in rows]).to(torch.int64)]) if rows else parts[0]
        eos = None
        for i, row in enumerate(rows):
            candidates = [] if eos_frame is None else [max(0, int(eos_frame)) + prefill]
            cols = [j for j, tok in enumerate(row[:n].tolist()) if tok == eoa]
            if cols:
                candidates.append(max(0, prefill + i - max(cols)))
            if candidates:
                eos = min(candidates) if eos is None else min(eos, *candidates)
        target = len(buffer) - (n - 1)
        if eos is not None:
            target = min(target, eos)
        start = prefill - min(int(self.config["generation"]["overlap_frames"]), prefill)
        if target <= prefill:
            return torch.zeros((0, n), dtype=torch.int64), start
        return _undelay(buffer, start, target, n, pad), start

    def output_stage(self, audio, headroom_db=None, fade_out_ms=0.0):
        """Decoder audio -> the served PCM: the headroom gain, the soft limiter (knee at output_limit_dbfs), the fade."""
        g = self.config["generation"]
        headroom = g["headroom_db"] if headroom_db is None else float(headroom_db)
        x = audio.to(torch.float32) * torch.tensor(10.0 ** (-headroom / 20.0), dtype=torch.float32)
        knee = torch.tensor(10.0 ** (float(g["output_limit_dbfs"]) / 20.0), dtype=torch.float32)
        width = torch.tensor(1.0, dtype=torch.float32) - knee
        over = x.abs() > knee
        if bool(over.any()):
            peak = x[over]
            x = x.clone()
            x[over] = torch.sign(peak) * (knee + width * torch.tanh((peak.abs() - knee) / width))
        if fade_out_ms > 0 and len(x):
            count = min(len(x), int(int(self.config["sampling_rate"]) * fade_out_ms / 1000.0))
            if count > 0:
                x = x.clone()
                x[-count:] *= 0.5 * (1.0 + torch.cos(torch.linspace(0.0, math.pi, count, dtype=torch.float32)))
        return x



# ------------------------------------------------------------------ what this script adds

TINY = {
    "layers5": {
        "lm": dict(n_layers=5, dim=32, head_dim=8, n_heads=4, n_kv_heads=2, gdn_period=4, gdn_heads=2, gdn_head_dim=16,
                   gdn_kernel=4, ffn_hidden=48, moe_hidden=24, moe_routed_dim=16, n_experts=6, moe_topk=2,
                   n_codebooks=3),
        "codec": dict(residual_codebooks=2, n_ffts=[32, 96], head_hop=16, resample_orig=16, resample_new=15),
        "stages": [(24, 16, 2, 32, 5, 2, 16), (8, 16, 4, 24, 7, 2, None)],
    },
    "period2": {
        "lm": dict(n_layers=2, dim=16, head_dim=8, n_heads=2, n_kv_heads=2, gdn_period=2, gdn_heads=1, gdn_head_dim=8,
                   gdn_kernel=3, ffn_hidden=24, moe_hidden=16, moe_routed_dim=8, n_experts=5, moe_topk=3,
                   n_codebooks=2),
        "codec": dict(residual_codebooks=1, n_ffts=[32], head_hop=8, resample_orig=8, resample_new=7),
        "stages": [(24, 16, 2, 32, 4, 1, 16), (8, 16, 2, 24, 9, 1, 12), (6, 12, 2, 24, 9, 1, None)],
    },
}


def tiny_config(variant):
    lm = dict(norm_eps=1e-5, rope_theta=10000.0, max_seqlen=2048, loss_softcap=15.0, codebook_size=20, eoa_id=20,
              audio_pad_id=21, text_vocab=30, text_rows=31, speaker_embedding_dim=12, reference_max_frames=900,
              condition_names=["loudness", "fmax", "speaking_rate"], condition_bucket_counts=[3, 3, 4],
              condition_edges={"loudness": [-25.0, -18.0], "fmax": [9000.0, 15000.0],
                               "speaking_rate": [8.0, 12.0, 20.0]}, **variant["lm"])
    codec = dict(codebook_size=20, codebook_dim=4, latent_dim=24, semantic_width=16, semantic_hidden=32,
                 semantic_depth=2, head_depth=2, head_hidden=32, fir_kernel=15, **variant["codec"])
    keys = ("input_dimension", "d_model", "num_heads", "dim_feedforward", "context_frames", "num_layers",
            "output_dimension")
    codec["stages"] = [dict(zip(keys, s)) for s in variant["stages"]]
    codec["resample_width"] = sinc_resample_kernel(codec["resample_orig"], codec["resample_new"], 16)[1]
    codec["hop"] = codec["head_hop"] * 2 ** (len(codec["stages"]) - 1) * codec["resample_new"] // codec["resample_orig"]
    speaker = dict(embed_dim=12, sample_rate=16000, max_seconds=0.3, waveform_scale=32768.0, num_mel_bins=16,
                   frame_length_ms=25.0, frame_shift_ms=10.0, in_channels=4, feat_dim=16, hidden_dim=8, num_experts=2,
                   bottleneck_dim=6,
                   stages=[[[2, 4, 1, 1, 2]], [[2, 8, 2, 1, 2], [1, 8, 1, 2, 2]], [[1, 16, 2, 1, 1], [1, 16, 1, 2, 1]]])
    generation = dict(silence_frame=[int(v) for v in range(3, 3 + lm["n_codebooks"])], silence_prefill_frames=3,
                      silence_prefill_max_frames=30, decode_context_frames=30, overlap_frames=4, headroom_db=3.0,
                      output_limit_dbfs=-1.0, temperature=0.75, topk=8, top_p=0.69, min_p=0.0, repetition_penalty=2.4,
                      repetition_window=96, repetition_codebooks=2, languages={"en_us": "en", "nl": None},
                      markup_tags=["laugh"])
    return {"model_type": "zonos3_mini", "sampling_rate": 44100, "lm": lm, "codec": codec,
            "speaker_encoder": speaker, "generation": generation}


class Words:
    """Stands in for the tokenizer of a tiny model: one id a character."""

    def encode(self, text):
        self.ids = [2] + [4 + ord(c) % 26 for c in text] + [3]
        return self


def randomize(model, seed):
    g = torch.Generator().manual_seed(seed)
    for name, p in model.named_parameters():
        noise = torch.randn(p.shape, generator=g)
        last = name.rsplit(".", 1)[-1]
        if last == "running_var":
            p.data = 0.5 + noise.abs()
        elif last in ("running_mean", "bias", "A_log", "dt_bias", "balancing_biases", "inputs_weights"):
            p.data = 0.3 * noise
        elif p.ndim == 1 or last == "temp":
            p.data = 1.0 + 0.2 * noise
        elif "embed" in name or last == "codebook" or last == "block_attnres_queries":
            p.data = 0.5 * noise
        else:
            fan = p[0].numel() if p.ndim < 4 or "experts" not in name else p.shape[-1]
            p.data = noise * (1.5 / math.sqrt(fan))
    c = model.config["codec"]
    model.codec.to_external_kernel.data = sinc_resample_kernel(c["resample_orig"], c["resample_new"], 16)[0]
    # Head outputs near silence, so that the exponential stays small.
    for out in model.codec.head.outs:
        out.weight.data *= 0.3


def sampling_of(generation, codebooks, **over):
    g = dict(generation, **over)
    return _Sampling(temperature=g["temperature"], topk=g["topk"], top_p=g["top_p"], min_p=g["min_p"],
                     repetition_window=g["repetition_window"], repetition_penalty=g["repetition_penalty"],
                     repetition_codebooks=min(g["repetition_codebooks"], codebooks))


def lm_all(model, branch, rows=None):
    """Logits of every row of a prompt, and of `rows` after it."""
    ids = branch.rows if rows is None else torch.cat((branch.rows, torch.stack(list(rows))))
    return model.lm(ids, Zonos3MiniCache(), speaker_rows=branch.speaker_rows(), condition_rows=branch.condition_rows())


def tiny(out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, (name, variant) in enumerate(TINY.items()):
        config = tiny_config(variant)
        c, n = config["lm"], config["lm"]["n_codebooks"]
        model = Model(config, Words())
        randomize(model, 7 + i)
        model.eval()
        g = torch.Generator().manual_seed(100 + i)
        out = {k: v.clone().contiguous() for k, v in model.state_dict().items()}
        meta = {"config": json.dumps(config)}

        # The language model: a reference prefix, then a speaker row, both with conditions.
        ref = torch.randint(0, c["codebook_size"], (37, n), generator=g, dtype=torch.int32)
        emb = torch.randn(c["speaker_embedding_dim"], generator=g)
        out["ref.codes"], out["ref.embedding"] = ref, emb
        buckets = [1, c["condition_bucket_counts"][1], 2]
        prompts = {
            "codes": dict(speaker_reference_codes=ref, condition_ids=buckets),
            "embedding": dict(speaker_embedding=emb, condition_ids=buckets),
            "plain": dict(condition_ids=c["condition_bucket_counts"], silence_prefill_frames=0),
        }
        for key, args in prompts.items():
            cond, _, _ = model.build_prompt("Hello, tiny model.", **args)
            out[f"lm.{key}.rows"], out[f"lm.{key}.logits"] = cond.rows, lm_all(model, cond)

        # Whole takes: every sampler option, the seed's draws and the end of speech.
        takes = [
            ("codes", 1.0, 1, {}), ("codes", 2.0, 2, {}), ("embedding", 1.0, 3, {"top_p": 1.0, "topk": 100}),
            ("embedding", 0.0, 4, {"min_p": 0.2, "temperature": 1.3}), ("plain", 1.0, 9, {"repetition_penalty": 1.0}),
            ("codes", 1.0, 2**40 + 6, {"repetition_window": 5, "topk": 3, "repetition_codebooks": 1}),
        ]
        for t, (key, scale, seed, over) in enumerate(takes):
            cond, twin, silence = model.build_prompt("Take.", speaker_cfg=scale != 1.0, **prompts[key])
            sampling = sampling_of(config["generation"], n, **over)
            rows, eos = model.generate_rows(cond, twin, cfg_scale=scale, sampling=sampling, seed=seed,
                                            max_new_frames=60)
            codes, start = model.take_codes(rows, eos, silence)
            out[f"take{t}.rows"], out[f"take{t}.codes"] = torch.stack(rows), codes.contiguous()
            meta[f"take{t}"] = json.dumps(dict(prompt=key, cfg=scale, seed=str(seed), eos=eos, start=start,
                                               sampling=over))
        meta["takes"] = str(len(takes))

        # The decoder, longer than every context.
        codes = torch.randint(0, c["codebook_size"], (23, n), generator=g)
        audio = model.decode_codes(codes)
        out["codec.codes"], out["codec.audio"] = codes, audio
        loud = audio / audio.abs().max() * 1.9
        out["stage.in"], out["stage.out"] = loud, model.output_stage(loud, 1.0, 1.0)

        # The speaker encoder, in the first model only: 16 kHz, and stereo at another rate past the length limit.
        if i:
            out = {k: v for k, v in out.items() if not k.startswith("speaker_encoder.")}
        t = torch.arange(4000) / 16000
        clip = 0.3 * torch.sin(2 * math.pi * (200 + 900 * t) * t) + 0.02 * torch.randn(4000, generator=g)
        stereo = torch.stack((clip, 0.5 * clip.flip(0))).repeat(1, 2)
        for key, wav, rate in (("mono", clip, 16000), ("stereo", stereo, 22050)) if not i else ():
            out[f"speaker.{key}.wav"] = wav.contiguous()
            out[f"speaker.{key}.embedding"] = model.speaker_encoder(wav, rate)[0]
            meta[f"speaker.{key}.rate"] = str(rate)
        save_file({k: v.detach().contiguous().clone() for k, v in out.items()}, out_dir / f"{name}.safetensors", meta)
        print(name, sum(v.numel() for v in model.state_dict().values()), "parameters",
              [len(out[f"take{t}.codes"]) for t in range(len(takes))], "frames", float(audio.abs().max()))


def load(checkpoint):
    from tokenizers import Tokenizer

    checkpoint = Path(checkpoint)
    config = json.loads((checkpoint / "config.json").read_text())
    with torch.device("meta"):
        model = Model(config, Tokenizer.from_file(str(checkpoint / "tokenizer.json")))
    state = {}
    with safe_open(checkpoint / "model.safetensors", "pt") as f:
        for name in f.keys():
            state[name] = f.get_tensor(name).float()
    model.load_state_dict(state, strict=True, assign=True)
    model.eval()
    return model, load_file(checkpoint / "voices.safetensors")


REAL = [
    # name, text, voice, speaker mode, seed, conditions, cfg
    ("hello", "Hello! This is ZONOS3-Mini running in transformers.", "Savannah", "reference", 0, None, 1.0),
    ("fox", "The quick brown fox jumps over the lazy dog, and nobody was surprised.", "Cillian", "embedding", 1,
     {0: 6, 2: 12}, 1.0),
    ("german", "Guten Morgen, wie geht es Ihnen heute?", "Liesel", "reference", 2, None, 1.0),
    ("cfg", "Speaker guidance makes the voice stronger.", "Wyatt", "reference", 3, None, 2.0),
]


def conditions(model, given):
    counts = model.config["lm"]["condition_bucket_counts"]
    return [int((given or {}).get(i, n)) for i, n in enumerate(counts)]


def take(model, voices, text, voice, mode, seed, given=None, cfg=1.0, max_new_frames=None):
    source = ({"speaker_reference_codes": voices[f"{voice}.codes"].to(torch.int32)} if mode == "reference" else
              {"speaker_embedding": voices[f"{voice}.embedding"].float()})
    cond, twin, silence = model.build_prompt(text, condition_ids=conditions(model, given), speaker_cfg=cfg != 1.0,
                                             **source)
    sampling = sampling_of(model.config["generation"], model.config["lm"]["n_codebooks"])
    budget = max_new_frames or model.config["lm"]["max_seqlen"] - len(cond.rows)
    rows, eos = model.generate_rows(cond, twin, cfg_scale=cfg, sampling=sampling, seed=seed, max_new_frames=budget)
    codes, _ = model.take_codes(rows, eos, silence)
    return cond, rows, codes


@torch.no_grad()
def real(checkpoint, out_path, wav=None):
    model, voices = load(checkpoint)
    out, meta = {}, {"cases": json.dumps([r[0] for r in REAL])}
    for name, text, voice, mode, seed, given, cfg in REAL:
        cond, rows, codes = take(model, voices, text, voice, mode, seed, given, cfg)
        out[f"{name}.prompt"], out[f"{name}.rows"] = cond.rows, torch.stack(rows)
        # Every tenth prompt row and every generated one, recomputed in one pass.
        logits = lm_all(model, cond, rows)
        keep = list(range(0, len(cond.rows), 10)) + list(range(len(cond.rows), len(logits), 4))
        out[f"{name}.kept"], out[f"{name}.logits"] = torch.tensor(keep), logits[keep]
        raw = model.decode_codes(codes)
        out[f"{name}.codes"], out[f"{name}.audio"] = codes, raw
        out[f"{name}.waveform"] = model.output_stage(raw)
        meta[name] = json.dumps(dict(text=text, voice=voice, mode=mode, seed=seed, conditions=conditions(model, given),
                                     cfg=cfg))
        print(name, len(cond.rows), "prompt rows,", len(codes), "frames", flush=True)
    if wav:
        pcm, rate = read_wav(wav)
        out["speaker.wav"], out["speaker.embedding"] = pcm, model.speaker_encoder(pcm, rate)[0]
        meta["speaker.rate"] = str(rate)
    save_file({k: v.contiguous().clone() for k, v in out.items()}, out_path, meta)


def read_wav(path):
    import wave

    with wave.open(str(path)) as f:
        assert f.getsampwidth() == 2
        pcm = np.frombuffer(f.readframes(f.getnframes()), "<i2").reshape(-1, f.getnchannels()).T
        return torch.from_numpy(pcm.astype(np.float32) / 32768.0).squeeze(0).contiguous(), f.getframerate()


def write_wav(path, pcm, rate):
    import wave

    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((pcm.clamp(-1, 1) * 32767).round().to(torch.int16).numpy().tobytes())


def normalizer(tags):
    import zyphra_textnorm

    return zyphra_textnorm.Normalizer(list(tags))


@torch.no_grad()
def speak(checkpoint, out_dir, texts, voice, mode, seed, normalize):
    model, voices = load(checkpoint)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    norm = normalizer(model.config["generation"]["markup_tags"]) if normalize else None
    for i, text in enumerate(Path(texts).read_text().splitlines()):
        spoken = norm.normalize(text, "en") if norm else text
        _, _, codes = take(model, voices, spoken, voice, mode, seed + i, max_new_frames=900)
        pcm = model.output_stage(model.decode_codes(codes)) if len(codes) else torch.zeros(0)
        write_wav(out_dir / f"{i:03}.wav", pcm, model.config["sampling_rate"])
        save_file({"codes": codes.contiguous().clone()}, out_dir / f"{i:03}.safetensors")
        print(i, len(codes), spoken, flush=True)


def text(checkpoint, out_path, texts):
    from tokenizers import Tokenizer

    config = json.loads((Path(checkpoint) / "config.json").read_text())
    tok = Tokenizer.from_file(str(Path(checkpoint) / "tokenizer.json"))
    norm = normalizer(config["generation"]["markup_tags"])
    rows = []
    lines = Path(texts).read_text()
    for line in json.loads(lines) if texts.endswith(".json") else lines.split("\n"):
        rows.append({"text": line, "normalized": norm.normalize(line, "en"), "ids": tok.encode(line).ids})
    Path(out_path).write_text(json.dumps(rows, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("tiny")
    s.add_argument("out")
    s = sub.add_parser("real")
    s.add_argument("checkpoint")
    s.add_argument("out")
    s.add_argument("--wav", help="a 16-bit clip for the speaker encoder")
    s = sub.add_parser("speak")
    s.add_argument("checkpoint")
    s.add_argument("out")
    s.add_argument("texts")
    s.add_argument("--voice", default="Savannah")
    s.add_argument("--mode", default="reference", choices=("reference", "embedding"))
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--normalize", action="store_true")
    s = sub.add_parser("text")
    s.add_argument("checkpoint")
    s.add_argument("out")
    s.add_argument("texts")
    a = p.parse_args()
    if a.cmd == "tiny":
        with torch.no_grad():
            tiny(a.out)
    elif a.cmd == "real":
        real(a.checkpoint, a.out, a.wav)
    elif a.cmd == "speak":
        speak(a.checkpoint, a.out, a.texts, a.voice, a.mode, a.seed, a.normalize)
    else:
        text(a.checkpoint, a.out, a.texts)


if __name__ == "__main__":
    main()
