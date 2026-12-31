#!/usr/bin/env python3
"""Reference for rlx-miskal: miskal's network and decoding in plain PyTorch.

A transcription of the authors' published code, github.com/freyavoiceai/miskal at commit 4380a44
(Apache-2.0, Copyright Freya, Inc.): training/{model,encoder,layers,lm,quant,export_v2,pack3}.py for
the network, the search and the containers, src/lmdec.rs for how the passes are put together. It
does not import or run their code. Needs torch, numpy, numba, safetensors and libzstd.

  miskal_dump_reference.py info MODEL...                      header, and a check of the rANS decoder
  miskal_dump_reference.py dump DIR OUT.safetensors WAV...    activations, tokens and scores
  miskal_dump_reference.py text DIR WAV...                    text only, one JSON line per file
  miskal_dump_reference.py fixtures OUTDIR                    small random models with their outputs

Options: --lm (use the .tlm beside the model), --greedy, --f64, --model NAME.
"""
import argparse, ctypes, glob, json, math, os, struct, sys, time, wave

import numba
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.numpy import save_file

# ---------------------------------------------------------------- containers

Z = ctypes.CDLL("libzstd.so.1")
Z.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong
Z.ZSTD_getFrameContentSize.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
Z.ZSTD_decompress.restype = ctypes.c_size_t
Z.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
Z.ZSTD_compress.restype = ctypes.c_size_t
Z.ZSTD_compress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int]
Z.ZSTD_isError.argtypes = [ctypes.c_size_t]


def unzstd(b):
    n = Z.ZSTD_getFrameContentSize(b, len(b))
    assert n < 1 << 31, "no content size"
    out = ctypes.create_string_buffer(max(n, 1))
    r = Z.ZSTD_decompress(out, n, b, len(b))
    assert not Z.ZSTD_isError(r) and r == n
    return out.raw[:n]


def zstd(b, level=19):
    out = ctypes.create_string_buffer(len(b) * 2 + 1024)
    r = Z.ZSTD_compress(out, len(out), b, len(b), level)
    assert not Z.ZSTD_isError(r)
    return out.raw[:r]


def cdf(counts):
    """constriction 0.5's fast categorical model: 24-bit cumulative weights, sums in f32."""
    c = np.asarray(counts, np.float64) + 1.0
    p = (c / c.sum()).astype(np.float32)
    total = np.float32(0)
    for x in p:
        total = np.float32(total + x)
    scale = np.float32(np.float32((1 << 24) - len(p)) / total)
    out, acc = [], np.float32(0)
    for i, x in enumerate(p):
        out.append(int(np.float32(acc * scale)) + i)
        acc = np.float32(acc + x)
    return np.array(out + [1 << 24], np.uint64)


@numba.njit
def _ans_decode(words, n, c):
    k, state = len(words), np.uint64(0)
    for _ in range(2):
        if k > 0:
            k -= 1
            state = (state << np.uint64(32)) | np.uint64(words[k])
    out = np.empty(n, np.uint8)
    for i in range(n):
        q = state & np.uint64((1 << 24) - 1)
        s = 0
        while c[s + 1] <= q:
            s += 1
        out[i] = s
        state = (state >> np.uint64(24)) * (c[s + 1] - c[s]) + (q - c[s])
        if state < np.uint64(1 << 32) and k > 0:
            k -= 1
            state = (state << np.uint64(32)) | np.uint64(words[k])
    return out, k, state


@numba.njit
def _ans_encode(sym, c):
    state, out = np.uint64(0), []
    for i in range(len(sym) - 1, -1, -1):
        s = sym[i]
        p = c[s + 1] - c[s]
        if (state >> np.uint64(40)) >= p:
            out.append(state & np.uint64(0xFFFFFFFF))
            state = state >> np.uint64(32)
        state = ((state // p) << np.uint64(24)) | (state % p + c[s])
    while state > 0:
        out.append(state & np.uint64(0xFFFFFFFF))
        state = state >> np.uint64(32)
    return out


CHECKS = []


def rans_decode(b, n, counts):
    out, left, state = _ans_decode(np.frombuffer(b, "<u4").copy(), n, cdf(counts))
    same = np.bincount(out, minlength=len(counts)).tolist() == list(counts)
    CHECKS.append(left == 0 and state == 0 and same)
    return out


def rans_encode(sym, counts):
    return np.array(_ans_encode(sym, cdf(counts)), np.uint32).tobytes()


def symbols(t, b, n):
    return rans_decode(b, n, t["counts"]) if t["codec"] == "rans" else np.frombuffer(unzstd(b), np.uint8)


def stream(codec, b):
    if codec == "raw":
        return b
    b = unzstd(b)
    if codec == "planes-zstd":
        return np.frombuffer(b, np.uint8).reshape(2, -1).T.tobytes()
    assert codec == "zstd", codec
    return b


def cut(b, t, off="off", n="len"):
    return b[t[off] : t[off] + t[n]]


def widen(q, s, shape, group):
    n = len(q)
    if group == 0:
        return (q.reshape(shape[0], -1).astype(np.float32) * s[:, None]).reshape(shape)
    q = np.concatenate([q, np.zeros(-n % group, q.dtype)]).reshape(-1, group)
    return (q.astype(np.float32) * s[:, None]).reshape(-1)[:n].reshape(shape)


QMAX = {"ternary": 1, "int3": 3, "int4": 7}


def read_lct(path):
    """-> header, {name: f32 array}, the built-in language model or None."""
    b = open(path, "rb").read()
    assert b[:4] in (b"LCT2", b"LCT3"), path
    codec, hn = struct.unpack("<BI", b[4:9])
    h = b[9 : 9 + hn]
    h = json.loads(unzstd(h) if codec == 1 else h)
    pay = b[9 + hn :]
    scales = stream(h["scales"]["codec"], cut(pay, h["scales"])) if b[:4] == b"LCT3" else pay
    sd = {}
    for t in h["tensors"]:
        q = symbols(t, cut(pay, t), t["n"]).astype(np.int16) - QMAX[t["fmt"]]
        s = np.frombuffer(cut(scales, t, "soff", "slen"), np.float16).astype(np.float32)
        sd[t["name"]] = widen(q, s, t["shape"], t["group"])
    sm = h["small"]
    a = np.frombuffer(stream(sm["codec"], cut(pay, sm)), np.float16).astype(np.float32)
    o = 0
    for name, shape in zip(sm["names"], sm["shapes"]):
        n = int(np.prod(shape)) if shape else 1
        sd[name] = a[o : o + n].reshape(shape)
        o += n
    assert o == len(a)
    lm = read_tlm(cut(pay, h["vocab_lm"])) if h.get("vocab_lm") else None
    return h, sd, lm


def tlm1(b):
    if b[:4] == b"TLM1":
        return b
    assert b[:4] == b"TLM2"
    (hn,) = struct.unpack("<I", b[4:8])
    h, enc = json.loads(unzstd(b[8 : 8 + hn])), b[8 + hn :]
    pay = bytearray(h["plen"])
    for c in h["codes"]:
        per = {"trit5": 5, "nib4": 2}[c["kind"]]
        s = symbols(c, cut(enc, c, "eoff", "elen"), c["len"] * per).reshape(-1, per).astype(np.uint16)
        w = [1, 3, 9, 27, 81] if per == 5 else [1, 16]
        pay[c["off"] : c["off"] + c["len"]] = (s * np.array(w, np.uint16)).sum(1).astype(np.uint8).tobytes()
    for key in ("f16", "raw"):
        m, p = h[key], 0
        if m["ranges"]:
            d = stream(m["codec"], cut(enc, m, "eoff", "elen"))
            for o, n in m["ranges"]:
                pay[o : o + n] = d[p : p + n]
                p += n
    hb = h["tlm1_header"].encode()
    return b"TLM1" + struct.pack("<I", len(hb)) + hb + bytes(pay)


def read_tlm(b):
    b = tlm1(b)
    (hn,) = struct.unpack("<I", b[4:8])
    h, pay, sd = json.loads(b[8 : 8 + hn]), b[8 + hn :], {}
    for t in h["tensors"]:
        c = np.frombuffer(cut(pay, t), np.uint8).astype(np.int16)
        s = np.frombuffer(cut(pay, t, "soff", "slen"), np.float16).astype(np.float32)
        if t["fmt"] == "ternary":
            q = np.stack([c // 3**i % 3 for i in range(5)], 1).reshape(-1)[: t["n"]] - 1
            sd[t["name"]] = widen(q, s, t["shape"], 0)
        else:
            q = np.stack([c & 15, c >> 4], 1).reshape(-1)[: t["n"]] - 7
            sd[t["name"]] = widen(q, s, t["shape"], t["group"])
    m, o = h["norms"], 0
    a = np.frombuffer(cut(pay, m), np.float16).astype(np.float32)
    for name, shape in zip(m["names"], m["shapes"]):
        n = int(np.prod(shape))
        sd[name] = a[o : o + n].reshape(shape)
        o += n
    return h["config"], sd


# ---------------------------------------------------------------- network

DEFAULTS = dict(
    sample_rate=16000, n_mels=80, n_fft=512, win_length=400, hop_length=160, preemph=0.97,
    log_zero_guard=2.0**-24, stft_causal=False, vocab_size=2048, d_model=320, n_heads=5, ff_mult=8 / 3,
    macaron=True, conv_kernel=15, conv_causal=False, stem_channels=128, stem_downsample=3, n_prelude=2,
    n_core=2, n_coda=1, loops_max=8, loops_eval=6, state_norm=False, post_norm=True, clean_loop0=False,
    loop_film=False, ctc_feedback=False, rope_theta=10000.0, gated_attn=True, rnnt=False, factorized_lm=False,
)  # fmt: skip


def slaney(sr, n_fft, n_mels):
    sp, lh, lm, step = 200.0 / 3, 1000.0, 15.0, math.log(6.4) / 27.0
    top = sr / 2
    top = lm + math.log(top / lh) / step if top >= lh else top / sp
    m = torch.linspace(0.0, top, n_mels + 2, dtype=torch.float64)
    hz = torch.where(m >= lm, lh * torch.exp(step * (m - lm)), sp * m)
    f = torch.linspace(0, sr / 2, n_fft // 2 + 1, dtype=torch.float64)
    d = hz[1:] - hz[:-1]
    r = hz[:, None] - f[None]
    w = torch.clamp(torch.minimum(-r[:-2] / d[:-1, None], r[2:] / d[1:, None]), min=0)
    return (w * (2.0 / (hz[2:] - hz[:n_mels]))[:, None]).float()


def rms(x, w, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


class Net:
    def __init__(self, cfg, sd, lm=None, dtype=torch.float32):
        self.c = {**DEFAULTS, **cfg}
        self.w = {k: torch.from_numpy(np.array(v)).to(dtype) for k, v in sd.items()}
        self.dt = dtype
        self.ilm = Lm(*lm, dtype) if lm else None
        self.beta = float(self.w["lm_beta"]) if lm else 0.0
        self.fb = slaney(self.c["sample_rate"], self.c["n_fft"], self.c["n_mels"]).to(dtype)
        self.win = torch.hann_window(self.c["win_length"], periodic=False).to(dtype)

    def mel(self, x):
        c = self.c
        x = torch.cat((x[:1], x[1:] - c["preemph"] * x[:-1]))
        n = len(x) // c["hop_length"] + 1
        if c["stft_causal"]:
            n = max(len(x) - c["hop_length"], 0) // c["hop_length"] + 1
            x = F.pad(x, (c["n_fft"] - c["hop_length"], 0))
        s = torch.stft(x, c["n_fft"], c["hop_length"], c["win_length"], window=self.win, return_complex=True,
                       center=not c["stft_causal"], pad_mode="constant")  # fmt: skip
        m = torch.log(self.fb @ (s.real.pow(2) + s.imag.pow(2)) + c["log_zero_guard"])
        return m[:, :n].T

    def lin(self, x, name):
        return F.linear(x, self.w[name + ".weight"], self.w.get(name + ".bias"))

    def stem(self, m):
        def conv(x, name, groups):
            w, b = self.w[f"stem.{name}.weight"], self.w[f"stem.{name}.bias"]
            return F.conv2d(F.pad(x, (1, 1, 2, 0)), w, b, stride=2, groups=groups)

        ch = self.c["stem_channels"]
        x = F.relu(conv(m[None, None], "conv1", 1))
        for i in range(2, self.c["stem_downsample"] + 1):
            x = conv(x, f"dw{i}", ch)
            x = F.relu(F.conv2d(x, self.w[f"stem.pw{i}.weight"], self.w[f"stem.pw{i}.bias"]))
        return self.lin(x[0].permute(1, 0, 2).reshape(x.shape[2], -1), "stem.out")

    def ff(self, x, p):
        a, b = self.lin(x, p + ".w12").chunk(2, -1)
        return self.lin(F.silu(a) * b, p + ".w3")

    def attn(self, x, p):
        t, h = len(x), self.c["n_heads"]
        q, k, v = self.lin(x, p + ".qkv").view(t, 3, h, -1).permute(1, 2, 0, 3)
        dk = q.shape[-1]
        inv = 1.0 / (self.c["rope_theta"] ** (torch.arange(0, dk, 2, dtype=torch.float32) / dk))
        a = torch.arange(t).float()[:, None] * inv
        cos, sin = a.cos().to(self.dt), a.sin().to(self.dt)

        def rope(x):
            a, b = x[..., : dk // 2], x[..., dk // 2 :]
            return torch.cat((a * cos - b * sin, a * sin + b * cos), -1)

        q, k = rope(rms(q, self.w[p + ".q_norm.weight"])), rope(rms(k, self.w[p + ".k_norm.weight"]))
        o = (torch.softmax(q @ k.transpose(1, 2) / math.sqrt(dk), -1) @ v).transpose(0, 1)
        if self.c["gated_attn"]:
            o = o * torch.sigmoid(self.lin(x, p + ".gate"))[..., None]
        return self.lin(o.reshape(t, -1), p + ".out")

    def conv(self, x, p):
        k = self.c["conv_kernel"]
        x = F.glu(self.lin(x, p + ".pw1"), -1).T[None]
        x = F.pad(x, (k - 1, 0) if self.c["conv_causal"] else ((k - 1) // 2, k // 2))
        x = F.conv1d(x, self.w[p + ".dw.weight"], self.w[p + ".dw.bias"], groups=x.shape[1])[0].T
        return self.lin(F.silu(rms(x, self.w[p + ".norm.weight"])), p + ".pw2")

    def block(self, x, p, film=None):
        parts = [("n2", self.attn, "attn", 1.0), ("n3", self.conv, "conv", 1.0), ("n4", self.ff, "ff2", 1.0)]
        if self.c["macaron"]:
            parts = [("n1", self.ff, "ff1", 0.5)] + parts[:2] + [("n4", self.ff, "ff2", 0.5)]
        for i, (n, f, name, by) in enumerate(parts):
            y = rms(x, self.w[f"{p}.{n}.weight"])
            if film is not None:
                y = y * (1.0 + film[i, 0]) + film[i, 1]
            x = x + by * f(y, f"{p}.{name}")
        return rms(x, self.w[p + ".n5.weight"]) if self.c["post_norm"] else x

    def encode(self, pcm, loops=None, trace=None):
        c, w = self.c, self.w
        t = trace if trace is not None else {}
        t["mel"] = m = self.mel(pcm)
        t["stem"] = x = self.stem(m)
        for i in range(c["n_prelude"]):
            x = self.block(x, f"prelude.{i}")
        t["prelude"] = h = e = x
        for i in range(loops or c["loops_eval"]):
            li = min(i, c["loops_max"] - 1)
            if c["clean_loop0"] and i == 0:
                h = e + w["loop_emb"][li]
            else:
                fb = 0.0
                if i > 0 and c["ctc_feedback"]:
                    p = torch.softmax(self.lin(rms(h, w["head_norm.weight"]), "head"), -1)
                    fb = rms(p @ w["head.weight"], w["fb_scale"])
                if c["state_norm"]:
                    h = rms(h, w["state_norm.weight"])
                h = h + e + w["loop_emb"][li] + fb
            for j in range(c["n_core"]):
                h = self.block(h, f"core.{j}", w["core_film"][li, j] if c["loop_film"] else None)
            t[f"loop{i + 1}"] = h
        for i in range(c["n_coda"]):
            h = self.block(h, f"coda.{i}")
        t["enc"] = h = rms(h, w["head_norm.weight"])
        return h

    # ---- transducer

    def pred(self, ctx):
        """[(token before last, last token)] -> n x joint."""
        w = self.w["rnnt.conv.weight"]
        e = self.w["rnnt.emb.weight"][torch.tensor(ctx)].transpose(1, 2)
        g = F.relu(F.conv1d(e, w, self.w["rnnt.conv.bias"], groups=w.shape[0] // w.shape[1]))[..., 0]
        return self.lin(g, "rnnt.pred_proj")

    def joint(self, ep, pp, lp, bias):
        g = self.lin(torch.tanh(ep + pp), "rnnt.out")
        if lp is not None:
            g = torch.cat([g[..., :-1] + self.beta * lp[..., :-1], g[..., -1:]], -1)
        if bias:
            g = torch.cat([g[..., :-1], g[..., -1:] + bias], -1)
        return g


class Lm:
    def __init__(self, cfg, sd, dtype=torch.float32):
        self.c, self.dt = cfg, dtype
        self.w = {k: torch.from_numpy(np.array(v)).to(dtype) for k, v in sd.items()}
        dh = cfg["d_model"] // cfg["n_heads"]
        inv = 1.0 / (cfg.get("rope_base", 10000.0) ** (torch.arange(0, dh, 2, dtype=torch.float32) / dh))
        a = torch.outer(torch.arange(cfg["max_seq_len"], dtype=torch.float32), inv)
        self.cos, self.sin = a.cos().to(dtype), a.sin().to(dtype)
        self.memo = {}

    def step(self, state, tok):
        """One token after a state (a list of (keys, values) per layer)."""
        c, w = self.c, self.w
        nh, nk = c["n_heads"], c["n_kv_heads"]
        dh = c["d_model"] // nh
        p = min(state[0][0].shape[1] if state else 0, c["max_seq_len"] - 1)

        def rope(x):
            a, b = x[..., ::2], x[..., 1::2]
            cos, sin = self.cos[p], self.sin[p]
            return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)

        x, new = w["tok_emb.weight"][tok], []
        for i in range(c["n_layers"]):
            b = f"blocks.{i}."
            lin = lambda y, n: w[b + n + ".weight"] @ y
            norm = lambda y, n: rms(y, w[b + n + ".weight"])
            h = norm(x, "norm1")
            q = rope(lin(h, "q_proj").view(nh, 1, dh))
            k, v = rope(lin(h, "k_proj").view(nk, 1, dh)), lin(h, "v_proj").view(nk, 1, dh)
            if state:
                k, v = torch.cat([state[i][0], k], 1), torch.cat([state[i][1], v], 1)
            new.append((k[:, 1 - c["max_seq_len"] :], v[:, 1 - c["max_seq_len"] :]))
            r = nh // nk
            a = torch.softmax(q @ k.repeat_interleave(r, 0).transpose(1, 2) / math.sqrt(dh), -1)
            y = (a @ v.repeat_interleave(r, 0)).reshape(-1)
            x = x + lin(norm(y, "sub_attn_norm"), "o_proj")
            h = norm(x, "norm2")
            f = F.relu(lin(h, "gate_proj")).square() * lin(h, "up_proj")
            x = x + lin(norm(f, "sub_ffn_norm"), "down_proj")
        lp = torch.log_softmax(w["tok_emb.weight"] @ rms(x, w["final_norm.weight"]), -1)
        return new, lp

    def after(self, seq):
        """(state, log-probabilities) after BOS and the tokens of seq."""
        if seq not in self.memo:
            if seq:
                self.memo[seq] = self.step(self.after(seq[:-1])[0], seq[-1])
            else:
                self.memo[seq] = self.step([], self.c["vocab_size"])
        return self.memo[seq]


# ---------------------------------------------------------------- decoding


def logadd(a, b):
    return a + math.log1p(math.exp(b - a)) if a >= b else b + math.log1p(math.exp(a - b))


class Decoding:
    loops, beam, blank_bias, ctc, lm, bonus, offsets, rms_db = 8, 8, 0.0, 0.2, 0.0, 0.0, (0, 427, 853), -20.0

    def __init__(self, **kw):
        for k, v in kw.items():
            assert hasattr(self, k), k
            setattr(self, k, v)


def scored(cfg_lang, lm):
    """The settings behind the published scores."""
    if cfg_lang == "tr":
        return Decoding()
    if lm:
        return Decoding(blank_bias=-0.5, ctc=0.5, lm=0.3, bonus=1.0)
    return Decoding(blank_bias=-0.5, ctc=0.5)


def loudness(x, db):
    r = math.sqrt(np.mean(x.astype(np.float64) ** 2)) if len(x) else 0.0
    if db >= 0 or r <= 0 or 20 * math.log10(r) < -65:
        return x
    g, peak = 10 ** (db / 20) / r, float(np.abs(x).max())
    if peak * g > 0.95:
        g = 0.95 / peak
    return x * np.float32(g)


def greedy(net, enc, bias=0.0, max_sym=3):
    v = net.c["vocab_size"]
    ep, seq = net.lin(enc, "rnnt.enc_proj"), ()
    ctx = lambda s: ((v, v) + s)[-2:]
    pp = net.pred([ctx(seq)])
    for t in range(len(ep)):
        for _ in range(max_sym):
            lp = net.ilm.after(seq)[1] if net.ilm else None
            k = int(net.joint(ep[t], pp[0], lp, bias).argmax())
            if k == v:
                break
            seq += (k,)
            pp = net.pred([ctx(seq)])
    return list(seq)


def beam(net, ep, o, xlm):
    """Modified beam search, one symbol a frame at most; equal prefixes are added up."""
    v = net.c["vocab_size"]
    width = min(max(o.beam * 2, 8), v + 1)
    ctx = lambda s: ((v, v) + s)[-2:]
    beams = [((), 0.0)]
    for t in range(len(ep)):
        seqs = [s for s, _ in beams]
        ilm = torch.stack([net.ilm.after(s)[1] for s in seqs]) if net.ilm else None
        lp = torch.log_softmax(net.joint(ep[t], net.pred([ctx(s) for s in seqs]), ilm, o.blank_bias), -1)
        if xlm:
            lp[:, :v] = lp[:, :v] + o.lm * torch.stack([xlm.after(s)[1] for s in seqs])[:, :v]
        lp[:, :v] += o.bonus
        val, tok = lp.topk(width, -1)
        out = {}
        for (s, base), vs, ks in zip(beams, val.tolist(), tok.tolist()):
            for x, k in zip(vs, ks):
                n = s if k == v else s + (k,)
                out[n] = base + x if n not in out else logadd(out[n], base + x)
        beams = sorted(out.items(), key=lambda e: e[1], reverse=True)[: o.beam]
    return beams


def rescore(net, ep, ctc, seqs, o):
    """log P(y | x) over every alignment of the transducer, plus the CTC head's."""
    v, out = net.c["vocab_size"], []
    for s in seqs:
        pad = (v, v) + s
        pp = net.pred([pad[u : u + 2] for u in range(len(s) + 1)])
        ilm = torch.stack([net.ilm.after(s[:u])[1] for u in range(len(s) + 1)]) if net.ilm else None
        lp = torch.log_softmax(net.joint(ep[:, None], pp[None], ilm, o.blank_bias), -1).double().numpy()
        a = np.full(len(s) + 1, -1e30)
        a[0] = 0.0
        for t in range(len(ep)):
            for u in range(1, len(s) + 1):
                a[u] = np.logaddexp(a[u], a[u - 1] + lp[t, u - 1, s[u - 1]])
            a = a + lp[t, :, v]
        sc = a[-1]
        if o.ctc:
            if not s:
                c = float(ctc[:, v].sum())
            elif len(s) > len(ep):
                c = -1e30
            else:
                n = torch.tensor
                c = -float(F.ctc_loss(ctc[:, None], n(s), n([len(ep)]), n([len(s)]), blank=v, reduction="sum"))
                c = c if math.isfinite(c) else -1e30
            sc += o.ctc * c
        out.append(sc)
    return out


def decode(net, pcm, o, xlm=None, trace=None):
    xlm = xlm if o.lm else None
    x = loudness(pcm, o.rms_db)
    passes = []
    for pad in o.offsets:
        enc = net.encode(torch.from_numpy(np.concatenate([np.zeros(pad, np.float32), x])).to(net.dt), o.loops)
        passes.append((net.lin(enc, "rnnt.enc_proj"), torch.log_softmax(net.lin(enc, "head"), -1)))
    lists = [beam(net, ep, o, xlm) for ep, _ in passes]
    seqs = list(dict.fromkeys(s for l in lists for s, _ in l))
    each = [rescore(net, ep, ctc, seqs, o) for ep, ctc in passes]
    tot = [sum(e[i] for e in each) / len(each) for i in range(len(seqs))]
    for i, s in enumerate(seqs):
        if xlm:
            tot[i] += o.lm * sum(float(xlm.after(s[:u])[1][s[u]]) for u in range(len(s)))
        tot[i] += o.bonus * len(s)
    if trace is not None:
        trace.update(seqs=seqs, scores=tot, lists=lists)
    return list(seqs[int(np.argmax(tot))])


# ---------------------------------------------------------------- command line


def read_wav(path):
    with wave.open(path) as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (16000, 1, 2), path
        return np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / 32768


def open_dir(d, name, dtype, use_lm):
    f = sorted(glob.glob(d + "/*.fry") + glob.glob(d + "/*.lct2"), key=len)
    f = [x for x in f if name in x] if name else f
    h, sd, lm = read_lct(f[0])
    x = glob.glob(d + "/*.tlm") if use_lm else []
    xlm = Lm(*read_tlm(open(x[0], "rb").read()), dtype) if x else None
    lang = json.load(open(d + "/config.json")).get("language") or json.load(open(d + "/config.json")).get("preset")
    import sentencepiece

    sp = sentencepiece.SentencePieceProcessor(model_file=glob.glob(d + "/spm*.model")[0])
    return Net(h["config"], sd, lm, dtype), xlm, sp, scored(lang, xlm)


def small_model(seed, cfg, lm_cfg, path, xlm=False):
    """A random model in the published containers; returns the same model for the reference."""
    r = np.random.default_rng(seed)
    c = {**DEFAULTS, **cfg}
    d, v, ch = c["d_model"], c["vocab_size"], c["stem_channels"]
    hid = max(64, round(d * c["ff_mult"] / 64) * 64)
    fr = c["n_mels"]
    for _ in range(c["stem_downsample"]):
        fr = (fr - 1) // 2 + 1
    dk = d // c["n_heads"]
    big, small = [], []
    small += [("stem.conv1.weight", [ch, 1, 3, 3], 0.4), ("stem.conv1.bias", [ch], 0.1)]
    for i in range(2, c["stem_downsample"] + 1):
        small += [(f"stem.dw{i}.weight", [ch, 1, 3, 3], 0.4), (f"stem.dw{i}.bias", [ch], 0.1)]
        small += [(f"stem.pw{i}.weight", [ch, ch, 1, 1], 0.4), (f"stem.pw{i}.bias", [ch], 0.1)]
    big += [("stem.out.weight", [d, ch * fr], "int4", 64)]
    small += [("stem.out.bias", [d], 0.1)]
    blocks = [f"{k}.{i}" for k in ("prelude", "core", "coda") for i in range(c["n_" + k])]
    q = c.get("quant_attn") or "ternary"
    for b in blocks:
        for f in ("ff1", "ff2") if c["macaron"] else ("ff2",):
            big += [(f"{b}.{f}.w12.weight", [2 * hid, d], "ternary", c["ternary_group"])]
            big += [(f"{b}.{f}.w3.weight", [d, hid], "ternary", c["ternary_group"])]
        for n, s in (("attn.qkv", [3 * d, d]), ("attn.out", [d, d]), ("conv.pw1", [2 * d, d]), ("conv.pw2", [d, d])):
            big += [(f"{b}.{n}.weight", s, q, c["ternary_group"])]
        norms = ["n2", "n3", "n4", "conv.norm"] + ["n1"] * c["macaron"] + ["n5"] * c["post_norm"]
        small += [(f"{b}.{n}.weight", [d], None) for n in norms]
        small += [(f"{b}.attn.{n}.weight", [dk], None) for n in ("q_norm", "k_norm")]
        small += [(f"{b}.conv.dw.weight", [d, 1, c["conv_kernel"]], 0.3), (f"{b}.conv.dw.bias", [d], 0.1)]
        if c["gated_attn"]:
            small += [(f"{b}.attn.gate.weight", [c["n_heads"], d], 0.1), (f"{b}.attn.gate.bias", [c["n_heads"]], 0.5)]
    small += [("loop_emb", [c["loops_max"], d], 0.3), ("head_norm.weight", [d], None)]
    if c["loop_film"]:
        small += [("core_film", [c["loops_max"], c["n_core"], 4 if c["macaron"] else 3, 2, d], 0.2)]
    if c["ctc_feedback"]:
        small += [("fb_scale", [d], 0.5)]
    if c["state_norm"]:
        small += [("state_norm.weight", [d], None)]
    big += [("head.weight", [v + 1, d], "int4", 64)]
    small += [("head.bias", [v + 1], 0.2)]
    e, j = c["pred_dim"], c["joint_dim"]
    big += [("rnnt.emb.weight", [v + 1, e], "int4", 64), ("rnnt.pred_proj.weight", [j, e], "int4", 64)]
    big += [("rnnt.enc_proj.weight", [j, d], "int4", 64), ("rnnt.out.weight", [v + 1, j], "int4", 64)]
    small += [("rnnt.conv.weight", [e, 4, 2], 0.5), ("rnnt.conv.bias", [e], 0.1)]
    small += [("rnnt.pred_proj.bias", [j], 0.1), ("rnnt.enc_proj.bias", [j], 0.1), ("rnnt.out.bias", [v + 1], 0.2)]
    if lm_cfg and not xlm:
        small += [("lm_beta", [], None)]

    def codes(shape, fmt, group):
        n = int(np.prod(shape))
        m = QMAX[fmt]
        k = shape[0] if group == 0 else -(-n // group)
        s = (r.uniform(0.7, 1.3, k) * {1: 1.4, 3: 0.5, 7: 0.25}[m] / math.sqrt(n / shape[0])).astype(np.float16)
        return np.clip(np.round(r.normal(0, m / 2, n)), -m, m).astype(np.int16), s

    def coded(sym, k, rans):
        counts = np.bincount(sym, minlength=k).tolist()
        sym = sym.astype(np.uint8)
        return ("rans", counts, rans_encode(sym, counts)) if rans else ("zstd", None, zstd(sym.tobytes()))

    def planes(b):
        return zstd(np.frombuffer(b, np.uint8).reshape(-1, 2).T.tobytes())

    pay, scales, tens = b"", b"", []
    for i, (name, shape, fmt, group) in enumerate(big):
        if group and shape[1] % group:
            group = 0
        qv, s = codes(shape, fmt, group)
        if name == "rnnt.out.weight":
            s = (s * 3).astype(np.float16)
        codec, counts, b = coded(qv + QMAX[fmt], 2 * QMAX[fmt] + 1, i % 5 != 4)
        tens.append(dict(name=name, fmt=fmt, shape=shape, group=group, n=len(qv), codec=codec, counts=counts,
                         off=len(pay), len=len(b), soff=len(scales), slen=2 * len(s)))  # fmt: skip
        pay, scales = pay + b, scales + s.tobytes()
    sc = planes(scales)
    h = dict(v=3, config=cfg, tensors=tens, scales=dict(codec="planes-zstd", off=len(pay), len=len(sc), raw_len=len(scales)))
    pay += sc
    a = [r.normal(0, sd, sh) if sd else r.uniform(0.6, 1.4, sh) for _, sh, sd in small]
    b = b"".join(np.asarray(x).astype(np.float16).tobytes() for x in a)
    z = planes(b)
    h["small"] = dict(codec="planes-zstd", off=len(pay), len=len(z), names=[s[0] for s in small], shapes=[s[1] for s in small])
    pay += z
    if lm_cfg:
        c = lm_cfg
        dm, dh, ff = c["d_model"], c["d_model"] // c["n_heads"], c["d_ff"]
        ts = [("tok_emb.weight", [v + 1, dm], "int4", 64)]
        ns = [("final_norm.weight", [dm])]
        for i in range(c["n_layers"]):
            for n, s in (("q", [dm, dm]), ("k", [c["n_kv_heads"] * dh, dm]), ("v", [c["n_kv_heads"] * dh, dm]),
                         ("o", [dm, dm]), ("gate", [ff, dm]), ("up", [ff, dm]), ("down", [dm, ff])):  # fmt: skip
                ts.append((f"blocks.{i}.{n}_proj.weight", s, "ternary", 0))
            ns += [(f"blocks.{i}.{n}.weight", [ff if "ffn" in n else dm]) for n in ("norm1", "sub_attn_norm", "norm2", "sub_ffn_norm")]
        p1, enc, h1, cs, rg = 0, b"", [], [], []
        f16 = b""
        for i, (name, shape, fmt, group) in enumerate(ts):
            qv, s = codes(shape, fmt, group)
            if name == "tok_emb.weight":
                s = (s * 4).astype(np.float16)
            per = 5 if fmt == "ternary" else 2
            sym = np.concatenate([qv + QMAX[fmt], np.zeros(-len(qv) % per, np.int16)])
            codec, counts, b = coded(sym, 3 if per == 5 else 16, i % 4 != 3)
            n = len(sym) // per
            h1.append(dict(name=name, fmt=fmt, shape=shape, n=len(qv), group=group, off=p1, len=n, soff=p1 + n, slen=2 * len(s)))
            cs.append(dict(off=p1, len=n, kind="trit5" if per == 5 else "nib4", codec=codec, counts=counts, eoff=len(enc), elen=len(b)))
            rg.append((p1 + n, 2 * len(s)))
            p1, enc, f16 = p1 + n + 2 * len(s), enc + b, f16 + s.tobytes()
        nb = b"".join(r.uniform(0.6, 1.4, s).astype(np.float16).tobytes() for _, s in ns)
        rg.append((p1, len(nb)))
        t1 = dict(config={**c, "vocab_size": v}, tensors=h1, norms=dict(off=p1, len=len(nb), names=[n for n, _ in ns], shapes=[s for _, s in ns]))
        z = planes(f16 + nb)
        h2 = dict(v=2, tlm1_header=json.dumps(t1), plen=p1 + len(nb), codes=cs, f16=dict(ranges=rg, codec="planes-zstd", eoff=len(enc), elen=len(z)),
                  raw=dict(ranges=[], codec="raw", eoff=0, elen=0))  # fmt: skip
        hb = zstd(json.dumps(h2).encode())
        blob = b"TLM2" + struct.pack("<I", len(hb)) + hb + enc + z
        if xlm:
            open(path + ".tlm", "wb").write(blob)
        else:
            h["vocab_lm"] = dict(off=len(pay), len=len(blob), fmt="tlm2")
            pay += blob
    hb = zstd(json.dumps(h).encode())
    open(path + ".fry", "wb").write(b"LCT3" + struct.pack("<BI", 1, len(hb)) + hb + pay)


def fixtures(out):
    os.makedirs(out, exist_ok=True)
    base = dict(vocab_size=40, d_model=64, n_heads=2, stem_channels=4, n_prelude=1, n_core=2, n_coda=1, loops_max=3,
                loops_eval=3, rnnt=True, pred_dim=64, joint_dim=64, ternary_group=0)  # fmt: skip
    lm = dict(d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=128, max_seq_len=12)
    zs = {}
    for i, (n, level) in enumerate([(0, 3), (1, 3), (300, 3), (5000, 1), (40000, 3), (300000, 19)]):
        raw = ("".join(f"{j * j % 977} {j % 7}," for j in range(n)) if i != 2 else "z" * n).encode()[:n]
        zs[f"{n}"] = np.frombuffer(zstd(raw, level), np.uint8)
    # few symbols, no repeats: Huffman weights written out, one stream and four
    q = np.random.default_rng(7).choice(4, 9000, p=[0.7, 0.2, 0.06, 0.04]).astype(np.uint8)
    zs.update(noise=np.frombuffer(zstd(q.tobytes()), np.uint8), noise_raw=q)
    save_file(zs, out + "/zstd.safetensors")
    r = np.random.default_rng(5)
    t = np.arange(16000) / 16000
    pcm = 0.3 * np.sin(2 * np.pi * (200 + 900 * t) * t) * np.sin(9 * t) ** 2 + r.normal(0, 0.01, len(t))
    pcm = np.round(pcm * 32767).astype(np.int16)
    x = pcm.astype(np.float32) / 32768
    kinds = {
        "published": (dict(clean_loop0=True, loop_film=True, ctc_feedback=True), lm, True),
        "factorized": (dict(clean_loop0=True, loop_film=True, ctc_feedback=True, factorized_lm=True, quant_attn="int3"), lm, False),
        "other": (dict(macaron=False, post_norm=False, state_norm=True, ctc_feedback=True, gated_attn=False, conv_causal=True,
                       stft_causal=True, stem_downsample=2, ternary_group=64), None, False),
    }  # fmt: skip
    for i, (name, (kw, lmc, ext)) in enumerate(kinds.items()):
        p = f"{out}/{name}"
        small_model(i, {**base, **kw}, lmc, p, ext)
        h, sd, ilm = read_lct(p + ".fry")
        net = Net(h["config"], sd, ilm, torch.float64)
        xlm = Lm(*read_tlm(open(p + ".tlm", "rb").read()), torch.float64) if ext else None
        o = scored("en", xlm) if ext or not ilm else scored("tr", None)
        o.loops = 4
        tr, res = {}, {}
        net.encode(torch.from_numpy(x).double(), 4, tr)
        ids = decode(net, x, o, xlm, res)
        keep = {k: tr[k].float().numpy() for k in ("mel", "stem", "prelude", "loop2", "enc")}
        keep["pcm"] = pcm
        keep["greedy"] = np.array(greedy(net, tr["enc"], o.blank_bias), np.int32)
        keep["ids"] = np.array(ids, np.int32)
        keep["cands"] = np.array([k for s in res["seqs"] for k in (*s, -1)], np.int32)
        keep["scores"] = np.array(res["scores"], np.float64)
        if ilm or xlm:
            # past max_seq_len, where the oldest keys drop out
            seq = tuple(int(i) for i in np.random.default_rng(9).integers(0, base["vocab_size"], 20))
            keep["lm_ids"] = np.array(seq, np.int32)
            keep["lm"] = np.stack([(ilm and net.ilm or xlm).after(seq[:u])[1].float().numpy() for u in range(21)])
        save_file({k: np.ascontiguousarray(v) for k, v in keep.items()}, p + ".safetensors")
        print(name, os.path.getsize(p + ".fry"), len(keep["greedy"]), len(ids), len(res["seqs"]), all(CHECKS))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["info", "dump", "text", "fixtures"])
    ap.add_argument("args", nargs="+")
    ap.add_argument("--lm", action="store_true")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--f64", action="store_true")
    ap.add_argument("--model", default="")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    if a.task == "info":
        for f in a.args:
            if f.endswith(".tlm"):
                c, sd = read_tlm(open(f, "rb").read())
                print(f, c, {k: v.shape for k, v in sd.items() if "blocks" not in k or "blocks.0" in k})
            else:
                h, sd, lm = read_lct(f)
                print(f, {k: v for k, v in h.items() if k not in ("tensors", "small")}, lm and lm[0])
                for t in h["tensors"]:
                    print("  ", t["name"], t["fmt"], t["shape"], t["group"], t["codec"], t["len"])
                print("  ", dict(zip(h["small"]["names"], h["small"]["shapes"])))
            print("   rANS streams:", len(CHECKS), "end empty with the stated counts:", all(CHECKS))
        return
    if a.task == "fixtures":
        return fixtures(a.args[0])
    net, xlm, sp, o = open_dir(a.args[0], a.model, torch.float64 if a.f64 else torch.float32, a.lm)
    out = {}
    for f in a.args[2 if a.task == "dump" else 1 :]:
        x, t0, res = read_wav(f), time.time(), {}
        if a.greedy:
            ids = greedy(net, net.encode(torch.from_numpy(x).to(net.dt)))
        else:
            ids = decode(net, x, o, xlm, res)
        for lm in (net.ilm, xlm):
            if lm:
                lm.memo.clear()
        print(json.dumps(dict(file=f, text=sp.decode(ids), s=round(time.time() - t0, 2)), ensure_ascii=False), flush=True)
        if a.task == "dump":
            k, tr = os.path.basename(f) + ".", {}
            enc = net.encode(torch.from_numpy(x).to(net.dt), None, tr)
            out.update({k + n: v.numpy() for n, v in tr.items()})
            out[k + "greedy"] = np.array(greedy(net, enc), np.int32)
            if res:
                out[k + "ids"] = np.array(ids, np.int32)
                out[k + "cands"] = np.array([i for s in res["seqs"] for i in (*s, -1)], np.int32)
                out[k + "scores"] = np.array(res["scores"])
    if a.task == "dump":
        save_file({k: np.ascontiguousarray(v) for k, v in out.items()}, a.args[1])


if __name__ == "__main__":
    main()
