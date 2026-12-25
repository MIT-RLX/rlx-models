#!/usr/bin/env python3
# RLX — versatile ML compiler + runtime.
# Copyright (C) 2026 RLX contributors.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, version 3.
"""Reference outputs for rlx-earlybird, from the model's own earlybird.py (MIT, revision
b24d6bd6b92ab2a0ef31e438b775662d495c0860 of sahilmahendrakar/Earlybird-29M) on transformers.

  earlybird_dump_reference.py tiny MODEL_DIR crates/rlx-earlybird/tests/fixtures
      Two tiny random models with their outputs (the committed fixtures).
  earlybird_dump_reference.py real MODEL_DIR OUT.safetensors a.wav [b.wav ...]
      Every update of streaming the files (16 kHz PCM16), and for the first three the
      cross-attention keys and values and the logits as well.

MODEL_DIR holds the downloaded repository; earlybird.py is run from there.
Needs torch, transformers >= 5, tokenizers, safetensors, numpy.
"""

import importlib.util
import json
import os
import sys
import wave

import numpy as np
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from transformers import AutoTokenizer, MoonshineStreamingConfig, MoonshineStreamingForConditionalGeneration


def reference(model_dir):
    spec = importlib.util.spec_from_file_location("earlybird", os.path.join(model_dir, "earlybird.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules["earlybird"] = module
    spec.loader.exec_module(module)
    return module


def save(path, tensors, **meta):
    tensors = {k: v.contiguous().clone() for k, v in tensors.items()}
    save_file(tensors, path, metadata={k: v if isinstance(v, str) else json.dumps(v) for k, v in meta.items()})
    os.chmod(path, 0o644)
    print(path, os.path.getsize(path))


@torch.no_grad()
def updates(eb, x, step=1280):
    """Tokens and guess after every 80 ms, then after the rest."""
    s, out = eb.stream(), []
    for i in range(0, len(x), step):
        s._step(x[i : i + step])
        u = s.update()
        out.append(
            {
                "tokens": list(s.hyp),
                "probs": [round(p, 7) for p in s.probs],
                "guess": list(s.guess_toks),
                "guess_probs": [round(p, 7) for p in s.guess_probs],
                "text": u.text,
            }
        )
    return out


@torch.no_grad()
def tensors(eb, x, tokens):
    """Cross-attention keys and values of the whole recording and the logits of `tokens`."""
    m, s = eb.model, eb.stream(guess=0)
    _, prov = s._encode(s._embed(x))
    frames = torch.cat([s.fin[-1], prov], 1)
    kv = s._cross_kv(frames, 0)
    out = {}
    for l, pair in enumerate(kv):
        for name, t in zip("kv", pair):
            out[f"cross.{l}.{name}"] = t[0].transpose(0, 1).flatten(1)
    ids = torch.tensor([[eb.model.config.decoder_start_token_id] + tokens])
    # The stock model, whole and uncached: no code of the streaming class. The audio is
    # padded as in a training batch, so the convolutions reach into the padding.
    n = len(x) // s.frame * s.frame
    wave, mask = torch.zeros(1, n + 32 * s.frame), torch.zeros(1, n + 32 * s.frame, dtype=torch.long)
    wave[0, :n], mask[0, :n] = torch.from_numpy(x[:n]), 1
    whole = m(input_values=wave, attention_mask=mask, decoder_input_ids=ids)
    out["whole_logits"] = whole.logits[0]
    out["logits"] = s._dec(ids[0].tolist(), 0, [None] * len(kv), kv)
    return out


def pack(sd, group):
    """The published format: codes, and an f16 scale and zero point per group of a row."""
    out, meta = {}, {}
    for name, w in sd.items():
        shape = list(w.shape)
        if w.ndim < 2:
            out[name], meta[name] = w.half(), {"bits": 16, "shape": shape}
            continue
        bits = 8 if "embedder" in name else 4
        rows = w.reshape(shape[0], -1)
        n = rows.shape[1]
        groups = -(-n // group)
        full = torch.cat([rows, rows[:, -1:].expand(-1, groups * group - n)], 1).reshape(shape[0], groups, group)
        lo, hi = full.min(-1).values, full.max(-1).values
        s, z = ((hi - lo) / (2**bits - 1)).clamp(min=1e-4).half(), lo.half()
        q = ((full - z.float()[..., None]) / s.float()[..., None]).round().clamp(0, 2**bits - 1).to(torch.uint8)
        q = q.reshape(shape[0], -1)[:, :n].reshape(-1)
        meta[name] = {"bits": bits, "shape": shape, "n": n, "group": group, "codes": q.numel()}
        if bits == 4:
            q = torch.cat([q, q.new_zeros(q.numel() % 2)])
            q = q[0::2] | (q[1::2] << 4)
        out[name + ".q"], out[name + ".s"], out[name + ".z"] = q, s, z
    return out, meta


def tiny_tokenizer(vocab):
    pieces = ["<unk>", "<s>", "</s>"] + [f"<0x{b:02X}>" for b in (0xC3, 0xA9)]
    letters = "abcdefghijklmnopqrstuvwxyz"
    while len(pieces) < vocab:
        i = len(pieces) - 5
        pieces.append(("▁" if i % 2 == 0 else "") + letters[i % 26] + letters[i // 26])
    special = [
        {"id": i, "content": pieces[i], "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
        for i in range(3)
    ]
    return json.dumps(
        {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": special,
            "normalizer": None,
            "pre_tokenizer": None,
            "post_processor": None,
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                    {"type": "ByteFallback"},
                    {"type": "Fuse"},
                    {"type": "Strip", "content": " ", "start": 1, "stop": 0},
                ],
            },
            "model": {
                "type": "BPE",
                "dropout": None,
                "unk_token": "<unk>",
                "continuing_subword_prefix": None,
                "end_of_word_suffix": None,
                "fuse_unk": True,
                "byte_fallback": True,
                "vocab": {p: i for i, p in enumerate(pieces)},
                "merges": [],
            },
        },
        ensure_ascii=False,
    )


class TinyTokenizer:
    """What earlybird.py asks of a tokenizer."""

    def __init__(self, raw):
        self.t = Tokenizer.from_str(raw)

    def decode(self, ids, skip_special_tokens):
        return self.t.decode(ids, skip_special_tokens=skip_special_tokens)

    def convert_ids_to_tokens(self, i):
        return self.t.id_to_token(i)


def tiny(eb, out):
    torch.set_num_threads(1)
    raw = tiny_tokenizer(96)
    rng = np.random.default_rng(0)
    n = 43 * 1280 + 700  # 3.5 s with a partial last step
    t = np.arange(n) / 16000
    x = 0.3 * np.sin(2 * np.pi * (200 + 300 * np.sin(5 * t)) * t) * (np.sin(9 * t) > -0.5) + 0.02 * rng.standard_normal(n)
    pcm = torch.from_numpy((x * 32767).clip(-32768, 32767).astype(np.int16))
    x = pcm.numpy().astype(np.float32) / 32768
    for name, dec, tied, group in [("tiny_packed", 24, True, 16), ("tiny_float", 20, False, 0)]:
        cfg = MoonshineStreamingConfig(
            encoder_config={
                "hidden_size": 24, "intermediate_size": 40, "num_hidden_layers": 3, "num_attention_heads": 2,
                "num_key_value_heads": 2, "head_dim": 10, "max_position_embeddings": 200,
                "sliding_windows": [[16, 4], [16, 0], [16, 4]], "frame_ms": 5.0, "sample_rate": 16000, "hidden_act": "gelu",
            },
            vocab_size=96, hidden_size=dec, intermediate_size=40, num_hidden_layers=2, num_attention_heads=2,
            num_key_value_heads=2, head_dim=10, max_position_embeddings=200, tie_word_embeddings=tied,
            bos_token_id=1, eos_token_id=2, decoder_start_token_id=1, pad_token_id=0,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.8},
        )
        # A seed whose transcripts end, change and are followed by guesses.
        best = None
        for seed in range(60):
            torch.manual_seed(seed)
            m = MoonshineStreamingForConditionalGeneration(cfg).eval()
            with torch.no_grad():
                for k, p in m.named_parameters():
                    if "norm" not in k and "log_k" not in k and p.ndim > 1:
                        p.normal_(0, 0.9 if "embed_tokens" in k or "proj_out" in k else p.shape[-1] ** -0.5 * 1.5)
            sd = {k: v.clone() for k, v in m.state_dict().items() if not (tied and k == "proj_out.weight")}
            if group:
                packed, meta = pack(sd, group)
                save_file(packed, os.path.join(out, "x"), metadata={"earlybird": json.dumps(meta)})
                m.load_state_dict(eb._unpack(os.path.join(out, "x")), strict=False)
                os.remove(os.path.join(out, "x"))
                m.tie_weights()
            e = eb.Earlybird(m, TinyTokenizer(raw))
            ups = updates(e, x)
            changes = sum(a["tokens"] != b["tokens"][: len(a["tokens"])] for a, b in zip(ups, ups[1:]))
            score = min(changes, 12) + sum(bool(u["guess"]) for u in ups) + len({len(u["tokens"]) for u in ups})
            if best is None or score > best[0]:
                best = (score, changes, seed, e, sd if not group else packed, meta if group else None, ups)
        score, changes, seed, e, sd, meta, ups = best
        print(name, "seed", seed, "score", score, "changes", changes, [len(u["tokens"]) for u in ups], [len(u["guess"]) for u in ups])
        more = {"earlybird": meta} if meta else {}
        save(os.path.join(out, name + ".safetensors"), sd, config=json.dumps(e.model.config.to_dict()), tokenizer=raw, **more)
        ref = tensors(e, x, ups[-1]["tokens"] + [2] + ups[-1]["guess"])
        save(os.path.join(out, name + "_ref.safetensors"), {"pcm.0": pcm, **{f"0.{k}": v for k, v in ref.items()}}, updates=[ups])


def real(eb, model_dir, out, wavs):
    e = eb.Earlybird.from_pretrained(model_dir, threads=2)
    data, ups = {}, []
    for i, path in enumerate(wavs):
        with wave.open(path) as w:
            assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2), path
            pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16).copy()
        data[f"pcm.{i}"] = torch.from_numpy(pcm)
        x = pcm.astype(np.float32) / 32768
        ups.append(updates(e, x))
        assert e.transcribe(x) == ups[-1][-1]["text"], path
        if i < 3:
            last = ups[-1][-1]
            data.update({f"{i}.{k}": v for k, v in tensors(e, x, last["tokens"] + [2] + last["guess"]).items()})
        print(path, ups[-1][-1]["text"], flush=True)
    save(out, data, updates=ups, files=wavs)


if __name__ == "__main__":
    mode, model_dir, *rest = sys.argv[1:]
    if mode == "tiny":
        tiny(reference(model_dir), *rest)
    elif mode == "real":
        real(reference(model_dir), model_dir, rest[0], rest[1:])
    else:
        sys.exit(__doc__)
