#!/usr/bin/env python3
# RLX — versatile ML compiler + runtime.
# Copyright (C) 2026 RLX contributors.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, version 3.
"""Reference outputs for rlx-clap, from transformers.

  clap_dump_reference.py tiny crates/rlx-clap/tests/fixtures
      Tiny random models and feature-extractor cases (the committed fixtures).
  clap_dump_reference.py real MODEL_DIR a.wav [b.wav ...]
      MODEL_DIR/reference.safetensors for tests/parity.rs: features, embeddings and
      logits of the WAV files (16-bit PCM), whose paths are stored too, against
      LABELS. Resampling and the network run in float64. The logits of the usual
      float32 are stored as shipped_logits_*: rounding while resampling moves nearly
      silent mel bins.

The random crops of long clips are replaced by a fixed position in their range.
Needs torch, torchaudio, transformers, safetensors, numpy.
"""

import json
import os
import sys
import tempfile
import wave
from unittest import mock

import numpy as np
import torch
import torchaudio
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer, ClapConfig, ClapFeatureExtractor, ClapModel

LABELS = ["a dog", "a rooster", "rain", "a crackling fire", "a man speaking", "a woman speaking", "an ambulance siren"]
TEXTS = ["Hello, world!  Two  spaces\n", "naïve café, 東京 🎵", "don't </s> stop", "a", " ".join(["very long text"] * 300)]


def save(path, tensors, **meta):
    tensors = {k: v.contiguous().clone() for k, v in tensors.items()}
    save_file(tensors, path, metadata={k: v if isinstance(v, str) else json.dumps(v) for k, v in meta.items()})
    os.chmod(path, 0o644)
    print(path, os.path.getsize(path))


def error(a, b):
    return float((a.double() - b.double()).abs().max() / b.double().abs().max())


class CropAt:
    """The random draws of ClapFeatureExtractor, at a fraction of their range."""

    def __init__(self, f):
        at = lambda n: int(f * (n - 1) + 0.5)
        self.patches = [
            mock.patch("numpy.random.choice", lambda r: r[at(len(r))]),
            mock.patch("numpy.random.randint", lambda lo, hi: lo + at(hi - lo)),
        ]

    def __enter__(self):
        [p.start() for p in self.patches]

    def __exit__(self, *_):
        [p.stop() for p in self.patches]


def randomize(model, seed):
    """Weights large enough for every layer to matter (the default init is near identity)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in list(model.named_parameters()) + list(model.named_buffers()):
            if not p.is_floating_point():
                continue
            r = torch.randn(p.shape, generator=g)
            if name.startswith("logit_scale"):
                p.copy_(2 + 0.3 * r)
            elif name.endswith("running_var"):
                p.copy_(0.5 + r.abs())
            elif "norm" in name.lower() or name.endswith("running_mean"):
                p.copy_((1.0 if name.endswith("weight") else 0.0) + 0.3 * r)
            elif p.ndim == 2 and "embeddings" not in name and "table" not in name:
                p.copy_(1.5 * p.shape[-1] ** -0.5 * r)
            else:
                p.copy_(0.4 * r)
    return model.eval()


def checkpoint(model):
    """What save_pretrained writes."""
    with tempfile.TemporaryDirectory() as d:
        model.save_pretrained(d)
        weights = load_file(os.path.join(d, "model.safetensors"))
        with open(os.path.join(d, "config.json"), encoding="utf-8") as f:
            config = f.read()
    return {f"model.{k}": v for k, v in weights.items() if v.is_floating_point()}, config


def outputs(m, x, longer, ids, mask):
    with torch.no_grad():
        o = m(input_features=x, is_longer=longer, input_ids=ids, attention_mask=mask)
    names = ["audio_embeds", "text_embeds", "logits_per_audio", "logits_per_text"]
    return {k: o[k] for k in names}


def tiny(out):
    os.makedirs(out, exist_ok=True)
    text = dict(vocab_size=40, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=24,
                max_position_embeddings=20)
    audio = dict(depths=[2, 2, 1], num_attention_heads=[2, 2, 4], window_size=4, patch_embeds_hidden_size=8,
                 hidden_size=32, num_hidden_layers=3)
    variants = {
        # the published models' two forms; stages of 16, 8 and 4 tokens a side
        "unfused": (dict(spec_size=64, num_mel_bins=16), {}, {}),
        "fused": (dict(spec_size=128, num_mel_bins=64, patch_size=8, patch_stride=[8, 8], enable_fusion=True,
                       fusion_type="aff_2d", patch_embeds_hidden_size=8), {}, {}),
        # overlapping patches, no bias on query/key/value, no norm after the patches, other activations
        "options": (dict(spec_size=64, num_mel_bins=64, patch_size=8, patch_stride=4, enable_fusion=True, qkv_bias=False,
                         enable_patch_layer_norm=False, hidden_act="relu", mlp_ratio=1.5, aff_block_r=2,
                         layer_norm_eps=1e-3), dict(type_vocab_size=2, pad_token_id=0, layer_norm_eps=1e-6),
                    dict(projection_hidden_act="gelu")),
    }
    for seed, (name, (a, t, both)) in enumerate(variants.items()):
        t = text | t
        c = ClapConfig(audio_config=audio | a, text_config=t, projection_dim=12, **both)
        m = randomize(ClapModel(c), seed)
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(2, 4 if a.get("enable_fusion") else 1, 41, a["num_mel_bins"], generator=g)
        longer = torch.tensor([[True], [False]])
        pad = c.text_config.pad_token_id
        ids = torch.randint(3, 40, (4, 11), generator=g)
        mask = torch.ones_like(ids)
        for i, n in enumerate([3, 11, 7, 1]):
            ids[i, n:], mask[i, n:] = pad, 0
        w, config = checkpoint(m)
        o = outputs(m, x, longer, ids, mask)
        exact = outputs(m.double(), x.double(), longer, ids, mask)
        print(name, "float32 against float64:", {k: f"{error(o[k], exact[k]):.1e}" for k in o})
        exact = {k: v.float() for k, v in exact.items()}
        extra = {"mel": x, "longer": longer.float(), "ids": ids.float(), "mask": mask.float()}
        save(os.path.join(out, f"tiny_{name}.safetensors"), w | exact | extra, config=config)
    tiny_features(os.path.join(out, "features.safetensors"))


def tiny_features(path):
    g = np.random.default_rng(0)
    t = np.arange(20000) / 8000
    chirp = 0.5 * np.sin(2 * np.pi * (100 + 700 * t) * t) + 0.02 * g.standard_normal(t.size)
    chirp = np.where((t > 0.1) & (t < 0.2), 0, chirp).astype(np.float32)  # digital silence
    base = dict(sampling_rate=8000, hop_length=200, max_length_s=1, fft_window_size=256, frequency_min=50,
                frequency_max=3800, truncation="rand_trunc")
    configs = {
        "repeatpad": base | dict(feature_size=16),
        "repeat": base | dict(feature_size=16, padding="repeat"),
        "pad": base | dict(feature_size=16, padding="pad"),
        "fusion": base | dict(feature_size=64, truncation="fusion"),
    }
    # samples: shorter, exactly the window, longer by less than a frame, by one frame (an
    # empty third to draw from), by five, and by much
    cases = {c: [3000, 8000, 20000] for c in configs} | {"fusion": [3000, 8100, 8200, 9000, 20000]}
    tensors = {"pcm": torch.from_numpy(chirp)}
    for c, cfg in configs.items():
        for n in cases[c]:
            for f in {20000: [0.0, 0.3, 1.0], 9000: [0.0, 1.0]}.get(n, [0.0]):
                with CropAt(f):
                    y = ClapFeatureExtractor(**cfg)(chirp[:n], sampling_rate=8000, return_tensors="pt")
                assert y["is_longer"].item() == (c == "fusion" or n > 8000)
                y = y["input_features"][0]
                assert y.dtype == torch.float32
                if c == "fusion" and n <= 8100:
                    assert all((y[0] == r).all() for r in y)
                    y = y[:1]
                elif f:
                    y = y[-3:]  # the shrunk clip does not depend on the crops
                tensors[f"{c}_{n}_{f}"] = y
    save(path, tensors, **configs)


def read_wav(path, rate, dtype):
    """Mono samples in [-1, 1], resampled as the pipeline does (which works in float32)."""
    with wave.open(path) as w:
        assert w.getsampwidth() == 2, path
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, w.getnchannels())
        x = torch.from_numpy(x.astype(dtype).mean(1) / 32768)
        return torchaudio.functional.resample(x, w.getframerate(), rate).numpy().astype(np.float32)


def real(model_dir, wavs):
    p = ClapFeatureExtractor.from_pretrained(model_dir)
    tk = AutoTokenizer.from_pretrained(model_dir)
    m = ClapModel.from_pretrained(model_dir, dtype=torch.float32).eval()
    texts = [f"This is a sound of {l}." for l in LABELS]
    enc = tk(texts, padding=True, return_tensors="pt")
    # as the zero-shot pipeline: every clip on its own, so a fusion model always fuses
    longer = torch.ones(len(wavs), 1, dtype=torch.bool)
    rate = p.sampling_rate
    ref = {}
    for f in [0.0, 0.6]:
        with CropAt(f):
            extract = lambda d: torch.stack([p(read_wav(w, rate, d), sampling_rate=rate, return_tensors="pt")["input_features"][0] for w in wavs])
            x, x32 = extract(np.float64), extract(np.float32)
        o32, shipped = [outputs(m.float(), v, longer, enc["input_ids"], enc["attention_mask"]) for v in [x, x32]]
        o = outputs(m.double(), x.double(), longer, enc["input_ids"], enc["attention_mask"])
        noise = {k: error(o32[k], v) for k, v in o.items()}
        print(f"crop {f}: float32 network:", {k: f"{v:.1e}" for k, v in noise.items()})
        front = error(shipped["logits_per_audio"], o["logits_per_audio"])
        print(f"crop {f}: resampling in float32 too: features {error(x32, x):.1e}, logits {front:.1e}")
        ref |= {f"{k}_{f}": v.float() for k, v in o.items() if k != "text_embeds"} | {f"features_{f}": x}
        ref["text_embeds"] = o["text_embeds"].float()
        ref[f"shipped_logits_{f}"] = shipped["logits_per_audio"]
    for w, row in zip(wavs, ref["logits_per_audio_0.0"]):
        top = row.softmax(-1).topk(3)
        print(os.path.basename(w), [(LABELS[int(i)], round(float(v), 4)) for v, i in zip(*top)])
    ids = tk(TEXTS, truncation=True)["input_ids"]
    path = os.path.join(model_dir, "reference.safetensors")
    save(path, ref, wavs=[os.path.abspath(f) for f in wavs], labels=LABELS, texts=TEXTS, ids=ids)


if __name__ == "__main__":
    if sys.argv[1:2] == ["tiny"] and len(sys.argv) == 3:
        tiny(sys.argv[2])
    elif sys.argv[1:2] == ["real"] and len(sys.argv) > 3:
        real(sys.argv[2], sys.argv[3:])
    else:
        sys.exit(__doc__)
