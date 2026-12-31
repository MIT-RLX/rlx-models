#!/usr/bin/env python3
# RLX — versatile ML compiler + runtime.
# Copyright (C) 2026 RLX contributors.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, version 3.
"""Reference outputs for rlx-ast, from transformers.

  ast_dump_reference.py tiny crates/rlx-ast/tests/fixtures
      Tiny random models and feature-extractor cases (the committed fixtures).
  ast_dump_reference.py real MODEL_DIR a.wav [b.wav ...]
      MODEL_DIR/reference.safetensors for tests/parity.rs: features and logits of the
      WAV files (16-bit PCM), whose paths are stored too. The *_f64 tensors come from
      resampling and extracting features in float64: float32 rounding there moves
      nearly silent mel bins by up to a few percent.

Needs torch, torchaudio, transformers, safetensors, numpy.
"""

import json
import os
import sys
import tempfile
import wave

import numpy as np
import torch
import torchaudio
import transformers.models.audio_spectrogram_transformer.feature_extraction_audio_spectrogram_transformer as fe
from safetensors.torch import load_file, save_file
from transformers import ASTConfig, ASTFeatureExtractor, ASTForAudioClassification


def save(path, tensors, **meta):
    tensors = {k: v.contiguous().clone() for k, v in tensors.items()}
    save_file(tensors, path, metadata={k: v if isinstance(v, str) else json.dumps(v) for k, v in meta.items()})
    os.chmod(path, 0o644)
    print(path, os.path.getsize(path))


def error(a, b):
    return float((a.double() - b.double()).abs().max() / b.double().abs().max())


def randomize(model, seed):
    """Weights large enough for every layer to matter (the default init is near identity)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "layernorm" in name:
                p.copy_((1.0 if name.endswith("weight") else 0.0) + 0.3 * torch.randn(p.shape, generator=g))
            else:
                std = 0.3 if p.ndim != 2 else 1.5 * p.shape[-1] ** -0.5
                p.copy_(std * torch.randn(p.shape, generator=g))
    return model.eval()


def checkpoint(model):
    """What save_pretrained writes."""
    with tempfile.TemporaryDirectory() as d:
        model.save_pretrained(d)
        weights = load_file(os.path.join(d, "model.safetensors"))
        with open(os.path.join(d, "config.json"), encoding="utf-8") as f:
            config = f.read()
    return {f"model.{k}": v for k, v in weights.items()}, config


def tiny(out):
    os.makedirs(out, exist_ok=True)
    base = dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=48)
    variants = {
        # the published models' form, with a time axis longer than the frequency axis
        "gelu": dict(max_length=48, num_mel_bins=32, id2label={i: f"class {i}" for i in range(5)}),
        # unequal strides, no query/key/value bias, another activation, unnamed labels
        "relu": dict(max_length=29, num_mel_bins=20, patch_size=8, frequency_stride=5, time_stride=3, qkv_bias=False,
                     hidden_act="relu", layer_norm_eps=1e-5),
    }
    for seed, (name, v) in enumerate(variants.items()):
        m = randomize(ASTForAudioClassification(ASTConfig(**base, **v)), seed)
        x = torch.randn(3, m.config.max_length, m.config.num_mel_bins, generator=torch.Generator().manual_seed(seed))
        w, config = checkpoint(m)
        with torch.no_grad():
            logits = m(x).logits
            exact = m.double()(x.double()).logits
        print(name, "float32 against float64:", error(logits, exact))
        save(os.path.join(out, f"tiny_{name}.safetensors"), w | {"features": x, "logits": exact.float()}, config=config)
    tiny_features(os.path.join(out, "features.safetensors"))


def tiny_features(path):
    g = np.random.default_rng(0)
    t = np.arange(12000) / 16000
    chirp = 0.5 * np.sin(2 * np.pi * (200 + 2500 * t) * t) + 0.02 * g.standard_normal(t.size)
    clips = {
        "short": chirp[:5000],
        "long": chirp,  # cut to max_length frames
        "one_frame": chirp[1000:1400],
        "quiet": 1e-4 * chirp[:7000] + 0.25,  # near the floor, with an offset
        "gap": np.where((t > 0.1) & (t < 0.3), 0, chirp)[:8000],  # digital silence
    }
    configs = {
        "plain": dict(max_length=40, num_mel_bins=32),
        "speech": dict(max_length=24, num_mel_bins=128, mean=-6.845978, std=5.5654526),
        "raw": dict(max_length=40, num_mel_bins=23, do_normalize=False),
    }
    tensors, worst = {}, 0
    for name, pcm in clips.items():
        pcm = pcm.astype(np.float32)
        tensors[f"pcm_{name}"] = torch.from_numpy(pcm)
        for c, cfg in configs.items():
            assert fe.is_speech_available(), "torchaudio is what the published pipelines use"
            y = ASTFeatureExtractor(**cfg)(pcm, sampling_rate=16000, return_tensors="pt")["input_values"][0]
            tensors[f"{c}_{name}"] = y
            tensors[f"numpy_{c}_{name}"] = numpy_path(cfg, pcm)
            worst = max(worst, error(tensors[f"numpy_{c}_{name}"], y))
    print("feature extractor: numpy path against torchaudio path:", worst)
    # what the reference's resampler makes of the two usual rates
    x = torch.from_numpy(clips["long"][:3000].astype(np.float32))
    for rate in [44100, 48000, 8000]:
        tensors[f"resampled_{rate}"] = torchaudio.functional.resample(x, rate, 16000)
    save(path, tensors, **configs)


def numpy_path(cfg, pcm):
    """The features as computed without torchaudio."""
    fe.is_speech_available = lambda: False
    try:
        return ASTFeatureExtractor(**cfg)(pcm, sampling_rate=16000, return_tensors="pt")["input_values"][0]
    finally:
        fe.is_speech_available = lambda: True


def read_wav(path, rate, dtype):
    """Mono samples in [-1, 1], resampled as the pipeline does (which works in float32)."""
    with wave.open(path) as w:
        assert w.getsampwidth() == 2, path
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, w.getnchannels())
        x = torch.from_numpy(x.astype(dtype).mean(1) / 32768)
        return torchaudio.functional.resample(x, w.getframerate(), rate).numpy()


def real(model_dir, wavs):
    p = ASTFeatureExtractor.from_pretrained(model_dir)
    m = ASTForAudioClassification.from_pretrained(model_dir, dtype=torch.float32).eval()
    x = [read_wav(f, p.sampling_rate, np.float32) for f in wavs]
    x = p(x, sampling_rate=p.sampling_rate, return_tensors="pt")["input_values"]
    cfg = dict(max_length=p.max_length, num_mel_bins=p.num_mel_bins, mean=p.mean, std=p.std)
    x64 = torch.stack([numpy_path(cfg, read_wav(f, p.sampling_rate, np.float64)) for f in wavs])
    with torch.no_grad():
        logits, logits64 = m(x).logits, m(x64).logits
        exact = torch.cat([m.double()(r[None].double()).logits for r in x])
    noise = error(logits, exact)
    print(f"logits: float32 against float64 network: {noise:.1e}")
    print(f"float32 against float64 front end: features {error(x, x64):.1e}, logits {error(logits, logits64):.1e}")
    for f, row in zip(wavs, logits):
        top = row.softmax(-1).topk(3)
        print(os.path.basename(f), [(m.config.id2label[int(i)], round(float(v), 4)) for v, i in zip(*top)])
    path = os.path.join(model_dir, "reference.safetensors")
    ref = {"features": x, "logits": logits, "features_f64": x64, "logits_f64": logits64}
    save(path, ref, wavs=[os.path.abspath(f) for f in wavs], noise=noise)


if __name__ == "__main__":
    if sys.argv[1:2] == ["tiny"] and len(sys.argv) == 3:
        tiny(sys.argv[2])
    elif sys.argv[1:2] == ["real"] and len(sys.argv) > 3:
        real(sys.argv[2], sys.argv[3:])
    else:
        sys.exit(__doc__)
