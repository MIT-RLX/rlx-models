#!/usr/bin/env python3
"""Reference for rlx-magenta-rt's SpectroStream: every stage of Google's own
MLX implementation (`magenta_rt.mlx.spectrostream`, run in `.venv-mrt3`) on a
fixed stereo clip.

    .venv-mrt3/bin/python -I scripts/spectrostream_reference.py \
        --weights weights/audio/magenta-rt3/resources/spectrostream --out ref.safetensors

Stages (layer mode, whole clip): `wave [N, 2]` → `stft [T, 480, 4]` →
`embeddings [F, 256]` (encoder) → `codes [F, 12]` (RVQ, first 12 of 64 levels) → `quantized [F, 256]`
(codes back to embeddings) → `spectrum [T, 480, 4]` (decoder) → `decoded [N, 2]`
(inverse STFT). The SpectroStream config is the one Magenta RT3 builds.
"""

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np
import sequence_layers.mlx as sl
from safetensors.numpy import save_file

from magenta_rt.mlx import model, spectrostream
from magenta_rt.mlx.spectrostream.load_weights import _load_jax_params, load_spectrostream_weights


def run(layer, x):
    out = layer.layer(x, training=False)
    mx.eval(out.values)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="resources/spectrostream directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=1.6)
    args = ap.parse_args()
    root = Path(args.weights)

    exp = model.get_model_class("mrt3_base")()
    cfg = spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
        rvq_truncation_level=exp.spectrostream.rvq_truncation_level, use_unique_codes=False)
    ss = spectrostream.SpectroStream(cfg)
    params = _load_jax_params(str(root / "decoder.safetensors"))["params"]
    load_spectrostream_weights(ss, str(root / "decoder.safetensors"), soundstream_params=params,
                               encoder_path=str(root / "encoder.safetensors"))
    ss.quantizer.precompute_codebook_norms()

    n = int(args.seconds * 48000) // 1920 * 1920
    t = np.arange(n) / 48000.0
    rng = np.random.default_rng(0)
    left = 0.3 * np.sin(2 * np.pi * 220 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 2 * t))
    right = 0.2 * np.sin(2 * np.pi * 330 * t + 1.0) + 0.05 * rng.standard_normal(n)
    wave = np.stack([left, right], 1).astype(np.float32)

    x = sl.Sequence(mx.array(wave[None]), mx.ones((1, n), dtype=mx.bool_))
    stft = run(ss.stft, x)
    emb = run(ss.encoder, stft)
    codes = run(ss.quantizer.embeddings_to_codes_layer, emb)
    # MRT3 decodes `rvq_truncation_level` levels (12); the encoder emits all 64.
    level = exp.spectrostream.rvq_truncation_level
    codes = sl.Sequence(codes.values[..., :level], codes.mask)
    quant = run(ss.quantizer.codes_to_embeddings_layer, codes)
    spec = run(ss.decoder, quant)
    dec = run(ss.inverse_stft, spec)
    out = {
        "wave": wave,
        "stft": np.array(stft.values[0]),
        "embeddings": np.array(emb.values[0]),
        "codes": np.array(codes.values[0]).astype(np.int32),
        "quantized": np.array(quant.values[0]),
        "spectrum": np.array(spec.values[0]),
        "decoded": np.array(dec.values[0]),
    }
    save_file(out, args.out)
    for k, v in out.items():
        print(f"{k:10s} {v.shape} {v.dtype}")
    print("rvq truncation", exp.spectrostream.rvq_truncation_level)


if __name__ == "__main__":
    main()
