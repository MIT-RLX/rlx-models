#!/usr/bin/env python3
"""Reference fixtures for rlx-nmfp, from the NMFP authors' own code.

Runs `nmfp` (https://github.com/raraz15/neural-music-fp) with its essentia
mel-spectrogram and its TensorFlow `FingerPrinter`, restored from a released
checkpoint, and writes one safetensors file that
`crates/rlx-nmfp/tests/parity.rs` reads:

  audio      the 8 kHz signal (S,)
  segments   the 1 s segments cut from it at the hop (N, 8000)
  mel        essentia's scaled log-mel input (N, 256, 33)
  conv{i}    each ConvLayer's output, NHWC as TensorFlow lays it out
  emb        the L2-normalized fingerprints (N, 128)
  emb_fp16   the same under Keras `mixed_float16`, the policy the released
             config.yaml trains and extracts with (`TRAIN.MIXED_PRECISION`)

The model runs in float32 for everything but `emb_fp16`.

Needs TensorFlow 2.16 + tf-keras + essentia (`.venv-nmfp`, see the crate
README) and a checkout of the reference repo:

  TF_USE_LEGACY_KERAS=1 .venv-nmfp/bin/python scripts/nmfp_reference.py \
      --repo /path/to/neural-music-fp --checkpoint weights/audio/nmfp-triplet \
      [--wav clip_8k.wav] --out /tmp/nmfp-reference.safetensors

Without `--wav` the signal is a fixed synthetic mix (chirps, a tone stack and
noise, seed 0), 3.25 s long so the last segment's remainder is dropped.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import yaml
from safetensors.numpy import save_file


def synthetic(fs: int, seconds: float) -> np.ndarray:
    t = np.arange(int(fs * seconds)) / fs
    rng = np.random.default_rng(0)
    chirp = np.sin(2 * np.pi * (200 * t + 300 * t**2))
    tones = sum(np.sin(2 * np.pi * f * t + p) / (k + 1)
                for k, (f, p) in enumerate([(440, 0.0), (660, 1.0), (1320, 2.0), (2750, 0.5)]))
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 1.5 * t)
    x = 0.4 * chirp + 0.3 * env * tones + 0.05 * rng.standard_normal(t.shape)
    return (x / np.abs(x).max() * 0.8).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="neural-music-fp checkout")
    ap.add_argument("--checkpoint", required=True, help="dir with config.yaml + ckpt-*")
    ap.add_argument("--wav", help="8 kHz mono wav (default: synthetic signal)")
    ap.add_argument("--hop", type=float, default=0.5, help="segment hop in seconds")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.repo).resolve()))
    import tensorflow as tf
    from nmfp.audio_processing import Melspec_layer, segment_audio
    from nmfp.model.nnfp import FingerPrinter

    ckpt_dir = Path(args.checkpoint)
    cfg = yaml.safe_load((ckpt_dir / "config.yaml").read_text())
    fs = int(cfg["MODEL"]["AUDIO"]["FS"])
    inp = cfg["MODEL"]["INPUT"]
    seg_len = int(fs * cfg["MODEL"]["AUDIO"]["SEGMENT_DUR"])

    if args.wav:
        import soundfile as sf

        audio, sr = sf.read(args.wav, dtype="float32")
        assert sr == fs, f"{args.wav}: {sr} Hz, want {fs}"
        if audio.ndim == 2:
            audio = audio.mean(1).astype(np.float32)
    else:
        audio = synthetic(fs, 3.25)

    segments, _ = segment_audio(audio, L=seg_len, H=int(fs * args.hop), discard_remainder=True)
    segments = segments.astype(np.float32)
    mel = Melspec_layer(
        segment_duration=cfg["MODEL"]["AUDIO"]["SEGMENT_DUR"], fs=fs,
        n_fft=inp["STFT_WIN"], stft_hop=inp["STFT_HOP"], n_mels=inp["N_MELS"],
        f_min=inp["F_MIN"], f_max=inp["F_MAX"], dynamic_range=inp["DYNAMIC_RANGE"],
        scale=inp["SCALE"],
    ).compute_batch(segments).astype(np.float32)

    def restore(mixed: bool) -> FingerPrinter:
        tf.keras.mixed_precision.set_global_policy("mixed_float16" if mixed else "float32")
        m = FingerPrinter(emb_sz=cfg["MODEL"]["ARCHITECTURE"]["EMB_SZ"], fc_unit_dim=[32, 1],
                          norm=cfg["MODEL"]["ARCHITECTURE"]["BN"], mixed_precision=mixed)
        m(tf.zeros((1,) + mel.shape[1:] + (1,)))
        ckpt = tf.train.latest_checkpoint(str(ckpt_dir))
        tf.train.Checkpoint(model=m).restore(ckpt).expect_partial().assert_existing_objects_matched()
        return m

    x = tf.constant(mel[..., None])
    out = {"audio": audio, "segments": segments, "mel": mel}

    m = restore(False)
    h = x
    for i, layer in enumerate(m.front_conv.layers[:-1]):  # the last is Flatten
        h = layer(h)
        out[f"conv{i}"] = h.numpy().astype(np.float32)
    out["emb"] = m(x).numpy().astype(np.float32)

    out["emb_fp16"] = restore(True)(x).numpy().astype(np.float32)

    save_file({k: np.ascontiguousarray(v) for k, v in out.items()}, args.out)
    cos = np.sum(out["emb"] * out["emb_fp16"], 1)
    print(f"{args.out}: {len(segments)} segments, mel {mel.shape}, "
          f"f32 vs mixed_float16 cosine min {cos.min():.6f}")


if __name__ == "__main__":
    main()
