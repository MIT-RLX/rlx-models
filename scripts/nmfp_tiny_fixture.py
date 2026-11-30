#!/usr/bin/env python3
"""The tiny NMFP checkpoint `crates/rlx-nmfp/tests/tiny.rs` runs without weights.

Builds the authors' `FingerPrinter` with small widths (channels 4..16, 16 mel
bands, 8-d fingerprints, the default eight blocks and strides) and random
weights, takes one Adam step so the checkpoint carries optimizer slots like a
released one, and saves it with TensorFlow's own `tf.train.Checkpoint`.
The reference outputs come from the same code the real fixture uses
(essentia mel, TF float32 forward):

  crates/rlx-nmfp/tests/fixtures/nmfp_tiny/
    config.yaml  checkpoint  ckpt-1.index  ckpt-1.data-00000-of-00001
    reference.safetensors   audio, segments, mel, conv{i}, emb

  TF_USE_LEGACY_KERAS=1 .venv-nmfp/bin/python scripts/nmfp_tiny_fixture.py \
      --repo /path/to/neural-music-fp
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
from safetensors.numpy import save_file

CONFIG = """\
MODEL:
  ARCHITECTURE:
    BN: layer_norm2d
    EMB_SZ: 8
  AUDIO:
    FS: 8000
    SEGMENT_DUR: 1.0
  INPUT:
    F_MAX: 3800.0
    F_MIN: 300.0
    N_MELS: 16
    SCALE: true
    STFT_HOP: 256
    STFT_WIN: 1024
    DYNAMIC_RANGE: 80
  NAME: nmfp-tiny
TRAIN:
  MIXED_PRECISION: false
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="neural-music-fp checkout")
    ap.add_argument("--out", default="crates/rlx-nmfp/tests/fixtures/nmfp_tiny")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.repo).resolve()))
    import tensorflow as tf
    import yaml
    from nmfp.audio_processing import Melspec_layer, segment_audio
    from nmfp.model.nnfp import FingerPrinter

    tf.keras.utils.set_random_seed(0)
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / "config.yaml").write_text(CONFIG)
    cfg = yaml.safe_load(CONFIG)
    inp = cfg["MODEL"]["INPUT"]

    fs = 8000
    t = np.arange(int(fs * 2.3)) / fs
    rng = np.random.default_rng(1)
    audio = (0.5 * np.sin(2 * np.pi * (300 * t + 400 * t**2))
             + 0.3 * np.sin(2 * np.pi * 1000 * t) * (t > 0.7)
             + 0.05 * rng.standard_normal(t.shape)).astype(np.float32)
    segments, _ = segment_audio(audio, L=fs, H=fs // 2, discard_remainder=True)
    segments = segments.astype(np.float32)
    mel = Melspec_layer(segment_duration=1.0, fs=fs, n_fft=inp["STFT_WIN"],
                        stft_hop=inp["STFT_HOP"], n_mels=inp["N_MELS"], f_min=inp["F_MIN"],
                        f_max=inp["F_MAX"], dynamic_range=inp["DYNAMIC_RANGE"],
                        scale=True).compute_batch(segments).astype(np.float32)

    m = FingerPrinter(front_hidden_ch=[4, 4, 8, 8, 8, 8, 16, 16], emb_sz=8,
                      fc_unit_dim=[6, 1], norm="layer_norm2d")
    x = tf.constant(mel[..., None])
    m(x)
    # Move every variable off its initializer (LayerNorm starts at 1 / 0) so a
    # transposed or swapped parameter cannot hide.
    for v in m.trainable_variables:
        v.assign(v + tf.random.normal(v.shape, stddev=0.3))
    opt = tf.keras.optimizers.Adam(1e-3)
    with tf.GradientTape() as tape:
        loss = tf.reduce_sum(m(x)[:, 0])
    opt.apply_gradients(zip(tape.gradient(loss, m.trainable_variables), m.trainable_variables))
    tf.train.CheckpointManager(tf.train.Checkpoint(model=m, optimizer=opt), str(out),
                               max_to_keep=1).save()

    ref = {"audio": audio, "segments": segments, "mel": mel}
    h = x
    for i, layer in enumerate(m.front_conv.layers[:-1]):
        h = layer(h)
        ref[f"conv{i}"] = h.numpy()
    ref["emb"] = m(x).numpy()
    save_file({k: np.ascontiguousarray(v, dtype=np.float32) for k, v in ref.items()},
              str(out / "reference.safetensors"))
    for p in sorted(out.iterdir()):
        print(f"{p}  {p.stat().st_size} B")


if __name__ == "__main__":
    main()
