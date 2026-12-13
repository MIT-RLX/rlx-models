#!/usr/bin/env python3
"""Reference for rlx-magenta-rt's depthformer: Google's own MLX Magenta RT3
(`magenta_rt.mlx`, run in `.venv-mrt3`), compute in float32.

    .venv-mrt3/bin/python -I scripts/mrt3_reference.py \
        --checkpoint .../checkpoints/mrt3_base.safetensors --out ref.safetensors [--frames 70]

One teacher-forced pass (layer mode) on random valid tokens, longer than the
50-frame attention windows:
  `inputs [T, 24]`  encoder tokens per channel (12 MusicCoCa, 8 input
                    SpectroStream, role, 3 guidance), raw per-channel ids
  `encoded [T, 3072]` encoder output (after `encoder_ln`)
  `targets [T, 12]` decoder token ids (6 + level · 1024 + code)
  `temporal [T, 3072]` temporal-decoder output
  `logits [T, 12, 12294]` depth-decoder logits (soft-capped at 30)
"""

import argparse
import contextlib
import io

import mlx.core as mx
import numpy as np
import sequence_layers.mlx as sl
from safetensors.numpy import save_file

from magenta_rt import config as mrt_config
from magenta_rt.mlx import depthformer, model, spectrostream
from magenta_rt.mlx import load_weights as lw
from magenta_rt.mlx.load_weights import load_weights
from magenta_rt.mlx.system import MagentaRTSampler


class F32A2A(model.MagentaRTA2A):
    compute_dtype = mx.float32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=70)
    args = ap.parse_args()
    exp = F32A2A()
    ss_cfg = spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
        rvq_truncation_level=exp.spectrostream.rvq_truncation_level, use_unique_codes=False)
    sampler = MagentaRTSampler.Config(depthformer=exp.depthformer_config(), spectrostream=ss_cfg,
                                      int16_outputs=False).make()
    # `load_weights` rounds the depthformer to bfloat16 after loading; keep f32.
    lw.convert_to_bf16 = lambda module: None
    with contextlib.redirect_stdout(io.StringIO()):
        load_weights(sampler, args.checkpoint, num_input_channels=exp.input_num_channels)
    df = sampler.depthformer

    rng = np.random.default_rng(0)
    t = args.frames
    cols = []
    for cfg in exp.input_configs:
        cols.append(rng.integers(0, cfg.per_rvq_vocab_size, size=(t, cfg.rvq_truncation_level)))
    inputs = np.concatenate(cols, axis=1).astype(np.int32)
    tc = exp.target_tokens_config
    codes = rng.integers(0, tc.codebook_size, size=(t, tc.rvq_truncation_level))
    targets = (tc.num_extra_tokens + np.arange(tc.rvq_truncation_level) * tc.codebook_size + codes).astype(np.int32)

    x = sl.Sequence(mx.array(inputs[None]), mx.ones((1, t), dtype=mx.bool_))
    encoded = df.encoder.body.layer(x, training=False)
    mx.eval(encoded.values)
    constants = {"source": encoded}
    y = sl.Sequence(mx.array(targets[None]), mx.ones((1, t), dtype=mx.bool_))
    dec = df.decoder
    xs = y.pad_time(pad_left=1, pad_right=0, valid=True, pad_value=dec.config.sos_id)
    emb = dec.embedder.layer(xs, training=False)
    temporal_in = emb.apply_values(lambda v: mx.mean(v.astype(mx.float32), axis=-2))[:, :-1]
    temporal = dec.temporal_body.layer(temporal_in, training=False, constants=constants)
    # `MultivariateDecoder.layer_with_emits` calls `depth_body(...)`, which the
    # library cannot (a Serial is not callable); its steps, with `.layer`:
    depth_in = sl.Sequence.from_values(mx.concatenate(
        [temporal.values[..., None, :], emb.values[:, 1:, :-1]], axis=-2))
    flat = depthformer._flatten_batch_time(depth_in)
    logits = depthformer._unflatten_batch_time(dec.depth_body.layer(flat, training=False), batch_size=1)
    cap = dec.config.soft_cap_logits
    logits = logits.apply_values(lambda v: mx.tanh(v / cap) * cap)
    mx.eval(temporal.values, logits.values)
    out = {
        "inputs": inputs,
        "encoded": np.array(encoded.values[0]),
        "targets": targets,
        "temporal": np.array(temporal.values[0]),
        "logits": np.array(logits.values[0]),
    }
    save_file(out, args.out)
    for k, v in out.items():
        print(f"{k:9s} {v.shape} {v.dtype}")
    print("per-channel vocab", [c.per_rvq_vocab_size for c in exp.input_configs],
          "levels", [c.rvq_truncation_level for c in exp.input_configs], mrt_config.NUM_RESERVED_TOKENS)


if __name__ == "__main__":
    main()
