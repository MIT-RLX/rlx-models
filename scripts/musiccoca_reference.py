#!/usr/bin/env python3
"""Reference for rlx-magenta-rt's MusicCoCa: the release's own TFLite models
run by LiteRT through `magenta_rt.musiccoca` (in `.venv-mrt3`).

    .venv-mrt3/bin/python -I scripts/musiccoca_reference.py \
        --resources .../resources/musiccoca --out ref.safetensors

Stage by stage, so each can be checked on its own:
  `text_ids [N, 128]`, `text_pad [N, 128]`  SentencePiece ids (SOS 1) + paddings
  `text_raw [N, 768]`        text encoder output (unnormalized)
  `mapper_noise [N, 768]`    numpy RandomState(seed).randn(768) for seeds 0..N
  `mapper_out [N, 768]`      mapper output for (text_raw[i], noise[i])
  `wave [160000]`            a 10 s 16 kHz test signal
  `mel [992, 128]`           audio preprocessor output
  `music_raw [768]`          music encoder output (unnormalized)
  `tok_in [M, 768]`, `tokens [M, 12]`  quantizer inputs (L2-normalized) and tokens
"""

import argparse

import numpy as np
from safetensors.numpy import save_file

from magenta_rt import musiccoca

TEXTS = ["flute", "Dark ambient techno with heavy, distorted bass!", "jazz piano trio, brushes on snare"]


def run(interp, feeds):
    det = interp.get_input_details()
    for d, x in zip(det, feeds):
        interp.set_tensor(d["index"], np.asarray(x, dtype=d["dtype"]).reshape(d["shape"]))
    interp.invoke()
    return interp.get_tensor(interp.get_output_details()[0]["index"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resources", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    m = musiccoca.MusicCoCa(args.resources)

    ids, pads, raw = [], [], []
    enc = m._text_encoder
    det = enc.get_input_details()
    id_d = next(d for d in det if d["dtype"] == np.int32)
    pad_d = next(d for d in det if d["dtype"] == np.float32)
    for s in TEXTS:
        labels = m._vocab.EncodeAsIds(s.lower())[:127]
        row = [1] + labels
        n = len(row)
        row = np.array(row + [0] * (128 - n), dtype=np.int32)
        pad = np.ones(128, dtype=np.float32)
        pad[:n] = 0.0
        enc.set_tensor(id_d["index"], row.reshape(id_d["shape"]))
        enc.set_tensor(pad_d["index"], pad.reshape(pad_d["shape"]))
        enc.invoke()
        raw.append(enc.get_tensor(enc.get_output_details()[0]["index"]).reshape(768))
        ids.append(row)
        pads.append(pad)
    raw = np.stack(raw).astype(np.float32)

    # The mapper's inputs in `_embed_batch_text` order: [0] embedding, [1] noise.
    noise = np.stack([np.random.RandomState(i).randn(768).astype(np.float32) for i in range(len(TEXTS))])
    mapper_out = np.stack([run(m._mapper, [raw[i], noise[i]]).reshape(768) for i in range(len(TEXTS))])
    # The library's own path (L2-normalized) for seed 0 on the first prompt.
    lib = m.embed(TEXTS[0], use_mapper=True, seed=0)
    assert np.allclose(lib, mapper_out[0] / np.linalg.norm(mapper_out[0]), atol=1e-6)

    sr = 16000
    t = np.arange(160000) / sr
    rng = np.random.default_rng(0)
    wave = (0.3 * np.sin(2 * np.pi * 220 * t) * (1 + 0.5 * np.sin(2 * np.pi * 0.5 * t))
            + 0.2 * np.sign(np.sin(2 * np.pi * 2 * t)) * np.sin(2 * np.pi * 660 * t)
            + 0.05 * rng.standard_normal(t.shape)).astype(np.float32)
    wave[:4000] = 0.0  # silent frames exercise the preprocessor's floor
    mel = run(m._audio_preprocessor, [wave]).reshape(992, 128)
    music_raw = run(m._music_encoder, [mel]).reshape(768)

    tok_in = np.concatenate([raw, mapper_out, music_raw[None]])
    tok_in = tok_in / np.linalg.norm(tok_in, axis=-1, keepdims=True)
    tokens = m.tokenize(tok_in.astype(np.float32))

    out = {
        "text_ids": np.stack(ids), "text_pad": np.stack(pads), "text_raw": raw,
        "mapper_noise": noise, "mapper_out": mapper_out.astype(np.float32),
        "wave": wave, "mel": mel.astype(np.float32), "music_raw": music_raw.astype(np.float32),
        "tok_in": tok_in.astype(np.float32), "tokens": tokens.astype(np.int32),
    }
    save_file(out, args.out)
    for k, v in out.items():
        print(f"{k:13s} {v.shape} {v.dtype}")
    print("tokens", tokens.tolist())


if __name__ == "__main__":
    main()
