#!/usr/bin/env python3
"""Reference fixtures for `rlx-dpdfnet` from Ceva's own export.

Runs `onnx/baseline.onnx` (Ceva-IP/DPDFNet) frame by frame in ONNX Runtime — one 10 ms
frame, one stream, the flat 38 256-float state threaded between calls, exactly how the
upstream model is meant to run (fast-dpdfnet's "upstream baseline") — on a deterministic
noisy speech-like signal, and writes:

  input.f32       16 kHz input, float32 little-endian
  spec_e.f32      [frames, freqs, 2] network output per frame
  output.f32      overlap-added output at the model's rate (zero-padded STFT start, no delay
                  removal)
  halfband_in.f32 / halfband_up.f32 / halfband_down.f32
                  8 kHz test signal, its 2x upsampling and the 2x downsampling of that,
                  with fast-dpdfnet's streaming half-band filter (dsp.py), 3 pieces each
  meta.json

With `--fast-dpdfnet SRC` (a checkout of github.com/suyash-singh101/fast-dpdfnet, plus the
`onnx` package), also its INT8 drop-in (`optimize_t1_onnx(quantize_qint8=True)`: per-channel
symmetric int8 GRU matrices, activations quantized at run time) as `t1_qint8.onnx`, run the
same way:

  spec_e_int8.f32 / output_int8.f32

Needs numpy + onnxruntime. Usage:
  python scripts/dpdfnet_reference.py weights/audio/dpdfnet/baseline.onnx OUT_DIR \
      [--seconds 3] [--fast-dpdfnet /path/to/fast-dpdfnet]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


def vorbis(n: int) -> np.ndarray:
    i = np.arange(n, dtype=np.float32)
    return np.sin(0.5 * np.pi * (np.sin(np.pi * (i + 0.5) / float(n)) ** 2)).astype(np.float32)


def noisy_speech(seconds: float) -> np.ndarray:
    """fast-dpdfnet's `_synthetic_noisy_speech_16k`."""
    rng = np.random.default_rng(42)
    n = int(seconds * 16000)
    t = np.arange(n, dtype=np.float32) / 16000.0
    env = ((np.sin(2 * np.pi * 0.6 * t) > -0.1).astype(np.float32)) * (
        0.5 + 0.5 * np.sin(2 * np.pi * 3.2 * t) ** 2
    )
    f0 = 140.0 + 25.0 * np.sin(2 * np.pi * 1.1 * t)
    phase = 2 * np.pi * np.cumsum(f0) / 16000.0
    voice = sum((1.0 / k) * np.sin(k * phase) for k in range(1, 10))
    voice = (voice / np.max(np.abs(voice))) * 0.45 * env
    noise = rng.normal(0.0, 0.04, size=n).astype(np.float32)
    return np.clip(voice + noise, -0.99, 0.99).astype(np.float32)


# --- fast-dpdfnet dsp.py, verbatim arithmetic --------------------------------------------
def halfband_taps() -> np.ndarray:
    n = np.arange(-15, 16, dtype=np.float64)
    h = (np.sinc(0.5 * n) * 0.5 * np.kaiser(len(n), beta=7.85)).astype(np.float32)
    h /= np.sum(h)
    return h


class HalfBand:
    def __init__(self):
        self.h = halfband_taps()
        self.odd = (self.h[0::2] * 2.0).astype(np.float32)
        self.up_hist = np.zeros(15, np.float32)
        self.dn_hist = np.zeros(30, np.float32)

    def up(self, x):
        p = np.concatenate([self.up_hist, x])
        self.up_hist = p[-15:].copy()
        n = len(x)
        w = np.lib.stride_tricks.sliding_window_view(p, 16)[:n]
        out = np.empty(2 * n, np.float32)
        out[0::2] = p[7 : 7 + n]
        out[1::2] = w @ self.odd
        return out

    def down(self, x):
        p = np.concatenate([self.dn_hist, x])
        self.dn_hist = p[-30:].copy()
        n = len(x) // 2
        w = np.lib.stride_tricks.sliding_window_view(p, 31)[::2][:n]
        return (w @ self.h).astype(np.float32)


def run_t1(onnx_path: str, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The export one frame at a time: `[frames, 161, 2]` outputs and the overlap-added PCM."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
    meta = sess.get_modelmeta().custom_metadata_map
    erb_init = np.array(meta["erb_norm_init"].split(","), dtype=np.float32)
    spec_init = np.array(meta["spec_norm_init"].split(","), dtype=np.float32)
    n_fft, hop = int(meta["n_fft"]), int(meta["hop_length"])
    frames = len(x) // hop
    win = vorbis(n_fft)
    padded = np.pad(x, (hop, 0))
    state = np.zeros(int(meta["state_size"]), np.float32)
    state[: len(erb_init)] = erb_init
    state[len(erb_init) : len(erb_init) + len(spec_init)] = spec_init
    spec_e = np.zeros((frames, n_fft // 2 + 1, 2), np.float32)
    ola = np.zeros((frames + 1) * hop, np.float32)
    for i in range(frames):
        c = np.fft.rfft(padded[i * hop : i * hop + n_fft] * win, n=n_fft)
        spec = np.stack([c.real.astype(np.float32), c.imag.astype(np.float32)], -1)[None, None]
        e, state = sess.run(None, {"spec": spec, "state_in": state})
        spec_e[i] = e[0, 0]
        ola[i * hop : i * hop + n_fft] += np.fft.irfft(e[0, 0, :, 0] + 1j * e[0, 0, :, 1], n=n_fft).astype(np.float32) * win
    return spec_e, ola[: frames * hop]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx")
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--fast-dpdfnet", default=None)
    ap.add_argument(
        "--wav",
        default=None,
        help="16-bit mono WAV at the model's rate to use instead of the synthetic signal "
        "(the deeper DPRNN models silence the synthetic one almost entirely)",
    )
    ap.add_argument("--start", type=float, default=0.0, help="seconds into --wav")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.wav:
        import wave

        w = wave.open(a.wav)
        assert w.getnchannels() == 1 and w.getsampwidth() == 2, "16-bit mono WAV"
        sr = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0
        x = pcm[int(a.start * sr) : int((a.start + a.seconds) * sr)]
    else:
        x = noisy_speech(a.seconds)
    hop = int(ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"]).get_modelmeta().custom_metadata_map["hop_length"])
    frames = len(x) // hop
    x = x[: frames * hop]
    spec_e, ola = run_t1(a.onnx, x)
    x.astype("<f4").tofile(out / "input.f32")
    spec_e.astype("<f4").tofile(out / "spec_e.f32")
    ola.astype("<f4").tofile(out / "output.f32")

    rng = np.random.default_rng(7)
    hb_in = (0.3 * np.sin(2 * np.pi * 440 * np.arange(1200) / 8000) + 0.05 * rng.standard_normal(1200)).astype(np.float32)
    hb = HalfBand()
    up = np.concatenate([hb.up(p) for p in np.split(hb_in, [80, 560])])
    down = np.concatenate([hb.down(p) for p in np.split(up, [160, 1120])])
    hb_in.astype("<f4").tofile(out / "halfband_in.f32")
    up.astype("<f4").tofile(out / "halfband_up.f32")
    down.astype("<f4").tofile(out / "halfband_down.f32")

    int8 = None
    if a.fast_dpdfnet:
        import sys

        sys.path.insert(0, str(Path(a.fast_dpdfnet) / "src"))
        from fast_dpdfnet import optimize_t1_onnx

        q = optimize_t1_onnx(a.onnx, out / "t1_qint8.onnx", quantize_qint8=True)
        spec_q, ola_q = run_t1(str(q), x)
        spec_q.astype("<f4").tofile(out / "spec_e_int8.f32")
        ola_q.astype("<f4").tofile(out / "output_int8.f32")
        int8 = q.name

    json.dump(
        {
            "frames": frames,
            "onnxruntime": ort.__version__,
            "numpy": np.__version__,
            "halfband_pieces": [80, 480, 640],
            "int8": int8,
        },
        open(out / "meta.json", "w"),
        indent=1,
    )
    print(f"{out}: {frames} frames")


if __name__ == "__main__":
    main()
