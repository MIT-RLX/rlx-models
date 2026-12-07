#!/usr/bin/env python3
"""Reference fixtures for every DPDFNet export in a directory (`rlx-dpdfnet`'s parity tests).

Takes one 16 kHz noisy-speech WAV (fast-dpdfnet's `docs/audio/scenario1_voices_1_noisy.wav`
is what the README's numbers use), resamples it to each model's rate (8 kHz down; 48 kHz up,
plus a little broadband noise so the top octave is not empty), and runs
`dpdfnet_reference.py` on 3 s of it for each `<model>.onnx`, writing `fixtures/<model>/`.
The deeper DPRNN models silence `dpdfnet_reference.py`'s synthetic signal almost entirely,
so real speech is what makes their comparison meaningful.

  python scripts/dpdfnet_fixtures.py SPEECH16K.wav weights/audio/dpdfnet [--fast-dpdfnet SRC]

Needs numpy, scipy, onnxruntime (and onnx with --fast-dpdfnet).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly


def read_wav(path: str) -> tuple[np.ndarray, int]:
    w = wave.open(path)
    assert w.getnchannels() == 1 and w.getsampwidth() == 2, "16-bit mono WAV"
    x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64) / 32768.0
    return x, w.getframerate()


def write_wav(path: Path, x: np.ndarray, sr: int) -> None:
    o = wave.open(str(path), "wb")
    o.setnchannels(1)
    o.setsampwidth(2)
    o.setframerate(sr)
    o.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    o.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("speech", help="16 kHz mono 16-bit noisy speech")
    ap.add_argument("dir", help="directory of <model>.onnx; fixtures go to DIR/fixtures/<model>")
    ap.add_argument("--fast-dpdfnet", default=None)
    ap.add_argument("--start", type=float, default=3.5)
    a = ap.parse_args()

    x, sr = read_wav(a.speech)
    assert sr == 16000, f"{a.speech}: {sr} Hz, want 16000"
    here = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as tmp:
        clips = {16000: Path(a.speech)}
        for rate, (up, down) in {8000: (1, 2), 48000: (3, 1)}.items():
            y = resample_poly(x, up, down)
            if rate == 48000:
                y = y + 0.003 * np.random.default_rng(5).standard_normal(len(y))
            clips[rate] = Path(tmp) / f"speech{rate}.wav"
            write_wav(clips[rate], y, rate)
        for onnx in sorted(Path(a.dir).glob("*.onnx")):
            meta = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
            rate = int(meta.get_modelmeta().custom_metadata_map["sample_rate"])
            cmd = [
                sys.executable,
                "-I",
                str(here / "dpdfnet_reference.py"),
                str(onnx),
                str(Path(a.dir) / "fixtures" / onnx.stem),
                "--wav",
                str(clips[rate]),
                "--start",
                str(a.start),
            ]
            if a.fast_dpdfnet:
                cmd += ["--fast-dpdfnet", a.fast_dpdfnet]
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
