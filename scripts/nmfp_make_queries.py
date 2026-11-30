#!/usr/bin/env python3
"""Degraded query chunks for evaluating rlx-nmfp, made the authors' way.

Runs the NMFP repo's `DegradationLoader` with the defaults of
`dataset_creation/create_degraded_query_set.py` (background noise at
0–10 dB SNR, a room impulse response and a microphone impulse response, each
after a random 0.1–1 gain) on full tracks, then cuts a 30 s chunk at a random
start, shifted by up to ±0.25 s — the paper's "clean-time_shifted-degraded"
queries. Writes `<out>/<stem>.wav` (8 kHz, 16-bit) and `<out>/<stem>.npy`
(the chunk's `[start, end]` in the full track, in samples).

  .venv-nmfp/bin/python scripts/nmfp_make_queries.py --repo /path/to/neural-music-fp \
      --tracks DIR_OF_FULL_TRACK_WAVS --degradation DATASET/degradation --out QUERIES

Degradations come from the `test` splits, as in the paper.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="neural-music-fp checkout")
    ap.add_argument("--tracks", required=True, help="directory of full-track .wav (8 kHz)")
    ap.add_argument("--degradation", required=True, help="dataset's degradation/ directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=float, default=30.0, help="seconds")
    ap.add_argument("--max-shift", type=float, default=0.25, help="seconds")
    ap.add_argument("--limit", type=int, default=0, help="at most this many tracks")
    ap.add_argument("--seed", type=int, default=27)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.repo).resolve()))
    import nmfp.audio_processing as ap_
    from nmfp.dataloaders.loaders import DegradationLoader
    from nmfp.audio_processing import write_wav

    # The loader passes `[ir]` (a list) where `convolve_with_IR_batch` reads
    # `.shape` (at the repo's 2026-10 HEAD); the array of that one IR is what it
    # means.
    _convolve = ap_.convolve_with_IR_batch
    ap_.convolve_with_IR_batch = lambda x, irs: _convolve(x, np.asarray(irs))

    np.random.seed(args.seed)
    fs = 8000
    tracks = sorted(glob.glob(os.path.join(args.tracks, "**", "*.wav"), recursive=True))
    if args.limit:
        tracks = tracks[: args.limit]
    deg = Path(args.degradation)
    files = lambda sub: sorted(glob.glob(str(deg / sub / "test" / "**" / "*.wav"), recursive=True))
    bg, rir, mir = files("bg_noise"), files("room_ir"), files("microphone_ir")
    print(f"{len(tracks)} tracks; degradations: {len(bg)} noise, {len(rir)} room IR, {len(mir)} mic IR")
    loader = DegradationLoader(
        track_paths=tracks,
        fs=fs,
        bg_aug_parameters=[True, bg, (0, 10)],
        room_ir_aug_parameters=[True, rir, (0.1, 1.0)],
        mic_ir_aug_parameters=[True, mir, (0.1, 1.0)],
        shuffle_aug=True,
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chunk_len, max_shift = int(args.chunk * fs), int(args.max_shift * fs)
    made = 0
    for i, path in enumerate(tracks):
        track, degraded = loader[i]
        shift = np.random.randint(-max_shift, max_shift)
        need = chunk_len + abs(shift)
        if len(track) < need + 1:
            continue
        start = np.random.randint(0, len(track) - need)
        # The degraded chunk is read `shift` samples away from the clean one,
        # so it is misaligned with the database's segment grid.
        s = start + max(shift, 0)
        chunk = degraded[s : s + chunk_len]
        stem = Path(path).stem
        write_wav(str(out / f"{stem}.wav"), chunk.astype(np.float64), fs=fs)
        np.save(out / f"{stem}.npy", np.array([s, s + chunk_len]))
        made += 1
    print(f"wrote {made} queries to {out}")


if __name__ == "__main__":
    main()
