#!/usr/bin/env python3
"""Stream a subset of the NMFP dataset (Zenodo 15736620, one 48.75 GB tar.xz)
without downloading all of it.

Reads the archive from stdin and keeps the test splits of the degradation audio
and the first N full tracks of `music/test/database/`, then stops — the archive
is in path order, so that is the first few GB. Writes under OUT, never outside.

  curl -sL "https://zenodo.org/records/15736620/files/neural-music-fp-dataset.tar.xz?download=1" \
      | python3 scripts/nmfp_dataset_subset.py OUT 600
"""

import os
import sys
import tarfile
import time


def main() -> None:
    out, n_tracks = os.path.realpath(sys.argv[1]), int(sys.argv[2])
    tracks = kept = 0
    t0 = time.time()
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|xz") as tf:
        for m in tf:
            name = m.name
            if "/music/test/queries/" in name or "/music/train/" in name:
                break
            keep = ("/degradation/" in name and "/test/" in name) or "/music/test/database/" in name
            if not keep or not m.isfile():
                continue
            dst = os.path.realpath(os.path.join(out, name))
            if not dst.startswith(out + os.sep):
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with tf.extractfile(m) as src, open(dst, "wb") as f:
                f.write(src.read())
            kept += 1
            if "/music/test/database/" in name and name.endswith(".wav"):
                tracks += 1
                if tracks % 100 == 0:
                    print(f"{tracks} tracks, {time.time() - t0:.0f} s", flush=True)
                if tracks >= n_tracks:
                    break
    print(f"kept {kept} files ({tracks} database tracks) in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
