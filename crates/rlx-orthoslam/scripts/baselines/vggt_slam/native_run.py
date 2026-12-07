#!/usr/bin/env python3
"""Run VGGT-SLAM 2.0 with the pretrained VGGT model and estimated intrinsics."""

import argparse
from pathlib import Path
import sys

from baselines.vggt_slam.reconstruction import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="Numbered 1 Hz JPEG images")
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # This entry point shares a name with VGGT's Python package.
    scripts = Path(__file__).resolve().parent
    sys.path[:] = [p for p in sys.path if Path(p).resolve() != scripts]
    root = args.checkout.resolve()
    sys.path[:0] = [str(root), str(root / "third_party/vggt")]
    run(args.images, args.checkpoint, args.output)


if __name__ == "__main__":
    main()
