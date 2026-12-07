#!/usr/bin/env python3
"""Run the published DROID-SLAM or DPVO model on frames exported by rlx-orthoslam.

The frames are already resized and calibrated (`rlx-orthoslam baseline droid-slam`
or `dpvo`); this driver only feeds them to the upstream model and saves its
poses (`x y z qx qy qz qw`) with their frame ids.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("droid", "dpvo"))
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--buffer", type=int, default=1024)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch

    torch.manual_seed(0)
    np.random.seed(0)
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    frames = sorted(int(path.stem) for path in args.images.glob("*.png"))
    calibration = torch.tensor(
        json.loads(args.calibration.read_text()), dtype=torch.float32
    )
    h, w = cv2.imread(str(args.images / f"{frames[0]:06d}.png")).shape[:2]

    def read(frame):
        # OpenCV reads BGR, the channel order the upstream models expect
        image = cv2.imread(str(args.images / f"{int(frame):06d}.png"))
        return torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)

    if args.method == "droid":
        from baselines.droid_slam.odometry import run
    else:
        from baselines.dpvo.odometry import run
    poses, frames = run(
        args.checkout.resolve(),
        str(args.checkpoint.resolve()),
        frames,
        read,
        calibration,
        w,
        h,
        args.buffer,
    )
    np.savez(
        args.output,
        poses=np.asarray(poses, dtype=float).reshape(-1, 7),
        frames=np.asarray(frames, dtype=int),
    )


if __name__ == "__main__":
    main()
