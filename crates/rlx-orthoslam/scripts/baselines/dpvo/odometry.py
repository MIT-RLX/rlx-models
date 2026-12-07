"""Invoke the upstream dpvo tracking model."""

import torch
import sys


def run(checkout, checkpoint, frames, read, calibration, w, h, buffer):
    sys.path.insert(0, str(checkout))
    from dpvo.config import cfg
    from dpvo.dpvo import DPVO

    config = cfg.clone()
    config.merge_from_file(str(checkout / "config/default.yaml"))
    config.BUFFER_SIZE = max(4096, len(frames) + 32)
    config.LOOP_CLOSURE = False
    config.CLASSIC_LOOP_CLOSURE = False
    model = DPVO(config, checkpoint, ht=h, wd=w)
    with torch.no_grad():
        intrinsics = calibration.cuda()
        for frame in frames:
            model(int(frame), read(frame).cuda(), intrinsics)
        poses, frames = model.terminate()
    return poses, frames
