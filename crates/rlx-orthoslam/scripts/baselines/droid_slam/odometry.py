"""Invoke the upstream droid-slam tracking model."""

from types import SimpleNamespace
import sys


def run(checkout, checkpoint, frames, read, calibration, w, h, buffer):
    sys.path[:0] = [
        str(checkout),
        str(checkout / "droid_slam"),
        str(checkout / "thirdparty/lietorch"),
    ]
    from droid import Droid

    config = SimpleNamespace(
        image_size=[h, w],
        stereo=False,
        disable_vis=True,
        beta=0.3,
        filter_thresh=2.4,
        warmup=8,
        buffer=buffer,
        keyframe_thresh=3.5,
        frontend_thresh=16.0,
        frontend_window=25,
        frontend_radius=2,
        frontend_nms=1,
        backend_thresh=22.0,
        backend_radius=2,
        backend_nms=3,
        upsample=False,
        weights=checkpoint,
    )
    model = Droid(config)

    def images():
        for frame in frames:
            yield int(frame), read(frame)[None], calibration

    for frame, image, intrinsics in images():
        model.track(frame, image, intrinsics=intrinsics)
    poses = model.terminate(images())
    return poses, frames
