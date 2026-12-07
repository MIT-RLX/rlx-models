"""Python 2/3 ROS adapter for the unchanged author VINS-Mono executables.

No estimator equations are implemented here. Original sensor timestamps are
preserved, playback is slowed, and all outputs carry a conservative arrival
frame (the newest image sent when the callback is received).
"""

from __future__ import print_function
import argparse
import hashlib
import json
import math
import os
import threading
import time

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def frame_for_stamp(times, stamp):
    i = int(np.searchsorted(times, stamp))
    i = min(max(i, 1), len(times) - 1)
    i = min((i - 1, i), key=lambda j: abs(times[j] - stamp))
    if abs(times[i] - stamp) > 1e-4:
        raise ValueError("Output timestamp is not a supplied image")
    return int(i)


def finite_record(value):
    """Preserve nonfinite output locations explicitly in valid JSON.

    Invalid landmarks must not be mistaken for a dead pose stream. No value
    is repaired or silently accepted: nulls and their original IEEE class are
    retained for the independent pose/geometry audit.
    """
    invalid = []

    def visit(item, path):
        if isinstance(item, float) and (math.isnan(item) or math.isinf(item)):
            invalid.append(dict(path=path, value=repr(item)))
            return None
        if isinstance(item, dict):
            return {k: visit(v, path + [k]) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [visit(v, path + [i]) for i, v in enumerate(item)]
        return item

    result = visit(value, [])
    if invalid:
        result["nonfinite_fields"] = invalid
    return result


def run(folder):
    import cv2
    import rospy
    from sensor_msgs.msg import Image, Imu, PointCloud
    from nav_msgs.msg import Odometry
    from std_msgs.msg import Bool

    manifest_path = os.path.join(folder, "manifest.json")
    with open(manifest_path) as stream:
        m = json.load(stream)
    for kind in ("input", "config"):
        if digest(os.path.join(folder, m[kind + "_file"])) != m[kind + "_sha256"]:
            raise ValueError("Changed prepared input")
    with np.load(os.path.join(folder, m["input_file"]), allow_pickle=False) as data:
        times = data["image_times"].copy()
        imu = data["imu"].copy()
    if len(times) != m["frames"] or imu.shape[1] != 7:
        raise ValueError("Unexpected prepared arrays")
    flag = os.path.join(folder, "runtime.started")
    fd = os.open(flag, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    os.close(fd)
    output = open(os.path.join(folder, "messages.jsonl"), "w")
    lock = threading.RLock()
    state = dict(arrival=-1, last_message=time.time(), fatal=None, closed=False)
    counts = {}
    features = set()
    poses = set()
    started = time.time()

    def save(row, frame=None):
        with lock:
            if state["closed"]:
                return
            row["arrival_frame"] = state["arrival"]
            if frame is not None:
                if frame > state["arrival"]:
                    raise ValueError("Output uses an unsent image")
                row["frame"] = frame
            row = finite_record(row)
            output.write(json.dumps(row, allow_nan=False) + "\n")
            output.flush()
            counts[row["kind"]] = counts.get(row["kind"], 0) + 1
            state["last_message"] = time.time()

    def guarded(fn):
        def callback(msg):
            try:
                fn(msg)
            except Exception as exc:
                with lock:
                    state["fatal"] = repr(exc)
                rospy.logerr("Capture validation failed: %s", exc)

        return callback

    def odometry(kind, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        f = frame_for_stamp(times, msg.header.stamp.to_sec())
        save(
            dict(
                kind=kind,
                stamp=msg.header.stamp.to_sec(),
                position=[p.x, p.y, p.z],
                quaternion_xyzw=[q.x, q.y, q.z, q.w],
            ),
            f,
        )
        if kind == "odometry":
            with lock:
                poses.add(f)

    def cloud(kind, msg):
        f = frame_for_stamp(times, msg.header.stamp.to_sec())
        save(
            dict(
                kind=kind,
                stamp=msg.header.stamp.to_sec(),
                points=[[p.x, p.y, p.z] for p in msg.points],
                channels=[list(c.values) for c in msg.channels],
            ),
            f,
        )
        if kind == "features":
            with lock:
                features.add(f)

    rospy.init_node("native_vins_capture", anonymous=False, disable_signals=True)
    subscribers = [
        rospy.Subscriber(
            "/vins_estimator/odometry",
            Odometry,
            guarded(lambda x: odometry("odometry", x)),
            queue_size=2000,
        ),
        rospy.Subscriber(
            "/vins_estimator/keyframe_pose",
            Odometry,
            guarded(lambda x: odometry("keyframe_pose", x)),
            queue_size=2000,
        ),
        rospy.Subscriber(
            "/vins_estimator/keyframe_point",
            PointCloud,
            guarded(lambda x: cloud("keyframe_points", x)),
            queue_size=2000,
        ),
        rospy.Subscriber(
            "/feature_tracker/feature",
            PointCloud,
            guarded(lambda x: cloud("features", x)),
            queue_size=2000,
        ),
        rospy.Subscriber(
            "/feature_tracker/restart",
            Bool,
            guarded(lambda x: save(dict(kind="restart", value=bool(x.data)))),
            queue_size=100,
        ),
    ]
    image_pub = rospy.Publisher("/cam0/image_raw", Image, queue_size=10)
    imu_pub = rospy.Publisher("/imu0", Imu, queue_size=2048)
    receipt = dict(
        finished=False,
        manifest_sha256=digest(manifest_path),
        frames_requested=m["frames"],
        adapter_sha256=digest(__file__),
        sensor_timestamps="original",
        wall_playback_hz=5.0,
        altitude_input=False,
        map_input=False,
        reference_pose_input=False,
    )
    imu_index = 0
    sent = 0

    def send_imu(row):
        msg = Imu()
        msg.header.stamp = rospy.Time.from_sec(float(row[0]))
        msg.header.frame_id = "imu"
        msg.angular_velocity.x = float(row[1])
        msg.angular_velocity.y = float(row[2])
        msg.angular_velocity.z = float(row[3])
        msg.linear_acceleration.x = float(row[4])
        msg.linear_acceleration.y = float(row[5])
        msg.linear_acceleration.z = float(row[6])
        msg.orientation_covariance[0] = -1.0
        imu_pub.publish(msg)

    try:
        deadline = time.time() + 30.0
        while image_pub.get_num_connections() < 1 or imu_pub.get_num_connections() < 1:
            if time.time() > deadline:
                raise RuntimeError("Estimator/tracker subscriptions did not connect")
            time.sleep(0.1)
        time.sleep(2.0)
        for f, path in enumerate(m["images"]):
            tick = time.time()
            with lock:
                if state["fatal"] is not None:
                    raise ValueError(state["fatal"])
                state["arrival"] = f
            im = cv2.imread(path, 0)
            if im is None:
                raise ValueError("Unreadable image " + path)
            if im.shape != (m["image_height"], m["image_width"]):
                raise ValueError("Prepared image dimensions differ from calibration")
            # Include the immediately following IMU sample, as required by
            # VINS' interpolation at the image timestamp. No future image.
            stop = min(
                len(imu), int(np.searchsorted(imu[:, 0], times[f], side="right")) + 1
            )
            while imu_index < stop:
                send_imu(imu[imu_index])
                imu_index += 1
            msg = Image()
            msg.header.seq = f
            msg.header.stamp = rospy.Time.from_sec(float(times[f]))
            msg.header.frame_id = "camera"
            msg.height = im.shape[0]
            msg.width = im.shape[1]
            msg.encoding = "mono8"
            msg.is_bigendian = 0
            msg.step = im.shape[1]
            msg.data = im.tobytes()
            image_pub.publish(msg)
            sent += 1
            if f % 100 == 0:
                print("frame %d features %d poses %d" % (f, len(features), len(poses)))
            time.sleep(max(0.0, 0.2 - (time.time() - tick)))
        while imu_index < len(imu):
            send_imu(imu[imu_index])
            imu_index += 1
        deadline = time.time() + 40.0
        while time.time() < deadline:
            with lock:
                if state["fatal"] is not None:
                    raise ValueError(state["fatal"])
                quiet = time.time() - state["last_message"] > 5.0
                drained = (len(times) - 1 in features) and (
                    len(times) - 1 in poses or not poses
                )
            if quiet and drained:
                break
            time.sleep(0.1)
        with lock:
            receipt.update(
                finished=True,
                message_counts=counts,
                feature_frames=sorted(features),
                pose_frames=sorted(poses),
                last_sent_frame=state["arrival"],
                missing_feature_frames=[
                    f for f in range(2, len(times)) if f not in features
                ],
                sent_images=sent,
                sent_imu=imu_index,
                elapsed_s=time.time() - started,
                output_drain_complete=bool(quiet and drained),
            )
    except Exception as exc:
        receipt.update(
            error=repr(exc),
            sent_images=sent,
            sent_imu=imu_index,
            elapsed_s=time.time() - started,
        )
        raise
    finally:
        with lock:
            state["closed"] = True
        for sub in subscribers:
            sub.unregister()
        with lock:
            output.close()
        receipt["messages_sha256"] = digest(os.path.join(folder, "messages.jsonl"))
        with open(os.path.join(folder, "runtime_receipt.json"), "w") as stream:
            json.dump(receipt, stream, indent=2, allow_nan=False)
        rospy.signal_shutdown("capture finished")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    run(os.path.abspath(p.parse_args().output))
