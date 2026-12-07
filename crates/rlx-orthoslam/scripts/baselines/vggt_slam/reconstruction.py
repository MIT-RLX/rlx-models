"""Run VGGT-SLAM 2.0 and export local cameras and map points."""

from pathlib import Path

import numpy as np


class HeadlessViewer:
    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def run(image_dir, checkpoint, output):
    import torch
    from vggt.models.vggt import VGGT
    from vggt_slam import solver as vsolver
    from vggt_slam.slam_utils import decompose_camera

    np.random.seed(0)
    torch.manual_seed(0)
    names = sorted(
        (p for p in Path(image_dir).glob("*.jpg") if p.stem.isdecimal()),
        key=lambda p: int(p.stem),
    )
    if len(names) < 2:
        raise ValueError("VGGT-SLAM needs at least two numbered images")
    vsolver.Viewer = HeadlessViewer
    estimator = vsolver.Solver(init_conf_threshold=25.0, lc_thres=0.95)
    model = VGGT()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model = model.eval().to(torch.bfloat16).cuda()
    subset = []
    for index, name in enumerate(names):
        subset.append(str(name))
        if len(subset) == 17 or index == len(names) - 1:
            predictions = estimator.run_predictions(subset, model, 1, None, None)
            estimator.add_points(predictions)
            estimator.graph.optimize()
            subset = subset[-1:]

    poses, points, colors = {}, [], []
    dimensions = predictions["images"].shape[-2:][::-1]
    submaps = estimator.map.ordered_submaps_by_key()
    for submap in submaps:
        if not submap.get_lc_status():
            projections = submap.get_all_poses_world(
                estimator.graph, give_camera_mat=True
            )
            for index, projection in zip(submap.get_frame_ids(), projections):
                K, R, C, _ = decompose_camera(projection)
                poses.setdefault(int(round(index)), (K, R, C))
        xyz = submap.get_points_in_world_frame(estimator.graph)
        rgb = submap.get_points_colors()
        valid = np.isfinite(xyz).all(axis=1)
        points.append(xyz[valid].astype(np.float32))
        colors.append(rgb[valid].astype(np.uint8))
    frames = np.array(sorted(poses))
    K, R, C = (np.stack([poses[f][i] for f in frames]) for i in range(3))
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "local.npz", frames=frames, K=K, R=R, C=C, image_size=dimensions
    )
    np.savez_compressed(
        output / "cloud.npz", xyz=np.concatenate(points), rgb=np.concatenate(colors)
    )
