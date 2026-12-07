"""TUM RGB-D benchmark loader.

Intrinsics are the Freiburg RGB calibrations published with the dataset
(https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats). Freiburg 1
values are the full-precision calibration that rounds to the one-decimal
figures on that page. Freiburg 3 color images are already undistorted, so the
page lists zero distortion. Depth PNGs are pre-scaled; meters = pixel / 5000.

RGB-D tracking uses these pinhole parameters and does not undistort the
registered depth maps. The monocular path undistorts keypoints with ``dist``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scene_pose3d.eval.metrics import associate_indices
from scene_pose3d.geometry import Camera, read_tum_trajectory

# Full-precision Freiburg 1 RGB calibration (ROS camera matrix / plumb bob).
_FR1 = Camera(
    width=640,
    height=480,
    fx=517.306408,
    fy=516.469215,
    cx=318.643040,
    cy=255.313995,
    depth_factor=5000.0,
    dist=(0.262383, -0.953104, -0.005358, 0.002628, 1.163314),
)
_FR2 = Camera(
    width=640,
    height=480,
    fx=520.908620,
    fy=521.007327,
    cx=325.141442,
    cy=249.701764,
    depth_factor=5000.0,
    dist=(0.231222, -0.784899, -0.003257, -0.000105, 0.917205),
)
# Dataset page, one decimal. Images are already undistorted.
_FR3 = Camera(
    width=640,
    height=480,
    fx=535.4,
    fy=539.2,
    cx=320.1,
    cy=247.6,
    depth_factor=5000.0,
    dist=(0.0, 0.0, 0.0, 0.0, 0.0),
)

SEQUENCES: dict[str, dict] = {
    "fr1_xyz": {
        "archive": "rgbd_dataset_freiburg1_xyz.tgz",
        "folder": "rgbd_dataset_freiburg1_xyz",
        "url": "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz",
        "camera": _FR1,
    },
    "fr1_desk": {
        "archive": "rgbd_dataset_freiburg1_desk.tgz",
        "folder": "rgbd_dataset_freiburg1_desk",
        "url": "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz",
        "camera": _FR1,
    },
    "fr2_xyz": {
        "archive": "rgbd_dataset_freiburg2_xyz.tgz",
        "folder": "rgbd_dataset_freiburg2_xyz",
        "url": "https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_xyz.tgz",
        "camera": _FR2,
    },
    "fr3_walking_xyz": {
        "archive": "rgbd_dataset_freiburg3_walking_xyz.tgz",
        "folder": "rgbd_dataset_freiburg3_walking_xyz",
        "url": "https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_walking_xyz.tgz",
        "camera": _FR3,
    },
    "fr3_sitting_xyz": {
        "archive": "rgbd_dataset_freiburg3_sitting_xyz.tgz",
        "folder": "rgbd_dataset_freiburg3_sitting_xyz",
        "url": "https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_sitting_xyz.tgz",
        "camera": _FR3,
    },
}


@dataclass
class FrameRef:
    timestamp: float
    rgb_path: Path
    depth_path: Path


@dataclass
class TumSequence:
    name: str
    root: Path
    camera: Camera
    frames: list[FrameRef]
    gt_timestamps: np.ndarray
    gt_poses: list[np.ndarray]
    rgb_count: int
    depth_count: int


def _parse_file_list(path: Path) -> tuple[np.ndarray, list[str]]:
    stamps: list[float] = []
    files: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        stamp, relative = stripped.split()[:2]
        stamps.append(float(stamp))
        files.append(relative)
    return np.asarray(stamps, dtype=np.float64), files


def load_sequence(name: str, data_root: Path, max_difference: float = 0.02) -> TumSequence:
    if name not in SEQUENCES:
        known = ", ".join(sorted(SEQUENCES))
        raise KeyError(f"unknown sequence {name!r}; expected one of: {known}")
    spec = SEQUENCES[name]
    root = Path(data_root) / spec["folder"]
    if not root.is_dir():
        raise FileNotFoundError(
            f"missing {root}. Download it with: python -m scene_pose3d.download --seq {name}"
        )
    rgb_stamps, rgb_files = _parse_file_list(root / "rgb.txt")
    depth_stamps, depth_files = _parse_file_list(root / "depth.txt")
    matches = associate_indices(rgb_stamps, depth_stamps, max_difference)
    frames = [
        FrameRef(
            timestamp=float(rgb_stamps[i]),
            rgb_path=root / rgb_files[i],
            depth_path=root / depth_files[j],
        )
        for i, j in matches
    ]
    gt_stamps, gt_poses = read_tum_trajectory(root / "groundtruth.txt")
    return TumSequence(
        name=name,
        root=root,
        camera=spec["camera"],
        frames=frames,
        gt_timestamps=gt_stamps,
        gt_poses=gt_poses,
        rgb_count=len(rgb_files),
        depth_count=len(depth_files),
    )
