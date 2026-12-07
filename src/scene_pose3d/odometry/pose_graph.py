"""Keyframe pose-graph optimization on SE(3).

An edge ``(i, j, T_meas)`` constrains ``inv(T_i) @ T_j ≈ T_meas``. ``T_meas``
maps points in camera ``j`` into camera ``i``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from scene_pose3d.geometry import as_se3, invert_se3, make_se3, se3_interp


@dataclass
class Edge:
    i: int
    j: int
    measurement: np.ndarray
    weight: float = 1.0


def _pack(poses: list[np.ndarray]) -> np.ndarray:
    chunks = []
    for pose in poses[1:]:
        rotvec = Rotation.from_matrix(pose[:3, :3]).as_rotvec()
        chunks.append(rotvec)
        chunks.append(pose[:3, 3])
    if not chunks:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate(chunks)


def _unpack(vector: np.ndarray, count: int, origin: np.ndarray) -> list[np.ndarray]:
    poses = [origin.copy()]
    for index in range(count - 1):
        start = index * 6
        rotation = Rotation.from_rotvec(vector[start : start + 3]).as_matrix()
        translation = vector[start + 3 : start + 6]
        poses.append(make_se3(rotation, translation))
    return poses


def _edge_residual(measurement: np.ndarray, pose_i: np.ndarray, pose_j: np.ndarray) -> np.ndarray:
    predicted = invert_se3(pose_i) @ pose_j
    error = invert_se3(measurement) @ predicted
    rotvec = Rotation.from_matrix(error[:3, :3]).as_rotvec()
    return np.concatenate([rotvec, error[:3, 3]])


def optimize_poses(initial: list[np.ndarray], edges: list[Edge]) -> list[np.ndarray]:
    """Optimize every pose except the first, which fixes the gauge."""
    if len(initial) == 0:
        return []
    origin = as_se3(initial[0])
    if len(initial) == 1 or not edges:
        return [pose.copy() for pose in initial]

    def residual(vector: np.ndarray) -> np.ndarray:
        poses = _unpack(vector, len(initial), origin)
        blocks = []
        for edge in edges:
            block = _edge_residual(edge.measurement, poses[edge.i], poses[edge.j])
            blocks.append(block * edge.weight)
        return np.concatenate(blocks)

    result = least_squares(
        residual,
        _pack([as_se3(pose) for pose in initial]),
        method="trf",
        loss="soft_l1",
        f_scale=0.05,
        ftol=1e-8,
        xtol=1e-8,
        max_nfev=50,
    )
    return _unpack(result.x, len(initial), origin)


def select_keyframes(
    poses: list[np.ndarray],
    translation_m: float = 0.05,
    rotation_deg: float = 5.0,
) -> list[int]:
    from scene_pose3d.geometry import rotation_angle_deg

    if not poses:
        return []
    selected = [0]
    last = 0
    for index in range(1, len(poses)):
        relative = invert_se3(poses[last]) @ poses[index]
        moved = float(np.linalg.norm(relative[:3, 3]))
        turned = rotation_angle_deg(relative[:3, :3])
        if moved >= translation_m or turned >= rotation_deg or index == len(poses) - 1:
            if index != selected[-1]:
                selected.append(index)
                last = index
    return selected


def propagate_keyframe_poses(
    frame_poses: list[np.ndarray],
    keyframe_ids: list[int],
    optimized: list[np.ndarray],
) -> list[np.ndarray]:
    """Blend the rigid correction of neighboring keyframes onto in-between frames."""
    if len(keyframe_ids) != len(optimized):
        raise ValueError("optimized poses must correspond to keyframe ids")
    updated = [pose.copy() for pose in frame_poses]
    if len(keyframe_ids) == 1:
        updated[keyframe_ids[0]] = optimized[0].copy()
        return updated
    for left, right in zip(range(len(keyframe_ids) - 1), range(1, len(keyframe_ids))):
        id_left = keyframe_ids[left]
        id_right = keyframe_ids[right]
        span = id_right - id_left
        for frame_id in range(id_left, id_right + 1):
            alpha = 0.0 if span == 0 else (frame_id - id_left) / span
            from_left = optimized[left] @ invert_se3(frame_poses[id_left]) @ frame_poses[frame_id]
            from_right = optimized[right] @ invert_se3(frame_poses[id_right]) @ frame_poses[frame_id]
            updated[frame_id] = se3_interp(from_left, from_right, alpha)
    return updated
