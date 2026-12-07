"""Lift 2D landmarks to the camera frame with a depth map, then to the world."""

from __future__ import annotations

import numpy as np

from scene_pose3d.geometry import Camera, backproject, sample_depth, transform_points
from scene_pose3d.pose.skeleton import JOINT_COUNT, LEFT_HIP, RIGHT_HIP
from scene_pose3d.pose.types import Person2D


def lift_person(
    person: Person2D,
    depth_m: np.ndarray,
    camera: Camera,
    world_from_camera: np.ndarray,
    min_depth: float,
    max_depth: float,
    visibility_min: float = 0.45,
    sample_radius: int = 4,
    max_offset_from_hip_m: float = 1.15,
    max_depth_delta_m: float = 0.75,
) -> np.ndarray:
    """Return joints in the world frame, shape (33, 3), with NaN for rejects."""
    joints_cam = np.full((JOINT_COUNT, 3), np.nan, dtype=np.float64)
    for index in range(JOINT_COUNT):
        if person.visibility[index] < visibility_min:
            continue
        u, v = person.keypoints[index]
        z = sample_depth(depth_m, float(u), float(v), sample_radius, min_depth, max_depth)
        if not np.isfinite(z):
            continue
        joints_cam[index] = backproject(camera, np.array([[u, v]]), np.array([z]))[0]

    hip_rows = []
    for index in (LEFT_HIP, RIGHT_HIP):
        if np.isfinite(joints_cam[index]).all():
            hip_rows.append(joints_cam[index])
    if hip_rows:
        hip = np.mean(np.stack(hip_rows), axis=0)
        for index in range(JOINT_COUNT):
            if not np.isfinite(joints_cam[index]).all():
                continue
            if abs(float(joints_cam[index, 2] - hip[2])) > max_depth_delta_m:
                joints_cam[index] = np.nan
                continue
            if float(np.linalg.norm(joints_cam[index] - hip)) > max_offset_from_hip_m:
                joints_cam[index] = np.nan

    joints_world = np.full_like(joints_cam, np.nan)
    finite = np.isfinite(joints_cam).all(axis=1)
    if finite.any():
        joints_world[finite] = transform_points(world_from_camera, joints_cam[finite])
    return joints_world
