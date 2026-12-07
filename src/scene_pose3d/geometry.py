"""Cameras, rigid transforms, and TUM trajectory files."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    depth_factor: float = 5000.0
    dist: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)

    def matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def dist_coeffs(self) -> np.ndarray:
        return np.asarray(self.dist, dtype=np.float64)


def orthonormalize(rotation: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(rotation)
    out = u @ vt
    if np.linalg.det(out) < 0:
        u = u.copy()
        u[:, -1] *= -1
        out = u @ vt
    return out


def make_se3(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = orthonormalize(np.asarray(rotation, dtype=np.float64))
    transform[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return transform


def invert_se3(transform: np.ndarray) -> np.ndarray:
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rotation.T
    out[:3, 3] = -rotation.T @ translation
    return out


def as_se3(transform: np.ndarray) -> np.ndarray:
    return make_se3(transform[:3, :3], transform[:3, 3])


def rotation_angle_deg(rotation: np.ndarray) -> float:
    cosine = float(np.clip((np.trace(rotation) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.size == 0:
        return pts.reshape(0, 3)
    return (transform[:3, :3] @ pts.T).T + transform[:3, 3]


def project_points(camera: Camera, points_cam: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_cam, dtype=np.float64)
    z = np.clip(pts[:, 2], 1e-8, None)
    u = camera.fx * pts[:, 0] / z + camera.cx
    v = camera.fy * pts[:, 1] / z + camera.cy
    return np.column_stack([u, v])


def backproject(camera: Camera, pixels: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Pinhole backprojection. ``depth`` is Z in meters, one value per pixel."""
    uv = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    z = np.asarray(depth, dtype=np.float64).reshape(-1)
    x = (uv[:, 0] - camera.cx) * z / camera.fx
    y = (uv[:, 1] - camera.cy) * z / camera.fy
    return np.column_stack([x, y, z])


def sample_depth(
    depth_m: np.ndarray,
    u: float,
    v: float,
    radius: int,
    min_depth: float,
    max_depth: float,
) -> float:
    height, width = depth_m.shape[:2]
    ui = int(round(u))
    vi = int(round(v))
    if ui < 0 or vi < 0 or ui >= width or vi >= height:
        return float("nan")
    u0, u1 = max(0, ui - radius), min(width, ui + radius + 1)
    v0, v1 = max(0, vi - radius), min(height, vi + radius + 1)
    patch = depth_m[v0:v1, u0:u1]
    valid = patch[np.isfinite(patch) & (patch > min_depth) & (patch < max_depth)]
    if valid.size == 0:
        return float("nan")
    return float(np.median(valid))


def se3_interp(start: np.ndarray, end: np.ndarray, alpha: float) -> np.ndarray:
    if alpha <= 0.0:
        return start.copy()
    if alpha >= 1.0:
        return end.copy()
    rot_a = Rotation.from_matrix(orthonormalize(start[:3, :3]))
    rot_b = Rotation.from_matrix(orthonormalize(end[:3, :3]))
    delta = rot_a.inv() * rot_b
    rotation = rot_a * Rotation.from_rotvec(alpha * delta.as_rotvec())
    translation = (1.0 - alpha) * start[:3, 3] + alpha * end[:3, 3]
    return make_se3(rotation.as_matrix(), translation)


def pose_to_tum_line(timestamp: float, transform: np.ndarray) -> str:
    translation = transform[:3, 3]
    quat = Rotation.from_matrix(orthonormalize(transform[:3, :3])).as_quat()
    return (
        f"{timestamp:.6f} {translation[0]:.8f} {translation[1]:.8f} {translation[2]:.8f} "
        f"{quat[0]:.8f} {quat[1]:.8f} {quat[2]:.8f} {quat[3]:.8f}"
    )


def write_tum_trajectory(path, timestamps, poses) -> None:
    lines = ["# timestamp tx ty tz qx qy qz qw"]
    for timestamp, pose in zip(timestamps, poses):
        lines.append(pose_to_tum_line(float(timestamp), pose))
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def read_tum_trajectory(path) -> tuple[np.ndarray, list[np.ndarray]]:
    timestamps: list[float] = []
    poses: list[np.ndarray] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            timestamps.append(float(parts[0]))
            translation = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
            quaternion = np.array([float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])])
            rotation = Rotation.from_quat(quaternion).as_matrix()
            poses.append(make_se3(rotation, translation))
    return np.asarray(timestamps, dtype=np.float64), poses
