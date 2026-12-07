"""ATE and RPE against a ground-truth trajectory.

ATE follows the rigid (or similarity) alignment of Umeyama and the RMSE used by
the TUM RGB-D benchmark. RPE compares relative motions at a fixed time delta.
"""

from __future__ import annotations

import numpy as np

from scene_pose3d.geometry import invert_se3, make_se3, rotation_angle_deg


def associate_indices(
    timestamps_a: np.ndarray,
    timestamps_b: np.ndarray,
    max_difference: float,
) -> list[tuple[int, int]]:
    """Greedy nearest-timestamp matching, in the order used by TUM's associate.py."""
    candidates: list[tuple[float, int, int]] = []
    for i, stamp_a in enumerate(timestamps_a):
        for j, stamp_b in enumerate(timestamps_b):
            difference = abs(float(stamp_a) - float(stamp_b))
            if difference < max_difference:
                candidates.append((difference, i, j))
    candidates.sort()
    used_a: set[int] = set()
    used_b: set[int] = set()
    matches: list[tuple[int, int]] = []
    for _difference, i, j in candidates:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        matches.append((i, j))
    matches.sort()
    return matches


def umeyama(
    source: np.ndarray,
    destination: np.ndarray,
    with_scale: bool = False,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return ``s, R, t`` such that ``destination ≈ s * R @ source + t``."""
    src = np.asarray(source, dtype=np.float64)
    dst = np.asarray(destination, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError("source and destination must both have shape (N, 3)")
    if src.shape[0] < 3:
        raise ValueError("at least 3 points are required")
    count = src.shape[0]
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_centered = src - src_mean
    dst_centered = dst - dst_mean
    covariance = dst_centered.T @ src_centered / count
    u, singular, vt = np.linalg.svd(covariance)
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1.0
    rotation = u @ sign @ vt
    if with_scale:
        variance = float(np.mean(np.sum(src_centered**2, axis=1)))
        scale = float(np.trace(np.diag(singular) @ sign) / variance) if variance > 0 else 1.0
    else:
        scale = 1.0
    translation = dst_mean - scale * rotation @ src_mean
    return scale, rotation, translation


def apply_alignment(
    points: np.ndarray, scale: float, rotation: np.ndarray, translation: np.ndarray
) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    return (scale * (rotation @ pts.T).T) + translation


def _translations(poses: list[np.ndarray]) -> np.ndarray:
    return np.asarray([pose[:3, 3] for pose in poses], dtype=np.float64)


def absolute_trajectory_error(
    estimated: list[np.ndarray],
    ground_truth: list[np.ndarray],
    with_scale: bool = False,
) -> dict[str, float | np.ndarray]:
    source = _translations(estimated)
    target = _translations(ground_truth)
    scale, rotation, translation = umeyama(source, target, with_scale=with_scale)
    aligned = apply_alignment(source, scale, rotation, translation)
    errors = np.linalg.norm(aligned - target, axis=1)
    return {
        "rmse_m": float(np.sqrt(np.mean(errors**2))),
        "mean_m": float(np.mean(errors)),
        "median_m": float(np.median(errors)),
        "max_m": float(np.max(errors)),
        "scale": float(scale),
        "aligned": aligned,
        "rotation": rotation,
        "translation": translation,
    }


def relative_pose_error(
    estimated: list[np.ndarray],
    ground_truth: list[np.ndarray],
    timestamps: np.ndarray,
    delta_sec: float,
    tolerance_sec: float,
) -> dict[str, float]:
    """RMSE of relative translation (meters) and rotation (degrees) at ``delta_sec``."""
    stamps = np.asarray(timestamps, dtype=np.float64)
    trans_errors: list[float] = []
    rot_errors: list[float] = []
    for i, stamp in enumerate(stamps):
        target = stamp + delta_sec
        j = int(np.argmin(np.abs(stamps - target)))
        if j <= i:
            continue
        if abs(float(stamps[j] - target)) > tolerance_sec:
            continue
        est_rel = invert_se3(estimated[i]) @ estimated[j]
        gt_rel = invert_se3(ground_truth[i]) @ ground_truth[j]
        error = invert_se3(gt_rel) @ est_rel
        trans_errors.append(float(np.linalg.norm(error[:3, 3])))
        rot_errors.append(rotation_angle_deg(error[:3, :3]))
    if not trans_errors:
        return {
            "trans_rmse_m": float("nan"),
            "rot_rmse_deg": float("nan"),
            "pairs": 0,
        }
    trans = np.asarray(trans_errors)
    rot = np.asarray(rot_errors)
    return {
        "trans_rmse_m": float(np.sqrt(np.mean(trans**2))),
        "rot_rmse_deg": float(np.sqrt(np.mean(rot**2))),
        "trans_mean_m": float(np.mean(trans)),
        "rot_mean_deg": float(np.mean(rot)),
        "pairs": int(trans.size),
    }


def pair_trajectories(
    est_timestamps: np.ndarray,
    est_poses: list[np.ndarray],
    gt_timestamps: np.ndarray,
    gt_poses: list[np.ndarray],
    max_difference: float,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    matches = associate_indices(est_timestamps, gt_timestamps, max_difference)
    stamps = np.asarray([est_timestamps[i] for i, _j in matches], dtype=np.float64)
    estimated = [est_poses[i] for i, _j in matches]
    truth = [gt_poses[j] for _i, j in matches]
    return stamps, estimated, truth


def evaluate_trajectory(
    est_timestamps: np.ndarray,
    est_poses: list[np.ndarray],
    gt_timestamps: np.ndarray,
    gt_poses: list[np.ndarray],
    max_difference: float,
    rpe_delta_sec: float,
    rpe_tolerance_sec: float,
    with_scale: bool,
) -> dict:
    stamps, estimated, truth = pair_trajectories(
        est_timestamps, est_poses, gt_timestamps, gt_poses, max_difference
    )
    if len(estimated) < 3:
        raise ValueError(f"only {len(estimated)} poses associated with ground truth")
    ate = absolute_trajectory_error(estimated, truth, with_scale=with_scale)
    rpe = relative_pose_error(estimated, truth, stamps, rpe_delta_sec, rpe_tolerance_sec)
    aligned_poses = []
    scale = float(ate["scale"])
    rotation = ate["rotation"]
    translation = ate["translation"]
    for pose in estimated:
        aligned_translation = scale * (rotation @ pose[:3, 3]) + translation
        aligned_rotation = rotation @ pose[:3, :3]
        aligned_poses.append(make_se3(aligned_rotation, aligned_translation))
    est_translations = _translations(estimated)
    sim3_scale, _, _ = umeyama(est_translations, _translations(truth), with_scale=True)
    return {
        "pairs": len(estimated),
        "timestamps": stamps,
        "ate_rmse_m": ate["rmse_m"],
        "ate_mean_m": ate["mean_m"],
        "ate_median_m": ate["median_m"],
        "ate_max_m": ate["max_m"],
        "alignment_scale": ate["scale"],
        "sim3_scale": float(sim3_scale),
        "rpe_trans_rmse_m": rpe["trans_rmse_m"],
        "rpe_rot_rmse_deg": rpe["rot_rmse_deg"],
        "rpe_pairs": rpe["pairs"],
        "aligned_translations": ate["aligned"],
        "gt_translations": _translations(truth),
        "aligned_poses": aligned_poses,
    }
