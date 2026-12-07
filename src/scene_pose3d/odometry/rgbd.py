"""Frame-to-frame RGB-D odometry using Open3D's hybrid photometric/geometric term.

Pose convention: ``T_wc`` maps camera coordinates into the world. Open3D returns
``T_odom`` such that ``p_previous = T_odom @ p_current``, so

    T_wc_current = T_wc_previous @ T_odom.
"""

from __future__ import annotations

import numpy as np

from scene_pose3d.geometry import Camera, as_se3, invert_se3, rotation_angle_deg


def _open3d():
    import open3d as o3d

    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    return o3d


def make_intrinsic(camera: Camera):
    o3d = _open3d()
    return o3d.camera.PinholeCameraIntrinsic(
        camera.width, camera.height, camera.fx, camera.fy, camera.cx, camera.cy
    )


def make_rgbd(rgb: np.ndarray, depth_u16: np.ndarray, depth_factor: float, depth_trunc: float, intensity: bool):
    o3d = _open3d()
    color = o3d.geometry.Image(np.ascontiguousarray(rgb))
    depth = o3d.geometry.Image(np.ascontiguousarray(depth_u16))
    return o3d.geometry.RGBDImage.create_from_color_and_depth(
        color,
        depth,
        depth_scale=float(depth_factor),
        depth_trunc=float(depth_trunc),
        convert_rgb_to_intensity=intensity,
    )


def _odometry_option(min_depth: float, max_depth: float):
    o3d = _open3d()
    option = o3d.pipelines.odometry.OdometryOption()
    option.depth_diff_max = 0.07
    option.depth_min = float(min_depth)
    option.depth_max = float(max_depth)
    return option


def _plausible(transform: np.ndarray, max_translation_m: float = 0.2, max_rotation_deg: float = 15.0) -> bool:
    if not np.isfinite(transform).all():
        return False
    if float(np.linalg.norm(transform[:3, 3])) > max_translation_m:
        return False
    if rotation_angle_deg(transform[:3, :3]) > max_rotation_deg:
        return False
    return True


def odometry_step(source_rgbd, target_rgbd, intrinsic, init: np.ndarray, min_depth: float, max_depth: float):
    """Estimate the transform that maps ``source`` points into ``target``."""
    o3d = _open3d()
    option = _odometry_option(min_depth, max_depth)
    jacobian = o3d.pipelines.odometry.RGBDOdometryJacobianFromHybridTerm()
    guesses = [init]
    if not np.allclose(init, np.eye(4)):
        guesses.append(np.eye(4))
    for guess in guesses:
        success, transform, _info = o3d.pipelines.odometry.compute_rgbd_odometry(
            source_rgbd,
            target_rgbd,
            intrinsic,
            np.asarray(guess, dtype=np.float64),
            jacobian,
            option,
        )
        transform = np.asarray(transform, dtype=np.float64)
        if success and _plausible(transform):
            return True, as_se3(transform)
    return False, as_se3(init)


def initial_motion(poses: list[np.ndarray]) -> np.ndarray:
    """Constant-velocity guess of the source-to-target odometry transform."""
    if len(poses) < 2:
        return np.eye(4)
    return as_se3(invert_se3(poses[-2]) @ poses[-1])
