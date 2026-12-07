import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from scene_pose3d.geometry import invert_se3, make_se3


def _project(camera_matrix, points):
    projected = (camera_matrix @ points.T).T
    return projected[:, :2] / projected[:, 2:3]


def test_recover_pose_is_current_from_previous():
    camera_matrix = np.array([[520.0, 0.0, 320.0], [0.0, 520.0, 240.0], [0.0, 0.0, 1.0]])
    rng = np.random.default_rng(1)
    points = np.column_stack(
        [
            rng.uniform(-0.4, 0.4, 50),
            rng.uniform(-0.3, 0.3, 50),
            rng.uniform(2.0, 5.0, 50),
        ]
    )
    rotation = Rotation.from_rotvec([0.04, -0.08, 0.02]).as_matrix()
    translation = np.array([0.15, 0.02, 0.05])
    points_current = (rotation @ points.T).T + translation
    image_prev = _project(camera_matrix, points)
    image_cur = _project(camera_matrix, points_current)
    essential, _mask = cv2.findEssentialMat(
        image_prev, image_cur, camera_matrix, method=cv2.RANSAC, prob=0.999, threshold=1.0
    )
    inliers, estimated_r, estimated_t, _pose_mask = cv2.recoverPose(
        essential, image_prev, image_cur, camera_matrix
    )
    assert inliers >= 40
    estimated_t = estimated_t.ravel()
    estimated_t = estimated_t / np.linalg.norm(estimated_t)
    translation_unit = translation / np.linalg.norm(translation)
    assert float(np.dot(estimated_t, translation_unit)) > 0.98
    assert np.linalg.norm(estimated_r @ rotation.T - np.eye(3)) < 1e-2


def test_solvepnp_is_world_to_camera():
    camera_matrix = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    rng = np.random.default_rng(2)
    world = rng.normal(size=(30, 3)) + np.array([0.0, 0.0, 3.0])
    rotation = Rotation.from_rotvec([0.1, 0.2, -0.05]).as_matrix()
    translation = np.array([0.1, -0.2, 0.3])
    camera_points = (rotation @ world.T).T + translation
    image = _project(camera_matrix, camera_points)
    ok, rvec, tvec = cv2.solvePnP(world, image, camera_matrix, None, flags=cv2.SOLVEPNP_ITERATIVE)
    assert ok
    estimated_r, _ = cv2.Rodrigues(rvec)
    assert np.allclose(estimated_r, rotation, atol=1e-6)
    assert np.allclose(tvec.ravel(), translation, atol=1e-6)
    world_from_camera = invert_se3(make_se3(estimated_r, tvec.ravel()))
    recovered = (world_from_camera[:3, :3] @ camera_points.T).T + world_from_camera[:3, 3]
    assert np.allclose(recovered, world, atol=1e-5)
