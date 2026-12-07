import numpy as np
from scipy.spatial.transform import Rotation

from scene_pose3d.eval.metrics import (
    absolute_trajectory_error,
    associate_indices,
    relative_pose_error,
    umeyama,
)
from scene_pose3d.geometry import make_se3


def test_associate_prefers_closer_timestamp_and_respects_gate():
    matches = associate_indices(
        np.array([0.0, 1.0, 2.0]),
        np.array([0.01, 1.5, 2.01]),
        max_difference=0.05,
    )
    assert matches == [(0, 0), (2, 2)]

    single = associate_indices(np.array([0.0]), np.array([0.03, 0.01]), max_difference=0.05)
    assert single == [(0, 1)]


def test_umeyama_recovers_rigid_motion():
    rng = np.random.default_rng(0)
    source = rng.normal(size=(40, 3))
    rotation = Rotation.from_rotvec([0.2, -0.1, 0.3]).as_matrix()
    translation = np.array([1.0, -2.0, 0.5])
    destination = (rotation @ source.T).T + translation
    scale, estimated_r, estimated_t = umeyama(source, destination, with_scale=False)
    assert abs(scale - 1.0) < 1e-8
    assert np.allclose(estimated_r, rotation, atol=1e-6)
    assert np.allclose(estimated_t, translation, atol=1e-6)
    assert np.linalg.det(estimated_r) > 0


def test_umeyama_recovers_scale():
    rng = np.random.default_rng(1)
    source = rng.normal(size=(30, 3))
    rotation = Rotation.from_rotvec([-0.4, 0.2, 0.1]).as_matrix()
    translation = np.array([0.3, 0.1, -0.7])
    destination = 2.5 * (rotation @ source.T).T + translation
    scale, estimated_r, estimated_t = umeyama(source, destination, with_scale=True)
    assert abs(scale - 2.5) < 1e-6
    assert np.allclose(estimated_r, rotation, atol=1e-6)
    assert np.allclose(estimated_t, translation, atol=1e-6)


def test_ate_is_zero_for_a_rigid_offset():
    truth = [make_se3(np.eye(3), np.array([float(i), 0.0, 0.0])) for i in range(8)]
    rotation = Rotation.from_rotvec([0.0, 0.0, 0.4]).as_matrix()
    offset = np.array([0.2, -0.3, 0.5])
    estimate = [make_se3(rotation, rotation @ pose[:3, 3] + offset) for pose in truth]
    result = absolute_trajectory_error(estimate, truth, with_scale=False)
    assert result["rmse_m"] < 1e-8


def test_rpe_known_translation_and_rotation():
    timestamps = np.array([0.0, 1.0])
    truth = [np.eye(4), make_se3(np.eye(3), np.array([1.0, 0.0, 0.0]))]
    estimate = [np.eye(4), make_se3(np.eye(3), np.array([1.2, 0.0, 0.0]))]
    error = relative_pose_error(estimate, truth, timestamps, delta_sec=1.0, tolerance_sec=0.02)
    assert error["pairs"] == 1
    assert abs(error["trans_rmse_m"] - 0.2) < 1e-8
    assert error["rot_rmse_deg"] < 1e-6

    quarter = Rotation.from_rotvec([0.0, 0.0, np.pi / 2]).as_matrix()
    spun = [np.eye(4), make_se3(quarter, np.array([1.0, 0.0, 0.0]))]
    rotated = relative_pose_error(spun, truth, timestamps, delta_sec=1.0, tolerance_sec=0.02)
    assert abs(rotated["rot_rmse_deg"] - 90.0) < 1e-6


def test_rpe_ignores_a_shared_world_frame():
    timestamps = np.array([0.0, 0.5, 1.0, 1.5])
    truth = [make_se3(np.eye(3), np.array([0.1 * i, 0.0, 0.0])) for i in range(4)]
    rotation = Rotation.from_rotvec([0.2, -0.1, 0.3]).as_matrix()
    offset = np.array([-1.0, 2.0, 0.4])
    estimate = [make_se3(rotation @ pose[:3, :3], rotation @ pose[:3, 3] + offset) for pose in truth]
    error = relative_pose_error(estimate, truth, timestamps, delta_sec=1.0, tolerance_sec=0.02)
    assert error["trans_rmse_m"] < 1e-8
    assert error["rot_rmse_deg"] < 1e-6
