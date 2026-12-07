import numpy as np
from scipy.spatial.transform import Rotation

from scene_pose3d.geometry import invert_se3, make_se3, se3_interp
from scene_pose3d.odometry.pose_graph import Edge, optimize_poses, propagate_keyframe_poses


def test_pose_graph_removes_a_perturbation_when_edges_are_exact():
    poses = [np.eye(4)]
    current = np.eye(4)
    for _ in range(4):
        step = make_se3(Rotation.from_rotvec([0.0, 0.05, 0.0]).as_matrix(), np.array([0.2, 0.0, 0.0]))
        current = current @ step
        poses.append(current.copy())
    edges = []
    for index in range(4):
        measured = invert_se3(poses[index]) @ poses[index + 1]
        edges.append(Edge(index, index + 1, measured, weight=1.0))
    initial = [pose.copy() for pose in poses]
    initial[3] = make_se3(
        Rotation.from_rotvec([0.2, 0.0, 0.0]).as_matrix() @ initial[3][:3, :3],
        initial[3][:3, 3] + np.array([0.3, -0.2, 0.1]),
    )
    optimized = optimize_poses(initial, edges)
    for estimate, truth in zip(optimized, poses):
        assert np.allclose(estimate[:3, 3], truth[:3, 3], atol=1e-4)
        assert np.allclose(estimate[:3, :3], truth[:3, :3], atol=1e-4)


def test_propagate_matches_keyframes_exactly():
    frame_poses = [make_se3(np.eye(3), np.array([0.1 * i, 0.0, 0.0])) for i in range(5)]
    ids = [0, 2, 4]
    optimized = [
        frame_poses[0],
        make_se3(np.eye(3), np.array([0.25, 0.0, 0.0])),
        make_se3(np.eye(3), np.array([0.55, 0.0, 0.0])),
    ]
    updated = propagate_keyframe_poses(frame_poses, ids, optimized)
    assert np.allclose(updated[0], optimized[0])
    assert np.allclose(updated[2], optimized[1])
    assert np.allclose(updated[4], optimized[2])
    assert np.allclose(updated[1][:3, 3], se3_interp(updated[0], updated[2], 0.5)[:3, 3])
