import numpy as np

from scene_pose3d.geometry import Camera, backproject, project_points, sample_depth, se3_interp, transform_points


def test_backproject_roundtrip():
    camera = Camera(640, 480, 500.0, 480.0, 320.0, 240.0)
    points = np.array([[0.2, -0.1, 2.0], [0.0, 0.0, 1.5], [-0.4, 0.3, 3.5]])
    pixels = project_points(camera, points)
    recovered = backproject(camera, pixels, points[:, 2])
    assert np.allclose(recovered, points, atol=1e-8)


def test_sample_depth_median_ignores_holes_and_outliers():
    depth = np.zeros((9, 9), dtype=np.float32)
    depth[3:6, 3:6] = np.array(
        [
            [1.0, 0.0, 1.2],
            [1.1, 8.0, 1.0],
            [0.9, 1.1, 0.0],
        ],
        dtype=np.float32,
    )
    # The 8 m spike is outside max_depth, zeros are below min_depth.
    value = sample_depth(depth, u=4, v=4, radius=1, min_depth=0.2, max_depth=4.0)
    assert abs(value - float(np.median([1.0, 1.2, 1.1, 1.0, 0.9, 1.1]))) < 1e-6


def test_se3_interp_endpoints_and_transform():
    start = np.eye(4)
    start[:3, 3] = [0.0, 0.0, 0.0]
    end = np.eye(4)
    end[:3, 3] = [2.0, 0.0, 0.0]
    assert np.allclose(se3_interp(start, end, 0.0), start)
    assert np.allclose(se3_interp(start, end, 1.0), end)
    mid = se3_interp(start, end, 0.5)
    assert np.allclose(mid[:3, 3], [1.0, 0.0, 0.0])
    moved = transform_points(end, np.array([[1.0, 0.0, 0.0]]))
    assert np.allclose(moved, [[3.0, 0.0, 0.0]])
