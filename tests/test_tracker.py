import numpy as np

from scene_pose3d.pose.track import PersonTracker
from scene_pose3d.pose.types import Person2D


def _person(x: float, y: float) -> Person2D:
    keypoints = np.zeros((33, 2), dtype=np.float64)
    keypoints[:, 0] = x
    keypoints[:, 1] = y
    keypoints[11] = [x - 20, y - 20]
    keypoints[12] = [x + 20, y - 20]
    keypoints[23] = [x - 15, y + 30]
    keypoints[24] = [x + 15, y + 30]
    return Person2D(keypoints=keypoints, visibility=np.ones(33))


def _joints(x: float) -> np.ndarray:
    joints = np.zeros((33, 3), dtype=np.float64)
    joints[:, 0] = x
    joints[:, 2] = 2.0
    return joints


def test_tracker_keeps_ids_and_smooths():
    tracker = PersonTracker(smooth_alpha=0.5, max_jump_m=0.4)
    first = tracker.update([_person(40, 80), _person(200, 90)], [_joints(0.0), _joints(1.0)])
    assert [person.track_id for person in first] == [1, 2]
    second = tracker.update([_person(42, 82), _person(198, 88)], [_joints(0.2), _joints(1.2)])
    ids = {person.track_id: person for person in second}
    assert set(ids) == {1, 2}
    # alpha 0.5 blends 0 and 0.2 into 0.1 for track 1
    assert abs(float(ids[1].joints_world[0, 0]) - 0.1) < 1e-6
    assert abs(float(ids[2].joints_world[0, 0]) - 1.1) < 1e-6


def test_tracker_rejects_a_teleport():
    tracker = PersonTracker(smooth_alpha=1.0, max_jump_m=0.3)
    tracker.update([_person(40, 80)], [_joints(0.0)])
    updated = tracker.update([_person(44, 82)], [_joints(5.0)])
    assert len(updated) == 1
    assert abs(float(updated[0].joints_world[0, 0]) - 0.0) < 1e-6
