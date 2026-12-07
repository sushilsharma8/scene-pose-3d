"""IoU tracking plus per-joint exponential smoothing in the world frame."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from scene_pose3d.pose.skeleton import JOINT_COUNT
from scene_pose3d.pose.types import Person2D, TrackedPerson


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


@dataclass
class _Track:
    track_id: int
    bbox: np.ndarray
    joints: np.ndarray
    keypoints: np.ndarray
    visibility: np.ndarray
    missed: int = 0


class PersonTracker:
    def __init__(
        self,
        smooth_alpha: float = 0.5,
        max_jump_m: float = 0.40,
        max_missed: int = 8,
        min_iou: float = 0.1,
    ) -> None:
        self.smooth_alpha = smooth_alpha
        self.max_jump_m = max_jump_m
        self.max_missed = max_missed
        self.min_iou = min_iou
        self._tracks: list[_Track] = []
        self._next_id = 1

    def update(
        self,
        people: list[Person2D],
        joints_world: list[np.ndarray],
    ) -> list[TrackedPerson]:
        detections: list[tuple[Person2D, np.ndarray, np.ndarray]] = []
        for person, joints in zip(people, joints_world):
            bbox = person.bbox()
            if bbox is None:
                continue
            detections.append((person, bbox, joints))

        pairs = self._match(detections)
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        for track_index, det_index in pairs:
            matched_tracks.add(track_index)
            matched_dets.add(det_index)
            person, bbox, joints = detections[det_index]
            track = self._tracks[track_index]
            track.bbox = bbox
            track.keypoints = person.keypoints.copy()
            track.visibility = person.visibility.copy()
            track.missed = 0
            track.joints = self._smooth(track.joints, joints)

        existing = len(self._tracks)
        for det_index, (person, bbox, joints) in enumerate(detections):
            if det_index in matched_dets:
                continue
            self._tracks.append(
                _Track(
                    track_id=self._next_id,
                    bbox=bbox,
                    joints=joints.copy(),
                    keypoints=person.keypoints.copy(),
                    visibility=person.visibility.copy(),
                    missed=0,
                )
            )
            self._next_id += 1

        for track_index in range(existing):
            if track_index not in matched_tracks:
                self._tracks[track_index].missed += 1

        self._tracks = [track for track in self._tracks if track.missed <= self.max_missed]
        visible = []
        for track in self._tracks:
            if track.missed > 0:
                continue
            visible.append(
                TrackedPerson(
                    track_id=track.track_id,
                    joints_world=track.joints.copy(),
                    keypoints=track.keypoints.copy(),
                    visibility=track.visibility.copy(),
                )
            )
        return visible

    def _match(self, detections) -> list[tuple[int, int]]:
        if not self._tracks or not detections:
            return []
        cost = np.ones((len(self._tracks), len(detections)), dtype=np.float64)
        for i, track in enumerate(self._tracks):
            for j, (_person, bbox, _joints) in enumerate(detections):
                overlap = _iou(track.bbox, bbox)
                if overlap >= self.min_iou:
                    cost[i, j] = 1.0 - overlap
        rows, cols = linear_sum_assignment(cost)
        return [(int(r), int(c)) for r, c in zip(rows, cols) if cost[r, c] < 1.0]

    def _smooth(self, previous: np.ndarray, current: np.ndarray) -> np.ndarray:
        blended = previous.copy()
        alpha = self.smooth_alpha
        for index in range(JOINT_COUNT):
            new = current[index]
            old = previous[index]
            if not np.isfinite(new).all():
                continue
            if np.isfinite(old).all() and float(np.linalg.norm(new - old)) > self.max_jump_m:
                continue
            if np.isfinite(old).all():
                blended[index] = alpha * new + (1.0 - alpha) * old
            else:
                blended[index] = new
        return blended
