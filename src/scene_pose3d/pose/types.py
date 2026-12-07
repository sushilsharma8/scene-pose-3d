"""Pose containers shared by detection, lifting, and tracking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Person2D:
    keypoints: np.ndarray  # (33, 2) pixels
    visibility: np.ndarray  # (33,)
    score: float = 1.0

    def bbox(self, visibility_min: float = 0.5, pad: float = 8.0) -> np.ndarray | None:
        visible = self.visibility >= visibility_min
        if int(visible.sum()) < 4:
            return None
        pts = self.keypoints[visible]
        x1, y1 = pts.min(axis=0) - pad
        x2, y2 = pts.max(axis=0) + pad
        return np.array([x1, y1, x2, y2], dtype=np.float64)


@dataclass
class TrackedPerson:
    track_id: int
    joints_world: np.ndarray  # (33, 3), NaN where unknown
    keypoints: np.ndarray
    visibility: np.ndarray
