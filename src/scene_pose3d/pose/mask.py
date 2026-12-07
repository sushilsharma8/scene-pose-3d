"""Invalidate depth on the detected body so it is not fused as static geometry."""

from __future__ import annotations

import cv2
import numpy as np

from scene_pose3d.pose.skeleton import BODY_EDGES
from scene_pose3d.pose.types import Person2D


def person_depth_mask(
    shape: tuple[int, int],
    people: list[Person2D],
    thickness: int = 32,
    visibility_min: float = 0.5,
) -> np.ndarray:
    height, width = shape
    mask = np.zeros((height, width), np.uint8)
    for person in people:
        for start, end in BODY_EDGES:
            if person.visibility[start] < visibility_min or person.visibility[end] < visibility_min:
                continue
            p0 = tuple(np.round(person.keypoints[start]).astype(int))
            p1 = tuple(np.round(person.keypoints[end]).astype(int))
            cv2.line(mask, p0, p1, 1, thickness=thickness, lineType=cv2.LINE_8)
        if person.visibility[0] >= visibility_min:
            nose = tuple(np.round(person.keypoints[0]).astype(int))
            cv2.circle(mask, nose, max(8, thickness // 2), 1, thickness=-1)
    if mask.any():
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        mask = cv2.dilate(mask, kernel)
    return mask.astype(bool)
