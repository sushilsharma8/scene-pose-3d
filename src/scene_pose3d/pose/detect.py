"""MediaPipe Pose Landmarker wrapper (CPU, up to a few people per frame)."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

from scene_pose3d.pose.skeleton import JOINT_COUNT
from scene_pose3d.pose.types import Person2D

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)


def default_model_path() -> Path:
    return Path("models") / "pose_landmarker_lite.task"


def ensure_pose_model(path: Path | None = None) -> Path:
    target = Path(path) if path is not None else default_model_path()
    if target.is_file() and target.stat().st_size > 1_000_000:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MODEL_URL, target)
    return target


class PoseDetector:
    def __init__(self, model_path: Path | None = None, num_poses: int = 2) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import vision

        resolved = ensure_pose_model(model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(resolved)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=num_poses,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._mp = mp
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._last_ms = -1

    def close(self) -> None:
        self._landmarker.close()

    def detect(self, rgb: np.ndarray, timestamp: float) -> list[Person2D]:
        image = np.ascontiguousarray(rgb)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=image)
        timestamp_ms = int(round(timestamp * 1000.0))
        if timestamp_ms <= self._last_ms:
            timestamp_ms = self._last_ms + 1
        self._last_ms = timestamp_ms
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        people: list[Person2D] = []
        height, width = image.shape[:2]
        for pose_landmarks in result.pose_landmarks or []:
            keypoints = np.zeros((JOINT_COUNT, 2), dtype=np.float64)
            visibility = np.zeros(JOINT_COUNT, dtype=np.float64)
            for index, landmark in enumerate(pose_landmarks[:JOINT_COUNT]):
                keypoints[index, 0] = float(landmark.x) * width
                keypoints[index, 1] = float(landmark.y) * height
                vis = getattr(landmark, "visibility", None)
                if vis is None:
                    vis = getattr(landmark, "presence", 0.0)
                visibility[index] = float(vis)
            person = Person2D(keypoints=keypoints, visibility=visibility, score=float(np.mean(visibility[[11, 12, 23, 24]])))
            if _plausible_person(person):
                people.append(person)
        return people


def _plausible_person(person: Person2D) -> bool:
    """Drop desk-clutter false positives that lack a real lower body.

    On TUM fr1/xyz the lite model sometimes fires on furniture with a high
    torso score and almost no knees or ankles. A walking person in fr3 has a
    tall box and at least one visible leg.
    """
    visibility = person.visibility
    if float(np.min(visibility[[11, 12, 23, 24]])) < 0.5:
        return False
    if max(float(visibility[25]), float(visibility[26])) < 0.6:
        return False
    if max(float(visibility[27]), float(visibility[28])) < 0.45:
        return False
    bbox = person.bbox()
    if bbox is None:
        return False
    height = float(bbox[3] - bbox[1])
    width = float(bbox[2] - bbox[0])
    if height < 200.0 or width < 40.0 or height < width * 1.3:
        return False
    return True
