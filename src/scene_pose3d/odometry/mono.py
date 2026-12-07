"""ORB visual odometry.

The first baseline comes from the essential matrix and is forced to unit length,
so the whole map is up to one global scale. Later frames are localized with
PnP against triangulated map points, which keeps that scale consistent.
Per-frame scale is still not metric: a similarity alignment is required before
comparing the trajectory to a metric ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from scene_pose3d.geometry import Camera, as_se3, invert_se3, make_se3, rotation_angle_deg


def _match_ratio(matcher, des_a: np.ndarray, des_b: np.ndarray, ratio: float = 0.75):
    if des_a is None or des_b is None or len(des_a) < 2 or len(des_b) < 2:
        return []
    pairs = matcher.knnMatch(des_a, des_b, k=2)
    good = []
    for item in pairs:
        if len(item) < 2:
            continue
        best, second = item
        if best.distance < ratio * second.distance:
            good.append((best.queryIdx, best.trainIdx))
    return good


def _undistort(pixels: np.ndarray, camera: Camera) -> np.ndarray:
    pts = np.asarray(pixels, dtype=np.float64).reshape(-1, 1, 2)
    und = cv2.undistortPoints(pts, camera.matrix(), camera.dist_coeffs(), P=camera.matrix())
    return und.reshape(-1, 2)


@dataclass
class MonoResult:
    poses: list[np.ndarray]
    map_points: np.ndarray
    failures: int
    initialized: bool
    init_frame: int


@dataclass
class MonoVO:
    camera: Camera
    nfeatures: int = 2500
    min_parallax_px: float = 8.0
    min_init_matches: int = 80
    min_pnp_inliers: int = 40
    max_map_points: int = 2500
    _orb: cv2.ORB = field(init=False)
    _matcher: cv2.BFMatcher = field(init=False)

    def __post_init__(self) -> None:
        self._orb = cv2.ORB_create(self.nfeatures)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.T_wc = np.eye(4)
        self.initialized = False
        self.failures = 0
        self.init_frame = -1
        self.history: list[np.ndarray] = []
        self.map_xyz: list[np.ndarray] = []
        self.map_des: list[np.ndarray] = []
        self.anchor_kp = None
        self.anchor_des = None
        self.anchor_T = np.eye(4)

    def track(self, bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = self._orb.detectAndCompute(gray, None)
        if descriptors is None or keypoints is None or len(keypoints) < 30:
            self.failures += 1
            self._record()
            return self.T_wc.copy()

        if self.anchor_des is None:
            self._set_anchor(keypoints, descriptors)
            self._record()
            return self.T_wc.copy()

        if not self.initialized:
            if not self._try_initialize(keypoints, descriptors):
                matches = _match_ratio(self._matcher, self.anchor_des, descriptors)
                parallax = self._parallax(self.anchor_kp, keypoints, matches)
                if len(matches) < 40 and parallax < 3.0:
                    self._set_anchor(keypoints, descriptors)
            self._record()
            return self.T_wc.copy()

        if self._localize(keypoints, descriptors):
            self._extend_map(keypoints, descriptors)
        else:
            self._constant_velocity()
            self.failures += 1
        self._record()
        return self.T_wc.copy()

    def result(self) -> MonoResult:
        points = np.zeros((0, 3), dtype=np.float64) if not self.map_xyz else np.stack(self.map_xyz)
        return MonoResult(
            poses=self.history,
            map_points=points,
            failures=self.failures,
            initialized=self.initialized,
            init_frame=self.init_frame,
        )

    def _set_anchor(self, keypoints, descriptors) -> None:
        self.anchor_kp = keypoints
        self.anchor_des = descriptors
        self.anchor_T = self.T_wc.copy()

    def _record(self) -> None:
        self.history.append(self.T_wc.copy())

    def _parallax(self, kp_a, kp_b, matches) -> float:
        if len(matches) < 10:
            return 0.0
        pts_a = np.float32([kp_a[i].pt for i, _j in matches])
        pts_b = np.float32([kp_b[j].pt for _i, j in matches])
        return float(np.median(np.linalg.norm(pts_b - pts_a, axis=1)))

    def _try_initialize(self, keypoints, descriptors) -> bool:
        matches = _match_ratio(self._matcher, self.anchor_des, descriptors)
        if len(matches) < self.min_init_matches:
            return False
        if self._parallax(self.anchor_kp, keypoints, matches) < self.min_parallax_px:
            return False
        pts1 = _undistort(np.float64([self.anchor_kp[i].pt for i, _j in matches]), self.camera)
        pts2 = _undistort(np.float64([keypoints[j].pt for _i, j in matches]), self.camera)
        essential, _mask = cv2.findEssentialMat(
            pts1, pts2, self.camera.matrix(), method=cv2.RANSAC, prob=0.999, threshold=1.0
        )
        if essential is None:
            return False
        inliers, rotation, translation, pose_mask = cv2.recoverPose(
            essential, pts1, pts2, self.camera.matrix()
        )
        if inliers < self.min_init_matches // 2:
            return False
        # OpenCV: p_current = R @ p_anchor + t, with ||t|| = 1.
        current_from_anchor = make_se3(rotation, translation.ravel())
        self.T_wc = as_se3(invert_se3(current_from_anchor))
        self._triangulate_matches(
            self.anchor_kp,
            self.anchor_des,
            self.anchor_T,
            keypoints,
            descriptors,
            self.T_wc,
            matches,
            pose_mask.ravel().astype(bool) if pose_mask is not None else None,
        )
        self.initialized = True
        self.init_frame = len(self.history)
        self._set_anchor(keypoints, descriptors)
        return True

    def _localize(self, keypoints, descriptors) -> bool:
        if len(self.map_xyz) < self.min_pnp_inliers:
            return False
        map_des = np.stack(self.map_des)
        matches = _match_ratio(self._matcher, descriptors, map_des)
        if len(matches) < self.min_pnp_inliers:
            return False
        image_pts = _undistort(np.float64([keypoints[i].pt for i, _j in matches]), self.camera)
        object_pts = np.float64([self.map_xyz[j] for _i, j in matches])
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            object_pts,
            image_pts,
            self.camera.matrix(),
            None,
            iterationsCount=100,
            reprojectionError=3.0,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok or inliers is None or len(inliers) < self.min_pnp_inliers:
            return False
        rotation, _ = cv2.Rodrigues(rvec)
        camera_from_world = make_se3(rotation, tvec.ravel())
        self.T_wc = as_se3(invert_se3(camera_from_world))
        return True

    def _constant_velocity(self) -> None:
        if len(self.history) < 2:
            return
        previous = self.history[-1]
        older = self.history[-2]
        self.T_wc = as_se3(previous @ invert_se3(older) @ previous)

    def _extend_map(self, keypoints, descriptors) -> None:
        relative = invert_se3(self.anchor_T) @ self.T_wc
        baseline = float(np.linalg.norm(relative[:3, 3]))
        turned = rotation_angle_deg(relative[:3, :3])
        if baseline < 0.12 and turned < 4.0:
            return
        matches = _match_ratio(self._matcher, self.anchor_des, descriptors)
        if len(matches) < 30:
            self._set_anchor(keypoints, descriptors)
            return
        self._triangulate_matches(
            self.anchor_kp,
            self.anchor_des,
            self.anchor_T,
            keypoints,
            descriptors,
            self.T_wc,
            matches,
            None,
        )
        self._set_anchor(keypoints, descriptors)
        self._cull_map()

    def _triangulate_matches(
        self,
        kp_a,
        des_a,
        pose_a,
        kp_b,
        des_b,
        pose_b,
        matches,
        inlier_mask,
    ) -> None:
        if len(matches) < 10:
            return
        pts_a = _undistort(np.float64([kp_a[i].pt for i, _j in matches]), self.camera)
        pts_b = _undistort(np.float64([kp_b[j].pt for _i, j in matches]), self.camera)
        projection_a = self.camera.matrix() @ invert_se3(pose_a)[:3, :]
        projection_b = self.camera.matrix() @ invert_se3(pose_b)[:3, :]
        hom = cv2.triangulatePoints(projection_a, projection_b, pts_a.T, pts_b.T)
        xyz = (hom[:3] / hom[3]).T
        world_to_a = invert_se3(pose_a)
        world_to_b = invert_se3(pose_b)
        existing = np.stack(self.map_xyz) if self.map_xyz else None
        for index, point in enumerate(xyz):
            if inlier_mask is not None and not inlier_mask[index]:
                continue
            if not np.isfinite(point).all():
                continue
            z_a = float((world_to_a @ np.append(point, 1.0))[2])
            z_b = float((world_to_b @ np.append(point, 1.0))[2])
            if z_a < 0.05 or z_b < 0.05 or z_b > 40.0:
                continue
            if existing is not None and existing.shape[0] > 0:
                if float(np.min(np.linalg.norm(existing - point, axis=1))) < 0.02:
                    continue
            _i, j = matches[index]
            self.map_xyz.append(point.astype(np.float64))
            self.map_des.append(des_b[j])
            if existing is None:
                existing = point.reshape(1, 3)
            else:
                existing = np.vstack([existing, point])

    def _cull_map(self) -> None:
        if len(self.map_xyz) <= self.max_map_points:
            return
        center = self.T_wc[:3, 3]
        points = np.stack(self.map_xyz)
        order = np.argsort(np.linalg.norm(points - center, axis=1))[: self.max_map_points]
        self.map_xyz = [self.map_xyz[int(i)] for i in order]
        self.map_des = [self.map_des[int(i)] for i in order]
