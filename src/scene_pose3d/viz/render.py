"""Render a short GIF of the colored scene with 3D skeletons overlaid."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from scene_pose3d.geometry import Camera, transform_points
from scene_pose3d.pose.skeleton import BODY_EDGES
from scene_pose3d.pose.types import TrackedPerson

_TRACK_COLORS = ("#ffb703", "#8ac926", "#ff6b6b", "#c77dff")


def _draw_2d(rgb: np.ndarray, people: list[TrackedPerson]) -> np.ndarray:
    canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for person in people:
        color = _TRACK_COLORS[(person.track_id - 1) % len(_TRACK_COLORS)]
        bgr = tuple(int(color[i : i + 2], 16) for i in (5, 3, 1))
        vis = person.visibility
        pts = person.keypoints
        for start, end in BODY_EDGES:
            if vis[start] < 0.5 or vis[end] < 0.5:
                continue
            p0 = tuple(np.round(pts[start]).astype(int))
            p1 = tuple(np.round(pts[end]).astype(int))
            cv2.line(canvas, p0, p1, bgr, 2, lineType=cv2.LINE_AA)
        for index in range(len(pts)):
            if vis[index] < 0.5:
                continue
            center = tuple(np.round(pts[index]).astype(int))
            cv2.circle(canvas, center, 2, bgr, -1, lineType=cv2.LINE_AA)
        if vis[0] >= 0.5:
            origin = tuple(np.round(pts[0]).astype(int))
            cv2.putText(
                canvas,
                f"id {person.track_id}",
                (origin[0] + 6, max(16, origin[1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                bgr,
                1,
                cv2.LINE_AA,
            )
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def _frustum(camera: Camera, pose_wc: np.ndarray, depth: float = 0.15) -> np.ndarray:
    corners = []
    for u, v in ((0, 0), (camera.width, 0), (camera.width, camera.height), (0, camera.height)):
        x = (u - camera.cx) * depth / camera.fx
        y = (v - camera.cy) * depth / camera.fy
        corners.append([x, y, depth])
    corners = transform_points(pose_wc, np.asarray(corners))
    center = pose_wc[:3, 3]
    return np.vstack([center.reshape(1, 3), corners])


def _subsample(points: np.ndarray, colors: np.ndarray, limit: int, seed: int = 0):
    if len(points) <= limit:
        return points, colors
    rng = np.random.default_rng(seed)
    choice = rng.choice(len(points), size=limit, replace=False)
    return points[choice], colors[choice]


def _panel_3d(
    points: np.ndarray,
    colors: np.ndarray,
    people: list[TrackedPerson],
    trajectory: np.ndarray,
    frustum: np.ndarray,
    limits: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    fig = plt.figure(figsize=(4.6, 4.6), dpi=100)
    fig.patch.set_facecolor("#14161c")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#14161c")
    if len(points):
        ax.scatter(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            c=np.clip(colors, 0.0, 1.0),
            s=1.6,
            linewidths=0,
            depthshade=False,
        )
    if len(trajectory):
        ax.plot(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2], color="#4cc9f0", linewidth=1.1)
    if len(frustum):
        center = frustum[0]
        for corner in frustum[1:]:
            ax.plot(
                [center[0], corner[0]],
                [center[1], corner[1]],
                [center[2], corner[2]],
                color="#90e0ef",
                linewidth=0.8,
            )
        loop = np.vstack([frustum[1:], frustum[1]])
        ax.plot(loop[:, 0], loop[:, 1], loop[:, 2], color="#90e0ef", linewidth=0.8)
    for person in people:
        color = _TRACK_COLORS[(person.track_id - 1) % len(_TRACK_COLORS)]
        joints = person.joints_world
        for start, end in BODY_EDGES:
            a = joints[start]
            b = joints[end]
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                continue
            if float(np.linalg.norm(a - b)) > 1.05:
                continue
            ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], color=color, linewidth=2.0)
        finite = joints[np.isfinite(joints).all(axis=1)]
        if len(finite):
            ax.scatter(finite[:, 0], finite[:, 1], finite[:, 2], c=color, s=7, depthshade=False)
    lo, hi = limits
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=24, azim=-108)
    ax.set_xlabel("x", color="#dddddd", fontsize=8)
    ax.set_ylabel("y", color="#dddddd", fontsize=8)
    ax.set_zlabel("z", color="#dddddd", fontsize=8)
    ax.tick_params(colors="#bbbbbb", labelsize=7, pad=0)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((0.08, 0.09, 0.11, 1.0))
        axis.pane.set_edgecolor((1, 1, 1, 0.12))
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.02, top=0.98)
    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    buffer = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(height, width, 4)
    image = buffer[:, :, :3].copy()
    plt.close(fig)
    return image


def _limits(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(points) == 0:
        center = np.zeros(3)
        half = np.ones(3)
        return center - half, center + half
    lo = np.percentile(points, 2, axis=0)
    hi = np.percentile(points, 98, axis=0)
    center = 0.5 * (lo + hi)
    half = max(float(np.max(hi - lo)) * 0.55, 0.4)
    return center - half, center + half


def render_gif(
    path: Path,
    rgbs: list[np.ndarray],
    people_per_frame: list[list[TrackedPerson]],
    poses: list[np.ndarray],
    camera: Camera,
    points: np.ndarray,
    colors: np.ndarray,
    title: str,
    fps: int = 10,
) -> Path | None:
    """Write a GIF and, when ffmpeg is available, an MP4 next to it. Returns the GIF path."""
    if not rgbs:
        return None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    points, colors = _subsample(points, colors, limit=12000)
    limits = _limits(points)
    centers = np.asarray([pose[:3, 3] for pose in poses], dtype=np.float64)
    frames = []
    for rgb, people, pose, center_index in zip(
        rgbs,
        people_per_frame,
        poses,
        range(len(poses)),
    ):
        left = _draw_2d(rgb, people)
        right = _panel_3d(points, colors, people, centers[: center_index + 1], _frustum(camera, pose), limits)
        left = cv2.resize(left, (right.shape[1], right.shape[0]), interpolation=cv2.INTER_AREA)
        body = np.concatenate([left, right], axis=1)
        header = np.full((34, body.shape[1], 3), 20, np.uint8)
        cv2.putText(header, title, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        caption = "left: 2D pose    right: TSDF cloud + tracked 3D skeleton"
        cv2.putText(
            header,
            caption,
            (body.shape[1] - 470, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (170, 170, 170),
            1,
            cv2.LINE_AA,
        )
        frames.append(np.concatenate([header, body], axis=0))

    images = [Image.fromarray(frame) for frame in frames]
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=int(round(1000 / fps)),
        loop=0,
        optimize=True,
    )
    mp4_path = path.with_suffix(".mp4")
    try:
        import imageio.v2 as imageio

        imageio.mimsave(mp4_path, frames, fps=fps, codec="libx264", quality=8, macro_block_size=1)
    except Exception:
        mp4_path = None
    return path
