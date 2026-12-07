"""Rebuild the demo GIF from a finished run directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scene_pose3d.datasets.tum import SEQUENCES
from scene_pose3d.geometry import read_tum_trajectory
from scene_pose3d.pose.types import TrackedPerson
from scene_pose3d.reconstruction.tsdf import load_cloud
from scene_pose3d.viz.render import render_gif


def rerender(
    run_dir: Path,
    gif_path: Path,
    gif_frames: int = 28,
    data_root: Path | None = None,
    title: str | None = None,
) -> Path | None:
    run_dir = Path(run_dir)
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    sequence = metrics["sequence"]
    root = Path(data_root or metrics["settings"]["data_root"])
    if metrics["dataset"] == "tum":
        root = root / SEQUENCES[sequence]["folder"]
        camera = SEQUENCES[sequence]["camera"]
    else:
        raise SystemExit("rerender currently expects a TUM run directory")
    chosen = metrics.get("visualization_trajectory", "frame_to_frame")
    pose_name = "poses_pose_graph.txt" if chosen == "pose_graph" else "poses_frame_to_frame.txt"
    _stamps, poses = read_tum_trajectory(run_dir / pose_name)
    archive = np.load(run_dir / "skeletons.npz")
    frame_index = archive["frame_index"]
    joints = archive["joints"]
    track_ids = archive["track_ids"]
    keypoints = archive["keypoints"]
    visibility = archive["visibility"]
    by_frame: dict[int, list[TrackedPerson]] = {}
    for row, index in enumerate(frame_index.tolist()):
        person_slot = 0
        by_frame.setdefault(int(index), []).append(
            TrackedPerson(
                track_id=int(track_ids[row]),
                joints_world=joints[row].astype(np.float64),
                keypoints=keypoints[index, person_slot].astype(np.float64),
                visibility=visibility[index, person_slot].astype(np.float64),
            )
        )
    frame_paths = []
    for line in (run_dir / "frames.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        _stamp, rgb_rel, _depth_rel = line.split("\t")
        frame_paths.append(root / rgb_rel)
    count = min(gif_frames, len(frame_paths))
    sample = list(dict.fromkeys(np.linspace(0, len(frame_paths) - 1, count, dtype=int).tolist()))
    rgbs = []
    people = []
    sampled_poses = []
    for index in sample:
        bgr = cv2.imread(str(frame_paths[index]), cv2.IMREAD_COLOR)
        rgbs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        people.append(by_frame.get(index, []))
        sampled_poses.append(poses[index])
    points, colors = load_cloud(run_dir / "cloud.ply")
    if title is None:
        title = f"{sequence}  {chosen.replace('_', ' ')}"
    return render_gif(gif_path, rgbs, people, sampled_poses, camera, points, colors, title)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render a demo GIF from a saved ScenePose3D run.")
    parser.add_argument("run_dir")
    parser.add_argument("gif_path")
    parser.add_argument("--gif-frames", type=int, default=28)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--title", default=None)
    args = parser.parse_args(argv)
    path = rerender(
        Path(args.run_dir),
        Path(args.gif_path),
        gif_frames=args.gif_frames,
        data_root=Path(args.data_root) if args.data_root else None,
        title=args.title,
    )
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
