"""End-to-end RGB-D and monocular runs."""

from __future__ import annotations

import json
import logging
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from scene_pose3d.datasets.tum import load_sequence
from scene_pose3d.eval.metrics import evaluate_trajectory
from scene_pose3d.geometry import (
    Camera,
    as_se3,
    invert_se3,
    rotation_angle_deg,
    write_tum_trajectory,
)
from scene_pose3d.odometry.mono import MonoVO
from scene_pose3d.odometry.pose_graph import Edge, optimize_poses, propagate_keyframe_poses, select_keyframes
from scene_pose3d.odometry.rgbd import initial_motion, make_intrinsic, make_rgbd, odometry_step
from scene_pose3d.pose.lift import lift_person
from scene_pose3d.pose.mask import person_depth_mask
from scene_pose3d.pose.track import PersonTracker
from scene_pose3d.pose.types import Person2D, TrackedPerson
from scene_pose3d.reconstruction.tsdf import TSDFFusion, load_cloud
from scene_pose3d.viz.render import render_gif
from scene_pose3d.viz.trajectory import save_trajectory_plot

logger = logging.getLogger("scene_pose3d")


@dataclass
class RunConfig:
    dataset: str = "tum"
    seq: str = "fr1_xyz"
    video: str | None = None
    data_root: str = "data/tum"
    output: str = "outputs"
    stride: int = 1
    max_frames: int = 0
    pose_graph: bool = True
    voxel: float = 0.02
    min_depth: float = 0.2
    max_depth: float = 4.0
    fusion_stride: int = 2
    mask_dynamic: bool = True
    skip_pose: bool = False
    save_gif: bool = False
    gif_frames: int = 36
    gif_path: str | None = None
    depth_onnx: str | None = None
    fx: float | None = None
    fy: float | None = None
    cx: float | None = None
    cy: float | None = None
    associate_max_diff: float = 0.02
    rpe_delta: float = 1.0
    rpe_tol: float = 0.02
    num_poses: int = 2
    loop_closures: bool = True


def hardware_info() -> dict:
    model = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {
        "cpu_model": model,
        "cpu_count": os_cpu_count(),
        "platform": platform.platform(),
        "python": platform.python_version(),
    }


def os_cpu_count() -> int | None:
    import os

    return os.cpu_count()


def library_versions() -> dict[str, str]:
    import numpy

    versions = {"numpy": numpy.__version__, "cv2": cv2.__version__}
    for module_name in ("open3d", "mediapipe", "onnxruntime", "scipy"):
        try:
            module = __import__(module_name)
            versions[module_name] = getattr(module, "__version__", "unknown")
        except Exception:
            continue
    return versions


def run(config: RunConfig) -> dict:
    if config.dataset == "tum":
        return run_tum(config)
    if config.dataset == "mono":
        return run_mono(config)
    raise SystemExit(f"unknown dataset {config.dataset!r}; choose tum or mono")


def run_tum(config: RunConfig) -> dict:
    started = time.perf_counter()
    sequence = load_sequence(config.seq, Path(config.data_root), config.associate_max_diff)
    frames = sequence.frames[:: max(1, config.stride)]
    if config.max_frames and config.max_frames > 0:
        frames = frames[: config.max_frames]
    if not frames:
        raise RuntimeError(f"no associated RGB-D frames for {config.seq}")

    output_dir = Path(config.output) / config.seq
    output_dir.mkdir(parents=True, exist_ok=True)
    camera = sequence.camera
    intrinsic = make_intrinsic(camera)
    detector = None
    if not config.skip_pose:
        from scene_pose3d.pose.detect import PoseDetector

        detector = PoseDetector(num_poses=config.num_poses)

    count = len(frames)
    max_people = max(1, config.num_poses)
    keypoints = np.full((count, max_people, 33, 2), np.nan, dtype=np.float32)
    visibility = np.zeros((count, max_people, 33), dtype=np.float32)
    people_count = np.zeros(count, dtype=np.int32)
    poses: list[np.ndarray] = []
    failures = 0
    people_frames = 0
    prev_rgbd = None

    odom_started = time.perf_counter()
    try:
        for index, frame in enumerate(frames):
            rgb, depth = _read_rgbd(frame)
            people = detector.detect(rgb, frame.timestamp) if detector is not None else []
            people = people[:max_people]
            if people:
                people_frames += 1
            people_count[index] = len(people)
            for person_index, person in enumerate(people):
                keypoints[index, person_index] = person.keypoints
                visibility[index, person_index] = person.visibility
            depth_for_track = _mask_depth(depth, people) if config.mask_dynamic else depth
            rgbd = make_rgbd(rgb, depth_for_track, camera.depth_factor, config.max_depth, intensity=True)
            if index == 0:
                valid = depth.astype(np.float32) / camera.depth_factor
                valid = valid[valid > 0]
                if valid.size:
                    logger.info("first-frame median depth %.3f m", float(np.median(valid)))
                poses.append(np.eye(4, dtype=np.float64))
            else:
                assert prev_rgbd is not None
                ok, transform = odometry_step(
                    rgbd,
                    prev_rgbd,
                    intrinsic,
                    initial_motion(poses),
                    config.min_depth,
                    config.max_depth,
                )
                if not ok:
                    failures += 1
                poses.append(as_se3(poses[-1] @ transform))
            prev_rgbd = rgbd
            if index % 25 == 0 or index + 1 == count:
                logger.info(
                    "odometry %d/%d  failures=%d  |t|=%.4f m",
                    index + 1,
                    count,
                    failures,
                    0.0 if index == 0 else float(np.linalg.norm(poses[-1][:3, 3] - poses[-2][:3, 3])),
                )
    finally:
        if detector is not None:
            detector.close()
    odom_sec = time.perf_counter() - odom_started

    graph_sec = 0.0
    refined = [pose.copy() for pose in poses]
    keyframes: list[int] = []
    loop_edges = 0
    if config.pose_graph and count >= 3:
        graph_started = time.perf_counter()
        refined, keyframes, loop_edges = _refine_pose_graph(config, frames, poses, keypoints, visibility, people_count, camera)
        graph_sec = time.perf_counter() - graph_started
        logger.info("pose graph  keyframes=%d  loop_edges=%d  %.1f s", len(keyframes), loop_edges, graph_sec)

    timestamps = np.asarray([frame.timestamp for frame in frames], dtype=np.float64)
    write_tum_trajectory(output_dir / "poses_frame_to_frame.txt", timestamps, poses)
    methods: dict[str, dict] = {}
    plot_series: dict[str, np.ndarray] = {}
    ground_truth_xyz = None
    notes: list[str] = []
    try:
        f2f = evaluate_trajectory(
            timestamps,
            poses,
            sequence.gt_timestamps,
            sequence.gt_poses,
            config.associate_max_diff,
            config.rpe_delta,
            config.rpe_tol,
            with_scale=False,
        )
        methods["frame_to_frame"] = _public_metrics(f2f, "se3")
        plot_series["frame-to-frame"] = f2f["aligned_translations"]
        ground_truth_xyz = f2f["gt_translations"]
    except ValueError as exc:
        notes.append(f"frame-to-frame evaluation failed: {exc}")
        f2f = None

    graph_result = None
    if config.pose_graph:
        write_tum_trajectory(output_dir / "poses_pose_graph.txt", timestamps, refined)
        try:
            graph_result = evaluate_trajectory(
                timestamps,
                refined,
                sequence.gt_timestamps,
                sequence.gt_poses,
                config.associate_max_diff,
                config.rpe_delta,
                config.rpe_tol,
                with_scale=False,
            )
            methods["pose_graph"] = _public_metrics(graph_result, "se3")
            plot_series["pose graph"] = graph_result["aligned_translations"]
            if ground_truth_xyz is None:
                ground_truth_xyz = graph_result["gt_translations"]
        except ValueError as exc:
            notes.append(f"pose-graph evaluation failed: {exc}")

    chosen_name = "frame_to_frame"
    chosen_poses = poses
    if f2f is not None and graph_result is not None:
        if graph_result["ate_rmse_m"] < f2f["ate_rmse_m"]:
            chosen_name = "pose_graph"
            chosen_poses = refined
        else:
            notes.append(
                "Pose-graph ATE was not lower than frame-to-frame. "
                "The mesh and skeletons use the frame-to-frame trajectory; both errors are reported."
            )
    elif graph_result is not None:
        chosen_name = "pose_graph"
        chosen_poses = refined

    pose_started = time.perf_counter()
    tracks = _lift_and_track(config, frames, chosen_poses, keypoints, visibility, people_count, camera)
    pose_sec = time.perf_counter() - pose_started

    fuse_started = time.perf_counter()
    cloud_points, mesh_triangles, fused = _fuse(config, frames, chosen_poses, keypoints, visibility, people_count, camera, output_dir / "cloud.ply")
    fuse_sec = time.perf_counter() - fuse_started
    logger.info("fused %d frames into %d points", fused, cloud_points)

    _save_tracks(output_dir / "skeletons.npz", timestamps, tracks, keypoints, visibility, people_count)
    _write_frame_list(output_dir / "frames.txt", sequence.root, frames)

    if ground_truth_xyz is not None and plot_series:
        ate_bits = []
        for label, key in (("frame-to-frame", "frame_to_frame"), ("pose graph", "pose_graph")):
            if key in methods:
                ate_bits.append(f"{label} ATE RMSE {methods[key]['ate_rmse_m']:.4f} m")
        save_trajectory_plot(
            output_dir / "trajectory.png",
            ground_truth_xyz,
            plot_series,
            title=f"{config.seq}  " + "   ".join(ate_bits),
            note=(
                f"Estimate aligned to ground truth with a rigid Umeyama transform (no scale). "
                f"RPE uses Δ = {config.rpe_delta:.1f} s."
            ),
        )

    gif_written = None
    if config.save_gif and cloud_points > 0:
        gif_target = Path(config.gif_path) if config.gif_path else output_dir / "demo.gif"
        gif_written = _write_gif(config, frames, tracks, chosen_poses, camera, output_dir / "cloud.ply", gif_target, f"{config.seq}  {chosen_name.replace('_', ' ')}")
    elif config.save_gif:
        notes.append("GIF skipped because the TSDF point cloud was empty.")

    total_sec = time.perf_counter() - started
    if failures:
        notes.append(f"RGB-D odometry rejected {failures} of {count} frames and fell back to constant velocity.")
    metrics = {
        "sequence": config.seq,
        "dataset": "tum",
        "frames_in_sequence_rgb": sequence.rgb_count,
        "frames_in_sequence_depth": sequence.depth_count,
        "frames_associated": len(sequence.frames),
        "frames_processed": count,
        "stride": config.stride,
        "tracking_failures": failures,
        "people_frames": people_frames,
        "keyframes": len(keyframes),
        "loop_edges": loop_edges,
        "fusion_frames": fused,
        "cloud_points": cloud_points,
        "mesh_triangles": mesh_triangles,
        "voxel_m": config.voxel,
        "visualization_trajectory": chosen_name,
        "gif": str(gif_written) if gif_written else None,
        "runtime_sec": {
            "odometry": odom_sec,
            "pose_graph": graph_sec,
            "pose": pose_sec,
            "tsdf": fuse_sec,
            "total": total_sec,
        },
        "methods": methods,
        "cpu": hardware_info(),
        "versions": library_versions(),
        "settings": _settings(config),
        "notes": notes,
    }
    _dump_metrics(output_dir / "metrics.json", metrics)
    logger.info("wrote %s", output_dir / "metrics.json")
    for name, block in methods.items():
        logger.info(
            "%s  ATE RMSE %.6f m  RPE trans %.6f m  RPE rot %.4f deg  pairs %d",
            name,
            block["ate_rmse_m"],
            block["rpe_trans_rmse_m"],
            block["rpe_rot_rmse_deg"],
            block["gt_pairs"],
        )
    logger.info("total %.2f s  odometry %.2f s", total_sec, odom_sec)
    return metrics


def run_mono(config: RunConfig) -> dict:
    started = time.perf_counter()
    if config.video:
        frames_bgr, timestamps, camera = _read_video(config)
        name = Path(config.video).stem
        gt_timestamps = None
        gt_poses = None
        rgb_count = len(frames_bgr)
    else:
        sequence = load_sequence(config.seq, Path(config.data_root), config.associate_max_diff)
        selected = sequence.frames[:: max(1, config.stride)]
        if config.max_frames and config.max_frames > 0:
            selected = selected[: config.max_frames]
        frames_bgr = []
        timestamps_list = []
        for frame in selected:
            bgr = cv2.imread(str(frame.rgb_path), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            frames_bgr.append(bgr)
            timestamps_list.append(frame.timestamp)
        timestamps = np.asarray(timestamps_list, dtype=np.float64)
        camera = sequence.camera
        name = config.seq
        gt_timestamps = sequence.gt_timestamps
        gt_poses = sequence.gt_poses
        rgb_count = sequence.rgb_count

    if config.fx is not None:
        camera = Camera(
            width=camera.width,
            height=camera.height,
            fx=config.fx,
            fy=config.fy if config.fy is not None else config.fx,
            cx=config.cx if config.cx is not None else camera.cx,
            cy=config.cy if config.cy is not None else camera.cy,
            depth_factor=camera.depth_factor,
            dist=camera.dist,
        )

    output_dir = Path(config.output) / f"mono_{name}"
    output_dir.mkdir(parents=True, exist_ok=True)
    vo = MonoVO(camera)
    odom_started = time.perf_counter()
    for bgr in frames_bgr:
        vo.track(bgr)
    odom_sec = time.perf_counter() - odom_started
    result = vo.result()
    poses = result.poses
    if len(timestamps) != len(poses):
        timestamps = np.arange(len(poses), dtype=np.float64)
    write_tum_trajectory(output_dir / "poses_mono.txt", timestamps, poses)
    if len(result.map_points):
        _write_xyz(output_dir / "sparse_map.ply", result.map_points)

    methods: dict[str, dict] = {}
    notes = [
        "Monocular scale is fixed by the first essential-matrix baseline (unit length) and is not metric. "
        "Sim3 ATE aligns that arbitrary scale to the ground truth; rigid ATE does not."
    ]
    if not result.initialized:
        notes.append("Monocular initialization never found enough parallax; the trajectory stays at the origin.")
    notes.append(f"Initialization frame index: {result.init_frame}. Tracking failures: {result.failures}. Map points: {len(result.map_points)}.")
    plot_series = {}
    ground_truth_xyz = None
    if gt_timestamps is not None and gt_poses is not None and result.initialized:
        for key, with_scale, alignment in (
            ("orb_vo_sim3", True, "sim3"),
            ("orb_vo_rigid", False, "se3"),
        ):
            try:
                evaluated = evaluate_trajectory(
                    timestamps,
                    poses,
                    gt_timestamps,
                    gt_poses,
                    config.associate_max_diff,
                    config.rpe_delta,
                    config.rpe_tol,
                    with_scale=with_scale,
                )
            except ValueError as exc:
                notes.append(f"{key} evaluation failed: {exc}")
                continue
            methods[key] = _public_metrics(evaluated, alignment)
            if with_scale:
                plot_series["ORB VO (Sim3)"] = evaluated["aligned_translations"]
                ground_truth_xyz = evaluated["gt_translations"]
    if ground_truth_xyz is not None and plot_series:
        block = methods.get("orb_vo_sim3", {})
        save_trajectory_plot(
            output_dir / "trajectory.png",
            ground_truth_xyz,
            plot_series,
            title=f"{name} monocular  Sim3 ATE RMSE {block.get('ate_rmse_m', float('nan')):.4f} m",
            note="Aligned with Umeyama similarity (scale, rotation, translation). The estimated scale is not metric.",
        )

    total_sec = time.perf_counter() - started
    metrics = {
        "sequence": name,
        "dataset": "mono",
        "video": config.video,
        "frames_in_sequence_rgb": rgb_count,
        "frames_processed": len(poses),
        "stride": config.stride,
        "tracking_failures": result.failures,
        "initialized": result.initialized,
        "init_frame": result.init_frame,
        "map_points": int(len(result.map_points)),
        "visualization_trajectory": "orb_vo_sim3",
        "runtime_sec": {"odometry": odom_sec, "pose_graph": 0.0, "pose": 0.0, "tsdf": 0.0, "total": total_sec},
        "methods": methods,
        "cpu": hardware_info(),
        "versions": library_versions(),
        "settings": _settings(config),
        "notes": notes,
        "intrinsics": {
            "fx": camera.fx,
            "fy": camera.fy,
            "cx": camera.cx,
            "cy": camera.cy,
            "width": camera.width,
            "height": camera.height,
        },
    }
    _dump_metrics(output_dir / "metrics.json", metrics)
    logger.info("mono %s  failures=%d  map=%d  %.2f s", name, result.failures, len(result.map_points), total_sec)
    for name_key, block in methods.items():
        logger.info(
            "%s  ATE RMSE %.6f m  RPE trans %.6f m  RPE rot %.4f deg",
            name_key,
            block["ate_rmse_m"],
            block["rpe_trans_rmse_m"],
            block["rpe_rot_rmse_deg"],
        )
    return metrics


def _read_video(config: RunConfig):
    capture = cv2.VideoCapture(config.video)
    if not capture.isOpened():
        raise FileNotFoundError(config.video)
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    stamps = []
    index = 0
    kept = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % max(1, config.stride) == 0:
            frames.append(frame)
            stamps.append(kept / fps if config.stride == 1 else index / fps)
            kept += 1
            if config.max_frames and kept >= config.max_frames:
                break
        index += 1
    capture.release()
    if not frames:
        raise RuntimeError(f"no frames read from {config.video}")
    height, width = frames[0].shape[:2]
    focal = config.fx if config.fx is not None else float(max(width, height))
    camera = Camera(
        width=width,
        height=height,
        fx=focal,
        fy=config.fy if config.fy is not None else focal,
        cx=config.cx if config.cx is not None else (width - 1) / 2.0,
        cy=config.cy if config.cy is not None else (height - 1) / 2.0,
    )
    return frames, np.asarray(stamps, dtype=np.float64), camera


def _read_rgbd(frame) -> tuple[np.ndarray, np.ndarray]:
    bgr = cv2.imread(str(frame.rgb_path), cv2.IMREAD_COLOR)
    depth = cv2.imread(str(frame.depth_path), cv2.IMREAD_UNCHANGED)
    if bgr is None or depth is None:
        raise FileNotFoundError(f"missing image for timestamp {frame.timestamp}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), depth


def _mask_depth(depth: np.ndarray, people: list[Person2D]) -> np.ndarray:
    if not people:
        return depth
    mask = person_depth_mask(depth.shape[:2], people)
    if not mask.any():
        return depth
    masked = depth.copy()
    masked[mask] = 0
    return masked


def _people_at(keypoints, visibility, people_count, index: int) -> list[Person2D]:
    people = []
    for person_index in range(int(people_count[index])):
        people.append(
            Person2D(
                keypoints=keypoints[index, person_index].astype(np.float64),
                visibility=visibility[index, person_index].astype(np.float64),
            )
        )
    return people


def _measure_edge(frame_source, frame_target, people_source, people_target, init, camera, config: RunConfig):
    rgb_s, depth_s = _read_rgbd(frame_source)
    rgb_t, depth_t = _read_rgbd(frame_target)
    if config.mask_dynamic:
        depth_s = _mask_depth(depth_s, people_source)
        depth_t = _mask_depth(depth_t, people_target)
    source = make_rgbd(rgb_s, depth_s, camera.depth_factor, config.max_depth, intensity=True)
    target = make_rgbd(rgb_t, depth_t, camera.depth_factor, config.max_depth, intensity=True)
    return odometry_step(source, target, make_intrinsic(camera), init, config.min_depth, config.max_depth)


def _close_to(reference: np.ndarray, measurement: np.ndarray, translation_m: float, rotation_deg: float) -> bool:
    error = invert_se3(reference) @ measurement
    return float(np.linalg.norm(error[:3, 3])) < translation_m and rotation_angle_deg(error[:3, :3]) < rotation_deg


def _refine_pose_graph(config, frames, poses, keypoints, visibility, people_count, camera):
    ids = select_keyframes(poses, translation_m=0.05, rotation_deg=5.0)
    index_of = {frame_id: local for local, frame_id in enumerate(ids)}
    edges: list[Edge] = []
    loop_edges = 0
    for left, right in zip(ids[:-1], ids[1:]):
        measurement_init = as_se3(invert_se3(poses[left]) @ poses[right])
        ok, measured = _measure_edge(
            frames[right],
            frames[left],
            _people_at(keypoints, visibility, people_count, right),
            _people_at(keypoints, visibility, people_count, left),
            measurement_init,
            camera,
            config,
        )
        if ok and _close_to(measurement_init, measured, 0.08, 8.0):
            edges.append(Edge(index_of[left], index_of[right], measured, 1.0))
        else:
            edges.append(Edge(index_of[left], index_of[right], measurement_init, 0.35))

    if config.loop_closures:
        candidates = []
        for left_i, left in enumerate(ids):
            for right in ids[left_i + 3 :]:
                measurement_init = as_se3(invert_se3(poses[left]) @ poses[right])
                distance = float(np.linalg.norm(measurement_init[:3, 3]))
                angle = rotation_angle_deg(measurement_init[:3, :3])
                if distance < 0.40 and angle < 25.0:
                    candidates.append((distance, left, right, measurement_init))
        candidates.sort(key=lambda item: item[0])
        for _distance, left, right, measurement_init in candidates[:12]:
            ok, measured = _measure_edge(
                frames[right],
                frames[left],
                _people_at(keypoints, visibility, people_count, right),
                _people_at(keypoints, visibility, people_count, left),
                measurement_init,
                camera,
                config,
            )
            if ok and _close_to(measurement_init, measured, 0.12, 10.0):
                edges.append(Edge(index_of[left], index_of[right], measured, 0.4))
                loop_edges += 1
    optimized = optimize_poses([poses[i] for i in ids], edges)
    return propagate_keyframe_poses(poses, ids, optimized), ids, loop_edges


def _lift_and_track(config, frames, poses, keypoints, visibility, people_count, camera):
    tracker = PersonTracker()
    tracks = []
    for index, frame in enumerate(frames):
        people = _people_at(keypoints, visibility, people_count, index)
        if not people:
            tracks.append([])
            continue
        _rgb, depth = _read_rgbd(frame)
        depth_m = depth.astype(np.float32) / camera.depth_factor
        joints = [
            lift_person(person, depth_m, camera, poses[index], config.min_depth, config.max_depth)
            for person in people
        ]
        tracks.append(tracker.update(people, joints))
    return tracks


def _fuse(config, frames, poses, keypoints, visibility, people_count, camera, ply_path: Path):
    fusion = TSDFFusion(camera, config.voxel, config.max_depth)
    stride = max(1, config.fusion_stride)
    indices = list(range(0, len(frames), stride))
    if indices[-1] != len(frames) - 1:
        indices.append(len(frames) - 1)
    for index in indices:
        rgb, depth = _read_rgbd(frames[index])
        if config.mask_dynamic:
            depth = _mask_depth(depth, _people_at(keypoints, visibility, people_count, index))
        fusion.integrate(rgb, depth, poses[index])
    points, triangles = fusion.save(ply_path)
    return points, triangles, len(indices)


def _save_tracks(path, timestamps, tracks: list[list[TrackedPerson]], keypoints, visibility, people_count) -> None:
    joints = []
    track_ids = []
    frame_index = []
    for index, people in enumerate(tracks):
        for person in people:
            joints.append(person.joints_world.astype(np.float32))
            track_ids.append(person.track_id)
            frame_index.append(index)
    np.savez_compressed(
        path,
        joints=np.stack(joints) if joints else np.zeros((0, 33, 3), np.float32),
        track_ids=np.asarray(track_ids, np.int32),
        frame_index=np.asarray(frame_index, np.int32),
        keypoints=keypoints,
        visibility=visibility,
        people_count=people_count,
        timestamps=np.asarray(timestamps, dtype=np.float64),
    )


def _write_frame_list(path: Path, root: Path, frames) -> None:
    lines = []
    for frame in frames:
        lines.append(
            f"{frame.timestamp:.6f}\t{frame.rgb_path.relative_to(root)}\t{frame.depth_path.relative_to(root)}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_gif(config, frames, tracks, poses, camera, ply_path, gif_path, title) -> Path | None:
    count = min(config.gif_frames, len(frames))
    if count <= 0:
        return None
    sample = list(dict.fromkeys(np.linspace(0, len(frames) - 1, count, dtype=int).tolist()))
    rgbs = []
    people = []
    sampled_poses = []
    for index in sample:
        rgb, _depth = _read_rgbd(frames[index])
        rgbs.append(rgb)
        people.append(tracks[index])
        sampled_poses.append(poses[index])
    points, colors = load_cloud(ply_path)
    return render_gif(gif_path, rgbs, people, sampled_poses, camera, points, colors, title)


def _write_xyz(path: Path, points: np.ndarray) -> None:
    import open3d as o3d

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    o3d.io.write_point_cloud(str(path), cloud)


def _public_metrics(result: dict, alignment: str) -> dict:
    return {
        "alignment": alignment,
        "gt_pairs": int(result["pairs"]),
        "ate_rmse_m": float(result["ate_rmse_m"]),
        "ate_mean_m": float(result["ate_mean_m"]),
        "ate_median_m": float(result["ate_median_m"]),
        "ate_max_m": float(result["ate_max_m"]),
        "alignment_scale": float(result["alignment_scale"]),
        "sim3_scale": float(result["sim3_scale"]),
        "rpe_trans_rmse_m": float(result["rpe_trans_rmse_m"]),
        "rpe_rot_rmse_deg": float(result["rpe_rot_rmse_deg"]),
        "rpe_pairs": int(result["rpe_pairs"]),
    }


def _settings(config: RunConfig) -> dict:
    raw = asdict(config)
    return {key: (None if value is None else value) for key, value in raw.items()}


def _dump_metrics(path: Path, metrics: dict) -> None:
    path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
