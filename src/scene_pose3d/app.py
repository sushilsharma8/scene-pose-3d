"""Local screen for ScenePose3D.

Launch with ``python -m scene_pose3d.app``. It opens a page on this machine
where someone can run a TUM sequence or their own video and see the plot,
the clip, and the measured numbers.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import traceback
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 1))
os.environ.setdefault("OPENBLAS_NUM_THREADS", os.environ["OMP_NUM_THREADS"])
os.environ.setdefault("MKL_NUM_THREADS", os.environ["OMP_NUM_THREADS"])
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

from scene_pose3d.datasets.tum import SEQUENCES
from scene_pose3d.geometry import read_tum_trajectory
from scene_pose3d.pipeline import RunConfig, run

logger = logging.getLogger("scene_pose3d.app")

DATA_ROOT = Path("data/tum")
APP_ROOT = Path("outputs/app")


def sequence_is_downloaded(name: str, data_root: Path = DATA_ROOT) -> bool:
    folder = data_root / SEQUENCES[name]["folder"]
    return (folder / "rgb.txt").is_file() and (folder / "groundtruth.txt").is_file()


def sequence_labels(data_root: Path = DATA_ROOT) -> list[str]:
    labels = []
    for name in SEQUENCES:
        state = "ready" if sequence_is_downloaded(name, data_root) else "not downloaded"
        labels.append(f"{name} ({state})")
    return labels


def sequence_name_from_label(label: str) -> str:
    return label.split(" (", 1)[0].strip()


def output_folder(output_root: Path, dataset: str, seq: str, video: Path | None) -> Path:
    if dataset == "tum":
        return output_root / seq
    stem = video.stem if video is not None else "video"
    return output_root / f"mono_{stem}"


def uploaded_path(uploaded) -> Path | None:
    if uploaded is None:
        return None
    if isinstance(uploaded, dict):
        uploaded = uploaded.get("path") or uploaded.get("name")
    if isinstance(uploaded, Path):
        return uploaded if str(uploaded) else None
    if isinstance(uploaded, str) and uploaded.strip():
        return Path(uploaded)
    return None


def _format_number(value, digits: int) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if number != number:
        return "n/a"
    return f"{number:.{digits}f}"


def summarize(metrics: dict) -> str:
    """Plain-language readout of one metrics.json payload."""
    lines = [
        f"**{metrics.get('sequence', 'run')}** · {metrics.get('dataset', '')}",
        f"Frames processed: {metrics.get('frames_processed', 'n/a')}",
    ]
    runtime = metrics.get("runtime_sec") or {}
    if "total" in runtime:
        lines.append(f"Total time: {float(runtime['total']):.3f} s")
        lines.append(
            "Odometry "
            f"{float(runtime.get('odometry', 0)):.3f} s, "
            "pose graph "
            f"{float(runtime.get('pose_graph', 0)):.3f} s, "
            "TSDF "
            f"{float(runtime.get('tsdf', 0)):.3f} s."
        )
    methods = metrics.get("methods") or {}
    if not methods:
        lines.append(
            "This video has no ground truth, so there is no ATE or RPE. "
            "The path below is in arbitrary units, not meters."
        )
    for name, block in methods.items():
        lines.append(
            f"**{name}** ({block.get('alignment', '')}): "
            f"ATE RMSE {_format_number(block.get('ate_rmse_m'), 6)} m, "
            f"RPE translation {_format_number(block.get('rpe_trans_rmse_m'), 6)} m, "
            f"RPE rotation {_format_number(block.get('rpe_rot_rmse_deg'), 4)} deg, "
            f"GT pairs {block.get('gt_pairs', 'n/a')}."
        )
    if metrics.get("people_frames") is not None:
        lines.append(f"Frames with a detected person: {metrics['people_frames']}.")
    if metrics.get("tracking_failures") is not None:
        lines.append(f"Tracking failures: {metrics['tracking_failures']}.")
    for note in metrics.get("notes") or []:
        lines.append(note)
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(metrics, indent=2))
    lines.append("```")
    return "\n\n".join(lines)


def plot_unscaled_path(pose_file: Path, dest: Path) -> Path:
    """Draw a monocular camera path that has no ground truth to align to."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    _stamps, poses = read_tum_trajectory(pose_file)
    centers = np.asarray([pose[:3, 3] for pose in poses], dtype=float)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
    axes[0].plot(centers[:, 0], centers[:, 1], color="#0077b6", linewidth=1.5)
    axes[0].set_aspect("equal", adjustable="datalim")
    axes[0].set_xlabel("x (arbitrary)")
    axes[0].set_ylabel("y (arbitrary)")
    axes[0].set_title("top view")
    axes[0].grid(True, color="#dddddd", linewidth=0.6)
    axes[1].plot(centers[:, 0], centers[:, 2], color="#0077b6", linewidth=1.5)
    axes[1].set_aspect("equal", adjustable="datalim")
    axes[1].set_xlabel("x (arbitrary)")
    axes[1].set_ylabel("z (arbitrary)")
    axes[1].set_title("side view")
    axes[1].grid(True, color="#dddddd", linewidth=0.6)
    fig.suptitle("Monocular camera path. These units are not meters.")
    fig.tight_layout()
    fig.savefig(dest, dpi=140)
    plt.close(fig)
    return dest


def run_job(
    source: str,
    sequence_label: str,
    video,
    max_frames: float,
    full_sequence: bool,
    pose_graph: bool,
    fx: float | None,
    fy: float | None,
    cx: float | None,
    cy: float | None,
    data_root: Path = DATA_ROOT,
    app_root: Path = APP_ROOT,
) -> tuple[str | None, str | None, str | None, str]:
    """Run one reconstruction. Returns mp4 path, plot path, gif path, and a write-up."""
    try:
        frames = 0 if full_sequence else int(max_frames)
        if frames < 0:
            raise ValueError("Frame count must be at least 1, or turn on the full sequence.")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output_root = app_root / stamp
        output_root.mkdir(parents=True, exist_ok=True)
        dataset = "tum" if source.startswith("TUM") else "mono"
        seq = sequence_name_from_label(sequence_label or "fr1_xyz")
        video_path = uploaded_path(video)

        if dataset == "tum":
            if not sequence_is_downloaded(seq, data_root):
                raise FileNotFoundError(
                    f"{seq} is not on disk. Download it with: "
                    f"python -m scene_pose3d.download --seq {seq}"
                )
            config = RunConfig(
                dataset="tum",
                seq=seq,
                data_root=str(data_root),
                output=str(output_root),
                max_frames=frames,
                pose_graph=bool(pose_graph),
                save_gif=True,
                gif_frames=min(24, frames) if frames else 24,
            )
        else:
            if video_path is None or not video_path.is_file():
                raise FileNotFoundError("Choose a video file.")
            stored = output_root / "upload" / video_path.name
            stored.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(video_path, stored)
            config = RunConfig(
                dataset="mono",
                seq=seq,
                video=str(stored),
                data_root=str(data_root),
                output=str(output_root),
                max_frames=frames,
                pose_graph=False,
                save_gif=False,
                fx=_optional_float(fx),
                fy=_optional_float(fy),
                cx=_optional_float(cx),
                cy=_optional_float(cy),
            )

        metrics = run(config)
        folder = output_folder(output_root, dataset, seq, Path(config.video) if config.video else None)
        plot = folder / "trajectory.png"
        if not plot.is_file():
            mono_poses = folder / "poses_mono.txt"
            if mono_poses.is_file():
                plot_unscaled_path(mono_poses, plot)
        gif = folder / "demo.gif"
        mp4 = folder / "demo.mp4"
        summary = summarize(metrics)
        return (
            str(mp4) if mp4.is_file() else None,
            str(plot) if plot.is_file() else None,
            str(gif) if gif.is_file() else None,
            summary,
        )
    except Exception as exc:
        logger.exception("app run failed")
        detail = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        return None, None, None, f"**Run failed.**\n\n{detail}"


def _optional_float(value) -> float | None:
    if value is None or value == "":
        return None
    number = float(value)
    if number == 0.0 or number != number:
        return None
    return number


def build_demo():
    import gradio as gr

    labels = sequence_labels()
    with gr.Blocks(title="ScenePose3D") as demo:
        gr.Markdown(
            """
# ScenePose3D

Reconstruct a scene from an RGB-D sequence and place the people in it as 3D skeletons.

A TUM sequence is metric. Your own video is monocular, so the path is **not in meters**.
`fr3/walking_xyz` drifts if you process all of it; start with 100 frames.
A downloaded sequence is marked **ready**. Others need `python -m scene_pose3d.download --seq <name>` first.
            """.strip()
        )
        source = gr.Radio(
            choices=["TUM RGB-D sequence", "Your video"],
            value="TUM RGB-D sequence",
            label="Input",
        )
        sequence = gr.Dropdown(choices=labels, value=labels[0], label="TUM sequence")
        video = gr.Video(label="Video file", sources=["upload"])
        with gr.Row():
            max_frames = gr.Slider(
                minimum=20,
                maximum=900,
                step=10,
                value=100,
                label="Frames to process",
            )
            full_sequence = gr.Checkbox(value=False, label="Process every frame")
            pose_graph = gr.Checkbox(value=True, label="Pose-graph refinement")
        with gr.Row():
            fx = gr.Number(label="fx (video only, optional)", value=None)
            fy = gr.Number(label="fy", value=None)
            cx = gr.Number(label="cx", value=None)
            cy = gr.Number(label="cy", value=None)
        run_button = gr.Button("Run", variant="primary")
        summary = gr.Markdown()
        with gr.Row():
            clip = gr.Video(label="Reconstruction clip")
            plot = gr.Image(label="Trajectory", type="filepath")
        gif_file = gr.File(label="GIF download")
        run_button.click(
            run_job,
            inputs=[source, sequence, video, max_frames, full_sequence, pose_graph, fx, fy, cx, cy],
            outputs=[clip, plot, gif_file, summary],
        )
    return demo


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    demo = build_demo()
    demo.queue(default_concurrency_limit=1)
    host = os.environ.get("SCENE_POSE3D_HOST", "127.0.0.1")
    port = int(os.environ.get("SCENE_POSE3D_PORT", "7860"))
    demo.launch(
        server_name=host,
        server_port=port,
        allowed_paths=["outputs"],
        footer_links=["settings"],
    )


if __name__ == "__main__":
    main()
