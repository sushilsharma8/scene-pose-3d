"""Command-line interface for ScenePose3D."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 1))
os.environ.setdefault("OPENBLAS_NUM_THREADS", os.environ["OMP_NUM_THREADS"])
os.environ.setdefault("MKL_NUM_THREADS", os.environ["OMP_NUM_THREADS"])
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scene_pose3d.run",
        description="Reconstruct a 3D scene and place tracked people in it as skeletons.",
    )
    parser.add_argument("--config", default=None, help="YAML file merged under the flags")
    parser.add_argument("--dataset", choices=("tum", "mono"), default="tum")
    parser.add_argument("--seq", default="fr1_xyz", help="TUM sequence key, e.g. fr1_xyz")
    parser.add_argument("--video", default=None, help="Video path for --dataset mono")
    parser.add_argument("--data-root", default="data/tum")
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=0, help="0 means the full sequence")
    parser.add_argument("--pose-graph", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--loop-closures", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--voxel", type=float, default=0.02)
    parser.add_argument("--min-depth", type=float, default=0.2)
    parser.add_argument("--max-depth", type=float, default=4.0)
    parser.add_argument("--fusion-stride", type=int, default=2)
    parser.add_argument("--mask-dynamic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-pose", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--save-gif", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--gif-frames", type=int, default=36)
    parser.add_argument("--gif-path", default=None)
    parser.add_argument("--depth-onnx", default=None, help="Optional ONNX monocular depth model")
    parser.add_argument("--fx", type=float, default=None)
    parser.add_argument("--fy", type=float, default=None)
    parser.add_argument("--cx", type=float, default=None)
    parser.add_argument("--cy", type=float, default=None)
    parser.add_argument("--associate-max-diff", type=float, default=0.02)
    parser.add_argument("--rpe-delta", type=float, default=1.0)
    parser.add_argument("--rpe-tol", type=float, default=0.02)
    parser.add_argument("--num-poses", type=int, default=2)
    return parser


def config_from_args(args: argparse.Namespace):
    from scene_pose3d.pipeline import RunConfig

    return RunConfig(
        dataset=args.dataset,
        seq=args.seq,
        video=args.video,
        data_root=args.data_root,
        output=args.output,
        stride=args.stride,
        max_frames=args.max_frames,
        pose_graph=args.pose_graph,
        voxel=args.voxel,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        fusion_stride=args.fusion_stride,
        mask_dynamic=args.mask_dynamic,
        skip_pose=args.skip_pose,
        save_gif=args.save_gif,
        gif_frames=args.gif_frames,
        gif_path=args.gif_path,
        depth_onnx=args.depth_onnx,
        fx=args.fx,
        fy=args.fy,
        cx=args.cx,
        cy=args.cy,
        associate_max_diff=args.associate_max_diff,
        rpe_delta=args.rpe_delta,
        rpe_tol=args.rpe_tol,
        num_poses=args.num_poses,
        loop_closures=args.loop_closures,
    )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stdout,
    )
    parser = build_parser()
    preliminary, _unknown = parser.parse_known_args(argv)
    if preliminary.config:
        import yaml

        loaded = yaml.safe_load(Path(preliminary.config).read_text(encoding="utf-8")) or {}
        parser.set_defaults(**loaded)
    args = parser.parse_args(argv)
    from scene_pose3d.pipeline import run

    run(config_from_args(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
