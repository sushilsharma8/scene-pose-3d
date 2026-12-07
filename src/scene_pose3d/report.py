"""Render a Markdown results table from metrics JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _num(value, digits: int) -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if number != number:  # NaN
        return "n/a"
    return f"{number:.{digits}f}"


def format_report(paths: list[Path]) -> str:
    metric_rows = [
        "| Sequence | Method | Alignment | Frames | GT pairs | ATE RMSE (m) | Sim3 scale | RPE trans RMSE (m) | RPE rot RMSE (deg) | RPE pairs | Failures |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    runtime_rows = [
        "| Sequence | Dataset | Frames | Odometry (s) | Pose graph (s) | Pose (s) | TSDF (s) | Total (s) | People frames |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    notes: list[str] = []
    hardware = None
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        hardware = payload.get("cpu", hardware)
        sequence = payload.get("sequence", path.stem)
        frames = payload.get("frames_processed", "")
        failures = payload.get("tracking_failures", "")
        for method, block in payload.get("methods", {}).items():
            metric_rows.append(
                "| {seq} | {method} | {align} | {frames} | {pairs} | {ate} | {scale} | {rpe_t} | {rpe_r} | {rpe_n} | {fail} |".format(
                    seq=sequence,
                    method=method,
                    align=block.get("alignment", ""),
                    frames=frames,
                    pairs=block.get("gt_pairs", ""),
                    ate=_num(block.get("ate_rmse_m"), 6),
                    scale=_num(block.get("sim3_scale"), 4),
                    rpe_t=_num(block.get("rpe_trans_rmse_m"), 6),
                    rpe_r=_num(block.get("rpe_rot_rmse_deg"), 4),
                    rpe_n=block.get("rpe_pairs", ""),
                    fail=failures,
                )
            )
        runtime = payload.get("runtime_sec", {})
        runtime_rows.append(
            "| {seq} | {dataset} | {frames} | {odom} | {graph} | {pose} | {tsdf} | {total} | {people} |".format(
                seq=sequence,
                dataset=payload.get("dataset", ""),
                frames=frames,
                odom=_num(runtime.get("odometry"), 3),
                graph=_num(runtime.get("pose_graph"), 3),
                pose=_num(runtime.get("pose"), 3),
                tsdf=_num(runtime.get("tsdf"), 3),
                total=_num(runtime.get("total"), 3),
                people=payload.get("people_frames", "n/a"),
            )
        )
        for note in payload.get("notes", []):
            notes.append(f"- `{sequence}` ({payload.get('dataset', '')}): {note}")
    cpu_line = ""
    if hardware:
        cpu_line = (
            f"CPU: {hardware.get('cpu_model', 'unknown')}, "
            f"{hardware.get('cpu_count', '?')} threads, "
            f"Python {hardware.get('python', '?')}, "
            f"{hardware.get('platform', '')}."
        )
    parts = [
        cpu_line,
        "",
        "ATE is RMSE of camera translation in meters after alignment. "
        "RGB-D rows use a rigid alignment (scale fixed). "
        "Monocular `orb_vo_sim3` rows also solve for scale; `orb_vo_rigid` does not. "
        "RPE is RMSE of the relative motion at Δ = 1 s (pair tolerance 0.02 s). "
        "Timestamps are associated to ground truth within 0.02 s. "
        "Displayed metric values are the measured floats rounded to the nearest digit at the shown precision.",
        "",
        *metric_rows,
        "",
        *runtime_rows,
    ]
    if notes:
        parts.extend(["", "Run notes:", *notes])
    return "\n".join(parts).strip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print a Markdown table from metrics JSON files.")
    parser.add_argument("paths", nargs="+", help="metrics.json files or a directory of them")
    args = parser.parse_args(argv)
    files: list[Path] = []
    for raw in args.paths:
        path = Path(raw)
        if path.is_dir():
            files.extend(sorted(path.glob("*.json")))
        else:
            files.append(path)
    print(format_report(files), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
