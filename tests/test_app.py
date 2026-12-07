import json
from pathlib import Path

from scene_pose3d.app import (
    output_folder,
    run_job,
    sequence_name_from_label,
    summarize,
    uploaded_path,
)


def test_sequence_label_roundtrip():
    assert sequence_name_from_label("fr3_walking_xyz (ready)") == "fr3_walking_xyz"
    assert sequence_name_from_label("fr1_desk (not downloaded)") == "fr1_desk"


def test_output_folder_names():
    root = Path("/tmp/app")
    assert output_folder(root, "tum", "fr1_xyz", None) == root / "fr1_xyz"
    assert output_folder(root, "mono", "fr1_xyz", Path("/tmp/clip.mp4")) == root / "mono_clip"


def test_uploaded_path_accepts_gradio_shapes(tmp_path: Path):
    video = tmp_path / "phone.mp4"
    video.write_bytes(b"not a real video")
    assert uploaded_path(str(video)) == video
    assert uploaded_path({"path": str(video)}) == video
    assert uploaded_path(None) is None
    assert uploaded_path("") is None


def test_missing_sequence_explains_how_to_download(tmp_path: Path):
    clip, plot, gif, summary = run_job(
        "TUM RGB-D sequence",
        "fr2_xyz (not downloaded)",
        None,
        20,
        False,
        True,
        None,
        None,
        None,
        None,
        data_root=tmp_path,
        app_root=tmp_path / "out",
    )
    assert clip is None and plot is None and gif is None
    assert "python -m scene_pose3d.download --seq fr2_xyz" in summary


def test_summarize_includes_measured_ate_and_says_when_there_is_no_ground_truth():
    text = summarize(
        {
            "sequence": "fr1_xyz",
            "dataset": "tum",
            "frames_processed": 10,
            "runtime_sec": {"total": 1.5, "odometry": 1.0, "pose_graph": 0.2, "tsdf": 0.1},
            "methods": {
                "frame_to_frame": {
                    "alignment": "se3",
                    "ate_rmse_m": 0.0123456,
                    "rpe_trans_rmse_m": 0.001,
                    "rpe_rot_rmse_deg": 0.5,
                    "gt_pairs": 9,
                }
            },
            "people_frames": 0,
            "tracking_failures": 0,
            "notes": ["pose graph note"],
        }
    )
    assert "0.012346 m" in text
    assert "pose graph note" in text
    assert json.dumps({"ate_rmse_m": 0.0123456})[1:-1] in text or "0.0123456" in text

    empty = summarize({"sequence": "clip", "dataset": "mono", "frames_processed": 4, "methods": {}})
    assert "arbitrary" in empty

    short = summarize(
        {
            "sequence": "clip",
            "dataset": "tum",
            "frames_processed": 20,
            "methods": {
                "frame_to_frame": {
                    "alignment": "se3",
                    "ate_rmse_m": 0.03,
                    "rpe_trans_rmse_m": float("nan"),
                    "rpe_rot_rmse_deg": float("nan"),
                    "gt_pairs": 19,
                }
            },
        }
    )
    assert "RPE translation n/a" in short
