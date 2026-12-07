# ScenePose3D

Reconstruct a metric 3D scene from an RGB-D video and place the people in it as tracked 3D skeletons.

![First 100 frames of TUM fr3/walking_xyz: 2D pose and a TSDF scene with a 3D skeleton](assets/fr3_walking_xyz.gif)

The clip above is the **first 100 associated frames** of `fr3/walking_xyz` (827 associated frames in the full sequence), not a full-sequence success. On that clip, frame-to-frame ATE RMSE is 0.195087 m. On all 827 frames the same tracker drifts to 1.368568 m. Both numbers are in the table. An MP4 of the same frames is at [`assets/fr3_walking_xyz.mp4`](assets/fr3_walking_xyz.mp4).

ScenePose3D is a CPU-only pipeline for two inputs:

- **RGB-D** (TUM benchmark): frame-to-frame odometry, optional keyframe pose-graph refinement, TSDF fusion, and 2D pose lifted with the depth map.
- **Monocular** (a phone or webcam video, or the RGB stream of a TUM sequence): ORB visual odometry. Scale is arbitrary. An ONNX depth model is optional and is not metric on its own.

## Approach

```mermaid
flowchart LR
  subgraph rgbd [RGB-D]
    frames[Associated color and depth] --> odom[Open3D hybrid RGB-D odometry]
    frames --> pose2d[MediaPipe Pose]
    odom --> graph[Keyframe pose graph]
    graph --> tsdf[Voxel-block TSDF fusion]
    pose2d --> mask[Mask the body out of tracking and fusion]
    pose2d --> lift[Backproject keypoints with depth]
    graph --> lift
    lift --> track[IoU track and smooth joints]
    tsdf --> scene[Colored point cloud]
    track --> scene
  end
```

RGB-D poses are camera-to-world. Open3D's odometry maps the current frame onto the previous one, and that relative transform is composed on the right. The optional pose graph remeasures keyframe pairs and nearby loop edges, then blends the correction back onto every frame. The published mesh uses whichever of the two trajectories has the lower ATE on that sequence; both numbers are reported.

People are detected per frame (MediaPipe Pose Landmarker, lite model, up to two people). Joints are backprojected with a local median of the depth map, rejected when they jump away from the hips, transformed by the camera pose, matched across frames by bounding-box IoU, and smoothed with an exponential moving average. The same detections paint the person out of the depth image before tracking and fusion, so a walker is not baked into the static map.

Monocular odometry detects ORB features, initializes with the essential matrix (the first baseline is unit length), triangulates a map, and localizes later frames with PnP so that one global scale stays consistent. It does **not** recover meters. Trajectories compared to TUM ground truth are aligned with Umeyama similarity (Sim3) and, separately, with a rigid transform that leaves the scale error visible.

```text
RGB-D frames
  ├─ Open3D odometry ─► camera poses ─► optional pose graph ─► TSDF mesh
  └─ MediaPipe 2D keypoints ─► depth backprojection ─► world joints ─► track / smooth
```

## Results

The numbers below were measured in this repository on CPU. They are copied from the JSON files in [`docs/results/`](docs/results). Metric values in the table are those floats rounded to the nearest digit at the precision shown, not hand estimates.

Measured on this machine: Intel(R) Xeon(R) Processor, 4 threads, Python 3.12.3, Linux 6.12. Open3D 0.20.0, MediaPipe 1.3.0, OpenCV 5.1.0. No GPU.

ATE is the RMSE of camera translation in meters after alignment. RGB-D rows use a rigid Umeyama alignment (scale fixed). Monocular `orb_vo_sim3` also solves for scale; `orb_vo_rigid` does not. The Sim3 scale column is the scale that fit would have used (1.0 would mean the estimate was already metric). RPE is the RMSE of relative motion at Δ = 1 s, with a 0.02 s tolerance. RGB and depth timestamps are associated within 0.02 s, then the estimate is associated to ground truth the same way. Values below are the measured floats rounded to the nearest digit at the precision shown. The JSON files in [`docs/results/`](docs/results) hold the full floats.

`Failures` counts frames where RGB-D odometry was rejected (step larger than 0.2 m or 15 degrees) or, for monocular VO, frames that fell back to constant velocity. A zero there does not mean the trajectory is accurate: drift can stay inside that gate. On these runs the RGB-D failure count is 0 on every sequence, including the walking sequence that diverges.

Odometry time includes reading frames, MediaPipe, and the odometry itself. Pose time is only the later 3D lift and smoothing pass. TSDF time is fusion only.

| Sequence | Method | Alignment | Frames | GT pairs | ATE RMSE (m) | Sim3 scale | RPE trans RMSE (m) | RPE rot RMSE (deg) | RPE pairs | Failures |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fr1_desk | frame_to_frame | se3 | 573 | 573 | 0.118211 | 0.9960 | 0.042613 | 2.8383 | 524 | 0 |
| fr1_desk | pose_graph | se3 | 573 | 573 | 0.080654 | 0.9856 | 0.041704 | 2.5244 | 524 | 0 |
| fr1_xyz | frame_to_frame | se3 | 792 | 790 | 0.095022 | 0.8189 | 0.029754 | 1.9090 | 756 | 0 |
| fr1_xyz | pose_graph | se3 | 792 | 790 | 0.058053 | 0.9475 | 0.024981 | 1.6195 | 756 | 0 |
| fr1_xyz (mono) | orb_vo_sim3 | sim3 | 792 | 790 | 0.176594 | 0.1409 | 0.539012 | 41.3764 | 756 | 304 |
| fr1_xyz (mono) | orb_vo_rigid | se3 | 792 | 790 | 0.401300 | 0.1409 | 0.539012 | 41.3764 | 756 | 304 |
| fr3_walking_xyz | frame_to_frame | se3 | 827 | 826 | 1.368568 | 0.0761 | 0.534886 | 9.8167 | 768 | 0 |
| fr3_walking_xyz | pose_graph | se3 | 827 | 826 | 1.034499 | 0.1140 | 0.499990 | 9.0496 | 768 | 0 |
| fr3_walking_xyz (first 100) | frame_to_frame | se3 | 100 | 99 | 0.195087 | 0.2686 | 0.360946 | 6.5203 | 68 | 0 |
| fr3_walking_xyz (first 100) | pose_graph | se3 | 100 | 99 | 0.263557 | 0.1952 | 0.423147 | 8.3847 | 68 | 0 |

| Sequence | Dataset | Frames | Odometry (s) | Pose graph (s) | Pose (s) | TSDF (s) | Total (s) | People frames |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fr1_desk | tum | 573 | 184.902 | 127.807 | 0.226 | 5.363 | 319.506 | 20 |
| fr1_xyz | tum | 792 | 260.253 | 86.779 | 0.691 | 5.957 | 355.120 | 64 |
| fr1_xyz (mono) | mono | 792 | 21.226 | 0.000 | 0.000 | 0.000 | 27.775 | n/a |
| fr3_walking_xyz | tum | 827 | 259.710 | 312.868 | 4.105 | 7.852 | 592.627 | 367 |
| fr3_walking_xyz (first 100) | tum | 100 | 31.062 | 9.228 | 1.097 | 1.650 | 50.008 | 100 |

Sequence sizes before subsampling, from the dataset lists: `fr1/xyz` 798 color / 798 depth / 792 associated; `fr1/desk` 613 / 595 / 573; `fr3/walking_xyz` 859 / 833 / 827. Ground truth is denser than the images. Two `fr1/xyz` frames and one walking frame had no ground-truth pose within 0.02 s, which is why GT pairs is 790 and 826.

What these numbers say:

- On `fr1/desk` and `fr1/xyz` the pose graph lowered ATE (0.118211 m to 0.080654 m, and 0.095022 m to 0.058053 m). It did not help the first 100 walking frames (0.195087 m frame-to-frame, 0.263557 m with the pose graph), so that clip's mesh uses frame-to-frame poses.
- `fr1/desk` is close to metric (Sim3 scale 0.9960 and 0.9856). `fr1/xyz` frame-to-frame is short of metric (scale 0.8189); the pose graph moves that to 0.9475. Residual lens distortion is still in the RGB-D path.
- `fr3/walking_xyz` is a failure of this odometry. The camera and two people move, the static-scene assumption breaks, and by the end of 827 frames ATE is above a meter and the fitted scale collapses (0.0761). On the first 100 frames, RPE translation is already 0.360946 m at a 1 s interval.
- Monocular ORB VO on `fr1/xyz` initialized at frame 2, then lost tracking on 304 of 792 frames. After similarity alignment, ATE RMSE is 0.176594 m with scale 0.1409. Without scaling, ATE RMSE is 0.401300 m. Rotation RPE is 41.3764 degrees. The shape is only roughly the ground-truth cross.

![fr1/xyz trajectory against ground truth](assets/fr1_xyz_trajectory.png)

![fr1/desk trajectory against ground truth](assets/fr1_desk_trajectory.png)

![fr3/walking_xyz full trajectory against ground truth](assets/fr3_walking_xyz_trajectory.png)

![fr1/xyz monocular trajectory after similarity alignment](assets/fr1_xyz_mono_trajectory.png)

The walking plot is the full 827-frame run. The estimated path leaves the ground-truth volume. That is the failure in the table, not a plotting error.

## How to run

Python 3.10 or newer.

Open3D's CPU build links against EGL and GL even for headless fusion. On Debian/Ubuntu:

```bash
sudo apt-get install -y libegl1 libgl1 libgomp1
```

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# Public TUM RGB-D sequences (rgb, depth, ground truth). Several hundred MB each.
python -m scene_pose3d.download --seq fr1_xyz fr1_desk fr3_walking_xyz

# Tracking accuracy on a static desk sequence.
python -m scene_pose3d.run --dataset tum --seq fr1_xyz

# Same pipeline, and a GIF of the reconstruction with skeletons.
python -m scene_pose3d.run --dataset tum --seq fr3_walking_xyz --save-gif \
  --gif-path assets/fr3_walking_xyz.gif

# Monocular VO on a TUM RGB stream. Scale is aligned only at evaluation.
python -m scene_pose3d.run --dataset mono --seq fr1_xyz

# Your own video. Intrinsics default to a rough pinhole (focal length = max(width, height));
# pass --fx/--fy/--cx/--cy if you know them. The trajectory is up to scale.
python -m scene_pose3d.run --dataset mono --video path/to/video.mp4
```

### Local app

```bash
python -m scene_pose3d.app
```

That opens a page at `http://127.0.0.1:7860`. Pick a downloaded TUM sequence or a video, set the frame count (100 is a sensible start), and press Run. The page shows the reconstruction clip, the trajectory plot, and the ATE/RPE numbers from that run. A video has no ground truth, so the plot is the camera path in arbitrary units.

Useful flags: `--stride`, `--max-frames`, `--no-pose-graph`, `--no-mask-dynamic`, `--skip-pose`, `--voxel`, `--fusion-stride`, `--config configs/default.yaml`.

Outputs for a run land in `outputs/<sequence>/`:

| File | Contents |
| --- | --- |
| `metrics.json` | ATE, RPE, frame counts, timings, CPU, settings |
| `poses_frame_to_frame.txt` | TUM-format camera trajectory |
| `poses_pose_graph.txt` | Trajectory after pose-graph refinement |
| `trajectory.png` | Estimate vs ground truth after alignment |
| `cloud.ply`, `mesh.ply` | TSDF point cloud and mesh |
| `skeletons.npz` | Smoothed world joints and 2D keypoints |
| `demo.gif` | Written when `--save-gif` is set |

`data/` and `outputs/` are gitignored. The measured JSON, plots, and demo that belong to this write-up are committed under `docs/results/` and `assets/`.

### Tests

```bash
pytest -q
```

The tests cover Umeyama alignment, ATE/RPE, backprojection, pose-graph residuals, the person tracker, and the OpenCV pose conventions used by monocular VO.

## Project layout

```text
src/scene_pose3d/
  run.py                python -m scene_pose3d.run
  app.py                python -m scene_pose3d.app
  cli.py                argparse / YAML
  pipeline.py           RGB-D and monocular drivers
  download.py           TUM archive download
  datasets/tum.py       association, intrinsics, ground truth
  odometry/rgbd.py      Open3D frame-to-frame odometry
  odometry/pose_graph.py
  odometry/mono.py      ORB + essential matrix + PnP
  reconstruction/tsdf.py
  pose/                 MediaPipe, depth lift, IoU tracking
  eval/metrics.py       ATE and RPE
  viz/                  trajectory plot and GIF
  rerender.py           rebuild a GIF from a saved run
configs/default.yaml
tests/
assets/                 demo GIF and plots
docs/results/           metrics JSON from the runs in the table
```

## Limitations

- The map is assumed static. People are masked with a stick figure of fixed pixel thickness, so limbs and loose clothing still leak into the depth used for tracking, and the background behind a person is missing until another frame sees it.
- There is no place-recognition loop closure. Pose-graph edges are only consecutive keyframes and a handful of nearby views. Drift on a long or fast trajectory is expected. If the pose graph does not reduce ATE, the mesh uses frame-to-frame poses and the table says so.
- Kinect depth is noisy at edges and on dark or shiny surfaces. Joints whose depth disagrees with the hips are dropped, which leaves gaps in the skeleton instead of long spikes.
- MediaPipe's lite model returns at most two people. On `fr3/walking_xyz` it often locks onto one of the two people and sometimes swaps, and limbs are wrong when the body is cropped or seen from behind. It also fires on sequences that are not people benchmarks: 64 of 792 frames on `fr1/xyz` and 20 of 573 on `fr1/desk`. Those detections were masked out of the depth used for tracking, which is the run in the table.
- Open3D 0.20's legacy `ScalableTSDFVolume` integrated frames and then extracted an empty cloud on this machine. Fusion uses the tensor voxel-block grid instead (2 cm voxels, every second frame, plus the last frame).
- RGB-D intrinsics are the Freiburg calibrations and the images are not undistorted. TUM registers depth to the raw color pixels and warns that undistorting that depth is not trivial, so a small distortion residual remains. Freiburg 3 frames are already undistorted by the dataset.
- Monocular VO has an arbitrary scale set by the first baseline. Frame-to-frame essential-matrix VO without a map would also change scale every frame; PnP against the map avoids that, but the scale is still not meters, and tracking fails when ORB runs out of inliers. A phone video without calibrated intrinsics uses a guessed focal length, which warps the reconstruction further.
- Optional monocular depth (an ONNX model such as Depth Anything V2 Small) is relative and per-frame affine-ambiguous. `scene_pose3d/depth/monocular.py` can load one. No depth model was downloaded or timed for the table above.
- Fusion voxel size in the reported runs is 2 cm, and only every second frame is integrated. The trajectory evaluation still uses every processed frame.

Measured failure cases from the runs in the table are listed with those results above.

## Next steps

These need a GPU or a heavier model, so they are not in this CPU project:

- Learned visual odometry / SLAM (DROID-SLAM, DPVO) and dense view synthesis (DUSt3R, 3D Gaussian splatting).
- A multi-person detector and a stronger tracker than box IoU, plus SMPL body fitting instead of a stick skeleton.
- Global bundle adjustment and appearance-based loop closure.
- Metric monocular depth, or scale from an IMU.

## References

- J. Sturm, N. Engelhard, F. Endres, W. Burgard, and D. Cremers. “A Benchmark for the Evaluation of RGB-D SLAM Systems.” IROS 2012. Sequences and calibration: [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download), [file formats](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats).
- Qian-Yi Zhou, Jaesik Park, and Vladlen Koltun. [Open3D](https://www.open3d.org/). RGB-D odometry and TSDF fusion.
- Google. [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker).
- S. Umeyama. “Least-squares estimation of transformation parameters between two point patterns.” IEEE PAMI, 1991. Used for ATE alignment.
- R. Hartley and A. Zisserman. *Multiple View Geometry*. Essential matrix and PnP for the monocular path.
- OpenCV (ORB, `findEssentialMat`, `recoverPose`, `solvePnP`).

## License

MIT. Copyright (c) 2026 Sushil Sharma.
